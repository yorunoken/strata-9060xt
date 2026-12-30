// Chats kept in host RAM, so a new chat with a known start, or a chat the user goes back to, does not read its prompt
// again.  This file is the bookkeeping only (which tokens are kept, what goes when the budget is full); the engine does
// the copies.
//
// A chat is cut into blocks of kBlock tokens.  A block is found by its tokens and all tokens before it, so chats that
// start the same share their blocks.  Each block keeps its rows of the global layers.  The sliding-window layers are much
// larger and only their last window is ever read, so their rows are kept only where a chat may resume:
//   anchors  every 4096 tokens (every 16384 past 32768), and where two chats were seen to part;
//   tails    the end of a chat; a later tail of the same chat replaces it.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

namespace strata::glimmer {

class PrefixStore {
public:
    static constexpr int kBlock = 1024;

    struct Block {
        std::vector<int32_t> tokens;
        uint64_t parent = 0;
        int index = 0;
        std::vector<void*> global;   // slabs
        std::vector<void*> window;   // slabs; empty = no resume point here
        bool anchor = false;
        bool draft_ok = false;       // the drafter's rows in `window` are whole
        uint64_t used = 0;
        uint64_t window_used = 0;
    };

    struct Hit {
        int pos = 0;     // tokens to resume from (0 = none)
        int depth = 0;   // tokens known in the global layers; > pos means the window rows for it are missing
    };

    /// alloc returns one slab or nullptr (no memory to spare); slabs are reused, never given back.
    void configure(size_t max_slabs, int global_slabs, int window_tokens,
                   std::function<void*()> alloc) {
        max_slabs_ = max_slabs;
        global_slabs_ = global_slabs;
        window_tokens_ = window_tokens;
        alloc_ = std::move(alloc);
    }

    bool enabled() const noexcept { return max_slabs_ > 0; }
    size_t slabs_allocated() const noexcept { return allocated_; }

    static bool is_anchor_pos(int pos) noexcept {
        return pos > 0 && pos % (pos <= 32768 ? 4096 : 16384) == 0;
    }

    /// First block whose window rows a resume at `pos` reads.
    int first_window_block(int pos) const noexcept {
        return std::max(0, pos + 1 - window_tokens_) / kBlock;
    }

    /// Keys of all whole blocks of `ids`.
    static std::vector<uint64_t> chain(const std::vector<int32_t>& ids) {
        std::vector<uint64_t> keys(ids.size() / kBlock);
        uint64_t h = 0x9e3779b97f4a7c15ull;
        for (size_t b = 0; b < keys.size(); ++b) {
            for (int i = 0; i < kBlock; ++i) {
                h ^= static_cast<uint32_t>(ids[b * kBlock + static_cast<size_t>(i)]);
                h *= 0x100000001b3ull;
                h ^= h >> 32;
            }
            keys[b] = h;
        }
        return keys;
    }

    /// The longest start of `ids` (at most `limit` tokens) that is kept.  Marks it as used now.
    Hit find(const std::vector<int32_t>& ids, const std::vector<uint64_t>& keys, int limit) {
        ++now_;
        Hit hit;
        int n = 0;
        while (n < static_cast<int>(keys.size()) && (n + 1) * kBlock <= limit) {
            Block* b = get(ids, keys, n);
            if (b == nullptr) break;
            b->used = now_;
            if (!b->window.empty()) b->window_used = now_;
            ++n;
        }
        hit.depth = n * kBlock;
        for (int d = n; d > 0 && hit.pos == 0; --d) {
            bool ok = true;
            for (int i = first_window_block(d * kBlock); i < d && ok; ++i) ok = !blocks_.at(keys[i]).window.empty();
            if (ok) hit.pos = d * kBlock;
        }
        return hit;
    }

    Block* get(const std::vector<int32_t>& ids, const std::vector<uint64_t>& keys, int index) {
        const auto it = blocks_.find(keys[static_cast<size_t>(index)]);
        if (it == blocks_.end()) return nullptr;
        Block& b = it->second;
        const auto from = ids.begin() + static_cast<std::ptrdiff_t>(index) * kBlock;
        const bool same = b.index == index && b.parent == parent_of(keys, index) &&
                          std::equal(b.tokens.begin(), b.tokens.end(), from);
        return same ? &b : nullptr;
    }

    /// A new block to copy the global rows into; nullptr when it is already kept or there is no room.
    Block* add_global(const std::vector<int32_t>& ids, const std::vector<uint64_t>& keys, int index) {
        const uint64_t key = keys[static_cast<size_t>(index)];
        if (blocks_.count(key) != 0) return nullptr;
        if (index > 0 && get(ids, keys, index - 1) == nullptr) return nullptr;   // never reachable without its parent
        std::vector<void*> slabs = take(global_slabs_);
        if (slabs.empty()) return nullptr;
        Block& b = blocks_[key];
        const auto from = ids.begin() + static_cast<std::ptrdiff_t>(index) * kBlock;
        b.tokens.assign(from, from + kBlock);
        b.parent = parent_of(keys, index);
        b.index = index;
        b.global = std::move(slabs);
        b.used = now_;
        return &b;
    }

    /// The block to copy the window rows into (`slabs` of them); nullptr when they are already kept or there is no room.
    Block* add_window(const std::vector<int32_t>& ids, const std::vector<uint64_t>& keys, int index, int slabs,
                      bool anchor) {
        Block* b = get(ids, keys, index);
        if (b == nullptr) return nullptr;
        b->anchor = b->anchor || anchor;
        b->window_used = now_;
        if (!b->window.empty()) return nullptr;
        b->window = take(slabs);
        b->draft_ok = false;
        return b->window.empty() ? nullptr : b;
    }

    /// The chat now ends at a later tail: its earlier ones (window rows before block `keep_from`) can go.
    void drop_old_tails(const std::vector<int32_t>& ids, const std::vector<uint64_t>& keys, int keep_from) {
        for (int i = 0; i < std::min(keep_from, static_cast<int>(keys.size())); ++i) {
            Block* b = get(ids, keys, i);
            if (b == nullptr) break;
            if (!b->anchor) give_back(b->window);
        }
    }

private:
    static uint64_t parent_of(const std::vector<uint64_t>& keys, int index) {
        return index > 0 ? keys[static_cast<size_t>(index) - 1] : 0;
    }

    void give_back(std::vector<void*>& slabs) {
        free_.insert(free_.end(), slabs.begin(), slabs.end());
        slabs.clear();
    }

    std::vector<void*> take(int n) {
        while (free_.size() < static_cast<size_t>(n)) {
            void* p = allocated_ < max_slabs_ ? alloc_() : nullptr;
            if (p != nullptr) {
                ++allocated_;
                free_.push_back(p);
            } else if (!evict_one()) {
                return {};
            }
        }
        std::vector<void*> out(free_.end() - n, free_.end());
        free_.resize(free_.size() - static_cast<size_t>(n));
        return out;
    }

    /// Drops what was used longest ago, never anything of the current request.  Blocks of one chat share their time, so
    /// the later block goes first: a block is never left without the ones before it.
    bool evict_one() {
        auto victim = blocks_.end();
        bool window_only = false;
        uint64_t best = now_;
        for (auto it = blocks_.begin(); it != blocks_.end(); ++it) {
            const Block& b = it->second;
            const bool has_window = !b.window.empty();
            const uint64_t t = has_window ? std::min(b.used, b.window_used) : b.used;
            if (t >= now_) continue;
            if (victim == blocks_.end() || t < best || (t == best && b.index > victim->second.index)) {
                victim = it;
                best = t;
                window_only = has_window;
            }
        }
        if (victim == blocks_.end()) return false;
        give_back(victim->second.window);
        if (!window_only) {
            give_back(victim->second.global);
            blocks_.erase(victim);
        }
        return true;
    }

    std::unordered_map<uint64_t, Block> blocks_;
    std::vector<void*> free_;
    std::function<void*()> alloc_;
    size_t max_slabs_ = 0;
    size_t allocated_ = 0;
    int global_slabs_ = 0;
    int window_tokens_ = 0;
    uint64_t now_ = 0;
};

}  // namespace strata::glimmer
