// STRATA_HOST_KEEP=1 (this fork, off by default): keeps the experts VRAM does not hold in the OS's page cache.
//
// With the GGUF read in place those experts live in the page cache alone, and Linux drops pages a long prompt or another
// program pushes out.  A decode window that then misses on one waits for the drive: ~0.3 ms a page fault on an RX 9060 XT
// box (docs: rx9060/NOTES.md "Host-only experts"), in the middle of the window.  This thread looks the list over after every
// post (a request's first window, then every 64) and asks for the pages that are gone before a window needs them.
// It reads nothing into the engine and changes no value: only when the OS reads the pages changes.
//
// It asks for nothing while the RAM left could not hold the whole list: pulling pages in would push others out.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace strata::program {

class HostKeep {
public:
    using Pair = std::pair<int32_t, int32_t>;   // layer, expert
    struct Hooks {
        std::function<uint64_t(int32_t layer)> blob_bytes;
        std::function<bool(int32_t layer, int32_t expert)> cached;   // are its pages in the page cache
        std::function<void(const Pair*, int64_t)> ask;               // start reading these; does not wait
        std::function<uint64_t()> available;                         // bytes the OS could still hand out, the page cache included
        std::function<void()> on_thread;                             // the thread's name and priority
    };
    struct Counters { uint64_t passes = 0, held_back = 0, asked = 0, asked_bytes = 0; };

    static constexpr int kBatch = 16;                                   // experts asked for at once (~16 MB),
    static constexpr std::chrono::milliseconds kPause{6};               // then this long for the drive (~2.7 GB/s)
    static constexpr uint64_t kSlack = 512ull << 20;

    HostKeep(int32_t n_expert, Hooks hooks) : n_expert_(n_expert), h_(std::move(hooks)), th_([this] { loop(); }) {}
    ~HostKeep() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        th_.join();
    }
    HostKeep(const HostKeep&) = delete;
    HostKeep& operator=(const HostKeep&) = delete;

    /// The residency table now (layers x experts, a VRAM slot or a negative value).  Copied; a pass over an older one ends early.
    void post(const std::vector<int32_t>& residency) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            next_ = residency;
            fresh_ = true;
        }
        cv_.notify_all();
    }
    Counters counters() const {
        std::lock_guard<std::mutex> lk(mu_);
        return c_;
    }
    /// Until every posted table has been looked over (tests).
    void drain() {
        std::unique_lock<std::mutex> lk(mu_);
        idle_.wait(lk, [&] { return !fresh_ && !busy_; });
    }

private:
    bool superseded() const {
        std::lock_guard<std::mutex> lk(mu_);
        return fresh_ || quit_;
    }
    void pass(const std::vector<int32_t>& res) {
        uint64_t want = 0;
        for (size_t i = 0; i < res.size(); ++i)
            if (res[i] < 0) want += h_.blob_bytes((int32_t) (i / (size_t) n_expert_));
        if (h_.available() < want + kSlack) {
            std::lock_guard<std::mutex> lk(mu_);
            ++c_.held_back;
            return;
        }
        std::vector<Pair> batch;
        uint64_t bytes = 0;
        auto flush = [&] {
            if (batch.empty()) return;
            h_.ask(batch.data(), (int64_t) batch.size());
            {
                std::lock_guard<std::mutex> lk(mu_);
                c_.asked += batch.size();
                c_.asked_bytes += bytes;
            }
            batch.clear();
            bytes = 0;
            std::this_thread::sleep_for(kPause);
        };
        for (size_t i = 0; i < res.size(); ++i) {
            if (res[i] >= 0) continue;
            const Pair p{(int32_t) (i / (size_t) n_expert_), (int32_t) (i % (size_t) n_expert_)};
            if (h_.cached(p.first, p.second)) continue;
            batch.push_back(p);
            bytes += h_.blob_bytes(p.first);
            if ((int) batch.size() < kBatch) continue;
            flush();
            if (superseded()) return;   // the newer table starts over: what was asked for is cached by then
        }
        flush();
    }
    void loop() {
        if (h_.on_thread) h_.on_thread();
        std::vector<int32_t> res;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                busy_ = false;
                idle_.notify_all();
                cv_.wait(lk, [&] { return fresh_ || quit_; });
                if (quit_) return;
                res.swap(next_);
                fresh_ = false;
                busy_ = true;
                ++c_.passes;
            }
            pass(res);
        }
    }

    const int32_t n_expert_;
    const Hooks h_;
    mutable std::mutex mu_;
    std::condition_variable cv_, idle_;
    std::vector<int32_t> next_;
    bool fresh_ = false, busy_ = false, quit_ = false;
    Counters c_;
    std::thread th_;   // last: started once the members above exist
};

}  // namespace strata::program
