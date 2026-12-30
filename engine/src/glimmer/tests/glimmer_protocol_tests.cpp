// engine/src/glimmer/tests/glimmer_protocol_tests.cpp
// Pure host unit tests for Muse-Glimmer wire protocol, BYIELD handling, multimodal prefix cache
// planning/clamping, and SWA/DFlash rollback prefix reuse (#11186, #10996).

#include "glimmer_prefix_store.hpp"
#include "glimmer_protocol.hpp"
#include "glimmer_spec_sample.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace strata::glimmer;

namespace {

int g_fails = 0;

void check(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, msg);
        ++g_fails;
    }
}

#define CHECK(c, m) check((c), (m), __LINE__)

void test_byield_command() {
    CHECK(is_byield_command("BYIELD"), "bare BYIELD recognized");
    CHECK(is_byield_command("BYIELD 0"), "BYIELD 0 recognized");
    CHECK(is_byield_command("BYIELD 7"), "BYIELD 7 recognized");
    CHECK(!is_byield_command("BYIELDX 0"), "BYIELDX rejected");
    CHECK(!is_byield_command("GEN 8 1,2,3"), "GEN not BYIELD");
    CHECK(!is_byield_command("STOP"), "STOP not BYIELD");
    std::printf("[PASS] test_byield_command\n");
}

void test_image_hash_and_bf16() {
    const uint8_t a[] = {0x89, 0x50, 0x4E, 0x47, 0x01, 0x02};
    const uint8_t b[] = {0x89, 0x50, 0x4E, 0x47, 0x01, 0x03};
    const uint64_t ha = hash_image_bytes(a, sizeof(a));
    const uint64_t hb = hash_image_bytes(b, sizeof(b));
    CHECK(ha != hb, "distinct bytes must hash differently");
    const uint64_t ca1 = mix_vision_config_hash(ha, 896, 14, 2, 6656);
    const uint64_t ca2 = mix_vision_config_hash(ha, 448, 14, 2, 6656);
    CHECK(ca1 != ca2, "vision geometry must affect mixed hash");

    constexpr int32_t kVocab = 200000;
    const int32_t id0 = make_vision_prefix_id(ca1, 0, kVocab);
    const int32_t id1 = make_vision_prefix_id(ca1, 1, kVocab);
    const int32_t idb0 = make_vision_prefix_id(mix_vision_config_hash(hb, 896, 14, 2, 6656), 0, kVocab);
    CHECK(id0 >= kVocab && id1 >= kVocab && idb0 >= kVocab, "vision prefix IDs must be >= vocab_size");
    CHECK(id0 != id1, "distinct token indices must yield distinct vision IDs");
    CHECK(id0 != idb0, "distinct image hashes must yield distinct vision IDs");

    const std::vector<float> src = {0.0f, 1.0f, -2.5f, 3.1415926f, 1e-4f};
    const auto bf16 = pack_f32_to_bf16_rne(src);
    const auto dst = unpack_bf16_to_f32(bf16);
    CHECK(dst.size() == src.size(), "bf16 roundtrip size");
    CHECK(dst[0] == 0.0f && dst[1] == 1.0f && dst[2] == -2.5f, "exact bf16 values");
    CHECK(std::fabs(dst[3] - src[3]) < 0.02f, "pi bf16 tolerance");
    std::printf("[PASS] test_image_hash_and_bf16\n");
}

void test_multimodal_plan_and_prefix_reuse() {
    constexpr int32_t kVocab = 201088;
    constexpr int kMaxCtx = 131072;
    const uint64_t hashA = mix_vision_config_hash(0x1111222233334444ULL, 896, 14, 2, 6656);
    const uint64_t hashB = mix_vision_config_hash(0x5555666677778888ULL, 896, 14, 2, 6656);

    // Turn 1: [10, 11, <|image_start|>, <patch>, <|image_end|>, 20, 21, 22] with image A (4 tokens)
    std::vector<int32_t> t1_ids = {10, 11, kImageStartTokenId, kPatchTokenId, kImageEndTokenId, 20, 21, 22};
    std::vector<std::string> t1_imgs = {"imgA.png"};
    PatchPlan pp1;
    std::string err;
    CHECK(plan_patch_segments(t1_ids, t1_imgs, pp1, err), "plan_patch_segments turn 1");
    MultimodalPlan mp1;
    CHECK(build_multimodal_plan(pp1, {{hashA, 4}}, kVocab, kMaxCtx, mp1, err), "build_multimodal_plan turn 1");
    CHECK(mp1.total_tokens == 11, "turn 1 expanded length = 3 + 4 + 4 = 11");
    CHECK(mp1.tail_is_text, "turn 1 tail is text");

    // Simulate Turn 1 cached_prompt = mp1.expanded_ids + [100, 101] (generated)
    std::vector<int32_t> cached = mp1.expanded_ids;
    cached.push_back(100);
    cached.push_back(101);

    // Turn 2: append-only follow-up with same image A -> must reuse ALL 13 tokens (3+4+4+2)!
    std::vector<int32_t> t2_ids = {10, 11, kImageStartTokenId, kPatchTokenId, kImageEndTokenId, 20, 21, 22, 100, 101, 102, 200, 201};
    PatchPlan pp2;
    CHECK(plan_patch_segments(t2_ids, t1_imgs, pp2, err), "plan_patch_segments turn 2");
    MultimodalPlan mp2;
    CHECK(build_multimodal_plan(pp2, {{hashA, 4}}, kVocab, kMaxCtx, mp2, err), "build_multimodal_plan turn 2");
    const int reuse2 = match_target_prefix_ids(
        cached, mp2.expanded_ids, true,
        [&](int m) { return clamp_multimodal_prefix_reuse(mp2, m); },
        2048, 4096, 0);
    CHECK(reuse2 == 13, "append-only turn 2 must reuse all 13 tokens including unchanged image A");

    // Turn 3: image replaced with B -> must clamp to 3 (text + <|image_start|> before image), never reuse image A!
    MultimodalPlan mp3;
    CHECK(build_multimodal_plan(pp2, {{hashB, 4}}, kVocab, kMaxCtx, mp3, err), "build_multimodal_plan turn 3");
    const int reuse3 = match_target_prefix_ids(
        cached, mp3.expanded_ids, true,
        [&](int m) { return clamp_multimodal_prefix_reuse(mp3, m); },
        2048, 4096, 0);
    CHECK(reuse3 == 3, "swapped image B must reuse only 3 text tokens before image");

    // Turn 4: image A unchanged + 2nd image B appended -> must reuse all 13 tokens before new text/image B!
    std::vector<int32_t> t4_ids = {10, 11, kImageStartTokenId, kPatchTokenId, kImageEndTokenId, 20, 21, 22, 100, 101, 102, kImageStartTokenId, kPatchTokenId, kImageEndTokenId, 300};
    std::vector<std::string> t4_imgs = {"imgA.png", "imgB.png"};
    PatchPlan pp4;
    CHECK(plan_patch_segments(t4_ids, t4_imgs, pp4, err), "plan_patch_segments turn 4");
    MultimodalPlan mp4;
    CHECK(build_multimodal_plan(pp4, {{hashA, 4}, {hashB, 4}}, kVocab, kMaxCtx, mp4, err), "build_multimodal_plan turn 4");
    const int reuse4 = match_target_prefix_ids(
        cached, mp4.expanded_ids, true,
        [&](int m) { return clamp_multimodal_prefix_reuse(mp4, m); },
        2048, 4096, 0);
    CHECK(reuse4 == 13, "adding 2nd image must still reuse all 13 prior tokens including image A");

    // Boundary clamp: if cached somehow matched 5 (middle of image A [3..7)), clamp down to 3.
    CHECK(clamp_multimodal_prefix_reuse(mp2, 5) == 3, "mid-image match must clamp down to image start");
    CHECK(clamp_multimodal_prefix_reuse(mp2, mp2.total_tokens) == mp2.total_tokens - 1,
          "full match must leave at least 1 tail token");

    std::printf("[PASS] test_multimodal_plan_and_prefix_reuse\n");
}

void test_dflash_rollback_and_swa_ring_policy() {
    // Reproduces Aidevthings's #11186 sequence: 18,000-token shared prefix, swa_ring=6144, draft_ring=2080.
    constexpr int kPrefix = 18000;
    constexpr int kTargetSw = 2048;
    constexpr int kTargetRing = 6144;
    constexpr int kDraftRing = 2080;

    auto make_prompt = [&](int tail_len, int32_t tail_seed) {
        std::vector<int32_t> p(static_cast<size_t>(kPrefix + tail_len));
        for (int i = 0; i < kPrefix; ++i) p[static_cast<size_t>(i)] = (i % 1000) + 1;
        for (int i = 0; i < tail_len; ++i) p[static_cast<size_t>(kPrefix + i)] = tail_seed + (i % 500);
        return p;
    };

    std::vector<int32_t> cached;
    int64_t target_swa_oldest = 0;
    int64_t draft_kv_oldest = 0;
    int64_t draft_kv_valid_from = 0;

    auto run_turn = [&](int tail_len, int32_t seed, int gen_len, int expect_cached) {
        auto p = make_prompt(tail_len, seed);
        const int c = match_target_prefix_ids(cached, p, true, nullptr, kTargetSw, kTargetRing, target_swa_oldest);
        CHECK(c == expect_cached, "expected exact target prefix cache hit");
        if (c == 0) {
            target_swa_oldest = 0;
            draft_kv_oldest = 0;
            draft_kv_valid_from = 0;
        } else {
            const int64_t df_resume = compute_draft_resume_floor(c, draft_kv_oldest, draft_kv_valid_from);
            CHECK(df_resume <= c, "draft resume floor must never exceed cached prefix");
            draft_kv_oldest = df_resume;
            draft_kv_valid_from = df_resume;
        }
        const int64_t end_pos = static_cast<int64_t>(p.size()) + gen_len;
        const int64_t t_evict = end_pos - kTargetRing;
        if (t_evict > target_swa_oldest) target_swa_oldest = t_evict;
        const int64_t d_evict = end_pos - kDraftRing;
        if (d_evict > draft_kv_oldest) draft_kv_oldest = d_evict;
        cached = p;
        for (int g = 0; g < gen_len - 1; ++g) cached.push_back(9000 + g);
    };

    // Exact 8-turn sequence from #11186 + an extreme 3,500-token rollback still within target SWA slack!
    run_turn(500,  2000, 8, 0);       // cold
    run_turn(500,  3000, 8, kPrefix); // 500 tok rollback -> hit
    run_turn(1000, 4000, 8, kPrefix); // 500 tok rollback -> hit
    run_turn(200,  5000, 8, kPrefix); // 1000 tok rollback -> PREVIOUSLY HARD MISS (0), NOW HIT 18,000!
    run_turn(1200, 6000, 8, kPrefix); // hit
    run_turn(200,  7000, 8, kPrefix); // 1200 tok rollback -> PREVIOUSLY HARD MISS (0), NOW HIT 18,000!
    run_turn(1500, 8000, 8, kPrefix); // hit
    run_turn(200,  8500, 8, kPrefix); // 1500 tok rollback -> PREVIOUSLY HARD MISS (0), NOW HIT 18,000!
    run_turn(3500, 8600, 8, kPrefix); // ends at 21,508 -> target_swa_oldest=15,364 <= 15,953, draft_kv_oldest=19,428 > 18,000
    run_turn(200,  8700, 8, kPrefix); // 3500 tok rollback (df_floor > cached) -> STILL HIT 18,000!

    // Target SWA actually evicted (rollback > 4096): must safely fall back to 0!
    run_turn(5000, 8800, 8, kPrefix); // ends at 23,008 -> target_swa_oldest=16,864 > earliest_target(18,000)=15,953
    run_turn(200,  8900, 8, 0);       // target SWA truly evicted -> safe miss 0

    // Continuation validation checks
    CHECK(validate_explicit_continuation(100, 120, 1000, true, 100, 2048, 4096, 0) != nullptr,
          "corrupted KV must reject pos0 > 0");
    CHECK(validate_explicit_continuation(101, 120, 1000, false, 100, 2048, 4096, 0) != nullptr,
          "pos0 > kv_valid_end must reject");
    CHECK(validate_explicit_continuation(100, 120, 1000, false, 100, 2048, 4096, 0) == nullptr,
          "valid continuation must pass");

    std::printf("[PASS] test_dflash_rollback_and_swa_ring_policy\n");
}

void test_prefix_store() {
    constexpr int B = PrefixStore::kBlock;
    std::vector<std::vector<char>> mem;
    auto make = [&mem](size_t slabs) {
        PrefixStore s;
        s.configure(slabs, 1, 2048, [&mem]() -> void* { mem.emplace_back(1); return mem.back().data(); });
        return s;
    };
    auto text = [](int n, int seed) {
        std::vector<int32_t> v(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) v[static_cast<size_t>(i)] = seed * 1000003 + i;
        return v;
    };
    auto join = [](std::vector<int32_t> a, const std::vector<int32_t>& b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    };
    // What the engine does with one request: find, then keep every whole block, the anchors and the tail.
    auto run = [](PrefixStore& s, const std::vector<int32_t>& ids) {
        const auto keys = PrefixStore::chain(ids);
        const auto hit = s.find(ids, keys, static_cast<int>(ids.size()) - 1);
        const int n = static_cast<int>(keys.size());
        for (int i = 0; i < n; ++i) (void)s.add_global(ids, keys, i);
        auto window = [&](int pos, bool anchor) {
            for (int i = s.first_window_block(pos); i < pos / B; ++i) (void)s.add_window(ids, keys, i, 5, anchor);
        };
        for (int d = hit.pos / B + 1; d <= n; ++d) {
            if (PrefixStore::is_anchor_pos(d * B) || d * B == hit.depth) window(d * B, true);
        }
        window(n * B, false);
        s.drop_old_tails(ids, keys, s.first_window_block(n * B));
        return hit;
    };

    // Two chats with the same 18,700-token start: the second resumes at the last anchor and marks where they part, the
    // third resumes there.
    const auto intro = text(18700, 1);
    PrefixStore s = make(4000);
    CHECK(run(s, join(intro, text(900, 2))).pos == 0, "nothing kept yet");
    auto h = run(s, join(intro, text(900, 3)));
    CHECK(h.pos == 16384 && h.depth == 18 * B, "second chat resumes at the anchor, knows 18 blocks");
    h = run(s, join(intro, text(900, 4)));
    CHECK(h.pos == 18 * B, "third chat resumes where the first two parted");

    // The same chat, longer: resumes at its tail; the tail before it is given back.
    auto chat = join(intro, text(5000, 5));
    (void)run(s, chat);
    chat = join(chat, text(3000, 6));
    CHECK(run(s, chat).pos == 23 * B, "a longer chat resumes at its last tail");
    const auto keys = PrefixStore::chain(chat);
    CHECK(s.get(chat, keys, 21)->window.empty(), "the older tail is gone");
    CHECK(!s.get(chat, keys, 15)->window.empty(), "the anchor stays");
    CHECK(run(s, std::vector<int32_t>(chat.begin(), chat.begin() + 1024)).pos == 0, "one token is always left to read");

    // Equal keys are not enough: the tokens must be equal too.
    auto other = chat;
    other[5] += 1;
    CHECK(s.get(other, keys, 0) == nullptr, "a block with other tokens is not used");

    // A small budget: old chats go first, a chat never loses a block before the ones after it.
    PrefixStore small = make(60);
    const auto a = text(12000, 7), b = text(12000, 8), c = text(12000, 9);
    (void)run(small, a);
    (void)run(small, b);
    (void)run(small, a);
    (void)run(small, c);
    CHECK(small.slabs_allocated() <= 60, "within the budget");
    CHECK(run(small, c).pos == 11 * B, "the newest chat is whole");
    CHECK(run(small, b).pos < 11 * B, "the oldest chat made room");
    for (int seed = 10; seed < 60; ++seed) {
        const auto ids = text(3000 + 577 * (seed % 17), seed % 9);
        (void)run(small, ids);
        const auto k = PrefixStore::chain(ids);
        bool gap = false, broken = false;
        for (int i = 0; i < static_cast<int>(k.size()); ++i) {
            const bool have = small.get(ids, k, i) != nullptr;
            broken = broken || (have && gap);
            gap = gap || !have;
        }
        CHECK(!broken && small.slabs_allocated() <= 60, "no block without the ones before it");
    }

    // No memory to spare: nothing is kept, nothing breaks.
    PrefixStore none;
    none.configure(100, 1, 2048, []() -> void* { return nullptr; });
    CHECK(run(none, a).pos == 0 && run(none, a).pos == 0, "works without memory");
    std::printf("[PASS] test_prefix_store\n");
}

// Sampled drafts: whatever the drafter proposes, the text must have the distribution of the model alone.
void test_sampled_drafts() {
    struct Cand { float score; int32_t id; };
    constexpr int V = 6, W = 4, TRIALS = 400000;
    std::mt19937_64 rng(7);
    using Rows = std::vector<std::vector<Cand>>;  // [last two tokens] -> 64 candidates, best first
    auto table = [&](double spread, int support) {
        Rows t(V * V, std::vector<Cand>(64, Cand{0.0f, -1}));
        for (auto& row : t) {
            for (int i = 0; i < V; ++i) row[static_cast<size_t>(i)] = {static_cast<float>(spread * unit_draw(rng)), i};
            std::sort(row.begin(), row.begin() + V, [](const Cand& a, const Cand& b) { return a.score > b.score; });
            for (int i = support; i < V; ++i) row[static_cast<size_t>(i)].id = -1;
        }
        return t;
    };
    const Rows model = table(4.0, V), other = table(4.0, 4);

    const Cand three[] = {{2.0f, 5}, {1.0f, 3}, {0.0f, 4}};
    TargetDist d;
    filter_candidates(three, 3, SampleFilter{1.0, 64, 1.0, 0.0}, d);
    CHECK(d.n == 3 && std::fabs(d.prob(5) - 0.66524096) < 1e-7 && d.prob(1) == 0.0, "softmax");
    filter_candidates(three, 3, SampleFilter{1.0, 64, 0.9, 0.0}, d);
    CHECK(d.n == 2 && std::fabs(d.prob(5) - 0.73105858) < 1e-7, "top_p keeps the token that crosses it");
    filter_candidates(three, 3, SampleFilter{0.5, 64, 1.0, 0.1}, d);
    CHECK(d.n == 2 && std::fabs(d.prob(5) - 0.88079708) < 1e-7, "min_p after the temperature");
    filter_candidates(three, 3, SampleFilter{1.0, 1, 1.0, 0.0}, d);
    CHECK(d.n == 1 && d.prob(5) == 1.0, "top_k");

    enum Mode { Sampled, Copied, BestJudgedAsDrawn };
    // chi2 of the first three tokens against the model's own joint distribution, and the drafts kept per round.
    auto run = [&](const Rows& drafter, const SampleFilter& f, Mode mode, double& kept_mean) {
        std::vector<double> expect(V * V * V, 0.0), seen(V * V * V, 0.0);
        std::vector<TargetDist> pd(V * V);
        std::vector<DraftDist> qd(V * V);
        for (int c = 0; c < V * V; ++c) {
            filter_candidates(model[static_cast<size_t>(c)].data(), 64, f, pd[static_cast<size_t>(c)]);
            filter_candidates(drafter[static_cast<size_t>(c)].data(), 16, f, qd[static_cast<size_t>(c)]);
        }
        for (int a = 0; a < V; ++a) for (int b = 0; b < V; ++b) for (int c = 0; c < V; ++c)
            expect[static_cast<size_t>((a * V + b) * V + c)] =
                pd[0].prob(a) * pd[static_cast<size_t>(a)].prob(b) * pd[static_cast<size_t>(a * V + b)].prob(c);
        double kept = 0.0, rounds = 0.0;
        for (int t = 0; t < TRIALS; ++t) {
            std::vector<int32_t> text = {0, 0};
            while (text.size() < 5) {
                int32_t draft[W], next = -1;
                DraftDist q[W - 1];
                Cand rows[W * 64];
                int before = text[text.size() - 2], last = text.back();
                draft[0] = last;
                for (int i = 0; i < W; ++i) {
                    const auto ctx = static_cast<size_t>(before * V + last);
                    std::copy(model[ctx].begin(), model[ctx].end(), rows + i * 64);
                    if (i == W - 1) break;
                    q[i] = qd[ctx];
                    draft[i + 1] = mode == Copied ? (last + 1) % V : mode == Sampled ? draw_token(q[i], rng) : q[i].id[0];
                    before = last;
                    last = draft[i + 1];
                }
                const int n = verify_block(rows, W, draft, mode == Copied ? nullptr : q, f, rng, next);
                for (int i = 0; i < n; ++i) text.push_back(draft[i + 1]);
                text.push_back(next);
                kept += n;
                rounds += 1.0;
            }
            seen[static_cast<size_t>((text[2] * V + text[3]) * V + text[4])] += 1.0;
        }
        kept_mean = kept / rounds;
        double chi2 = 0.0;
        for (size_t i = 0; i < seen.size(); ++i) {
            const double e = expect[i] * TRIALS;
            if (e > 0.0) chi2 += (seen[i] - e) * (seen[i] - e) / e;
            else if (seen[i] > 0.0) chi2 += 1e9;
        }
        return chi2;
    };
    // 215 degrees of freedom: 300 is passed by chance once in 10,000 runs, and the seed is fixed.
    const SampleFilter plain{1.0, 64, 1.0, 0.0}, cut{0.8, 64, 0.9, 0.02};
    double kept = 0.0;
    double chi2 = run(other, plain, Sampled, kept);
    CHECK(chi2 < 300.0, "drafts from another distribution");
    std::printf("  other drafter: chi2 %.0f, %.2f of 3 kept\n", chi2, kept);
    chi2 = run(other, cut, Sampled, kept);
    CHECK(chi2 < 300.0, "with temperature, top_p and min_p");
    std::printf("  with filters:  chi2 %.0f, %.2f of 3 kept\n", chi2, kept);
    chi2 = run(model, plain, Sampled, kept);
    CHECK(chi2 < 300.0 && kept > 2.999, "a drafter equal to the model keeps everything");
    chi2 = run(other, plain, Copied, kept);
    CHECK(chi2 < 300.0, "copied text");
    std::printf("  copied text:   chi2 %.0f, %.2f of 3 kept\n", chi2, kept);
    chi2 = run(other, plain, BestJudgedAsDrawn, kept);
    CHECK(chi2 > 1000.0, "the test sees best guesses judged as if they were drawn");

    // The chain draws from the distributions it reports, and the token before shifts the scores of the next.
    const uint16_t one = 0x3f80;  // 1.0 as BF16
    const std::vector<uint16_t> pred = {one, 0, 0, one}, succ = {one, 0, 0, one};  // 2 tokens, rank 2: +gate when repeated
    const Cand cand[32] = {{0.0f, 0}, {0.0f, 1}};
    std::vector<Cand> cands(cand, cand + 32);
    cands[16] = {0.0f, 0};
    cands[17] = {0.0f, 1};
    const uint8_t cnt[2] = {2, 2};
    const float gate[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    int same = 0, first = 0;
    for (int t = 0; t < TRIALS; ++t) {
        int32_t ids[3];
        DraftDist q[2];
        sample_draft_chain(pred.data(), succ.data(), cands.data(), cnt, gate, 0, 2, 2, 2, plain, rng, ids, q);
        if (t == 0) CHECK(ids[0] == 0 && std::fabs(q[0].prob(0) - 0.73105858) < 1e-6, "scores plus the selector's term");
        first += ids[1] == 0;
        same += ids[2] == ids[1];
    }
    CHECK(std::fabs(first / double(TRIALS) - 0.731) < 0.004 && std::fabs(same / double(TRIALS) - 0.731) < 0.004, "chain draws");
    std::printf("[PASS] test_sampled_drafts\n");
}

} // namespace

int main() {
    test_byield_command();
    test_image_hash_and_bf16();
    test_multimodal_plan_and_prefix_reuse();
    test_dflash_rollback_and_swa_ring_policy();
    test_prefix_store();
    test_sampled_drafts();
    if (g_fails > 0) {
        std::fprintf(stderr, "glimmer_protocol_tests FAILED (%d failures)\n", g_fails);
        return 1;
    }
    std::printf("ALL glimmer_protocol_tests PASSED\n");
    return 0;
}
