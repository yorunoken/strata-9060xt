// src/kernels/qsa_topk_parity.cpp - the QSA top-k the engine dispatches (qsa_block_topk) against the original kernel
// (qsa_block_topk_ref): the selected cells must be identical (GPU, synthetic, no model).
//
// A case is a context under a capacity (the engine's --max-context; max_blocks = capacity / 4 + 2, and without an
// active-block count the dispatch follows it), with consecutive queries at the context's end so that the tail block
// holds 0 to 3 cells.  Three score sets per case: continuous, 64 levels (many ties at the threshold) and all equal
// (the rule's ties go to the lowest index).  The dispatch is called as a decode window calls it (no block count) and as
// the prompt path does (with the call's largest block count).  The reference and the dispatched kernel are also timed.
//
// Usage: STRATA_TOPK_SPLIT_HIP=1 qsa_topk_parity --split-hip   (gfx1200, captured wide vs split)
//        qsa_topk_parity --selftest
//        qsa_topk_parity CONTEXT [QUERIES=256] [REPS=10] [CAPACITY=CONTEXT] [COUNT=1]   (COUNT=0: no block count)
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}

void fill_case(int64_t ctx, int64_t nq, int64_t capacity, const k::QsaShapes& s, int64_t max_blocks,
               std::vector<int32_t>& steps, std::vector<float>& scores, std::vector<float>& tied) {
    for (int64_t i = 0; i < nq; ++i) {
        int32_t* st = steps.data() + i * k::kStepCount;
        const int64_t pos = ctx - nq + i;
        st[k::kStepPos] = (int32_t) pos;
        st[k::kStepNKv] = (int32_t) (pos + 1);
        st[k::kStepNBid] = (int32_t) ((pos + 1) / s.idx_block);
        st[k::kStepWidth] = (int32_t) k::qsa_selection_width(pos + 1, s);
    }
    std::mt19937 rng((uint32_t) (ctx * 31 + capacity));
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int64_t i = 0; i < nq; ++i) {
        const int32_t* st = steps.data() + i * k::kStepCount;
        float* row = scores.data() + i * max_blocks;
        for (int64_t b = 0; b < max_blocks; ++b) row[b] = nd(rng);
        // the tail block as the scorers leave it: far above the others when it holds cells
        if (st[k::kStepNKv] % s.idx_block != 0) row[st[k::kStepNBid]] += 1e9f;
        for (int64_t b = 0; b < max_blocks; ++b)
            tied[(size_t) (i * max_blocks + b)] = row[b] > 1e8f ? row[b] : std::floor(row[b] * 8.0f) / 8.0f;   // ~64 levels
    }
}

bool run_case(int64_t ctx, int64_t nq, int reps, int64_t capacity, bool counted) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t max_blocks = capacity / s.idx_block + 2, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::vector<int32_t> steps((size_t) (nq * k::kStepCount));
    std::vector<float> scores((size_t) (nq * max_blocks)), tied(scores.size()), equal(scores.size(), 0.25f);
    fill_case(ctx, nq, capacity, s, max_blocks, steps, scores, tied);
    int32_t *d_steps = nullptr, *ids_ref = nullptr, *ids_new = nullptr;
    float* d_scores = nullptr;
    ck(cudaMalloc(&d_steps, steps.size() * 4), "malloc");
    ck(cudaMalloc(&d_scores, scores.size() * 4), "malloc");
    ck(cudaMalloc(&ids_ref, (size_t) (nq * cap) * 4), "malloc");
    ck(cudaMalloc(&ids_new, (size_t) (nq * cap) * 4), "malloc");
    ck(cudaMemcpy(d_steps, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice), "upload");
    const int64_t active = counted ? steps[(size_t) ((nq - 1) * k::kStepCount + k::kStepNBid)] + 1 : -1;
    std::vector<int32_t> a((size_t) (nq * cap)), b(a.size());
    auto same = [&](const std::vector<float>& sc) -> int64_t {
        ck(cudaMemcpy(d_scores, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice), "upload");
        ck(cudaMemset(ids_ref, 0xff, a.size() * 4), "memset");
        ck(cudaMemset(ids_new, 0xff, a.size() * 4), "memset");
        k::qsa_block_topk_ref(d_scores, d_steps, nq, max_blocks, cap, s, ids_ref, nullptr);
        k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, ids_new, nullptr, active);
        ck(cudaDeviceSynchronize(), "sync");
        ck(cudaMemcpy(a.data(), ids_ref, a.size() * 4, cudaMemcpyDeviceToHost), "down");
        ck(cudaMemcpy(b.data(), ids_new, b.size() * 4, cudaMemcpyDeviceToHost), "down");
        int64_t n = 0;
        for (int64_t i = 0; i < nq; ++i) {
            const int64_t w = steps[(size_t) (i * k::kStepCount + k::kStepWidth)];
            n += std::equal(a.begin() + i * cap, a.begin() + i * cap + w, b.begin() + i * cap);
        }
        return n;
    };
    const int64_t same_tied = same(tied), same_equal = same(equal), same_cont = same(scores);   // d_scores: continuous
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    auto timed = [&](auto f) {
        ck(cudaEventRecord(e0), "record");
        for (int r = 0; r < reps; ++r) f();
        ck(cudaEventRecord(e1), "record");
        ck(cudaEventSynchronize(e1), "time");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        return ms / (float) reps;
    };
    const float t_ref = timed([&] { k::qsa_block_topk_ref(d_scores, d_steps, nq, max_blocks, cap, s, ids_ref, nullptr); });
    const float t_new = timed([&] { k::qsa_block_topk(d_scores, d_steps, nq, max_blocks, cap, s, ids_new, nullptr, active); });
    ck(cudaEventDestroy(e0), "free event"); ck(cudaEventDestroy(e1), "free event");
    ck(cudaFree(d_steps), "free"); ck(cudaFree(d_scores), "free"); ck(cudaFree(ids_ref), "free"); ck(cudaFree(ids_new), "free");
    const bool ok = same_cont == nq && same_tied == nq && same_equal == nq;
    std::printf("%s context %lld under a capacity of %lld (%lld blocks), %lld queries %s: reference %.3f ms, "
                "dispatched %.3f ms (%.1fx); identical ids: continuous %lld/%lld, 64 levels %lld/%lld, equal scores "
                "%lld/%lld\n", ok ? "PASS" : "FAIL", (long long) ctx, (long long) capacity, (long long) max_blocks,
                (long long) nq, counted ? "with their block count" : "without a block count", t_ref, t_new, t_ref / t_new,
                (long long) same_cont, (long long) nq, (long long) same_tied,
                (long long) nq, (long long) same_equal, (long long) nq);
    return ok;
}
#if defined(STRATA_USE_HIP)
// One graph per arm and query count. All depths and score patterns replay those same graphs and scratch.
bool split_windows(int nq) {
    constexpr int capacity = 262144, reps = 48, samples = 7;
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t stride = capacity / s.idx_block + 2, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t scratch_ints = k::qsa_topk_split_hip_scratch_ints(nq, stride);
    if (scratch_ints <= 0) {
        std::fprintf(stderr, "split disabled: set STRATA_TOPK_SPLIT_HIP=1 and unset STRATA_TOPK_OLD\n");
        return false;
    }
    std::vector<int32_t> steps(nq * k::kStepCount), wide(nq * cap), split(wide.size());
    std::vector<float> random(nq * stride), tied(random.size()), equal(random.size(), 0.25f);
    int32_t *d_steps, *ids[2], *scratch;
    float* d_scores;
    const size_t id_bytes = wide.size() * sizeof(int32_t);
    ck(cudaMalloc(&d_steps, steps.size() * sizeof(int32_t)), "steps");
    ck(cudaMalloc(&d_scores, random.size() * sizeof(float)), "scores");
    for (auto& out : ids) ck(cudaMalloc(&out, id_bytes), "ids");
    ck(cudaMalloc(&scratch, scratch_ints * sizeof(int32_t)), "scratch");

    cudaStream_t stream;
    cudaGraphExec_t exec[2];
    cudaEvent_t start, end;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    ck(cudaEventCreate(&start), "event");
    ck(cudaEventCreate(&end), "event");
    for (int arm = 0; arm < 2; ++arm) {
        cudaGraph_t graph;
        ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
        if (arm == 0)
            k::qsa_block_topk(d_scores, d_steps, nq, stride, cap, s, ids[arm], stream);
        else
            k::qsa_block_topk_long(d_scores, d_steps, nq, stride, cap, s, ids[arm], stream, -1, scratch);
        ck(cudaStreamEndCapture(stream, &graph), "end capture");
        size_t nodes = 0;
        ck(cudaGraphGetNodes(graph, nullptr, &nodes), "graph nodes");
        if (nodes != (arm == 0 ? 1u : 6u)) {
            std::fprintf(stderr, "unexpected %s graph (%zu nodes)\n", arm == 0 ? "wide" : "split", nodes);
            std::exit(2);
        }
        ck(cudaGraphInstantiate(&exec[arm], graph, 0), "instantiate");
        ck(cudaGraphDestroy(graph), "free graph");
    }

    bool ok = true;
    for (const int depth : {8000, 27000, 64000, 105000, 160000, 239000}) {
        // Check both an exact-depth window and one ending three cells later, including at nq=1.
        for (const int ctx : {depth + 3, depth}) {
            fill_case(ctx, nq, capacity, s, stride, steps, random, tied);
            ck(cudaMemcpy(d_steps, steps.data(), steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "upload steps");
            for (const auto* pattern : {&equal, &tied, &random}) {
                ck(cudaMemcpy(d_scores, pattern->data(), pattern->size() * sizeof(float), cudaMemcpyHostToDevice), "upload scores");
                for (int arm = 0; arm < 2; ++arm) {
                    ck(cudaMemsetAsync(ids[arm], arm == 0 ? 0xff : 0xfe, id_bytes, stream), "poison ids");
                    ck(cudaGraphLaunch(exec[arm], stream), "replay");
                }
                ck(cudaStreamSynchronize(stream), "replay sync");
                ck(cudaMemcpy(wide.data(), ids[0], id_bytes, cudaMemcpyDeviceToHost), "read wide");
                ck(cudaMemcpy(split.data(), ids[1], id_bytes, cudaMemcpyDeviceToHost), "read split");
                if (std::memcmp(wide.data(), split.data(), id_bytes) != 0) {
                    const auto i = std::mismatch(wide.begin(), wide.end(), split.begin()).first - wide.begin();
                    std::fprintf(stderr, "FAIL n_kv=%d nq=%d %s row=%lld slot=%lld wide=%d split=%d\n",
                                 ctx, nq, pattern == &random ? "random" : pattern == &tied ? "tied" : "equal",
                                 (long long) (i / cap), (long long) (i % cap), wide[i], split[i]);
                    ok = false;
                }
            }
        }
        // Last replay used random scores at the exact depth. Alternate arm order between samples.
        float us[2][samples];
        for (int r = 0; r < samples; ++r) {
            for (int i = 0; i < 2; ++i) {
                const int arm = (i + r) % 2;
                ck(cudaEventRecord(start, stream), "start");
                for (int j = 0; j < reps; ++j) ck(cudaGraphLaunch(exec[arm], stream), "timed replay");
                ck(cudaEventRecord(end, stream), "end");
                ck(cudaEventSynchronize(end), "timing sync");
                float ms;
                ck(cudaEventElapsedTime(&ms, start, end), "elapsed");
                us[arm][r] = ms * 1000 / reps;
            }
        }
        for (auto& times : us) std::sort(times, times + samples);
        std::printf("n_kv=%d nq=%d wide_us=%.2f split_us=%.2f\n", depth, nq, us[0][samples / 2], us[1][samples / 2]);
    }
    ck(cudaEventDestroy(start), "free event");
    ck(cudaEventDestroy(end), "free event");
    for (auto graph : exec) ck(cudaGraphExecDestroy(graph), "free executable");
    ck(cudaStreamDestroy(stream), "free stream");
    for (auto out : ids) ck(cudaFree(out), "free ids");
    ck(cudaFree(scratch), "free scratch");
    ck(cudaFree(d_scores), "free scores");
    ck(cudaFree(d_steps), "free steps");
    return ok;
}
#endif
}  // namespace

int main(int argc, char** argv) {
#if defined(STRATA_USE_HIP)
    if (argc == 2 && std::strcmp(argv[1], "--split-hip") == 0) {
        int device;
        cudaDeviceProp prop{};
        ck(cudaGetDevice(&device), "device");
        ck(cudaGetDeviceProperties(&prop, device), "device properties");
        if (!k::gfx_arch_is(prop.gcnArchName, "gfx1200") || prop.warpSize != 32) {
            std::printf("SKIP split HIP on %s (wave%d)\n", prop.gcnArchName, prop.warpSize);
            return 77;
        }
        std::printf("%s %s wave%d, cap 262144 cells; median of 7 x 48 graph replays, us/call\n",
                    prop.name, prop.gcnArchName, prop.warpSize);
        bool ok = true;
        for (int nq = 1; nq <= 4; ++nq) ok = split_windows(nq) && ok;
        std::printf("qsa_topk_parity --split-hip: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }
#endif
    if (argc > 1 && std::strcmp(argv[1], "--selftest") == 0) {
        // {context, capacity}: both sides of the register kernel's reach (33,792 blocks = 135,168 cells), short
        // contexts under a long capacity (fewer blocks than the kernel's threads; a prompt batch below the dispatch's
        // 4,608 blocks), and the long contexts themselves
        const int64_t cases[][2] = {{9000, 9000},    {135160, 135160}, {135176, 135176}, {2100, 262144},
                                    {9000, 262144},  {32768, 262144},  {262144, 262144}, {300001, 524288},
                                    {524288, 524288}};
        bool ok = true;
        for (const auto& c : cases) {
            ok = run_case(c[0], 8, 3, c[1], false) && ok;     // a decode window's call
            ok = run_case(c[0], 64, 3, c[1], true) && ok;     // the prompt path's
        }
        std::printf("%s\n", ok ? "qsa_topk_parity: PASS" : "qsa_topk_parity: FAIL");
        return ok ? 0 : 1;
    }
    if (argc < 2) {
        std::fprintf(stderr, "usage: qsa_topk_parity --selftest | CONTEXT [QUERIES=256] [REPS=10] [CAPACITY=CONTEXT] "
                             "[COUNT=1]\n");
        return 2;
    }
    const int64_t ctx = std::atoll(argv[1]);
    const int64_t nq = argc > 2 ? std::atoll(argv[2]) : 256;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 10;
    const int64_t capacity = argc > 4 ? std::atoll(argv[4]) : ctx;
    if (ctx < nq || nq <= 0 || reps <= 0 || capacity < ctx) {
        std::fprintf(stderr, "qsa_topk_parity: CONTEXT >= QUERIES > 0, REPS > 0, CAPACITY >= CONTEXT\n");
        return 2;
    }
    return run_case(ctx, nq, reps, capacity, argc <= 5 || std::atoi(argv[5]) != 0) ? 0 : 1;
}
