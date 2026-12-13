// GDN decode-window bench (no engine), q4_lite shapes (32 value heads of 128, 16 key heads, 30 GDN layers).
//   gdnbench T [keep]     times the window step of 30 layers, the batched commit, and one window's GDN work with the
//                         commit and with STRATA_GDN_FOLD's (stash + fold steps); each a graph over 30 distinct layer
//                         states (60 MB: past the 32 MB Infinity Cache), replayed
//   gdnbench --parity     commit + step against fold (stash + step) and flush, bytes compared: state, outputs, q8_1
// Switches (STRATA_GDN_SPLIT, ...) come from the environment. Build: rx9060/batch119.sh.
#include "strata/kernels/verify_kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(1); } }

constexpr int S = 128, HK = 16, HV = 32, C = 2 * HK * S + HV * S, ZV = HV * S, MT = 8;
constexpr size_t ST = (size_t) S * HV * S, ST_F = ST + (size_t) C * 3;   // a layer: the state, then its conv history
constexpr size_t XQ_ROW = (size_t) ZV / 32 * 36;                         // a row's q8_1 image

struct Bufs {
    int L;
    float *state, *ref, *hw, *qkv, *gate, *beta, *z, *gamma, *y, *y2;
    uint8_t *xq, *xq2;
    int32_t* keep;
    K::GdnFold fold;
    explicit Bufs(int L_) : L(L_) {
        ck(cudaMalloc(&state, L * ST_F * 4), "state"); ck(cudaMalloc(&ref, L * ST_F * 4), "ref");
        ck(cudaMalloc(&hw, (size_t) L * MT * C * 4), "h"); ck(cudaMalloc(&qkv, (size_t) L * MT * C * 4), "qkv");
        ck(cudaMalloc(&gate, (size_t) L * MT * HV * 4), "gate"); ck(cudaMalloc(&beta, (size_t) L * MT * HV * 4), "beta");
        ck(cudaMalloc(&z, (size_t) MT * ZV * 4), "z"); ck(cudaMalloc(&gamma, S * 4), "gamma");
        ck(cudaMalloc(&y, (size_t) L * MT * ZV * 4), "y"); ck(cudaMalloc(&y2, (size_t) L * MT * ZV * 4), "y2");
        ck(cudaMalloc(&xq, (size_t) L * MT * XQ_ROW), "xq"); ck(cudaMalloc(&xq2, (size_t) L * MT * XQ_ROW), "xq2");
        ck(cudaMemset(y, 0, (size_t) L * MT * ZV * 4), "z"); ck(cudaMemset(y2, 0, (size_t) L * MT * ZV * 4), "z");
        ck(cudaMemset(xq, 0, (size_t) L * MT * XQ_ROW), "z"); ck(cudaMemset(xq2, 0, (size_t) L * MT * XQ_ROW), "z");
        ck(cudaMalloc(&keep, 16), "keep");
        ck(cudaMalloc(&fold.h, (size_t) L * MT * C * 4), "fold h");
        ck(cudaMalloc(&fold.gate, (size_t) L * MT * HV * 4), "fold gate"); ck(cudaMalloc(&fold.beta, (size_t) L * MT * HV * 4), "fold beta");
        ck(cudaMalloc(&fold.n, L * 4), "fold n"); ck(cudaMalloc(&fold.arrive, L * 4), "fold arrive");
        ck(cudaMemset(fold.n, 0, L * 4), "z"); ck(cudaMemset(fold.arrive, 0, L * 4), "z");
    }
    K::GdnFold layer(int l) const {
        K::GdnFold f = fold;
        f.h += (size_t) l * MT * C; f.gate += (size_t) l * MT * HV; f.beta += (size_t) l * MT * HV; f.n += l; f.arrive += l;
        return f;
    }
};

static std::mt19937 rng(5);
static void fill(float* p, size_t n, float lo, float hi) {
    std::vector<float> v(n); std::uniform_real_distribution<float> d(lo, hi);
    for (auto& x : v) x = d(rng);
    ck(cudaMemcpy(p, v.data(), n * 4, cudaMemcpyHostToDevice), "fill");
}
static void rows(Bufs& b) {   // one window's rows (the h buffer a window's conv writes; gate, beta, z, the conv's qkv)
    fill(b.hw, (size_t) b.L * MT * C, -0.2f, 0.2f); fill(b.qkv, (size_t) b.L * MT * C, -1, 1);
    fill(b.gate, (size_t) b.L * MT * HV, -2.f, -0.1f); fill(b.beta, (size_t) b.L * MT * HV, 0.1f, 0.9f);
    fill(b.z, (size_t) MT * ZV, -1, 1);
}
static void commit(Bufs& b, float* st, cudaStream_t s) {
    if (!K::gdn_commit_layers(st, (int64_t) ST_F, (int64_t) ST, b.qkv, (int64_t) MT * C, b.hw, (int64_t) MT * C, b.gate, b.beta,
                              (int64_t) MT * HV, C, HK, HV, MT, b.L, b.keep, s)) { std::printf("gdn_commit_layers refused\n"); std::exit(1); }
}
static void fold_commit(Bufs& b, float* st, cudaStream_t s) {
    if (!K::gdn_fold_commit_layers(st, (int64_t) ST_F, (int64_t) ST, b.qkv, (int64_t) MT * C, b.hw, (int64_t) MT * C, b.gate, b.beta,
                                   (int64_t) MT * HV, C, HK, HV, MT, b.L, b.keep, b.fold, s)) { std::printf("gdn_fold_commit_layers refused\n"); std::exit(1); }
}
// the window's step on every layer (outputs to y / xq, or with `second` to y2 / xq2)
static void steps(Bufs& b, float* st, int T, const int32_t* n_keep, bool q, bool fold, bool second, cudaStream_t s) {
    for (int l = 0; l < b.L; ++l) {
        const K::GdnFold f = b.layer(l);
        K::gdn_step_norm_multi(st + l * ST_F, b.hw + (size_t) l * MT * C, C, b.gate + (size_t) l * MT * HV, b.beta + (size_t) l * MT * HV,
                               b.z, b.gamma, 1e-6f, (second ? b.y2 : b.y) + (size_t) l * MT * ZV, HK, HV, T, n_keep, s, 0,
                               q ? (void*) ((second ? b.xq2 : b.xq) + (size_t) l * MT * XQ_ROW) : nullptr, fold ? &f : nullptr);
    }
}
static bool same(const void* a, const void* b, size_t n, const char* what, int T, int k, bool q) {
    std::vector<uint8_t> x(n), y(n);
    ck(cudaMemcpy(x.data(), a, n, cudaMemcpyDeviceToHost), "cmp"); ck(cudaMemcpy(y.data(), b, n, cudaMemcpyDeviceToHost), "cmp");
    if (std::memcmp(x.data(), y.data(), n) == 0) return true;
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) d += x[i] != y[i];
    std::printf("  DIFF %s T%d keep %d q8 %d: %zu of %zu bytes\n", what, T, k, (int) q, d, n);
    return false;
}

static int parity() {
    Bufs b(3);
    fill(b.gamma, S, 0.5f, 1.5f);
    const int32_t one = 1;
    int32_t* one_d;
    ck(cudaMalloc(&one_d, 4), "one"); ck(cudaMemcpy(one_d, &one, 4, cudaMemcpyHostToDevice), "one");
    int cases = 0, bad = 0;
    const size_t SB = b.L * ST_F * 4, YB = (size_t) b.L * MT * ZV * 4, QB = (size_t) b.L * MT * XQ_ROW;
    auto start = [&](unsigned seed, float* st) {   // both runs from the same random state and rows
        rng.seed(seed);
        fill(st, (size_t) b.L * ST_F, -0.1f, 0.1f);
    };
    for (int T = 1; T <= MT; ++T)
        for (int k = 1; k <= MT; ++k)
            for (int q = 0; q < 2; ++q) {
                const unsigned seed = 1000u * T + 10u * k + q;
                ck(cudaMemcpy(b.keep, &k, 4, cudaMemcpyHostToDevice), "keep");
                // the reference: commit, then the next window's rows (its conv overwrote h) and its step from the committed state
                start(seed, b.ref);
                rows(b); commit(b, b.ref, 0); rows(b); steps(b, b.ref, T, nullptr, q, false, false, 0);
                // the fold: stash, the same next window, its step with the fold
                start(seed, b.state);
                rows(b); fold_commit(b, b.state, 0); rows(b); steps(b, b.state, T, nullptr, q, true, true, 0);
                ck(cudaDeviceSynchronize(), "parity run");
                bool ok = same(b.ref, b.state, SB, "state", T, k, q) && same(b.y, b.y2, YB, "y", T, k, q) &&
                          (!q || same(b.xq, b.xq2, QB, "xq", T, k, q));
                // consumed once: the same window again with the fold changes nothing and gives the same outputs
                steps(b, b.state, T, nullptr, q, true, true, 0);
                ck(cudaDeviceSynchronize(), "parity rerun");
                ok = ok && same(b.ref, b.state, SB, "state (rerun)", T, k, q) && same(b.y, b.y2, YB, "y (rerun)", T, k, q);
                ++cases; bad += !ok;
                if (T == 1) {   // a self-committing one-row window: pending rows, then its row, the state written after both
                    start(seed + 7, b.ref);
                    rows(b); commit(b, b.ref, 0); rows(b); steps(b, b.ref, 1, one_d, q, false, false, 0);
                    start(seed + 7, b.state);
                    rows(b); fold_commit(b, b.state, 0); rows(b); steps(b, b.state, 1, one_d, q, true, true, 0);
                    ck(cudaDeviceSynchronize(), "parity self");
                    const bool ok2 = same(b.ref, b.state, SB, "state (self-commit)", T, k, q) && same(b.y, b.y2, YB, "y (self-commit)", T, k, q) &&
                                     (!q || same(b.xq, b.xq2, QB, "xq (self-commit)", T, k, q));
                    ++cases; bad += !ok2;
                }
                if (T == 1 && q == 0) {   // the flush: stash, then gdn_fold_flush_layers (twice: the second a no-op), against the commit
                    start(seed + 13, b.ref);
                    rows(b); commit(b, b.ref, 0);
                    start(seed + 13, b.state);
                    rows(b); fold_commit(b, b.state, 0);
                    K::gdn_fold_flush_layers(b.state, (int64_t) ST_F, b.fold, C, HK, HV, MT, b.L, 0);
                    K::gdn_fold_flush_layers(b.state, (int64_t) ST_F, b.fold, C, HK, HV, MT, b.L, 0);
                    ck(cudaDeviceSynchronize(), "parity flush");
                    const bool ok3 = same(b.ref, b.state, SB, "state (flush)", T, k, 0);
                    ++cases; bad += !ok3;
                }
            }
    std::printf("fold parity: %d of %d cases bitwise (T 1-%d, keep 1-%d, q8_1 off/on, self-commit, flush)\n", cases - bad, cases, MT, MT);
    return bad ? 1 : 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--parity") == 0) return parity();
    const int T = argc > 1 ? std::atoi(argv[1]) : 3;
    const int keep = argc > 2 ? std::atoi(argv[2]) : 2;
    Bufs b(30);
    fill(b.state, b.L * ST_F, -0.1f, 0.1f); fill(b.gamma, S, 0.5f, 1.5f); rows(b);
    ck(cudaMemcpy(b.keep, &keep, 4, cudaMemcpyHostToDevice), "keep");
    cudaStream_t st;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");
    auto timed = [&](const char* name, auto body) {
        cudaGraph_t g;
        cudaGraphExec_t ge;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
        body();
        ck(cudaStreamEndCapture(st, &g), "end capture");
        ck(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "instantiate");
        cudaEvent_t a, e;
        cudaEventCreate(&a); cudaEventCreate(&e);
        for (int i = 0; i < 300; ++i) ck(cudaGraphLaunch(ge, st), "warm");   // the memory clock ramps up
        ck(cudaStreamSynchronize(st), "warm sync");
        float best = 1e9f;
        for (int r = 0; r < 7; ++r) {
            ck(cudaEventRecord(a, st), "a");
            for (int i = 0; i < 40; ++i) ck(cudaGraphLaunch(ge, st), "replay");
            ck(cudaEventRecord(e, st), "b"); ck(cudaEventSynchronize(e), "sync");
            float ms;
            cudaEventElapsedTime(&ms, a, e);
            best = std::min(best, ms * 1000.f / 40.f);
        }
        std::printf("%-34s T%d keep %d  %8.1f us a graph (best of 7)\n", name, T, keep, best);
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    };
    timed("window step (30 layers)", [&] { steps(b, b.state, T, nullptr, false, false, false, st); });
    timed("batched commit", [&] { commit(b, b.state, st); });
    timed("commit + window step", [&] { commit(b, b.state, st); steps(b, b.state, T, nullptr, false, false, false, st); });
    timed("fold: stash + window fold step", [&] { fold_commit(b, b.state, st); steps(b, b.state, T, nullptr, false, true, false, st); });
    timed("fold step, nothing pending", [&] { steps(b, b.state, T, nullptr, false, true, false, st); });
    return 0;
}
