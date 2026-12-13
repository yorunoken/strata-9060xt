// The flat-in-columns projection kernels (src/kernels/cuda/mmvq_flat.cuh) against native_mmvq's: every output bit and the time,
// cold (weights last read > 32 MB ago) and hot, 1-8 columns.  --check compares the bits only; every
// case runs as one matrix and as two (mmvq_flat2's form: the rows split inside a wave, each part with its own weights and output).
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include "../../src/kernels/cuda/mmvq_flat.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
namespace K = strata::kernels; namespace FL = strata::kernels::flat;
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(1); } }
static bool g_split = false;
template <class F, int NC, int R> static void go(const void* w, const void* x, float* y, int n_in, int n_out, cudaStream_t s) {
    const unsigned blocks = unsigned((n_out + R - 1) / R) + 1;
    const int n1 = g_split ? n_out * 2 / 3 + 1 : n_out, n2 = n_out - n1;   // y holds part one's NC columns, then part two's
    FL::mmvq_flat_kernel<F, NC, R><<<blocks, 32, 0, s>>>((const uint8_t*) w, (const uint8_t*) x, y, n_in, n1,
                                                         (const uint8_t*) w + size_t(n1) * (n_in / F::DIV) * F::S, y + size_t(NC) * n1, n2);
}
template <class F, int NC> static bool byR(int R, const void* w, const void* x, float* y, int n_in, int n_out, cudaStream_t s) {
    switch (R) {
    case 2: go<F, NC, 2>(w, x, y, n_in, n_out, s); return true;
    case 4: if constexpr (NC * 4 <= 32) { go<F, NC, 4>(w, x, y, n_in, n_out, s); return true; } return false;
    case 6: if constexpr (NC * 6 <= 32) { go<F, NC, 6>(w, x, y, n_in, n_out, s); return true; } return false;
    case 8: if constexpr (NC * 8 <= 32) { go<F, NC, 8>(w, x, y, n_in, n_out, s); return true; } return false;
    }
    return false;
}
template <class F> static bool byNC(int nc, int R, const void* w, const void* x, float* y, int n_in, int n_out, cudaStream_t s) {
    switch (nc) {
    case 1: return byR<F, 1>(R, w, x, y, n_in, n_out, s);
    case 2: return byR<F, 2>(R, w, x, y, n_in, n_out, s);
    case 3: return byR<F, 3>(R, w, x, y, n_in, n_out, s);
    case 4: return byR<F, 4>(R, w, x, y, n_in, n_out, s);
    case 5: return byR<F, 5>(R, w, x, y, n_in, n_out, s);
    case 6: return byR<F, 6>(R, w, x, y, n_in, n_out, s);
    case 7: return byR<F, 7>(R, w, x, y, n_in, n_out, s);
    case 8: return byR<F, 8>(R, w, x, y, n_in, n_out, s);
    }
    return false;
}
static bool flat(int type, int nc, int R, const void* w, const void* x, float* y, int n_in, int n_out, cudaStream_t s) {
    switch (type) {
    case 23: return byNC<FL::IQ4XS>(nc, R, w, x, y, n_in, n_out, s);
    case 12: return byNC<FL::Q45K<false>>(nc, R, w, x, y, n_in, n_out, s);
    case 13: return byNC<FL::Q45K<true>>(nc, R, w, x, y, n_in, n_out, s);
    case 14: return byNC<FL::Q6K>(nc, R, w, x, y, n_in, n_out, s);
    case 8: return byNC<FL::Q80>(nc, R, w, x, y, n_in, n_out, s);
    }
    return false;
}
static double graph_us(cudaGraphExec_t g, cudaStream_t s, int reps) {
    cudaEvent_t a, b; ck(cudaEventCreate(&a), "ev"); ck(cudaEventCreate(&b), "ev");
    for (int i = 0; i < reps / 4 + 1; ++i) ck(cudaGraphLaunch(g, s), "launch");
    ck(cudaEventRecord(a, s), "rec");
    for (int i = 0; i < reps; ++i) ck(cudaGraphLaunch(g, s), "launch");
    ck(cudaEventRecord(b, s), "rec"); ck(cudaEventSynchronize(b), "sync");
    float ms = 0; ck(cudaEventElapsedTime(&ms, a, b), "el"); cudaEventDestroy(a); cudaEventDestroy(b);
    return ms * 1000.0 / reps;
}
struct Shape { const char* name; int type, n_in, n_out; size_t bs, dv; };
static uint16_t half_of(float f) { _Float16 h = (_Float16) f; uint16_t u; std::memcpy(&u, &h, 2); return u; }
int main(int argc, char** argv) {
    setenv("STRATA_MMVQ_FLAT", "0", 1);   // native_mmvq is the reference; --check turns it on for mmvq_flat2
    const bool check = argc > 1 && !std::strcmp(argv[1], "--check");
    const Shape sh[] = {{"qkv IQ4_XS", 23, 2048, 8192, 136, 256}, {"qkv Q4_K", 12, 2048, 8192, 144, 256}, {"qkv Q5_K", 13, 2048, 8192, 176, 256},
                        {"gate Q5_K", 13, 2048, 4096, 176, 256}, {"out Q5_K", 13, 4096, 2048, 176, 256}, {"out Q6_K", 14, 4096, 2048, 210, 256},
                        {"sh Q8_0", 8, 2048, 512, 34, 32}, {"shdn Q8_0", 8, 512, 2048, 34, 32}};
    cudaStream_t s; ck(cudaStreamCreate(&s), "stream");
    const size_t pool = 256ull << 20; uint8_t* w; ck(cudaMalloc(&w, pool), "w");
    uint8_t* x; float *y, *y2; ck(cudaMalloc(&x, 16 << 20), "x"); ck(cudaMalloc(&y, 1 << 20), "y"); ck(cudaMalloc(&y2, 1 << 20), "y");
    std::mt19937 rng(7);
    { // q8_1 columns: real scales, sums as the quantizer writes them (the s half is not read by these formats)
        std::vector<uint8_t> h(8 * 4096 / 32 * 36); std::uniform_real_distribution<float> u(0.001f, 0.2f);
        for (size_t b = 0; b < h.size() / 36; ++b) { uint16_t d = half_of(u(rng)), z = half_of(u(rng)); std::memcpy(&h[b * 36], &d, 2); std::memcpy(&h[b * 36 + 2], &z, 2);
            for (int i = 0; i < 32; ++i) h[b * 36 + 4 + i] = (uint8_t) (int8_t) (int(rng() % 255) - 127); }
        ck(cudaMemcpy(x, h.data(), h.size(), cudaMemcpyHostToDevice), "x"); }
    long bad = 0, total = 0;
    for (const Shape& q : sh) {
        const size_t bytes = size_t(q.n_in) / q.dv * q.n_out * q.bs, stride = (bytes + 65535) & ~size_t(65535);
        const int copies = int(std::min<size_t>(pool / stride, std::max<size_t>(8, (128u << 20) / stride)));
        std::vector<uint8_t> h(bytes); for (size_t i = 0; i + 4 <= bytes; i += 4) { const uint32_t r = rng(); std::memcpy(&h[i], &r, 4); }
        std::uniform_real_distribution<float> u(-0.01f, 0.01f);
        for (size_t b = 0; b < bytes / q.bs; ++b) { uint16_t d = half_of(u(rng)), m = half_of(u(rng)); uint8_t* B = &h[b * q.bs];
            if (q.type == 14) std::memcpy(B + 208, &d, 2); else { std::memcpy(B, &d, 2); if (q.type == 12 || q.type == 13) std::memcpy(B + 2, &m, 2); } }
        for (int c = 0; c < copies; ++c) ck(cudaMemcpy(w + c * stride, h.data(), bytes, cudaMemcpyHostToDevice), "w");
        for (int T : {1, 2, 3, 4, 5, 6, 7, 8}) {
            std::vector<float> a(size_t(T) * q.n_out), b(a.size());
            K::native_mmvq(q.type, w, x, y, q.n_in, q.n_out, T, s); ck(cudaMemcpyAsync(a.data(), y, a.size() * 4, cudaMemcpyDeviceToHost, s), "c"); ck(cudaStreamSynchronize(s), "s");
            for (int R : {2, 4, 6, 8}) for (int split = 0; split < 2; ++split) {
                g_split = split != 0; const int n1 = split ? q.n_out * 2 / 3 + 1 : q.n_out;
                ck(cudaMemset(y2, 0xff, a.size() * 4), "m");
                if (!flat(q.type, T, R, w, x, y2, q.n_in, q.n_out, s)) continue;
                ck(cudaMemcpyAsync(b.data(), y2, a.size() * 4, cudaMemcpyDeviceToHost, s), "c"); ck(cudaStreamSynchronize(s), "s");
                long d = 0;
                for (size_t i = 0; i < a.size(); ++i) {
                    const int c = int(i / q.n_out), r = int(i % q.n_out);
                    const size_t at = r < n1 ? size_t(c) * n1 + r : size_t(T) * n1 + size_t(c) * (q.n_out - n1) + (r - n1);
                    d += std::memcmp(&a[i], &b[at], 4) != 0;
                }
                bad += d; total += long(a.size());
                if (d) std::printf("%-11s T %d R %d split %d: %ld of %zu differ, first %g vs %g\n", q.name, T, R, split, d, a.size(), a[0], b[0]);
            }
        }
        g_split = false;
        if (check) continue;
        for (int T : {2, 3, 4, 5, 6, 8}) {
            std::printf("%-11s %5.2f MB T %d ", q.name, bytes / 1e6, T);
            for (int R : {0, 2, 4, 6, 8}) {
                double t[2]; bool ok = true;
                for (int hot = 0; hot < 2; ++hot) {
                    const int cp = hot ? 1 : copies, n = hot ? 24 : copies;
                    cudaGraph_t g; ck(cudaStreamBeginCapture(s, hipStreamCaptureModeRelaxed), "cap");
                    for (int i = 0; i < n; ++i) {
                        const uint8_t* p = w + size_t(i % cp) * stride;
                        if (R == 0) K::native_mmvq(q.type, p, x, y, q.n_in, q.n_out, T, s); else ok = flat(q.type, T, R, p, x, y, q.n_in, q.n_out, s);
                    }
                    ck(cudaStreamEndCapture(s, &g), "end");
                    if (ok) { cudaGraphExec_t e; ck(hipGraphInstantiateWithFlags(&e, g, 0), "inst"); t[hot] = graph_us(e, s, 60) / n; ck(cudaGraphExecDestroy(e), "d"); }
                    ck(cudaGraphDestroy(g), "d");
                }
                if (ok) std::printf("  %s%d %6.2f/%6.2f", R == 0 ? "base" : "R", R, t[0], t[1]);
            }
            std::printf("\n"); std::fflush(stdout);
        }
    }
    std::printf("%ld of %ld outputs differ\n", bad, total);
    return bad != 0;
}
