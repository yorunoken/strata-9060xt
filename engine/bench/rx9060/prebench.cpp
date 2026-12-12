// Can DRAM reads for the next projection overlap the compute-bound kernels before it?  A chain of L "layers": FILL compute-only
// launches (~13 us each, like the hyper-connection reads), then the flat qkv + gate projection on weights last read > 32 MB ago.
//   base    nothing                      hot     every layer reads the same weights (the limit of a perfect prefetch)
//   queue W a kernel of W waves on a second stream, running for the whole chain: it polls the layer counter that the chain's first
//           launch writes and reads the layer's weights into the 32 MB cache
//   carry W the filler launches bring W extra waves each, which read their share of the weights (no second queue)
//   side W  beside every filler a launch of W waves that asks for its share with s_prefetch_data and ends; sideld W: with plain loads.
//           These only overlap the filler when their packets' barrier bit is cleared, which HIP cannot do: run under the packet hook,
//           LD_PRELOAD=aqlhook.so AQLH_NOBAR=side_prefetch,side_load (aqlhook.cpp here).  Without it they show the cost alone.
// Every arm's projection output is compared with base's.   build: fb.sh prebench (links libstrata_kernels.a)
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include "../../src/kernels/cuda/mmvq_flat.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
namespace FL = strata::kernels::flat;
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(1); } }

// reads [from, to) of b, one dword every STRIDE bytes, lanes side by side, 8 loads in flight a wave; the values are dropped
constexpr uint32_t STRIDE = 128;
__device__ __forceinline__ void touch(const uint8_t* b, uint32_t bytes, uint32_t wave, uint32_t waves, uint32_t lane) {
    constexpr uint32_t CH = 32 * STRIDE;
    uint32_t acc = 0;
    for (uint32_t c = wave; c * CH < bytes; c += 8 * waves) {
        uint32_t v[8];
#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) { const uint32_t o = (c + j * waves) * CH + lane * STRIDE; v[j] = o < bytes ? FL::ld32(b, o) : 0u; }
#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) acc ^= v[j];
    }
    asm volatile("" : : "v"(acc));
}
// the compute-only filler; its first `pw` groups read piece `piece` of `pieces` of the next weights instead
__global__ void filler(float* a, int loops, int* progress, int layer, const uint8_t* pf, uint32_t bytes, uint32_t pw, uint32_t piece, uint32_t pieces) {
    const uint32_t b = blockIdx.x;
    if (b < pw) {
        const uint32_t part = (bytes / pieces + 4095) & ~4095u, from = piece * part;
        if (from < bytes) touch(pf + from, min(part, bytes - from), b * 8 + threadIdx.x / 32, pw * 8, threadIdx.x & 31);
        return;
    }
    if (progress && b == pw && threadIdx.x == 0) atomicExch(progress, layer + 1);
    const uint32_t t = (b - pw) * 256 + threadIdx.x;
    float x = a[t];
    for (int k = 0; k < loops; ++k) x = x * 0.999f + 0.5f;
    a[t] = x;
}
// piece `piece` of `pieces` of the weights, 4 KiB an instruction; nothing comes back to the wave
__global__ void side_prefetch(const uint8_t* pf, uint32_t bytes, uint32_t waves, uint32_t piece, uint32_t pieces) {
    const uint32_t part = (bytes / pieces + 4095) & ~4095u, from = piece * part, to = min(from + part, bytes);
    for (uint32_t o = from + blockIdx.x * 4096u; o < to; o += waves * 4096u)
        __builtin_amdgcn_s_prefetch_data((const __attribute__((address_space(4))) void*) (pf + o), 31);
}
__global__ void side_load(const uint8_t* pf, uint32_t bytes, uint32_t waves, uint32_t piece, uint32_t pieces) {
    const uint32_t part = (bytes / pieces + 4095) & ~4095u, from = piece * part;
    if (from < bytes) touch(pf + from, min(part, bytes - from), blockIdx.x, waves, threadIdx.x);
}
// the background prefetcher: one wave a group.  `n` layers; gives up after a bounded number of polls (it can never hang the card)
__global__ void ahead(const uint8_t* const* w, uint32_t bytes, int n, const int* progress, uint32_t waves, int* late) {
    const uint32_t wave = blockIdx.x, lane = threadIdx.x;
    for (int l = 0; l < n; ++l) {
        int p = 0;
        for (int i = 0; i < 4000; ++i) {
            p = __atomic_load_n(progress, __ATOMIC_RELAXED);
            if (p > l) break;
            __builtin_amdgcn_s_sleep(4);
        }
        if (p <= l) return;
        if (p > l + 1) { if (wave == 0 && lane == 0) atomicAdd(late, 1); continue; }
        touch(w[l], bytes, wave, waves, lane);
    }
}
static uint16_t half_of(float f) { _Float16 h = (_Float16) f; uint16_t u; std::memcpy(&u, &h, 2); return u; }
int main(int argc, char** argv) {
    const int L = 24, FILL = argc > 1 ? std::atoi(argv[1]) : 5, loops = argc > 2 ? std::atoi(argv[2]) : 900, NC = 3, R = 6;
    const int n_in = 2048, n_out = 8192 + 4096;
    const size_t bytes = size_t(n_in) / 256 * n_out * 144, stride = (bytes + 65535) & ~size_t(65535);   // Q4_K qkv + gate
    cudaStream_t s, s2; ck(cudaStreamCreate(&s), "s"); ck(cudaStreamCreate(&s2), "s2");
    uint8_t* w; ck(cudaMalloc(&w, stride * L), "w"); uint8_t* x; ck(cudaMalloc(&x, 1 << 20), "x");
    float *y, *a; ck(cudaMalloc(&y, size_t(NC) * n_out * 4), "y"); ck(cudaMalloc(&a, 64 << 20), "a"); ck(cudaMemset(a, 0, 64 << 20), "a");
    int* prog; ck(cudaMalloc(&prog, 4096), "p"); int* late = prog + 512;
    std::mt19937 rng(7);
    { std::vector<uint8_t> h(bytes); std::uniform_real_distribution<float> u(-0.01f, 0.01f);
      for (int l = 0; l < L; ++l) {
          for (size_t i = 0; i + 4 <= bytes; i += 4) { const uint32_t r = rng(); std::memcpy(&h[i], &r, 4); }
          for (size_t b = 0; b < bytes / 144; ++b) { uint16_t d = half_of(u(rng)), m = half_of(u(rng)); std::memcpy(&h[b * 144], &d, 2); std::memcpy(&h[b * 144 + 2], &m, 2); }
          ck(cudaMemcpy(w + l * stride, h.data(), bytes, cudaMemcpyHostToDevice), "w"); } }
    { std::vector<uint8_t> h(NC * n_in / 32 * 36); std::uniform_real_distribution<float> u(0.001f, 0.2f);
      for (size_t b = 0; b < h.size() / 36; ++b) { uint16_t d = half_of(u(rng)), z = half_of(u(rng)); std::memcpy(&h[b * 36], &d, 2); std::memcpy(&h[b * 36 + 2], &z, 2);
          for (int i = 0; i < 32; ++i) h[b * 36 + 4 + i] = (uint8_t) (int8_t) (int(rng() % 255) - 127); }
      ck(cudaMemcpy(x, h.data(), h.size(), cudaMemcpyHostToDevice), "x"); }
    std::vector<const uint8_t*> tab(L); for (int l = 0; l < L; ++l) tab[l] = w + l * stride;
    const uint8_t** dt; ck(cudaMalloc(&dt, L * 8), "t"); ck(cudaMemcpy(dt, tab.data(), L * 8, cudaMemcpyHostToDevice), "t");
    enum { BASE, HOT, QUEUE, CARRY, FILLONLY, SIDE, SIDELD };
    std::vector<float> ref(size_t(NC) * n_out), got(ref.size());
    auto arm = [&](int kind, int W) {
        cudaGraph_t g; ck(cudaStreamBeginCapture(s, hipStreamCaptureModeRelaxed), "cap");
        for (int l = 0; l < L; ++l) {
            const uint8_t* p = w + (kind == HOT ? 0 : l) * stride;
            for (int f = 0; f < FILL; ++f) {
                const unsigned pw = kind == CARRY ? W / 8 : 0;
                filler<<<256 + pw, 256, 0, s>>>(a, loops, f == 0 ? prog : nullptr, l, p, (uint32_t) bytes, pw, f, FILL);
                if (kind == SIDE) side_prefetch<<<W, 32, 0, s>>>(p, (uint32_t) bytes, W, f, FILL);
                if (kind == SIDELD) side_load<<<W, 32, 0, s>>>(p, (uint32_t) bytes, W, f, FILL);
            }
            if (kind != FILLONLY) FL::mmvq_flat_kernel<FL::Q45K<false>, 3, 6><<<(n_out + R - 1) / R + 1, 32, 0, s>>>(p, x, y, n_in, n_out, nullptr, nullptr, 0);
        }
        ck(cudaStreamEndCapture(s, &g), "end"); cudaGraphExec_t e; ck(hipGraphInstantiateWithFlags(&e, g, 0), "inst");
        std::vector<double> t;
        ck(cudaMemset(late, 0, 4), "m");
        for (int rep = 0; rep < 40; ++rep) {
            ck(cudaMemset(prog, 0, 4), "m"); ck(cudaDeviceSynchronize(), "sync");
            cudaEvent_t e0, e1; ck(cudaEventCreate(&e0), "ev"); ck(cudaEventCreate(&e1), "ev");
            if (kind == QUEUE) { ahead<<<W, 32, 0, s2>>>(dt, (uint32_t) bytes, L, prog, W, late); ck(cudaStreamQuery(s2) == cudaErrorNotReady ? cudaSuccess : cudaGetLastError(), "q"); }
            ck(cudaEventRecord(e0, s), "r"); ck(cudaGraphLaunch(e, s), "l"); ck(cudaEventRecord(e1, s), "r"); ck(cudaEventSynchronize(e1), "s");
            float ms; ck(cudaEventElapsedTime(&ms, e0, e1), "el"); t.push_back(ms * 1000.0 / L); cudaEventDestroy(e0); cudaEventDestroy(e1);
            ck(cudaDeviceSynchronize(), "sync");
        }
        long diff = 0;
        if (kind != FILLONLY && kind != HOT) { ck(cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost), "c"); if (kind == BASE) ref = got; else for (size_t i = 0; i < got.size(); ++i) diff += std::memcmp(&ref[i], &got[i], 4) != 0; }
        int lt; ck(cudaMemcpy(&lt, late, 4, cudaMemcpyDeviceToHost), "c");
        ck(cudaGraphExecDestroy(e), "d"); ck(cudaGraphDestroy(g), "d"); std::sort(t.begin(), t.end());
        static const char* nm[] = {"base", "hot", "queue", "carry", "fill only", "side", "sideld"};
        std::printf("%-10s W %4d  %7.2f us a layer (p25 %7.2f, p75 %7.2f)  differ %ld  late %d\n", nm[kind], W, t[t.size() / 2], t[t.size() / 4], t[t.size() * 3 / 4], diff, lt);
        std::fflush(stdout);
    };
    std::printf("%d layers, %d fillers x %d loops, %.1f MB a projection\n", L, FILL, loops, bytes / 1e6);
    for (int rep = 0; rep < 2; ++rep) {
        arm(FILLONLY, 0); arm(BASE, 0); arm(HOT, 0);
        for (int W : {16, 32, 64, 128, 256}) arm(QUEUE, W);
        for (int W : {64, 128, 256, 512}) arm(CARRY, W);
        for (int W : {16, 64, 256}) arm(SIDE, W);
        for (int W : {64, 256}) arm(SIDELD, W);
    }
}
