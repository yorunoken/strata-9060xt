// Infinity Cache (MALL) read-ahead for the decode window's dense projections, gfx1200.  Links the engine's own kernels.
//   1. each projection cold (its weights last read > 32 MB ago) and hot (cycling under 24 MB): is the time DRAM or the chain?
//   2. the same with a second queue reading the NEXT launches' weights ahead of the main queue.
// Build: rx9060/mall.sh.  Times are graph replays: 2.3 us of launch gap included, the same in every arm.
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
namespace K = strata::kernels;
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(1); } }

// reads [p, p + bytes) once, 128-byte lines, one 16-byte load a line (the line is what the cache fills)
__global__ void touch_kernel(const uint4* __restrict__ p, size_t lines) {
    uint4 a{};
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < lines; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = p[i * 8]; a.x ^= v.x; a.y ^= v.y; a.z ^= v.z; a.w ^= v.w;
    }
    asm volatile("" :: "v"(a.x), "v"(a.y), "v"(a.z), "v"(a.w));
}
// the same lines asked for with RDNA4's s_prefetch_data: 4 KiB an instruction, nothing returned, the wave ends at once
__global__ void spf_kernel(const uint8_t* __restrict__ p, size_t bytes) {
#if defined(__HIP_DEVICE_COMPILE__)
    const size_t pages = (bytes + 4095) / 4096;
    for (size_t i = blockIdx.x; i < pages; i += gridDim.x)
        __builtin_amdgcn_s_prefetch_data((const __attribute__((address_space(4))) void*) (p + i * 4096), 31);
#endif
}
// a latency chain: no DRAM traffic, about n * 1 us (dependent integer work)
__global__ void chain_kernel(int n, int* out) {
    unsigned v = threadIdx.x + 1;
    for (int i = 0; i < n * 360; ++i) v = v * 1664525u + 1013904223u;
    if (v == 7u) out[0] = (int) v;
}
static double graph_us(cudaGraphExec_t g, cudaStream_t s, int reps) {
    cudaEvent_t a, b; ck(cudaEventCreate(&a), "ev"); ck(cudaEventCreate(&b), "ev");
    for (int i = 0; i < reps / 4 + 1; ++i) ck(cudaGraphLaunch(g, s), "launch");
    ck(cudaEventRecord(a, s), "rec");
    for (int i = 0; i < reps; ++i) ck(cudaGraphLaunch(g, s), "launch");
    ck(cudaEventRecord(b, s), "rec"); ck(cudaEventSynchronize(b), "sync");
    float ms = 0; ck(cudaEventElapsedTime(&ms, a, b), "el");
    return ms * 1000.0 / reps;
}
struct Shape { const char* name; int type, n_in, n_out; size_t bytes; };
int main(int argc, char** argv) {
    const int T = argc > 1 ? std::atoi(argv[1]) : 3;
    // ggml types: Q8_0 8, Q4_K 12, Q5_K 13, Q6_K 14, IQ4_XS 23
    const Shape sh[] = {{"qkv IQ4_XS", 23, 2048, 8192, 2048ull * 8192 / 256 * 136}, {"qkv Q4_K", 12, 2048, 8192, 2048ull * 8192 / 256 * 144},
                        {"qkv Q5_K", 13, 2048, 8192, 2048ull * 8192 / 256 * 176}, {"gate Q5_K", 13, 2048, 4096, 2048ull * 4096 / 256 * 176},
                        {"out Q5_K", 13, 4096, 2048, 2048ull * 4096 / 256 * 176}, {"out Q6_K", 14, 4096, 2048, 2048ull * 4096 / 256 * 210},
                        {"shexp Q8_0", 8, 2048, 512, 2048ull * 512 / 32 * 34}, {"shdn Q8_0", 8, 512, 2048, 2048ull * 512 / 32 * 34}};
    cudaStream_t s; ck(cudaStreamCreate(&s), "stream");
    const size_t pool = 512ull << 20; uint8_t* w; ck(cudaMalloc(&w, pool), "w"); 
    { std::vector<uint8_t> h(64 << 20); unsigned r = 1; for (auto& b : h) { r = r * 1664525u + 1013904223u; b = uint8_t(r >> 24) & 0x3f; }
      for (size_t o = 0; o < pool; o += h.size()) ck(cudaMemcpy(w + o, h.data(), h.size(), cudaMemcpyHostToDevice), "up"); }
    uint8_t* x; float* y; ck(cudaMalloc(&x, 16 << 20), "x"); ck(cudaMemset(x, 1, 16 << 20), "x"); ck(cudaMalloc(&y, 16 << 20), "y");
    std::printf("T %d\n", T);
    for (const Shape& q : sh) {
        const size_t stride = (q.bytes + 65535) & ~size_t(65535);
        double t[3];
        for (int arm = 0; arm < 3; ++arm) {   // 0 cold, 1 hot in the Infinity Cache (12-24 MB cycled), 2 hot: one copy
            int copies = arm == 0 ? int(std::min<size_t>(pool / stride, std::max<size_t>(8, (128u << 20) / stride)))
                       : arm == 1 ? std::max(1, int((20u << 20) / stride)) : 1;
            cudaGraph_t g; ck(cudaStreamBeginCapture(s, hipStreamCaptureModeRelaxed), "cap");
            const int n = std::max(copies, 24) / copies * copies;
            for (int i = 0; i < n; ++i) K::native_mmvq(q.type, w + size_t(i % copies) * stride, x, y, q.n_in, q.n_out, T, s);
            ck(cudaStreamEndCapture(s, &g), "end"); cudaGraphExec_t e; ck(hipGraphInstantiateWithFlags(&e, g, 0), "inst");
            t[arm] = graph_us(e, s, 200) / n; ck(cudaGraphExecDestroy(e), "d"); ck(cudaGraphDestroy(g), "d");
        }
        std::printf("%-11s %5.2f MB  cold %6.2f us (%4.0f GB/s)  MALL-hot %6.2f us  L2-hot %6.2f us   floor at 320 GB/s %5.2f\n",
                    q.name, q.bytes / 1e6, t[0], q.bytes / t[0] / 1e3, t[1], t[2], q.bytes / 320e3);
    }
    // read-ahead by s_prefetch_data on the SAME queue: [prefetch of the next weights][chain of c us][projection]
    int* sink; ck(cudaMalloc(&sink, 64), "sink");
    for (const Shape& q : {sh[0], sh[2], sh[4], sh[6]}) {
        const size_t stride = (q.bytes + 65535) & ~size_t(65535);
        const int copies = int(std::min<size_t>(pool / stride, std::max<size_t>(8, (128u << 20) / stride)));
        for (int chain : {2, 5, 10, 20, 40}) {
            double t[4] = {};
            for (int arm = 0; arm < 4; ++arm) {   // 0 nothing, 1 spf 16 waves, 2 spf 64 waves, 3 touch kernel (a full read first)
                cudaGraph_t g; ck(cudaStreamBeginCapture(s, hipStreamCaptureModeRelaxed), "cap");
                for (int i = 0; i < copies; ++i) {
                    const uint8_t* p = w + size_t(i) * stride;
                    if (arm == 3) touch_kernel<<<128, 128, 0, s>>>((const uint4*) p, q.bytes / 128);
                    else spf_kernel<<<arm == 2 ? 64 : 16, 32, 0, s>>>(p, arm == 0 ? 0 : q.bytes);
                    chain_kernel<<<1, 32, 0, s>>>(chain, sink);
                    K::native_mmvq(q.type, p, x, y, q.n_in, q.n_out, T, s);
                }
                ck(cudaStreamEndCapture(s, &g), "end"); cudaGraphExec_t e; ck(hipGraphInstantiateWithFlags(&e, g, 0), "inst");
                t[arm] = graph_us(e, s, 200) / copies; ck(cudaGraphExecDestroy(e), "d"); ck(cudaGraphDestroy(g), "d");
            }
            std::printf("%-11s chain ~%2d us: none %6.2f  s_prefetch x16 %6.2f (%+.2f)  x64 %6.2f (%+.2f)  touch first %6.2f (%+.2f)\n",
                        q.name, chain, t[0], t[1], t[1] - t[0], t[2], t[2] - t[0], t[3], t[3] - t[0]);
        }
    }
    ck(cudaFree(w), "f");
    return 0;
}
