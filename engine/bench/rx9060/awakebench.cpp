// Does the card run a chain of short launches slower than it can?  One graph of N compute-only launches, timed alone and with a background
// kernel of W sleeping waves on a second queue (no memory traffic, no arithmetic).  usage: awakebench   build: fb.sh awakebench
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <atomic>
#include <vector>
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(1); } }
__global__ void work(float* a, int loops) {
    const uint32_t t = blockIdx.x * 256 + threadIdx.x;
    float x = a[t];
    for (int k = 0; k < loops; ++k) x = x * 0.999f + 0.5f;
    a[t] = x;
}
// sleeps until *stop is set, at most `polls` times (~0.1 s), so it can never hold the card
__global__ void awake(const int* stop, int polls) {
    for (int i = 0; i < polls; ++i) { if (__atomic_load_n(stop, __ATOMIC_RELAXED)) return; __builtin_amdgcn_s_sleep(64); }
}
static double sclk() {   // MHz now, from the driver
    static std::string p; if (p.empty()) for (int c = 0; c < 4; ++c) for (int h = 0; h < 12; ++h) { const std::string q = "/sys/class/drm/card" + std::to_string(c) + "/device/hwmon/hwmon" + std::to_string(h) + "/freq1_input";
        std::ifstream f(q), v("/sys/class/drm/card" + std::to_string(c) + "/device/mem_info_vram_total"); double b = 0; v >> b; if (f && b > 8e9) p = q; }
    std::ifstream f(p); double v = 0; f >> v; return v / 1e6;
}
int main() {
    cudaStream_t s, s2; ck(cudaStreamCreate(&s), "s"); ck(cudaStreamCreate(&s2), "s2");
    float* a; ck(cudaMalloc(&a, 64 << 20), "a"); ck(cudaMemset(a, 0, 64 << 20), "m");
    int* stop; ck(cudaMalloc(&stop, 64), "p");
    for (int rep = 0; rep < 2; ++rep)
    for (int loops : {50, 200, 450, 900, 1800}) for (unsigned groups : {64u, 256u}) {
        const int N = 200;
        cudaGraph_t g; ck(cudaStreamBeginCapture(s, hipStreamCaptureModeRelaxed), "cap");
        for (int i = 0; i < N; ++i) work<<<groups, 256, 0, s>>>(a, loops);
        ck(cudaStreamEndCapture(s, &g), "end"); cudaGraphExec_t e; ck(hipGraphInstantiateWithFlags(&e, g, 0), "inst");
        std::printf("%4d loops %3u groups:", loops, groups);
        for (int W : {0, 1, 16}) {
            std::vector<double> t; std::atomic<bool> on{true}; double f = 0; int nf = 0;
            std::thread mon([&] { while (on) { f += sclk(); ++nf; std::this_thread::sleep_for(std::chrono::milliseconds(5)); } });
            for (int r = 0; r < 40; ++r) {
                ck(cudaMemset(stop, 0, 4), "m"); ck(cudaDeviceSynchronize(), "y");
                if (W) { awake<<<W, 32, 0, s2>>>(stop, 100000); (void) cudaStreamQuery(s2); }
                cudaEvent_t e0, e1; ck(cudaEventCreate(&e0), "e"); ck(cudaEventCreate(&e1), "e");
                ck(cudaEventRecord(e0, s), "r"); ck(cudaGraphLaunch(e, s), "l"); ck(cudaEventRecord(e1, s), "r"); ck(cudaEventSynchronize(e1), "s");
                float ms; ck(cudaEventElapsedTime(&ms, e0, e1), "el"); t.push_back(ms * 1000.0 / N); cudaEventDestroy(e0); cudaEventDestroy(e1);
                ck(cudaMemsetAsync(stop, 1, 4, s), "m"); ck(cudaDeviceSynchronize(), "y");
            }
            on = false; mon.join(); std::sort(t.begin(), t.end());
            std::printf("   %s%-2d %7.2f us (%4.0f MHz)", W ? "+ waves " : "alone   ", W, t[t.size() / 2], nf ? f / nf : 0);
        }
        std::printf("\n"); std::fflush(stdout); ck(cudaGraphExecDestroy(e), "d"); ck(cudaGraphDestroy(g), "d");
    }
}
