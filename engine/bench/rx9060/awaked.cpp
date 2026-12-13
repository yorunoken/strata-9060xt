// Keeps W sleeping waves alive on the card from a process of its own until SIGTERM / SIGINT or SECONDS have passed (awakebench.cpp: why).
// usage: awaked [W=1] [SECONDS=600] [POLL=1]   every kernel ends by itself after ~50 ms; two are queued at a time.  POLL=0: no memory read
#include <cuda_runtime.h>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <sys/prctl.h>
static volatile std::sig_atomic_t quit = 0;
__global__ void awake(const int* stop, int rounds, int poll) {
    for (int i = 0; i < rounds; ++i) {
        if (poll && __atomic_load_n(stop, __ATOMIC_RELAXED)) return;
        __builtin_amdgcn_s_sleep(64); __builtin_amdgcn_s_sleep(64);
    }
}
int main(int argc, char** argv) {
    const int W = argc > 1 ? std::atoi(argv[1]) : 1, secs = argc > 2 ? std::atoi(argv[2]) : 600, poll = argc > 3 ? std::atoi(argv[3]) : 1;
    prctl(PR_SET_PDEATHSIG, SIGTERM);   // started by awake-wrap.sh: ends with the engine
    std::signal(SIGTERM, [](int) { quit = 1; }); std::signal(SIGINT, [](int) { quit = 1; });
    int* stop; if (cudaMalloc(&stop, 64) != cudaSuccess || cudaMemset(stop, 0, 64) != cudaSuccess) return 1;
    cudaEvent_t e[2]; for (auto& x : e) if (cudaEventCreateWithFlags(&x, cudaEventBlockingSync) != cudaSuccess) return 1;
    const std::time_t end = std::time(nullptr) + secs; long n = 0;
    for (; !quit && std::time(nullptr) < end; ++n) {
        if (n >= 2) cudaEventSynchronize(e[n % 2]);
        awake<<<W, 32>>>(stop, 20000, poll);
        cudaEventRecord(e[n % 2]);
        (void) cudaStreamQuery(0);
    }
    cudaDeviceSynchronize();
    std::printf("awaked: %ld kernels\n", n);
}
