// Read a 2,228,224-byte matrix (the hc up / down size) with different grid shapes; 8 copies rotated so the reads are cold.
// Per config: 8 copies x 40 rounds back to back on one stream, time / launch; an empty kernel of the same shape for the
// launch cost. Each thread reads uint4s at a block-strided contiguous range (perfectly coalesced).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <string>
static size_t BYTES = 2228224;   // GR_BYTES
constexpr size_t STRIDE = 16u << 20;   // 16 MiB apart
static size_t COPIES = 8;   // GR_COPIES: 32 copies = 71 MB, past the 32 MB Infinity Cache (cold reads)
__global__ void rd(const uint4* __restrict__ p, int n16) {
    uint4 acc{};
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += gridDim.x * blockDim.x) {
        const uint4 v = p[i]; acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    asm volatile("" :: "v"(acc.x), "v"(acc.y), "v"(acc.z), "v"(acc.w));
}
__global__ void empty(const uint4*, int) {}
// The hc up's own shape: block b < 64 reads 4 slabs of 32 rows x 272 B at stride 2048 rows (stream c), as up_wide does;
// blocks >= 64 exit at once.
__global__ void upw(const uint4* __restrict__ up, int) {
    if (blockIdx.x >= 64) return;
    uint4 acc{};
    for (int c = 0; c < 4; ++c) {
        const uint4* base = up + (c * 2048 + blockIdx.x * 32) * 17;
        for (int i = threadIdx.x; i < 32 * 17; i += blockDim.x) {
            const uint4 v = base[i]; acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
        }
    }
    asm volatile("" :: "v"(acc.x), "v"(acc.y), "v"(acc.z), "v"(acc.w));
}
// Block-contiguous: block b reads its own contiguous slice, threads stride by blockDim inside it.
__global__ void rdb(const uint4* __restrict__ p, int n16) {
    const int per = (n16 + gridDim.x - 1) / gridDim.x, lo = blockIdx.x * per, hi = min(n16, lo + per);
    uint4 acc{};
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        const uint4 v = p[i]; acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    asm volatile("" :: "v"(acc.x), "v"(acc.y), "v"(acc.z), "v"(acc.w));
}
#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { std::printf("%s: %s\n", #x, hipGetErrorString(e)); std::exit(1); } } while (0)
int main() {
    if (const char* c = std::getenv("GR_COPIES")) COPIES = std::atoi(c);
    if (const char* b = std::getenv("GR_BYTES")) BYTES = std::atoll(b);
    std::printf("%zu copies (%.0f MB read in a round)\n", COPIES, COPIES * BYTES / 1e6);
    uint8_t* buf; CK(hipMalloc(&buf, STRIDE * COPIES)); CK(hipMemset(buf, 1, STRIDE * COPIES));
    hipStream_t st; CK(hipStreamCreate(&st)); hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    const int n16 = BYTES / 16;
    int shapes[32][2]; int ns = 0;   // GR_SHAPES="32x512,33x512,..."
    { const char* e = std::getenv("GR_SHAPES"); std::string v = e ? e : "256x128,257x128"; size_t p = 0;
      while (p < v.size() && ns < 32) { size_t q = v.find(',', p); if (q == std::string::npos) q = v.size();
        std::sscanf(v.substr(p, q - p).c_str(), "%dx%d", &shapes[ns][0], &shapes[ns][1]); ++ns; p = q + 1; } }
    const char* kname[] = {"block-slice, 4-wave blocks"};
    for (int kind = 0; kind < 1; ++kind)
    for (int rep = 0; rep < 2; ++rep)
    for (int si = 0; si < ns; ++si) { const int* s = shapes[si];
        float t[2];
        for (int k = 0; k < 2; ++k) {
            auto f = k ? empty : rdb;
            for (int w = 0; w < 3; ++w) for (size_t c = 0; c < COPIES; ++c) f<<<s[0], s[1], 0, st>>>((const uint4*) (buf + c * STRIDE), n16);
            CK(hipEventRecord(a, st));
            for (int r = 0; r < 40; ++r) for (size_t c = 0; c < COPIES; ++c) f<<<s[0], s[1], 0, st>>>((const uint4*) (buf + c * STRIDE), n16);
            CK(hipEventRecord(b, st)); CK(hipEventSynchronize(b));
            float ms; CK(hipEventElapsedTime(&ms, a, b)); t[k] = ms * 1000.f / (40 * COPIES);
        }
        if (rep) std::printf("%s grid %4d x %4d threads: read %6.2f us/launch, empty %5.2f -> %6.2f us of reading = %5.0f GB/s\n",
                             kname[kind], s[0], s[1], t[0], t[1], t[0] - t[1], BYTES / ((t[0] - t[1]) * 1e3));
    }
}
