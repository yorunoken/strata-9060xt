// hostreg_probe.cpp (rx9060, 2026-12-09): can the K/V host copy be pinned as the chat grows?
// The engine pins the whole streamed K/V copy at start (layer.cpp kv_host_alloc: 5.16 GiB at 512k) and its kernels
// index it from one device base.  Pinning it piece by piece only works without kernel changes if each registered
// piece's device address is its host address (or at least the pieces stay contiguous on the device).  This checks:
//   1. hipHostMalloc(Mapped|Portable): device pointer == host pointer?
//   2. one mmap'd range, registered in two pieces (Portable|Mapped): each piece's device pointer == host pointer?
//   3. a kernel that writes across the boundary of the two pieces through the first piece's device pointer: do the
//      host's bytes match?
// Build: hipcc --offload-arch=gfx1200 -O2 -o hostreg_probe hostreg_probe.cpp   Run: ./hostreg_probe (one second, ~130 MB)
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <cstdio>
#include <cstdint>
#include <cstring>

__global__ void fill(uint32_t* p, size_t n, uint32_t tag) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        p[i] = tag ^ (uint32_t) i;
}

static bool ok(hipError_t e, const char* what) {
    if (e == hipSuccess) return true;
    std::printf("%s: %s\n", what, hipGetErrorString(e));
    return false;
}

int main() {
    hipDeviceProp_t prop{};
    if (!ok(hipGetDeviceProperties(&prop, 0), "hipGetDeviceProperties")) return 1;
    std::printf("device 0: %s (%s)\n", prop.name, prop.gcnArchName);

    void* hm = nullptr;
    void* hd = nullptr;
    if (ok(hipHostMalloc(&hm, 1 << 20, hipHostMallocMapped | hipHostMallocPortable), "hipHostMalloc") &&
        ok(hipHostGetDevicePointer(&hd, hm, 0), "hipHostGetDevicePointer (hipHostMalloc)"))
        std::printf("1. hipHostMalloc: host %p device %p -> %s\n", hm, hd, hm == hd ? "IDENTITY" : "different");

    const size_t piece = 64ull << 20, total = 2 * piece;
    uint8_t* h = (uint8_t*) mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (h == MAP_FAILED) { std::printf("mmap failed\n"); return 1; }
    std::memset(h, 0, total);
    void *d0 = nullptr, *d1 = nullptr;
    const unsigned fl = hipHostRegisterPortable | hipHostRegisterMapped;
    if (!ok(hipHostRegister(h, piece, fl), "hipHostRegister piece 0") ||
        !ok(hipHostRegister(h + piece, piece, fl), "hipHostRegister piece 1") ||
        !ok(hipHostGetDevicePointer(&d0, h, 0), "hipHostGetDevicePointer piece 0") ||
        !ok(hipHostGetDevicePointer(&d1, h + piece, 0), "hipHostGetDevicePointer piece 1"))
        return 1;
    const bool ident = d0 == (void*) h && d1 == (void*) (h + piece);
    const bool contig = (uint8_t*) d1 == (uint8_t*) d0 + piece;
    std::printf("2. registered in two pieces: piece 0 host %p device %p, piece 1 host %p device %p -> %s, %s\n", (void*) h, d0,
                (void*) (h + piece), d1, ident ? "IDENTITY" : "different", contig ? "contiguous on the device" : "NOT contiguous");

    // 3. 32 MB on each side of the boundary, written through piece 0's device pointer
    const size_t at = piece - (32ull << 20), n = (64ull << 20) / 4;
    uint32_t* dp = (uint32_t*) ((uint8_t*) d0 + at);
    if (!contig) { std::printf("3. skipped: the pieces are not contiguous on the device\n"); return 0; }
    hipLaunchKernelGGL(fill, dim3(1024), dim3(256), 0, 0, dp, n, 0x5eed1234u);
    if (!ok(hipDeviceSynchronize(), "kernel across the boundary")) return 1;
    const uint32_t* hp = (const uint32_t*) (h + at);
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) bad += hp[i] != (0x5eed1234u ^ (uint32_t) i);
    std::printf("3. kernel write across the boundary: %zu of %zu words wrong -> %s\n", bad, n, bad == 0 ? "OK" : "FAIL");

    hipHostUnregister(h + piece);
    hipHostUnregister(h);
    munmap(h, total);
    if (hm) hipHostFree(hm);
    return 0;
}
