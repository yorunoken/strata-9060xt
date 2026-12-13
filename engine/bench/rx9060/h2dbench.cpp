// How fast can experts get from RAM to the card, and what holds the engine at ~9-10 GB/s?  Usage: h2dbench MODEL.gguf [OFFSET_MIB]
// 384 blobs of 1.125 MiB (an IQ3_XXS expert) into 432 MiB of VRAM, the best and median of 7 runs:
//   dma ring     hipMemcpyAsync from a pinned ring of 16 that already holds the bytes: the link and the copy engine alone
//   dma ring+ev  the same with an event recorded after every copy and a second stream waiting for each, as the prompt path does
//   shader ring  a copy kernel reading the pinned ring through the mapped address, B blobs a launch
//   file->ring   the bytes come out of the mapped model file first, on N threads (dma / shader after it)
//   file->parts  hipMemcpyAsync straight from the file mapping (what STRATA_REFILL_PARTS=1 does)
//   registered   the file mapping itself registered with HIP, read by the shader: no CPU copy at all (may be refused)
// Every arm checks the bytes that landed against the source.
#include <hip/hip_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>
#define OK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("%s: %s\n", #x, hipGetErrorString(e_)); std::exit(1); } } while (0)

constexpr size_t kBlob = 1152 * 1024, kN = 384, kRing = 16;
struct Job { const uint8_t* s; uint8_t* d; };
struct Jobs { Job j[16]; };
// each thread moves 16 bytes a step, a wave 512: one block = 256 lanes takes every blocks-th 4 KiB of its blob
__global__ void shader_copy(const Jobs jobs, int per) {
    const Job j = jobs.j[blockIdx.x / per];
    const size_t b = blockIdx.x % per;
    for (size_t o = b * 4096; o < kBlob; o += (size_t) per * 4096)
        ((uint4*) (j.d + o))[threadIdx.x] = ((const uint4*) (j.s + o))[threadIdx.x];
}
int main(int argc, char** argv) {
    if (argc < 2) return std::printf("usage: h2dbench MODEL.gguf [OFFSET_MIB]\n"), 2;
    const int fd = ::open(argv[1], O_RDONLY);
    struct stat st{};
    const size_t off = (size_t) (argc > 2 ? std::atol(argv[2]) : 4000) << 20;
    if (fd < 0 || ::fstat(fd, &st) != 0 || (size_t) st.st_size < off + kN * kBlob) return std::printf("no such range in %s\n", argv[1]), 2;
    auto* file = (uint8_t*) ::mmap(nullptr, kN * kBlob, PROT_READ, MAP_SHARED, fd, (off_t) off);
    if (file == MAP_FAILED) return std::printf("mmap failed\n"), 2;
    volatile uint64_t touch = 0;
    for (size_t i = 0; i < kN * kBlob; i += 4096) touch += file[i];

    uint8_t *dev, *ring[kRing], *rdev[kRing];
    OK(hipMalloc(&dev, kN * kBlob));
    for (size_t i = 0; i < kRing; ++i) {
        OK(hipHostMalloc((void**) &ring[i], kBlob, hipHostMallocMapped));
        OK(hipHostGetDevicePointer((void**) &rdev[i], ring[i], 0));
        std::memcpy(ring[i], file + i * kBlob, kBlob);
    }
    hipStream_t a, b;
    OK(hipStreamCreate(&a));
    OK(hipStreamCreate(&b));
    std::vector<hipEvent_t> ev(kN);
    for (auto& e : ev) OK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
    std::vector<uint8_t> back(kN * kBlob);
    auto run = [&](const char* name, bool from_file, const std::function<void()>& f) {
        std::vector<double> t;
        OK(hipMemset(dev, 0, kN * kBlob));
        for (int i = 0; i < 7; ++i) {
            OK(hipDeviceSynchronize());
            const auto t0 = std::chrono::steady_clock::now();
            f();
            OK(hipStreamSynchronize(a));
            OK(hipStreamSynchronize(b));
            t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        OK(hipMemcpy(back.data(), dev, back.size(), hipMemcpyDeviceToHost));
        size_t bad = 0;
        for (size_t i = 0; i < kN; ++i) bad += std::memcmp(back.data() + i * kBlob, from_file ? file + i * kBlob : ring[i % kRing], kBlob) != 0;
        std::sort(t.begin(), t.end());
        std::printf("%-34s %5.1f GB/s best, %5.1f median (%5.1f us an expert)%s\n", name, kN * kBlob / t[0] / 1e9, kN * kBlob / t[3] / 1e9,
                    t[3] / kN * 1e6, bad ? "  WRONG BYTES" : "");
        std::fflush(stdout);
    };
    auto shader = [&](const std::function<const uint8_t*(size_t)>& src, size_t i, int n, int per) {
        Jobs js{};
        for (int k = 0; k < n; ++k) js.j[k] = {src(i + (size_t) k), dev + (i + (size_t) k) * kBlob};
        shader_copy<<<(unsigned) (n * per), 256, 0, a>>>(js, per);
    };
    auto rsrc = [&](size_t i) { return (const uint8_t*) rdev[i % kRing]; };

    run("dma ring", false, [&] { for (size_t i = 0; i < kN; ++i) OK(hipMemcpyAsync(dev + i * kBlob, ring[i % kRing], kBlob, hipMemcpyHostToDevice, a)); });
    run("dma ring+ev", false, [&] {
        for (size_t i = 0; i < kN; ++i) {
            OK(hipMemcpyAsync(dev + i * kBlob, ring[i % kRing], kBlob, hipMemcpyHostToDevice, a));
            OK(hipEventRecord(ev[i], a));
            OK(hipStreamWaitEvent(b, ev[i], 0));
        }
    });
    char name[64];
    for (int n : {1, 4, 16})
        for (int per : {32, 128}) {
            std::snprintf(name, sizeof name, "shader ring, %d a launch x %d", n, per);
            run(name, false, [&] { for (size_t i = 0; i < kN; i += (size_t) n) shader(rsrc, i, n, per); });
        }
    // the file's bytes through the ring: copies run ahead of the card by at most the ring, the card's use of a buffer ends with its event
    auto staged = [&](int threads, bool dma, int n) {
        std::vector<std::atomic<int>> ready(kN), gone(kN);
        for (auto& r : ready) r = 0;
        for (auto& g : gone) g = 0;
        std::atomic<size_t> next{0};
        std::vector<std::thread> th;
        for (int t = 0; t < threads; ++t)
            th.emplace_back([&] {
                OK(hipSetDevice(0));
                for (size_t i; (i = next.fetch_add(1)) < kN;) {
                    if (i >= kRing) {
                        while (!gone[i - kRing].load(std::memory_order_acquire)) std::this_thread::yield();
                        OK(hipEventSynchronize(ev[i - kRing]));
                    }
                    std::memcpy(ring[i % kRing], file + i * kBlob, kBlob);
                    ready[i].store(1, std::memory_order_release);
                }
            });
        for (size_t i = 0; i < kN; i += (size_t) n) {
            for (int k = 0; k < n; ++k) while (!ready[i + (size_t) k].load(std::memory_order_acquire)) std::this_thread::yield();
            if (dma) OK(hipMemcpyAsync(dev + i * kBlob, ring[i % kRing], kBlob, hipMemcpyHostToDevice, a));
            else shader(rsrc, i, n, 64);
            for (int k = 0; k < n; ++k) { OK(hipEventRecord(ev[i + (size_t) k], a)); gone[i + (size_t) k].store(1, std::memory_order_release); }
        }
        for (auto& t : th) t.join();
    };
    for (int t : {1, 2, 3}) {
        std::snprintf(name, sizeof name, "file->ring, %d threads, dma", t);
        run(name, true, [&] { staged(t, true, 1); });
        std::snprintf(name, sizeof name, "file->ring, %d threads, shader x4", t);
        run(name, true, [&] { staged(t, false, 4); });
    }
    run("file->parts (dma from the mapping)", true, [&] {
        for (size_t i = 0; i < kN; ++i)
            for (size_t o = 0; o < kBlob; o += kBlob / 3) OK(hipMemcpyAsync(dev + i * kBlob + o, file + i * kBlob + o, kBlob / 3, hipMemcpyHostToDevice, a));
    });
    void* fdev = nullptr;
    const hipError_t re = hipHostRegister(file, kN * kBlob, hipHostRegisterMapped | hipHostRegisterReadOnly);
    if (re != hipSuccess || hipHostGetDevicePointer(&fdev, file, 0) != hipSuccess) {
        std::printf("registered: refused (%s)\n", hipGetErrorString(re));
    } else {
        run("registered file, shader x4", true, [&] { for (size_t i = 0; i < kN; i += 4) shader([&](size_t k) { return (const uint8_t*) fdev + k * kBlob; }, i, 4, 64); });
        run("registered file, dma", true, [&] { for (size_t i = 0; i < kN; ++i) OK(hipMemcpyAsync(dev + i * kBlob, file + i * kBlob, kBlob, hipMemcpyHostToDevice, a)); });
        OK(hipHostUnregister(file));
    }
    return 0;
}
