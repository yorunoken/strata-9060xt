// RX 9060 XT grouped expert graph bench. expbench [--check] [gate/up type [T [down type]]]
#include "../../src/kernels/cuda/experts_flat.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;
using Ptr = unsigned long long;
constexpr int N = 2048, FF = 512, KTop = 8, Max = 6 * KTop;

static void ck(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(e)); std::exit(1); }
}
template<class T> static T* alloc(size_t n) {
    T* p;
    ck(cudaMalloc(&p, n * sizeof(T)));
    return p;
}
static void put(uint8_t* p, float f) {
    _Float16 h = f;
    std::memcpy(p, &h, 2);
}
static void weights(uint8_t* p, size_t bytes, int type, int stride, std::mt19937& rng) {
    for (size_t i = 0; i < bytes; i += 4) {
        uint32_t v = rng();
        std::memcpy(p + i, &v, 4);
    }
    std::uniform_real_distribution<float> u(0.0001f, 0.002f);
    for (size_t i = 0; i < bytes; i += stride) {
        if (type == 29) { // IQ1_M scatters the half across the high nibbles of the four scale words
            uint16_t d;
            put((uint8_t*)&d, u(rng));
            for (int j = 0; j < 4; ++j) {
                auto& b = p[i + 49 + 2 * j];
                b = (b & 15) | (((d >> (4 * j)) & 15) << 4);
            }
        } else {
            const int at = type == 10 ? 80 : type == 11 ? 108 : 0;   // Q2_K and Q3_K keep their halves behind the codes
            put(p + i + at, u(rng));
            if (type == 12 || type == 10) put(p + i + at + 2, u(rng));
        }
    }
}
struct Routes {
    int count = 0, start[Max + 1] = {}, tok[Max] = {}, dst[Max] = {};
    explicit Routes(int T) {
        // One common expert, one shared with the preceding token and six new ones.
        for (int g = 0; g < 6 * T + 2; ++g) {
            int e = start[count];
            for (int t = 0; t < T; ++t) {
                if (g && (g < 6 * t + 1 || g > 6 * t + 7)) continue;
                tok[e] = t;
                dst[e++] = KTop * t + (g ? g - 6 * t : 0);
            }
            start[++count] = e;
        }
    }
};
static double time_graph(cudaGraphExec_t graph, cudaStream_t s, int n) {
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a)); ck(cudaEventCreate(&b));
    for (int i = 0; i < 3; ++i) ck(cudaGraphLaunch(graph, s));
    ck(cudaEventRecord(a, s));
    for (int i = 0; i < 10; ++i) ck(cudaGraphLaunch(graph, s));
    ck(cudaEventRecord(b, s)); ck(cudaEventSynchronize(b));
    float ms;
    ck(cudaEventElapsedTime(&ms, a, b));
    ck(cudaEventDestroy(a)); ck(cudaEventDestroy(b));
    return ms * 1000.0 / (10 * n);
}
int main(int argc, char** argv) {
    const bool check = argc > 1 && !std::strcmp(argv[1], "--check");
    const int only = argc > 1 + check ? std::atoi(argv[1 + check]) : 0;
    const int width = argc > 2 + check ? std::atoi(argv[2 + check]) : 0, down_only = argc > 3 + check ? std::atoi(argv[3 + check]) : 0;
    auto flat_type = [](int t) { return t != 10 && t != 11 && t != 29; };
    setenv("STRATA_EXPERTS_FLAT", "1", 1);
    cudaDeviceProp device;
    int dev;
    ck(cudaGetDevice(&dev));
    ck(cudaGetDeviceProperties(&device, dev));
    std::printf("%s %s\n", device.name, device.gcnArchName);
    if (!check) std::puts("GU/DN T groups phase bytes    cold old/new    hot old/new (us)");
    cudaStream_t s;
    ck(cudaStreamCreate(&s));
    auto* table = alloc<Routes>(1);
    auto* ptr = alloc<Ptr>(Max * 32);
    auto* pool = alloc<uint8_t>(256u << 20);
    auto* scratch = alloc<uint8_t>(K::native_expert_scratch_bytes(Max, FF));
    auto* out = alloc<float>(Max * N);
    std::mt19937 rng(7);
    std::vector<uint8_t> x(6 * N / 32 * 36);
    for (size_t i = 0; i < x.size(); i += 36) {
        float d = std::uniform_real_distribution<float>(0.001f, 0.02f)(rng);
        int sum = 0;
        for (int k = 0; k < 32; ++k) {
            int v = int(rng() % 255) - 127;
            x[i + 4 + k] = uint8_t(v);
            sum += v;
        }
        put(&x[i], d); put(&x[i + 2], sum * d);
    }
    auto* xq = alloc<uint8_t>(x.size());
    ck(cudaMemcpy(xq, x.data(), x.size(), cudaMemcpyHostToDevice));
    size_t bad = 0, total = 0;
    int cases = 0;
    for (int gu : {21, 12, 16, 17, 18, 22, 29, 23, 11, 10}) {
        if (only && only != gu) continue;
        for (int dn : {21, 12, 16, 17, 18, 22, 23}) {
            if (down_only && dn != down_only) continue;
            // timed: each type with itself, and the pairs Q4_K_S has (23/23, 23/12, 12/23, 12/12, 11/23, 11/12, 10/23)
            const bool q4ks = (gu == 23 || (gu >= 10 && gu <= 12)) && (dn == 23 || (dn == 12 && gu != 10));
            if (!check && !q4ks && dn != (gu == 29 ? 21 : gu)) continue;
            const bool whole = flat_type(gu) || gu == 29;   // both sides are flat; else the dispatcher mixes the two paths
            const auto L = K::native_expert_layout(gu, dn, N, FF);
            std::vector<uint8_t> blobs(38 * L.bytes);
            for (size_t i = 0; i < blobs.size(); i += L.bytes) {
                weights(&blobs[i], L.down_off, gu, L.gu_row / 8, rng);
                weights(&blobs[i + L.down_off], L.bytes - L.down_off, dn, L.d_row / 2, rng);
            }
            ck(cudaMemcpy(pool, blobs.data(), blobs.size(), cudaMemcpyHostToDevice));
            if (!check) for (size_t i = blobs.size(); i + blobs.size() <= (256u << 20); i += blobs.size())
                ck(cudaMemcpy(pool + i, pool, blobs.size(), cudaMemcpyDeviceToDevice));
            for (int T : {1, 2, 3, 4, 6}) {
                if (width && T != width) continue;
                const Routes r(T);
                const int cap = T * KTop;
                ck(cudaMemcpy(table, &r, sizeof r, cudaMemcpyHostToDevice));
                const size_t down = (L.bytes - L.down_off) * r.count;
                const int copies = check ? 1 : 2 + (36u << 20) / down;
                std::vector<Ptr> p(copies * r.count);
                if (copies > 32 || p.size() * L.bytes > (256u << 20) / blobs.size() * blobs.size()) return 2;
                for (size_t i = 0; i < p.size(); ++i) p[i] = (Ptr)(pool + i * L.bytes);
                ck(cudaMemcpy(ptr, p.data(), p.size() * sizeof(Ptr), cudaMemcpyHostToDevice));
                auto* hq = scratch + 3 * cap * FF * sizeof(float);
                auto run = [&](bool flat, int phase, int copy) {
                    auto* gp = ptr + copy * r.count;
                    if (flat && !check && whole) {
                        if (!K::experts_flat(L, gp, table->start, &table->count, table->dst, table->tok, cap, cap, xq, hq, out, s, phase)) std::exit(3);
                        ck(cudaGetLastError());
                        return;
                    }
                    K::native_expert_set_mode(flat ? -1 : 8, phase);
                    K::native_expert_grouped(L, gp, table->start, &table->count, table->dst, table->tok, cap, cap, xq, scratch, out, s);
                };
                if (check) {
                    // Also call the candidate directly to catch a silent fallback in the device/type guard.
                    if (whole && !K::experts_flat(L, ptr, table->start, &table->count, table->dst, table->tok, cap, cap,
                                                  xq, hq, out, s, 0)) return 3;
                    ck(cudaGetLastError());
                    const size_t hbytes = cap * FF / 32 * 36, ybytes = cap * N * sizeof(float);
                    std::vector<uint8_t> a(hbytes + ybytes), b(a.size());
                    for (bool flat : {false, true}) {
                        auto& v = flat ? b : a;
                        ck(cudaMemsetAsync(hq, flat ? 0x55 : 0xaa, hbytes, s));
                        ck(cudaMemsetAsync(out, flat ? 0x55 : 0xaa, ybytes, s));
                        run(flat, 0, 0);
                        ck(cudaMemcpyAsync(v.data(), hq, hbytes, cudaMemcpyDeviceToHost, s));
                        ck(cudaMemcpyAsync(v.data() + hbytes, out, ybytes, cudaMemcpyDeviceToHost, s));
                        ck(cudaStreamSynchronize(s));
                    }
                    size_t dh = 0, dy = 0;
                    for (size_t i = 0; i < a.size(); ++i) (i < hbytes ? dh : dy) += a[i] != b[i];
                    if (dh || dy) std::printf("GU %d DN %d T %d: hq %zu out %zu bytes differ\n", gu, dn, T, dh, dy);
                    bad += dh + dy; total += a.size(); ++cases;
                    continue;
                }
                run(false, 0, 0);
                ck(cudaStreamSynchronize(s));
                for (int phase : {1, 2, 0}) {
                    if ((phase == 2 && gu == 29) || (phase && !whole)) continue;
                    size_t bytes = phase == 1 ? L.down_off * r.count : phase == 2 ? down : L.bytes * r.count;
                    std::printf("%2d/%2d T%d G%2d %s %8zu B", gu, dn, T, r.count, phase == 1 ? "GU" : phase == 2 ? "DN" : "GD", bytes);
                    for (bool hot : {false, true}) {
                        cudaGraphExec_t exec[2];
                        const int n = copies * ((12 + copies - 1) / copies);
                        for (bool flat : {false, true}) {
                            cudaGraph_t graph;
                            ck(cudaStreamBeginCapture(s, hipStreamCaptureModeRelaxed));
                            for (int i = 0; i < n; ++i) run(flat, phase, hot ? 0 : i % copies);
                            ck(cudaStreamEndCapture(s, &graph));
                            ck(cudaGraphInstantiate(&exec[flat], graph, 0));
                            ck(cudaGraphDestroy(graph));
                        }
                        std::vector<double> a[2];
                        for (int i = 0; i < 15; ++i) a[i % 2].push_back(time_graph(exec[i % 2], s, n));
                        for (int i : {0, 1}) {
                            std::sort(a[i].begin(), a[i].end());
                            std::printf(" %7.2f", 0.5 * (a[i][(a[i].size() - 1) / 2] + a[i][a[i].size() / 2]));
                            ck(cudaGraphExecDestroy(exec[i]));
                        }
                    }
                    std::puts(""); std::fflush(stdout);
                }
            }
        }
    }
    if (check) std::printf("%d cases, %zu of %zu bytes differ\n", cases, bad, total);
    ck(cudaStreamDestroy(s));
    return bad || (check && !cases);
}
