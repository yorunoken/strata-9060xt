// gfx1200 q4_lite. Link the engine libraries, exercise the actual launchers.
#include "strata/kernels/qsa_prompt_attn.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;
static std::mt19937 rng(9060);
static void ck(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(e)); std::exit(1); }
}
template<class T> static T* upload(const std::vector<T>& v) {
    T* d;
    ck(cudaMalloc(&d, sizeof(T) * v.size()));
    ck(cudaMemcpy(d, v.data(), sizeof(T) * v.size(), cudaMemcpyHostToDevice));
    return d;
}
static void compare(const char* name, const void* a, const void* b, size_t bytes) {
    std::vector<unsigned char> x(bytes), y(bytes);
    ck(cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost));
    size_t diff = 0;
    for (size_t i = 0; i < bytes; ++i) if (x[i] != y[i]) {
        if (!diff) std::fprintf(stderr, "%s first mismatch at %zu: %02x vs %02x\n", name, i, x[i], y[i]);
        ++diff;
    }
    std::printf("%s: %zu of %zu bytes differ\n", name, diff, bytes);
    if (diff) std::exit(1);
}

static void attention(int nq, int cells, bool holes) {
    const auto s = K::qsa_real_shapes();
    const int pages = cells / 4, rows = cells * 2, cap = 2051, ld = 4096 + (holes ? 64 : 0);
    std::vector<int32_t> table(pages), steps(nq * K::kStepCount), ids(nq * cap);
    for (int i = 0; i < pages; ++i) table[i] = holes && i % 7 == 0 ? -1 : pages - 1 - i;
    for (int i = 0; i < nq; ++i) {
        const int n = i < 66 ? i + 1 : i < 70 ? 2046 + i - 66 : cap;
        int32_t* st = steps.data() + i * K::kStepCount;
        K::qsa_step_fill(st, n == cap ? cells - 1 : n - 1, s);
        for (int j = 0; j < n; ++j) ids[i * cap + j] = n < cap ? j : (j * (cells - 32) / n) + i % 32;
    }
    std::vector<int8_t> codes(rows * 256);
    std::vector<uint16_t> scales(rows * 4);
    std::vector<float> q(nq * 4096), gate(nq * 8192);
    for (auto& x : q) x = std::uniform_real_distribution<float>(-2, 2)(rng);
    for (auto& x : gate) x = std::uniform_real_distribution<float>(-6, 6)(rng);
    std::fill_n(q.begin(), 4096, 0.f);
    K::QsaAttnPools p;
    for (int v = 0; v < 2; ++v) {
        for (auto& x : codes) x = int(rng() % 256) - 128;
        for (auto& x : scales) x = std::bit_cast<uint16_t>((_Float16) ((rng() % 257) * 0.0001f));
        (v ? p.v_q : p.k_q) = upload(codes);
        (v ? p.v_scale : p.k_scale) = upload(scales);
    }
    p.page_table = upload(table);
    auto *dq = upload(q), *dg = upload(gate);
    auto *di = upload(ids), *ds = upload(steps);
    uint16_t* out[2];
    for (int trial = 0; trial < 2; ++trial) {
        setenv("STRATA_PF_PA_PACK", trial ? "1" : "0", 1);
        out[trial] = upload(std::vector<uint16_t>(nq * ld, trial ? 0x5555 : 0xaaaa));
        if (!K::qsa_prompt_attn_batch_gated(dq, p, di, ds, cap, s, dg, out[trial], ld, nq, nullptr))
            std::exit(2);
        ck(cudaDeviceSynchronize());
        if (ld > 4096) {
            std::vector<uint16_t> image(nq * ld);
            ck(cudaMemcpy(image.data(), out[trial], image.size() * 2, cudaMemcpyDeviceToHost));
            for (int i = 0; i < nq; ++i)
                for (int j = 4096; j < ld; ++j)
                    if (image[i * ld + j] != (trial ? 0x5555 : 0xaaaa)) std::exit(3);
            ck(hipMemset2D(out[trial] + 4096, ld * 2, 0, (ld - 4096) * 2, nq));
        }
    }
    compare("gated attention", out[0], out[1], nq * ld * 2);
    for (const auto* ptr : {p.k_q, p.v_q}) ck(cudaFree((void*) ptr));
    for (const auto* ptr : {p.k_scale, p.v_scale}) ck(cudaFree((void*) ptr));
    ck(cudaFree((void*) p.page_table));
    ck(cudaFree(dq)); ck(cudaFree(dg)); ck(cudaFree(di)); ck(cudaFree(ds));
    ck(cudaFree(out[0])); ck(cudaFree(out[1]));
}

int main() {
    cudaDeviceProp device;
    ck(cudaGetDeviceProperties(&device, 0));
    if (std::strncmp(device.gcnArchName, "gfx1200", 7) != 0) return 2;
    setenv("STRATA_HIP_WMMA", "1", 1);
    setenv("STRATA_PA_FAST", "0", 1);
    setenv("STRATA_PA_TRIM", "2", 1);
    setenv("STRATA_PA_RPF", "1", 1);
    attention(113, 32768, true);
    attention(513, 105000, false);
}
