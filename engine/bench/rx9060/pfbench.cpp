// gfx1200 q4_lite. Link the engine libraries, exercise the actual launchers.
// Match strata_geometry.cmake's QsaAttnPools layout even for an INT8 KV run.
#define STRATA_KV_FP8 1
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/quant/types.hpp"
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

static void scores(int nq, int pos) {
    const auto s = K::qsa_real_shapes();
    const int reach = (pos + nq) / 4 + 1, stride = reach + 13;
    std::vector<int32_t> steps(nq * K::kStepCount);
    for (int i = 0; i < nq; ++i) K::qsa_step_fill(steps.data() + i * K::kStepCount, pos + i, s);
    std::vector<float> keys(reach * 128), queries(nq * 512);
    for (auto& v : keys) v = std::uniform_real_distribution<float>(-2, 2)(rng);
    for (auto& v : queries) v = std::uniform_real_distribution<float>(-2, 2)(rng);
    std::fill_n(queries.begin(), 512, 0.f);
    auto* ds = upload(steps);
    auto *dk = upload(keys), *dq = upload(queries), *dead = upload(std::vector<float>(128));
    std::vector<float> result[2];
    for (int v = 0; v < 2; ++v) {
        setenv("STRATA_PF_SCORE16", v ? "1" : "0", 1);
        const float sentinel = v ? -2.f : -1.f;
        result[v].assign(nq * stride, sentinel);
        auto* out = upload(result[v]);
        if (!K::qsa_block_scores_tc(dk, dead, dq, ds, nq, stride, s, out, nullptr, reach)) std::exit(2);
        ck(cudaMemcpy(result[v].data(), out, result[v].size() * sizeof(float), cudaMemcpyDeviceToHost));
        ck(cudaFree(out));
        for (int i = 0; i < nq; ++i) {
            const int last = steps[i * K::kStepCount + K::kStepNBid];
            for (int j = last + 1; j < stride; ++j) {
                auto& pad = result[v][i * stride + j];
                if (pad != sentinel) std::exit(3);
                pad = 0;
            }
        }
    }
    if (std::memcmp(result[0].data(), result[1].data(), result[0].size() * sizeof(float))) {
        std::fprintf(stderr, "score mismatch at position %d, %d queries\n", pos, nq);
        std::exit(1);
    }
    std::printf("scores at %d, %d queries: identical\n", pos, nq);
    ck(cudaFree(ds)); ck(cudaFree(dk)); ck(cudaFree(dq)); ck(cudaFree(dead));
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

// One grouping for both launches. The expert ordering in group() need not be deterministic.
static void experts(int type, int tokens) {
    namespace F = strata::prefill::fused;
    constexpr int ne = 32, k = 8, n = 2048, ff = 512;
    const int rows = tokens * k;
    if (!F::native_supported(type, type)) std::exit(4);
    F::NativeGeom g{type, type, strata::quant::row_bytes(type, n), strata::quant::row_bytes(type, ff)};
    g.up_off = ff * g.gu_row;
    g.down_off = 2 * g.up_off;
    const size_t bytes = g.down_off + n * g.d_row;
    std::vector<uint8_t> blobs(ne * bytes);
    for (auto& x : blobs) x = rng();
    for (size_t j = 0; j < blobs.size(); j += strata::quant::type_info(strata::quant::Type(type))->bytes) {
        const uint16_t d = 0x1000 + (rng() & 0x7ff);
        std::memcpy(&blobs[j], &d, 2);
    }
    auto* weights = upload(blobs);
    std::vector<int> ids(rows);
    for (int t = 0; t < tokens; ++t) {
        // One common expert spans multiple partitions. The last is empty.
        ids[t * k] = 0;
        for (int j = 1; j < k; ++j) ids[t * k + j] = 1 + (t * 7 + j) % (ne - 2);
    }
    auto* di = upload(ids);
    int *slot, *src;
    void *scratch, *xa;
    ck(cudaMalloc(&scratch, F::group_bytes(rows, ne)));
    ck(cudaMalloc(&slot, rows * sizeof(int)));
    ck(cudaMalloc(&src, rows * sizeof(int)));
    ck(cudaMalloc(&xa, F::act_bytes(tokens, n)));
    std::vector<float> x(tokens * n);
    for (auto& v : x) v = std::uniform_real_distribution<float>(-1, 1)(rng);
    std::fill_n(x.begin(), n, 0.f);
    auto* dx = upload(x);
    F::group(di, rows, k, ne, scratch, slot, src, nullptr);
    F::quantize_act_native(dx, tokens, n, xa, nullptr);
    const size_t hb = F::act_bytes(rows, ff), db = size_t(rows) * n * sizeof(float);
    void* h[2];
    float* down[2];
    for (int v = 0; v < 2; ++v) {
        setenv("STRATA_PF_W11_FLAT", v ? "1" : "0", 1);
        ck(cudaMalloc(&h[v], hb));
        ck(cudaMalloc(&down[v], db));
        ck(cudaMemset(h[v], v ? 0x55 : 0xaa, hb));
        ck(cudaMemset(down[v], v ? 0x55 : 0xaa, db));
        for (int e = 0; e < ne; e += 13) {
            F::Batch b;
            b.e0 = e; b.e1 = std::min(e + 13, ne);
            for (int j = e; j < b.e1; ++j) b.blob[j - e] = weights + j * bytes;
            F::experts_native(b, g, ne, rows, scratch, xa, src, h[v], down[v], nullptr);
        }
        ck(cudaDeviceSynchronize());
    }
    std::printf("type %d, %d tokens\n", type, tokens);
    compare("gate/up codes, scales and sums", h[0], h[1], hb);
    compare("down", down[0], down[1], db);
    ck(cudaFree(h[0])); ck(cudaFree(h[1])); ck(cudaFree(down[0])); ck(cudaFree(down[1]));
    ck(cudaFree(di)); ck(cudaFree(src)); ck(cudaFree(slot)); ck(cudaFree(weights));
    ck(cudaFree(scratch)); ck(cudaFree(xa)); ck(cudaFree(dx));
}

int main() {
    cudaDeviceProp device;
    ck(cudaGetDeviceProperties(&device, 0));
    if (std::strncmp(device.gcnArchName, "gfx1200", 7) != 0) return 2;
    setenv("STRATA_SELECT_WMMA", "1", 1);
    setenv("STRATA_SELECT_ALT_MIN_TOKENS", "0", 1);
    scores(17, 0);
    scores(113, 1016);
    scores(256, 27000);
    scores(251, 105000);
    setenv("STRATA_HIP_WMMA", "1", 1);
    setenv("STRATA_PA_FAST", "0", 1);
    setenv("STRATA_PA_TRIM", "2", 1);
    setenv("STRATA_PA_RPF", "1", 1);
    attention(113, 32768, true);
    attention(513, 105000, false);
    setenv("STRATA_PF_FUSED", "1", 1);
    setenv("STRATA_PF_FUSED_IQD", "1", 1);
    setenv("STRATA_PF_W11_V2", "1", 1);
    for (int type : {16, 17, 18, 21, 22})
        for (int t : {31, 533, 1827}) experts(type, t);
}
