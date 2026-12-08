// Dense WMMA parity on random, valid GGUF blocks and the shape sweep for this model.
#include "../../src/prefill/dense_i8.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/fp16.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

using strata::quant::Type;
namespace pf = strata::prefill;
namespace {
constexpr Type types[]{Type::Q4_K, Type::Q5_K, Type::Q6_K, Type::IQ4_XS, Type::Q8_0};

void check(hipError_t rc) {
    if (rc != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(rc));
        std::exit(2);
    }
}
template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { check(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T))); }
    ~Buffer() { (void) hipFree(p); }
    void upload(const std::vector<T>& v) { check(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice)); }
};

std::vector<uint8_t> packed(Type type, int n, int k, std::mt19937& rng) {
    const auto& info = *strata::quant::type_info(type);
    std::vector<uint8_t> w(n * strata::quant::row_bytes((int) type, k));
    for (auto& b : w) b = static_cast<uint8_t>(rng());
    for (size_t pos = 0; pos < w.size(); pos += info.bytes) {
        auto scale = [&](int offset) {
            const uint16_t h = strata::quant::fp32_to_fp16(float(1 + rng() % 64) / 65536);
            std::memcpy(&w[pos + offset], &h, sizeof(h));
        };
        scale(type == Type::Q6_K ? 208 : 0);
        if (type == Type::Q4_K || type == Type::Q5_K) scale(2);
    }
    return w;
}

bool verify(Type type, std::mt19937& rng) {
    constexpr int t = 67, n = 256, k = 512, ldx = k + 13, ldy = n + 3;
    std::vector<uint16_t> x(t * ldx);
    std::vector<double> x8(t * k);
    for (int r = 0; r < t; ++r) {
        for (int j = 0; j < k; j += 32) {
            float values[32], amax = 0;
            for (int i = 0; i < 32; ++i) {
                float v = std::uniform_real_distribution<float>(-1, 1)(rng);
                x[r * ldx + j + i] = strata::quant::fp32_to_fp16(j == 32 ? 0 : v);
                values[i] = strata::quant::fp16_to_fp32(x[r * ldx + j + i]);
                amax = std::max(amax, std::fabs(values[i]));
            }
            for (int i = 0; i < 32; ++i) {
                const float q = amax ? std::nearbyint(values[i] * (127.0f / amax)) : 0;
                x8[r * k + j + i] = double(q) * (amax / 127.0f);
            }
        }
    }
    const auto w = packed(type, n, k, rng);
    std::vector<double> dot(t * n);
    std::vector<float> weights(k);
    for (int c = 0; c < n; ++c) {
        if (!strata::quant::dequant_row(type, w.data() + (w.size() / n) * c, weights.data(), k)) return false;
        for (int r = 0; r < t; ++r)
            for (int j = 0; j < k; ++j) dot[r * n + c] += weights[j] * x8[r * k + j];
    }
    Buffer<uint16_t> dx(x.size());
    Buffer<uint8_t> dw(w.size()), scratch(64 * (k / 64) * 80); // second slab has just three tokens
    Buffer<float> dy(1 + t * ldy);
    dx.upload(x); dw.upload(w);
    bool ok = true;
    for (float beta : {0.f, 1.f}) {
        std::vector<float> y(1 + t * ldy, -777.f);
        for (int r = 0; r < t; ++r)
            for (int c = 0; c < n; ++c) y[1 + r * ldy + c] = beta ? 0.375f : std::numeric_limits<float>::quiet_NaN();
        dy.upload(y);
        pf::fused::dense_i8_product((int) type, dw.p, dx.p, dy.p + 1, t, n, k, ldx, ldy, beta, scratch.p,
                                    64 * (k / 64) * 80, nullptr);
        check(hipMemcpy(y.data(), dy.p, y.size() * sizeof(float), hipMemcpyDeviceToHost));
        double err = 0, ref2 = 0;
        bool padding = y.front() == -777.f;
        for (int r = 0; r < t; ++r) {
            for (int c = 0; c < n; ++c) {
                const double ref = dot[r * n + c] + beta * 0.375, d = y[1 + r * ldy + c] - ref;
                err += d * d; ref2 += ref * ref;
            }
            for (int c = n; c < ldy; ++c) padding &= y[1 + r * ldy + c] == -777.f;
        }
        const double rel = std::sqrt(err / ref2);
        std::printf("type=%s T=%d beta=%.0f a_rel_rms=%.8g padding=%s\n", strata::quant::type_info(type)->name,
                    t, beta, rel, padding ? "ok" : "FAIL");
        ok &= padding && rel < 1e-5;
    }
    return ok;
}

void bench(std::mt19937& rng) {
    pf::Gemm gm;
    std::string err;
    if (!gm.init(nullptr, 32ll << 20, err)) { std::fprintf(stderr, "%s\n", err.c_str()); std::exit(2); }
    pf::DenseI8 choices;
    for (auto [n, k] : {std::pair{8192, 2048}, {4096, 2048}, {2048, 4096}, {2048, 2048},
                        {2048, 512}, {512, 2048}, {1024, 2048}}) {
        const bool shared = n <= 1024 || k == 512;
        for (int t : {4096, 16384}) {
            std::vector<uint16_t> x((size_t) t * k);
            for (auto& h : x) h = strata::quant::fp32_to_fp16(std::uniform_real_distribution<float>(-1, 1)(rng));
            Buffer<uint16_t> dx(x.size());
            dx.upload(x);
            Buffer<float> y((size_t) t * n);
            for (Type type : types) {
                if (shared != (type == Type::Q8_0) || (type == Type::Q6_K && k != 4096)) continue;
                const auto w = packed(type, n, k, rng);
                Buffer<uint8_t> dw(w.size());
                dw.upload(w);
                // Same dispatch and timers as serving. Each exact shape/type is new.
                if (!choices.project(gm, (int) type, dw.p, dx.p, y.p, t, n, k, n, k,
                                     shared ? "blk.0.ffn_up_shexp.weight" : "blk.0.attn_q.weight", false)) {
                    std::fprintf(stderr, "unmeasured shape: clear STRATA_PF_DENSE_I8_MASK\n");
                    std::exit(2);
                }
            }
        }
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "--bench") != 0)) {
        std::fprintf(stderr, "usage: hip_dense_i8 [--bench]\n");
        return 2;
    }
    if (!pf::fused::dense_i8_supported((int) Type::Q8_0)) return 77;
    std::mt19937 rng(9060);
    if (argc == 2) { bench(rng); return 0; }
    bool ok = true;
    for (Type type : types) ok &= verify(type, rng);
    return ok ? 0 : 1;
}
