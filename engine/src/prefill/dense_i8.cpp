#include "dense_i8.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string_view>
#include <vector>

namespace strata::prefill {
namespace {

void check(hipError_t rc) {
    if (rc != hipSuccess) {
        std::fprintf(stderr, "prefill dense int8: %s\n", hipGetErrorString(rc));
        std::exit(1);
    }
}

unsigned projection_kind(const std::string& name) {
    // LayerView::name returns blk.<layer>.<suffix>.
    const auto dot = name.find('.', 4);
    if (dot == std::string::npos) return 0;
    const auto suffix = std::string_view(name).substr(dot + 1);
    if (suffix == "attn_qkv.weight") return 1;
    if (suffix == "attn_gate.weight") return 2;
    if (suffix == "ssm_out.weight") return 4;
    if (suffix == "attn_q.weight") return 8;
    if (suffix == "attn_output.weight") return 16;
    if (suffix == "ffn_gate_shexp.weight") return 32;
    if (suffix == "ffn_up_shexp.weight") return 64;
    if (suffix == "ffn_down_shexp.weight") return 128;
    return 0;
}

struct ActPair { int8_t code[64]; float scale[2], sum[2]; };
static_assert(sizeof(ActPair) == 80);

// Read a few real rows, including the last one, before the next projection reuses the scratch.
// Both GPU results have the original T, N and output stride. The scalar decoder is independent of WMMA.
bool parity(Gemm& gm, int type, const void* w, const uint16_t* x, float* y, int t, int n, int k,
            int ldy, const std::string& name) {
    const auto stream = static_cast<hipStream_t>(gm.stream());
    const size_t row_bytes = quant::row_bytes(type, k);
    const int groups = k / 64;
    const size_t scratch_bytes = gm.scratch_elems() * sizeof(uint16_t);
    const int slab = std::min<size_t>(t, scratch_bytes / (groups * sizeof(ActPair)) / 64 * 64);
    const int last = (t - 1) / slab * slab;
    const int rows = std::min(4, t - last);
    const int col = n / 2 - 5; // cross both a wave tile and a block boundary
    constexpr int cols = 64;
    std::vector<uint8_t> packed(cols * row_bytes);
    std::vector<ActPair> act(rows * groups);
    std::vector<float> di8(rows * cols), fp16(rows * cols), weights(k);
    auto copy = [&](void* dst, const void* src, size_t bytes) {
        check(hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToHost, stream));
    };
    auto sample = [&](float* dst) {
        check(hipMemcpy2DAsync(dst, cols * sizeof(float), y + (size_t) (t - rows) * ldy + col,
                               ldy * sizeof(float), cols * sizeof(float), rows, hipMemcpyDeviceToHost, stream));
    };
    sample(di8.data());
    copy(act.data(), reinterpret_cast<const ActPair*>(gm.scratch()) + (size_t) (t - rows - last) * groups,
         act.size() * sizeof(ActPair));
    copy(packed.data(), static_cast<const uint8_t*>(w) + col * row_bytes, packed.size());
    kernels::dequant_f16(type, w, 0, n, k, gm.scratch(), stream);
    gm.f16(x, gm.scratch(), y, t, n, k, ldy);
    sample(fp16.data());
    check(hipStreamSynchronize(stream));

    int bad_sums = 0;
    for (const auto& pair : act) {
        for (int h = 0; h < 2; ++h) {
            int sum = 0;
            for (int j = 0; j < 32; ++j) sum += pair.code[32 * h + j];
            bad_sums += sum != pair.sum[h];
        }
    }
    double ae = 0, ar = 0, be = 0, br = 0;
    for (int c = 0; c < cols; ++c) {
        if (!quant::dequant_row(static_cast<quant::Type>(type), packed.data() + c * row_bytes, weights.data(), k))
            return false;
        for (int r = 0; r < rows; ++r) {
            double ref = 0;
            for (int j = 0; j < k; ++j) {
                const auto& pair = act[r * groups + j / 64];
                ref += double(weights[j]) * pair.code[j % 64] * pair.scale[(j / 32) % 2];
            }
            const int at = r * cols + c;
            const double a = di8[at] - ref, b = double(di8[at]) - fp16[at];
            ae += a * a; ar += ref * ref;
            be += b * b; br += double(fp16[at]) * fp16[at];
        }
    }
    const double a = std::sqrt(ae / std::max(ar, 1e-60)), b = std::sqrt(be / std::max(br, 1e-60));
    const bool ok = a < 1e-5 && std::isfinite(b) && bad_sums == 0;
    std::fprintf(stderr, "DI8_PARITY name=%s type=%s T=%d N=%d K=%d row0=%d rows=%d col0=%d cols=%d "
                         "a_rel_rms=%.8g b_rel_rms=%.8g bad_sums=%d %s\n", name.c_str(), quant::type_info(type)->name,
                         t, n, k, t - rows, rows, col, cols, a, b, bad_sums, ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

bool DenseI8::project(Gemm& gm, int type, const void* w, const uint16_t* x, float* y, int64_t t, int64_t n, int64_t k,
                      int64_t ldy, int64_t ldx, const std::string& name, bool first_chunk) {
    static const unsigned mask = [] {
        const char* v = std::getenv("STRATA_PF_DENSE_I8_MASK");
        const unsigned bits = v ? static_cast<unsigned>(std::strtoul(v, nullptr, 0)) : 63u;
        return (bits & 31u) | ((bits & 32u) ? 224u : 0u); // one user bit selects all three shared projections
    }();
    static const bool diagnose = [] {
        const char* v = std::getenv("STRATA_PF_DI8_PARITY");
        return v && std::strcmp(v, "1") == 0;
    }();
    const unsigned kind = projection_kind(name);
    ldy = ldy ? ldy : n;
    if (!(mask & kind) || t <= 0 || t > 32768 || n < 128 || n > 8192 || n % 128 || k < 256 || k > 4096 || k % 256 ||
        (ldx && ldx != k) || ldy < n || ldy > std::numeric_limits<int>::max() || n * k > gm.scratch_elems() ||
        (t < 256 && !(diagnose && first_chunk)) || (unsigned) type >= checked.size()) return false;
    const bool sample = diagnose && first_chunk && !(checked[type] & kind);
    if (t < 256 && !sample) return false;
    const auto stream = static_cast<hipStream_t>(gm.stream());
    auto i8 = [&] {
        fused::dense_i8_product(type, w, x, y, t, n, k, k, ldy, 0, gm.scratch(), gm.scratch_elems() * 2, stream);
    };
    const std::array<int, 5> key{type, (int) t, (int) n, (int) k, (int) ldy};
    const auto known = choices.find(key);
    if (!sample && known != choices.end()) {
        if (known->second) i8();
        return known->second;
    }
    if (!fused::dense_i8_supported(type)) return false;
    hipStreamCaptureStatus capture;
    check(hipStreamIsCapturing(stream, &capture));
    if (capture != hipStreamCaptureStatusNone) return false;
    if (sample) {
        i8();
        if (!parity(gm, type, w, x, y, t, n, k, ldy, name)) {
            std::fprintf(stderr, "prefill dense int8: parity failed for %s\n", name.c_str());
            std::exit(1);
        }
        checked[type] |= kind;
        if (t < 256) return true; // parity left the FP16 result in Y
        if (known != choices.end()) {
            if (known->second) i8();
            return true;
        }
    }

    // Beta is zero at these projection calls. Reuse the real destination so calibration
    // needs no extra VRAM. FP16 gets an already-dequantized weight; int8 pays for quantizing X.
    auto dequant = [&] { kernels::dequant_f16(type, w, 0, n, k, gm.scratch(), stream); };
    auto fp16 = [&] { gm.f16(x, gm.scratch(), y, t, n, k, ldy); };
    i8();
    dequant();
    fp16();
    hipEvent_t start, stop;
    check(hipEventCreate(&start));
    check(hipEventCreate(&stop));
    auto time = [&](bool candidate) {
        if (!candidate) dequant();
        check(hipEventRecord(start, stream));
        if (candidate) i8(); else fp16();
        check(hipEventRecord(stop, stream));
        check(hipEventSynchronize(stop));
        float ms;
        check(hipEventElapsedTime(&ms, start, stop));
        return ms;
    };
    std::array<float, 3> control{}, candidate{};
    for (int i = 0; i < 3; ++i) {
        if (i % 2 == 0) candidate[i] = time(true);
        control[i] = time(false);
        if (i % 2 != 0) candidate[i] = time(true);
    }
    check(hipEventDestroy(stop));
    check(hipEventDestroy(start));
    std::sort(control.begin(), control.end());
    std::sort(candidate.begin(), candidate.end());
    const bool take = candidate[1] < 0.97f * control[1];
    choices.emplace(key, take);
    std::fprintf(stderr, "DI8_TIME name=%s type=%s T=%lld N=%lld K=%lld fp16_ms=%.4f int8_ms=%.4f keep=%s\n",
                 name.c_str(), quant::type_info(type)->name, (long long) t, (long long) n, (long long) k,
                 control[1], candidate[1], take ? "int8" : "fp16");
    if (take) i8(); // the last timing left the FP16 result in Y
    return true;
}
}  // namespace strata::prefill
