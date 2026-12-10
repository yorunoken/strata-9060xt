// gfx12 dense prompt products. Each prefill instance owns its device's timing decisions.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>

namespace strata::prefill {
class Gemm;

struct DenseI8 {
    bool project(Gemm& gemm, int type, const void* weights, const uint16_t* x, float* y,
                 int64_t t, int64_t n, int64_t k, int64_t ldy, int64_t ldx,
                 const std::string& name, bool first_chunk);

private:
    std::map<std::array<int, 5>, bool> choices; // type, T, N, K, output stride
    std::array<unsigned, 24> checked{};        // projection kinds sampled per GGUF type
};

namespace fused {
bool dense_i8_supported(int type);
// N is a multiple of 128, K of 256. Scratch holds at least 64 activation rows.
void dense_i8_product(int type, const void* weights, const uint16_t* x, float* y, int t, int n, int k,
                      int ldx, int ldy, float beta, void* scratch, size_t bytes, void* stream);
}
}
