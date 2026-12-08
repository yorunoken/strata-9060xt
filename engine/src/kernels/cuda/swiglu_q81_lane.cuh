// One complete warp produces one Q8_1 block. Shared by the global and LDS writers.
#pragma once

#include "strata/kernels/q8_1_finite.hpp"

namespace strata::kernels::mmvq {

template<bool Maximum>
__device__ __forceinline__ float warp_reduce(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_xor_sync(0xffffffff, value, offset, 32);
        if constexpr (Maximum) value = fmaxf(value, other);
        else value += other;
    }
    return value;
}

template<class Q81Block>
__device__ __forceinline__ void swiglu_quantize_lane(const float* gate, const float* up, Q81Block* y, int i) {
    const float gi = gate[i];
    const float xi = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), up[i]);
    const float amax = warp_reduce<true>(fabsf(xi));
    const float sum = warp_reduce<false>(xi);
    const float d = q8_1_finite(amax / 127.0f);   // #606, as native_quantize_q8_1_kernel: finite blocks bit for bit
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / 32].qs[i % 32] = q;
    if (i % 32 == 0) y[i / 32].ds = q8_1_ds(d, sum);
}

}  // namespace strata::kernels::mmvq
