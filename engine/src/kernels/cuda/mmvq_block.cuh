// Q8_0 math from native_mmvq.cu (ggml, MIT). Two logical 128-thread blocks share a HIP workgroup.
#pragma once

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/pdl.hpp"
#include "s26_tsum.cuh"
#include "swiglu_q81_lane.cuh"

namespace strata::kernels::mmvq {

__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
#if defined(__HIPCC__) && (defined(__gfx1200__) || defined(__gfx1201__))
    int value;
    __builtin_memcpy(&value, static_cast<const uint16_t*>(ptr) + 2 * i32, sizeof(int));
    return value;
#else
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32] << 0;
    value |= x[2 * i32 + 1] << 16;
    return value;
#endif
}

template<class Q80Block, class Q81Block>
struct Q80Traits {
    using Block = Q80Block;
    static constexpr int DIV = 32, T = 4, KBY = 1, BPI = 32;
    __device__ static int kqs(int tid) { return 2 * (tid % 4); }
    struct W { int v[2]; float d0; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) r.v[i] = load_int_b2(w->qs, iqs + i);
        r.d0 = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
            sumi = STRATA_DP4A(r.v[i], u, sumi);
        }
        const float d1 = __low2float(x->ds);
        return r.d0 * d1 * float(sumi);
    }
};

__device__ __forceinline__ float warp_sum(float x) { return warp_reduce<false>(x); }

// Each half computes its own rows with native_mmvq_multi_kernel's reduction order.
// Both halves reach the barrier and have disjoint reduction scratch.
template<class F, int NCOLS, int ROWS, bool PAIR, class Q81Block>
__device__ __forceinline__ void multi_block(int tile, const typename F::Block* __restrict__ w,
        const Q81Block* x_, float* y_, int n_in, int n_out,
        const typename F::Block* __restrict__ w2 = nullptr, float* __restrict__ y2 = nullptr) {
    constexpr int NW = 4, WARPS = 4, WARP = 32, Q8K = 32;
    constexpr bool TS = false;
#define STRATA_MLP_PACKED_BLOCKS
#include "mmvq_multi_body.cuh"
#undef STRATA_MLP_PACKED_BLOCKS
}

}  // namespace strata::kernels::mmvq
