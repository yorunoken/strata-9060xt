#pragma once
// engine/src/glimmer/hip/glimmer_hip_flash_attn.cuh
// Cleanroom AMD Wave32 FP16 WMMA FlashAttention-2 Prefill for Muse-Glimmer 1.5 (GQA 16:1, head_dim=128).
//
// Strict LDS safety: total static LDS = 13.6 KiB (<< 64 KiB RDNA2/3/3.5/4 hardware ceiling, 0 WDDM TDR risk).
// Supports FP16 (0), Q8_0 (1), Q5_0 (2), Q4_0 (3), Q4_1 (4) KV caches + compact modulo SWA rings.
// Compiles cleanly across gfx103x/gfx11xx/gfx12xx; runtime-dispatched on WMMA-capable RDNA3/3.5/4.

#include "glimmer_hip_compat.hpp"
#include "glimmer_hip_wmma.cuh"

#include <cstdint>
#include <type_traits>

namespace strata::glimmer::hip_fa {

namespace detail {

namespace hip_dev = strata::glimmer::hip_dev;
using WmmaF16 = strata::glimmer::hip_wmma::detail::WmmaWave32<_Float16>;
using f16_frag_t = typename WmmaF16::frag_t;
using f32x8_t = strata::glimmer::hip_wmma::detail::f32x8_t;
using i32x8_t = strata::glimmer::hip_wmma::detail::i32x8_t;

__device__ __forceinline__ int fa_sw_slot(int abs_pos, int ring_cap, int sw_mask) {
    if (ring_cap <= 0) return abs_pos;
    if (sw_mask > 0) return abs_pos & sw_mask;
    if (ring_cap == 1) return 0;
    return static_cast<int>(static_cast<uint32_t>(abs_pos) % static_cast<uint32_t>(ring_cap));
}

// 16-lane half-wave DPP max/sum (lanes 0..15 reduce independently of lanes 16..31).
__device__ __forceinline__ float dpp16_max(float v) {
#if GLIMMER_HIP_IS_RDNA_W32
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false)));
    return v;
#else
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 16));
    return v;
#endif
}

__device__ __forceinline__ float dpp16_sum(float v) {
#if GLIMMER_HIP_IS_RDNA_W32
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    return v;
#else
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor(v, o, 16);
    return v;
#endif
}

// Dequantize one KV element (kv_h, d in 0..127) at physical slot `slot` into float.
template <int KV_FMT>
__device__ __forceinline__ float load_kv_elem(
    const void* __restrict__ cache, int slot, int kv_h, int d, int n_kv) {
    constexpr int D = 128;
    const int elem_off = kv_h * D + d;
    if constexpr (KV_FMT == 0) {
        // FP16
        const auto* p = static_cast<const __half*>(cache);
        return __half2float(__ldg(p + static_cast<size_t>(slot) * (n_kv * D) + elem_off));
    } else if constexpr (KV_FMT == 1) {
        // Q8_0: [n_kv*D int8 qs][n_kv*D/32 fp16 scales]
        const int stride = n_kv * D + (n_kv * D / 32) * 2;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int8_t q = static_cast<int8_t>(__ldg(row + elem_off));
        const int grp = elem_off >> 5;
        const uint16_t sb = __ldg(reinterpret_cast<const uint16_t*>(row + n_kv * D + grp * 2));
        return static_cast<float>(q) * __half2float(__ushort_as_half(sb));
    } else if constexpr (KV_FMT == 2) {
        // Q5_0: per 32-elem block (22 B: fp16 d, 4 B qh, 16 B qs)
        const int stride = (n_kv * D / 32) * 22;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem_off >> 5;
        const int loc = elem_off & 31;
        const uint8_t* blk = row + grp * 22;
        const float sc = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        const uint32_t qh = hip_dev::ld_u32_a2(blk + 2);
        const int j = loc & 15;
        const uint8_t qb = __ldg(blk + 6 + j);
        const uint32_t nib = (loc < 16) ? (qb & 0x0Fu) : (qb >> 4);
        const uint32_t hb = ((qh >> loc) & 1u) << 4;
        return static_cast<float>(static_cast<int>(nib | hb) - 16) * sc;
    } else if constexpr (KV_FMT == 3) {
        // Q4_0: per 32-elem block (18 B: fp16 d, 16 B qs)
        const int stride = (n_kv * D / 32) * 18;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem_off >> 5;
        const int loc = elem_off & 31;
        const uint8_t* blk = row + grp * 18;
        const float sc = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        const uint8_t qb = __ldg(blk + 2 + (loc & 15));
        const int nib = (loc < 16) ? static_cast<int>(qb & 0x0Fu) : static_cast<int>(qb >> 4);
        return static_cast<float>(nib - 8) * sc;
    } else {
        // Q4_1 (KV_FMT == 4): per 32-elem block (20 B: fp16 d, fp16 m, 16 B qs)
        const int stride = (n_kv * D / 32) * 20;
        const uint8_t* row = static_cast<const uint8_t*>(cache) + static_cast<size_t>(slot) * stride;
        const int grp = elem_off >> 5;
        const int loc = elem_off & 31;
        const uint8_t* blk = row + grp * 20;
        const float sc = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk))));
        const float mn = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(blk + 2))));
        const uint8_t qb = __ldg(blk + 4 + (loc & 15));
        const int nib = (loc < 16) ? static_cast<int>(qb & 0x0Fu) : static_cast<int>(qb >> 4);
        return static_cast<float>(nib) * sc + mn;
    }
}

// Wave32 FP16 WMMA FlashAttention-2 Prefill:
//   Grid: ((T + 3) / 4, n_kv), Block: 128 threads (4 waves = 4 query tokens x 16 Q heads each).
//   Static LDS: s_k[16][136] (4.35 KiB) + s_vt[128][24] (6.14 KiB) + s_p[4][16][24] (3.07 KiB) = 13.6 KiB!
template <int KV_FMT>
__global__ void __launch_bounds__(128) k_hip_flash_prefill_gqa16_wmma(
    const float* __restrict__ q,
    const void* __restrict__ cache_k,
    const void* __restrict__ cache_v,
    float* __restrict__ out,
    const int* __restrict__ d_pos,
    int T, int n_head, int n_kv, int sw_win, int kv_cap, int sw_mask, float scale) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int D = 128;
    constexpr int GQA = 16;
    constexpr int Q_WAVES = 4;
    constexpr int K_TILE = 16;

    const int pos0 = *d_pos;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int k_sub = strata::glimmer::hip_wmma::detail::wmma_k_offset(hi);

    const int row_base = static_cast<int>(blockIdx.x) * Q_WAVES;
    const int row = row_base + wave;
    const bool row_ok = (row < T);
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h_base = kv_h * GQA;

    // Shared KV tiles + per-wave probability staging (13.6 KiB total LDS << 64 KiB!)
    __shared__ alignas(16) _Float16 s_k[K_TILE][D + 8];
    __shared__ alignas(16) _Float16 s_vt[D][K_TILE + 8];
    __shared__ alignas(16) _Float16 s_p[Q_WAVES][GQA][K_TILE + 8];

    // Load Q[row, h_base + l16, 0..127] into FP16 WMMA fragments (8 fragments per lane, zero LDS!)
    f16_frag_t q_frag[8];
    if (row_ok) {
        const float* qr = q + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                               static_cast<size_t>(h_base + l16)) * D;
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const int d0 = dk * 16 + k_sub;
#if GLIMMER_HIP_IS_GFX12
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 8; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale);
            q_frag[dk] = qf;
#else
            f16_frag_t qf;
#pragma unroll
            for (int j = 0; j < 16; ++j) qf[j] = static_cast<_Float16>(__ldg(qr + d0 + j) * scale);
            q_frag[dk] = qf;
#endif
        }
    } else {
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) q_frag[dk] = WmmaF16::zero_frag();
    }

    // Online softmax state for the 8 heads owned by this lane half (h = wmma_d_row(i, hi)).
    float m_max[8];
    float l_sum[8];
    f32x8_t o_acc[8];  // 8 tiles of 16 output dims -> full 128 head_dim!
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_max[i] = -1e30f;
        l_sum[i] = 0.0f;
        o_acc[i] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const int my_abs = pos0 + row;
    const int min_k_block = (sw_win > 0) ? max(0, (pos0 + row_base) - sw_win + 1) : 0;
    const int max_k_block = pos0 + min(T - 1, row_base + Q_WAVES - 1);
    const int my_k_start  = (sw_win > 0) ? max(0, my_abs - sw_win + 1) : 0;

    for (int k0 = min_k_block; k0 <= max_k_block; k0 += K_TILE) {
        // Cooperatively load K_TILE x 128 K and transposed V into LDS (128 threads -> 16 elems/thread).
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int idx = tid + i * 128;  // 0..2047
            const int kt = idx >> 7;        // 0..15
            const int d  = idx & 127;       // 0..127
            const int kp = k0 + kt;
            if (kp <= max_k_block) {
                const int slot = fa_sw_slot(kp, kv_cap, sw_mask);
                s_k[kt][d]  = static_cast<_Float16>(load_kv_elem<KV_FMT>(cache_k, slot, kv_h, d, n_kv));
                s_vt[d][kt] = static_cast<_Float16>(load_kv_elem<KV_FMT>(cache_v, slot, kv_h, d, n_kv));
            } else {
                s_k[kt][d]  = static_cast<_Float16>(0.0f);
                s_vt[d][kt] = static_cast<_Float16>(0.0f);
            }
        }
        hip_dev::lds_barrier();

        if (row_ok && k0 <= my_abs) {
            // 1. QK^T via 8 FP16 WMMA ops: S[h = wmma_d_row(i, hi), k = l16]
            f32x8_t s_vec = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int dk = 0; dk < 8; ++dk) {
                const f16_frag_t kf = WmmaF16::load_frag(&s_k[l16][dk * 16 + k_sub]);
                s_vec = WmmaF16::mma(q_frag[dk], kf, s_vec);
            }

            // 2. Causal + SWA mask & 16-lane DPP online softmax -> stage P into s_p[wave][h][l16]
            const int kp_lane = k0 + l16;
            const bool k_valid = (kp_lane >= my_k_start) && (kp_lane <= my_abs);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
                const float sc = k_valid ? s_vec[i] : -1e30f;
                const float tile_m = dpp16_max(sc);
                const float new_m  = fmaxf(m_max[i], tile_m);
                const float alpha  = (m_max[i] > -1e29f) ? expf(m_max[i] - new_m) : 0.0f;
                const float p_val  = k_valid ? expf(sc - new_m) : 0.0f;
                const float tile_l = dpp16_sum(p_val);
                // Rescale previous output accumulators across all 8 d-tiles for row i!
#pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    o_acc[dt][i] *= alpha;
                }
                l_sum[i] = l_sum[i] * alpha + tile_l;
                m_max[i] = new_m;
                s_p[wave][h][l16] = static_cast<_Float16>(p_val);
            }

            // Wave-local LDS fence so s_p writes are visible before PV WMMA reads.
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");

            // 3. PV via 8 FP16 WMMA ops: O[h = wmma_d_row(i, hi), d = dt*16 + l16] += P[h, 0..15] * V[0..15, d]
            const f16_frag_t pf = WmmaF16::load_frag(&s_p[wave][l16][k_sub]);
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const f16_frag_t vf = WmmaF16::load_frag(&s_vt[dt * 16 + l16][k_sub]);
                o_acc[dt] = WmmaF16::mma(pf, vf, o_acc[dt]);
            }
        }
        hip_dev::lds_barrier();
    }

    // Write normalized output O[row, h_base + h, d] in FP32.
    if (row_ok) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = strata::glimmer::hip_wmma::detail::wmma_d_row(i, hi);
            const float inv_l = (l_sum[i] > 0.0f) ? (1.0f / l_sum[i]) : 0.0f;
            float* out_r = out + (static_cast<size_t>(row) * static_cast<size_t>(n_head) +
                                  static_cast<size_t>(h_base + h)) * D;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                out_r[dt * 16 + l16] = o_acc[dt][i] * inv_l;
            }
        }
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)out; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)sw_win; (void)kv_cap; (void)sw_mask; (void)scale;
#endif
}

#if GLIMMER_HIP_IS_GFX12
// One 16-dim piece of a cached key and value, fetched into registers while the wave still computes the tile before.
template <int KV_FMT>
struct KvPiece {
    uint4 k[KV_FMT == 0 ? 2 : 1], v[KV_FMT == 0 ? 2 : 1];
    float ks, vs;
};

template <int KV_FMT>
__device__ __forceinline__ KvPiece<KV_FMT> fetch_kv_piece(const void* __restrict__ ck, const void* __restrict__ cv,
                                                          int slot, int kv_h, int seg, int n_kv) {
    constexpr int D = 128;
    const int off = kv_h * D + seg * 16;
    KvPiece<KV_FMT> b;
    if constexpr (KV_FMT == 0) {
        const auto* kp = reinterpret_cast<const uint4*>(static_cast<const __half*>(ck) + static_cast<size_t>(slot) * (n_kv * D) + off);
        const auto* vp = reinterpret_cast<const uint4*>(static_cast<const __half*>(cv) + static_cast<size_t>(slot) * (n_kv * D) + off);
        b.k[0] = __ldg(kp); b.k[1] = __ldg(kp + 1);
        b.v[0] = __ldg(vp); b.v[1] = __ldg(vp + 1);
        b.ks = b.vs = 1.0f;
    } else {
        const size_t base = static_cast<size_t>(slot) * (n_kv * D + (n_kv * D / 32) * 2);
        const auto* kr = static_cast<const uint8_t*>(ck) + base;
        const auto* vr = static_cast<const uint8_t*>(cv) + base;
        b.k[0] = __ldg(reinterpret_cast<const uint4*>(kr + off));
        b.v[0] = __ldg(reinterpret_cast<const uint4*>(vr + off));
        b.ks = __half2float(__ldg(reinterpret_cast<const __half*>(kr + n_kv * D) + (off >> 5)));
        b.vs = __half2float(__ldg(reinterpret_cast<const __half*>(vr + n_kv * D) + (off >> 5)));
    }
    return b;
}

// 16 cached elements as two FP16 WMMA halves.
template <int KV_FMT>
__device__ __forceinline__ void kv_piece_f16(const uint4* __restrict__ w, float scale, f16_frag_t (&out)[2]) {
    if constexpr (KV_FMT == 0) {
        out[0] = __builtin_bit_cast(f16_frag_t, w[0]);
        out[1] = __builtin_bit_cast(f16_frag_t, w[1]);
    } else {
        const uint32_t x[4] = {w[0].x, w[0].y, w[0].z, w[0].w};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int q = static_cast<int>(x[j >> 2] << (24 - 8 * (j & 3))) >> 24;
            out[j >> 3][j & 7] = static_cast<_Float16>(static_cast<float>(q) * scale);
        }
    }
}

#endif  // GLIMMER_HIP_IS_GFX12

// GQA 16:1 attention on gfx12, 16 query tokens per workgroup (one wave each, its 16 heads side by side in the lanes).
// All 16 share one copy of the keys and values in LDS, 64 at a time. S^T = K Q^T and O^T = V^T P^T keep a head in the
// same lane throughout, so the softmax runs in registers and its result already is the WMMA operand for V.
// FINE keeps what FP16 would round away. Q8_0 keys: S in integers, the query as 15-bit fixed point in two int8 halves and
// the key's scale applied to the FP32 sum. FP16 keys: the query as an FP16 pair. Both: P (times the value's scale) as an
// FP16 pair against exact values. Error against exact math ~1e-6 instead of ~3e-4.
//   SPLIT = false: grid ((T + 15) / 16, n_kv), writes the finished output (prefill).
//   SPLIT = true:  grid ((T + 15) / 16, n_kv, n_splits), writes partials for k_gqa_split_reduce (drafts).
template <int KV_FMT, bool SPLIT, bool FINE>
__global__ void __launch_bounds__(512) k_hip_gqa16_wmma(
    const float* __restrict__ q, const void* __restrict__ cache_k, const void* __restrict__ cache_v,
    float* __restrict__ out, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int sw_win, int kv_cap, int sw_mask,
    float scale, int n_splits) {
#if GLIMMER_HIP_IS_GFX12
    constexpr int D = 128, GQA = 16, NW = 16, KT = 64, KB = KT / 16;
    // P is staged this many powers of two higher, away from FP16's coarse end near 0; l carries the same factor, so it cancels.
    constexpr float kLift = (FINE && KV_FMT == 1) ? 6.0f : 15.0f;
    constexpr float kLog2e = 1.4426950408889634074f, kLn2 = 0.6931471805599453094f;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int k_sub = hi * 8;
    const int row0 = static_cast<int>(blockIdx.x) * NW;
    const int row  = row0 + wave;
    if (row0 >= T) return;  // pad_grid's empty blocks
    const bool row_ok = row < T;
    const int kv_h = static_cast<int>(blockIdx.y);
    const int h = kv_h * GQA + l16;
    const int sp = SPLIT ? static_cast<int>(blockIdx.z) : 0;

    const int pos0 = *d_pos;
    const int my_end   = pos0 + row + 1;
    const int my_start = (sw_win > 0) ? max(0, my_end - sw_win) : 0;
    int k_begin = (sw_win > 0) ? max(0, pos0 + row0 + 1 - sw_win) : 0;
    int k_end   = pos0 + min(T, row0 + NW);
    if (SPLIT) {
        const int chunk = ((k_end - k_begin + n_splits - 1) / n_splits + KT - 1) & ~(KT - 1);
        k_begin += sp * chunk;
        k_end = min(k_end, k_begin + chunk);
    }

    constexpr bool INT_K = FINE && KV_FMT == 1;
    using WmmaS8 = strata::glimmer::hip_wmma::detail::WmmaWave32<int8_t>;
    using KElem = std::conditional_t<INT_K, int8_t, _Float16>;
    __shared__ alignas(16) KElem s_k[KT][D + 8];
    __shared__ alignas(16) _Float16 s_vt[D][KT + 8];
    __shared__ alignas(16) float s_ks[INT_K ? 4 : 1][KT];
    __shared__ alignas(16) float s_vs[INT_K ? 4 : 1][KT];

    f16_frag_t qf[8], qf_lo[8];
    typename WmmaS8::frag_t qi[8], qi_lo[8];
    float qi_scale = 0.0f;
    f32x8_t o_acc[8];
#pragma unroll
    for (int dk = 0; dk < 8; ++dk) {
        o_acc[dk] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        qf[dk] = qf_lo[dk] = WmmaF16::zero_frag();
        qi[dk] = qi_lo[dk] = typename WmmaS8::frag_t{0, 0};
    }
    if (row_ok && k_begin < k_end) {
        const float* qr = q + (static_cast<size_t>(row) * n_head + h) * D + k_sub;
        const float sc = scale * kLog2e;
        f32x8_t qv[8];
#pragma unroll
        for (int dk = 0; dk < 8; ++dk) {
            const float4 a = __ldg(reinterpret_cast<const float4*>(qr + dk * 16));
            const float4 b = __ldg(reinterpret_cast<const float4*>(qr + dk * 16 + 4));
            qv[dk] = f32x8_t{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w} * sc;
        }
        if constexpr (INT_K) {
            float mx = 0.0f;
#pragma unroll
            for (int dk = 0; dk < 8; ++dk)
#pragma unroll
                for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(qv[dk][j]));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
            constexpr float kMax = 127.0f * 128.0f;
            qi_scale = mx / kMax;
            const float inv = (mx > 0.0f) ? kMax / mx : 0.0f;
#pragma unroll
            for (int dk = 0; dk < 8; ++dk)
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int v = static_cast<int>(rintf(qv[dk][j] * inv));
                    const int up = (v + 64) >> 7;
                    qi[dk][j >> 2]    |= (up & 0xff) << (8 * (j & 3));
                    qi_lo[dk][j >> 2] |= ((v - up * 128) & 0xff) << (8 * (j & 3));
                }
        } else {
#pragma unroll
            for (int dk = 0; dk < 8; ++dk)
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const _Float16 up = static_cast<_Float16>(qv[dk][j]);
                    qf[dk][j] = up;
                    if constexpr (FINE) qf_lo[dk][j] = static_cast<_Float16>(qv[dk][j] - static_cast<float>(up));
                }
        }
    }

    // Softmax state of this lane's head. Both wave halves hold the same m; l is the half's own share until the end.
    float m = -INFINITY, l = 0.0f;

    const int ld_key = tid >> 3, ld_seg = tid & 7;
    const auto fetch = [&](int k0) {
        const int kp = min(k0 + ld_key, k_end - 1);
        return fetch_kv_piece<KV_FMT>(cache_k, cache_v, fa_sw_slot(kp, kv_cap, sw_mask), kv_h, ld_seg, n_kv);
    };
    const auto commit = [&](const KvPiece<KV_FMT>& b) {
        f16_frag_t kf[2], vf[2];
        if constexpr (INT_K) {
            *reinterpret_cast<uint4*>(&s_k[ld_key][ld_seg * 16]) = b.k[0];
            if ((ld_seg & 1) == 0) {
                s_ks[ld_seg >> 1][ld_key] = b.ks;
                s_vs[ld_seg >> 1][ld_key] = b.vs;
            }
            kv_piece_f16<KV_FMT>(b.v, 1.0f, vf);
        } else {
            kv_piece_f16<KV_FMT>(b.k, b.ks, kf);
            kv_piece_f16<KV_FMT>(b.v, b.vs, vf);
            *reinterpret_cast<uint4*>(&s_k[ld_key][ld_seg * 16])     = __builtin_bit_cast(uint4, kf[0]);
            *reinterpret_cast<uint4*>(&s_k[ld_key][ld_seg * 16 + 8]) = __builtin_bit_cast(uint4, kf[1]);
        }
#pragma unroll
        for (int j = 0; j < 16; ++j) s_vt[ld_seg * 16 + j][ld_key] = vf[j >> 3][j & 7];
    };

    if (k_begin < k_end) {
        KvPiece<KV_FMT> piece = fetch(k_begin);
        for (int k0 = k_begin; k0 < k_end; k0 += KT) {
            commit(piece);
            hip_dev::lds_barrier();
            if (k0 + KT < k_end) piece = fetch(k0 + KT);

            if (row_ok && k0 < my_end && k0 + KT > my_start) {
                f32x8_t s[KB];
#pragma unroll
                for (int kb = 0; kb < KB; ++kb) {
                    s[kb] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
                    if constexpr (INT_K) {
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            i32x8_t up = {0, 0, 0, 0, 0, 0, 0, 0}, lo = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                            for (int dk = 2 * b; dk < 2 * b + 2; ++dk) {
                                const auto kf = WmmaS8::load_lds(&s_k[kb * 16 + l16][dk * 16], hi);
                                up = WmmaS8::mma(kf, qi[dk], up);
                                lo = WmmaS8::mma(kf, qi_lo[dk], lo);
                            }
                            const f32x8_t ks = *reinterpret_cast<const f32x8_t*>(&s_ks[b][kb * 16 + k_sub]);
#pragma unroll
                            for (int i = 0; i < 8; ++i)
                                s[kb][i] = fmaf(static_cast<float>(up[i] * 128 + lo[i]), ks[i], s[kb][i]);
                        }
                        s[kb] *= qi_scale;
                    } else {
#pragma unroll
                        for (int dk = 0; dk < 8; ++dk) {
                            const f16_frag_t kf = WmmaF16::load_frag(&s_k[kb * 16 + l16][dk * 16 + k_sub]);
                            s[kb] = WmmaF16::mma(kf, qf[dk], s[kb]);
                            if constexpr (FINE) s[kb] = WmmaF16::mma(kf, qf_lo[dk], s[kb]);
                        }
                    }
                }
                if (k0 < my_start || k0 + KT > min(my_end, k_end)) {
                    const int lo = my_start - k0 - k_sub, up = min(my_end, k_end) - k0 - k_sub;
#pragma unroll
                    for (int kb = 0; kb < KB; ++kb)
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                            if (kb * 16 + i < lo || kb * 16 + i >= up) s[kb][i] = -INFINITY;
                }
                float tm = s[0][0];
#pragma unroll
                for (int kb = 0; kb < KB; ++kb)
#pragma unroll
                    for (int i = 0; i < 8; ++i) tm = fmaxf(tm, s[kb][i]);
                tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 16));
                if (__builtin_amdgcn_ballot_w32(tm > m) != 0) {
                    const float new_m = fmaxf(m, tm);
                    const float corr = exp2f(m - new_m);
                    m = new_m;
                    l *= corr;
#pragma unroll
                    for (int dt = 0; dt < 8; ++dt) o_acc[dt] *= corr;
                }
#pragma unroll
                for (int kb = 0; kb < KB; ++kb)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        s[kb][i] = exp2f(s[kb][i] - m + kLift);
                        l += s[kb][i];
                    }
                constexpr int VB = INT_K ? 4 : 1;  // value blocks with a scale of their own
#pragma unroll
                for (int b = 0; b < VB; ++b)
#pragma unroll
                    for (int kb = 0; kb < KB; ++kb) {
                        f32x8_t p = s[kb];
                        if constexpr (INT_K) p *= *reinterpret_cast<const f32x8_t*>(&s_vs[b][kb * 16 + k_sub]);
                        f16_frag_t pf, pf_lo;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            pf[i] = static_cast<_Float16>(p[i]);
                            if constexpr (FINE) pf_lo[i] = static_cast<_Float16>(p[i] - static_cast<float>(pf[i]));
                        }
#pragma unroll
                        for (int dt = b * (8 / VB); dt < (b + 1) * (8 / VB); ++dt) {
                            const f16_frag_t vf = WmmaF16::load_frag(&s_vt[dt * 16 + l16][kb * 16 + k_sub]);
                            o_acc[dt] = WmmaF16::mma(vf, pf, o_acc[dt]);
                            if constexpr (FINE) o_acc[dt] = WmmaF16::mma(vf, pf_lo, o_acc[dt]);
                        }
                    }
            }
            hip_dev::lds_barrier();
        }
    }

    if (!row_ok) return;
    l += __shfl_xor_sync(0xffffffffu, l, 16);
    const size_t rh = static_cast<size_t>(row) * n_head + h;
    float* dst;
    if constexpr (SPLIT) {
        const size_t ml = rh * n_splits + sp;
        if (hi == 0) {
            part_m[ml] = m * kLn2;
            part_l[ml] = l;
        }
        dst = out + ml * D + k_sub;
        if (!(l > 0.0f)) return;  // the reducer skips a split with l = 0
    } else {
        dst = out + rh * D + k_sub;
        const float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) o_acc[dt] *= inv_l;
    }
#pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        const auto& o = o_acc[dt];
        *reinterpret_cast<float4*>(dst + dt * 16)     = make_float4(o[0], o[1], o[2], o[3]);
        *reinterpret_cast<float4*>(dst + dt * 16 + 4) = make_float4(o[4], o[5], o[6], o[7]);
    }
#else
    (void)q; (void)cache_k; (void)cache_v; (void)out; (void)part_m; (void)part_l; (void)d_pos;
    (void)T; (void)n_head; (void)n_kv; (void)sw_win; (void)kv_cap; (void)sw_mask; (void)scale; (void)n_splits;
#endif
}

}  // namespace detail

// Dispatch Wave32 FP16 WMMA FlashAttention-2 Prefill for GQA 16:1 (head_dim=128).
// Returns false on RDNA2 (no WMMA) or unsupported shapes so caller uses scalar Wave32 FlashPrefill.
inline bool launch_flash_prefill_wmma(
    int kv_fmt, const float* q, const void* cache_k, const void* cache_v, float* out,
    const int* d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale, hipStream_t stream) {
    if (!strata::glimmer::hip_wmma::device_has_wmma() ||
        head_dim != 128 || n_kv <= 0 || (n_head / n_kv) != 16 || (n_head % n_kv) != 0 || T < 16) {
        return false;
    }
    const int sw_mask = (kv_cap <= 0) ? -1 : (((kv_cap & (kv_cap - 1)) == 0) ? (kv_cap - 1) : 0);
    const dim3 grid(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>(n_kv));
    switch (kv_fmt) {
        case 0:
            detail::k_hip_flash_prefill_gqa16_wmma<0><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 1:
            detail::k_hip_flash_prefill_gqa16_wmma<1><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 2:
            detail::k_hip_flash_prefill_gqa16_wmma<2><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 3:
            detail::k_hip_flash_prefill_gqa16_wmma<3><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        case 4:
            detail::k_hip_flash_prefill_gqa16_wmma<4><<<grid, 128, 0, stream>>>(
                q, cache_k, cache_v, out, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale);
            return hipGetLastError() == hipSuccess;
        default:
            return false;
    }
}

// For gfx12 (the caller checks), FP16 (0) and Q8_0 (1) caches. part_m / part_l null: the finished output goes to `out` (prefill).
// Otherwise partials for launch_gqa_split_reduce. False: a shape or cache it does not take.
inline bool launch_gqa16_wmma(
    int kv_fmt, const float* q, const void* cache_k, const void* cache_v,
    float* out, float* part_m, float* part_l, const int* d_pos, int T, int n_head, int n_kv, int head_dim,
    int sw_win, int kv_cap, float scale, int n_splits, hipStream_t stream) {
    if (head_dim != 128 || n_kv <= 0 || n_head != 16 * n_kv || (kv_fmt != 0 && kv_fmt != 1)) return false;
    const bool split = part_m != nullptr;
    const int sw_mask = (kv_cap <= 0) ? -1 : (((kv_cap & (kv_cap - 1)) == 0) ? (kv_cap - 1) : 0);
    const dim3 grid(static_cast<unsigned>((T + 15) / 16), static_cast<unsigned>(n_kv), static_cast<unsigned>(split ? n_splits : 1));
#define GLIMMER_GQA16_LAUNCH(FMT, SPLIT, FINE) \
    detail::k_hip_gqa16_wmma<FMT, SPLIT, FINE><<<grid, 512, 0, stream>>>( \
        q, cache_k, cache_v, out, part_m, part_l, d_pos, T, n_head, n_kv, sw_win, kv_cap, sw_mask, scale, n_splits)
    if (kv_fmt == 0) { if (split) GLIMMER_GQA16_LAUNCH(0, true, true); else GLIMMER_GQA16_LAUNCH(0, false, false); }
    else             { if (split) GLIMMER_GQA16_LAUNCH(1, true, true); else GLIMMER_GQA16_LAUNCH(1, false, false); }
#undef GLIMMER_GQA16_LAUNCH
    return hipGetLastError() == hipSuccess;
}

}  // namespace strata::glimmer::hip_fa
