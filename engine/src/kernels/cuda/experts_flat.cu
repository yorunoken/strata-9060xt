// RX 9060 XT decode windows. Keep the mode-8 per-lane accumulation and xor order.
// IQ codebooks stay in the read-only device arrays. Only the sign masks and the
// gate/up results for one or two entries cross waves in LDS.
#include "experts_flat.cuh"
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "mmvq_flat.cuh"
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

namespace strata::kernels {
namespace {
using namespace flat;
using Ptr = unsigned long long;
struct Args {
    const Ptr* ptr;
    const int *start, *count, *dst, *tok;
    const uint8_t* x;
    block_q8_1* hq;
    float* out;
    size_t up, down;
};

// The pointer table contains device addresses. Recover the global address space
// after the integer load so clang can use global_load with a scalar base.
__device__ const uint8_t* global(Ptr p) {
    return (const uint8_t*)(const uint8_t __attribute__((address_space(1)))*)p;
}
// Same LDS-only fence as iq_sync_lds in iq_kernels.cu.
__device__ void sync_lds() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
    __syncthreads();
#endif
}

// Each lane consumes one 32-value piece of a 256-value block. S is the
// GGUF block size. Masks stores the low and high four-byte halves separately.
template<int T> struct IQ {
    static constexpr int S = T == 16 ? 66 : T == 17 ? 74 : T == 18 ? 98 : T == 21 ? 110 : T == 22 ? 82 : 56;
    static constexpr int Masks = T == 21 || T == 22 ? 512 : T == 29 ? 0 : 256;
    static constexpr int Size = Masks ? Masks : 1;
    __device__ static void stage(uint32_t* table, int id, int nt) {
        for (int i = id; i < Masks / 2; i += nt) {
            uint32_t lo, hi;
            if constexpr (Masks == 256) {
                uint64_t m = ksigns64[i];
                lo = uint32_t(m); hi = uint32_t(m >> 32);
            } else {
                auto mask = [](uint32_t v) {
                    uint32_t b = ((v & 15) * 0x204081u) & 0x01010101u;
                    return b * (T == 21 ? 254u : 255u);
                };
                lo = mask(i); hi = mask(i >> 4);
            }
            table[i] = lo;
            table[Masks / 2 + i] = hi;
        }
    }
    struct W { uint2 q, sc; uint32_t h, sign, scale, d; };
    __device__ static W load(const uint8_t* row, int k) {
        uint32_t p = k & 7, b = lane_off(k / 8 * S);
        W w{};
        if constexpr (T == 29) {
            w.q.x = ld32(row, lane_off(b + p * 4));
            w.h = ld16(row + 32, lane_off(b + p * 2));
            w.sc = ld64(row + 48, b);
        } else {
            w.d = ld16(row, b);
            if constexpr (T == 22) {
                w.q.x = ld32(row + 2, lane_off(b + p * 4));
                w.sign = ld32(row + 34, lane_off(b + p * 4));
            } else w.q = ld64(row + 2, lane_off(b + p * 8));
            if constexpr (T == 16) w.sign = w.q.y;
            if constexpr (T == 18) w.sign = ld32(row + 66, lane_off(b + p * 4));
            if constexpr (T == 21 || T == 22) w.h = row[66 + lane_off(b + p)];
            if constexpr (T == 21) {
                w.sign = ld32(row + 74, lane_off(b + p * 4));
                w.scale = row[106 + lane_off(b + p / 2)];
            }
            if constexpr (T == 17 || T == 22) w.scale = row[(T == 17 ? 66 : 74) + lane_off(b + p)];
        }
        return w;
    }
    struct D { int g[8]; };
    __device__ static D decode(const W& w, const uint32_t* table, int) {
        D d;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q = (j < 2 ? w.q.x : w.q.y) >> (16 * (j % 2));
            uint32_t a, b;
            if constexpr (T == 29) {
                const uint32_t h = w.h >> (4 * j);
                const uint32_t v = iq1s_grid_gpu[((w.q.x >> (8 * j)) & 255) | ((h & 7) << 8)];
                a = v & 0x0f0f0f0f; b = (v >> 4) & 0x0f0f0f0f;
            } else {
                if constexpr (T == 18 || T == 21) {
                    const uint32_t h = w.h >> (2 * j);
                    const auto* grid = T == 21 ? iq3s_grid : iq3xxs_grid;
                    a = grid[(q & 255) | ((h & 1) << 8)];
                    b = grid[((q >> 8) & 255) | ((h & 2) << 7)];
                } else {
                    uint32_t idx = (w.q.x >> (8 * j)) & 255;
                    if constexpr (T == 17) idx = q & 511;
                    if constexpr (T == 22) idx |= ((w.h >> (2 * j)) & 3) << 8;
                    const auto* grid = T == 16 ? iq2xxs_grid : T == 17 ? iq2xs_grid : iq2s_grid;
                    uint64_t v = grid[idx];
                    a = uint32_t(v); b = uint32_t(v >> 32);
                }
                const uint32_t sign = T == 17 ? (q >> 9) & 127 :
                                      Masks == 256 ? (w.sign >> (7 * j)) & 127 : (w.sign >> (8 * j)) & 255;
                uint32_t m = table[sign], n = table[Masks / 2 + sign];
                a ^= m; b ^= n;
                // IQ3_S grid bytes are odd: flipping bits 1..7 alone negates each signed byte.
                if constexpr (T != 21) { a += m & 0x01010101; b += n & 0x01010101; }
            }
            d.g[2 * j] = a;
            d.g[2 * j + 1] = b;
        }
        return d;
    }
    __device__ static float dot(const W& w, const D& codes, const IQ4XS::X& x, int p) {
        int s[2] = {};
        float delta[2] = {};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int a = codes.g[2 * j], b = codes.g[2 * j + 1];
            if constexpr (T == 29) {
                int y = dot4(0x01010101, x.u[2 * j + 1], dot4(0x01010101, x.u[2 * j], 0));
                delta[j / 2] += ((w.h >> (4 * j)) & 8 ? -1.125f : -0.875f) * y;
            }
            constexpr bool split = T == 17 || T == 22 || T == 29;
            int& v = s[split ? j / 2 : 0];
            v = dot4(b, x.u[2 * j + 1], dot4(a, x.u[2 * j], v));
        }
        if constexpr (T == 29) {
            const uint32_t d = ((w.sc.x >> 12) & 15) | ((w.sc.x >> 24) & 240) |
                               ((w.sc.y >> 4) & 3840) | (w.sc.y & 0xf0000000) >> 16;
            const int sc = (p < 4 ? w.sc.x : w.sc.y) >> (16 * ((p / 2) & 1) + 6 * (p & 1));
            return (h2f(d) * x.d) * ((s[0] + delta[0]) * (2 * (sc & 7) + 1) +
                                     (s[1] + delta[1]) * (2 * ((sc >> 3) & 7) + 1));
        }
        const float d = h2f(w.d) * x.d;
        // IQ3_S: 32 * 15 * 128 * 31 < 2^24. Other IQ formats keep their
        // signed integer divisions, including truncation towards zero.
        if constexpr (T == 21) return d * (float(s[0]) * (1 + 2 * ((w.scale >> (4 * (p & 1))) & 15)));
        if constexpr (T == 16) return d * (s[0] * int((w.sign >> 27) | 1) / 8);
        if constexpr (T == 18) return d * ((int(w.sign >> 28) * s[0] + s[0] / 2) / 2);
        return d * ((s[0] * int(w.scale & 15) + s[1] * int(w.scale >> 4) + (s[0] + s[1]) / 2) / 4);
    }
};

// IQ4_XS: the dense projections' decoder (mmvq_flat.cuh). Its 16 values are in the instructions, so nothing is staged.
template<> struct IQ<23> {
    static constexpr int S = IQ4XS::S, Masks = 0, Size = 1;
    using W = IQ4XS::W;
    using D = IQ4XS::D;
    __device__ static W load(const uint8_t* row, int k) { return IQ4XS::wload(row, IQ4XS::woff(k / 8 * S, k & 7)); }
    __device__ static D decode(const W& w, const uint32_t*, int p) { return IQ4XS::decode(w, p); }
    __device__ static float dot(const W&, const D& codes, const IQ4XS::X& x, int) { return IQ4XS::dot(codes, x); }
};
template<int T> inline constexpr bool kStaged = T != 12 && T != 23 && T != 29;

// R adjacent rows share one activation load, C entries share a decode.
// Down uses both halves of the wave for independent IQ rows. Q4_K needs
// all 32 lanes. Gate/up walks two IQ or four Q4_K chunks in lane order.
template<int T, bool GU, int R, int C>
__device__ void rows(const uint8_t* w, const uint8_t* const (&x)[C], const uint32_t* grid, int lane, float (&s)[C][R]) {
    constexpr int width = !GU && T != 12 ? 16 : 32;
    constexpr int nb = GU ? 8 : 2;
    constexpr int stride = nb * (T == 12 ? 144 : IQ<T>::S);
    const int l = lane % width;

#pragma unroll
    for (int k = 0; k < nb * (T == 12 ? 16 : 8); k += width) {
        if constexpr (T == 12) {
            using Q = Q45K<false>;
            int p = l % 16, b = (k + l) / 16;
            Off wo = Q::woff(b * Q::S, p);
            Q::W v[R];
#pragma unroll
            for (int i = 0; i < R; ++i) v[i] = Q::wload(w + i * stride, wo);
            typename Q::X u[C];
#pragma unroll
            for (int j = 0; j < C; ++j) u[j] = Q::xdec(Q::xload(x[j], Q::xoff(b * 8, p)));
#pragma unroll
            for (int i = 0; i < R; ++i) {
                const auto d = Q::decode(v[i], p);
#pragma unroll
                for (int j = 0; j < C; ++j) s[j][i] += Q::dot(d, u[j]);
            }
        } else {
            typename IQ<T>::W v[R];
#pragma unroll
            for (int i = 0; i < R; ++i) v[i] = IQ<T>::load(w + i * stride, k + l + (lane / width) * R * nb * 8);
            IQ4XS::X u[C];
#pragma unroll
            for (int j = 0; j < C; ++j) u[j] = IQ4XS::xdec(IQ4XS::xload(x[j], IQ4XS::xoff(k + l, 0)));
#pragma unroll
            for (int i = 0; i < R; ++i) {
                const auto codes = IQ<T>::decode(v[i], grid, l & 7);
#pragma unroll
                for (int j = 0; j < C; ++j) s[j][i] += IQ<T>::dot(v[i], codes, u[j], l & 7);
            }
        }
    }
}

// One group owns a whole q8_1 block. Each wave writes two reduced rows
// per pass, then one wave per entry does the original SwiGLU and quantizer.
template<int T, int NT>
__global__ void __launch_bounds__(NT) gate_up(Args a) {
    const int g = blockIdx.y;
    if (g >= *a.count) return;
    const int tid = threadIdx.x, lane = tid % 32, wave = __builtin_amdgcn_readfirstlane(tid / 32);
    const int e0 = a.start[g], end = a.start[g + 1];
    constexpr int R = 2;
    constexpr int stride = 8 * (T == 12 ? 144 : IQ<T>::S);
    __shared__ uint32_t table[T == 12 ? 1 : IQ<T>::Size];
    __shared__ float result[2][64];
    if constexpr (kStaged<T>) {
        IQ<T>::stage(table, tid, NT);
        sync_lds();
    }
    const auto* base = global(a.ptr[g]) + blockIdx.x * 32 * stride;
    auto tile = [&]<int C>(int e) {
        const uint8_t* x[C];
#pragma unroll
        for (int j = 0; j < C; ++j) x[j] = a.x + a.tok[e + j] * 64 * XB;
#pragma clang loop unroll(disable)
        for (int r = wave * R; r < 64; r += NT / 32 * R) {
            const auto* w = base + (r >= 32 ? a.up : 0) + r % 32 * stride;
            float s[C][R] = {};
            rows<T, true>(w, x, table, lane, s);
#pragma unroll
            for (int j = 0; j < C; ++j) {
                float t = s26ts::tsum<R>(s[j], lane);
                if (lane % (32 / R) == 0) result[j][r + s26ts::tsum_token<R>(lane)] = t;
            }
        }
        sync_lds();
        if (wave < C) {
            float gg = result[wave][lane], uu = result[wave][32 + lane];
            float xi = (gg / (1.0f + __expf(-gg))) * uu;
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            float d = q8_1_finite(amax / 127.0f);
            block_q8_1* y = a.hq + (e + wave) * 16 + blockIdx.x;
            y->qs[lane] = q8_1_quant(xi, d, amax);
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
        if (e + C < end) sync_lds();
    };
    int e = e0;
    for (; e + 1 < end; e += 2) tile.template operator()<2>(e);
    for (; e < end; ++e) tile.template operator()<1>(e);
}

template<int T, int NT, int R>
__global__ void __launch_bounds__(NT) down(Args a) {
    const int g = blockIdx.y;
    if (g >= *a.count) return;
    const int tid = threadIdx.x, lane = tid % 32;
    constexpr int width = T == 12 ? 32 : 16;
    constexpr int stride = 2 * (T == 12 ? 144 : IQ<T>::S);
    __shared__ uint32_t table[T == 12 ? 1 : IQ<T>::Size];
    if constexpr (kStaged<T>) {
        IQ<T>::stage(table, tid, NT);
        sync_lds();
    }
    const int r = (blockIdx.x * (NT / 32) + __builtin_amdgcn_readfirstlane(tid / 32)) * (32 / width) * R;
    const auto* w = global(a.ptr[g]) + a.down + r * stride;
    auto tile = [&]<int C>(int e) {
        const uint8_t* x[C];
#pragma unroll
        for (int j = 0; j < C; ++j) x[j] = (const uint8_t*)(a.hq + (e + j) * 16);
        float s[C][R] = {};
        rows<T, false>(w, x, table, lane, s);
#pragma unroll
        for (int j = 0; j < C; ++j) {
            // Start at xor 8 for IQ. Shift the lane index up one bit for
            // tsum_token, which normally reads the wave's most significant bits.
            float t = s26ts::tsum<R, width / 2>(s[j], lane);
            int i = s26ts::tsum_token<R>(lane * (32 / width));
            if (lane % (width / R) == 0) a.out[a.dst[e + j] * 2048 + r + lane / width * R + i] = t;
        }
    };
    int e = a.start[g], end = a.start[g + 1];
    for (; e + 1 < end; e += 2) tile.template operator()<2>(e);
    for (; e < end; ++e) tile.template operator()<1>(e);
}
template<int T> void launch(Args a, int groups, cudaStream_t stream, bool gu) {
    if (gu) gate_up<T, 256><<<dim3(16, groups), 256, 0, stream>>>(a);
    else {
        constexpr int NT = T == 12 ? 32 : 256, R = 4;
        constexpr int blocks = 2048 / (NT / (T == 12 ? 32 : 16) * R);
        down<T, NT, R><<<dim3(blocks, groups), NT, 0, stream>>>(a);
    }
}
}  // namespace

bool experts_flat(const NativeExpertLayout& L, const Ptr* ptr, const int* start, const int* count,
                  const int* dst, const int* tok, int groups, int entries, const void* x, void* hq, float* out,
                  void* stream, int phase) {
    if (L.n_embd != 2048 || L.n_ff != 512 || L.gu_nib || L.had_block || L.tail_off) return false;
    auto ok = [](int t) { return t == 12 || t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 23; };
    if ((phase != 2 && !ok(L.gu_type) && L.gu_type != 29) || (phase != 1 && !ok(L.d_type))) return false;
    // Check again when the calling thread switches cards.
    static thread_local int last = -1;
    int dev;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (dev != last) {
        cudaDeviceProp p;
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess || !gfx_arch_is_gfx12(p.gcnArchName)) return false;
        last = dev;
    }
    Args a{ptr, start, count, dst, tok, (const uint8_t*)x, (block_q8_1*)hq, out, L.up_off, L.down_off};
    auto run = [&](int type, bool gu) {
#define RUN(T) case T: launch<T>(a, groups, (cudaStream_t)stream, gu); break
        switch (type) {
            RUN(12); RUN(16); RUN(17); RUN(18); RUN(21); RUN(22); RUN(23); RUN(29);
        }
#undef RUN
    };
    if (phase != 2) run(L.gu_type, true);
    if (phase != 1) run(L.d_type, false);
    return true;
}
}  // namespace strata::kernels
#endif
