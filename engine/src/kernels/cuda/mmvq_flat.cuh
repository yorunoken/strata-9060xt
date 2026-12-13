// rx9060: the decode window's dense projections for RDNA4, "flat" in the number of columns (STRATA_MMVQ_FLAT).
//
// native_mmvq_multi_kernel gives every one or two rows a 4-wave group and reloads the activations for every row it applies
// them to.  On gfx1200 that is the limit, not the memory: with its weights already in L2 an 8192-row projection takes 33-42 us
// at 3 columns and +8-10 us a column, while the bytes are worth 28-36 us at any width (batch 130, bench/rx9060/flatbench.cpp).
// Here one wave takes R whole rows.  It walks the four virtual warps' chunks itself, loads each activation chunk once for its R
// rows, reads a block header with one load, takes the integer scale products in float (every one is below 2^24, so exact) and ends in
// one transposed butterfly for all its sums.
//
// Bitwise the multi-column kernel's: the same chunk values (same expressions, same contraction), accumulated in the same order
// per virtual warp, the four warps added in order, then the same xor tree.  flatbench --check compares every output.
#pragma once
#include "s26_tsum.cuh"

namespace strata::kernels::flat {

// loads from a uniform base, a 32-bit lane offset and a constant: global_load's saddr form, no 64-bit adds.  `lane_off` hides how
// the offset was made, or the compiler takes the sum apart again into 64-bit vector adds
__device__ __forceinline__ uint32_t lane_off(uint32_t o) { asm("" : "+v"(o)); return o; }
__device__ __forceinline__ uint32_t ld32(const uint8_t* b, uint32_t o) { uint32_t v; __builtin_memcpy(&v, b + o, 4); return v; }
__device__ __forceinline__ uint32_t ld16(const uint8_t* b, uint32_t o) { uint16_t v; __builtin_memcpy(&v, b + o, 2); return v; }
__device__ __forceinline__ uint2 ld64(const uint8_t* b, uint32_t o) { uint2 v; __builtin_memcpy(&v, b + o, 8); return v; }
__device__ __forceinline__ uint4 ld128(const uint8_t* b, uint32_t o) { uint4 v; __builtin_memcpy(&v, b + o, 16); return v; }
// half -> float once, kept as a float (else every use becomes a v_fma_mix, which cannot be dual-issued)
__device__ __forceinline__ float h2f(uint32_t lo16) {
    const uint16_t b = (uint16_t) lo16; _Float16 h; __builtin_memcpy(&h, &b, 2); float f = (float) h; asm("" : "+v"(f)); return f;
}
__device__ __forceinline__ int dot4(int a, int b, int c) { return __builtin_amdgcn_sudot4(true, a, true, b, c, false); }
constexpr int XB = 36;   // a q8_1 block: ds (half d, half s), 32 int8
struct Off { uint32_t a, b, c, d; };

// ---- one format: S = block bytes, T = threads a 256-value block (or 32-value block) is split over, BPI = blocks an iteration
//      of the 128-thread layout covers.  wload(row base, byte offset of the lane's block, lane position), xload, dot
struct IQ4XS {
    static constexpr int DIV = 256, S = 136, T = 8, BPI = 16, KBY = 8;
    struct W { uint4 q; uint2 h; };
    struct D { int e[4], o[4]; float ls, dw; };
    struct X { int u[8]; float d; };
    __device__ static Off woff(uint32_t o, int p) { return {lane_off(o), lane_off(o + 16u * p), 0, 0}; }
    __device__ static W wload(const uint8_t* row, const Off& o) { return {ld128(row + 8, o.b), ld64(row, o.a)}; }
    __device__ static D decode(const W& w, int p) {
        // the pinned codebook -127 -104 -83 -65 -49 -35 -22 -10 1 13 25 38 53 69 89 113 as little-endian words
        constexpr uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
        D r;
        const uint32_t q[4] = {w.q.x, w.q.y, w.q.z, w.q.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t e = q[j], o = e >> 4;
            const uint32_t el = __builtin_amdgcn_perm(t1, t0, e & 0x07070707u), ol = __builtin_amdgcn_perm(t1, t0, o & 0x07070707u);
            const uint32_t eh = __builtin_amdgcn_perm(t3, t2, e & 0x07070707u), oh = __builtin_amdgcn_perm(t3, t2, o & 0x07070707u);
            r.e[j] = (int) __builtin_amdgcn_perm(eh, el, 0x03020100u | ((e & 0x08080808u) >> 1));
            r.o[j] = (int) __builtin_amdgcn_perm(oh, ol, 0x03020100u | ((o & 0x08080808u) >> 1));
        }
        // ls = 4 low bits from scales_l (nibble p), 2 high bits from scales_h
        r.ls = (float) ((int) (((w.h.y >> (4 * p)) & 0x0fu) | (((w.h.x >> (16 + 2 * p)) & 3u) << 4)) - 32);
        r.dw = h2f(w.h.x);
        return r;
    }
    struct R { uint4 a, c; uint32_t d; };
    __device__ static Off xoff(uint32_t kby, int p) { return {lane_off((kby + p) * XB), 0, 0, 0}; }
    __device__ static R xload(const uint8_t* x, const Off& o) { return {ld128(x + 4, o.a), ld128(x + 20, o.a), ld32(x, o.a)}; }
    __device__ static X xdec(const R& r) {
        return {{(int) r.a.x, (int) r.a.y, (int) r.a.z, (int) r.a.w, (int) r.c.x, (int) r.c.y, (int) r.c.z, (int) r.c.w}, h2f(r.d)};
    }
    __device__ static float dot(const D& w, const X& x) {
        int s = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) { s = dot4(w.e[j], x.u[j], s); s = dot4(w.o[j], x.u[j + 4], s); }
        const float d = w.dw * x.d;
        return d * ((float) s * w.ls);   // |s * ls| <= 32 * 127 * 127 * 32 < 2^24
    }
};
template <bool Q5> struct Q45K {
    static constexpr int DIV = 256, S = Q5 ? 176 : 144, T = 16, BPI = 8, KBY = 8;
    struct W { uint4 h; uint32_t l0, l1, h0, h1; };
    struct D { int v[4]; float sc[2], m[2], dd, dm; };
    struct X { int u[4]; float b[2], d[2]; };
    __device__ static Off woff(uint32_t o, int p) { return {lane_off(o), lane_off(o + 32u * (p / 4) + 4u * (p % 4)), lane_off(o + 4u * (p % 4)), 0}; }
    __device__ static W wload(const uint8_t* row, const Off& o) {
        W w;
        constexpr int Q = Q5 ? 48 : 16;
        w.h = ld128(row, o.a);
        w.l0 = ld32(row + Q, o.b); w.l1 = ld32(row + Q + 16, o.b);
        if constexpr (Q5) { w.h0 = ld32(row + 16, o.c); w.h1 = ld32(row + 32, o.c); }
        return w;
    }
    __device__ static D decode(const W& w, int p) {
        D r;
        const int j = p / 4, jm = j & 1;
        if constexpr (Q5) {
            const uint32_t h0 = w.h0 >> (2 * j), h1 = w.h1 >> (2 * j);
            r.v[0] = (int) ((w.l0 & 0x0f0f0f0fu) | ((h0 << 4) & 0x10101010u));
            r.v[1] = (int) ((w.l1 & 0x0f0f0f0fu) | ((h1 << 4) & 0x10101010u));
            r.v[2] = (int) (((w.l0 >> 4) & 0x0f0f0f0fu) | ((h0 << 3) & 0x10101010u));
            r.v[3] = (int) (((w.l1 >> 4) & 0x0f0f0f0fu) | ((h1 << 3) & 0x10101010u));
        } else {
            r.v[0] = (int) (w.l0 & 0x0f0f0f0fu); r.v[1] = (int) (w.l1 & 0x0f0f0f0fu);
            r.v[2] = (int) ((w.l0 >> 4) & 0x0f0f0f0fu); r.v[3] = (int) ((w.l1 >> 4) & 0x0f0f0f0fu);
        }
        // scales: u16 s[6] in h.y (0, 1), h.z (2, 3), h.w (4, 5); s0 = s[jm], s2 = s[jm + 2], s4 = s[jm + 4]
        const uint32_t sh = 16u * jm, s0 = w.h.y >> sh, s2 = w.h.z >> sh, s4 = w.h.w >> sh;
        const uint32_t hi = j >= 2 ? 0xffffffffu : 0u;
        const uint32_t a0 = ((s0 & 0x3f3fu) & ~hi) | (((s4 & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi);
        const uint32_t a1 = ((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi);
        r.sc[0] = (float) (a0 & 0xffu); r.sc[1] = (float) ((a0 >> 8) & 0xffu);
        r.m[0] = (float) (a1 & 0xffu); r.m[1] = (float) ((a1 >> 8) & 0xffu);
        r.dd = h2f(w.h.x); r.dm = h2f(w.h.x >> 16);
        return r;
    }
    struct R { uint32_t d[2], u[4]; };
    __device__ static Off xoff(uint32_t kby, int p) { const uint32_t b = (kby + 2 * (p / 4)) * XB; return {lane_off(b), lane_off(b + 4 * (p % 4)), 0, 0}; }
    __device__ static R xload(const uint8_t* x, const Off& o) {
        return {{ld32(x, o.a), ld32(x + XB, o.a)}, {ld32(x + 4, o.b), ld32(x + 20, o.b), ld32(x + XB + 4, o.b), ld32(x + XB + 20, o.b)}};
    }
    __device__ static X xdec(const R& q) {
        X r;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            r.d[i] = h2f(q.d[i]);
            r.u[2 * i] = (int) q.u[2 * i]; r.u[2 * i + 1] = (int) q.u[2 * i + 1];
            r.b[i] = (float) dot4(0x01010101, r.u[2 * i + 1], dot4(0x01010101, r.u[2 * i], 0));
        }
        return r;
    }
    __device__ static float dot(const D& w, const X& x) {
        float sd = 0.0f, sm = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int d1 = dot4(w.v[2 * i], x.u[2 * i], dot4(w.v[2 * i + 1], x.u[2 * i + 1], 0));
            sd += x.d[i] * ((float) d1 * w.sc[i]);   // <= 8 * 31 * 127 * 63 < 2^24
            sm += x.d[i] * (x.b[i] * w.m[i]);
        }
        return w.dd * sd - w.dm * sm;
    }
};
struct Q6K {
    static constexpr int DIV = 256, S = 210, T = 32, BPI = 4, KBY = 8;
    struct W { uint32_t l, h, d; uint2 sc; };
    struct D { int v[2]; float sc[2], d; };
    struct X { int u[2]; float d[2]; };
    __device__ static Off woff(uint32_t o, int p) { return {lane_off(o + 4u * p), lane_off(o + 4u * (8 * (p / 16) + p % 8)), lane_off(o + 8u * (p / 16)), lane_off(o)}; }
    __device__ static W wload(const uint8_t* row, const Off& o) {
        return {ld32(row, o.a), ld32(row + 128, o.b), ld16(row + 208, o.d), ld64(row + 192, o.c)};
    }
    __device__ static D decode(const W& w, int p) {
        D r;
        const uint32_t h = w.h >> (2 * ((p % 16) / 8));
        // bytes 0..63 minus 32, no borrow between bytes
        r.v[0] = (int) ((((w.l & 0x0f0f0f0fu) | ((h << 4) & 0x30303030u)) + 0x60606060u) ^ 0x80808080u);
        r.v[1] = (int) (((((w.l >> 4) & 0x0f0f0f0fu) | (h & 0x30303030u)) + 0x60606060u) ^ 0x80808080u);
        const int sh = 8 * ((p % 16) / 4);
        r.sc[0] = (float) (int) (int8_t) (w.sc.x >> sh); r.sc[1] = (float) (int) (int8_t) (w.sc.y >> sh);
        r.d = h2f(w.d);
        return r;
    }
    struct R { uint32_t u[2], d[2]; };
    __device__ static Off xoff(uint32_t kby, int p) {
        const uint32_t b = (kby + 4 * (p / 16) + (p % 16) / 8) * XB;
        return {lane_off(b), lane_off(b + 4 * (p % 8)), 0, 0};
    }
    __device__ static R xload(const uint8_t* x, const Off& o) {
        return {{ld32(x + 4, o.b), ld32(x + 2 * XB + 4, o.b)}, {ld32(x, o.a), ld32(x + 2 * XB, o.a)}};
    }
    __device__ static X xdec(const R& r) { return {{(int) r.u[0], (int) r.u[1]}, {h2f(r.d[0]), h2f(r.d[1])}}; }
    __device__ static float dot(const D& w, const X& x) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) s += x.d[i] * ((float) dot4(w.v[i], x.u[i], 0) * w.sc[i]);
        return w.d * s;
    }
};
struct Q80 {
    static constexpr int DIV = 32, S = 34, T = 4, BPI = 32, KBY = 1;
    struct W { uint2 q; uint32_t d; };
    struct D { int v[2]; float d; };
    struct X { int u[2]; float d; };
    __device__ static Off woff(uint32_t o, int p) { return {lane_off(o), lane_off(o + 8u * p), 0, 0}; }
    __device__ static W wload(const uint8_t* row, const Off& o) { return {ld64(row + 2, o.b), ld16(row, o.a)}; }
    __device__ static D decode(const W& w, int) { return {{(int) w.q.x, (int) w.q.y}, h2f(w.d)}; }
    struct R { uint2 q; uint32_t d; };
    __device__ static Off xoff(uint32_t kby, int p) { const uint32_t b = kby * XB; return {lane_off(b), lane_off(b + 8u * p), 0, 0}; }
    __device__ static R xload(const uint8_t* x, const Off& o) { return {ld64(x + 4, o.b), ld32(x, o.a)}; }
    __device__ static X xdec(const R& r) { return {{(int) r.q.x, (int) r.q.y}, h2f(r.d)}; }
    __device__ static float dot(const D& w, const X& x) {
        const int s = dot4(w.v[1], x.u[1], dot4(w.v[0], x.u[0], 0));
        return w.d * x.d * (float) s;
    }
};

// R rows a wave; NC * R <= 32 (one butterfly).  n2 > 0: rows n_out .. n_out + n2 are w2's, into y2 (two matrices of one format on
// one input in one launch: a layer's qkv and gate, the shared expert's gate and up)
template <class F, int NC, int R>
__global__ void __launch_bounds__(32) mmvq_flat_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ x,
                                                       float* __restrict__ y, int n_in, int n_out,
                                                       const uint8_t* __restrict__ w2, float* __restrict__ y2, int n2) {
    static_assert(NC * R <= 32);
    const int lane = int(threadIdx.x);
    const int row0 = R * int(blockIdx.x), n_all = n_out + n2;
    if (row0 >= n_all) return;
    const uint32_t bpr = uint32_t(n_in) / F::DIV, rowb = bpr * F::S, xb = uint32_t(n_in) / 32 * XB;
    const uint8_t* rows[R];
    // a row past the end reads the last row instead (never written back)
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int k = row0 + r < n_all ? row0 + r : n_all - 1;
        rows[r] = k < n_out ? w + size_t(k) * rowb : w2 + size_t(k - n_out) * rowb;
    }
    const uint8_t* xc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) xc[j] = x + size_t(j) * xb;
    const int p = lane % F::T;
    float sum[NC][R] = {};
    for (int v = 0; v < 4; ++v) {   // the virtual warps of the 128-thread layout, in order
        if (uint32_t(32 * v / F::T) >= bpr) break;   // the rest of the warps have no blocks: they add 0.0
        float acc[NC][R] = {};
        for (uint32_t b0 = uint32_t(32 * v / F::T); b0 < bpr; b0 += F::BPI) {   // uniform: flat_ok() wants whole warps
            const uint32_t kb = b0 + uint32_t(lane) / F::T;
            // every load of the chunk is asked for before the first is used
            const Off wo = F::woff(kb * F::S, p), xo = F::xoff(kb * F::KBY, p);
            typename F::W wv[R];
#pragma unroll
            for (int r = 0; r < R; ++r) wv[r] = F::wload(rows[r], wo);
            typename F::R xr[NC];
#pragma unroll
            for (int j = 0; j < NC; ++j) xr[j] = F::xload(xc[j], xo);
            typename F::X xv[NC];
#pragma unroll
            for (int j = 0; j < NC; ++j) xv[j] = F::xdec(xr[j]);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const typename F::D d = F::decode(wv[r], p);
#pragma unroll
                for (int j = 0; j < NC; ++j) acc[j][r] += F::dot(d, xv[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < NC; ++j)
#pragma unroll
            for (int r = 0; r < R; ++r) { if (v == 0) sum[j][r] = acc[j][r]; else sum[j][r] += acc[j][r]; }
    }
    constexpr int V = NC * R, P = s26ts::pow2_ceil(V);
    float s[P];
#pragma unroll
    for (int k = 0; k < P; ++k) s[k] = k < V ? sum[k / R][k % R] : 0.0f;
    const float t = s26ts::tsum<P>(s, lane);
    const int k = s26ts::tsum_token<P>(lane);
    const int row = row0 + k % R;
    if (lane == s26ts::tsum_lane<P>(k) && k < V && row < n_all) {
        if (row < n_out) y[size_t(k / R) * n_out + row] = t;
        else y2[size_t(k / R) * n2 + row - n_out] = t;
    }
}

// whole virtual warps only: the loop above is then the same for every lane
template <class F> constexpr bool flat_ok(int n_in) { const int b = n_in / F::DIV, g = 32 / F::T > 0 ? 32 / F::T : 1; return n_in % F::DIV == 0 && b > 0 && b % g == 0; }

}  // namespace strata::kernels::flat
