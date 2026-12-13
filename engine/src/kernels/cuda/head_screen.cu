// rx9060: head_screen.hpp's kernels.
#include "strata/kernels/head_screen.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
#include "mmvq_flat.cuh"
#endif

namespace strata::kernels {

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
namespace {
using flat::dot4; using flat::lane_off; using flat::ld128; using flat::ld32;
constexpr int N = 2048, kMaxT = 8;
constexpr int kBins = 512, kSpan = 8192;              // the histogram of coarse logits; logits a group of the select kernels
constexpr float kBinLo = -16.0f, kBinW = 0.125f;
constexpr int kCap = 32768;                           // exact rows, all columns together
constexpr float kKeep = 8.0f, kTrust = 6.0f;          // sigmas: a row is dropped below cut - kKeep, trusted to be within kTrust
constexpr int row_bytes(int bits) { return N / 8 * bits; }

struct ColX { float scale, sum, norm, pad; };         // the rotated column: value = scale * int8, sum of the int8, length
struct Work {                                         // device scratch, zeroed by the x kernel where needed
    int8_t x[kMaxT][N];
    ColX col[kMaxT];
    uint32_t hist[kMaxT][kBins];
    float cut[kMaxT], need[kMaxT];
    uint32_t good[kMaxT], count, pad[7];
    uint32_t item[kCap];                              // column << 24 | row
};

__device__ __forceinline__ float flip(int i) {        // a fixed random sign a dimension
    uint32_t h = (uint32_t) i * 0x9E3779B1u; h ^= h >> 15; h *= 0x85EBCA77u; h ^= h >> 13;
    return (h & 1u) ? -1.0f : 1.0f;
}
// orthonormal Walsh-Hadamard transform of a[N] by the whole group
__device__ __forceinline__ void rotate(float* a) {
    const int t = (int) threadIdx.x, nt = (int) blockDim.x;
    for (int h = 1; h < N; h <<= 1) {
        __syncthreads();
        for (int k = t; k < N / 2; k += nt) {
            const int i = ((k & ~(h - 1)) << 1) | (k & (h - 1));
            const float u = a[i], v = a[i + h];
            a[i] = u + v; a[i + h] = u - v;
        }
    }
    __syncthreads();
    const float s = 1.0f / sqrtf((float) N);
    for (int i = t; i < N; i += nt) a[i] *= s;
    __syncthreads();
}
__device__ __forceinline__ void group_sum(float* v, int n) {   // v[0..n): every thread's values -> the group's sums
    __shared__ float part[4][256];
    const int t = (int) threadIdx.x;
    for (int i = 0; i < n; ++i) part[i][t] = v[i];
    for (int h = (int) blockDim.x / 2; h > 0; h >>= 1) {
        __syncthreads();
        if (t < h) for (int i = 0; i < n; ++i) part[i][t] += part[i][t + h];
    }
    __syncthreads();
    for (int i = 0; i < n; ++i) v[i] = part[i][0];
    __syncthreads();
}

// one row a group: decode, rotate, quantize to odd levels -(M-1) .. M-1, keep the best scale and what is left over
__global__ void __launch_bounds__(256) screen_build_kernel(const uint8_t* __restrict__ w, int bits, int first, uint32_t* __restrict__ code,
                                                           float* __restrict__ alpha, float* __restrict__ rest) {
    __shared__ float a[N];
    __shared__ uint8_t c[N];
    const int t = (int) threadIdx.x, row = first + (int) blockIdx.x, M = 1 << bits;
    const uint8_t* r = w + (size_t) row * (N / 256 * 210);
    for (int i = t; i < N; i += 256) {
        const uint8_t* b = r + (i / 256) * 210;
        const int j = i & 255, half = j / 128, l = j & 31, part = (j & 127) / 32;   // ggml's Q6_K order
        const int lo = (b[64 * half + (part & 1) * 32 + l] >> (part >= 2 ? 4 : 0)) & 15, hi = (b[128 + 32 * half + l] >> (2 * part)) & 3;
        a[i] = flat::h2f(flat::ld16(b, 208)) * (float) (int) (int8_t) b[192 + j / 16] * (float) ((lo | (hi << 4)) - 32) * flip(i);
    }
    rotate(a);
    float ww = 0.0f;
    for (int i = t; i < N; i += 256) ww += a[i] * a[i];
    group_sum(&ww, 1);
    // the uniform quantizer with the least error for a normal distribution
    const float step = sqrtf(ww / (float) N) * (bits == 2 ? 0.9957f : bits == 3 ? 0.5860f : 0.3352f);
    float s[2] = {0.0f, 0.0f};   // <a, v>, <v, v>
    for (int i = t; i < N; i += 256) {
        int q = step > 0.0f ? (int) floorf(a[i] / step) + M / 2 : M / 2;
        q = q < 0 ? 0 : q > M - 1 ? M - 1 : q;
        c[i] = (uint8_t) q;
        const float v = (float) (2 * q - (M - 1));
        s[0] += a[i] * v; s[1] += v * v;
    }
    group_sum(s, 2);
    const float al = s[0] / s[1], left = ww - s[0] * al;
    if (t == 0) { alpha[row] = al; rest[row] = sqrtf(left > 0.0f ? left : 0.0f); }
    uint32_t* out = code + (size_t) row * (row_bytes(bits) / 4);
    // byte b of (word >> bits * k) is element 4k + b of the word: the order of x's dwords
    const int lowbits = bits == 4 ? 4 : 2, per = 32 / lowbits, words = N / per;
    for (int d = t; d < words; d += 256) {
        uint32_t v = 0;
        for (int e = 0; e < per; ++e) v |= (uint32_t) (c[d * per + e] & ((1 << lowbits) - 1)) << (8 * (e & 3) + lowbits * (e >> 2));
        out[d] = v;
    }
    if (bits == 3 && t < N / 32) {
        uint32_t v = 0;
        for (int e = 0; e < 32; ++e) v |= (uint32_t) (c[t * 32 + e] >> 2) << (8 * (e & 3) + (e >> 2));
        out[N / 16 + t] = v;
    }
}

// a column a group: the q8_1 image back to floats, rotated like the rows, to int8 with one scale; clears this window's counters
__global__ void __launch_bounds__(256) screen_x_kernel(const uint8_t* __restrict__ xq, Work* __restrict__ g) {
    __shared__ float a[N];
    const int t = (int) threadIdx.x, j = (int) blockIdx.x;
    const uint8_t* x = xq + (size_t) j * (N / 32 * flat::XB);
    for (int i = t; i < N; i += 256) {
        const uint8_t* b = x + (i / 32) * flat::XB;
        a[i] = flat::h2f(flat::ld16(b, 0)) * (float) (int) (int8_t) b[4 + (i & 31)] * flip(i);
    }
    rotate(a);
    __shared__ float top[256];
    float m = 0.0f, s[2] = {0.0f, 0.0f};
    for (int i = t; i < N; i += 256) { const float v = fabsf(a[i]); if (v > m) m = v; }   // (a NaN shows in the length below)
    top[t] = m;
    for (int h = 128; h > 0; h >>= 1) { __syncthreads(); if (t < h && top[t + h] > top[t]) top[t] = top[t + h]; }
    __syncthreads();
    const float scale = top[0] / 127.0f, inv = scale > 0.0f ? 1.0f / scale : 0.0f;
    for (int i = t; i < N; i += 256) {
        const int q = (int) rintf(a[i] * inv);
        g->x[j][i] = (int8_t) q;
        s[0] += (float) q; s[1] += a[i] * a[i];
    }
    group_sum(s, 2);
    if (t == 0) { g->col[j] = {scale, s[0], sqrtf(s[1]), 0.0f}; g->good[j] = 0u; if (j == 0) g->count = 0u; }
    for (int i = t; i < kBins; i += 256) g->hist[j][i] = 0u;
}

// a wave keeps its part of every column in registers and walks G groups of R rows: 16 elements of four bytes a lane and column
template <int B, int NC, int R, int G>
__global__ void __launch_bounds__(32) screen_score_kernel(const uint8_t* __restrict__ code, const float* __restrict__ alpha,
                                                          const Work* __restrict__ g, float* __restrict__ out, int n_out) {
    static_assert(NC * R <= 32);
    constexpr int V = NC * R, P = s26ts::pow2_ceil(V), RB = row_bytes(B), L = B == 4 ? 8 : 4;
    const int lane = (int) threadIdx.x;
    uint4 x[NC][4];
    const uint32_t xo = lane_off(64u * lane);
#pragma unroll
    for (int j = 0; j < NC; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) x[j][i] = ld128((const uint8_t*) g->x[j] + 16 * i, xo);
    const int k = s26ts::tsum_token<P>(lane), kj = k / R, kr = k % R;
    const bool mine = lane == s26ts::tsum_lane<P>(k) && k < V;
    const float mul = mine ? 2.0f * g->col[kj].scale : 0.0f, sub = mine ? 0.5f * (float) ((1 << B) - 1) * g->col[kj].sum : 0.0f;
    const uint32_t co = lane_off(4u * L * lane), ho = lane_off(8u * lane);
    for (int q = 0; q < G; ++q) {
        const int row0 = ((int) blockIdx.x * G + q) * R;
        if (row0 >= n_out) return;
        uint4 c[R][L / 4]; uint2 hi[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r < n_out ? row0 + r : n_out - 1;
            const uint8_t* p = code + (size_t) row * RB;
#pragma unroll
            for (int i = 0; i < L / 4; ++i) c[r][i] = ld128(p + 16 * i, co);
            if constexpr (B == 3) hi[r] = flat::ld64(p + N / 4, ho);
        }
        float s[P];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            int acc[NC] = {};
            const uint32_t* cw = (const uint32_t*) &c[r][0];
#pragma unroll
            for (int i = 0; i < 16; ++i) {   // dword i of the lane's 64 elements
                uint32_t v;
                if constexpr (B == 4) v = (cw[i / 2] >> (4 * (i % 2))) & 0x0f0f0f0fu;
                else v = (cw[i / 4] >> (2 * (i % 4))) & 0x03030303u;
                if constexpr (B == 3) {
                    const uint32_t h = i < 8 ? hi[r].x : hi[r].y;
                    v |= ((h >> (i % 8)) & 0x01010101u) << 2;
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) acc[j] = dot4((int) v, (int) ((const uint32_t*) &x[j][i / 4])[i % 4], acc[j]);
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) s[j * R + r] = (float) acc[j];
        }
#pragma unroll
        for (int i = V; i < P; ++i) s[i] = 0.0f;
        const float t = s26ts::tsum<P>(s, lane);   // integers below 2^24: exact
        const int row = row0 + kr;
        if (mine && row < n_out) out[(size_t) kj * n_out + row] = alpha[row] * (mul * (t - sub));
    }
}

__global__ void __launch_bounds__(256) screen_hist_kernel(const float* __restrict__ s, int n_out, Work* __restrict__ g) {
    __shared__ uint32_t h[kBins];
    const int t = (int) threadIdx.x, j = (int) blockIdx.y, lo = (int) blockIdx.x * kSpan;
    for (int i = t; i < kBins; i += 256) h[i] = 0u;
    __syncthreads();
    const float* l = s + (size_t) j * n_out;
    for (int v = lo + t; v < lo + kSpan && v < n_out; v += 256) {
        const float b = (l[v] - kBinLo) * (1.0f / kBinW);
        if (b >= 0.0f) atomicAdd(&h[b < (float) (kBins - 1) ? (int) b : kBins - 1], 1u);
    }
    __syncthreads();
    for (int i = t; i < kBins; i += 256) if (h[i]) atomicAdd(&g->hist[j][i], h[i]);
}

// the lower edge of the bin that holds the K-th best coarse logit, by one wave from the histogram; -inf: fewer than K above kBinLo
__device__ __forceinline__ float kth_edge(const uint32_t* __restrict__ h, int K) {
    const int lane = (int) (threadIdx.x & 31);
    uint32_t acc = 0;
    for (int c = kBins / 32 - 1; c >= 0; --c) {
        uint32_t v = h[32 * c + lane];   // -> this lane's bin and all above it in the chunk
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t u = __shfl_down_sync(0xffffffffu, v, o);
            if (lane + o < 32) v += u;
        }
        const uint32_t mask = __ballot_sync(0xffffffffu, acc + v >= (uint32_t) K);
        if (mask) return kBinLo + kBinW * (float) (32 * c + 31 - __clz(mask));
        acc += __shfl_sync(0xffffffffu, v, 0);
    }
    return __int_as_float(0xff800000);
}

// lists the rows that may be among the best K and takes every coarse logit out of the output
__global__ void __launch_bounds__(256) screen_pick_kernel(float* __restrict__ s, const float* __restrict__ rest, float rest_mean, int n_out, int K,
                                                          Work* __restrict__ g) {
    __shared__ uint16_t list[kSpan];
    __shared__ uint32_t n, at;
    const int t = (int) threadIdx.x, j = (int) blockIdx.y, lo = (int) blockIdx.x * kSpan;
    if (t == 0) n = 0u;
    const float cut = kth_edge(g->hist[j], K), unit = g->col[j].norm * (1.0f / sqrtf((float) N)), low = 0.5f * rest_mean;
    __syncthreads();
    float* l = s + (size_t) j * n_out;
    for (int v = lo + t; v < lo + kSpan && v < n_out; v += 256) {
        const float sigma = unit * (rest[v] > low ? rest[v] : low);
        if (l[v] + kKeep * sigma >= cut) list[atomicAdd(&n, 1u)] = (uint16_t) (v - lo);
        l[v] = kScreenOut;
    }
    __syncthreads();
    if (t == 0) {
        at = n ? atomicAdd(&g->count, n) : 0u;
        if (lo == 0) { g->cut[j] = cut; g->need[j] = cut - (kKeep - kTrust) * unit * low; }   // no row left out is above `need`
    }
    __syncthreads();
    for (uint32_t i = (uint32_t) t; i < n; i += 256) if (at + i < (uint32_t) kCap) g->item[at + i] = ((uint32_t) j << 24) | (uint32_t) (lo + list[i]);
}

// mmvq_flat_kernel for R (column, row) pairs of the list: the same values in the same order
template <int R>
__global__ void __launch_bounds__(32) screen_exact_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ xq, float* __restrict__ out,
                                                          int n_out, Work* __restrict__ g) {
    using F = flat::Q6K;
    const int lane = (int) threadIdx.x;
    const uint32_t first = R * blockIdx.x;
    uint32_t have = __builtin_amdgcn_readfirstlane(g->count);
    if (have > (uint32_t) kCap) have = (uint32_t) kCap;
    if (first >= have) return;
    constexpr uint32_t bpr = N / F::DIV, rowb = bpr * F::S, xb = N / 32 * flat::XB;
    uint32_t it[R]; const uint8_t *rows[R], *xc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        it[r] = __builtin_amdgcn_readfirstlane(g->item[first + r < have ? first + r : have - 1]);
        rows[r] = w + (size_t) (it[r] & 0xffffffu) * rowb;
        xc[r] = xq + (size_t) (it[r] >> 24) * xb;
    }
    const int p = lane % F::T;
    float sum[R] = {};
    for (int v = 0; v < 4; ++v) {
        if (uint32_t(32 * v / F::T) >= bpr) break;
        float acc[R] = {};
        for (uint32_t b0 = uint32_t(32 * v / F::T); b0 < bpr; b0 += F::BPI) {
            const uint32_t kb = b0 + uint32_t(lane) / F::T;
            const flat::Off wo = F::woff(kb * F::S, p), xo = F::xoff(kb * F::KBY, p);
            typename F::W wv[R]; typename F::R xr[R];
#pragma unroll
            for (int r = 0; r < R; ++r) { wv[r] = F::wload(rows[r], wo); xr[r] = F::xload(xc[r], xo); }
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] += F::dot(F::decode(wv[r], p), F::xdec(xr[r]));
        }
#pragma unroll
        for (int r = 0; r < R; ++r) { if (v == 0) sum[r] = acc[r]; else sum[r] += acc[r]; }
    }
    const float t = s26ts::tsum<R>(sum, lane);
    const int k = s26ts::tsum_token<R>(lane);
    if (lane == s26ts::tsum_lane<R>(k) && first + k < have) {
        const uint32_t j = it[k] >> 24, row = it[k] & 0xffffffu;
        out[(size_t) j * n_out + row] = t;
        if (t >= g->need[j]) atomicAdd(&g->good[j], 1u);
    }
}

__global__ void __launch_bounds__(32) screen_report_kernel(const Work* __restrict__ g, int T, int K, HeadScreenCol* __restrict__ out) {
    const int j = (int) threadIdx.x;
    if (j >= T) return;
    const uint32_t norm = __float_as_uint(g->col[j].norm) & 0x7f800000u;
    const bool ok = g->count <= (uint32_t) kCap && g->good[j] >= (uint32_t) K && norm != 0x7f800000u;
    out[j] = {ok ? 1 : 0, (int32_t) g->count, g->cut[j], 0.0f};
}
}  // namespace

struct HeadScreen {
    const uint8_t* w = nullptr;
    int n_out = 0, bits = 0, top_k = 0;
    uint8_t* code = nullptr; float* alpha = nullptr; float* rest = nullptr; Work* work = nullptr;
    float rest_mean = 0.0f;
};

namespace {
template <int B, int NC> void score(const HeadScreen& h, float* out, cudaStream_t s) {
    constexpr int R = NC <= 4 ? 8 : 4, G = NC <= 4 ? 8 : 16;
    const unsigned waves = unsigned((h.n_out + R * G - 1) / (R * G));
    screen_score_kernel<B, NC, R, G><<<waves + 1, 32, 0, s>>>(h.code, h.alpha, h.work, out, h.n_out);
}
template <int B> void score(const HeadScreen& h, int T, float* out, cudaStream_t s) {
    switch (T) {
    case 1: score<B, 1>(h, out, s); break;
    case 2: score<B, 2>(h, out, s); break;
    case 3: score<B, 3>(h, out, s); break;
    case 4: score<B, 4>(h, out, s); break;
    case 5: score<B, 5>(h, out, s); break;
    case 6: score<B, 6>(h, out, s); break;
    case 7: score<B, 7>(h, out, s); break;
    case 8: score<B, 8>(h, out, s); break;
    }
}
}  // namespace

int head_screen_bits() {
    static const int bits = [] {
        const char* v = std::getenv("STRATA_HEAD_SCREEN");
        const int b = v != nullptr ? std::atoi(v) : 0;
        if (b < 2 || b > 4) return 0;
        cudaDeviceProp p; int dev = 0;
        return cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess && gfx_arch_is_gfx12(p.gcnArchName) ? b : 0;
    }();
    return bits;
}

size_t head_screen_bytes(int n_in, int n_out, int bits) {
    return n_in == N ? (size_t) n_out * (row_bytes(bits) + 2 * sizeof(float)) + sizeof(Work) : 0;
}

HeadScreen* head_screen_create(const void* d_weights, int n_in, int n_out, int bits, int top_k) {
    if (d_weights == nullptr || n_in != N || n_out <= 0 || n_out >= (1 << 24) || bits < 2 || bits > 4 || top_k < 1) return nullptr;
    HeadScreen* h = new HeadScreen;
    h->w = (const uint8_t*) d_weights; h->n_out = n_out; h->bits = bits; h->top_k = top_k;
    bool ok = cudaMalloc((void**) &h->code, (size_t) n_out * row_bytes(bits)) == cudaSuccess &&
              cudaMalloc((void**) &h->alpha, (size_t) n_out * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**) &h->rest, (size_t) n_out * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**) &h->work, sizeof(Work)) == cudaSuccess;
    constexpr int kStep = 16384;
    for (int r = 0; ok && r < n_out; r += kStep)
        screen_build_kernel<<<(unsigned) (n_out - r < kStep ? n_out - r : kStep), 256>>>(h->w, bits, r, (uint32_t*) h->code, h->alpha, h->rest);
    ok = ok && cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
    if (ok) {
        float* host = (float*) std::malloc((size_t) n_out * sizeof(float));
        ok = host != nullptr && cudaMemcpy(host, h->rest, (size_t) n_out * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
        double s = 0.0;
        for (int i = 0; ok && i < n_out; ++i) s += host[i];
        std::free(host);
        h->rest_mean = (float) (s / n_out);
        ok = ok && std::isfinite(h->rest_mean) && h->rest_mean > 0.0f;
    }
    if (!ok) { (void) cudaGetLastError(); head_screen_destroy(h); return nullptr; }
    return h;
}

void head_screen_destroy(HeadScreen* h) {
    if (h == nullptr) return;
    (void) cudaFree(h->code);
    (void) cudaFree(h->alpha);
    (void) cudaFree(h->rest);
    (void) cudaFree(h->work);
    delete h;
}

int head_screen_top_k(const HeadScreen* h) { return h != nullptr ? h->top_k : 0; }

void head_screen_logits(HeadScreen* h, const void* x_q8_1, int T, float* logits, HeadScreenCol* cols, void* stream) {
    if (h == nullptr || T < 1 || T > kMaxT || x_q8_1 == nullptr || logits == nullptr || cols == nullptr)
        throw std::invalid_argument("head_screen_logits: bad arguments");
    cudaStream_t s = (cudaStream_t) stream;
    const uint8_t* x = (const uint8_t*) x_q8_1;
    const dim3 spans((unsigned) ((h->n_out + kSpan - 1) / kSpan), (unsigned) T);
    screen_x_kernel<<<(unsigned) T, 256, 0, s>>>(x, h->work);
    if (h->bits == 2) score<2>(*h, T, logits, s);
    else if (h->bits == 3) score<3>(*h, T, logits, s);
    else score<4>(*h, T, logits, s);
    screen_hist_kernel<<<spans, 256, 0, s>>>(logits, h->n_out, h->work);
    screen_pick_kernel<<<spans, 256, 0, s>>>(logits, h->rest, h->rest_mean, h->n_out, h->top_k, h->work);
    screen_exact_kernel<8><<<(unsigned) (kCap / 8 + 1), 32, 0, s>>>(h->w, x, logits, h->n_out, h->work);
    screen_report_kernel<<<1, 32, 0, s>>>(h->work, T, h->top_k, cols);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("head_screen_logits: ") + cudaGetErrorString(e));
}
#else
int head_screen_bits() { return 0; }
size_t head_screen_bytes(int, int, int) { return 0; }
HeadScreen* head_screen_create(const void*, int, int, int, int) { return nullptr; }
void head_screen_destroy(HeadScreen*) {}
int head_screen_top_k(const HeadScreen*) { return 0; }
void head_screen_logits(HeadScreen*, const void*, int, float*, HeadScreenCol*, void*) { throw std::runtime_error("head_screen: not in this build"); }
#endif

}  // namespace strata::kernels
