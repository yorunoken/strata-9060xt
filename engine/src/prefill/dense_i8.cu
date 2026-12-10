// Compile the shared decoder in a separate gfx12 code object, so adding dense kernels
// cannot move the codebooks addressed by the existing expert kernels.
#define STRATA_FUSED_DECODE_ONLY 1
#include "moe_fused_iq.cu"
#include "dense_i8.hpp"

namespace strata::prefill::fused {
namespace {
#include "native_wmma_gfx.cuh"

struct DenseTile {
    const uint8_t* weights;
    int tokens, k, ldy;
    float beta;
};

__global__ void dense_quant_kernel(const __half* x, int tokens, int k, int ldx, uint8_t* xa) {
    const int lane = threadIdx.x & 31;
    const int group = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (group >= tokens * (k / 64)) return;
    const int row = group / (k / 64);
    const __half* p = x + (size_t) row * ldx + (group % (k / 64)) * 64 + lane;
    const float r0 = __half2float(p[0]), r1 = __half2float(p[32]);
    const int64_t w = group;
#include "native_quant_pair.inc"
}

template <int WT>
__global__ void __launch_bounds__(NW_THREADS) dense_i8_kernel(DenseTile dense, const uint8_t* act, float* y) {
#if STRATA_NAT_W12
    // Eight waves cover 128 output columns by 64 tokens. One thread unpacks each half of a K64 stage.
    constexpr bool K16 = per16(WT);
    __shared__ __align__(16) uint8_t wt[2][NW_ROWS][WLD];
    __shared__ __align__(16) float ws[2][NW_ROWS][4];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;
    const int ur = tid >> 1, uj = tid & 1, rbase = blockIdx.x * NW_ROWS, row0 = blockIdx.y * kTileRows;
    const int NS = dense.k / 64, nrows = min(kTileRows, dense.tokens - row0);
    constexpr int values = WT == T_Q8_0 ? 32 : 256;
    const auto* wrow = dense.weights + (size_t) (rbase + ur) * (dense.k / values) * block_bytes(WT);
    auto unit = [&](int s) { return wrow + ((2 * s + uj) / (values / 32)) * block_bytes(WT); };
    auto sub = [&](int s) { return (2 * s + uj) % (values / 32); };
    const uint8_t* sgrid = nullptr;
    const uint4* ssign = nullptr;
    uint32_t kv[4]{};
    if constexpr (WT == T_IQ4_XS) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
#include "native_wmma_unpack.inc"
    uint32_t raw[raw_words(WT)]{};
    load_unit<WT>(unit(0), sub(0), raw);
    put(raw, 0);
    if (NS > 1) load_unit<WT>(unit(1), sub(1), raw);
    const bool on = 32 * wn < nrows;
    const uint8_t* brow[2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int r = min(32 * wn + 16 * nt + l16, nrows - 1);
        brow[nt] = act + (size_t) (row0 + r) * NS * AB;
    }
#include "native_wmma_tile.inc"
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int r = 32 * wn + 16 * nt + l16;
            if (r >= nrows) continue;
            float* dest = y + (size_t) (row0 + r) * dense.ldy + rbase + 32 * wm + 16 * mt + 8 * hi;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                dest[i] = dense.beta == 0.0f ? acc[mt][nt][i] : fmaf(dense.beta, dest[i], acc[mt][nt][i]);
        }
    }
#else
    __builtin_trap();
#endif
}
}  // namespace

bool dense_i8_supported(int type) {
    if (type != T_Q4_K && type != T_Q5_K && type != T_Q6_K && type != T_IQ4_XS && type != T_Q8_0) return false;
    // The gfx12-generic and off-arch stubs have no LDS.
    hipFuncAttributes attr{};
    if (hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(dense_i8_kernel<T_Q8_0>)) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return attr.sharedSizeBytes >= 2 * NW_ROWS * WLD;
}

void dense_i8_product(int type, const void* weights, const uint16_t* x, float* y, int t, int n, int k,
                      int ldx, int ldy, float beta, void* scratch, size_t bytes, void* stream) {
    const auto s = (cudaStream_t) stream;
    auto* act = static_cast<uint8_t*>(scratch);
    // Use the FP16 dequant scratch. At K=4096, 16k tokens need two slabs in the engine's 64 MiB.
    const size_t row_bytes = (size_t) (k / 64) * AB;
    const int slab = (int) std::min<size_t>(t, bytes / row_bytes / kTileRows * kTileRows);
    for (int row = 0; row < t; row += slab) {
        const int rows = std::min(slab, t - row);
        dense_quant_kernel<<<(rows * (k / 64) + 7) / 8, 256, 0, s>>>(
            (const __half*) x + (size_t) row * ldx, rows, k, ldx, act);
        const DenseTile tile{(const uint8_t*) weights, rows, k, ldy, beta};
        const dim3 grid(n / NW_ROWS, (rows + kTileRows - 1) / kTileRows);
        float* dest = y + (size_t) row * ldy;
        switch (type) {
            case T_Q4_K: dense_i8_kernel<T_Q4_K><<<grid, NW_THREADS, 0, s>>>(tile, act, dest); break;
            case T_Q5_K: dense_i8_kernel<T_Q5_K><<<grid, NW_THREADS, 0, s>>>(tile, act, dest); break;
            case T_Q6_K: dense_i8_kernel<T_Q6_K><<<grid, NW_THREADS, 0, s>>>(tile, act, dest); break;
            case T_IQ4_XS: dense_i8_kernel<T_IQ4_XS><<<grid, NW_THREADS, 0, s>>>(tile, act, dest); break;
            case T_Q8_0: dense_i8_kernel<T_Q8_0><<<grid, NW_THREADS, 0, s>>>(tile, act, dest); break;
        }
        ck(cudaGetLastError(), "dense int8 projection");
    }
}
}  // namespace strata::prefill::fused
