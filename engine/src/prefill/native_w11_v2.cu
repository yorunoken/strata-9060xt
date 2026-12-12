// A separate code object keeps the original gfx1200 codebook addresses and kernels intact.
#define STRATA_FUSED_DECODE_ONLY 1
#include "moe_fused_iq.cu"

namespace strata::prefill::fused {
namespace {
#include "native_wmma_gfx.cuh"

// gfx1200. Eight waves cover 64 weight rows and 128 routed tokens.
// The block decodes a whole GGUF superblock per weight row between barriers.
template<int WT, bool GU, bool FLAT = false>
__global__ void __launch_bounds__(256)
native_w11_v2_kernel(Batch b, NativeGeom geo, const int32_t* offsets, const uint8_t* act, const int32_t* src, uint8_t* out, float* dm) {
#if defined(__gfx1200__)
    constexpr int M = 64, R = 128, K = GU ? GU_ROWS_K : D_ROWS_K;
    constexpr int scales = per16(WT) ? 2 : 1;
    const int e = b.e0 + blockIdx.y, fb = blockIdx.x;
    const int first = offsets[e] + R * blockIdx.z, stop = offsets[e + 1];
    if (first >= stop) return;
    const int tid = threadIdx.x, lane = tid & 31, hi = lane / 16, lo = lane % 16;
    const int wm = (tid / 32) % 2, wn = tid / 64;
    // Contiguous wave32 reads: one uint2 per lane is the entire gfx12 A fragment.
    union Stage {
        uint2 a[16][M / 16][32];
        float h[R][M / 2 + 1];
    };
    __shared__ Stage stage;
    __shared__ __align__(16) float ws[8][scales][M];
    __shared__ __align__(16) uint8_t grid[grid_bytes(WT)];
    __shared__ uint4 signs[sign_entries(WT)];
    for (int i = tid; i < grid_bytes(WT) / 4; i += 256)
        reinterpret_cast<uint32_t*>(grid)[i] = reinterpret_cast<const uint32_t*>(grid_src<WT>())[i];
    if (tid < sign_entries(WT)) signs[tid] = sign_entry(tid, sign_entries(WT) == 128);
    nw_barrier();

    const int ur = tid % M;
    const uint8_t* weights = b.blob[blockIdx.y] + (GU ? (ur % 2 ? geo.up_off : 0) + (fb * (M / 2) + ur / 2) * geo.gu_row
                                                     : geo.down_off + (fb * M + ur) * geo.d_row);
    for (int row = first; row < stop; row += R * gridDim.z) {
        const int nrows = min(R, stop - row);
        const uint8_t* brow[2];
        uint32_t boff[2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int r = row + min(32 * wn + nt * 16 + lo, nrows - 1);
            if constexpr (FLAT) boff[nt] = uint32_t(GU ? src[r] : r) * (K / 64 * AB);
            else brow[nt] = act + size_t(GU ? src[r] : r) * (K / 64 * AB);
        }
        float acc[2][2][8] = {};
        for (int sb = 0; sb < K / 256; ++sb) {
            nw_barrier(); // previous readers, including H in the aliased stage
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int group = tid / M + 4 * j;
                uint32_t raw[raw_words(WT)], q[8], unused[4]{};
                float s0, s1;
                load_unit<WT>(weights + sb * block_bytes(WT), group, raw);
                convert<WT>(raw, grid, unused, q, s0, s1, signs);
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    stage.a[group * 2 + k / 2][ur / 16][(k % 2) * 16 + ur % 16] = make_uint2(q[2 * k], q[2 * k + 1]);
                ws[group][0][ur] = s0;
                if constexpr (scales == 2) ws[group][1][ur] = s1;
            }
            nw_barrier();
            if (32 * wn >= nrows) continue;
#pragma unroll 1
            for (int group = 0; group < 8; ++group) {
                nw_ab b0[2], b1[2];
                float dx[2];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    if constexpr (FLAT) {
                        // A scalar activation base plus two byte offsets per lane. Keep
                        // the compiler from rebuilding 64-bit pointers for each group.
                        const int block = (sb * 4 + group / 2) * AB;
                        uint32_t qo = boff[nt] + block + (group % 2) * 32 + hi * 8;
                        uint32_t ds = boff[nt] + block + (group % 2) * 4;
                        asm("" : "+v"(qo), "+v"(ds));
                        const auto* q = reinterpret_cast<const uint2*>(act + qo);
                        dx[nt] = *reinterpret_cast<const float*>(act + ds + 64);
                        b0[nt] = nw_v(q[0]); b1[nt] = nw_v(q[2]);
                    } else {
                        const uint8_t* p = brow[nt] + (sb * 4 + group / 2) * AB;
                        const auto* q = reinterpret_cast<const uint2*>(p + (group % 2) * 32 + hi * 8);
                        b0[nt] = nw_v(q[0]); b1[nt] = nw_v(q[2]);
                        dx[nt] = reinterpret_cast<const float*>(p + 64)[group % 2];
                    }
                }
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int tile = 2 * wm + mt;
                    const nw_ab a0 = nw_v(stage.a[2 * group][tile][lane]);
                    const nw_ab a1 = nw_v(stage.a[2 * group + 1][tile][lane]);
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        // A signed 32-term int8 dot fits exactly in FP32. Preserve the old FP32 scale and FMA order.
                        const nw_i8 zero{};
                        const nw_i8 v0 = nw_wmma(a0, b0[nt], zero);
                        const nw_i8 v1 = nw_wmma(a1, b1[nt], scales == 2 ? zero : v0);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int m = 16 * tile + 8 * hi + i;
                            if constexpr (scales == 2) {
                                const float v = fmaf(ws[group][1][m], float(v1[i]), ws[group][0][m] * float(v0[i]));
                                acc[mt][nt][i] = fmaf(dx[nt], v, acc[mt][nt][i]);
                            } else {
                                acc[mt][nt][i] = fmaf(ws[group][0][m] * dx[nt], float(v1[i]), acc[mt][nt][i]);
                            }
                        }
                    }
                }
            }
        }
        if constexpr (GU) nw_barrier();
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int r = 32 * wn + 16 * nt + lo;
            if (r >= nrows) continue;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const auto& v = acc[mt][nt];
                const int m = 32 * wm + 16 * mt + 8 * hi;
                if constexpr (GU) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float gt = v[2 * i];
                        stage.h[r][m / 2 + i] = gt / (1.0f + __expf(-gt)) * v[2 * i + 1];
                    }
                } else {
                    float4* p = reinterpret_cast<float4*>(dm + size_t(row + r) * kMoeEmbd + fb * M + m);
                    p[0] = make_float4(v[0], v[1], v[2], v[3]);
                    p[1] = make_float4(v[4], v[5], v[6], v[7]);
                }
            }
        }
        if constexpr (GU) {
            nw_barrier();
            if (tid < nrows) {
                float am = 0;
#pragma unroll
                for (int i = 0; i < 32; ++i) am = fmaxf(am, fabsf(stage.h[tid][i]));
                const float inv = am > 0 ? 127.f / am : 0;
                uint32_t packed[8]{};
                int sum = 0;
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    int c = __float2int_rn(stage.h[tid][i] * inv);
                    packed[i / 4] |= uint32_t(uint8_t(c)) << (8 * (i % 4));
                    sum += c;
                }
                uint8_t* p = out + size_t(row + tid) * H_ROW_BYTES + (fb / 2) * AB;
                uint4* q = reinterpret_cast<uint4*>(p + (fb % 2) * 32);
                q[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
                q[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
                reinterpret_cast<float*>(p + 64)[fb % 2] = am / 127.f;
                reinterpret_cast<float*>(p + 72)[fb % 2] = float(sum);
            }
        }
    }
#else
    (void)b; (void)geo; (void)offsets; (void)act; (void)src; (void)out; (void)dm;
    __builtin_trap();
#endif
}

template<bool GU, bool FLAT = false>
void launch_product(const Batch& b, const NativeGeom& g, const int32_t* offsets, int64_t n, int experts,
                    const uint8_t* act, const int32_t* src, uint8_t* out, float* dm, cudaStream_t stream) {
    const unsigned partitions = (unsigned) std::clamp<int64_t>((n / experts + 127) / 128, 1, 8);
    const dim3 grid((GU ? GU_ROWS_N : D_ROWS_N) / 64, b.e1 - b.e0, partitions);
#define W11_LAUNCH(T) native_w11_v2_kernel<T, GU, FLAT><<<grid, NW_THREADS, 0, stream>>>(b, g, offsets, act, src, out, dm)
    switch (GU ? g.gu_type : g.d_type) {
        case T_IQ2_XXS: W11_LAUNCH(T_IQ2_XXS); break;
        case T_IQ2_XS:  W11_LAUNCH(T_IQ2_XS);  break;
        case T_IQ2_S:   W11_LAUNCH(T_IQ2_S);   break;
        case T_IQ3_XXS: W11_LAUNCH(T_IQ3_XXS); break;
        case T_IQ3_S:   W11_LAUNCH(T_IQ3_S);   break;
    }
#undef W11_LAUNCH
}
} // namespace

void w11_v2_product(bool gu, const Batch& b, const NativeGeom& g, const int32_t* offsets, int64_t n, int experts,
                    const uint8_t* act, const int32_t* src, uint8_t* out, float* dm, cudaStream_t stream) {
#if defined(STRATA_RX9060_Q4)
    const char* flat = std::getenv("STRATA_PF_W11_FLAT");
    // Bound both strides by the larger one. Even the layer-major walk's
    // nonlocal source indices fit (at most 65,280 tokens per chunk).
    if (flat && std::strcmp(flat, "1") == 0 && n <= UINT32_MAX / (GU_ROWS_K / 64 * AB)) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) std::fprintf(stderr, "strata prefill: STRATA_PF_W11_FLAT on (32-bit activation offsets)\n");
        if (gu) launch_product<true, true>(b, g, offsets, n, experts, act, src, out, dm, stream);
        else launch_product<false, true>(b, g, offsets, n, experts, act, src, out, dm, stream);
        return;
    }
#endif
    if (gu) launch_product<true>(b, g, offsets, n, experts, act, src, out, dm, stream);
    else launch_product<false>(b, g, offsets, n, experts, act, src, out, dm, stream);
}
} // namespace strata::prefill::fused
