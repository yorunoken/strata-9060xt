// HIP verify router and shared Q8_0 gate/up. Keep this graph node in its own code object.
#if defined(STRATA_USE_HIP) && defined(STRATA_Q4_OPT)
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/mlp_fuse.hpp"
#include "mmvq_block.cuh"
#include "route_hits_publish.cuh"

#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {
__device__ __forceinline__ float mmvf_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}

#define STRATA_MLP_ROUTER_ENTRY(name) __device__ __forceinline__ void name##_block
#include "bf16_aux_block.cuh"
#undef STRATA_MLP_ROUTER_ENTRY

struct MlpQ80 { half d; int8_t qs[32]; };
struct MlpQ81 { half2 ds; int8_t qs[32]; };
static_assert(sizeof(MlpQ80) == 34 && sizeof(MlpQ81) == 36);

template<int T, bool Publish>
__global__ void __launch_bounds__(256) mlp_router_pair_kernel(const float* x, const MlpQ81* xq,
        const uint16_t* router, const uint16_t* aux, float* logits, float* g, MlpShared sh, MlpPublish p, int fast) {
    const int tid = threadIdx.x;
    if (blockIdx.x >= 257) {
        using F = mmvq::Q80Traits<MlpQ80, MlpQ81>;
        mmvq::multi_block<F, T, 1, true>(blockIdx.x - 257, (const MlpQ80*) sh.gate_weight, xq, sh.gate, 2048, 512,
            (const MlpQ80*) sh.up_weight, sh.up);
        return;
    }
    if constexpr (T == 1)
        bf16_f32_mmvf_aux1_block<256>(x, router, logits, aux, g, 2048, 256, fast);
    else
        bf16_f32_mmvf_multi_aux_cta_block<256, T>(x, 2048, router, logits, 256, aux, g, 1, 2048, 256, fast);
    if constexpr (Publish) {
        if (blockIdx.x == 256) return;   // the scalar gate is consumed later, by combine
        __shared__ int last;
        if (tid == 0) {
            // The same lane stored this expert's logits. Each release joins the counter's release sequence.
            last = __hip_atomic_fetch_add(p.counter, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT) == 255;
        }
        __syncthreads();
        if (!last) return;
        // Every reader acquires the final count on this CU before reading other CUs' logits.
        (void) __hip_atomic_load(p.counter, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        rhp::publish_block(logits, p.ids, p.weights, T, p.res, 256, p.cache_base, p.slot_off, p.blob, p.plan, p.capx,
                           x, T * 2048, p.x_out, p.ids_out, p.seq, 1);
        __syncthreads();
        if (tid == 0) __hip_atomic_store(p.counter, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}
}  // namespace

void mlp_router_pair(const float* x, const void* xq, const uint16_t* router, const uint16_t* aux,
                     float* logits, float* g, const MlpShared& sh, int n, const MlpPublish& p, void* stream) {
    const auto launch = [&]<int T, bool Publish>() {
        mlp_router_pair_kernel<T, Publish><<<257 + 512, 256, 0, (cudaStream_t) stream>>>(
            x, (const MlpQ81*) xq, router, aux, logits, g, sh, p, mlp_mmvf_fast());
    };
    auto rows = [&]<bool Publish>() {
        switch (n) {
            case 1: launch.template operator()<1, Publish>(); break;
            case 2: launch.template operator()<2, Publish>(); break;
            case 3: launch.template operator()<3, Publish>(); break;
            case 4: launch.template operator()<4, Publish>(); break;
            default: throw std::invalid_argument("mlp_router_pair: expected 1..4 rows");
        }
    };
    if (p.counter) rows.template operator()<true>();
    else rows.template operator()<false>();
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mlp_router_pair: ") + cudaGetErrorString(e));
}
}  // namespace strata::kernels
#endif
