// The bodies of three FFN-side kernels of a verify layer: the qwen4-opt top-K on the logits (route_topk_logits),
// the partial-VRAM hit plan (resident_hits_plan_kernel) and the residency-aware doorbell (doorbell_publish_res_kernel).
// Each kernel calls its body; STRATA_RHP_FUSE=1 runs all three in one launch (route_hits_publish_256x8), so the
// fused path computes the same bits as the three launches.
#pragma once

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace strata::kernels::rhp {

// One warp, one token: the top-K experts of NE logits and the softmax of the K selected logits.
template <int NE, int K>
__device__ __forceinline__ void route_topk_logits_row(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                                      float* __restrict__ weights, int lane) {
    static_assert(NE % 32 == 0 && K <= 32, "experts in whole warps, at most 32 picks");
    constexpr int V = NE / 32;
    float values[V];
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] = logits[lane + i * 32];
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float sel_logit = -FLT_MAX;
    float top0_logit = -FLT_MAX;
#pragma unroll
    for (int rank = 0; rank < K; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < V; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if (rank == 0) top0_logit = best;
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < V; ++i) {
                if (lane + i * 32 == expert) values[i] = -INFINITY;   // unrolled register mask: no dynamic values[expert / 32] local-memory spill
            }
            ids[rank] = expert;
        }
        if (rank == lane) sel_logit = best;
    }
    const float w_raw = (lane < K) ? expf(sel_logit - top0_logit) : 0.0f;
    float selected_sum = w_raw;
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) selected_sum += __shfl_xor_sync(0xffffffffu, selected_sum, mask, 32);
    selected_sum = max(selected_sum, 6.103515625e-5f);
    if (lane < K) weights[lane] = w_raw / selected_sum;
}

// The whole block (NT threads, n <= NT entries): the VRAM groups of the routed ids in first-occurrence order.
template <int NT>
__device__ __forceinline__ void resident_hits_plan_block(const int32_t* __restrict__ ids, int n, int k,
                                                         const int32_t* __restrict__ res, int n_expert,
                                                         const uint8_t* cache_base,
                                                         const unsigned long long* slot_off, long long blob,
                                                         int32_t* __restrict__ pl, long long capx) {
    constexpr int NW = NT / 32;
    __shared__ int32_t s_ids[NT];
    __shared__ int32_t s_excl[NT];
    __shared__ int32_t s_wsum[NW];
    const int tid = threadIdx.x;

    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = ids[tid];
        slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        s_ids[tid] = slot >= 0 ? eid : -1;
    } else {
        s_ids[tid] = -1;
    }
    __syncthreads();

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    const bool hit = (tid < n && slot >= 0);
    if (hit) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }
    const bool is_first = (hit && first_j == tid);
    const int my_cnt = is_first ? count_same : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    s_excl[tid] = pref - my_pack;
    if (lane == 31) s_wsum[warp] = pref;
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (is_first) {
        int tot = s_excl[tid];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < warp) tot += s_wsum[w];
        }
        const int grp_idx = tot & 0xffff;
        const int ent_start = tot >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (hit) {
        const int fj_warp = first_j >> 5;
        int fj_tot = s_excl[first_j];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < fj_warp) fj_tot += s_wsum[w];
        }
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    if (tid == 0) {
        int tot = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) tot += s_wsum[w];
        const int groups = tot & 0xffff;
        const int entries = tot >> 16;
        start[groups] = entries;
        start2[0] = entries;
        counts[0] = groups;
        counts[1] = entries;
        counts[2] = 0;
    }
}

// The whole block (k <= blockDim.x): the routed ids to the host, the rows too when any id is not in VRAM, then the ring.
__device__ __forceinline__ void doorbell_publish_res_block(const float* __restrict__ x, const int32_t* __restrict__ ids,
                                                           const int32_t* __restrict__ d_res, int n_expert, int n, int k,
                                                           float* x_out, int32_t* ids_out, uint32_t* seq,
                                                           int fence_after) {
    int any_miss = 0;
    if ((int) threadIdx.x < k) {
        const int32_t id = ids[threadIdx.x];
        ids_out[threadIdx.x] = id;
        if (d_res == nullptr || id < 0 || id >= n_expert || d_res[id] < 0) any_miss = 1;
    }
    if (__syncthreads_or(any_miss)) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) x_out[i] = x[i];
        __threadfence_system();
    } else if ((int) threadIdx.x < k) {
        __threadfence_system();
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile uint32_t*) seq = *(volatile uint32_t*) seq + 1u;
        if (fence_after) __threadfence_system();
    }
}

__device__ __forceinline__ void publish_block(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights, int n_tok,
    const int32_t* __restrict__ res, int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
    long long blob, int32_t* __restrict__ pl, long long capx, const float* __restrict__ x, int nx, float* x_out,
    int32_t* ids_out, uint32_t* seq, int fence_after) {
    const int warp = (int) threadIdx.x >> 5;
    if (warp < n_tok)
        rhp::route_topk_logits_row<256, 8>(logits + (size_t) warp * 256, ids + (size_t) warp * 8, weights + (size_t) warp * 8,
                                           (int) threadIdx.x & 31);
    __syncthreads();   // the ids written above are read by the whole block below
    rhp::resident_hits_plan_block<256>(ids, n_tok * 8, 8, res, n_expert, cache_base, slot_off, blob, pl, capx);
    rhp::doorbell_publish_res_block(x, ids, res, n_expert, nx, n_tok * 8, x_out, ids_out, seq, fence_after);
}

}  // namespace strata::kernels::rhp

namespace strata::kernels {
/// The doorbell's fence after the ring (elementwise.cu): HIP always, CUDA only for STRATA_PEER_AUTONOMOUS.
int doorbell_fence_after();
}  // namespace strata::kernels
