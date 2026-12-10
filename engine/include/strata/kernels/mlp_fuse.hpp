// HIP q4_lite verify MLP. The front and both downs use the same group-local outputs.
#pragma once

#include "strata/kernels/iq_kernels.hpp"

namespace strata::kernels {

struct MlpShared {
    const void *gate_weight, *up_weight, *down_weight;
    float *gate, *up, *out;
};
struct MlpPublish {
    int32_t* ids;
    float* weights;
    const int32_t* res;
    const uint8_t* cache_base;
    const unsigned long long* slot_off;
    long long blob;
    int32_t* plan;
    long long capx;
    float* x_out;
    int32_t* ids_out;
    uint32_t *seq, *counter;
};

int mlp_mmvf_fast();
bool mlp_shared_supported(const MlpShared& shared, int n);
bool mlp_experts_supported(int gu_type, int down_type);
void mlp_router_pair(const float* x, const void* xq, const uint16_t* router, const uint16_t* aux,
                     float* logits, float* g, const MlpShared& shared, int n, const MlpPublish& publish, void* stream);
void mlp_grouped(const NativeExpertLayout& L, const unsigned long long* ptr, const int32_t* start, const int32_t* count,
                 const int32_t* dst, const int32_t* tok, const void* xq, void* scratch, float* out,
                 const MlpShared& shared, int n, void* stream);

}  // namespace strata::kernels
