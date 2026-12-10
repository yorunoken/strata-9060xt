// BF16 router bodies from native_bf16.cu. The fused grid calls the same code as a device function.
template <int BLOCK_SIZE>
STRATA_MLP_ROUTER_ENTRY(bf16_f32_mmvf_aux1)(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                          float* __restrict__ y, const uint16_t* __restrict__ w_aux,
                                          float* __restrict__ y_aux, int n_in, int n_out, int fast) {
    const int t = threadIdx.x;
    const bool is_aux = (int) blockIdx.x >= n_out;
    const uint16_t* row = is_aux ? w_aux : (w + (size_t) blockIdx.x * n_in);
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    const float2* inputs2 = reinterpret_cast<const float2*>(x);
    __shared__ float partials[32];
    if (t < 32) partials[t] = 0.0f;
    __syncthreads();
    float acc = 0.0f;
    if (BLOCK_SIZE == 256 && fast != 0 && n_in == 2048) {
        uint32_t wv[4];
        float2 xv[4];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) { wv[qq] = weights2[t + qq * BLOCK_SIZE]; xv[qq] = inputs2[t + qq * BLOCK_SIZE]; }
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            acc = __fmaf_rn(f32_from_bf16((uint16_t) wv[qq]), xv[qq].x, acc);
            acc = __fmaf_rn(f32_from_bf16((uint16_t) (wv[qq] >> 16)), xv[qq].y, acc);
        }
    } else
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        const uint32_t weight = weights2[pair];
        const float2 input = inputs2[pair];
        acc = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc);
        acc = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc);
    }
    acc = mmvf_warp_sum(acc);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0) partials[t / 32] = acc;
        __syncthreads();
        if (t < 32) acc = mmvf_warp_sum(partials[t]);
    }
    if (t == 0) {
        if (is_aux) y_aux[0] = acc;
        else y[blockIdx.x] = acc;
    }
}

template <int BLOCK_SIZE, int NT>
STRATA_MLP_ROUTER_ENTRY(bf16_f32_mmvf_multi_aux_cta)(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
                                                   float* __restrict__ y, int64_t ldy, const uint16_t* __restrict__ w_aux,
                                                   float* __restrict__ y_aux, int64_t ldy_aux, int n_in, int n_out, int fast) {
    const int t = threadIdx.x;
    const bool is_aux = (int) blockIdx.x >= n_out;
    const uint16_t* row = is_aux ? w_aux : (w + (size_t) blockIdx.x * n_in);
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    __shared__ float partials[NT][32];
    if (t < 32) {
#pragma unroll
        for (int k = 0; k < NT; ++k) partials[k][t] = 0.0f;
    }
    __syncthreads();
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
    if (BLOCK_SIZE == 256 && fast != 0 && n_in == 2048) {
        float2 xin[NT][4];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                xin[k][qq] = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + (t + qq * BLOCK_SIZE));
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            const uint32_t weight = __ldg(weights2 + t + qq * BLOCK_SIZE);
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                acc[k] = __fmaf_rn(w0, xin[k][qq].x, acc[k]);
                acc[k] = __fmaf_rn(w1, xin[k][qq].y, acc[k]);
            }
        }
    } else {
        for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
            const uint32_t weight = __ldg(weights2 + pair);
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                const float2 input = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
                acc[k] = __fmaf_rn(w0, input.x, acc[k]);
                acc[k] = __fmaf_rn(w1, input.y, acc[k]);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        acc[k] = mmvf_warp_sum(acc[k]);
        if constexpr (BLOCK_SIZE > 32) {
            if ((t & 31) == 0) partials[k][t / 32] = acc[k];
        }
    }
    if constexpr (BLOCK_SIZE > 32) {
        __syncthreads();
        if (t < 32) {
#pragma unroll
            for (int k = 0; k < NT; ++k) acc[k] = mmvf_warp_sum(partials[k][t]);
        }
    }
    if (t == 0) {
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if (is_aux) y_aux[(size_t) k * ldy_aux] = acc[k];
            else y[(size_t) k * ldy + blockIdx.x] = acc[k];
        }
    }
}
