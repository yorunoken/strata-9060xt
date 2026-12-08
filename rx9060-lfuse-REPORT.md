# STRATA_LFUSE on device hits

The gfx1200 HIP Release target built and linked with `cmake --build build-q4opt --target strata`. The configured geometry was `q4_lite` (256 experts, top 8, width 2048), with `STRATA_Q4_OPT=1` for C++ and HIP. The build emitted warnings in existing code, including ignored HIP return values. Verification was compile-only. GPU output parity, launch counts and decode speed remain unmeasured.

## Diff

- `engine/src/core/verify.cpp` computes hits-combine support and LFUSE eligibility once per token group during graph capture. The device-hits path can now use the router auxiliary gate, paired gate/up projections and a gated hits-plus-parts combine. The all-resident path keeps its existing eligibility and combine.
- `engine/src/kernels/cuda/native_moe.cu` and `engine/include/strata/kernels/native_moe.hpp` add `native_moe_combine_multi_hits_added_gated`. Both wrappers launch specializations of the same float4 kernel.

## Dispatch and fallback

For partial residency, LFUSE requires the device-hits plan, batched decode, enabled native BF16 shared projections and native combine, fused hits, and a supported group shape and alignment. Profiling, remote experts and a forked shared stream exclude this path. The capture retains the existing eight-row ceiling even in a wide build.

Eligibility lets `pre()` try the router auxiliary GEMV. Its actual return value, `sg_ready`, supplies both the defer bit in `shared_expert_multi` and the value saved in `sg_gated_[grp]` after that call succeeds. Each group reaches its matching `post()` before the next layer's `pre()` can overwrite that slot. The gated combine reads the same group's raw logits at `sh_g_ + tb`. If the router declines, the shared expert scales its own output. The pair bit is independent and retains its existing weight and layout checks.

With Q4 optimizations enabled, one row can defer its gate. Pairing starts at two rows. A one-row group whose gate was not deferred keeps the original `moe_hit_add` and per-token combine. At five rows, the existing auxiliary GEMV requires `STRATA_MMVF_ROWS=1` and its usual shape checks. With rows mode off, the Q4 multi-row auxiliary variant covers only two through four rows, so a five-row group can still pair eligible projections but scales the shared row in the shared expert.

## Bitwise evidence

The gated kernel keeps the hit mask, the addition of each listed hit to its part, the first rounded weight product and the subsequent `fmaf` calls in expert order. It applies the same `__fdividef(1.0f, 1.0f + __expf(-g))` expression as `sigmoid_scale_rows_vec4_kernel`. Each shared lane is multiplied before its final add. HIP disables contraction for the product and CUDA uses `__fmul_rn`.

I disassembled the gfx1200 device objects from the build. The standalone scale and gated combine use the same exponential and division sequence. The gated combine emits four FP32 shared-row multiplies and four separate FP32 adds, preserving the rounding point of the standalone scale's store. The ungated hits kernel has the same arithmetic instructions as the pre-change object. This checks the generated arithmetic on gfx1200. An end-to-end bitwise comparison still requires a GPU.
