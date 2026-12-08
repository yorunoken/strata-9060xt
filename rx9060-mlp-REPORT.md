# RX 9060 XT decode MLP

`STRATA_MLP_FUSE` defaults to zero. For the supplied T=3 trace, the expected launch counts before combine are seven with the switch off, four with value 1, and three with value 3. These counts come from the dispatch code. GPU timings and output parity still need a run.

| Value | Launches before combine on the traced path |
| --- | --- |
| 0 | Router plus scalar gate, route and publish, shared gate/up, shared SwiGLU and Q8_1, shared down, routed gate/up, routed down |
| 1 | Router plus scalar gate and shared gate/up, route and publish, routed gate/up, both downs |
| 3 | Router plus scalar gate, shared gate/up and route publication in one launch, then routed gate/up, then both downs |

If the preceding FFN read did not supply the quantized input, the verifier quantizes it once before the fused router. Value 2 alone uses the original path.

## Implementation

- The verifier checks the device and window in `engine/src/core/verify.cpp:1744`. The per-layer checks and front launch start at `:3091`. The shared branch at `:3241` reuses the input quantization. The VRAM expert dispatch at `:3364` completes the shared output. This path takes 1 to 4 rows on gfx1200, with 2048 input features, 512 shared features, 256 experts and eight picks. It requires the existing LFUSE and QDEDUP paths, exact MMVQ, ordinary Q8_0 shared weights and fused shared SwiGLU. Active loop adapters, a forked shared stream and folded expert layers use the old dispatch.
- In `engine/src/kernels/cuda/mlp_router.cu:29`, 256 blocks compute router rows, one computes the shared scalar gate and 512 compute the shared gate/up pair. Each pair block contains two logical 128-thread MMVQ blocks with separate reduction scratch. The router bodies live in `engine/src/kernels/cuda/bf16_aux_block.cuh:3`. The MMVQ block indexing and reduction live in `engine/src/kernels/cuda/mmvq_multi_body.cuh:5`. The HIP build includes the router at `engine/cmake/strata_gpu_engine.cmake:111`.
- The type check at `engine/src/kernels/cuda/iq_kernels.cu:7854` takes mode 8 with IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS or IQ3_S for each routed projection. IQ2 downs also require `STRATA_LDS_DOWN_IQ2=1`. The launch at `:7908` keeps the existing routed gate/up kernel. The down kernel at `:7877` runs the original routed tile body or a shared tile. Every shared tile computes its 512-wide hidden rows in LDS with the same lane function as the standalone SwiGLU and Q8_1 kernel. See `engine/src/kernels/cuda/native_down_lds.cuh:3` and `engine/src/kernels/cuda/swiglu_q81_lane.cuh:20`.

## Counter and doorbell

Value 3 moves publication into the router only when the existing RHP path qualifies. Each verifier group uses a separate word in the padding after its plan. The verifier allocates that padding at `engine/src/core/verify.cpp:1330` and zeroes the arena at `:1353`.

The lane that stores an expert's logits releases them with a device-scope atomic increment. Only the 256 router blocks vote. Each lane of the winning block acquires the count before reading logits. The block runs the existing top-8, hit plan and mapped-host doorbell code, synchronizes, then resets the count. See `engine/src/kernels/cuda/mlp_router.cu:47` and `engine/src/kernels/cuda/route_hits_publish.cuh:181`. In the gfx1200 disassembly, all four publishing variants wait for stores before the atomic and invalidate at device scope before reading the logits.

## Parity command

Run from the worktree root on the RX 9060 XT.

```sh
env STRATA_Q4_OPT=1 STRATA_EXP_MODE=8 STRATA_LDS_DOWN_IQ2=1 STRATA_MMVF_ROWS=0 STRATA_TSUM=0 ./build-q4test/verify_fuse_parity --mlp
```

The test at `engine/src/kernels/verify_fuse_parity.cpp:246` compares both modes against the unfused launches. It covers T=1..4 and all 25 gate/up and down format pairs. It checks the logits, scalar gate, IDs, weights, whole plan, mapped rows and IDs, doorbell, shared gate/up and down, routed scratch and expert outputs. It exercises both slot tables and fixed slot strides. For each T, it replays one graph 64 times with changing inputs and residency. Each replay checks the doorbell increment and the reset counter. Repeated input rows exercise groups with up to four entries for one expert.

Expected final line on success is `mlp: 452 bitwise cases, 64 graph replays per window size`.

## Build and default path

Both requested targets built for gfx1200. The benchmark lock was absent and the launcher process check was empty before each build. `cmp` confirmed `build-q4opt/strata.mlp` matches `build-q4opt/strata`. The copy's SHA-256 is `05250747747966a609c0c3acd95f2b2017861288532b25c24f90857582f6f704`.

With the switch unset or zero, dispatch selects the existing graph nodes in their original order. I compared the gfx1200 instruction bytes for every previously compiled device function in the seven saved objects.

| Saved object | Identical functions |
| --- | ---: |
| iq_kernels | 734 / 734 |
| native_bf16 | 203 / 203 |
| native_mmvq | 504 / 504 |
| native_moe | 8 / 8 |
| native_router | 5 / 5 |
| shared_expert | 11 / 11 |
| verify_kernels | 82 / 82 |

I also compared the linked executable with the previous `strata.cmt` build. All 3,031 prior gfx1200 function symbols matched by name and instruction bytes. All 3,030 prior kernel descriptors matched after omitting the image-relative entry address. The new executable adds eight router variants and five down variants. Existing compiler warnings remain. The new fusion code and parity fixture compiled without new warnings. `git diff --check` passed.

I ran no GPU workload or server. Fused output equality, counter behavior on the card, actual graph counts and decode speed remain unmeasured.
