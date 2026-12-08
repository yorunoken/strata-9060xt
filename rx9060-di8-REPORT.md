# Dense int8 prefill on the RX 9060 XT

`STRATA_PF_DENSE_I8=1` enables a per-shape trial for Q4_K, Q5_K, Q6_K, IQ4_XS and Q8_0. The executable is `build-q4opt/strata.di8`. GPU parity, int8 timings and the 25.5k prompt speedup are **unmeasured**. This work used the compiler and existing tuning logs. It ran no GPU jobs or servers.

## Shape timings

Times are milliseconds per GEMM on gfx1200, with FP16 inputs and FP32 output. The two FP16 columns for each token count come from the existing December 7 tuner runs. I matched each row to the solution ID in the actual hipBLASLt 100401 table. A dash means no int8 measurement. Int8 cost in the supplied benchmark includes activation quantization and all slabs. [Calibration table](rx9060/gfx1200-hipblaslt-100401.txt) · [Batch 65 notes](rx9060/NOTES.md#L888)

| N | K | Projection or comparison | T=4096 hipBLAS | Table | Int8 | T=16384 hipBLAS | Table | Int8 |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 8192 | 2048 | GDN QKV, QSA Q | 2.1413 | 2.0993 | – | 8.7410 | 8.2201 | – |
| 4096 | 2048 | GDN z | 1.2628 | 1.0160 | – | 4.6805 | 3.8050 | – |
| 2048 | 4096 | GDN out, QSA output | 1.9037 | 1.1283 | – | 6.5915 | 4.1982 | – |
| 2048 | 512 | Shared down | 0.2322 | 0.1709 | – | 0.8934 | 0.6415 | – |
| 512 | 2048 | Shared gate or up, each | 0.1268 | 0.1257 | – | 0.5166 | 0.4954 | – |
| 2048 | 2048 | Additional requested shape | 0.4761 | 0.4732 | – | 1.9683 | 1.8492 | – |
| 1024 | 2048 | Combined-width comparison | 0.2516 | 0.2516 | – | 0.9632 | 0.9632 | – |

The launcher's GSQABL GGUF header gives 512 output rows each for shared gate and up. The prompt runs two GEMMs. The table has no FP16 entry for N=1024, K=2048, so that row uses hipBLAS. The tuner's best Lt candidates for that shape took 0.2475 and 0.9499 ms. [Shared calls](engine/src/prefill/prefill.cpp#L6064) · [Exact N/K/stride lookup](engine/src/prefill/hipblaslt_tuning.hpp#L124)

## What the switch runs

Both prompt schedules call the same projection dispatcher. BF16 projections and other unselected weights follow the existing route. For T below 256, the prompt keeps FP16. An explicit parity check can still exercise int8 on a short first chunk. Padded inputs, FP16-output mode and unsupported devices keep their existing path. The new kernel itself supports independent input and output strides and the FP32 operation `Y = XWᵀ + beta * Y`. All eight selected prompt call sites have beta zero. [Dispatcher](engine/src/prefill/prefill.cpp#L4053) · [Chunk-major call](engine/src/prefill/prefill.cpp#L5547) · [Layer-major call](engine/src/prefill/prefill.cpp#L9895) · [HIP build targets](engine/cmake/backends/hip.cmake#L47)

On the first eligible call for each weight type, T, N, K and output stride, the engine warms both paths and takes three HIP-event timings of each. It times the active FP16 GEMM with its weight already dequantized. The int8 time includes quantizing the activation. The median int8 time must beat the median FP16 time by more than 3%. The result is cached in the prefill instance. A losing shape returns to the original native projection. `DI8_TIME` prints both medians and the choice. The first encounter pays for calibration. An arbitrary tail length can incur another trial. On the supplied launcher, the FP16 route uses the calibrated table wherever the library accepts its entry. [Selection and timers](engine/src/prefill/dense_i8.cpp#L112) · [Original FP16 GEMM](engine/src/prefill/gemm.cu#L1303)

`STRATA_PF_DENSE_I8_MASK` accepts decimal or hex. Add the bits for the projection kinds you want. The default is 63. [Mask mapping](engine/src/prefill/dense_i8.cpp#L27)

| QKV | z | GDN out | QSA Q | QSA output | Shared gate, up and down |
|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 4 | 8 | 16 | 32 |

## Kernel

A 256-thread workgroup computes **128 output columns × 64 tokens**, advancing **64 K values** per stage. Its eight wave32s each compute four 16×16 output tiles. This gives each unpacked weight group 64 tokens of reuse and each wave 32 FP32 accumulators per lane. Even the 512-output shared gate has 256 workgroups at T=4096 for 32 CUs. This is the existing expert tile adapted to contiguous dense rows. Its performance on these dense shapes still needs measurement. [Dense tile](engine/src/prefill/dense_i8.cu#L29) · [Shared WMMA loop](engine/src/prefill/native_wmma_tile.inc#L1)

Both kernels use the same per-32 activation rounding, GGUF unpackers, WMMA fragments and FP32 scaling. Q4_K and Q5_K apply the minimum using the activation code sum. Q6_K applies separate weight scales to the two 16-value dots. Disassembly shows signed int8 WMMA in all five dense kernels. The compiler reports 24 KiB of LDS per block, zero private scratch, and 159 to 233 VGPRs per lane depending on type. [Quantizer](engine/src/prefill/native_quant_pair.inc#L1) · [GGUF reads](engine/src/prefill/moe_fused_iq.cu#L509) · [Weight conversion](engine/src/prefill/moe_fused_iq.cu#L653) · [Shared staging](engine/src/prefill/native_wmma_unpack.inc#L2) · [WMMA instruction](engine/src/prefill/native_wmma_gfx.cuh#L96)

The int8 path borrows the existing 64 MiB dequant scratch for activations. At T=16384, K=4096 it processes 13,056 rows then 3,328 rows. Each slab reads FP16 input and packed GGUF weights directly. The scratch is reused on the same stream. [Slab launch](engine/src/prefill/dense_i8.cu#L92)

## Run parity

From the worktree root, start a fresh server. The absolute executable path matters because the control server sets a different working directory.

```bash
EXE="$PWD/build-q4opt/strata.di8" PORT=8094 FOREGROUND=1 \
STATE="$HOME/.local/state/strata-rx9060-di8-parity" \
STRATA_PF_DENSE_I8=1 STRATA_PF_DI8_PARITY=1 \
STRATA_HIPBLASLT_TUNING="$PWD/rx9060/gfx1200-hipblaslt-100401.txt" \
  rx9060/run-qwen4-strata.sh --short-read 0
```

After the ready message, send the first request from another terminal.

```bash
curl --fail-with-body -sS http://127.0.0.1:8094/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"What is two plus two?"}],"max_tokens":1,"temperature":0}'
rg -a 'DI8_PARITY|DI8_TIME' "$HOME/.local/state/strata-rx9060-di8-parity/engine.log"
```

On a position-zero chunk, parity samples the first layer encountered for each projection and weight type, including candidates that lose the speed trial. With all six bits enabled, expect all five formats. Each line compares up to four tail tokens and 64 output columns crossing a tile boundary. `a_rel_rms` uses the scalar double dot on the actual activation codes and independent CPU-decoded GGUF weights. Expect order `1e-7`. The check requires `a_rel_rms < 1e-5`, exact activation sums, and finite `b_rel_rms`. The latter compares against the actual FP16 GPU GEMM on the same input. About 1% is a guide, and the log gives the observed value. Stop the server with Ctrl+C. [Parity calculation](engine/src/prefill/dense_i8.cpp#L48)

The standalone target checks all five types at T=67 with padded input, a misaligned output, a three-token final slab, and beta 0 and 1. Its scalar reference quantizes the input independently. `--bench` uses reproducible synthetic weights and exercises the production timing code at exactly T=4096 and 16384. Run the commands separately with the card idle.

```bash
build-q4opt/hip_dense_i8
STRATA_HIPBLASLT_TUNING="$PWD/rx9060/gfx1200-hipblaslt-100401.txt" \
  build-q4opt/hip_dense_i8 --bench 2>&1 | tee /tmp/di8-table.log
STRATA_HIPBLASLT_TUNING= STRATA_HIPBLASLT_TABLE=off \
  build-q4opt/hip_dense_i8 --bench 2>&1 | tee /tmp/di8-default.log
```

The benchmark prints one `DI8_TIME` row per shape and type. Use the table run for the keep decision. [Standalone parity](engine/tests/hip/dense_i8.cpp#L51) · [Shape sweep](engine/tests/hip/dense_i8.cpp#L108)

## Build and default-path verification

Both benchmark gates were clear before building. `cmake --build build-q4opt --target strata` and the standalone `hip_dense_i8` target passed. The new sources compiled without warnings. The build also emitted warnings on pre-existing source lines. `cmp` verified the copy at `build-q4opt/strata.di8`. Its SHA-256 is `9e6695706650aa9bf9137c9681ed6d052fe0adc64e796d46442540934cd8277a`.

With the switch unset or zero, the host calls the original `Gemm::native`. I compared the complete embedded gfx1200 ELF objects for the original expert TU, the Qwen3.6 expert copy and `gemm.cu` against pre-edit snapshots. All three are byte-identical, including all 131, 124 and 5 function bodies respectively. At executable level, all 61 gfx1200 objects in the pre-existing `strata.mlp` also appear byte-identically in `strata.di8`. The additional object contains the dense quantizer and five GEMMs. End-to-end default output identity, numerical parity and actual speed still require a GPU run. The launcher still selects its existing frozen executable unless `EXE` is set. [Default call](engine/src/prefill/prefill.cpp#L4053) · [Launcher](rx9060/run-qwen4-strata.sh#L102)
