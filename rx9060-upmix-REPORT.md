# RX 9060 XT prompt up projection and mix

`STRATA_HC_UPMIX=1` now selects the fused WMMA kernel on gfx1200. The switch defaults off on this card. The device code compiled for the q4_lite geometry. Runtime parity, speed and end-to-end quality still need a run on the card.

## Dispatch and changes

- The GSQ pack index used by the saved benchmark has 80 up rows of kind 4, each with `ne0=256` and `ne1=8192`. The loader maps kind 4 to `Bf16InF32` and preserves that metadata when it skips a weight's resident bytes. For packed GGUF Q8_0, `hc_bf16_view` expands the up weights into scratch slot 1 on the compute stream. The temporary `wu` points at those BF16 bytes. Its `q8_scale` is null. The non-null scale belongs to the separate `STRATA_HC_REQ8` representation, which still uses its own expansion path. The scratch release remains after the queued reads. [Weight loader](engine/src/core/weights.cpp) · [BF16 view](engine/src/core/native_dense.cpp)
- On the normal gfx1200 prompt path, `m.f16_io=false`, `gr_silu` writes BF16, and the default `STRATA_PREFILL_BF16X2=0` leaves both low-part pointers null. Mode 1 needs the activation remainder and the mixed remainder. Mode 2 still needs the mixed remainder. The fused kernel declines both. The separate `STRATA_GR_UNFUSED=1` path and any explicit `STRATA_PF_SWITCH_MIN_T` threshold keep their existing behavior. [Prompt dispatch](engine/src/prefill/prefill.cpp)
- With the switch enabled on the reported long prompts, the gfx11-only device check was the blocker. A separate length gate affected chunks of 1 to 32 tokens: the HIP build compiles `prefill.cpp` with the host C++ compiler, so its `__HIPCC__` guard selected the CUDA minimum of 33. It now recognizes the host target's `STRATA_USE_HIP`. The existing per-device capability cache accepts gfx11 and gfx1200/1201. Each compiled device image supplies its own fragment layout. [Kernel and launcher](engine/src/prefill/kernels.cu) · [API](engine/include/strata/prefill/kernels.hpp)
- The kernel keeps the existing 256-token × 16-column block and one LDS weight tile for all four streams. On gfx12 a half-wave reads eight K values per lane. Lane `l` owns column `l & 15` and rows `8*(l >> 4) + i`; both the K offset and output row change relative to gfx11. The port reuses the prompt GDN fragment load and FP16 WMMA helpers. Inspection of the gfx1200 object found 64 BF16 WMMA instructions and 64 FP16 WMMA instructions in the two alternative branches, 76 VGPRs, wave32 and zero reported spills. [Fragment helpers](engine/src/prefill/gdn_wmma12.inc)

## Numerics and parity

Both BF16 paths consume the same rounded activations and weights and accumulate in FP32. A different dot-product reduction order can change the last bits of a gate. Both paths then compute `R * rs * norm_weight`, accumulate four `fmaf(x, sigmoid(gate), sum)` operations in stream order, and divide by four. They store the FP32 result, the activation-format image via `act16`, and the FP16 image via `hf` when requested. Both only read R. Each wave clamps out-of-range input rows for the final WMMA tile and suppresses their output stores.

With explicit `STRATA_HIP_PROMPT_F16=1`, the stage and GEMM use FP16 activations. The fused gfx12 branch stages the finite BF16 weights as FP16, accumulates in FP32 and rounds each gate to FP16 before sigmoid, matching the default GEMM's FP16 output and widening step. Values near a rounding boundary can change a 16-bit output image.

`STRATA_HC_UPMIX_CHECK=N` runs the production pair on the same stream, saves its mixed FP32 output, then compares the fused result elementwise. The check counter now claims reads atomically and the copies and synchronization report errors. Look for `(upmix)` on the check lines. Use a separate process without the check for timing.

## Expected gain

Fusion removes a 32 KiB FP32 write and a 32 KiB read per token per layer half, plus one launch. The normal fallback scratch is still allocated. The mix still reads R and writes all requested outputs. The saved phase timings give the following conditional estimates, assuming the other phases take the same time. [Baseline engine log](rx9060/runs/w-ref/engine.log)

| Tokens | Up + mix / GPU timeline | If the pair gets 1.5× faster | If the pair gets 2× faster |
|---:|---:|---:|---:|
| 28,404 | 368 + 634 / 12,502 ms | 334 ms saved, 2.7% | 501 ms saved, 4.0% |
| 112,541 | 1,581 + 3,222 / 42,343 ms | 1,601 ms saved, 3.8% | 2,402 ms saved, 5.7% |

The two phases account for 8.0% and 11.3% of those GPU timelines. These are bounds on the available time. The fused kernel must recover enough bandwidth to offset any GEMM throughput loss against the library. A slowdown is possible. In `STRATA_PREFILL_TIMING=1`, the fused work lands under `hc read: up`. Compare **up plus mix** and the full timeline between processes.

## Build and run

From the worktree root, both requested targets compiled and linked with these commands.

```sh
nice -n 19 taskset -c 11 cmake --build build-q4opt --target strata -- -j1
nice -n 19 taskset -c 11 cmake --build build-q4test --target hip_gr_upmix_parity -- -j1
```

Run the standalone test on the card after the current benchmark finishes.

```sh
./build-q4test/hip_gr_upmix_parity --bench --max-t 16384
```

The test uses the compiled geometry and deterministic random inputs. It prints full-array max absolute error and relative RMS of `mixed` (L2 error divided by reference L2), checks both 16-bit images against the fused FP32 result, and compares sampled values with an FP64 calculation. Its regular parity cases also cover partial waves and FP16 I/O. The three BF16 timing cases are T=512, 4096 and 16384. Each reports default-pair and fused median GPU-event times over 20 alternating-order samples after three warmups. Ten distinct 4 MiB up matrices span 40 MiB. At T=512, three R banks span 48 MiB. At the larger sizes one R bank occupies 128 or 512 MiB. This exceeds the 32 MiB MALL without assuming a cache miss on every access. [Standalone test](engine/src/prefill/gr_upmix_parity.cu)

The reference calls the engine's `Gemm::bf16` and `gr_mix_r`. Strata uses its explicit hipBLASLt solution when a compatible tuning table covers the shape and falls back to hipBLAS GemmEx otherwise. The bundled gfx1200 table lacks this q4_lite up shape. The saved phase labels do not identify the library kernel. To measure an explicit hipBLASLt reference, use the repository's tuner on the card and verify the `Lt solution=... dtype=bf16` messages for all three shapes. [GEMM dispatch](engine/src/prefill/gemm.cu) · [Tuner](terminal/tools/hip/tune_hipblaslt.cpp)

```sh
nice -n 19 taskset -c 11 cmake --build build-q4test --target tune_hipblaslt -- -j1
table=$(mktemp)
./build-q4test/tune_hipblaslt --case bf16,512,8192,256,8192 \
    --case bf16,4096,8192,256,8192 --case bf16,16384,8192,256,8192 \
    --tuning-out "$table"
STRATA_HIPBLASLT_TUNING="$table" STRATA_HIPBLASLT_VERBOSE=1 \
    ./build-q4test/hip_gr_upmix_parity --bench --max-t 16384
```

For a first model-backed check using the saved GSQ recipe, run this from the worktree root. It selects the newly built engine and writes a fresh run directory.

```sh
(
  cd rx9060 || exit 1
  model="$HOME/Documents/Strata/models/qwen4-35b-a3b"
  export EXE="$PWD/../build-q4opt/strata" PROFILE="$model/expert-profile-trace.bin"
  export TRUNK="$model/trunk40-GSQ-IQ3_XXS.gguf" MTPDIR="$model/mtp-rt-gsq-native"
  export PACK="$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs" RESERVE=3900
  export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1
  export STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1
  name="upmix-check-$(date +%s)"
  STRATA_HC_UPMIX=1 STRATA_HC_UPMIX_CHECK=2 ./arm.sh "$name" kl \
      --pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48 --spec 3 --spec-min-p 0.25
  rg 'STRATA_HC_UPMIX_CHECK' "runs/$name/engine.log"
)
```

## Open questions

What errors do the stand-alone and model-backed checks report on gfx1200, including FP16 gate-rounding boundaries? Does the 256 × 16 tile beat the installed GEMM plus mix at each chunk size? Does that gain carry through to cold 28k and 112k prompts with acceptable first-token KL? No engine, test or tuner was executed for this report.
