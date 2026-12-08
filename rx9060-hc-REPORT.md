# RX 9060 XT hyper-connection read

`STRATA_GR_V12=1` enables a candidate replacement for the **up** kernel of the packed Q8_0 read. The down kernel and the two-launch graph topology stay the same. The switch defaults off. This is a compile-only result. Speed and bitwise parity on the card still need the benchmark below.

## What the trace measures

The two kernel names identify the weight format. In `gr_read_group`, `hc_q8` supplies `q8_down` and `q8_up`. Their presence sends the call to `launch_q8` before the separate-scale and BF16 paths. Each 32-weight block in these kernels occupies 34 bytes, including a two-byte FP16 scale. A matrix therefore occupies 2,228,224 bytes (2.125 MiB). There is also a separate representation with FP32 scales in this file.

The table uses mean kernel durations and allocated VGPRs from the saved RX 9060 XT trace. The down grid lists the number of blocks in X and Y. Every up launch uses 64 blocks of 512 threads. All ten traced kernels have zero scratch. [Kernel statistics](rx9060/runs/s-rocprof/prof/153407_kernel_stats.csv) · [Launch records](rx9060/runs/s-rocprof/prof/153407_kernel_trace.csv)

| T | Down rows/wave | Down grid, 256 threads/block | Down / up µs | Down / up VGPRs | Effective down / up GB/s¹ |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 33 × 8 | 11.14 / 15.27 | 72 / 56 | 200 / 146 |
| 2 | 4 | 9 × 8 | 11.87 / 14.15 | 168 / 64 | 188 / 157 |
| 3 | 4 | 9 × 8 | 12.29 / 15.18 | 200 / 72 | 181 / 147 |
| 4 | 4 | 9 × 8 | 14.24 / 24.05 | 224 / 80 | 156 / 93 |
| 5 | 4 | 9 × 8 | 15.76 / 26.48 | 256 / 88 | 141 / 84 |

¹ One packed projection divided by elapsed time. This excludes the injection matrix, activations, outputs and scratch traffic. The trace has no DRAM byte counter. The saved T=1 dispatch uses RPW=1. Forcing RPW=4 gives 9 × 8 there too. At the supplied 320 GB/s peak, each projection alone takes 6.96 µs, or 1.11 ms for both projections across 80 reads. For T=1..3 the trace spends 2.08–2.20 ms in those kernels, before graph gaps.

**Down.** Each Y block covers 1,024 consecutive inputs, two chunks per stream. Eight waves share the staged residual times norm weight. Each wave accumulates four adjacent values per lane per step, eight steps per row, across all T tokens. One extra X block per chunk handles injection. The square sum is computed alongside staging and written by the first X block. For T=2..5 there are only 64 main blocks and eight injection blocks. The grid supplies 576 waves or 9 per SIMD on average at launch, against 16 hardware slots. The injection blocks finish earlier. At T=5 each thread uses 256 allocated VGPRs and each block uses 20,992 allocated LDS bytes. The T=1 grid already supplies 2,112 waves. Increasing the grid elsewhere by shortening RPW repeats staging and barriers for fewer rows per block, consistent with the previous RPW results. [Agent limits](rx9060/runs/s-rocprof/prof/153407_agent_info.csv) · [Previous experiments](rx9060/NOTES.md)

**Up.** Each block owns 32 columns across four streams. Its 16 waves process eight rows apiece in groups of two. The entire grid supplies 1,024 waves, exactly one chip-wide set of wave slots at theoretical full occupancy (64 SIMDs × 16). There is little new work to schedule as blocks retire. Every block folds the same eight down partials for each low-rank row and computes SiLU. The old kernel then issues weight loads in groups, evaluates the residual epilogue with only T active lanes per wave, and reads back each mixed value for Q8_1. With more tokens it executes more dependent dot reductions for the same weight bytes. Achieved occupancy, cache hit rate and memory-stall cycles were not recorded. The instruction mix and limited grid plausibly explain part of the shortfall.

## Change and expected effect

The candidate issues all eight rows' packed weight loads before folding the partials. The dot product uses the existing RDNA DPP/permlane butterfly. Once the dot products are in LDS, one wave per token updates 32 adjacent residual columns, sums the streams and quantizes the mixed value it already holds in a register. This removes the last workgroup barrier and global mixed reload. Earlier weight issue, fewer cross-lane waits and coalesced epilogue accesses are the intended gains. Register pressure increases slightly.

The following counts come from the compiled gfx1200 code object. Loads and permutations are static instruction counts per kernel body. VGPRs here are compiler counts before hardware allocation granularity.

| T | Global load instructions, old / V12 | `ds_bpermute_b32`, old / V12 | VGPRs, old / V12 | LDS bytes, both |
|---:|---:|---:|---:|---:|
| 1 | 114 / 57 | 50 / 5 | 52 / 55 | 1,552 |
| 2 | 121 / 74 | 90 / 5 | 60 / 66 | 3,104 |
| 3 | 121 / 74 | 130 / 5 | 70 / 71 | 4,656 |
| 4 | 121 / 74 | 170 / 5 | 75 / 79 | 6,208 |
| 5 | 121 / 74 | 210 / 5 | 82 / 87 | 7,760 |

For T=2..5, the grid alone caps average down occupancy at 56.25% of the 1,024 wave slots, even assuming all blocks are simultaneously resident. For T=1 down and all up launches, the grid alone permits 100%. Workgroup residency, VGPR allocation and barriers can reduce the useful occupancy further.

All five V12 kernels compile wave32 with zero private segment and zero spills. The five remaining bpermutes implement the Q8_1 maximum. The weight fetches precede the first barrier in the generated T=3 code. The original down and up disassemblies for all five traced specializations match the pre-change object instruction for instruction.

A working estimate for T=1..3 is **1–3 µs per up launch**, or 80–240 µs across 80 eligible reads (0.5–1.4% of a 17.5 ms window). This is a hypothesis to test. The absolute up-only headroom to the weight floor is about 7–8 µs at these widths. Saved instructions do not translate linearly into time. The grid size, dependent launch gap and repeated partial folds remain. T=4..5 have more reduction work to save, but also higher register use. A slowdown is possible.

## Bitwise contract and dispatch

Down runs the same compiled kernel. Up folds each stream's two chunk partials in order, applies four ordered FP32 FMAs with the same reciprocal RMS, then uses the same division and SiLU. Each dot lane still dequantizes the same signed codes with the same half scale, takes four ordered FP32 FMAs at offsets `4*lane` and `128+4*lane`, and reads the result for token k from lane k. DPP/permlane implements the same XOR partners in order 16, 8, 4, 2, 1.

The in-place residual update uses the same explicit FMA. Every column has one writer, and the down launch completes before up writes R. Contraction is disabled in the stream fold to preserve the original gated product's FP32 rounding before addition. The mix sums streams 0 through 3. The Q8_1 tail uses that same FP32 mix, XOR trees for maximum and sum, and the existing scale, quantization and half-packing functions.

`fused_gr_check` runs an additional check once on a requested gfx1200 with the 2048/4/256 shape. It feeds identical synthetic down partials and packed up weights to Q32 G=2 and V12 for T=1..5 with the pending write off and on. It compares every live byte of R, reciprocal RMS, injection, mixed and the Q8_1 image. The low-rank activation is local to the block in both kernels. A mismatch or failed HIP check leaves V12 disabled. Dispatch also requires packed Q8_0 weights, a local Q8_1 tail and G=2. The existing engine gfx12 defaults select G=2. The BF16 check controlled by `STRATA_HC_SPLIT` is independent of these packed Q8_0 kernels.

## Build and run

Run these commands from the worktree root.

```sh
nice -n 19 cmake --build build-q4opt --target strata -- -j3
nice -n 19 cmake --build build-q4test --target gr_v12_bench -- -j3
./build-q4test/gr_v12_bench
```

The standalone program selects the traced down and Q32 settings, accepts the existing RPW override, and needs no model. It captures the original two-launch dispatch before the per-card check and the candidate afterward. It verifies the captured kernel names and exits nonzero on fallback, HIP errors or differing bytes. Parity replays use eight distinct weight pairs and independent in-place residuals, both pending-write settings, and compare the outputs of every pair. The down/up matrices alone total 34 MiB, plus separate injection and norm weights. Rotation exceeds the 32 MiB MALL capacity but does not guarantee a miss on every line.

For each T the program prints median times over nine alternating-order rounds with the pending write enabled. Down and up are reported separately in µs per launch, using HIP launch-associated timing events on the captured kernel arguments. The graph column times the intact eight-read chain over 16 replays per round and divides by the number of reads. It includes dependent gaps. Use that column to judge the read as a whole. To try V12 in the engine, prefix the usual decode command with `STRATA_GR_V12=1` and look for the startup Q32 bitwise-check verdict.

## Files and verification

- [fused_gr.cu](engine/src/kernels/cuda/fused_gr.cu) adds the gfx1200 up kernel, opt-in dispatch and startup check.
- [gr_v12_bench.cpp](engine/src/kernels/gr_v12_bench.cpp) and [the test target](engine/cmake/strata_gpu_engine.cmake) provide the rotating-weight comparison.
- The engine and microbench were compiled for gfx1200 with the q4_lite geometry. No GPU program was run. On-card parity, launch timings and decode speed remain unverified.
