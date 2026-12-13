# Brief: a faster hyper-connection (hc) read for decode on the RX 9060 XT (gfx1200)

Worktree: /home/yorunoken/Applications/AI/strata-rx9060 (branch rx9060-iq3s, uncommitted work: commit nothing, switch no
branch, touch no file outside the ones named here). Card: RX 9060 XT, gfx1200, 32 CUs, 16 GB GDDR6 (~320 GB/s peak).
Model geometry (q4_lite): N 2048, HC 4, LR 256, D = 8192, hc weights packed Q8_0 (34-byte blocks).

## Goal

Cut the time of the verifier's hc read (down kernel + up kernel, one pair per hc read, 2 reads per layer x 40 layers)
at T = 1..4 tokens a window, with outputs **bit for bit** equal to today's read. It is the largest kernel cost of a
decode window that is not already at its byte floor.

## What the engine runs today (rocprofv3, rx9060/runs/d-prof2, 2026-12-10, stories at 27k, launcher config)

- Down: `gr_down_q8_fast_kernel<3, 4, true>` 12.1 us, grid 9 x 8 blocks of 256 threads, 200 VGPRs (T 1 runs
  `<1, 1, true>`, grid 33 x 8). Up: `gr_up_q8_q32_kernel<3, 2>` 15.3 us, 64 blocks of 512 threads, 72 VGPRs.
- 71 pairs a window at T 3 (plus a few at other T): ~1.95 ms of a ~18.4 ms window. Plus one dependent launch gap each
  (~2.3 us measured between dependent kernels here).
- Byte floors: each matrix is ~2.23 MB (down 256 x 8192, up 8192 x 256, Q8_0), so ~7 us each at peak; the pair runs
  at ~163 GB/s, about half of peak. Up time is flat in T (15.27 / 14.15 / 15.18 us at T 1 / 2 / 3), so it is not
  arithmetic.
- Dispatch: `launch_q8_t` in engine/src/kernels/cuda/fused_gr.cu (~line 4098); HIP card defaults in
  engine/include/strata/core/gfx11_extra.hpp (STRATA_TSUM=1, STRATA_GR_Q8_PFS=1, STRATA_GR_Q32_G=2), so the down goes
  through `launch_down_fast_pfs<T>` and the up is `gr_up_q8_q32_kernel<T, 2>` (the `qfuse_hc_local` branch: the up
  block owns a whole q8_1 group of the next matmul's input).

## What was tried before (do not repeat)

- Codex's `STRATA_GR_V12=1` up kernel (report rx9060-hc-REPORT.md at the worktree root; kernel `gr_up_q8_v12_kernel`):
  all eight rows' weight loads issued before the fold, fewer bpermutes. Bitwise. Bench (build-q4test/gr_v12_bench,
  graph, cold weights) 1.26-1.33x at T 4-5, a **tie at T 1-3**, and no gain in the engine (windows are mostly T 1-3).
- STRATA_GR_DOWN_RPW 1 / 2 (more down blocks at T >= 2) and STRATA_GR_Q32_G 1 / 4 / 8: no gain in the engine.
- `STRATA_HC_PERSIST=1` (the read as one persistent kernel with grid barriers, ~line 5238, written for Flash-Next's
  80 blocks): another summation order (not bitwise); refused on gfx11 / gfx12 because its barrier timeout uses
  s_memrealtime; upstream measured it neutral to 1% slower on an R9700 (gfx1201, #2226). Its comments also say that
  prefetching the up weights (registers or a touch into L2 / Infinity Cache) gave nothing on gfx1030.

## Steps

1. **Measure first, on this card, where the 2x goes.** Using gr_v12_bench's harness (engine/src/kernels/gr_v12_bench.cpp:
   graph-captured, 8 weight copies so the Infinity Cache does not hold them; build-q4test target `gr_v12_bench`) or a
   new bench beside it, time per T = 1..4: (a) today's down and up kernels; (b) a load-only kernel streaming the same
   2.23 MB with the same grid and access pattern (the achievable floor for that shape); (c) the up without its
   epilogue / q8_1 tail, and with its partials prologue only, or any other split that shows which phase is the
   critical path (s_memtime stamps per phase are fine). Put the table in the report before writing a new kernel.
2. **Then build the best bitwise variant the numbers point to.** Candidates (your call, from step 1):
   - the up's critical path (prologue from the 8 chunk partials, the four ordered FMAs with the reciprocal RMS,
     the dot, the in-place R update, the q8_1 tail) shortened without changing any per-value arithmetic;
   - the down at T 2-4 with its weight bytes in flight earlier or across more waves, the same per-row sums;
   - down + up in ONE launch that keeps today's per-row arithmetic exactly (down rows spread over all blocks, a grid
     barrier, the up phase with its weights loaded before the barrier). gfx12 has no s_memrealtime, but HIP's
     `wall_clock64()` (s_sendmsg_rtn realtime on gfx11+) can time a barrier; check at start-up that all blocks are
     resident (occupancy API plus a short timed check like fused_gr_persist_init) and fall back to the two kernels.
3. Opt-in switch **STRATA_GR_V13=1** (default off: with it unset the engine must run exactly today's kernels). Only on
   gfx12 with this geometry; anything else keeps today's read. A start-up self-check comparing the new read with today's
   on synthetic data (like fused_gr_check / v12_ok) that turns the switch off on a mismatch is welcome.
4. **Bitwise proof**: the bench compares outputs (R, the q8_1 image, partial scratch if exposed) of old and new for
   T = 1..8 with random inputs, several seeds, and prints PASS / FAIL counts. Every T must be bit-identical.
5. Bump the fork revision in engine/src/program/generate.cpp: `kForkRev = "rx9060.7"` -> `"rx9060.8"`.
6. Build the engine: `nice -n 19 cmake --build build-q4opt --target strata -- -j3` (~8 min), then
   `cp build-q4opt/strata build-q4opt/strata.hc13`. Never overwrite build-q4opt/strata.grow (the user's live binary).

## Rules

- **GPU etiquette (the user games on this card; a test once crashed their game):** before any GPU run, check that no
  game runs: `pgrep -f -i '[n]et.minecraft|[m]inecraft/|[o]rg.prismlauncher.EntryPoint|[s]team_app|[s]teamapps/common|[S]teamLaunch|[D]yingLight'`
  must print nothing (the brackets stop the pattern matching your own shell). Then wait while
  rx9060/runs/BENCH.lock exists, create it, run, and remove it when done (trap on exit). Only short bench runs: never
  start the engine or a server; Claude runs the engine A/B afterwards.
- Do not edit engine/src/kernels/cuda/qsa_decode_attn.cu, engine/src/kernels/qsa_merge_daily_parity.cpp, the rx9060/
  scripts or NOTES.md (another agent works there). If a build breaks in a file you did not touch, stop and report.
- Keep the change small and in the existing style; comment the new kernels the way fused_gr.cu does (what, why,
  measured numbers on this card). No dead code. HIP gfx1200 build only (no CUDA build here).
- If no variant beats today's read by at least ~5% of the pair's time at T 1-3 in the bench, say so and stop: a
  negative result with the step-1 table is a useful outcome.

## Report

Write rx9060-hc13-REPORT.md at the worktree root: the step-1 table (per T, us, GB/s), what you built and why, VGPRs /
LDS / occupancy per kernel, the bitwise check output, bench numbers old vs new per T = 1..8 (cold, graph), the exact
build commands, the binary name, and anything left open.
