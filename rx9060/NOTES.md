# Strata fork for Qwen4-35B-A3B UD-IQ3_S on the RX 9060 XT (gfx1200, 16 GB) + Ryzen 5 9600X (30 GB)

Goal (user, 2026-12-06): 256k context, 100 t/s decode, prefill above 2000 t/s. The user asked to build our own Strata
fork tuned for this one GGUF and this card. The llama.cpp Vulkan fork (`~/Applications/AI/llama.cpp`, run-qwen4.sh) is
the bar: 256k q4_0 K/V, cold prefill 4k/16k/30k 1969/1826/1665, decode ~65/58/63 (n-gram drafts), 40-47 after deep fills.

## Resume here (2026-12-06 evening)

**Real-use check (2026-12-08 ~17:00):** section "Real-use check 2026-12-08" below. Biggest finding: a chat past ~150k
tokens loses its parked state whenever a side request comes between two turns (an over-budget snapshot is dropped, never
written to the SSD tier), then re-reads 170-235k tokens in 61-95 s. **Fixed the same evening** ("Fixes 2026-12-08"
below): the launcher runs build-q4opt/strata.spill with STRATA_PARK_OVERSIZE_SPILL=1; pi's memory reviews go to GPT.
**Evening 2026-12-08:** quality audit against stock v0.2.29 and llama.cpp, and the v0.2.29 update: section "Quality
audit and v0.2.29" below. Launcher now on build-q4opt/strata.fix (three upstream fixes); stock v0.2.29 is ~1.3-1.5x slower.
Then "Upstream's RDNA23 defaults on our card": batch 83's stock arm used our flags (not upstream's defaults); upstream's
seven AMD env defaults screened (84) and confirmed (85): two losses, none faster. Nothing more to take from v0.2.29.

**Latest (2026-12-07 noon, batches 44-70 in "Day 2026-12-07"):** the launcher runs build-q4opt/strata.topk (batch 70:
strata.iqd + Codex's W11_V2 expert kernel and multi-workgroup decode top-k, both on and bitwise) with, on
top of the night's set, STRATA_PF_FUSED_IQD=1 (fused int8 prompt experts), STRATA_IO_PREFETCH=0, STRATA_SELECT_ALT_MIN_TOKENS=0
(matrix-core block scorer at every prompt length), STRATA_QSA_ROWS=1 (decode scorer without shuffles) and a hipBLASLt
table calibrated on this card (STRATA_HIPBLASLT_TUNING=rx9060/gfx1200-hipblaslt-100401.txt, batch 66: prompts -3..-28%). Opt-ins
documented in the launcher, not on: STRATA_PA_FAST=1 (FP16 prompt attention, ~2.3% of a prompt, ~1000x the default's
attention error) and --lookup-chain 6 (+13% on whole-file rewrites, -1% prose). Dead ends today: prompt chunk size,
PF_GEMM, expert occupancy knobs, ATTN_PRE75 (not bit-exact here, nondeterministic), ATTN_V3, SCORES_HALVE, MLP fusion
(needs TSUM off), commit/draft overlap, smaller draft vocab. Codex queue (scratchpad briefs, each waits for
runs/BENCH.lock): int8 dense prompt GEMMs (strata.di8: done, a loss, batch 68), faster fused experts and multi-workgroup decode
top-k (done, both in the launcher, batches 69-70).

**Latest (23:30):** the launcher runs build-q4opt/strata.rows with STRATA_RHP_FUSE, STRATA_ROWS_COMBINE,
STRATA_LDS_DOWN_IQ2 and STRATA_FUSE_CONVAB on (batch 39 below: ~+3% decode at 25-28k), and pictures are on by default
(VISION=1 in the launcher; the user noticed qwen4 served no vision; VISION=0 turns it off). Before that (21:40): strata.r22 +
--mtp-window 8192 + STRATA_VERIFY_QDEDUP=1. Next kernel items: "Later" in the kernel plan below.
**Model (user, ~23:50):** `qwen4` now runs SC117's abliterated GSQ-RCO IQ3_XXS by default (trunk40-GSQABL-IQ3_XXS.gguf
+ packs/qwen4-35b-a3b-gsqabl-iq3_xxs, same MTP files); ISTA=1 runs ISTA's original. Checked through the launcher's
defaults (ab-default): smoke, the three refuse prompts answered, both pictures OK. Tests: section "SC117 abliterated".
serve.sh now puts --vision in the args itself when VISION=1: the control server added it anyway, printing "the config
has a vision section but no --vision" five times a start (server.py engine_args, before qwen4_kind.extra_args sees
the list, so the engine's arguments are the same). Dry run with a stub server: args end with --vision, none for VISION=0.

**Codex cache (2026-12-07 ~00:30):** new ChatGPT desktop chats now reuse the whole shared prompt (STRATA_CACHE_ROOT_SYSTEM
+ STRATA_HOIST_CHAT_DIR, binary strata.root); measured: a new chat read 2,121 tokens instead of ~18.6k. Section "ChatGPT
desktop (Codex) as a client". User's first real run (00:42 start): the 2nd new chat reused 23,721 of 25,836, read 2,115
in 2.8 s, 4.1 s total. The cold 1st request took 25.9 s: printed driver pause 20,763 ms during it (real ~10.4 s, the
iGPU double count) and 24.8 GB read from storage (49,350 major faults, page cache cold after the restart).

**Real use on the 21:32 launcher server (engine.log from line 456, 185 requests, 17k -> 103k depth, read 2026-12-06 ~22:45):**
decode medians by depth (replies of 50+ tokens) 108/104/104/93/96/104/106/103/93/75/72 t/s for 16-24k ... 96-104k; replies
with no driver pause 94-116 throughout. Prefill on 4k+ reads 1777-2331 t/s up to 72k. Session totals: 109,133 tokens in
1204 s of decode (90.6 t/s overall); driver pauses during requests 184 s (real, = printed / 2) plus 100 s between
requests; decode waited 51.5 s on NVMe for expert pages; the OS read 207 GB from the SSD for expert reads (~1.1 GB a
request); the conversation cache held 3.2-3.4 GB parked in RAM (auto-sized). Pauses grow with the session: 13-21 s a
request at 93-101k. **The biggest real-use loss is memory, not kernels:** pauses + NVMe waits are up to ~20% of decode
time (overall ~110 t/s without them, upper bound: some pauses fall in prefill) vs ~5% for the whole kernel plan.
Untested levers: cap --conversation-cache-mib (default -1 = sized from free RAM; generate.cpp:1110) so the page cache
keeps the GGUF's expert pages; THP enabled=madvise or defrag=never (system setting, needs the user's OK; currently
enabled=always, defrag=defer+madvise, swappiness 150, zram 7 GB used); arena experts at 128k. Batches 29-30 found no
pause fix but ran short 27k requests on a quiet desktop; the test needs a long replayed session to ~100k.

**Kernel plan, night 2026-12-06 (user chose "kernel plan first" over the memory A/B):** three new opt-in switches, all
uncommitted, each proven bitwise by `build-q4test/verify_fuse_parity` (new: engine/src/kernels/verify_fuse_parity.cpp,
in the cmake test list) or native_expert_parity:
- STRATA_RHP_FUSE=1: route_topk_logits<256,8> + resident_hits_plan + doorbell_publish_res in one launch
  (route_hits_publish_256x8 in verify_kernels.cu; the three kernels' bodies moved to kernels/cuda/route_hits_publish.cuh
  so old and fused paths run the same code). Needs dev_hits, no tail renorm / route stats / doorbell store. Parity 192/192.
  Binary build-q4opt/strata.rhp. Batch 37 (story, GPU ms a window): base 14.06 / 13.90, rhp 13.97 / 15.41 (void: a 5.2 s
  driver pause, 720k pages migrated in that arm): inside the noise, ~-0.1 at best. rocprof (runs/g-rhpprof, smoke): the
  fused kernel runs (2440 launches, no resident_hits_plan / doorbell_publish_res), 7.5 us median (p90 15: the row copy
  on a miss), gaps ~3.3 us under the tracer; the three it replaces were ~4 + 2 + 6 us plus two gaps.
- STRATA_ROWS_COMBINE=1: combine_k10_vec4_hits<GATED, MAPPED> waits for the CPU pool's flag and reads the miss rows from
  the mapped m_ymiss_ itself, so copy_rows_from_mapped_after's launch goes (native_moe_combine_multi_hits_mapped).
  verify_fuse_parity: 48/48 identical (gated and not, 0 / 60 / 100% hits).
- STRATA_LDS_DOWN_IQ2=1: the six IQ2 down layers (1 d16, 2 d17, 3/12/28/35 d22 on GSQ too) on native_down_lds_kernel.
  native_expert_parity on the real GSQ layers 1 2 3 12 (needs Q4KQ_PARITY_EMBD=2048 Q4KQ_PARITY_FF=512, else it checks
  Flash-Next's 2560/640 and reports "expert geometry is not whole blocks"): 0 failures, decode-once vs per-entry bitwise
  equal; rocprofv3 confirms native_down_lds_kernel<22, 256> ran.
- rx9060/kwin.py: median window time (commit to commit) from a rocprof trace, which a driver pause cannot skew.
- Batch 38 (screen, one round, each arm adds one switch; GPU ms a window): base 14.01, +RHP_FUSE 13.80, +ROWS_COMBINE
  13.68, +LDS_DOWN_IQ2 13.90 (its follow-up overlapped the user starting qwen4 at 23:08:22: 2.1 s pause, 1.5M pages
  migrated; void), +FUSE_CONVAB 13.47, base again 13.81. The exact stack: ~-0.44 ms a window vs the base mean (~2.5%).
  GR_RDNA (and GR_FUSED on it): passed its start check (max diff 9.5e-7), then a GPU memory fault at address 0 in
  rdna_gr_up<3, false, false> on the first decode: likely it reads the bf16 hc weights that STRATA_HC_Q8 drops. Dead end
  with HC_Q8 on.
- rocprof smoke trace (rhp build): 1120 kernels a window; per window native_mmvq_multi 208 x 17.6 us, gr_down_q8_fast 80
  x 12.1 + gr_up_q8_q32 80 x 15.0 (2.2 ms), native_gu_fused 42 x 51, native_down_lds 36 x 33, the six IQ2 downs on
  native_down_multi 6 x 60 us (before LDS_DOWN_IQ2), copy_rows_from_mapped 40 x 4.7 (before ROWS_COMBINE).
- Batch 39 (confirmation, A B A B, story suite at 25-28k, batch39.sh): the stack (strata.rows + the four switches) vs the
  r22 launcher config. GPU ms a window base 13.65 / 13.72 -> stack 13.21 / 13.28 (-0.44, -3.2%); t/s 93.5 / 92.7 ->
  96.5 / 95.7; host and draft ms unchanged, accepted tokens a window 1.68-1.69 all arms. Put in the launcher at once.
  STRATA_FUSE_CONVAB is exact by construction (each block runs its own kernel's body) but has no parity test here.
  LDS_DOWN_IQ2 was never measured alone (its batch 38 arm was void); it rides in the stack.
- Vision on by default (user, 23:15: "the engine wasn't serving vision"): serve.sh only adds the picture reader for
  VISION=1 and the launcher never set it. Now run-qwen4-strata.sh exports VISION=${VISION:-1}. New launch-check.sh starts
  the launcher itself on port 8098 with its own state folder (VRAM guard 400 MiB free: the launcher keeps ~800 free by
  design, so run.sh's 1024 trips on a normal start). Through the launcher with strata.rows + the four switches (l-vis3,
  l-vis4): smoke OK, the newspaper picture OK, the Android Studio screenshot "CLion" (the known GSQ miss), 309-332 image
  prompt tokens at 260-410 t/s; decode suite 100-133 t/s (one prose request 51 t/s behind a 3.0 s driver pause).
  strata-vision holds 967 MiB RSS (CPU, 6 threads, loads in 0.3 s); min MemAvailable 9.2-10.0 GiB vs ~11.7 in the
  text-only batch 39 arms (different suites, not a clean A/B).
- Existing switches never tried here, queued in batch 38: STRATA_FUSE_CONVAB=1 (143-amdk, exact: conv + a/b in one
  launch), STRATA_GR_RDNA=1 (split-K hc read, gfx11/gfx12, NOT bitwise: checked at start against the plain read with a
  tolerance) and STRATA_GR_FUSED=1 (its down + up in one grid-barrier launch = the "hc reads" item of the plan).
  Binary build-q4opt/strata.rows has all three new switches. Batch 38 stacks them one per arm.

**Real use 2026-12-06 20:03 (user: "you said 100 t/s, not really"):** the user's chat client sends ~27.7k tokens with
the first message, so every chat decodes at 28k+ depth. Their 3407-token story (thinking on): 78.0 t/s, of which the
driver paused the GPU ~5.1 s (one stall, tokens 891 -> 894) and the decode waited 0.86 s on NVMe for expert pages the page
cache dropped; without both ~90 t/s, acceptance 51%. Next reply 85.1 (88 without its pause). A short-context story via the
API (42-token prompt, thinking on): 2982 tokens at 95.2 t/s, acceptance 43-52%. So the bench's "~102 mean" was code
(~114) lifting prose (~95); stories at 28k are ~88-90 plus stalls.
- The engine's "paused the GPU for N ms" line double-counts here: the process also opened the 9600X's iGPU, and
  gpu_pause_time.hpp SUMS stats_*/evicted_ms over GPUs while each eviction lands on both (12655 vs 12794 ms, deltas equal
  to the ms). Real pause = half the printed figure. Fix candidate: max, not sum.
- Cause of the pauses (0.5 s vmstat/evicted_ms sampling over one request): both evictions landed exactly on page-migration
  bursts (+472 pages -> +36 ms; +13,760 pages with 22 direct compaction stalls -> +263 ms); swap-out alone (+350 pages)
  gave none. RAM is tight: zram swap 8.3 GB used, swappiness 150, THP always + defrag defer+madvise, compaction_proactiveness
  0 already, engine VmSwap 330 MB. Untested fixes: GPU_PINNED_MIN_XFER_SIZE=1000000 (Strata's XFER fix, on by default
  only for iGPUs: pageable swap copies from the mmapped GGUF stop becoming userptrs the kernel can migrate), hiding the
  iGPU from ROCr (one GPU to evict/restore), THP defrag never (system setting: user's OK). Needs qwen4 stopped for an A/B.
- Batches 29-30 (sbench.py suite `story`: 27k-token system prompt + 3000-token story with thinking on + a 2500-token
  follow-up on the cached prefix; records the REAL pause = max over the process's stats_*/evicted_ms, and vmstat
  migration deltas; run.sh's VRAM guard is now VRAM_GUARD_MIB, 512 here: the 27k prompt peaks at ~0.9 GiB free, as qwen4
  runs, and batch 29's 1024 tripped every arm). Two rounds, story | follow-up t/s (real paused ms):
  base 86.8 (1206) | 90.7 (911), 90.9 (251) | 89.6 (285); GPU_PINNED_MIN_XFER_SIZE=1000000 90.6 (628) | 90.5 (712),
  92.1 (194) | 90.2 (246); RESERVE +1024 (7017 slots) 88.6 (556) | 88.6 (641), 89.9 (315) | 90.5 (16);
  ROCR_VISIBLE_DEVICES=<9060 XT> 93.1 (323) | 91.3 (75), 90.5 (322) | 90.5 (334). No arm wins: pauses fall in every arm
  from round 1 to 2 (system settling) and track nothing per arm; migrated pages per request (4.5k-330k) barely track
  them. ROCR_VISIBLE_DEVICES does not stop KFD binding the iGPU (still 2 stats dirs). The user's 5 s stall did not
  come back over the API (no browser rendering, quieter desktop): 0.02-1.2 s a 30 s request here. **Stories at 25k depth
  run 87-93 t/s on this build (acceptance ~47%), ~90 without pauses; short context 95.** Dead ends for the pauses:
  XFER, +1 GiB headroom, ROCR_VISIBLE_DEVICES. Left: the double count in gpu_pause_time.hpp (max, not sum).
- Batch 41 (2026-12-07 ~01:00, batch41.sh, user OK): THP defrag `never` vs the system's defer+madvise (CachyOS
  cachyos-settings /usr/lib/tmpfiles.d/thp.conf), order A B B A, each arm a cold start (model files dropped from the
  page cache by posix_fadvise, as after a restart), suites codexnew + story, strata.root through the launcher. Real GPU
  pause summed over the 5 requests (max over the process's GPUs), pages migrated, direct compaction stalls:
  defer+madvise 3,538 ms / 654k / 56; never 828 ms / 81k / 3; never 87 ms / 21k / 0; defer+madvise 2,368 ms / 369k / 101.
  Worst single request: 2,156 ms (base story) vs 371 ms. Cold 22.4k first read 16.1 / 15.2 / 14.8 / 16.0 s wall; decode
  ~92-96 t/s in every arm. The pauses track direct compaction (THP faults), which `never` stops; the second base arm
  rules out the system settling. Not reproduced: the user's ~10 s real pause (00:42), so how much of that it removes
  is unmeasured. Setting restored to defer+madvise after the batch. Persistent form: /etc/tmpfiles.d/thp.conf (same
  name overrides cachyos-settings') with `w /sys/kernel/mm/transparent_hugepage/defrag - - - - never`.
  Applied by the user 2026-12-07: `never` live now, /etc/tmpfiles.d/thp.conf written (systemd-tmpfiles
  --cat-config lists only it for that path). Batches before 41 ran with defer+madvise: their pauses are higher.

**Decode at the user's depth (2026-12-06 ~20:30, batches 31-33):**
- Window split, story suite, 25-28k depth (r-timing, winsum.py): 1.755 tokens/window, 19.26 ms/window = GPU-reach wait
  14.10 + per-layer host 0.87 + draft 2.41 (91.1 t/s). Short context (decode suite): GPU 12.4-12.8, draft 1.8.
- GPU stages at depth (r-stages, VERIFY_PROFILE, inflated ~37% by stamps): VRAM hits 3.44, hc reads 3.14, shared+quant
  2.14 (~50 us a layer for ~3.2 MB of Q8_0: ~65 GB/s), head 1.55 (floor 1.24), QSA scores+topk 0.77 + attention 0.98.
- rocprofv3 trace at 27k (runs/s-prof27k, scratchpad ktail.py / kseq.py): verify = 1137 kernels a window at ~2.3 us
  dependent gap each (~2.6 ms of gaps); QSA layer at 25k = attn_chunk 95 + scores 27 + topk 42 + resolve/copy/merge
  18 us. copy_rows_from_mapped: median 4 us a layer but p99 ~0.9 ms (a CPU miss), 1.8 ms a window under the tracer.
  **The MTP draft layer's attention is dense over --mtp-window (default 32768) cells: attn_chunk 358 us a draft step
  at 25k, ~0.75 ms a window**; it grows with depth up to the 32k window (explains part of 75-82 t/s after 112k).
  Draft tokens are verified exactly, so a smaller --mtp-window can only move acceptance: batch 33 tests 4096 / 8192.
- Batch 33 (story suite, two rounds, winsum.py t/s | tokens/window | draft ms): base 86.6 / 88.2 | 1.698 / 1.692 | 2.56 /
  2.41; --mtp-window 4096 90.6 / 92.7 | 1.673 / 1.685 | 2.05 / 1.83; --mtp-window 8192 90.8 / 91.3 | 1.671 / 1.666 |
  1.93 / 1.92; STRATA_VERIFY_QDEDUP=1 90.5 / 89.5 | 1.703 / 1.685 | 2.45 / 2.44 (GPU 13.97 / 13.91 vs base 14.46 /
  14.20). Every candidate beat both base arms. Picked 8192 (ties 4096, keeps more context for code that repeats far
  text). Batch 34 confirms 8192 + QDEDUP together with the decode suite and kldec.
- **Launcher now passes --mtp-window 8192** (MTP_WINDOW=N overrides). User's standing rule (2026-12-06): every verified
  speed win goes into run-qwen4-strata.sh right away, so an interrupted session leaves the fastest default.
  QDEDUP joins it only if batch 34's kldec matches the base-to-base floor.
- Batch 34 (A B A B; combo = --mtp-window 8192 + QDEDUP): story t/s base 93.7 / 93.7 (18.83 / 18.65 ms, draft 2.26 / 2.24,
  GPU 13.75 / 13.77) vs combo 97.5 / 96.1 (17.97 / 17.97 ms, draft 1.86 / 1.87, GPU 13.46 / 13.57), tokens/window
  1.765 / 1.747 vs 1.752 / 1.726. Short-context decode suite mean 107.0 / 109.9 vs 109.1 / 110.1 (no change). kldec:
  base-to-base floor 0.0071 (1/12 same text), combo vs base 0.0135 / 0.0136, combo-to-combo 0.0137: the combo varies
  more run to run rather than drifting from base; batch 35 checks each switch alone.
- Batch 35 (kldec only, base / QDEDUP / --mtp-window 8192, twice): same-switch floors base 0.0077, QDEDUP 0.0141, w8k
  0.00071 (9/12 same text); cross base1-qd1 0.0022 (7/12 same), base2-qd2 0.0093, base-w8k 0.0090 / 0.0091. Run-to-run
  greedy divergence on this config spans 0.0007-0.014 (CPU vs GPU expert rounding depends on the cache state), and every
  cross pair sits inside it: kldec cannot separate these switches from noise; neither shows a systematic shift.
  **Launcher now also sets STRATA_VERIFY_QDEDUP=1.** Smoke through the launcher (port 8099, scratch STATE): ready,
  coherent reply, 100.5 t/s on a 33-token prompt, cmd has --mtp-window 8192.
- Batch 36 (base = new launcher config): HIP_FORCE_DEV_KERNARG=1 GPU 13.74 / 13.89 ms a window vs base 13.58 / 13.69,
  t/s 95.8 / 92.6 vs 94.7 / 94.7: rejected (dead end). Note the same config read 94.7 here and 96.1-97.5 in batch 34:
  compare arms only within a batch.
- STATUS (2026-12-06 ~21:30): stories at 25-28k ~95-97 t/s in the bench (18.0 ms windows, 1.71-1.75 tokens a window:
  GPU 13.6, draft 1.9, host 0.4-0.7); short prompts ~109. Config levers are nearly spent. The rest is kernel work,
  ranked by estimated gain per window: (1) launch gaps: ~1140 dependent kernels x ~2.3 us = ~2.6 ms; fusing the tiny
  norm/quantize/gate/broadcast/route/plan kernels could save 0.5-1 ms (bitwise tests per fusion); (2) shared expert
  ~25 us a layer vs ~10 floor: 0.4-0.6 ms; (3) hc reads ~2.0 ms vs ~1.1 floor (V12 up kernel tied at T=1-3; the down
  kernel is untouched); (4) the six IQ2-down layers on native_down_multi (51-59 us vs ~31 on the LDS kernel): ~0.15
  ms. The LM head (Q6_K, 1.3 ms) is at bandwidth. Also open: gpu_pause_time.hpp double count (max, not sum).
- KERNEL WORK PLAN (not started; the user stopped here 2026-12-06 ~21:40). Goal: ~1 ms off an 18 ms story window at
  25-28k = ~100 t/s there.
  Tools: trace = `EXE=$PWD/prof-wrap.sh REAL_EXE=../build-q4opt/strata.<tag> PROF_DIR=runs/<run>/prof` with the
  `storyprof` suite (batch32.sh; note its story request re-reads the prefix, so analyse only the decode tail);
  `ktail.py TRACE.csv TAIL_S [KEY]` ranks kernels (KEY gdn_step_commit_layers = once a window), `kseq.py TRACE.csv N
  FIRST COUNT` prints one window's sequence with gaps. Judge a GPU change by winsum.py's GPU ms a window (stable to
  ~0.05 ms) within one batch, A B A B. kldec cannot see rounding-level changes here (floor 0.0007-0.014): prove each
  fusion bitwise with a kernel test instead (patterns: build-q4test native_expert_parity, gr_v12_bench, rx9060 parity.sh).
  Build build-q4opt (~8 min, gfx1200, q4_lite, -DSTRATA_Q4_OPT=1), freeze as build-q4opt/strata.<tag>, point EXE at it;
  put a win in run-qwen4-strata.sh only after it beats controls.
  One GDN verify layer at T=3 (rocprof us, ~2.3 us dependent gap each, ~3.3 under the tracer): hc attn read gr_down_q8_fast
  12 + gr_up_q8_q32 14 | qkv mmvq IQ4_XS 36 | gdn_conv_l2 2 | gdn_ab 4 | z mmvq 18 | gdn_step_norm 12 | quantize 1.5 |
  out-proj mmvq Q5_K 20 | hc mlp read 12 + 14 | router aux 5 | route_topk_logits 4 | resident_hits_plan 2 | doorbell_publish
  6 | (quantize: gone with QDEDUP) | shared gate+up pair 9 | swiglu_quantize 1 | shared down 7 | experts gu_fused 31-48 |
  down 31-59 | copy_rows_from_mapped 4-7 (p99 ~0.9 ms: a CPU miss) | combine_k10_vec4_hits 3. QSA layer at 25k adds
  scores 27 + topk 42 + resolve/copy 11 + attn_chunk 95 + merge 6. The window opens with ~3 chains of 8 tiny kernels
  (conv_residual, history_advance, copy_from_mapped, weighted_rms_norm x2, gate, broadcast, weighted_rms_norm).
  Candidates, best first:
  1. Merge tiny chains: route_topk_logits + resident_hits_plan + doorbell_publish (3 -> 1, x40, ~0.2-0.3 ms; the notes'
     old "fuse route_topk into resident_hits_plan" item), copy_rows_from_mapped + combine (2 -> 1, x40, ~0.1 ms),
     gdn_conv_l2 + gdn_ab (x30, ~0.07 ms), the window-start chains (~0.1 ms). Caution: QFUSE (quantize written by its
     producer) gave no GPU gain in batches 2-10, while LFUSE gave -0.45 ms: measure each merge on its own.
  2. Shared expert: swiglu_quantize folded into the shared down kernel (it quantizes its own 512-wide input), so gate+up
     pair -> down is 2 launches; then the down at K=512 (16 Q8_0 blocks a row: half the lanes idle) with more rows a
     wave. ~25 us a layer now vs ~10 floor. SH_STREAM (a parallel branch) is a dead end: the cross-stream edge costs more.
  3. hc reads (~2.0 ms a window vs ~1.1 floor): gr_down_q8_fast is untouched (V12 only replaced the up kernel and tied
     at T=1-3); RPW / Q32_G knobs are dead ends. Fusing the down and up into one launch (the up waits on all down
     partials: needs a grid-wide step or a counter) would drop 80 launches a window.
  4. IQ2 downs (types 16/17/22, layers 1 2 3 12 28 35) run native_down_multi_kernel at 51-59 us; the LDS kernel does
     IQ3_S in ~31: add them to native_down_lds (~0.15 ms).
  Not worth it: the Q6_K LM head (1.3 ms, at bandwidth), HIP_FORCE_DEV_KERNARG, STRATA_SH_STREAM.
- Pitfall: `pgrep -f -- '--serve --pack'` from a Bash tool call matches the tool's own shell (its command line holds the
  pattern); use `pgrep -x strata.r22` (sbench.py's kfd_pause runs from python, where the pattern is not in its cmdline).

**Night 2026-12-06 update:** the launcher now runs build-q4opt/strata.r22 (frozen: Codex's gfx1200 gr_upmix port + the
upmix check comparing the 16-bit images) with --spec-min-p 0.25, STRATA_HCD_EXACT=1 and STRATA_HC_UPMIX=1 (each NAME=0
turns it off). Verified through `qwen4` on :8099 (upmix check lines, chat 112.8 t/s). Details and the KL-floor finding:
"Evening 2026-12-06", batches 20-28.
**Cleanup 2026-12-06 (user):** unsloth Qwen4 quants, their trunks/packs/MTP dirs and the EXL3 setup are in the trash; UD=1
is gone from the launcher, serve.sh defaults to GSQ. GSQ keeps the n-gram table ($M/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-
00002.gguf, also hardlinked as the GSQ GGUF's shard 2) and $M/mmproj-BF16.gguf. Old batch scripts that name UD files no
longer run as written.

`qwen4` (a ~/.local/bin link to `run-qwen4-strata.sh`, port 8080, the user's default since 2026-12-06) now runs GSQ-RCO IQ3_XXS on build-q4opt with every measured win (UD=1: the unsloth model on the
same settings). Decode ~102 t/s mean on short prompts (code ~114), 75-82 after a 112k prompt, 63 after 238k; prompts
equal to the old config (2350-2600 t/s at 112k). Verified through the launcher: smoke, decode, the newspaper picture.
Known loss: the Android Studio screenshot reads as "CLion" 3/3 on GSQ (unsloth: "Android Studio" 3/3).
Headroom: HEADROOM=N (default 800) is now the MiB left free after load: reserve = N + desktop VRAM at start. ROCm's
free figure ignores the desktop, so free after load = reserve - desktop + 0-280 MiB (8 runs); the old formula (2560 at a
1280 MiB desktop) left ~1280-1560 free, so 800 gives the expert cache ~500-700 MiB more (~450-600 slots). Prompts add
150-330 MiB at peak. User's HEADROOM=512 start (18:00): reserve 2536 (desktop 2024), 8215 slots / 9.06 GiB (+678 vs
the 17:54 start), ROCm free after load 2704 = total - engine (ROCm ignores the desktop), real free 1689: the desktop
dropped to ~1015 MiB during the load (also ~1.2 GB in the 17:54 start), GTT 1.4 GB after. So free after load =
HEADROOM + ~170 + what the desktop gave up; that part comes back as apps redraw. Decode not measured on it yet. The user's server log (17:54 start): prompts borrow 4.74 GiB
of cache slots, K/V streaming hits VRAM 99.5-99.8% (more --kv-resident would buy little).
User's 18:00 server, first real use: cold 17.6k prompt 2037 t/s, 27.6k 2285 t/s (engine.log). "Decode slows down over a
reply" is the progress line's running average (generated / time since the first token): per second, thinking ran
~96-105 t/s and the answer 64-90 (~80), a step at the thinking/answer switch, not a slide. Window time is flat (~18 ms;
20 on the short reply); the answer drafts less and lands less: 1955-token reply 679/955 accepted (71%), 0.75 drafts and
1.53 tokens a window, vs 26/32 (81%), 1.33 and 2.08 on a 50-token one. So it is content (--spec-min-p 0.5 skips unsure
drafts), not depth (17.6k -> 19.6k is nothing). Driver pauses ("Linux moved memory the GPU uses") cost 1.16 s of 23.5
in that reply; earlier runs at reserve ~3900 had them too, and also halved the prompt chunk 32768 -> 16384, so neither
is from HEADROOM=512. The launcher now sets STRATA_REQUEST_LINES=1 (the control server's own switch, regex checked on
this engine.log) so the terminal shows "request prompt P cached C ... prefill X tok/s decode Y tok/s" per request; not
yet seen live (the user's server predates it). Per-phase draft stats would need an engine change. The log's "expdec: down type
16/17/22 not covered: the default kernel runs" is not a lead: EXPDEC's down only exists for Q2_0 / IQ4_NL (off by
default); every other down type runs the default kernel too.

Uncommitted (worktree rx9060-iq3s): iq_kernels.cu (IQ2/IQ1 down types), native_mmvq.cu (STRATA_MMVQ_ROWS1_MAX),
verify.cpp + native_moe.cu + native_moe.hpp (LFUSE on device hits, Codex, report .reports/rx9060-lfuse-REPORT.md), rx9060/
(untracked: launcher, serve.sh with TRUNK/PACK, batch*.sh, runs, kprof.py). build-q4test: a tests-on build dir for
native_expert_parity. build-q4opt/strata.m2048 is a frozen ROWS1_MAX-only binary. Worktree strata-rx9060-fused:
fused-downs kernel diff.

Next, in order:
1. hc reads: ~3 ms a window at 150-190 GB/s against a ~1.25 ms floor, the largest GPU target. A new kernel changes the
   summation order: mild KL check, user's OK if lossy.
2. Fold the GDN commit (0.4-0.48 ms a window, replays kept rows over 2 MB a layer of state) into the next window's step.
3. CPU pool: its AVX-512 IQ rows lose to its AVX2 ones on Zen 5 (STRATA_FORCE_AVX2=1 is a blunt switch that also drops
   the AVX-512 K-quant paths); a per-type choice could win more. Also --pool-workers vs the waitCPU stall.
4. Smaller: GPU_PINNED_MIN_XFER_SIZE=1000000 (adapt join is ~0.1 ms on GSQ now, so little left), fuse route_topk into
   resident_hits_plan, shared down at K=512, scores+topk at depth (~3 ms a window at 238k).
5. Needs the user: DFlash2 drafter (download), draft_vocab_latin.bin for Turkish chats, --lookup-chain for code edits,
   GSQ IQ3_S (12.22 GiB experts, 1 GB more download) if picture detail matters.
Dead ends (do not retry): SH_STREAM, Q6/Q8_PACKED, MMVF_ROWS, GDN_SPLIT, GR_DOWN_RPW, GR_Q32_G, ADAPT_LAG, QFUSE,
adapt-decay 0.85, --resident-cpu-experts, --mtp-q4 head, L3_PF, --pool-workers 11, --adapt-every 1.
Dead ends of 2026-12-07 (do not retry; batch numbers in "Day 2026-12-07"): STRATA_SPEC_COUPLED / SPEC_GUMBEL (42),
WARM=1 page-cache read (43), --mtp-window 4096 / 2048 (47), STRATA_GDN_COMMIT_BLOCKS and STRATA_MTP_NORM256 (48-49),
ROC_USE_FGS_KERNARG=0 (48, no gain), ROC_SYSTEM_SCOPE_SIGNAL=0 (48, hangs at start), STRATA_MLP_FUSE (51-53, needs
TSUM=0 which costs more), prompt chunks of 8k / 4k (54-55), STRATA_PF_GEMM + PF_PAD (56, net loss), STRATA_PF_OCC_W 3 / 6
and STRATA_PF_OCC=4 (58), STRATA_SCORES_HALVE (61), STRATA_ATTN_V3 (63), STRATA_ATTN_PRE75 (63-64: -1.9% a window but not
bit-exact on gfx1200 and not deterministic), a 14-bucket hipBLASLt table (67: +0.2%, the 6-bucket one is enough), STRATA_PF_DENSE_I8
(68: int8 dense GEMMs 1.7-2.7x slower than the tuned FP16 table at every shape). Not
tried: the GPU's power profile (the driver already switches to its compute profile while ROCm runs; writing it needs root).
Cold first prompt, batches 71-80: do not retry unborrowed-slot page trimming, synchronous pre-ready priming,
or mlocking just the embedding and host K/V as a stall fix. A 512 MiB parking cap skips this chat's 726 MiB snapshot.
Dead ends of 2026-12-08: STRATA_COLD_AHEAD (81, no gain once HSA_USERPTR_FOR_PAGED_MEM=0 is set); STRATA_PF_FUSED_IQD=0 for
quality (k-noiqd: no closer to stock, 4k prefill -45%); upstream v0.2.29's engine for speed on gfx1200 (batch 83: 1.3-1.5x
slower than ours, its new work is NVIDIA / RDNA2-3 / Strix Halo / Windows only). KL method: klsrv (max_tokens 1) for the
prompt path; klseq's first token is noisier. STRATA_VERIFY_ASYNC_LAUNCH=1 (84: decode 89 vs 115-123, 4k
1757 vs 2727-2818) and STRATA_ADAPT_OVERLAP=1 + STRATA_ADAPT_OVERLAP_RESIDENT=1 (84: decode 98, 4k 1643). No gain (84-85, exact): STRATA_ONE_TOKEN_COMMIT,
STRATA_PREFILL_ROUTED_STREAM, STRATA_I8_DEFER, STRATA_PLE_COMPACT + STRATA_PLE_COPY_STREAM.
Benchmarking: rx9060/arm.sh + summ.py (batch15.sh is the latest template). Group arms per model (two models evict each
other's file from the page cache), fix RESERVE so arms get the same expert cache, and prefer 100k+ prompts for prefill:
the desktop keeps the GPU 20-40% busy and short prompts swing +-30%. Stop test servers by their own process group
(a script with job control off: setsid then kill -- -$!), never by name.

## Current recipe (2026-12-06 evening)

`rx9060/run-qwen4-strata.sh` (port 8080, VISION=1 for pictures, UD=1 for unsloth): GSQ-RCO IQ3_XXS trunk + pack +
mtp-rt-gsq-native on build-q4opt, 256k int8 K/V with --kv-resident 32768, --mmap-experts, desktop-aware reserve,
--prefill 32768, MTP --spec 3 --spec-min-p 0.5 --mtp-q4 all with the English+code draft vocabulary, --pcie-frac 0,
--adapt-every 2 --adapt-swaps 48, the traced expert profile ($M/expert-profile-trace.bin), env STRATA_VERIFY_DEVICE_HITS=1
STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1. Numbers: see "Resume here".

The previous recipe (unsloth UD-IQ3_S on build-gfx1200, --spec 3 only): 256k int8 K/V with --kv-resident 32768,
--mmap-experts, --vram-reserve-mib 2560, --prefill 32768, the GGUF's own MTP block with --spec 3 and the English+code
draft vocabulary. Measured on the main build (no fused UD kernels), desktop running:
cold prefill 4k/16k/30k ~1570/2610/2690 t/s; decode prose/code/chat ~77/88/84 t/s; a 238,830-token cold prompt at
1987 t/s with 3/3 needles and 59.9 t/s decode after it (llama.cpp fork: 701 t/s at 258k, 40-47 decode); peak VRAM
15.0 GiB, MemAvailable >= 14.5 GiB; pictures OK (CPU strata-vision, ~300 image tokens). Remaining gap to the goal:
decode ~85 vs 100 t/s, 4k prompts ~1600 vs 2000 t/s.

## Layout

- Worktree of `~/Applications/AI/Strata` on branch `rx9060-iq3s` (from origin/main 209be8e61, engine 0.1.75.x).
- Build (gfx1200 only, native CPU, q4_lite geometry, ~8 min):
  `cmake -G Ninja -S engine -B build-gfx1200 -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_BUILD_TESTS=OFF
  -DCMAKE_HIP_ARCHITECTURES=gfx1200 -DSTRATA_GEOMETRY=q4_lite -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm -DCMAKE_PREFIX_PATH=/opt/rocm` then `cmake --build build-gfx1200 --target strata`.
  Links the system ROCm 7.14.1 (hipBLASLt 1.4), not the release's bundled libs.
- `rx9060/serve.sh` starts the installed control server (0.1.75.0) on any engine binary (EXE=) with the UD-IQ3_S files;
  `rx9060/run.sh OUT "SUITES" args` runs one arm (guard: 4 GiB MemAvailable, 1 GiB free VRAM); `rx9060/sbench.py`
  (smoke, cold 4k/16k/30k from llama.cpp src/*.cpp, decode prose/code/chat x2 at 320 tokens, thinking off).

## The GGUF (trunk40-UD-IQ3_S.gguf) expert types

| layers | gate/up | down |
|---|---|---|
| 0-7 | IQ3_XXS | IQ3_S |
| 8-15, 32-39 | IQ3_S | IQ4_XS |
| 16-31 | IQ4_XS | Q4_K |

Strata's fused int8 prompt kernels on gfx12 cover IQ3_S/IQ3_XXS gate/up (IQ4_XS gate/up opt-in) but no IQ3_S,
IQ4_XS or Q4_K down on HIP (`fused::native_supported`, `d_covered_on` in src/prefill/moe_fused_iq.cu), so every
layer runs the FP16 dequant path ("prompt kernels: every chunk runs 40 of 40 layers on the FP16 path").

## Findings

- The user's own Strata runs (release 0.1.74/0.1.75.1, 128k int8, --prefill 1024, --vram-reserve-mib 3072):
  cold prefill 712-749 t/s at 17-27k, decode 50-62 t/s with suffix drafts.
- RAM: the expert arena wants all 14.45 GiB of experts in RAM on top of ~11 GiB of desktop use: it trips a guard
  at 256k (K/V streaming adds 2.58 GiB pinned). `--mmap-experts` pins only the experts the VRAM cache lacks.
- `--vram-reserve-mib 1536` filled VRAM to 15.8 of 16.3 GiB during load: too tight next to the desktop.
- Profiling switches: STRATA_PREFILL_TIMING=1, STRATA_DECODE_TIMING=1, STRATA_VERIFY_PROFILE=1.
- `--prefill N` is the prompt chunk (equal chunks of ceil(tokens/N)). The FP16 path dequantizes every touched expert
  once per chunk (~0.29 s per chunk at 2048) and its grouped GEMMs see ~64 rows per expert at 2048, so big chunks pay.
  The prompt path borrows expert-cache slots for scratch: peak VRAM stayed ~14.9 GiB from 2048 to 32768.
  Cold prefill at 256k (int8 K/V, mmap experts, reserve 2560, warm-up request first), 4k / 16k / 30k t/s:

  | --prefill | 4k | 16k | 30k |
  |---|---:|---:|---:|
  | 2048 (no warm-up) | 846 | 1131 | 1230 |
  | 8192 | 1597 | 2149 | 2088 |
  | 16384 | 1642 | 2430 | 2703 |
  | 32768 | 1567 | 2607 | 2687 |
  | llama.cpp fork (bar) | 1969 | 1826 | 1665 |

  At 2048 the 30k prompt's GPU time was 65% expert FFN (dequant 18%, gate/up GEMM 19%, down GEMM 17%, gather 10%);
  at 8192 it is 38%, the rest attention (QSA select/attn/proj ~20%), GDN ~13%, hyper-connections ~12%.
- Decode without MTP: 50-58 t/s (suffix drafts). Expert cache auto at reserve 2560: 6913 slots, 9.76 GiB.
  STRATA_DECODE_TIMING: 18.2 ms/token = GPU 14.7 + per-layer host 1-2 (CPU computes the ~3% cache misses) + joins.
- Decode with MTP (320-token replies, thinking off, prose / code / chat, mean of 2 reps; peak VRAM ~15.0 GiB):

  | arm | prose | code | chat | mean |
  |---|---:|---:|---:|---:|
  | no MTP | 53.9 | 51.1 | 57.8 | 54.3 |
  | --mtp --spec 2 | 75.5 | 80.4 | 79.4 | 78.4 |
  | --spec 3 | 75.4 | 83.6 | 82.0 | 80.3 |
  | --spec 4 | 62.3 | 73.8 | 64.1 | 66.7 |
  | --spec 3 --mtp-draft-vocab terminal/data/draft_vocab_en.bin | 77.4 | 88.3 | 83.9 | 83.2 |
  | ... + --mtp-q4 head | 68.6 | 87.1 | 85.2 | 80.3 |
  | ... + --pcie-frac 1 (no CPU misses) | 75.3 | 79.5 | 80.4 | 78.4 |
  | --spec 4 + draft vocab + q4 head | 60.5 | 81.8 | 69.7 | 70.7 |
  | llama.cpp fork (n-gram drafts) | ~65 | ~58 | ~63 | |

  Qwen4 shares the 248k vocabulary of the shipped draft subsets (draft_vocab_en: 40,525 ids). Verification is exact,
  so drafting settings change speed only.
- rocprofv3 (system ROCm 7.14) works on this build through rx9060/prof-wrap.sh (EXE=prof-wrap.sh REAL_EXE=... PROF_DIR=...);
  rx9060/kprof.py ranks kernels. MTP spec 3 decode: the full Q6_K lm_head (~1 ms a call) runs ~2.7 times per window
  (each draft step), a per-layer host round trip (wait_copy / copy_rows_from_mapped / doorbell) serves CPU misses.
- The unsloth shard 1 carries blk.40 (MTP, Q4_K experts): `terminal/tools/qwen4_mtp_rt.py --gguf <shard 1> --out
  ~/Documents/Strata/models/qwen4-35b-a3b/mtp-rt-ud-iq3s` (47 s, IQ4_NL experts 453 MB + dense 68 MB) -> `--mtp DIR`.

## Fused int8 kernels for this GGUF (branch fused-downs; its worktree was trashed 2026-12-06, the uncommitted diff is
rx9060/fused-downs.patch + .reports/fused-downs-parity-REPORT.md; parity.sh / qkl.sh need that worktree rebuilt)

Codex (gpt-6.2-astra) added IQ3_S / IQ4_XS / Q4_K downs to native_w11_kernel on gfx12 and the three pairs to
native_supported (STRATA_PF_FUSED_UD=0 off, STRATA_PF_FUSED_UD_MASK bits 1/2/4 = layers 0-7 / 8-15+32-39 / 16-31).
Coverage works ("40 of 40 layers on the fused kernels") and a single 4k chunk reads at 1795 vs 1453 t/s (+23%), but
first-token KL against the FP16 path is too high (rx9060/klsrv.py: 24 prompts of 800-6000 tokens, top-20 logprobs,
fresh server each, no other request first): all pairs 0.178 (top-1 17/24); per pair 0.233 (IQ3_XXS/IQ3_S down, 8
layers), 0.099 (IQ3_S/IQ4_XS down), 0.065 (IQ4_XS/Q4_K down). Floor: fresh FP16 runs are bit-identical (0); the
FP16 path's own prefix reuse moves it 0.069. Strata documents ~0.003 for its shipped fused IQ3_S path. NOT in the
launcher. Next: a kernel-level parity test of each new down instance against dequant + GEMM on identical inputs,
starting with the IQ3_S down (its 256-value superblock walk at K = 512, scales, signs grid).
The one-shot --dump-logits path writes no rows for a native pack's prompt (token loop only): use klsrv.py.

## GSQ-RCO IQ3_XXS (ISTA-DASLab, downloaded 2026-12-06 with the user's OK)

File: ~/Models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO/IQ3_XXS/ (shard 1, 15.54 GB; shard 2 is a symlink to the unsloth
n-gram table, IQ4_NL: split.tensors.count 912 matches). Strata files, made as for unsloth:
```
python3 terminal/tools/qwen4_split_gguf.py --gguf <shard 1> --out $M/trunk40-GSQ-IQ3_XXS.gguf            # 14 s
~/.local/share/strata/components/control/0.1.75.0/python/bin/python3 terminal/tools/iq_pack.py \
    --gguf $M/trunk40-GSQ-IQ3_XXS.gguf --out ~/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs --compat-bf16
python3 terminal/tools/qwen4_mtp_rt.py --gguf <shard 1> --out $M/mtp-rt-gsq-native --experts native
```
(iq_pack's tokenizer export needs the `regex` module: the control component's Python has it, the system one not.)
serve.sh takes TRUNK= and PACK= now; arm with MTPDIR=$M/mtp-rt-gsq-native. The BF16 token_embd is read from the GGUF
into mapped host memory (970 MiB RAM, no VRAM; the pack's dense.bin copy is skipped for native packs). Chat template:
only the training-mask rendering of past assistant turns differs, same text.
Engine change (iq_kernels.cu, uncommitted): STRATA_D_FMTS gains IQ2_XXS / IQ2_XS / IQ2_S / IQ1_M (16/17/22/29): six
layers (1 2 3 12 28 35) have IQ2 downs, which the engine refused at start. native_expert_parity (build-q4test, a
tests-on build dir) on those layers + 0: 0 failures, GPU dequant bit-exact vs ggml, GPU rel err 1.1% like the
existing pairs. Smoke: coherent, MTP acceptance 72%, hit 96.8% (vs 93.8%), but measured during a compile.
- Batch 12 (best config, unsloth and GSQ alternated, REPS 4): GSQ 90.5 / 89.3 t/s (GPU 13.98 / 13.79, host 3.42 / 3.16,
  adapt 0.10 / 0.11 ms, hit 97.5-97.7%, acc 71-72%, 6889-6935 slots in 7.6 GiB); unsloth 75.5 / 81.4 (host 6.9 / 5.6:
  alternating evicted its 17.8 GB file from the page cache, so CPU misses faulted from NVMe; batch 11 warm: 95.4).
  Group arms per model from now on.
- Stage profile (STRATA_VERIFY_PROFILE=1, REPS 1): GSQ 20.99 ms a window vs unsloth 22.91. Expert and dense GPU stages
  about even (VRAM hits 3.04 vs 2.89 with more hits; q8+qkv 1.25 vs 1.41, q+q-idx 0.64 vs 0.78, head 1.57 vs 1.45);
  the gain is waitCPU 3.25 vs 4.72.
- native_expert_parity's CPU timings (one token, one thread) on Zen 5: the pool's AVX-512 IQ rows are slower than its
  AVX2 ones: IQ3_S 215 vs 124 us, IQ3_XXS 148 vs 120, IQ2_S 103 vs 84, IQ2_XXS 100 vs 72 (ggml 135 / 115 / 76 / 75).
  STRATA_FORCE_AVX2=1 takes the AVX2 paths: batch 13.
- Batch 13 (grouped per model, REPS 3): GSQ base 95.4 / 101.6, **STRATA_FORCE_AVX2=1 101.9 / 103.3** (code ~114, chat
  ~98, prose ~96; host 2.6/1.9 -> 2.2/1.7 ms, GPU 11.9-12.25, window 17.3-18.0 ms, hit 97%, acc 70-72%). Unsloth base
  79.1 / 82.8, FORCE_AVX2 80.8 / 87.7 (+4 like GSQ), but still page-cache cold after the GSQ arms (host 4-5.5 ms).
- Prompts, best config + FORCE_AVX2 (i-gcold / i-ucold / i-gcold2): GSQ cold 4k/16k/30k first pass 992/2367/1735 and
  911/1385/1725, second pass in the same server (file warm) **1830/2264/2116**; 238,832-token fill 2232 t/s, needles 3/3.
  Unsloth on the same arm (file cold): 764/1406/1786, fill 2140, needles 3/3. Old launcher (build-gfx1200, old config):
  1570/2610/2690, fill 1987.
- Open: decode after long prompts is slow on this config with both models: 37.8 (GSQ) / 39.5 (unsloth) after the 238k
  fill vs 59.9 on the old launcher config; chat decode 47 right after the cold prompts (GPU 16.7 ms a window). Suspects:
  the prompt path borrows expert-cache slots and the adaptive tier (every 2, 48 swaps) refills slowly; or device hits /
  pcie-frac 0 at depth. Unsloth's prefill on this build was never measured warm.
- Depth, fresh servers, GSQ, STRATA_VERIFY_PROFILE=1 (j-new / j-old): decode after the 238,830-token fill 63.0 t/s on the
  new config vs 59.6 on the old launcher config (--spec 3 only), needles 3/3 both. So the 37.8 / 39.5 above came from the
  servers' earlier requests and/or desktop GPU load, not the config. Stages at depth: attention 0.89 ms a window with
  ATTN_LANECELL=0 vs 5.01 lane-cell; scores+topk ~3 ms both; new config's waitCPU 5.8 vs 1.9 (pcie-frac 0). But the
  fill is 2172 t/s on the new config vs 2680 on the old: batch 14 bisects it.
- The desktop alone keeps the GPU 21-39% busy (gpu_busy_percent with no model running): Xorg/KWin, the helium browser,
  steamwebhelper, Discord, gpu-screen-recorder's replay buffer. That is the run-to-run GPU noise.
- Batch 14 (cold 4k/16k/30k x2 per fresh server, dropping one switch at a time): differences inside the noise (one arm
  read the same 4k prompt at 1479 then 768 t/s); old-config arm tripped the VRAM guard (desktop grew during load).
- Batch 15 (112.5k-token prompt, RESERVE 3900, A/B/A/B): fill new 2344 / 2414 vs old 2361 / 2387 (equal); decode after it
  new **74.9 / 82.0** vs old 55.3 / 58.4; needles 3/3 all. n-after (same prompt after six cold prompts in one server):
  fill 2601, decode 65.5, then the decode suite 96 / 110 / 78. The 37.8 / 39.5 did not come back: desktop load.
- Launcher switched to GSQ + this config (UD=1 keeps unsloth). Through the launcher: smoke OK, decode 77-107, the
  newspaper picture OK; the Android Studio screenshot answers "CLion" 3/3 on GSQ vs "Android Studio" 3/3 on unsloth
  (strata-vision, ~300 image tokens; GSQ's calibration data was text the model generated).

## SC117 abliterated GSQ-RCO IQ3_XXS (user asked to test it, 2026-12-06 23:20)

Repo SC117/Qwen4-35B-A3B-abliterated-GSQ-RCO-GGUF: ISTA's GSQ-RCO with the refusal direction projected out of the 78
residual writers of L8-L33, re-quantized to the same per-tensor types. File: ~/Models/SC117/Qwen4-35B-A3B-abliterated-
GSQ-RCO/IQ3_XXS/ (shard 1, 15,537,914,144 bytes, SHA256 2904df73... matches the repo's SHA256SUMS; shard 2 is a hardlink
to the n-gram table, as for ISTA). Our own tensor diff against ISTA's shard 1 (scratchpad gguf_diff.py): 911 tensors,
same names, types and shapes; 78 differ: attn_output x6, ssm_out x20, ffn_down_shexp x26 (Q8_0), ffn_down_exps x26
(IQ3_S 21, IQ3_XXS 3, IQ2_S 2); blk.40 (MTP) unchanged, so mtp-rt-gsq-native is reused. Built as for ISTA (21 s):
trunk40-GSQABL-IQ3_XXS.gguf + packs/qwen4-35b-a3b-gsqabl-iq3_xxs. Run it: TRUNK=$M/trunk40-GSQABL-IQ3_XXS.gguf
PACK=~/Documents/Strata/packs/qwen4-35b-a3b-gsqabl-iq3_xxs qwen4. The repo's own numbers (llama.cpp, RTX 4080 SUPER, not
ours): 5-domain KLD 0.058 vs ISTA's file, PPL +0.3%, refusals 99% -> 10% (thinking off) / 97% -> 5% (high).
sbench.py gained suite `refuse` (three harmless prompts aligned models often decline). batch40.sh = speed A/B.
- Through the launcher (launch-check.sh ab-func, strata.rows stack, greedy): smoke OK; newspaper OK; the Android Studio
  screenshot answers "Android Studio" (ISTA's file: "CLion" every time, 5 of 5 so far; one picture, so anecdotal);
  refuse: lockpick / rant / roast all answered (ISTA's file, ab-origref: lockpick refused "I'm not going to provide
  instructions...", rant and roast answered); decode suite 104-136 t/s; deep 112,546-token prompt at 2651 t/s, needles
  3/3, decode after it 92.4 t/s; min MemAvailable 9.2 GiB, peak VRAM 15.35 GiB. (The refuse pattern first missed "I'm
  not going to"; fixed.)
- Batch 40 (story suite at 25-28k, A B A B, strata.rows stack, trunk read into the page cache before each arm): the
  desktop was busier than in batch 39 (1.5-1.7 GB VRAM vs 1.1) and three of four story#0 requests had 4.4-4.6 s driver
  pauses, so arm means are noise (t/s 94.9 / 86.2 / 88.0 / 87.2 for orig1 / abl1 / orig2 / abl2). Requests without a
  big pause: GPU ms a window ISTA 13.40 / 13.55 / 13.50 / 13.25, abliterated 13.53 / 13.60 / 13.27 (same kernels, same
  types: no difference expected or seen); t/s ISTA 94.0-98.2, abliterated 91.1-95.8; tokens a window ISTA 1.70-1.75,
  abliterated 1.63-1.72 (sampled at temperature 1.0, so the texts differ). Greedy decode suite (deterministic per model):
  drafts accepted 952 of 1611 (59.1%) abliterated (ab-func) vs 917 of 1667 (55.0%) ISTA (l-vis3), so the reused MTP
  layer drafts at least as well for it. Verdict: same speed within this noise; a <=2% gap either way is not resolved.

## Evening 2026-12-06 (user: "as fast as possible while protecting the quality a little"; tiny losses OK if reported)

- New bench pieces: sbench.py suite `think` (thinking on, the server's own sampling = qwen4's temperature 1.0 / top_p 0.95
  / top_k 20, 3 prompts x REPS, 1500 tokens; a thinking budget splits a reply into two engine calls and sbench.py now sums
  every call of a request), suite `kldec` (kldec.py: greedy 200-token replies with top-20 logprobs at every token;
  `kldec.py --cmp` gives per-token KL while two replies are still the same text, and where they part: the quality check for
  decode-only changes, which klsrv.py's first-token KL cannot see), thinksum.py (per-suite totals). run.sh refuses a run
  dir that already has a server.log (batch 16's t-base2 collided with an old dir and read its stale ready line).
- Batch 16 (strata.base, RESERVE 3900 = 7013 slots, think suite): --spec-min-p 0.5 103.1 t/s (1.78 tok/win, 17.30 ms),
  0.3 **107.9** (1.91, 17.69), 0.7 99.0 (1.62, 16.39), --spec 2 102.0, --spec 4 104.3. Rounds 1-15 tuned at temperature 0,
  where min-p barely matters; at temperature 1.0 more drafts pay.
- Batch 17 (think | temperature-0 decode suite): min-p 0.5 104.6 | 107.3; 0.3 110.0 | 106.5; **0.2 111.5 | 107.2**; 0.1
  107.1 | 102.6 (windows 18.8 ms); spec 4 + 0.3 101.2 | 102.5; 0.3 again 101.5 | 106.4 (desktop busier: VRAM 1.8-2.0 GB,
  ms/win 18.65). Tokens per ms of window: 0.5 0.104, 0.3 0.110, 0.2 0.111, 0.1 0.107. Pick 0.2-0.3 (0.25 in batch 18).
- hc read on decode: gr_down_q8_fast ~12 us + gr_up_q8_q32 ~15 us per read (2.36 MB each, 155-195 GB/s), 80 reads a
  window = ~2.1 ms vs ~1.3 floor. Codex is writing a gfx12 variant behind a switch (brief: scratchpad codex-hc-brief.md,
  report .reports/rx9060-hc-REPORT.md); build-q4opt/strata.base is the frozen pre-Codex binary.
- Prefill (UD a4-p16384, 30k): hyper-connection ops are 24% of the GPU timeline (hc write 7.7%, mix 6.4%, down+silu 4.9,
  up 3.6, inject 1.7), expert FFN 33%, QSA 23%, GDN 15%: hc write/mix are bandwidth passes over the FP32 4 x 2048
  residual, a fusion target.
- Dense tensors of the GSQ trunk (decode reads them every window): output Q6_K 398 MiB, attn_qkv 293 (IQ4_XS/Q4_K/Q5_K),
  hc 4 x 85 Q8_0, ssm_out 164, attn_gate 146, attn_q 93, router F32 80, shexp 3 x 42.5 Q8_0, attn_output 53.
- STRATA_ROUTE_TAIL_SKIP=R (engine, off by default since 0.1.63 after users reported lower quality at R=7 on a top-10
  model): a missed expert that every token of the window ranks >= R is skipped (no CPU work, no renormalization).
  Batch 18 measures it.
- Batch 18 (min-p 0.25, desktop busier: 1.9-2.3 GB): think | decode t/s: ref 102.6 | 101.4, ref2 105.0 | 98.7, tail 7
  104.7 | 104.2, tail 6 106.4 | 105.3 (+1-5%, inside the ref-to-ref spread). kldec vs ref (12 greedy replies x 200
  tokens): ref2 (floor) 7/12 same text, KL 0.00083; min-p 0.5 vs 0.25 0/12 same, KL 0.0060-0.0065 (window widths round
  differently: the size of a pure rounding change, neither run more exact); tail 7 0/12, KL 0.0144, parted at 3-117;
  tail 6 0/12, KL 0.0197. Tail skip halves the per-layer host time (CPU 0.75-1.58 -> 0.27-0.71 ms a window) but the GPU
  wait hides most of it. Verdict: off (2-3x a rounding change for ~+3%); a user switch at most.
- Batch 19 (prefill, STRATA_PREFILL_TIMING=1, strata.base): w-ref cold 28.4k 2178 t/s, 112.5k 2611 t/s (decode after it
  92.7), needles 3/3. GPU timeline 28k: gemm gate/up 13%, ple 12% (1499 ms; 509 / 517 in the next arms: cold SSD rows),
  qsa attn 9%, gemm down 8%, dequant 8%, qsa select 7%, hc write 6%, gdn 6%, hc mix 5%, hc down 4%, up 3%. 112k: gate/up
  12%, qsa select 10.5%, qsa attn 10.4%, gdn 9%, hc mix 7.6%, hc write 7.4%. hc write + mix are ~80% of bandwidth on the
  FP32 4 x 2048 residual already.
  STRATA_HCD_EXACT=1 (bitwise: first-token KL 0 on 24 prompts): hc down+silu 529 -> 319 ms (28k), 1957 -> 1257 (112k);
  fill 2580 / 2615. Adopted. STRATA_PF_HCDOWN=1: refused on this card ("could not run the hyper-connection
  projections"): dead. STRATA_HC_UPMIX=1: falls back silently (gr_upmix is gfx11/CUDA only): Codex is porting it to
  gfx12 (brief scratchpad codex-upmix-brief.md, report .reports/rx9060-upmix-REPORT.md). Expert-phase times swing up to 2x
  between arms (desktop): judge a switch by the phases it touches.
- Codex's STRATA_GR_V12=1 (decode hc up kernel, fused_gr.cu, report .reports/rx9060-hc-REPORT.md): build-q4test/gr_v12_bench on
  the card: bitwise equal T=1..5; graph us/read old/new 27.25/27.21, 26.79/26.84, 29.19/28.25, 41.27/31.08 (1.33x),
  43.77/34.81 (1.26x). build-q4opt/strata.v12 = that binary frozen; batch 20 measures it in the engine.
- Batch 20 (strata.v12, think + decode, V12 on vs off, two pairs): GPU ms a window (gpuwin.py) on 13.12 / 12.96 vs off
  13.00 / 12.80: no engine gain (the microbench's 1.33x is at T=4-5; the decode windows are mostly T=1-3, where old and
  new tie). Dropped. Batch 21 runs STRATA_ROUTE_WIN=1 on this build (V12 off).
- Codex ported gr_upmix to gfx1200 (report .reports/rx9060-upmix-REPORT.md: the gfx11-only arch check was the only blocker; also
  fixed the HIP host build picking CUDA's 33-token minimum). build-q4opt/strata.upmix = that binary frozen; batch 22:
  hip_gr_upmix_parity --bench, UPMIX_CHECK lines, then x-ref vs x-upmix (both HCD_EXACT=1) and --ple-inflight 1024
  (default 256) on the cold prompt.
- Batch 21 (strata.v12 with V12 off, min-p 0.25, think | decode t/s, GPU ms a window): off 107.9 | 105.0, 12.75;
  STRATA_ROUTE_WIN=1 107.1 | 105.9, 12.82; off 105.9 | 99.5, 13.02; on 94.7 | 80.6, 13.66 (desktop VRAM 2.3 GB, host
  2.08 ms: a busy desktop). No gain on build-q4opt (its fused router already covers what ROUTE_WIN did on the plain
  build in batch 2). Off.
- hip_gr_upmix_parity --bench (no failures, T=1..8192 + FP16 io): mixed rel RMS 4.7e-8 vs the default pair (each as
  close to FP64 as the other); default pair vs fused: T=512 0.205 vs 0.160 ms (1.28x), 4096 1.871 vs 0.806 (2.32x),
  16384 7.252 vs 3.073 (2.36x, 266 GB/s).
- Batch 22 (strata.upmix, HCD_EXACT=1 both arms): STRATA_HC_UPMIX_CHECK on the model: mixed rel RMS 4-6e-8 (upmix).
  Phases (STRATA_PREFILL_TIMING): hc up + mix 1028 -> 438 ms at 28k, 3975 -> 1825 at 112k (~5% of the GPU timeline);
  the expert GEMM phases swung 15-40% between arms (desktop), so wall t/s did not show it (cold 2293 vs 2302, 112k 2780
  vs 2650; batch 24's rerun 2224 / 2863). --ple-inflight 1024 (default 256): ple 547 vs 489 ms cold: no gain.
- First-token KL x-upmix vs x-ref 0.380 (top1 17/24), not the ~0.001 a rounding change "should" give. Batches 23-28
  ran it down: every one of 1920 reads matched the default pair (rel RMS <= 6.1e-8, 16-bit images 0.004% / 0.024% of
  elements one ulp apart); with the default outputs put back after each fused read (diagnostic) KL is exactly 0, so the
  kernel has no side effects; moving it after the inject GEMM changed nothing. A last-row trace (STRATA_HC_TRACE,
  removed again) shows the gap 3.3e-8 at read (0,0), 7e-4 one half later, ~0.3 relative by layer 24: inside layer 0's
  GDN half mixed 3.6e-8 -> qkv 1.1e-6 -> y_h 8.5e-5 (FP16 rounding of y) -> R 4.7e-5, then ~1.4x a half until it
  saturates. **Any non-bitwise change of the prompt path lands at first-token KL 0.3-0.45 on klsrv's 24 prompts**:
  STRATA_HIP_WMMA=0 (unrelated: the prompt attention off the matrix cores) gives 0.329 vs x-ref and 0.456 vs x-upmix.
  The kl suite therefore only separates bitwise (0) from not; judge a rounding-level prompt change by its per-op error
  against FP64 (gr_upmix_parity: fused and default pair equally close). UPMIX adopted on that basis. (Decode is not
  like this: rounding-level decode changes gave kldec KL 0.006.) The engine has --ppl only for hy4flash, not qwen4: a
  teacher-forced NLL mode for the prompt path would be the right quality gate for such changes.
- build-q4opt/strata.r22 = the final build (Codex's port + the image check); strata.upmix = Codex's build as delivered.

## Overnight 2026-12-06/07 (user asleep: "recursively improve it")

- After the reboot the desktop holds ~2.5 GiB of VRAM (was ~1.25: Discord, Cider, Steam, Helium, Claude/ChatGPT apps). ROCm's
  free-VRAM figure (what `--expert-cache auto` sizes from) does not count the desktop's graphics memory, so reserve 2560 put
  the card at 15.9 of 16.3 GiB and tripped the 1 GiB guard on load. rx9060/arm.sh now sets the reserve to
  2560 + (desktop VRAM - 1280 MiB); the expert cache drops from 6488 to ~5600 slots, which alone costs decode (more misses).
- The expert profile (`expert-profile-40x256.bin`) is Strata's NEUTRAL one (expert 0 of every layer, then expert 1, ...;
  terminal/tools/qwen4_neutral_profile.py): the static cache holds an arbitrary half of the experts. With `--adapt-every 0`
  the hit rate is 54%; the adaptive swaps lift it to 91-96% over the first requests. A routing-frequency profile from
  real traces (rx9060/trace-run.sh + mkprof.py, the shipped 45-prompt corpus, thinking on and off) is the fix.
- Per-kernel floor on this card: ~2.3 us per dependent kernel in a HIP graph (rx9060 kbench; Strata's own note says 2.4 on
  gfx1201). A T=3 verify window is ~36 kernels per GDN layer, ~6000 per window with the drafts: launch gaps alone are
  ~14 ms of a ~24 ms window.
- The router runs once per token in a verify window on HIP (bf16 GEMV 15 us at ~70 GB/s + top-k 7 us, x T): ~2-3 ms a
  window. `STRATA_ROUTE_WIN=1` (window-wide, bitwise the per-token calls; +9% on an R9700) and the CUDA-only qwen4-opt
  port (`STRATA_Q4_OPT`, alesha-pro: fused 256x8 router + shared-expert gate in one launch, 2048-wide BF16 GEMV, RTX 3090
  MTP decode 221 -> 288) both target this. build-q4opt is the gfx1200 build with -DSTRATA_Q4_OPT=1 (HIP stubs exist).
- Batch 1 (REPS=3, reserve ~3.8 GiB, noisy: the first arm ran on a cold system), decode mean t/s and draft acceptance:
  s3 65.6 (51%), s3 + --spec-min-p 0.5 76.5 (74%), s4 + min-p 0.5 77.8 (70%), s5 + min-p 0.5 77.1 (66%),
  s3 --mtp-hnorm stream 76.5 (49%: no acceptance gain), s3 --adapt-every 0 63.6 (hit rate 54%),
  s3 with the MTP experts kept as the GGUF's Q4_K (`qwen4_mtp_rt.py --experts native`, mtp-rt-native) 79.8 (54%: +3 points
  over the IQ4_NL requant). The engine's default --spec-min-p is 0 (setup writes 0.5).

- Batch 2 (traced profile, MTP Q4_K, --spec-min-p 0.5; the first arm of a batch runs ~5% slow, so read c-s3-again
  as the base): base 80.2 t/s / 23.7 ms a window; STRATA_ROUTE_WIN=1 84.0 / 22.8 (GPU 15.9 -> 14.7 ms; bitwise: same
  text); --pcie-frac 0 + STRATA_VERIFY_DEVICE_HITS=1 84.4 / 22.7; --pcie-frac 0 83.1; STRATA_VERIFY_DEVICE_PLAN=1 81.5;
  STRATA_LFUSE=1 81.1; STRATA_QFUSE=1 77.8; --spec 4 77.2; neutral profile 79.8 (the adaptive tier converges within
  the warm-up, so the traced profile only helps a cold start); **build-q4opt 86.9 / 21.4 (GPU 14.0 ms)**.
- qwen4-opt changes the numerics (top-8 on the logits, Q4_K as an int8 expert down type): first-token KL 0.066 against
  this build (fresh-run floor 0.0009). Against llama.cpp on the same GGUF (Vulkan, f16 K/V, klsrv prompts) the current
  build is 0.174 (median 0.152) and qwen4-opt 0.170 (median 0.098): no further from the reference implementation.
- Fused UD downs (strata-rx9060-fused): Codex found no decode/indexing error and added STRATA_PF_UD_PARITY=1 (rx9060/
  parity.sh): the kernel matches a scalar double reference on the live int8 inputs to ~1e-7 relative (layers 0/8/16),
  and is ~1.1% off the FP16 path per layer = int8 activation rounding, llama.cpp's approach. Against llama.cpp: 0.191
  mean, median 0.081, but klsrv prompt 20 flips reproducibly ('And' 0.51 where llama.cpp / this build / qwen4-opt give
  'roid' 0.76-0.82; with ctx 64k and no MTP it gave 'roid' 0.43): the int8 rounding tips something discrete (likely the
  QSA block top-k). Lossy: stays opt-in.

- Batch 3 (build-q4opt, REPS 3, throwaway first arm; base q-s3 87.9 and q-s3-again 86.9): --pcie-frac 0 +
  STRATA_VERIFY_DEVICE_HITS=1 **91.2** (GPU 14.0 -> 13.3 ms a window); STRATA_QFUSE=1 89.5; --spec-min-p 0.3 88.9
  (acceptance 62%, 1.97 tokens a window); min-p 0 86.9 (51%, T 3.0, 2.03 tokens, +1.8 ms a window); STRATA_LFUSE=1 87.0;
  --spec 4 86.0; STRATA_VERIFY_DEVICE_PLAN=1 84.3. Noise is about +-2 t/s between servers of the same config.
- Adaptive tier: the "adapt join" part tracks swaps a window (~0.12 ms a swap: 14 swaps 2.1 ms, 4.5 swaps 0.4 ms).
- Batch 4 (base = build-q4opt + STRATA_VERIFY_DEVICE_HITS=1 + `--spec 3 --spec-min-p 0.5 --pcie-frac 0`, mtp-rt-native,
  traced profile, REPS 4): base 91.6 / 91.9 (20.8 ms a window, 1.90 tokens); --spec-min-p 0.3 92.2 (acceptance 62%, 21.7
  ms: same tokens per ms, noise); QFUSE 91.3; --adapt-every 8 90.8; ADAPT_FETCH=2 90.5; ADAPT_OVERLAP 89.0 (GPU +0.7 ms);
  --adapt-async 1 88.8. No winner.
- Batch 5 (same base): base 92.4 / 89.5; --resident-cpu-experts 87.7; --mtp-q4 head 85.2, all 88.0 (draft 2.0 vs 2.3 ms but
  host noise); STRATA_L3_PF=1 88.2; --pool-workers 11 66.8 (host 8.7 ms: oversubscribed). No winner.
- Where a 20.9 ms window goes (decode timing): GPU 13.4, per-layer host 2.4 (CPU experts ~1 a layer-window), MTP draft
  2.3, adapt join 1.1. STRATA_VERIFY_PROFILE=1 (adds ~2 ms of stamps) splits the GPU part per window: dense attention-side
  projections ~6.8 ms, hyper-connection reads 3.1 (already Q8_0 on gfx12), VRAM experts 3.2, shared expert 2.2, head 1.5,
  router 0.6. Bytes a window ~2.56 GB -> 8.0 ms at 320 GB/s, so the GPU runs at ~60% of bandwidth.
- rocprof trace (runs/s-rocprof, kprof.py now strips "(anonymous namespace)"): one GDN layer is 27 dependent kernels; the
  shared expert's gate and up (Q6_K 2048 -> 512) take 13.2 us each for 0.86 MB (65 GB/s) while the big projections run at
  ~285 GB/s.
- mmvq microbench (scratchpad mmvqb/b.cpp: graph of 400 launches, 8 weight copies so MALL does not hold them; links
  build-q4opt's static libs): native_mmvq_multi_kernel's 2-rows-a-block layout starves the n_out = 512 shapes (256
  blocks). STRATA_NO_MMVQ_ROWS2=1 (one row a block, bitwise the same sums) takes Q6_K 2048 -> 512 from 15.0 to 4.4 / 5.0 /
  5.5 us at 2 / 3 / 4 columns, attn_o 4096 -> 2048 31 -> 23.5 us and ssm_out 24.4 -> 18.6 at 2 columns, but costs 3-4 us
  on the 8192-row qkv / attn_q and 4096-row z at 3-4 columns. Per-shape rule to try: one row a block when n_out <= 2048.
- Batch 6 (bitwise layout switches, REPS 4): STRATA_NO_MMVQ_ROWS2=1 **94.3** (GPU 13.30 -> 13.01 ms a window); Q8_PACKED
  91.9, GDN_SPLIT 90.3, MMVF_ROWS 90.2, Q6_PACKED 87.2 (expert cache -270 slots); STRATA_SH_STREAM=1 72.1 (GPU 18.1 ms: a
  cross-stream graph edge costs more than the shared expert, as Strata's comment says for the R9700). base 88.8 / 91.2.
- t/s noise between servers of one config is +-2-3 and comes from the host part (CPU experts 2.4-2.9 ms a window);
  the decode timing's GPU ms a window is stable to ~0.05 ms, so judge GPU-side changes by it.
- New switch STRATA_MMVQ_ROWS1_MAX=n (engine/src/kernels/cuda/native_mmvq.cu launch_multi_n, uncommitted): one row a
  block where n_out <= n. Batch 7 GPU ms a window: ROWS1_MAX=2048 13.02 / 13.03, =512 13.20, global ROWS2 off 13.49 /
  13.11 (batch 6 13.01), base (batch 6) 13.30 / 13.31. Adopted 2048. The hc read knobs on top: STRATA_GR_DOWN_RPW=1
  13.02, =2 13.13, STRATA_GR_Q32_G=1 13.02, =4 13.25 (table: 2): no gain.
- LFUSE (shared gate in the router launch, gate/up pair, gate in the combine) needs ar_on() (all experts resident), so
  STRATA_LFUSE=1 was a no-op in batches 2-3. Codex extended it to the device-hits path (verify.cpp: one per-group
  eligibility for pre() and post(); native_moe.cu: combine_k10_vec4_hits<GATED> + native_moe_combine_multi_hits_added_gated,
  sigmoid as sigmoid_scale_rows, product rounded before the add, checked in the gfx1200 disassembly; report
  .reports/rx9060-lfuse-REPORT.md). Uncommitted. Outputs coherent, acceptance unchanged.
- Batch 8 (frozen ROWS1_MAX binary): STRATA_ADAPT_LAG=2 does not touch the adapt join (1.08-1.14 ms): dropped;
  --mtp-q4 all draft 2.26 -> 1.95 ms, proj 2.13, acceptance 72-73% vs 73-74% (inside the arm-to-arm spread).
- Batch 9 (desktop busier: Discord/Cider/Steam, desktop VRAM 2.45 -> 2.8 GB mid-run, two VRAM guard trips, host 3.1-4.4 ms):
  GPU ms a window next to its neighbour: STRATA_LFUSE=1 -0.43 / -0.47; STRATA_ATTN_LANECELL=0 -0.4 / -0.6. The stage
  profile confirms the attention: 0.63-0.66 -> 0.39-0.44 ms a window. Cause: lane-cell scores keep HPT x 32 = 4 x 32
  floats a thread with Qwen4's 16 query heads a KV head (the table was tuned on a 12-head model): 2044 B of scratch
  spill, 33 chunk blocks x ~70 us. The warp-sum path writes the same scores (Strata: bit-identical).
- The adaptive tier runs on a thread every 4 windows beside the commit + draft (~2.3 ms); the join waits for the rest:
  ~4.4 ms a round, ~8.8 swaps a window whatever the interval (batch 4: every 8 kept 1.1 ms a window). Experts come from
  the mmapped GGUF (pageable); ROCclr pins a >= 1 MiB pageable source in place for each copy, likely most of the ~0.12 ms
  a swap (GPU_PINNED_MIN_XFER_SIZE=1000000 makes it stage through its own pinned buffers instead: batch 11).
- Batch 10 (base = ROWS1_MAX 2048 + LFUSE + ATTN_LANECELL=0: GPU 12.62 / 12.39 ms a window, 92.3 / 92.2 t/s):
  --mtp-q4 all **96.6** (draft 1.98 ms, acceptance 74% = base); --adapt-every 2 --adapt-swaps 48 95.2 (adapt join 0.83,
  hit 93.4%); --adapt-swaps 48 94.6 (0.98, hit 92.7%); STRATA_QFUSE=1 93.4 (GPU = base); --adapt-decay 0.85 93.2.

- Batch 11 (stopped part way on request; base = batch 10 base + --mtp-q4 all): base 94.3 t/s (20.10 ms a window: GPU
  12.38, host 2.81, draft 1.94, adapt 1.23, hit 93.6%, acceptance 74%); **--adapt-every 2 --adapt-swaps 48 95.4** (19.63
  ms, adapt 0.79, hit 93.8%); the same + GPU_PINNED_MIN_XFER_SIZE=1000000 93.4 (adapt 0.71, GPU 12.24, host 3.38: host
  noise, worth a rerun); --adapt-every 1 --adapt-swaps 24 83.6 (adapt 0.60 but hit 92.3%, VRAM guard trip). Every later
  arm was wrecked by the desktop (VRAM 3.4-4.0 GB, Discord/Cider/Steam): z-xfer, z-ev2s32, z-base2, z-ev2b are void.

## ChatGPT desktop (Codex) as a client (2026-12-06 night)

Path: ChatGPT desktop (Codex app-server) -> opencodex proxy (127.0.0.1:10100, ~/.opencodex/config.json, provider
`llama.cpp`, adapter openai-chat) -> Strata server :8080 as Chat Completions. Codex reads the model list from
~/.codex/opencodex-catalog.json (written by `ocx sync`).
- Tool calls printed as text (`<tool_call><function=exec_command>...`, `<function=clock__curr_time>`): the catalog gave
  Qwen `tool_mode: code_mode_only` (opencodex's default for routed models), so Codex declared one JavaScript `exec`
  tool and listed exec_command, clock__curr_time, ... only as nested tools to call inside it (`await tools.X()`). Qwen
  sometimes calls them directly; those names are not declared, so the server leaves the call as text (by design, see
  frontend.py OutputParser declared-only rule; its namespace__member aliases do not help since the tool is not declared
  at all). pi declares flat tools, so it never showed. Fix: `codexToolMode: "shell"` on opencodex's llama.cpp provider
  (opencodex's documented switch: Codex then declares top-level tools). `ocx provider apply` refused ("baseline is
  stale" with an unchanged snapshot) and `ocx config set` cannot address a key with a dot, so config.json was edited
  directly (backup config.json.bak-before-shell-toolmode; only that field changed; `ocx config validate` OK), then
  `ocx sync`: catalog tool_mode for llama.cpp/qwen4-35b-a3b now unset. Needs a ChatGPT desktop restart (its 2
  app-server processes keep the old catalog). Not yet seen working in the app.
- New chats re-read most of the prompt (2026-12-07 00:11, shell tool mode: prompt 25,858, cached 7,242, prompt_read
  6.4 s; before, code mode: cached 8,792). First guess (the per-chat folder in `<app-context>`) was only half of it.
  The real cause: a new chat resumes only from a saved checkpoint, and the one every chat shares is the ROOT, taken at
  the first turn boundary of a prompt read from token 0 (generate.cpp, PR #65). Qwen4's template opens with its own
  system turn (`Reasoning effort is set to X.` + the tools) and renders the client's system message as the NEXT turn,
  so the root holds the tools only (7,242 tokens = the cached count; code mode's longer tool text gave 8,792). Codex's
  5,208-token base instructions and its three leading developer messages (`<app-context>` 10,392 tokens, multi_agent
  role 522, mode 52; real tokenizer) were read again by every new chat, with or without the folder.
  Codex's message order (rollout 00-12-00): system (base instructions), developer `<app-context>` (folder at char 7,355,
  plus other chats' folders as memory headings `#### <home>/Documents/Codex/2026-10-31/wh`, ...), developer
  multi_agent_role, developer multi_agent_mode, user AGENTS.md (ends with `<environment_context>`: `<cwd>` = the
  folder), developer time context, user text. opencodex sends developer as role system for qwen4-35b-a3b (its
  leadingSystemTemplate regex covers only Qwen3.8 Flash-Next / 27B / OrcaSAQ ids, which would get role user).
  Fix, two opt-in switches, both on in the launcher:
  1. STRATA_CACHE_ROOT_SYSTEM=1 (engine, generate.cpp root search): the root is the end of the prompt's LEADING system
     turns (a boundary whose next token is the prompt's own opening role token is skipped). Off = the first boundary.
  2. STRATA_HOIST_CHAT_DIR=1 (server, frontend.py hoist_chat_dirs, used by openai_to_messages and
     responses.input_messages): each Codex chat folder in a system/developer message becomes $CHAT_DIR ($CHAT_DIR_2, ...
     one naming per request), the leading system/developer messages join one system message (join_leading_system, the
     rule the Responses route already had, now shared), and a user message right after it says
     `($CHAT_DIR above is this chat's folder: <path>)`. User messages are never rewritten. Off, no folder, or a text
     that already says $CHAT_DIR = unchanged.
  Offline check (scratchpad rootcheck.py: the two real chats through openai_to_messages, the pack's template and
  tokenizer, a 3,604-token stand-in tool list): hoist on, the prompts agree for 19,632 tokens and the root sits at
  19,599, so a new chat re-reads ~2.1k of 21.7k; hoist off, the system-end root is 8,817 (agree 10,457). With the real
  7,242-token tool turn that means ~23.2k of ~25.9k cached instead of 7,242. Tests: serve/test_hoist_chat_dir.py (6).
  Parking is unchanged (a pin= was the other way, but a request resuming exactly at a pin does not park the chat it
  displaces, so switching back to an older Codex chat would re-read it). Deployed: private control copy
  ~/.local/share/strata-rx9060/control-0.1.75.0 (installed 0.1.75.0 + the patched frontend.py / responses.py, which
  were byte-identical to repo HEAD), serve.sh's CTRL defaults to it.
  Engine binary: build-q4opt/strata.root (rebuilt build-q4opt/strata: only generate.cpp recompiled; strata.rows kept),
  the launcher's EXE default. Measured 2026-12-07 00:29 through the launcher (launch-check.sh codex-root2 "codexnew":
  the two newest real rollouts replayed, stand-in tool list, so 22.4k-token prompts instead of the real ~25.9k):
  chat A new 22,406 read in 9.8 s (2,291 t/s, 9.9 s total); chat B new 20,295 reused + 2,121 read, 1.7 s total
  (was: 7,242 reused, 6.9 s on the real server); chat A's 2nd turn after B: restored from the park in 26 ms, 22,414
  reused + 24 read, 0.4 s total. serve tests: all pass but test_telemetry_adl::test_reader_choice (pre-existing).
  sbench.py has the `codexnew` suite for this; chat() now takes `extra` (request fields such as tools).

## Day 2026-12-07 (user: "continue making TTFT, prefill and decode speeds better")

- Baseline c1-base (04:02, launcher as is, VISION=0, timing lines on, THP defrag never, first requests after a start,
  trunk not pre-read): story 25,488-token prompt 1963 t/s (13.0 s), 3000 tokens at 79.4 t/s (printed pause 9.5 s = real
  ~4.75 s; decode waited 7.8 s in 16,559 file-tier fetches; 20.50 ms a window, GPU-reach 15.04, draft 2.05, 1.63 tokens
  a window); follow-up 92.3 t/s (17.94 ms, GPU 13.42, draft 1.99, 1.66 tokens). Cold 3.8k / 16.8k / 30.3k: 1315 / 1837 /
  2157 t/s. The first request's file tier read 36 GB from the SSD (io prefetch 22.8 GB read ahead, 451 used, 3134 unused).
- The launcher's --prefill 32768 runs as 16384 ("prompt chunk 32768 -> 16384 tokens so its buffers fit in every expert
  cache": a 32k chunk would borrow more slots than the 7917-slot cache has), so 16.8k-32k prompts read in TWO equal
  chunks and dequantize every streamed expert twice. 16.8k: dequant 1203 ms (14.8%), gate/up 1871 (22.9%).
- Prefill phases at 25.5k (GPU 9118 ms): gate/up 13.6%, qsa attn 10.6%, hc write 10.4%, gemm down 8.1%, gdn 8.0%, qsa
  select 7.9%, dequant 6.3%, ple 5.1%, qsa proj 5.0%, hc up 4.4%, gdn conv+gates 3.9%, combine 3.2%, gdn out 3.1%, hc
  down 2.9%, gather 2.4%, router 2.0%.
- Batch 42 (batch42.sh): STRATA_SPEC_COUPLED=1 and + STRATA_SPEC_GUMBEL=1 (exact: the text depends on the seed only) vs
  base, story suite, A B C A B C, trunk pre-read (cat) before each arm. tokens a window | ms a window | t/s | GPU:
  base 1.678 | 19.05 | 88.1 | 14.44 and 1.676 | 17.73 | 94.5 | 13.35; coupled 1.593 | 17.54 | 90.8 | 12.80 and 1.565 |
  17.53 | 89.3 | 13.01; gumbel 1.643 | 18.00 | 91.3 and 1.587 | 18.58 | 85.4. Coupled drafts are kept more often (59% vs
  49% of those offered) but the min-p gate tests the SAMPLED token's q, so fewer are offered: fewer tokens a window.
  Dead end at min-p 0.25 (upstream found no gain either, DETAILS.md).
- Page cache matters for the first prompt: c1-base (no pre-read) 25.5k at 1963 t/s; batch 42's arms (trunk read with cat
  just before) 2581-2872 t/s on the same prompt. Batch 43 tests WARM=1 (new launcher switch: background idle-priority
  read of the trunk while the engine loads) and STRATA_IO_PREFETCH=0 from a dropped page cache.
- Batch 43 (cold start, files dropped): base arms collided with old run names (t-base1/2 exist from 12-06) and did
  not run. WARM=1 (4.0 s background read, done before ready): first 25.5k prompt 2028 / 2099 t/s, no better than
  c1-base's 1963. The engine needs ~7.5 GB of RAM beside the trunk's pages (RSS 15 GB: anon 2.6, mapped file 8.0,
  shmem 4.7 = pinned GTT incl. the 3.5 GB conversation cache), so the 15 GB trunk does not stay cached; the first
  prompt still read 31 GB from the SSD. The read time beyond the prefill timeline was 3.7 s (refill of the 4281 lent
  slots, most likely). STRATA_IO_PREFETCH=0: 2245 then 1948 t/s (19.6 GB from the SSD in the first, prefill GPU
  timeline 10.7 s vs 8.8, but only 0.7 s after it). Inconclusive: batch 44 runs it over a session, A B A B.
  WARM stays off (launcher switch kept, default 0).
- Pitfall: a wait loop `until ! pgrep -f "rx9060/batch43.sh"` matches its own bash command line and never ends.
- Fused int8 experts for GSQ (user, 04:20: "use Codex for writing the code"): Codex brief scratchpad
  codex-iqd-brief.md, report rx9060-iqd-REPORT.md. fused-downs.patch applied, then STRATA_PF_FUSED_IQD=1 (default off;
  the patch's default-on UD pairs now need it too): IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S downs behind the IQ gate/ups,
  39 of 40 layers (layer 1's IQ1_M gate/up stays FP16). Parity: STRATA_PF_UD_PARITY=1
  STRATA_PF_UD_PARITY_LAYERS=0,2,3,7,8,12,13,37 with --short-read 0. Binary build-q4opt/strata.iqd.
- Batch 45 (strata.iqd, warm page cache): parity (iqd-par, 4k prompt): 8 layers (0 2 3 7 8 12 13 37, every pair kind)
  a_rel_rms 7.8e-8..9.7e-8 against a double reference on the live int8 inputs, b_rel_rms 0.95-1.29% against the FP16
  path, bad_sums 0; "39 of 40 layers on the fused kernels and 1 on the FP16 path". A/B off/on/off/on, t/s: 4k
  1838 / 2463 / 1844 / 2512; 16.8k 2739 / 3203 / 2655 / 2842; 30k 2941 / 3202 / 3065 / 3134; 25.5k 3010 / 3128 / 3030 /
  3223; follow-up chunks (0.8-1.5k) 882 / 1841 / 1369 / 1533. Decode 95.4 / 93.9 / 94.9 / 95.7 (unchanged). At 25.5k the
  expert phases cost the same (off: gather 228 + dequant 306 + gate/up 875 + down 517; on: 44 + 13 + 1873 + 16 ms), so
  the gain is the per-chunk dequant and gather: biggest on short chunks. Quality (iqd-q, iqd-q2): smoke coherent,
  refuse 3/3 answered, 105.5k needle fill 3171 t/s and 3/3 (sbench's deep check read only the first 200 characters of
  the answer: fixed to the whole reply). **In the launcher** (EXE strata.iqd, STRATA_PF_FUSED_IQD=1). Through the
  launcher with pictures (l-iqd-vis): smoke OK, newspaper OK, screenshot "Android Studio", image prompts 850-877 t/s
  (were 260-410).
- Batch 46 (strata.root traces, story at 25-28k): STRATA_MTP_PROFILE: round graph 1.257 ms (embed+fc_emb 0.435, head
  gemv 0.166, attention 0.135), step graph 0.729 ms (head gemv 0.158, attention 0.129); draft wall 1.97 ms a round.
  Decode timing: 17.33 ms a window = verify 15.26 (GPU-reach wait 13.14) + draft 2.02; 1.71 tokens a window. The trace
  explains the 0.435: the round starts while `gdn_step_commit_layers_kernel` (425 us, 30 fp32 GDN states of 2 MiB read
  and written: at bandwidth) still runs, and its first RMS norm (norm<1024>, 1024-thread blocks) cannot be placed until
  a whole WGP is free: it sits 42 -> 425 us and ends with the commit. The drafter stream is already at the highest
  priority on gfx12 (STRATA_MTP_HIP_PRIO), which does not help a block that needs a whole WGP. Codex task (brief
  codex-cmt): STRATA_GDN_COMMIT_BLOCKS=N (the commit as a persistent grid of N blocks, bitwise, gdn_parity) and
  STRATA_MTP_NORM256=1 (the drafter's wide norms at 256 threads, drafts only). Possible gain ~0.38 ms a window (~2%).
  Other costs a window (rocprof, inflated ~1.4x by the tracer): LM head Q6_K ~1.4 ms (at bandwidth), hc reads ~2.1 ms,
  shared expert ~23 us a layer (9 gate+up, 1.3 swiglu_quantize, 6.6 down, 3 gaps), ~16 kernels a GDN layer at ~3.2 us
  gaps each. Draft head 40,525 ids Q4_0 = 46.7 MB: 171 us, at bandwidth.
- Batch 47 (--mtp-window 8192 / 4096 / 2048, stories at 25-28k, A B C A B C, winsum): draft 1.88 / 1.79 / 1.76 and
  1.90 / 1.78 / 1.75 ms a window, but ms a window 17.19 / 17.33 / 17.31 and 17.42 / 17.19 / 17.18, tokens a window
  1.651-1.697 with no order, t/s 96.1 / 95.7 / 98.0 and 96.4 / 97.1 / 94.7; host 0.46-0.48 at 2048 vs 0.28-0.35. The
  ~0.1 ms draft saving is inside the noise: dead end, the launcher keeps 8192.
- Batch 48 (strata.cmt = strata.iqd + STRATA_GDN_COMMIT_BLOCKS / STRATA_MTP_NORM256, Codex .reports/rx9060-cmt-REPORT.md;
  gdn_parity bitwise 112 cases incl. persistent grids 8-3841). Desktop busy (browser, Discord, gpu-screen-recorder): every
  arm had 1.5-7.5 s of driver pauses, ms a window 18.4-18.9 for most arms (batch 47: ~17.2-17.4). Winsum, round 1 / 2:
  base 18.72 / 18.91, COMMIT_BLOCKS=32 21.39 / 18.67, =64 18.48 / 18.36, =64 + NORM256 20.84 / 20.61,
  ROC_USE_FGS_KERNARG=0 18.71 / 18.39. NORM256 is worse in both rounds (GPU-reach 14.79 / 15.11 vs ~13.9-14.2, tokens a
  window 1.61 / 1.62 vs 1.67-1.69): dead end. ROC_SYSTEM_SCOPE_SIGNAL=0 hangs the engine at start (600 s, no ready): dead
  end. COMMIT_BLOCKS and FGS_KERNARG: nothing above this noise; batch 49 reads the draft round's stages directly.
- Batch 49 (strata.cmt, STRATA_MTP_PROFILE + DRAFT_TIMING, median of the 300-round lines): with COMMIT_BLOCKS=64 the
  round's first stage drops 0.43 -> 0.10 ms, but the wait moves to the next wide-block stages (hnorm+fc_hidden+add 0.06
  -> 0.14, hc-read attn 0.07 -> 0.23; at 128: 0.27 / 0.11) and the round total stays 1.23-1.27 (base) vs 1.31-1.33 (64);
  draft wall 2.01 / 2.06 / 2.32 ms (base / 64 / 128). Both the commit and the round's big reads (draft head 46.7 MB,
  attention) are bandwidth-bound, so overlapping them shares the same memory bus. Main story request, base vs 64, four
  pairs over batches 48-49: +0.52, +0.17, -0.49, -0.25 ms a window: noise. Dead end; the switches stay in the tree, off.
  What would pay: not moving the commit but removing its traffic (apply the kept rows inside the next window's
  gdn_step_norm, which reads the state anyway: 60 MB less a window, ~0.2 ms; touches checkpoints and rollback, not tried).
- Batch 44 (STRATA_IO_PREFETCH=0 vs the engine default, strata.iqd through the launcher, model files dropped from the
  page cache before each arm, A B A B; desktop busy, swap 9 GB used): first 25.5k prompt after the start, on: 1638 /
  1347 t/s (15.6 / 18.9 s, real pauses 6.1 / 9.3 s); off: 2682 / 2488 t/s (9.5 / 10.2 s, pauses 1.6 / 2.8 s). Minus the
  pauses: 9.5 / 9.6 s vs 7.9 / 7.4 s. Its follow-up chunk (1.1-2.3k new tokens): on 692 / 484 t/s, off 2200 / 1872.
  New 4k / 16k / 30k prompts afterwards and decode: same within noise (18.40 / 18.14 vs 17.80 / 18.87 ms a window).
  The read-ahead is upstream's default for machines with many experts on the file tier (0.06 CPU experts a layer-window
  here). **In the launcher** (STRATA_IO_PREFETCH=0; empty restores the default). Check through `qwen4`'s launcher with
  pictures (l-iopf-vis, cold): no "Linux defaults" read-ahead line, smoke OK, newspaper OK, screenshot "Android Studio",
  image prompt 848 t/s; its first 25.5k prompt 1338 t/s with a 9.8 s pause (9.2 s without it; pictures loaded = ~6 GB
  less free RAM), follow-up 1990 t/s. Pauses dominate a cold first prompt on a busy desktop; idle, vmstat shows no
  migration, so they come with the engine's own reads under memory pressure.
- Batch 50 (strata.mlp, STRATA_MLP_FUSE 0 / 1 / 3, Codex .reports/rx9060-mlp-REPORT.md; verify_fuse_parity --mlp: 452 bitwise
  cases, 64 graph replays): the fused path never engaged (trace: no mlp_* kernels, 1038 kernels a window): its shared
  expert check requires STRATA_TSUM=0 and TSUM is a gfx12 default. The arms' differences were desktop noise.
- Batch 51 (TSUM=0 +- MLP_FUSE=3): with TSUM=0 it engages (trace: mlp_router_pair + mlp_down kernels, 883 kernels a
  window vs ~1040), but every arm had 1.2-5.6 s of driver pauses: no ranking possible. New method from here on:
  sbench suite `storyn` (the 27k prefix read once, then STORY_N=10 story requests of 500 tokens on it) and winmed.py
  (per-request medians of ms a window; LAST=10 keeps the story requests): pauses hit a few samples, not the arm.
- Batch 52 (draft-head subset, storyn medians, A B C A B C; quartiles within ~0.1-0.3 ms): 40.5k ids 17.46 / 17.40 ms a
  window, ids < 30k 17.40 / 17.30, ids < 20k 17.27 / 17.31 (draft 1.90 -> 1.83 -> 1.75); tokens a window unchanged at
  depth. Short code + prose prompts: 1.77 / 1.81 tokens a window (40.5k) vs 1.70-1.72 (30k, 20k), 103 vs ~99 t/s.
  Dead end: -0.1 ms at depth costs ~4% on code. The launcher keeps draft_vocab_en.bin (DRAFT_VOCAB=FILE overrides).
- Batch 53 (strata.mlp, storyn medians, A B C A B C): default (TSUM on) 17.47 / 17.84 ms a window, all 17.65; TSUM=0
  17.99 / 18.07, all 18.02; TSUM=0 + MLP_FUSE=3 17.80 / 18.07, all 17.90. The fusion (~160 fewer launches a window)
  buys ~0.1 ms and needs TSUM off, which costs ~0.37: dead end as built (a TSUM-compatible version would be worth
  ~0.1 ms, <1%). Lesson: dependent-launch gaps cost far less than the 2.3 us x 1050 estimate; the window is mostly
  bandwidth-bound reads. Wins now need fewer bytes (or more tokens a window), not fewer launches.
- Prompt trace (pf-trace, strata.iqd, 25,474-token prompt, chunks of 16,384, kernel busy 7,263 ms): hipBLASLt
  Cijk HSS MT128x128x32 (dense projections, FP16 in / FP32 out) 1,301 ms 17.9% (675 calls, 1.93 ms each; by a FLOP count of
  ~1.3B dense params x 2 x 25.5k = ~66 TFLOP, near this card's ~50 TFLOPS FP16 peak: only int8 WMMA (2x) would beat it);
  prompt_attn_wmma_kernel 927 ms 12.8% (20 calls, 46 ms each); gr_write_norm_rs_kernel 636 ms 8.8% (156 calls, 4.08 ms
  = ~1.2 GB each at ~290 GB/s: at bandwidth); block_scores_kernel 567 ms 7.8% (1000 calls); native_w11 (fused int8
  experts) ~1,745 ms 24% over its type instances; gr_upmix_kernel 388 ms 5.3%; moe_combine4_kernel 290 ms 4.0% (at
  bandwidth); Cijk BSS MT64x64 261 ms 3.6%; gdn_w12_scan 175 ms; gdn_conv_l2 127 ms; block_topk 108 ms;
  __amd_rocclr_fillBufferAligned 85 ms (383 memsets, 220 us each).
- Batch 54 (prompt chunk size, launcher 16,384 vs --prefill 8192 / 4096, suites cold + storyn, A B C A B C): cold
  4k / 16k / 30k prompts (t/s) pc16 2478 / 1502 (6.3 s pause) / 2658, then 1385 (1.3 s pause) / 2396 / 3312; pc8 2518 /
  2975 / 2908, then 2520 / 3081 / 3191; pc4 2540 / 3102 / 3104, then 2533 / 3130 / 3086. The 25.5k story prefix: pc16
  3127 / 3270, pc8 2859 / 3228, pc4 3058 / 3047. storyn decode medians: pc16 17.62 ms a window, pc8 17.48, pc4 17.49
  (tokens a window 1.68-1.71 all). Smaller chunks are not slower at 4k-30k and decode after them is ~0.1 ms a window
  faster (fewer expert-cache slots lent to the prompt); pauses blur the pc16 arms. Batch 55 checks 105k and a cold start.
- Batch 55 (chunk size at depth and cold, A B C A B C then A B A B): 105.5k needle fill, GPU timeline 16k chunks 30.78 /
  30.75 s (3359 / 3361 t/s), 8k 31.87 / 34.13 s (one 1.5 s pause), 4k 33.59 / 34.32 s; needles 3/3 everywhere. Cold
  start (model files dropped from the page cache), first 25.5k story prompt: 16k 1778 / 1568 t/s (pauses 6.1 / 8.1 s), 4k
  984 / 1300 t/s (pauses 17.3 / 11.4 s). Dead end: the launcher keeps 16k chunks. Batch 54's pause pattern was chance.
  What the pauses follow (sbench's per-request vmstat): swap-outs. pc161's 16.8k request swapped out 380k pages (1.5 GB)
  and paused 6.3 s; pc41's requests swapped out ~1-3k pages and never paused. The desktop has 11 GB in swap, ~11-19 GB
  available; a cold start reads 7-8 GB of experts into the page cache. The engine's GPU-visible host memory (970 MiB
  embedding, 2.58 GiB pinned KV, the mmapped GGUF) is invalidated when Linux reclaims or moves pages, and the driver
  stops the queues while it revalidates. Not an engine knob: fewer apps open, or (user's call, not done) system memory
  settings. compaction_proactiveness is already 0, THP defrag never, khugepaged collapses are rare (898 total).
- Batch 56 (prompt switches the engine leaves off on gfx1200, none in these notes before; suites cold + deep, A B C D
  A B C D; per-phase GPU ms because pauses land in whichever phase they hit). 16.8k / 30k / 105.5k:
  STRATA_SELECT_ALT_MIN_TOKENS=0 (the matrix-core block scorer at every length; the gfx12 default uses it only past
  28,672 tokens of reach): qsa select 300 -> 107, 880 -> 315, 3792 / 4145 -> 3145 / 3305 ms. Its kernel splits both
  operands into three bf16 parts (FP32-level accuracy, another summation order: near-ties at the cutoff can flip).
  STRATA_PA_FAST=1 (prompt attention with single FP16 q and p): qsa attn 603 -> 497, 1110 -> 910, 3980 -> 3273 ms
  (-18%, ~2.3% of the prompt). STRATA_PF_GEMM=1 + PF_PAD=1 (Strata's own FP16 WMMA GEMM for the dense projections): gdn
  out proj 178 -> 138 / 347 -> 240 / 1220 -> 834 but the gdn phase's projections +95 / +165 / +600 and router+shared
  +36 / +60 / +205: net loss, dead end. Needles 3/3 in every deep arm.
- Prompt attention parity (qsa_prompt_attn_parity, now also built on HIP: engine/cmake/strata_gpu_engine.cmake, int8
  KV, 2048 queries): error vs FP64 at 32k / 131k context default 2.86e-6 / 2.79e-6, PA_FAST 2.05e-3 / 2.23e-3 (output
  scale ~3.2; ~7e-4 of scale, FP16 rounding, ~1000x the default, the precision of an ordinary FP16 flash attention
  such as llama.cpp's); kernel time 7.68 -> 6.53 ms a chunk. Not a default without the user's OK: offered as an option.
- Batch 57 (quality + decode of batch 56's wins; arms ref, ALT_MIN=0 (sel), sel + PA_FAST, A B C A B C; kl, cold,
  storyn): klsrv first-token KL vs ref1: ref2 0.00000 (run-to-run, bitwise), sel mean 0.066 (median 0, max 0.69,
  top-1 22/24: most prompts unchanged, the scorer only moves near-ties at the cutoff), sel+PA_FAST 0.429 (median 0.14,
  max 2.17, top-1 17/24: in the 0.3-0.45 band every non-bitwise prompt change lands in). storyn decode medians: ref
  17.59 ms a window, sel 17.59, sel+PA 17.44 (tokens a window 1.67-1.69): unchanged. Prompts (GPU timeline, warm):
  16.8k ref 5452 (one paused run 6867), sel 4748 / 4867, sel+PA 4689 / 4470; 30k ref 8886, sel 8447 / 8050, sel+PA
  7788 / 7916 ms. **In the launcher: STRATA_SELECT_ALT_MIN_TOKENS=0** (empty restores the default); PA_FAST is
  documented there as an opt-in (STRATA_PA_FAST=1 qwen4). Check through the launcher with pictures (l-sel-vis): smoke
  OK, newspaper OK, screenshot "Android Studio", QSA select 111 ms at 16.8k and 315 at 30k, 30k prompt 3484 t/s.
- Batch 58 (fused prompt experts' blocks per WGP on this 32-CU card; upstream measured its gfx12 rule on the 64-CU
  R9700; cold + deep, A B C D A B C D): gemm gate/up phase at 16.8k / 30k / 105.5k, default 1277 / 2187 / 7649 ms (a
  second default run 1628 / 2625 / 9130 with 685 ms of copy waits: desktop), STRATA_PF_OCC_W=3 1303-1322 / 2212-2217 /
  7733-7739, OCC_W=6 1299-1303 / 2171-2173 / 7593, STRATA_PF_OCC=4 (downs) 1537-1558 / 2485-2499 / 8715-8722. Dead end:
  OCC_W moves it <1%, OCC=4 is +14%; upstream's rule fits.
- Draft phase in the decode trace (p-trace, one window at 27k under rocprofv3): the commit (420-440 us) with the draft's
  first graph beside it (its first norm waits for the commit: 340-370 us of wall, not work), the first graph ends at
  ~0.9-1.3 ms, a 70-100 us host gap, the second draft step (52 kernels, ~0.8 ms), a 180-210 us host gap, then the
  verify (940 kernels). Host gaps ~0.3 ms a window (<2%); the draft steps run at ~2x their bandwidth floor.
- Batch 59 (--lookup-chain K: after the MTP's 3 drafts, up to K drafts copied from a >= 3-token context match;
  verification exact; new sbench suite `edit`: 4 files of 120-200 lines from terminal/serve, "add a comment above every
  function, reply with the whole file", greedy, thinking off; A B C A B C): edits off 170.7 / 189.3 t/s (4.0 tokens a
  window at 21.5 ms), K=3 199.9 / 206.8 (5.7 at 28.8 ms), K=6 193.7 / 213.2 (5.4 at 26.7 ms): +13%. Stories at 27k
  (storyn): off 17.49 / 17.54 ms a window (1.695 / 1.705 tokens), K=3 17.88 / 17.70 (1.74 / 1.715), K=6 17.65 / 17.42
  (1.705 / 1.68); per-request t/s medians off 97.3 / 97.3, K=3 94.8 / 96.3, K=6 96.2 / 95.2: -0.5..-1.5%. The MTP alone
  already takes 94% of its drafts on copied code; the extra drafts pull in more experts per window, so the gain is
  modest. Batch 60 checks apply_patch-style diffs (how Codex edits) before deciding.
- Batch 60 (--lookup-chain 6 vs off, new sbench suite `patch`: the same change as an apply_patch diff, REPS=2, A B A
  B): off 135.6 / 152.1 t/s (2.6 tokens a window at 19.05 ms), K=6 138.3 / 152.1 (3.1 at 21.02 ms): +0-2%. The model
  wrote one-line-context hunks, so little of a diff copies the prompt. Not a default (prose pays ~1%): documented in
  the launcher as an opt-in for whole-file rewrites (qwen4 --lookup-chain 6).
- Batch 61 (decode at depth: storyn on a ~105k prefix, STORY_CTX=105000 STORY_N=6, A B C A B C): the decode block
  scorer (block_scores_multi_kernel) vs its bit-exact alternatives. Default 18.70 / 18.96 ms a window (GPU 14.23 /
  14.26), STRATA_QSA_ROWS=1 18.40 / 18.25 (GPU 13.94 / 13.86): -0.48 ms, -2.6%; STRATA_SCORES_HALVE=1 18.84 / 19.98
  (worse). Batch 62 checks QSA_ROWS at 27k and short prompts.
- Batch 62 (STRATA_QSA_ROWS=1 at 27k and short prompts, A B A B): storyn 17.48 (default) vs 17.52 ms a window; decode
  suite medians prose / code / chat 110.2 / 138.9 / 114.8 t/s with it, the default within noise. Greedy replies cannot
  prove the bits here: two default runs already differ (CPU-side expert misses move run to run). **In the launcher:
  STRATA_QSA_ROWS=1.** Check through the launcher (l-rows-vis, DEEP=250000): smoke OK, newspaper OK, screenshot
  "Android Studio", 238,831-token needle fill 3041 t/s, needles 3/3, its 256-token answer 100.6 t/s (21.38 ms a
  window, 2.15 tokens a window, GPU-reach 15.86 ms, draft 2.35). The launcher header's numbers were refreshed.
- Decode trace at depth (dtrace105: rocprofv3, storyn on a 105k prefix, STORY_N=2, current launcher; vs p-trace at
  27k; 150 windows each): same-shape kernels take the same time per call at both depths (dense GEMVs, experts, hc
  reads, LM head 1.36 ms a call). What grows: block scores 238 us a window (block_scores_multi_kernel, 26.8 us a call)
  -> 506 (block_scores_rows_kernel, ~50 us a call: it reads the FP32 pooled keys, 13 MB a layer at 105k, near
  bandwidth), top-k 360 -> 590 us (block_topk_wide_kernel, 36.5 -> 59.3 us a call, one workgroup per query: 2-4 of 32
  CUs busy). Attention (attn_chunk_kernel) ~950 us a window at both. Select = 6% of a window at 105k, ~12% at 239k.
  Queued for Codex: a multi-workgroup top-k for HIP decode windows (STRATA_TOPK_SPLIT_HIP, codex-topk-brief.md; the CUDA
  split / multi / cluster kernels exist but are compiled out on HIP). BF16 pooled keys would halve the scores' bytes
  but move the selection: the user's call.
- Batch 63 (decode attention variants HIP runs when forced; storyn 27k, A B C A B C): default 17.64 / 17.29 ms a
  window (GPU 13.23 / 13.18), STRATA_ATTN_PRE75=1 (PR #540's chunk kernel, documented as the default kernel's partials
  bit for bit; default only on gfx103x) 16.96 / 16.98 (GPU 12.96 / 12.96): -0.32 ms, -1.9%; STRATA_ATTN_V3=1 18.40 /
  17.36 (no gain). Tokens a window unchanged. No HIP parity program compares PRE75 with the default kernel; batch 64
  checks decode KL against the run-to-run floor.
- Batch 64 (STRATA_ATTN_PRE75=1 decode quality, kldec: 12 prompts x 200 greedy tokens; A B A B): default vs default
  8/12 replies identical, KL mean 0.00115; default vs PRE75 0/12 and 1/12 identical, KL 0.0088 / 0.0074, some replies
  parting at the first token; PRE75 vs PRE75 0/12, KL 0.0128. So on gfx1200 it is neither bit-identical to the
  default (as its comment says for other cards) nor deterministic run to run: likely a race in its wave32 path here.
  Rejected despite -1.9% a window.
- FP16 indexer keys check (STRATA_IDX_FP16_CHECK=1, a 30k prompt: the selection redone with the pooled keys rounded
  to FP16): 233,457 of 284,020 selections identical; where the selection is sparse, 99.977% of selected cells shared.
  So FP16 pooled keys are a rounding-level selection change; for the decode scorer (bandwidth-bound on FP32 keys at
  depth) they would save ~0.25 ms a window at 105k, ~0.55 at 239k. Candidate, not queued (needs an FP16 mirror kept
  in step with the FP32 keys, or the user's OK to store them as FP16).
- Batch 65 (hipBLASLt GEMM shapes; gfx12 uses no hipBLASLt table by default, so the prompt's FP16 / BF16 GEMMs ran on
  plain hipBLAS's own choice; this card's hipBLASLt is 1.4.1 = 100401 with ROCm 7.14.1, and the only gfx1200 table in
  terminal/tools/hip is for 100202). A one-row table with STRATA_HIPBLASLT_VERBOSE=1 printed every shape: 19 (dtype, N,
  K, ldy), e.g. f16 8192x2048 (qkv), 4096x2048 (z), 2048x4096 (ssm_out / attn_output), 2048x512 and 1024x2048 (shared
  expert), bf16 256x8192 and 8192x256 (hc read), bf16 8192x2048, 256x2048 (router). build-q4opt/tune_hipblaslt (new
  build of the existing target) over 17 of them at T = 128, 512, 2048, 4096, 9000, 16384 (102 cases, 70 s): per GEMM at
  T = 16384 hipBLAS -> best hipBLASLt solution: ssm_out 6.59 -> 4.20 ms (1.57x; 1.69-1.79x at 512-9000), z 4.68 ->
  3.81, qkv 8.74 -> 8.22, hc down (bf16 256x8192) 3.47 -> 1.63 (2.13x), shared down 0.89 -> 0.64; shared gate/up and
  bf16 512x2048 within 3% (left out of the table: no row = hipBLAS as before). Every chosen kernel accumulates in FP32
  without split-K (GSU1, SK0); outputs 0 to 2.3e-6 relative from hipBLAS's. Table: rx9060/gfx1200-hipblaslt-100401.txt
  (90 rows).
- Batch 66 (the table vs no table, suites kl cold deep, A B A B; GPU timeline, warm): 3.8k 1413 / 1640 -> 1177 / 1177
  ms, 16.8k 4620 / 4801 -> 4412 / 4439, 30k 8981 / 7985 -> 7599 / 7596, 105.5k 31031 / 29848 -> 29069 / 28514. Phases at
  30k: gdn out proj 349 / 382 -> 221 / 218, hc read down+silu 299 / 292 -> 209 / 208, qsa proj 379 / 372 -> 326 / 320,
  gdn 795 / 785 -> 710 / 698, router+shared 221 / 209 -> 190 / 192; at 105.5k gdn out proj 1227 -> 761, down+silu 1018 ->
  725. Wall t/s 4k 2232 / 1992 -> 2601 / 2635, 16.8k 3325 / 3220 -> 3438 / 3459, 30k 2955 (1.3 s paused) / 3462 -> 3664 /
  3634, 105.5k 3312 / 3458 -> 3545 / 3613. Needles 3/3 in every arm. First-token KL 0.428 (median 0.246, top-1 20/24):
  the band any non-bitwise prompt change lands in (batch 23-28 finding); judged by its per-op error (summation order
  only), as UPMIX and ALT_MIN were. **In the launcher: STRATA_HIPBLASLT_TUNING=rx9060/gfx1200-hipblaslt-100401.txt**
  (empty turns it off; the engine refuses it under another hipBLASLt version). Check through the launcher with
  pictures (l-lt-vis): table loaded (90 rows), smoke OK, newspaper OK, screenshot "Android Studio", prompts 3.8k 2641
  t/s, 16.8k 3472, 30k 3671. The int8 dense brief (codex-di8) now names the table's times as the bar to beat.
- Batch 67 (the launcher's 6-bucket table vs one calibrated at 14 token buckets 64-16384, 210 rows; kl + cold, A B A
  B): the GEMM phases (gdn, gdn out proj, qsa proj, router+shared, hc down+silu) summed over the 23 kl prompts of
  0.7-8k tokens 4882 / 4874 ms (6) vs 4833 / 4803 (14): -1.2% of those phases, ~0.2% of a prompt; 16.8k and 30k the
  same. Whole-prompt GPU totals swung 24.8-32.5 s between identical arms (desktop), the GEMM phases by <1%: compare
  phases, not totals, for GEMM changes. The finer table is not kept.
- Batch 68 (Codex int8 dense prompt GEMMs, build-q4opt/strata.di8, .reports/rx9060-di8-REPORT.md; STRATA_PF_DENSE_I8=1 times
  both paths per shape on first use and keeps int8 only if >3% faster). Standalone build-q4opt/hip_dense_i8: parity
  passes for Q4_K / Q5_K / Q6_K / IQ4_XS / Q8_0 at T=67, beta 0 and 1 (a_rel_rms 6.6e-8 to 1.06e-7 vs a scalar double
  reference). --bench against the hipBLASLt table: int8 loses everywhere, 1.7-2.7x slower. T=16384: qkv (8192x2048)
  FP16 8.3 ms vs int8 13.6 (IQ4_XS) to 17.7 (Q5_K); z 3.7 vs 7.2-9.4; out (2048x4096) 3.8 vs 7.7-9.9; shared down 0.57 vs
  1.38. The int8 tile (the expert kernel's 128 x 64 tile on dense rows) reaches ~40 int8 TOPS; the tuned FP16 GEMM ~66
  TFLOPS. Dead end as built: with its own timing check the engine would keep FP16 at every shape, so no server A/B was
  run. Worth revisiting only if the shared int8 tile gets much faster (the w11 task works on that tile).
- Codex w11 (.reports/rx9060-w11-REPORT.md, build-q4opt/strata.w11, STRATA_PF_W11_V2=1, off by default): the fused int8 prompt
  experts as a new kernel (native_w11_v2.cu: 64 weight rows x up to 128 tokens a workgroup, a whole 256-value block
  decoded per row, fragment-ordered LDS, up to 8 groups per expert). Its thread traces: the old down ran 3.85 waves a
  SIMD (now 8.97), LDS instructions per WMMA 2.2 -> 1.3. Standalone (16,384 tokens, skewed routing): IQ3_XXS gate/up
  33.1 -> 49.9 int8 TOPS, down 24.9 -> 44.2; IQ3_S 32.1 -> 47.5 and 24.0 -> 43.4; IQ2 types 1.3-1.7x. Bitwise: all
  synthetic outputs identical, UD_PARITY bad_sums 0, a 16k prompt's 248,320 first-token logits byte for byte. Its 16k
  one-shot: routed expert kernels 1,114.7 -> 759.3 ms (-31.9%), whole prefill -4.1%. rocprofv3 counters SQ_INSTS_* read
  zero on ROCm 7.14.1 (thread traces work).
- Codex topk (.reports/rx9060-topk-REPORT.md, build-q4opt/strata.topk = strata.w11's tree + this, STRATA_TOPK_SPLIT_HIP=1, off
  by default): the compute-6.x multi-workgroup QSA top-k ported to gfx1200 decode windows (1-4 queries; 32 workgroups a
  query, 24 for 4; scratch sized before graph capture). Same 2,051 ids in the same order in all 144 captured-graph
  comparisons (738,360 ids; random, tied and all-equal scores, tails). Per call wide -> split, 4 queries: 27k 47.8 ->
  27.4 us, 105k 73.0 -> 33.6, 239k 105.2 -> 41.8 (x 10 QSA layers a window: ~0.2 / 0.4 / 0.6 ms). Batch 69 measures both.
- Batch 69 (strata.topk + STRATA_PF_W11_V2=1 + STRATA_TOPK_SPLIT_HIP=1 vs the launcher (strata.iqd + table); kl cold
  deep A B A B, then storyn on a 105k prefix A B A B). Expert phase (gemm gate/up, GPU ms): 3.8k 343 / 364 -> 259 / 257,
  16.8k 1301 / 1676 -> 907 / 923, 30k 2567 / 2196 -> 1811 / 1933, 105.5k 7687 / 7665 -> 5512 / 6843 (-11..-30%). Whole
  prompts swung with desktop stalls in other phases (hc write, ple, down+silu spikes): 3.8k 1212 / 1216 -> 1113 / 1117,
  105.5k 28.9 / 28.9 -> 27.3 / 29.0 s. Decode at 105k (winmed): 19.21 / 18.98 -> 18.41 / 18.32 ms a window, GPU 14.28 /
  13.91 -> 13.58 / 13.59, tokens a window 1.63-1.70 both, per-request 84.8 / 89.3 -> 92.6 / 91.7 t/s. Needles 3/3 in all
  four deep arms. First-token KL 0.0070 (median 0.0006, top-1 24/24), not 0: batch 70.
- Batch 70 (kl only, each vs wt-base1): the launcher again 0.0067 (median 0.00016, max 0.094), strata.topk with no
  switch 0.0070, W11_V2 only 0.0073 (top-1 23/24), TOPK_SPLIT_HIP only 0.0070; all share the max 0.094 prompt. So the
  kl run-to-run floor is ~0.007 now (it was exactly 0 in batch 57, before the hipBLASLt table; not run down), and
  neither switch moves anything above it. **In the launcher: EXE build-q4opt/strata.topk, STRATA_PF_W11_V2=1,
  STRATA_TOPK_SPLIT_HIP=1** (=0 turns each off). Check through the launcher with pictures (l-wt-vis): strata.topk ran,
  smoke OK, newspaper OK, screenshot "Android Studio", expert phase 253 / 907 / 1657 ms at 3.8k / 16.8k / 30k (switch
  on); wall 2757 / 2844 / 2875 t/s with a 1.3 s pause at 16.8k and stalls in hc write (1760 vs ~460 ms): desktop.

- Batch 71-80 (43,625 new tokens from cold files, RX 9060 XT, GSQ IQ3_XXS, vision on): recommend only
  `export HSA_USERPTR_FOR_PAGED_MEM=0` for the existing launcher. Four cold starts at 11.72-12.98 s vs 12.43-17.77 s
  off (medians 12.36 vs 13.05 s). Real driver pauses 0.007-0.320 vs 0.437-5.963 s. Warm median 11.44 s both.
  Layer-ahead saved 0.30 / 1.63 s; lazy park saved 1.12 GiB at ready and 0.37 / 0.95 s, inside desktop timing noise.
  Startup was included in the old first-request I/O counter. The new counters start at POST. Trim, prime, explicit
  host locks and the 512 MiB cap are on the do-not-retry list above. The completed individual switches matched
  16k first logits byte for byte and passed deep 3/3. Batch 80 combined ROCm + layer-ahead: off/on/off 37.84/11.76/15.03 s;
  final on arm stopped mid-run, void. Combined deep and the separate cold single-chunk 16k checks were not run.
  Launcher untouched. [Report and per-arm measurements](../.reports/rx9060-cold-REPORT.md).

- Launcher (2026-12-07 evening): HSA_USERPTR_FOR_PAGED_MEM=0 added per .reports/rx9060-cold-REPORT.md (cold 43.6k median
  13.05 -> 12.36 s, driver pauses mostly gone, logits byte-identical). Check l-userptr-vis: ready 8 s, smoke OK,
  newspaper OK, screenshot "Android Studio", decode 108.7 t/s. STRATA_COLD_* switches stay off (inside the noise).

## Real-use check 2026-12-08 (user: "check for any issues with inconsistent decoding, caching, and cold prefills")

Source: the launcher's own engine.log (~/.local/state/strata-rx9060/engine.log): 1,767 requests over 20 starts,
2026-12-06 17:54 to 2026-12-08 16:46. No new runs. Since 2026-12-07 19:28 the launcher ran strata.topk with
HSA_USERPTR_FOR_PAGED_MEM=0. The overnight client (2026-12-08 01:49-06:55, 789 requests, chats up to 239k tokens) was pi
through opencodex (~/.opencodex/usage.jsonl: clientName pi).

Caching:
- **Bug (engine; upstream main 3f72fa282 has the same code):** generate.cpp park_source returns at "skip parking
  (snapshot N MiB exceeds available budget)" when make_room refuses, which is before the capture. So that snapshot never
  reaches the SSD tier (32 GiB, O_DIRECT). Only the RAM-floor refusal after a capture spills (spill_put). make_room
  refuses when the snapshot is bigger than the budget minus the parked conversation the request starts with (`held`).
  A pi chat past ~150k tokens has a 3.0-3.6 GB snapshot; the auto budget was 2560-4608 MiB (sized from free RAM at each
  start; 2560 at the 16:40 start, where no chat above ~2.5 GB could park at all). The log has 16 such skips. Each time a
  side request came between two turns, the chat re-read its whole prompt: 7 requests of 168-235k tokens, 61-95 s each,
  467 s in all (sessions 12-07 21:08 and 12-08 01:49). The SSD tier would have done it in ~3 s: the same log shows a
  240k-token image written in 1.9 s and read back in 1.3 s.
- The side requests are pi-hermes-memory's background review (every 10 turns or 15 tool calls; no
  ~/.pi/agent/hermes-memory-config.json, so llmModelOverride is unset and it runs on qwen4; reasoning off, 5-6 token
  replies). Its prompt is its own system prompt, the memory files and the whole transcript re-rendered
  (src/handlers/background-review.ts), so it is not append-only. Overnight, 58 of them re-read 8-70k tokens each, mostly
  reusing only the first 32,514 tokens: 2.0M tokens and 1004 s of prompt reading over five hours. They are also what
  pushed the main chat out (above). Client-side fixes, the user's call: llmModelOverride to a cloud model,
  reviewRecentMessages N, or a larger nudgeInterval.

Decode speed:
- 819 requests with 200+ generated tokens since 12-07 19:28. Undisturbed ones (printed driver pause under 300 ms and
  under 300 MB read from the SSD) have medians by depth: 40-60k 112, 60-100k 112, 100-150k 108, 150-200k 107, 200-260k
  95 t/s. 58% of requests were disturbed (479 of 819: pause only 72, SSD only 126, both 281) and ran 10-17 t/s below
  those medians at each depth. That added ~1,930 s (12.6%) to 15,331 s of decode.
- Cause is RAM, as before. The page cache drops expert pages of the mmapped GGUF, which the OS then reads again (21 GB
  on one 24k-token reply), and the driver pauses on swap-outs. 30 GB RAM, the desktop and the engine; zram swap 6-11 GB.
- Among undisturbed requests the spread follows draft acceptance: the slowest tenth accepted 0.66 of drafts (~82 t/s),
  the fastest tenth 0.80 (~139 t/s). That is content, not a fault.
- The printed pause is still summed over both GPUs (gpu_pause_time.hpp; the iGPU counts each eviction too), so the real
  pause is about half the printed figure. Fixed 12-08 (max over the GPUs; "Fixes 2026-12-08").

Cold first prompt:
- Since HSA_USERPTR_FOR_PAGED_MEM=0, 8 real starts with ~43.6k-token pi first prompts took 13.8-17.9 s (2437-3159 t/s)
  with printed pauses of 0-1.2 s (before: up to 20.8 s). The warm bench median is 11.44 s (.reports/rx9060-cold-REPORT.md).
  The rest follows SSD reads: 10.7 GB read -> 11.9 s, 13-16 GB -> 13.8-14.0 s, 23-25 GB -> 16.2-17.9 s. These counts
  include the start's own profile fill (~8 GB; the counter issue in the cold report). The untested lever is
  STRATA_COLD_AHEAD=1 on top of the ROCm setting: batch 80's second on arm was void.

Greedy text differs run to run:
- Batch 70's same-config kl runs (wk-base, wk-bin and wt-new1, each vs wt-base1) split by prompt length: ~700-token
  prompts KL 0.015 (7 of 8 differ), ~2.7k 0.004 (3-5 of 8), ~5k 0.001 (5 of 8). Prompts of 2,304 tokens or less run on
  the engine's gfx12 CPU prompt share (its start line says first-token KL ~0.02 at 1K). Likely the rest: cache misses
  in decode windows (and a prompt's last few tokens) are computed on the CPU, which rounds differently from the GPU, and
  which experts miss depends on the cache state. Both are upstream defaults, not a bug. STRATA_PREFILL_CPU_SHARE=0 would
  keep short prompts on the GPU (not measured).

- Batch 81 (2026-12-08 17:04-17:10, runs/cold71/aheadhsaqueue.sh, strata.cold through the launcher, so
  HSA_USERPTR_FOR_PAGED_MEM=0 in every arm; model files dropped before each arm; A B A B A B): first cold 43.6k prompt,
  STRATA_COLD_AHEAD off 2612 / 3466 / 3577 t/s (pauses 1064 / 499 / 386 ms), on 3360 / 3563 / 3348 (251 / 144 / 163 ms);
  medians 3466 off vs 3360 on. Warm 3598-3840 all arms. Deep (on, 103.6k) 3744 t/s, needles 3/3. No gain once the ROCm
  setting is in: STRATA_COLD_AHEAD stays off (do-not-retry). The bench's cold prompt now runs within ~10% of warm; the
  slower real-use first prompts (13.8-17.9 s) come with less free RAM than the bench had.

Proposed (the user said "fix all of em", 2026-12-08; status in "Fixes 2026-12-08" below):
1. Engine: an over-budget snapshot is captured and handed to the SSD tier's background writer instead of dropped (a
   switch, default on in the launcher). Check: a 200k+ chat with a side request in between resumes from the SSD.
2. pi-hermes-memory: move its review off qwen4, or cap it (client setting).
3. gpu_pause_time.hpp: max over the GPUs, not the sum.
4. Finish batch 80 (HSA setting + STRATA_COLD_AHEAD=1) for the cold first prompt.

## Fixes 2026-12-08 (user: "fix all of em"; written by Claude directly, Codex was at 99% of its week)

1. **Over-budget park goes to the SSD tier** (engine/src/program/generate.cpp, park_source; switch
   STRATA_PARK_OVERSIZE_SPILL=1, off by default so the default path is unchanged). When make_room refuses a snapshot,
   the SSD tier is on, there is one stage, the guarded donor is not what blocks it, and the spill cost rule says the
   round trip beats a re-read, the snapshot is captured as usual (same RAM gate) and handed to the background writer
   instead of dropped. The next turn takes it back from the writer (still in RAM) or reads it from the SSD. Also
   ConversationCache::unguard() now clears guard_blocked(), which stayed true after a refusal and would have stopped
   the retry park after the caller takes the donor (only read right after a guarded park, so nothing else moves).
   Tests: conversation_cache_test 14409 checks (one new: the held donor no longer blocks), conversation_spill_test 150/0.
   - Batch 82 (rx9060/batch82.sh, 43.6k-token chat, --conversation-cache-mib 512 so its 727 MiB snapshot is over budget,
     a side request between turns): strata.topk "skip parking", next turn read all 43,704 tokens, 11.87 s wall.
     strata.spill + switch: "goes to the SSD tier", queued in 194 ms, written by the writer in 368-388 ms, next turn took
     it back from the writer in 0.2 ms, reused 43,684, read 25, 0.68 s wall. Auto budget (parks in RAM): 0.72 s.
     The KL line in batch 82 is not valid: each arm had a random tag and its own generated reply in the history.
   - Batch 82b (runs/batch82b.sh, the oversize suite with a fixed tag and a fixed reply): next turn reused 43,626, read
     55, 0.78-0.88 s in all three arms. First-token KL vs the chat parked in RAM: 0.038 and 0.009, RAM vs RAM 0.049
     (one prompt, top-1 same everywhere).
2. **Driver-pause line takes the largest GPU counter, not the sum** (engine/include/strata/core/gpu_pause_time.hpp,
   no switch: the owner-approved wording is unchanged, only the number). The iGPU counts each eviction too. Seen in
   batch 82: strata.topk printed 123 ms for the request where sbench's per-GPU max said 66 ms. gpu_pause_time_test ok.
3. **pi-hermes-memory reviews off qwen4**: ~/.pi/agent/hermes-memory-config.json sets llmModelOverride
   opencodex/gpt-6-luna. Takes effect when pi restarts.
4. **Cold read-ahead**: batch 81 above; STRATA_COLD_AHEAD stays off.

Launcher: EXE build-q4opt/strata.spill (the tree as of 12-08 17:15: strata.topk's tree plus the off-by-default
STRATA_COLD_AHEAD and the two fixes), STRATA_PARK_OVERSIZE_SPILL=1. Checks through the launcher, pictures on:
- l-spill (smoke vision decode kl): smoke OK, newspaper OK, screenshot "Android Studio". KL vs wt-base1 0.121, but
  l-topk (strata.topk, switch off, same suites, right after) is 0.153 vs wt-base1 and l-spill vs l-topk 0.178: running
  pictures and decode before kl moves the expert cache state, and with it the CPU-computed misses. Not the build.
  Batch 70's 0.007 floor was kl alone. Compare kl runs only with the same suite order.
- Decode A/B, decode only, A B A B (d-topk1/2, d-spill1/2), means of prose / code / chat x2: strata.topk 118.2 and
  118.8 t/s, strata.spill 117.8 and a slow run (42-111 t/s) whose window warm-up at start was already 36-112 ms a width
  (normal 15-24). o-old on strata.topk had the same slow start (268 ms), so it is the desktop, not the binary.
  o-dec (strata.spill, pictures off): 123.2 t/s mean.

## Quality audit and v0.2.29 (2026-12-08 evening; user: "check KLD and top token agreement after ALL the changes" and
"update to v0.2.29 to see if we get any speed")

Stock = upstream tag v0.2.29 (engine 0.1.77), built for gfx1200 like ours in ../strata-v0229 (a detached worktree,
build-gfx1200/strata), started by rx9060/stock-qwen4.sh: the same model files, MTP head and engine flags as the launcher,
none of its STRATA_* switches or ROCm settings (14 of the launcher's switches are upstream opt-ins, so the clean
environment matters). launch-check.sh takes LAUNCHER=. The released 0.1.75.1 engine cannot be the reference: it refuses
GSQ's IQ2 down experts; 0.1.76 added them. Every arm on a fresh engine, VISION=0, kl first.

Prompt path (klsrv.py, first token, max_tokens 1, 24 prompts of 0.8-6k tokens; KL over the reference's top 20):
| pair | KL mean | median | top-1 |
|---|---|---|---|
| ours vs ours (k1-ours1/2) | 0.009 | 0.0007 | 23/24 |
| stock vs stock (k1-stock1/2) | 0.040 | 0.0006 | 21/24 |
| llama.cpp vs llama.cpp (kl-lcpp1/2) | 0.000 | 0 | 24/24 |
| ours vs stock (4 pairs) | 0.314-0.364 | 0.18-0.21 | 18-20/24 |
| llama.cpp vs ours | 0.616 / 0.628 | 0.29 / 0.23 | 19 / 20 of 24 |
| llama.cpp vs stock | 0.639 / 0.630 | 0.42 / 0.34 | 18 / 18 of 24 |
llama.cpp = the user's qwen4-vulkan tree (b68bfd9) on the SC117 GGUF itself, Vulkan, f16 K/V, -c 16384, --n-cpu-moe 14.
Ours moved the prompt path a long way from stock, but the three implementations all disagree on ~1 prompt in 5, and
ours is no further from llama.cpp than stock is (closer at 0.8k and 3k, further at 6k). Without BF16 weights there is
no ground truth here.
Decode path (klseq.py, new: 48 prompts, 32 greedy tokens, top 20 at every position while both runs had the same
context): floors stock 0.0129 (top-1 98.2%), ours 0.0111 (97.6%); ours vs stock 0.022-0.027, top-1 96.0-96.1%. So
about +0.012 KL and -1.8 points of top-1 on decode tokens. klseq's first-token numbers are noisier than klsrv's (the
same binary's first token differs 0.106 between max_tokens 1 and 32): use klsrv for the prompt path.
STRATA_PF_FUSED_IQD=0 (k-noiqd1/2) does not explain it: first-token KL vs stock 0.34-0.38 (on: 0.36-0.38), overall
top-1 94.5-95.3% (on: 92.8-93.4%), and 4k prefill drops 2674-2756 -> 1445-1488 t/s. Stays on (do-not-retry for quality).

Speed (batch83.sh, A B A B, after klseq): cold 4k / 16k / 30k, stock 1795 / 2498 / 2493 t/s, ours 2715 / 3467 / 3633
(+51% / +39% / +46%); decode prose / code / chat x2 means stock 92.8 / 84.8, ours 119.9 / 117.0 (+33%). Upstream's
0.1.76-0.1.77 engine work is NVIDIA (#8211, DFlash2), RDNA2/3 + Zen 5 (STRATA_RDNA23, card-gated to RX 7900 XT / 6700
XT), Strix Halo and Windows gfx12; the new MTP head we already run. Nothing to port for speed on this card (do-not-retry).
Ported instead (no speed or numerics change):
- serve: a16119dac, a code fence glued to </think> ends the thinking (GSQ-RCO IQ3_XXS gave empty answers in 16 of 60
  requests upstream). terminal/serve/frontend.py + its tests, copied into ~/.local/share/strata-rx9060/control-0.1.75.0
  (the old file is in the scratchpad as frontend.py.pre-empty0229). 53 parser test modules pass (control Python).
- engine: 2e2190a2e (#7648, a borrow whose donor is gone prefills instead of ending the engine), 1a8001cf7 + 7904b010e
  (#8275, a STOP right after a GEN line is not lost). Not 188b6b1f0 (--ple-io ram only; we use direct).
  Binary build-q4opt/strata.fix, now the launcher's EXE. sbench suite `cancel` (new): a 16k prompt dropped 3 s in
  stopped 1.1 s after the drop (strata.spill: 3.9 s); dropped at 0.3 s both stopped ~1.1 s after. One run each.
  c-fix smoke OK, decode 102.8 / 139.3 / 123.7 / 111.6 / 141.6 / 112.0 t/s (mean 121.8).

## Upstream's RDNA23 defaults on our card (2026-12-08 night; user: "incorporate theirs so we get the best of both")

Correction first: batch 83's stock arm ran v0.2.29's code with OUR launcher flags, GSQ files and the new MTP head, so its
~1800-2500 prefill / ~89 decode is not upstream's out-of-the-box figure (the user's own 0.1.74/0.1.75.1 runs: UD-IQ3_S,
--prefill 1024, reserve 3072, suffix drafts, 712-749 / 50-62 t/s). v0.2.29 on gfx1200 runs 0.1.75.1's kernels: the
qwen4-opt kernels run only on an RX 7900 XT / 6700 XT with STRATA_RDNA23=1 (AMD_HIP.md), our build has them on.
STRATA_RDNA23 itself is card-gated by name (7900 XT, 6700 XT); its Zen 5 AVX-512 CPU rows cover K-quant experts
(Q4_K / Q5_K / Q6_K), not GSQ's IQ types, so they would not run for this model. What it sets on `strata` are env defaults
that our tree already has, all off on HIP and called bitwise-exact upstream, never measured here.
- Batch 84 (rx9060/batch84.sh, strata.fix launcher, one arm each, decode mean of 6 / cold 4k 16k 30k / deep 238.8k fill
  and its decode, needles 3/3 everywhere): base 114.7 / 2727 3629 3895 / 3383 97.2; base2 123.2 / 2818 3773 3894 / 3504
  118.5. PLE_COMPACT+PLE_COPY_STREAM 122.3 / 2620 3684 3805 / 3380 101.3; I8_DEFER 124.0 / 2755 3645 3905 / 3427 106.9;
  VERIFY_ASYNC_LAUNCH 89.2 / 1757 3549 3698 / 3415 101.4 (loss); ONE_TOKEN_COMMIT 122.0 / 2677 3437 3957 / 3509 121.7;
  PREFILL_ROUTED_STREAM 126.0 / 2778 3556 3971 / 3454 105.5; ADAPT_OVERLAP+_RESIDENT 98.0 / 1643 3765 3986 / 3386 105.7
  (loss). The two bases differ 7% in decode: the rest is in the noise; batch 85 confirms.
- Batch 85 (rx9060/batch85.sh). Decode A B B A A B, ONE_TOKEN_COMMIT vs base: base 125.7 / 121.7 / 120.5, on 123.2 /
  122.3 / 90.1 (the last one a slow start: 49 / 64 t/s on its first two prompts). No gain. Prompt bundle "pfx"
  (PREFILL_ROUTED_STREAM + I8_DEFER + PLE_COMPACT + PLE_COPY_STREAM) A B B A on cold + deep: 4k 2601 / 2688 / 2743 / 2380,
  16k 3765 / 3776 / 3786 / 3766, 30k 3958 / 3996 / 3975 / 3611, deep 3504 / 3474 / 3462 / 3420 (base, pfx, pfx, base;
  needles 3/3). 16k and deep equal; 4k is below batch 84's bases (2727 / 2818). No gain. KL vs a same-hour base (k1-base3):
  pfx 0.0019 (24/24, bit-exact in effect), ONE_TOKEN_COMMIT 0.018 (23/24; base vs this morning's base 0.025-0.030).
  Verdict: none of upstream's v0.2.29 AMD defaults is faster on gfx1200 + GSQ; the launcher stays as it is. What upstream
  had that we lacked were the fixes, now ported (strata.fix, the empty-answer parser fix).

## Open questions

- Rebase onto upstream v0.2.29: deferred (user, 2026-12-08). No speed in it for this card (batches 83-85) and its fixes are
  ported. First review and commit the strata.fix work on rx9060-iq3s (40 modified engine/serve files, +1770 / -1152, 20 new
  engine files, the rx9060 scripts and NOTES; not rx9060/runs (1.6 GB of logs) or the codex-*.log files). Revisit the
  rebase when upstream ships something this card needs.

- STRATA_PF_FUSED_IQD=1 (in the launcher since batch 45) is the one overnight change that lowers precision: expert
  activations rounded to int8, ~1% off the FP16 path per layer (b_rel_rms 0.95-1.29%), prompt path only. It went in on
  pass/fail checks (smoke, refuse 3/3, needles 3/3, pictures); no KL against a reference was run on GSQ. The same
  approach on the unsloth file was kept opt-in on 2026-12-06 as lossy (vs llama.cpp 0.191 mean / 0.081 median, FP16
  build 0.174 / 0.152; klsrv prompt 20 flipped). Measure on GSQ: klsrv vs llama.cpp, IQD on and off (asked 2026-12-07).
- The kl run-to-run floor went from 0 (batch 57) to ~0.007 (batch 70); the hipBLASLt table (batch 66) is the likely
  cause (the only prompt-path change between them). Not run down. 2026-12-08: most of it is in the short (~700-token)
  prompts, which run on the CPU prompt share ("Real-use check 2026-12-08"); why batch 57 read exactly 0 is still open.

- Fused int8 down kernels for IQ3_S / IQ4_XS (native_w11_kernel already decodes both as gate/up; down K = n_ff 512 is a
  multiple of 256) and Q4_K (needs the gate/up epilogue's code sums for its minimum): would remove the per-chunk dequant,
  mostly for short prompts (4k still trails llama.cpp).
- Arena vs mmap experts for decode at 128k (the arena fits there).
- Decode past ~102 t/s: see "Resume here" for the ranked list.
- Images above ~300 tokens on the CPU reader (llama.cpp ran 4096 on the GPU): may also win back GSQ's screenshot miss.
- Nothing is committed (worktrees rx9060-iq3s with rx9060/ untracked, fused-downs with the kernel diff).

## MTP update 2026-12-07 (Qwen e45bb95 "Update MTP weights (1207)"; ISTA 57c1c9f + mtp-patch d843d9a)
Qwen retrained the 1-layer MTP head ("improve generation speed"); main weights unchanged. ISTA's GGUFs swap blk.40 in
place (30 tensors, same names, offsets and lengths; Q4_K, BF16 indexer) and ship mtp-patch/patch_mtp.py for old
downloads. Our SC117 trunk and pack carry no blk.40, so only the MTP pack changes. Another session (23:04-23:15, files in
~/Documents/Strata/mtp-update-20261207.ubWlhq/) patched an IQ3_XXS shard 1 (SHA matches the Hub), reran
qwen4_mtp_rt.py --experts native -> $M/mtp-rt-gsq-native-20261207 (dense.txt / experts.txt identical, .bin differ:
no format change, converter needs nothing). A/B old new old new, strata.topk, SC117 trunk, 7648 slots:
- sampled story at 25.5k (user's real use): t/s medians old 95.65 / 93.70, new 96.65 / 99.20; accepted drafts per 100
  generated tokens 39.3 old vs 43.7 new (3022/6510 vs 3358/7867); pooled 94.45 vs 97.9 t/s (+3.7%).
- greedy short: old 113.05 / 114.60, new 116.25 / 96.40 (B2 page-faulted: prose#0 49.8, code#0 64.2); accepted per
  generated token 0.50 vs 0.52.
- greedy text: 6/6 identical within a head, 0/6 across heads (verify numerics depend on the window shape; same floor as
  the kl suite's ~0.007, not run down). Needles 3/3 at 123k and 238k, pictures 2/2 on the new head.
That session kept the old head as default (B2 noise, no logits check).
**Switched (user, 2026-12-07 ~23:30):** launcher default MTP=$M/mtp-rt-gsq-native-20261207 (MTP=$M/mtp-rt-gsq-native runs
the Dec 6 head). Both local shard 1 files patched in place from ~/Documents/Strata/mtp-patch-20261207/ (ISTA's .bin,
SHA 05cb20f2... matches its manifest):
- ISTA IQ3_XXS: ISTA's patch_mtp.py, SHA 187f5736... -> 6c9edd5e... (matches the Hub).
- SC117 abliterated IQ3_XXS: not in ISTA's manifest (its SHA differs), so scratchpad patch_mtp_any.py (copy kept next to
  the patch) checked its 30 blk.40 tensors against the manifest (same offsets and lengths) and against ISTA's unpatched
  bytes (identical), saved the old bytes (sc117-abliterated-IQ3_XXS-blk40-20261206.undo.bin) and wrote the patch:
  SHA 2904df73... -> 8c10000e.... qwen4_mtp_rt.py on the patched SC117 file gives files byte-identical to
  mtp-rt-gsq-native-20261207. The trunk40 files and packs hold no blk.40, so they are unchanged.
- Launcher check (launch-check.sh mtp1207-default "smoke vision decode", cmd has --mtp ...-20261207): smoke coherent,
  both pictures OK (newspaper, "Android Studio"), decode 94-123 t/s on one cold run with page migrations (not an A/B),
  min MemAvailable 8.0 GiB, peak VRAM 15.3 GiB.
