#!/usr/bin/env bash
# Qwen4-35B-A3B on the RX 9060 XT through this Strata fork: 256k context, MTP drafts, OpenAI and Anthropic APIs on
# http://127.0.0.1:${PORT:-8080}/v1 (Strata's installed control server, 0.1.75.0).
# Model: SC117's abliterated GSQ-RCO IQ3_XXS (user's choice 2026-12-06): ISTA-DASLab's GSQ-RCO IQ3_XXS with the refusal
# direction projected out of 78 tensors of layers 8-33, same types and sizes, so the same speed (batch 40) and the same
# MTP layer. ISTA=1 runs ISTA's original. GSQ's routed experts are 11.28 GiB vs unsloth UD-IQ3_S's 14.45, so ~97% of
# the experts a token needs are in VRAM. Measured 2026-12-07 with this file's settings (rx9060/NOTES.md batches 57-62),
# desktop running: decode on short prompts (greedy, thinking off) prose ~110 t/s, chat ~115, code ~139; stories with
# thinking on ~97 t/s on a 27k prompt, ~93 on a 105k one; a 256-token answer after a 239k prompt 100.6 t/s (copy-heavy:
# 2.15 tokens a window; prose there ~80); whole-file code edits 171-189 t/s. Prompts (warm page cache): 4k ~2600 t/s,
# 16.8k ~3450, 30k ~3650, 105.5k ~3550-3600 (batch 66), 239k 3041 (before the hipBLASLt table); needles 3/3 at 105.5k and 239k; peak VRAM ~15.4 GiB (card).
# Driver pauses (1-15 s, mostly the first requests after a start) follow swap-outs when RAM is short.
# Build: build-q4opt (-DSTRATA_Q4_OPT=1) with this fork's IQ2/IQ1 down kernels. Its switches: device-side VRAM hits
# with every miss on the CPU (--pcie-frac 0), one row a block for n_out <= 2048, the shared expert's launches fused,
# the warp-sum attention (the lane-cell table spills with 16 query heads a KV head), the CPU pool's AVX2 rows (faster
# than its AVX-512 ones on Zen 5), Q4 MTP experts, the adaptive tier every 2 windows with up to 48 swaps.
# --mmap-experts: pin only the experts the VRAM cache lacks. --prefill 32768: big prompt chunks pay on the FP16 path.
# --mtp: the GGUF's own MTP block, Qwen's Dec 7 update (sampled 25k chats +3.7%, NOTES.md "MTP update 2026-12-07"; the
# conversion commands are there too), 3 drafts over the English+code subset
# of the vocabulary (verification is exact, so the subset only changes speed). --spec-min-p 0.25 (was 0.5): chats run at
# temperature 1.0, where more drafts pay (+5-7% decode, 2026-12-06 batch 17); rounding-level, decode KL 0.006.
# --mtp-window 8192 (default 32768): the draft layer attends to its last 8k cells only. At a 25-28k chat its dense
# attention was ~0.75 ms of a ~19.3 ms window; stories at that depth 86.6 / 88.2 -> 90.8 / 91.3 t/s (batch 33, two
# rounds against controls), accepted tokens -1%. Drafts are verified exactly, so only the speed moves.
# STRATA_VERIFY_QDEDUP=1: the shared expert reads the routed experts' q8_1 image of its input (the same bytes, 40 fewer
# launches a window). With the window: stories at 25-28k 93.7 / 93.7 -> 97.5 / 96.1 t/s (batch 34), short prompts
# unchanged; greedy replies differ from the old config no more than two runs of it differ (batch 35).
# Prompt path (2026-12-06 batches 19-28), each its own switch, NAME=0 turns it off:
#   STRATA_HCD_EXACT=1  the hyper-connection down projection on the exact-order kernel: bitwise, -35% of that phase.
#   STRATA_HC_UPMIX=1   the up projection + mix in one kernel (this fork's gfx1200 port): 2.3x on those two phases,
#                       ~5% of a long prompt's GPU time; rounding-level (as close to FP64 as the default pair).
# Verify window (2026-12-06 night), each exact, NAME=0 turns one off:
#   STRATA_RHP_FUSE=1      route top-K + VRAM hit plan + doorbell in one launch (verify_fuse_parity: bitwise, 192 cases).
#   STRATA_ROWS_COMBINE=1  the combine reads the CPU's expert rows from the mapped buffer, no copy launch (bitwise, 48).
#   STRATA_LDS_DOWN_IQ2=1  the IQ2 down projections on the LDS down kernel (native_expert_parity: bitwise).
#   STRATA_FUSE_CONVAB=1   the GDN conv and the a/b projections in one launch (upstream 143-amdk; each block runs its
#                          own kernel's body, so exact by construction; no parity test here).
#   Stories at 25-28k (batch 39, A B A B): GPU 13.65 / 13.72 -> 13.21 / 13.28 ms a window, 93.5 / 92.7 -> 96.5 /
#   95.7 t/s.
# STRATA_PF_FUSED_IQD=1 (2026-12-07, Codex, rx9060-iqd-REPORT.md): prompt chunks run 39 of 40 layers on the fused int8
#   expert kernels (no per-chunk FP16 dequant; layer 1's IQ1_M stays FP16). The activations are rounded to int8 per 32
#   values, as llama.cpp's quantized path does: ~1% per layer against the FP16 path, the kernel itself matches a double
#   reference to ~8e-8. Batch 45 (warm page cache, A B A B): 4k 1838/1844 -> 2463/2512 t/s, 16.8k 2739/2655 ->
#   3203/2842, 30k 2941/3065 -> 3202/3134, 25.5k 3010/3030 -> 3128/3223, 0.8-1.5k follow-ups 882/1369 -> 1841/1533;
#   decode unchanged; 105.5k needle fill 3171 t/s, 3/3.
# STRATA_IO_PREFETCH=0 (2026-12-07, batch 44): no read-ahead of predicted experts from the SSD. Upstream turns it on for
#   machines that keep many experts on the file tier; here ~97% sit in VRAM, and after a start the read-ahead filled RAM
#   with blobs it never used (20+ GB read for a 25.5k prompt). First 25.5k prompt after a cold start (model files out of
#   the page cache), A B A B: 15.6 / 18.9 s (1638 / 1347 t/s, driver pauses 6.1 / 9.3 s) -> 9.5 / 10.2 s (2682 / 2488
#   t/s, pauses 1.6 / 2.8 s); its follow-up chunk 692 / 484 -> 2200 / 1872 t/s; decode unchanged. STRATA_IO_PREFETCH=
#   (empty) restores the engine's default.
# STRATA_SELECT_ALT_MIN_TOKENS=0 (2026-12-07, batches 56-57): the QSA block scorer on the matrix cores at every prompt
#   length (the engine's gfx12 default uses it only past 28,672 tokens). It splits both operands into three bf16 parts,
#   so its accuracy is FP32-level; only the summation order differs, so near-ties at the top-k cutoff can flip. QSA
#   select phase 300 -> 107 ms (16.8k), 880 -> 315 (30k), ~3.9 -> ~3.2 s (105.5k); whole prompts 16.8k 5.45 -> 4.75 /
#   4.87 s, 30k 8.89 -> 8.45 / 8.05 s (GPU timeline, warm). First-token KL vs the old launcher 0.066 (median 0, top-1
#   22/24); decode unchanged (17.59 ms a window both); needles 3/3 at 105.5k. STRATA_SELECT_ALT_MIN_TOKENS= (empty)
#   restores the engine's default.
# STRATA_QSA_ROWS=1 (2026-12-07, batches 61-62): the decode windows' QSA block scorer as block_scores_rows_kernel (the
#   engine's own bit-exact alternative to the warp-per-block kernel, no shuffles). Stories on a 105k prefix 18.70 /
#   18.96 -> 18.40 / 18.25 ms a window (GPU 14.25 -> 13.91, -2.6%); at 27k 17.48 vs 17.52 and short prompts: the same.
# STRATA_HIPBLASLT_TUNING=rx9060/gfx1200-hipblaslt-100401.txt (2026-12-07, batches 65-66): a hipBLASLt table calibrated
#   on this card with build-q4opt/tune_hipblaslt for this model's prompt GEMM shapes (gfx12 uses none by default: plain
#   hipBLAS). Per GEMM at 16k tokens: ssm_out 6.59 -> 4.20 ms, z 4.68 -> 3.81, hc down 3.47 -> 1.63. Prompts (GPU timeline,
#   warm) 3.8k 1413 / 1640 -> 1177 / 1177 ms, 16.8k 4620 / 4801 -> 4412 / 4439, 30k 8981 / 7985 -> 7599 / 7596, 105.5k
#   31.0 / 29.8 -> 29.1 / 28.5 s. Every row accumulates in FP32 without split-K: 0 to 2.3e-6 relative from hipBLAS's
#   output (summation order only). First-token KL 0.43 (top-1 20/24), the band any non-bitwise prompt change gives on
#   this model. Valid only for hipBLASLt 100401 (the engine checks and falls back); STRATA_HIPBLASLT_TUNING= (empty) off.
# Opt-in, not on: STRATA_PA_FAST=1 qwen4 runs the prompt attention with FP16 q and p (-18% of that phase, ~2.3% of a
#   prompt: 30k 8.45 -> 7.85 s). Its error vs FP64 is ~1000x the default's (2e-3 vs 3e-6, the precision of an ordinary
#   FP16 flash attention such as llama.cpp's); first-token KL 0.43, top-1 17/24 vs the launcher.
# Opt-in, not on: qwen4 --lookup-chain 6 adds up to 6 drafts copied from the context after the MTP's 3 (exact, speed
#   only). Whole-file code rewrites +13% (batch 59: 171 / 189 -> 194 / 213 t/s); apply_patch diffs +0-2% (batch 60:
#   136 / 152 -> 138 / 152); prose at 27k -0.5..-1.5%. Worth it for sessions that rewrite whole files.
# STRATA_PF_W11_V2=1 (2026-12-07, Codex, rx9060-w11-REPORT.md, batches 69-70): the fused int8 prompt experts as a new
#   kernel (64 weight rows x 128 tokens a workgroup; bitwise: a 16k prompt's first-token logits byte for byte). Expert
#   phase 3.8k 343 / 364 -> 259 / 257 ms, 16.8k 1301 / 1676 -> 907 / 923, 105.5k 7687 / 7665 -> 5512 / 6843 (GPU, warm).
# STRATA_TOPK_SPLIT_HIP=1 (2026-12-07, Codex, rx9060-topk-REPORT.md, batches 69-70): the decode windows' QSA top-k over
#   24-32 workgroups a query instead of one (the same ids in the same order). With W11_V2, stories on a 105k prefix
#   19.21 / 18.98 -> 18.41 / 18.32 ms a window (GPU 14.28 / 13.91 -> 13.58 / 13.59), 84.8 / 89.3 -> 92.6 / 91.7 t/s.
#   First-token KL of either switch, both, the new binary alone and the old launcher run twice: 0.0067-0.0073 (the same
#   floor, top-1 23-24/24); needles 3/3 at 105.5k.
# EXE: a frozen build (build-q4opt/strata.fix since 12-08 evening = strata.spill + upstream v0.2.29's fixes #7648 (a borrow whose
# donor is gone prefills instead of ending the engine) and #8275 (a STOP right after a request is not lost); strata.spill: see
# STRATA_PARK_OVERSIZE_SPILL below; strata.topk = strata.iqd's tree + the int8 dense, W11_V2 and TOPK_SPLIT_HIP switches,
# all off unless set; strata.iqd = strata.root + STRATA_PF_FUSED_IQD; strata.root = strata.rows +
# STRATA_CACHE_ROOT_SYSTEM), so a rebuild of build-q4opt/strata does not change what qwen4 runs.
# New Codex desktop chats: STRATA_CACHE_ROOT_SYSTEM=1 (engine) makes the root checkpoint cover the client's system prompt,
# not only Qwen4's own opening turn (effort + tools: 7,242 tokens, all a new chat reused), and STRATA_HOIST_CHAT_DIR=1
# (server, serve/frontend.py) keeps each chat's folder out of that block ($CHAT_DIR, said in a note after it).
# Pictures are on: the CPU reader (strata-vision of the installed 0.1.75.1 engine, ~300 image tokens a picture) loads
# with the server. VISION=0 starts text only. DRAFT_VOCAB=FILE: another draft-head subset. Extra args pass to the engine.
# `qwen4` (~/.local/bin/qwen4) links here. The unsloth quants (UD=1) were removed 2026-12-06; the n-gram table
# (Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf) and mmproj-BF16.gguf in the model folder stay: GSQ needs them.
here=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)   # also when started through the ~/.local/bin/qwen4 link
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
q=gsqabl; [ "${ISTA:-0}" = 1 ] && q=gsq
Q=$(echo "$q" | tr a-z A-Z)
export TRUNK=${TRUNK:-$M/trunk40-$Q-IQ3_XXS.gguf} PACK=${PACK:-$HOME/Documents/Strata/packs/qwen4-35b-a3b-$q-iq3_xxs}
MTP=${MTP:-$M/mtp-rt-gsq-native-20261207}   # Qwen's Dec 7 MTP head; $M/mtp-rt-gsq-native is the Dec 6 one
# HEADROOM (MiB, default 800): the VRAM left free once the model is loaded, for the desktop to grow and for prompts
# (+150-330 MiB at peak in the 2026-12-06 runs). The engine keeps --vram-reserve-mib of what ROCm calls free, and ROCm
# does not count the desktop's graphics memory, so the reserve is HEADROOM plus what the desktop holds at start
# Free after load = HEADROOM + ~170 MiB + whatever the desktop gave up during the load: twice on 2026-12-06 the desktop
# went from ~2 GB to ~1 GB of VRAM as the model loaded (most likely its idle buffers pushed to system RAM; they come back
# as apps redraw), so right after a start the free figure looks ~1 GB bigger than HEADROOM. 256 was too tight during
# load. Raise it before a game or video call (or restart). RESERVE=N sets the reserve itself.
gpu=$(for c in /sys/class/drm/card[0-9]*/device; do echo "$(cat "$c/mem_info_vram_total" 2>/dev/null || echo 0) $c"; done | sort -n | tail -1 | cut -d" " -f2)
used=$(( $(cat "$gpu/mem_info_vram_used") / 1048576 ))
RESERVE=${RESERVE:-$(( ${HEADROOM:-800} + used ))}
# STRATA_REQUEST_LINES=1: after each request the control server prints the engine's numbers ("request prompt P cached C
# ... prefill X tok/s decode Y tok/s"); with a reused prefix the prefill rate counts only the new tokens plus fixed costs.
export STRATA_REQUEST_LINES=${STRATA_REQUEST_LINES-1} PORT=${PORT:-8080} FOREGROUND=${FOREGROUND-1} VISION=${VISION:-1} STRATA_ARENA_PIN_GIB=${STRATA_ARENA_PIN_GIB:-6} STRATA_ARENA_LOCK=${STRATA_ARENA_LOCK:-0}
export EXE=${EXE:-$here/../build-q4opt/strata.fix} PROFILE=${PROFILE:-$M/expert-profile-trace.bin}
export STRATA_VERIFY_DEVICE_HITS=${STRATA_VERIFY_DEVICE_HITS:-1} STRATA_MMVQ_ROWS1_MAX=${STRATA_MMVQ_ROWS1_MAX:-2048} \
    STRATA_LFUSE=${STRATA_LFUSE:-1} STRATA_ATTN_LANECELL=${STRATA_ATTN_LANECELL:-0} STRATA_FORCE_AVX2=${STRATA_FORCE_AVX2:-1} \
    STRATA_HCD_EXACT=${STRATA_HCD_EXACT:-1} STRATA_HC_UPMIX=${STRATA_HC_UPMIX:-1} STRATA_VERIFY_QDEDUP=${STRATA_VERIFY_QDEDUP:-1} \
    STRATA_RHP_FUSE=${STRATA_RHP_FUSE:-1} STRATA_ROWS_COMBINE=${STRATA_ROWS_COMBINE:-1} \
    STRATA_LDS_DOWN_IQ2=${STRATA_LDS_DOWN_IQ2:-1} STRATA_FUSE_CONVAB=${STRATA_FUSE_CONVAB:-1} \
    STRATA_HOIST_CHAT_DIR=${STRATA_HOIST_CHAT_DIR:-1} STRATA_CACHE_ROOT_SYSTEM=${STRATA_CACHE_ROOT_SYSTEM:-1} \
    STRATA_PF_FUSED_IQD=${STRATA_PF_FUSED_IQD:-1} STRATA_IO_PREFETCH=${STRATA_IO_PREFETCH-0} STRATA_SELECT_ALT_MIN_TOKENS=${STRATA_SELECT_ALT_MIN_TOKENS-0} STRATA_QSA_ROWS=${STRATA_QSA_ROWS:-1} \
    STRATA_HIPBLASLT_TUNING=${STRATA_HIPBLASLT_TUNING-$here/gfx1200-hipblaslt-100401.txt} \
    STRATA_PF_W11_V2=${STRATA_PF_W11_V2:-1} STRATA_TOPK_SPLIT_HIP=${STRATA_TOPK_SPLIT_HIP:-1}
# HSA_USERPTR_FOR_PAGED_MEM=0 (2026-12-07, batches 74/77, rx9060-cold-REPORT.md): ROCm stops backing paged host memory
#   with KFD userptrs, so Linux reclaiming pages no longer stops the GPU queues. Cold first 43.6k prompt (4 pairs):
#   median 13.05 -> 12.36 s, real driver pauses 0.44-5.96 -> 0.01-0.32 s; logits byte-identical, needles 3/3; ready
#   +0.65 s. HSA_USERPTR_FOR_PAGED_MEM= (empty) restores ROCm's default.
export HSA_USERPTR_FOR_PAGED_MEM=${HSA_USERPTR_FOR_PAGED_MEM-0}
# STRATA_PARK_OVERSIZE_SPILL=1 (2026-12-08, batches 82/82b, EXE strata.spill: this tree as of 12-08 with the switch, and the
#   driver-pause line taking the largest GPU counter instead of the sum, which counted the iGPU's copy of every pause): a
#   chat whose snapshot is bigger than the RAM budget (~150k+ tokens against the auto 2.5-4.6 GiB) is written to the SSD
#   tier instead of dropped. 43.6k chat, 512 MiB budget, a side request between turns: the next turn 11.87 s (43.7k read
#   again) -> 0.68-0.88 s (25-55 read); first-token KL vs the chat parked in RAM 0.038 (RAM vs RAM 0.049), top-1 same.
export STRATA_PARK_OVERSIZE_SPILL=${STRATA_PARK_OVERSIZE_SPILL:-1}
# WARM=1: read the trunk into the page cache in the background (idle I/O class) while the engine loads, so the first
# prompt after a start streams its experts from RAM, not the SSD. Writes STATE/warm.done with the seconds it took.
st=${STATE:-$HOME/.local/state/strata-rx9060}
if [ "${WARM:-0}" = 1 ]; then
    mkdir -p "$st"; rm -f "$st/warm.done"
    ( t0=$(date +%s.%N); nice -n 19 ionice -c 3 cat "$TRUNK" > /dev/null
      echo "warm $(echo "$(date +%s.%N) - $t0" | bc) s" > "$st/warm.done" ) &
fi
exec "$here/serve.sh" "$st" \
    --kv int8 --max-context "${CTX:-262144}" --kv-resident 32768 --ple-io direct --vram-reserve-mib "$RESERVE" --mmap-experts \
    --prefill 32768 --mtp "$MTP" --mtp-window "${MTP_WINDOW:-8192}" --spec 3 --spec-min-p 0.25 --mtp-draft-vocab "${DRAFT_VOCAB:-$here/../terminal/data/draft_vocab_en.bin}" \
    --pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48 "$@"
