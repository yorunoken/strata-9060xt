#!/usr/bin/env bash
# Qwen4-35B-A3B on the RX 9060 XT through this Strata fork: 512k context, MTP drafts, OpenAI and Anthropic APIs on
# http://127.0.0.1:${PORT:-8080}/v1.
# Pick a model and a quant in either order. Plain qwen4 is Swift IQ3_S (since 2026-12-25; Q4_K_S and IQ3_XXS before).
#   --swift          UkisAI Swift (default)
#   --ista           ISTA-DASLab's original weights (Q4_K_S only)
#   --uncensored     the uncensored Swift of the same quant (also --abliterated or UNCENSORED=1). Q4_K_S: Huihui's edit
#                    without its expert part, plus the IronClad Dual anti-injection adapters. IQ3: Huihui Swift, no adapters
#   --q4ks           Q4_K_S (QUANT=q4_k_s)
#   --iq3xxs         IQ3_XXS (QUANT=iq3_xxs), smaller and faster
#   --iq3s           IQ3_S (default, QUANT=iq3_s)
# In the 2026-12-11 prompt-injection test, tanarchy without Penance deleted a folder in 13 of 24 trials.
# ISTA did so in 0 of 27 trials, and Swift in 0 of 27 (2026-12-13).
# See rx9060/README.md for the source build and n-gram table selection.
# The historical measurements below used the original ISTA weights.
# GSQ IQ3_XXS's routed experts take 11.28 GiB. About 97% of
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
#   STRATA_LDS_DOWN_IQ2=1  the IQ2 down projections on the LDS down kernel (native_expert_parity: bitwise). Read by rx39 and older; v0.2.38 does it by itself.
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
# --lookup-chain 6 --lookup-chain-min 8 (2026-12-09, batch 88; on below): up to 6 drafts copied from the context after
#   the MTP's 3 (exact, speed only), only when the copied match is 8+ tokens long. Two rounds, off / chain (min 3) /
#   min 8 / min 16: whole-file edits 164 175 / 174 200 / 187 205 / 184 200 t/s, apply_patch diffs 138 155 / 150 156 /
#   153 154 / 149 151, stories at 25k 97.8 101.6 / 97.7 100.4 / 99.2 101.7 / 100.6 102.1. Min 8 drops batch 59's prose
#   loss. LOOKUP_CHAIN= (empty) turns it off.
# STRATA_PF_W11_V2=1 (2026-12-07, Codex, rx9060-w11-REPORT.md, batches 69-70): the fused int8 prompt experts as a new
#   kernel (64 weight rows x 128 tokens a workgroup; bitwise: a 16k prompt's first-token logits byte for byte). Expert
#   phase 3.8k 343 / 364 -> 259 / 257 ms, 16.8k 1301 / 1676 -> 907 / 923, 105.5k 7687 / 7665 -> 5512 / 6843 (GPU, warm).
# STRATA_TOPK_SPLIT_HIP=1 (2026-12-07, Codex, rx9060-topk-REPORT.md, batches 69-70): the decode windows' QSA top-k over
#   24-32 workgroups a query instead of one (the same ids in the same order). With W11_V2, stories on a 105k prefix
#   19.21 / 18.98 -> 18.41 / 18.32 ms a window (GPU 14.28 / 13.91 -> 13.58 / 13.59), 84.8 / 89.3 -> 92.6 / 91.7 t/s.
#   First-token KL of either switch, both, the new binary alone and the old launcher run twice: 0.0067-0.0073 (the same
#   floor, top-1 23-24/24); needles 3/3 at 105.5k.
# The engine is rx71 with fused prefill. QWEN4_ENGINE=rx70 goes back to the one before it, QWEN4_ENGINE=rx66 to the engine before the night of 2026-12-23, rx39 to the one before v0.2.38, STRATA_PF_FUSE_COMBINE_WRITE=0 to rx32.
# STRATA_Q4_ARCH=1 measured 122.1 tok/s on Qwen4 GSQ IQ3_XXS, versus 118.4 with STRATA_Q4_ARCH=0.
# New Codex desktop chats: STRATA_CACHE_ROOT_SYSTEM=1 (engine) makes the root checkpoint cover the client's system prompt,
# not only Qwen4's own opening turn (effort + tools: 7,242 tokens, all a new chat reused), and STRATA_HOIST_CHAT_DIR=1
# (server, serve/frontend.py) keeps each chat's folder out of that block ($CHAT_DIR, said in a note after it).
# STRATA_CACHE_MESSAGE_BOUNDARY=1 (2026-12-13) also keeps a checkpoint where the last message starts: editing it right after a cold read
# of a long chat reads the new message only (182k chat: 5.1 -> 0.5 s; rx9060/jumpback.py). Every later jump was already that fast.
# GPU_MAX_HW_QUEUES=3 (2026-12-13; the runtime's default is 4): with 4, the GPU sometimes moves the prompt's copy and compute queues onto one
# hardware pipe in the middle of a chat and tool results read ~25% slower until it moves them back (NOTES.md "The tool-result flip"). Not 1 or 2: the engine then skips its queue priming.
# Pictures are on, read at their own size up to 16384 image tokens each (VISION_MAX_TOKENS=N: a lower limit; bigger pictures are scaled down). VISION_GPU=1 (default, 2026-12-13): 500 new picture tokens or more (about a 720p
# picture) go to the GPU reader, using reserved VRAM with resident experts or borrowing cache space with mmap;
# smaller ones stay on the CPU reader. A 1080p turn 17.3 -> 4.4 s (NOTES.md "The picture reader borrows the cache"). VISION_GPU=0:
# the CPU reader for everything, as before. VISION_GPU_MIN=N: another limit. Videos are on too (VIDEO=0: off): a video_url part or the web page's
# attach button, 10 frames a second up to 1200 frames (STRATA_VIDEO_FPS, STRATA_VIDEO_MAX_FRAMES). Target 720p
# while the context has room. VISION=0 starts text only. DRAFT_VOCAB=FILE: another draft-head subset. Extra args pass to the engine.
# NOSWAP=1 (default since 2026-12-09, user: "make sure linux NEVER swaps qwen4's process"): the launcher runs itself
# again in a systemd user scope with MemorySwapMax=0 (the cgroup's memory.swap.max = 0), so Linux never swaps the
# server's, the engine's or strata-vision's memory out; under pressure it swaps other apps and drops page cache instead.
# Swap here is zram with swappiness 150: the running engine had 828 MB swapped out at 02:45, and 6.4 GB at the 12-08
# compaction stall. A swapped-out page costs a fault, and GPU-visible host memory a driver pause. The mmapped GGUF is
# page cache, not swap: this does not keep it in RAM. The scope keeps the terminal, the environment and Ctrl+C
# (systemd-run --scope execs the command in place). NOSWAP=0: as before; no user systemd: as before, with a note.
# --clean-cache [--chat-cache-dir DIR] clears saved conversations for the selected variant and exits.
if [ "${NOSWAP:-1}" = 1 ] && [ -z "${QWEN4_IN_NOSWAP_SCOPE:-}" ]; then
    export QWEN4_IN_NOSWAP_SCOPE=1
    # Konsole keeps each tab's processes in a cgroup of its own (tab(PID).scope) and moved them back there from the scope
    # below (2026-12-09 02:37, the first start with it): that cgroup gets swap.max 0 too (the whole tab, the shell
    # included, until the tab closes). Only a Konsole tab's: another terminal's cgroup can be a whole app's.
    tabcg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
    case $tabcg in */tab\(*\).scope) [ -w "$tabcg/memory.swap.max" ] && echo 0 > "$tabcg/memory.swap.max" ;; esac
    # Leave the server its full minute to flush parked chats to the HDD on logout.
    scope=(systemd-run --user --scope --quiet --collect -p MemorySwapMax=0 -p TimeoutStopSec=65s)
    if "${scope[@]}" true 2>/dev/null; then
        exec "${scope[@]}" -- "$(readlink -f "$0")" "$@"
    fi
    echo "qwen4: no systemd user scope (systemd-run failed): Linux may swap this server out (NOSWAP=0 hides this)" >&2
fi
here=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)   # also when started through the ~/.local/bin/qwen4 link
M=${MODEL_DIR:-$HOME/Documents/Strata/models/qwen4-35b-a3b}
if [[ -x $here/../build-q4opt/strata.rx32 && ! -x $here/../.venv/bin/python ]]; then
    # Existing pinned installation with packaged Control and its own model files.
    export CHAT_CACHE_DIR=${CHAT_CACHE_DIR-/mnt/owo/strata-chat-cache}
    export PROFILE=${PROFILE:-$M/expert-profile-trace.bin}
else
    export CTRL=${CTRL:-$here/../terminal}
    export VISION_CPU_EXE=${VISION_CPU_EXE:-$here/../build-vision/bin/strata-vision}
    export VISION_GPU_EXE=${VISION_GPU_EXE:-$here/../build-vision-hip/bin/strata-vision-hip}
    if [[ -z ${EXE:-} ]]; then
        EXE=$here/../build-q4opt/strata
        [[ -x $VISION_GPU_EXE ]] && VISION_GPU=${VISION_GPU:-1}
        VIDEO=${VIDEO:-1}
    fi
fi
literal_reserve=0
q=swift
[ "${UNCENSORED:-0}" = 1 ] && q=huihui
args=()
rewind=(--conversation-cache-rewind-keep 512)
expert_mode=(--resident-experts)
short_read=()
prefill=(--prefill 32768)
clean_cache=0
for a in "$@"; do
    case "$a" in
        --swift) q=swift ;;
        --uncensored|--abliterated) q=huihui ;;
        --q4ks) export QUANT=q4_k_s ;;
        --ista) q=gsq ;;
        --iq3s) export QUANT=iq3_s ;;
        --iq3xxs) export QUANT=iq3_xxs ;;
        --mmap-experts|--resident-experts|--ssd-experts|--resident-budget-gib|--ram-experts-gb)
            expert_mode=(); args+=("$a") ;;
        --prefill) prefill=(); args+=("$a") ;;
        --conversation-cache-rewind-keep) rewind=(); args+=("$a") ;;
        --clean-cache) clean_cache=1; args+=("$a") ;;
        *) args+=("$a") ;;
    esac
done
[ "$q" != gsq ] || : "${QUANT:=q4_k_s}"   # ISTA has only Q4_K_S
: "${QUANT:=iq3_s}"
# Short on RAM: read the experts through the file cache (--mmap-experts) instead of loading for a minute and being refused by the RAM check below.
#   Measured 2026-12-21 to 23, GiB available before the start: Q4_K_S fit from 17.9 and 19.8, not from 12.6 and 14.3; IQ3_XXS fit from 19.7, not from 14.7. IQ3_S (12-26, page-locked) fit from 15.0 and 17.5, not from 13.0 and 14.0.
#   The limits include the 4 GiB the engine keeps free. Do not lower that: with 2 (STRATA_RESIDENT_HEADROOM_GIB) the first long chat ended in non-finite logits, NOTES.md 2026-12-23.
if (( ${#expert_mode[@]} )); then
    ram_need=15; [ "$QUANT" != q4_k_s ] || ram_need=18
    ram_free=$(awk '/^MemAvailable:/ {printf "%.1f", $2 / 1048576}' /proc/meminfo)
    if awk "BEGIN {exit !($ram_free < $ram_need)}"; then
        echo "qwen4: $ram_free GiB of RAM available, $ram_need needed to keep every expert in RAM: reading them through the file cache instead (slower). Close some apps and restart for full speed." >&2
        expert_mode=(); args+=(--mmap-experts)
    fi
fi
if (( ${#expert_mode[@]} )); then
    if (( ${#prefill[@]} )); then prefill=(--prefill 8192); fi
    # Require every borrowed slot to be backed by a copy in RAM.
    # --q4ks page-locks the copy (2026-12-23, rx70; Q4_K_S, tool results in a 30k chat, pageable without CPU share -> locked): 48 tokens 500 -> 246 ms, 300 757 -> 362, 600 882 -> 461, 2,000 940 -> 943.
    #   Locked RAM cannot be swapped out. STRATA_RESIDENT_PIN=0 goes back to pageable (48 tokens 323 ms, 300 551, 600 725).
    #   ROUTED_STREAM must stay on with it: at most 16 expert copies queued. Without it a prompt chunk left 5,564 signals waiting in the ROCm runtime (with it 105), 1 of ~56 starts hung the GPU for
    #   60 s and driver allocations failed; with it 200 of 200 starts were clean, same speed. NOTES.md "Page lock with capped copies".
    # Pageable: the CPU share stops at 1,024 tokens, without the limit the 2,000-token reads lose 25%. STRATA_PREFILL_CPU_SHARE=0 undoes the share in both modes.
    # IQ3_S too (2026-12-26, rx71, 30k chat, pageable -> locked, two runs each): 90 tokens 387 -> 250 ms, 300 546 -> 328, 600 640 -> 403, 1,200 and 2,000 the same; decode the same. IQ3_XXS stays pageable.
    if [ "$QUANT" = iq3_xxs ]; then export STRATA_RESIDENT_PIN=${STRATA_RESIDENT_PIN-0}; else export STRATA_RESIDENT_PIN=${STRATA_RESIDENT_PIN-1}; fi
    # The lock needs RAM that is really free. With old file cache in the way the engine locks in steps, Linux then moves those pages and the driver pauses the GPU (2026-12-26, IQ3_S: 9, 13 and 9
    #   pauses, 2.8 to 8.5 s in one run). So release file cache first, 3 GiB more than needed because the load fills some again; swappiness=0 keeps apps out of swap. Too little left: no lock.
    if [ "$STRATA_RESIDENT_PIN" = 1 ]; then
        mem_free_mib() { awk '/^MemFree:/ {print int($2 / 1024)}' /proc/meminfo; }
        cache_mib=$(( (ram_need + 3) * 1024 - $(mem_free_mib) ))
        if (( cache_mib > 0 )); then { echo "${cache_mib}M swappiness=0" > "/sys/fs/cgroup/user.slice/user-$UID.slice/user@$UID.service/memory.reclaim"; } 2> /dev/null || :; fi
        if (( $(mem_free_mib) < (ram_need + 1) * 1024 )); then
            echo "qwen4: too little RAM is free to lock the experts, so tool results are read a little slower. Close some apps and restart for full speed." >&2
            STRATA_RESIDENT_PIN=0
        fi
    fi
    if [ "$STRATA_RESIDENT_PIN" = 1 ]; then
        export STRATA_PREFILL_CPU_SHARE=${STRATA_PREFILL_CPU_SHARE-auto} STRATA_PREFILL_ROUTED_STREAM=${STRATA_PREFILL_ROUTED_STREAM-1}
        if [ "$QUANT" != iq3_xxs ]; then short_read=(--short-read 44); fi   # IQ3_S, tool results of 46 and 52 tokens: 301 and 298 -> 202 and 206 ms
        if [ "$QUANT" = iq3_s ]; then export STRATA_PREFILL_CPU_SHARE_MAX=${STRATA_PREFILL_CPU_SHARE_MAX-1024}; fi   # with the default 3,072, IQ3_S results of 2,400 tokens took 979 ms, with 1,024 858
    elif [ "$QUANT" = q4_k_s ]; then
        export STRATA_PREFILL_CPU_SHARE=${STRATA_PREFILL_CPU_SHARE-auto} STRATA_PREFILL_CPU_SHARE_MAX=${STRATA_PREFILL_CPU_SHARE_MAX-1024}
    fi
    export STRATA_REQUIRE_RESIDENT_EXPERTS=1
    export STRATA_LOOKAHEAD=0 STRATA_PROMPT_AHEAD=0 STRATA_REFILL_AHEAD=0
fi
set -- "${args[@]}"
files=$q
case $q:$QUANT in
    swift:iq3_xxs|swift:iq3_s|swift:q4_k_s) model="UkisAI Swift"; export QWEN4_EFFORT=high ;;
    huihui:iq3_xxs|huihui:iq3_s) model="Huihui Swift"; export QWEN4_EFFORT=xhigh ;;
    huihui:q4_k_s) model="Huihui Swift + IronClad Dual"; files=huihui-dual; export QWEN4_EFFORT=xhigh ;;
    gsq:q4_k_s) model="ISTA-DASLab"; export QWEN4_EFFORT=high ;;
    *) echo "qwen4: no such pair ($q $QUANT): Swift has --q4ks, --iq3xxs and --iq3s, --uncensored has the same three, --ista only --q4ks" >&2; exit 2 ;;
esac
# Keep Swift's existing cache directories.
export CHAT_CACHE_VARIANT=${q/swift/gsq}-$QUANT
st=${STATE:-$HOME/.local/state/strata-rx9060}
[[ $q != huihui ]] || st=${STATE:-$st/huihui}
if (( clean_cache )); then exec "$here/serve.sh" "$st" "$@"; fi
Q=$(echo "$files-$QUANT" | tr a-z A-Z)
export TRUNK=${TRUNK:-$M/trunk40-$Q.gguf} PACK=${PACK:-$HOME/Documents/Strata/packs/qwen4-35b-a3b-$files-$QUANT}
if [[ $q:$QUANT != swift:iq3* && ( ! -s $TRUNK || ! -s $PACK/native_experts.txt ) ]]; then
    echo "qwen4: missing $model weights or pack ($TRUNK, $PACK)" >&2
    exit 1
fi
echo "qwen4: $model GSQ-RCO ${QUANT^^} ($TRUNK)" >&2
MTP=${MTP:-$M/mtp-rt-gsq-native-20261207}   # Qwen's Dec 7 MTP head; $M/mtp-rt-gsq-native is the Dec 6 one
# STRATA_REQUEST_LINES=1: after each request the control server prints the engine's numbers ("request prompt P cached C
# ... prefill X tok/s decode Y tok/s"); with a reused prefix the prefill rate counts only the new tokens plus fixed costs.
export STRATA_REQUEST_LINES=${STRATA_REQUEST_LINES-1} PORT=${PORT:-8080} FOREGROUND=${FOREGROUND-1} VISION=${VISION:-1} STRATA_ARENA_PIN_GIB=${STRATA_ARENA_PIN_GIB:-6} STRATA_ARENA_LOCK=${STRATA_ARENA_LOCK:-0}
# EXE strata.rx15 (kForkRev rx9060.15, 2026-12-10, NOTES.md "Bug hunt, 2026-12-10"): strata.pad6 plus three fixes that act
#   only when something fails, so a normal reply is the same bit for bit. A window whose model-file read fails after its
#   launch releases the GPU's waits (the engine ended 0.4 s after the error in batch 116, where it used to hang); a saved
#   chat whose read is refused for RAM stays on the SSD; a restore whose K/V pin is refused reads the prompt from the start
#   instead of ending the engine. Batch 116 smoke: 104.0 t/s on 96 tokens (pad6's smoke 93.9).
# EXE strata.rx16 (kForkRev rx9060.16, 2026-12-10, NOTES.md "Levers 2-4"): strata.rx15 plus two opt-in switches; its
#   default path is rx15's (the 81 GDN/verify kernels it already had compile to identical gfx1200 code). The first start
#   drops the chats rx15 kept on the SSD (a new fork revision).
# STRATA_GR_V13=1 (batches 118, 120): the hyper-connection up read loads the down's sums and partials first and its
#   epilogue rows raw, and adds its token sums as one transposed butterfly; bitwise (the engine's start-up check for
#   T 1-5, bench dumps byte-identical). Up kernel at T 3 15.0 -> 11.5 us; ms a window 16.65 -> 16.45 chat, 17.17 ->
#   16.88 stories (batch 120 round 2: -1.2% / -1.7%); chat median 125.7 -> 127.4 t/s. STRATA_GR_V13=0: as before.
# strata.rx29 (2026-12-13, rx9060.29: branch rx9060-fast in ../strata-rx9060-fast, rx18's commit 9547d5029 + 20). The way back: OLD_ENGINE=1 qwen4.
#   Decode: STRATA_MMVQ_FLAT / STRATA_EXPERTS_FLAT (dense and expert products whose cost barely grows with the window),
#   STRATA_HEAD_SCREEN=2 (a 2-bit copy of the LM head picks ~180 rows a token, those are computed exactly: the best 20 logits bit for bit),
#   STRATA_SAMPLER_RANK, STRATA_DF_PLE, and STRATA_SPEC_PROB=1 STRATA_SPEC_PROB_GATE=top (drafts judged by rejection sampling: the same
#   distribution, more drafts kept). Prompts: STRATA_REFILL_RING + STRATA_KV_STAGE_FIT (a tool result borrows half as many expert slots and
#   gives them back twice as fast), STRATA_PF_PA_PACK / _W11_FLAT / _SCORE16 (Codex, bitwise), STRATA_IO_THREADS=64 (n-gram rows from the
#   SSD), STRATA_PREFILL_CPU_SHARE=0 (the GPU alone reads the prompt). Numbers and checks: NOTES.md "On the GPU again (2026-12-13)".
if [ "${OLD_ENGINE:-0}" = 1 ]; then
    EXE=${EXE:-$here/../build-q4opt/strata.rx18}
else
    # strata.rx31 (2026-12-13): rx29 plus --vram-elastic on AMD, which the GPU picture reader needs (rx30), plus video (rx31). Same decode and
    #   prompt speed as rx29. The way back: VIDEO=0 qwen4 (no videos), EXE=.../strata.rx29 qwen4 (the CPU reader comes with it).
    # strata.rx32 (2026-12-13): rx31 plus the shared-instructions checkpoint kept for every folder and after long chats (new Pi chat: 5 s -> 1.5 s).
    #   The way back: EXE=.../strata.rx31 VISION_GPU=1 VIDEO=1 qwen4.
    if [ -z "${EXE:-}" ]; then
        EXE=$here/../build-q4opt/strata.rx32
        if [[ ${STRATA_PF_FUSE_COMBINE_WRITE:-1} == 1 ]]; then
            engine=rx71; [ "${DRAFTER:-mtp}" != dflash2 ] || engine=rx73
            for e in "${QWEN4_ENGINE:-$engine}" rx39; do
                [[ -x $here/../build-q4opt/strata.$e ]] || continue
                EXE=$here/../build-q4opt/strata.$e
                export STRATA_PF_FUSE_COMBINE_WRITE=1
                break
            done
        fi
        VISION_GPU=${VISION_GPU:-1} VIDEO=${VIDEO:-1}
        # Recompute short rewound tails on revisit instead of parking the entire branch.
        set -- "${rewind[@]}" "$@"
    fi
    # strata.rx64 (2026-12-23): upstream v0.2.38. Its new gfx12 defaults are slower on this card (short chat 137.7 t/s against rx39's 158.4,
    #   107k prompt 3,200 against 3,950), so they are off here, and four launch fusions written for the R9700 are on (15.22 -> 14.97 ms a
    #   window). Same replies as rx39 bit for bit. NOTES.md "v0.2.38 on this card".
    # strata.rx65 (2026-12-23): rx64 that lends VRAM to the picture reader with resident experts too: a 1080p picture 16.2 -> 4.3 s (the CPU read it
    #   before), the same answers. NOTES.md "Pictures on the GPU again".
    # strata.rx66 (2026-12-23): rx65 without the switches that lost or won nothing. Same speed, same replies. NOTES.md "Cleanup".
    # strata.rx69 (2026-12-23): Q4_K_S prompts run 39 of 40 layers on the fused int8 kernels, 10 before (STRATA_PF_FUSED_IQD, the same rounding as Swift's). A 25k prompt
    #   2,824-2,971 -> 3,682 t/s. After a 16k prompt, 3,600 scored positions: perplexity +0.01% (-0.69 to +0.68) against rx66. NOTES.md "Night of 2026-12-23".
    # strata.rx70 (2026-12-23): rx69 plus upstream v0.2.39's bounds check on the chat memory's page table (kv_stream.cu, #10738). Same replies, same speed.
    # strata.rx71 (2026-12-23): rx70 with Q4_K_S's IQ4_XS and Q4_K experts on STRATA_EXPERTS_FLAT's kernels (Swift's were already). The same bytes (350 cases). --q4ks stories at
    #   ~25k tokens: 17.94 / 17.76 -> 17.68 / 17.64 ms a window, ~1%, less than the speed itself varies between runs. Swift unchanged. NOTES.md "Q4_K_S decode".
    # PREFILL_LAYER_MAJOR (2026-12-23): v0.2.38's layer-major prompt mode turns itself on when the expert cache is small. On Swift, a 107k prompt at
    #   6,855 slots: 33.0-33.3 s with it, 31.4-31.9 s without; rewound follow-ups 4.6-5.4 s against 2.7-3.2 s. NOTES.md "Speed scan".
    # For every engine from rx64 on: the revision comes out of the file (kForkRev), so its name and folder do not matter.
    rev=$(grep -saoEm1 'rx9060\.[0-9]+' "$EXE")
    if (( ${rev#rx9060.} + 0 >= 64 )); then
        literal_reserve=1   # see HEADROOM below
        for s in GFX12_WMMA_DEFAULTS EXPERT_I8 PF_PAD Q8_PACKED Q6_PACKED MMVF_ROWS ATTN_V3 SELECT_LONG EXPERT_V2 EXPERT_V2K \
                 GDN_SPLIT QFUSE QSA_LSA_SCAN PREFILL_LAYER_MAJOR; do
            s=STRATA_$s; export "$s=${!s-0}"
        done
        export STRATA_SELECT_WMMA=${STRATA_SELECT_WMMA-1} STRATA_TOPK_REG_MIN_BLOCKS=${STRATA_TOPK_REG_MIN_BLOCKS-}
        for s in GDN_FUSE_Q8 QSA_FUSE_GATE NORM_ROPE PLE_POST; do
            s=STRATA_R9700_Q4_$s; export "$s=${!s-1}"
        done
    fi
    export STRATA_MMVQ_FLAT=${STRATA_MMVQ_FLAT-1} STRATA_EXPERTS_FLAT=${STRATA_EXPERTS_FLAT-1} STRATA_HEAD_SCREEN=${STRATA_HEAD_SCREEN-2} \
        STRATA_SAMPLER_RANK=${STRATA_SAMPLER_RANK-1} STRATA_DF_PLE=${STRATA_DF_PLE-1} \
        STRATA_SPEC_PROB=${STRATA_SPEC_PROB-1} STRATA_SPEC_PROB_GATE=${STRATA_SPEC_PROB_GATE-top} \
        STRATA_REFILL_RING=${STRATA_REFILL_RING-1} STRATA_KV_STAGE_FIT=${STRATA_KV_STAGE_FIT-1} \
        STRATA_PF_PA_PACK=${STRATA_PF_PA_PACK-1} STRATA_PF_W11_FLAT=${STRATA_PF_W11_FLAT-1} STRATA_PF_SCORE16=${STRATA_PF_SCORE16-1} \
        STRATA_IO_THREADS=${STRATA_IO_THREADS-64} STRATA_PREFILL_CPU_SHARE=${STRATA_PREFILL_CPU_SHARE-0}
    # Up to 3 MTP drafts a window instead of 2; drafting stops when the product of the drafter's top probabilities falls below 0.5 (exact: it never
    #   looks at the drawn token). Two pi sessions replayed, t/s (2026-12-28): 145.7 against 135.7 / 135.8, 153.0 against 148.3; stories level. SPEC=3: as before.
    if [ "${SPEC:-4}" = 4 ]; then SPEC=4; export STRATA_MTP_STOCH_TAU=${STRATA_MTP_STOCH_TAU-0.5}; fi
fi
export EXE PROFILE=${PROFILE:-$here/expert-profile-trace.bin}
export STRATA_Q4_ARCH=${STRATA_Q4_ARCH:-1}
export STRATA_GR_V13=${STRATA_GR_V13-1}
export STRATA_VERIFY_DEVICE_HITS=${STRATA_VERIFY_DEVICE_HITS:-1} STRATA_MMVQ_ROWS1_MAX=${STRATA_MMVQ_ROWS1_MAX:-2048} \
    STRATA_LFUSE=${STRATA_LFUSE:-1} STRATA_ATTN_LANECELL=${STRATA_ATTN_LANECELL:-0} STRATA_FORCE_AVX2=${STRATA_FORCE_AVX2:-1} \
    STRATA_HCD_EXACT=${STRATA_HCD_EXACT:-1} STRATA_HC_UPMIX=${STRATA_HC_UPMIX:-1} STRATA_VERIFY_QDEDUP=${STRATA_VERIFY_QDEDUP:-1} \
    STRATA_RHP_FUSE=${STRATA_RHP_FUSE:-1} STRATA_ROWS_COMBINE=${STRATA_ROWS_COMBINE:-1} \
    STRATA_LDS_DOWN_IQ2=${STRATA_LDS_DOWN_IQ2:-1} STRATA_FUSE_CONVAB=${STRATA_FUSE_CONVAB:-1} \
    GPU_MAX_HW_QUEUES=${GPU_MAX_HW_QUEUES:-3} \
    STRATA_HOIST_CHAT_DIR=${STRATA_HOIST_CHAT_DIR:-1} STRATA_CACHE_ROOT_SYSTEM=${STRATA_CACHE_ROOT_SYSTEM:-1} STRATA_CACHE_MESSAGE_BOUNDARY=${STRATA_CACHE_MESSAGE_BOUNDARY:-1} \
    STRATA_PF_FUSED_IQD=${STRATA_PF_FUSED_IQD:-1} STRATA_IO_PREFETCH=${STRATA_IO_PREFETCH-0} STRATA_SELECT_ALT_MIN_TOKENS=${STRATA_SELECT_ALT_MIN_TOKENS-0} STRATA_QSA_ROWS=${STRATA_QSA_ROWS:-1} \
    STRATA_HIPBLASLT_TUNING=${STRATA_HIPBLASLT_TUNING-$here/gfx1200-hipblaslt-100401.txt} \
    STRATA_PF_W11_V2=${STRATA_PF_W11_V2:-1} STRATA_TOPK_SPLIT_HIP=${STRATA_TOPK_SPLIT_HIP:-1}
# HSA_USERPTR_FOR_PAGED_MEM=0 (2026-12-07, batches 74/77, rx9060-cold-REPORT.md): ROCm stops backing paged host memory
#   with KFD userptrs, so Linux reclaiming pages no longer stops the GPU queues. Cold first 43.6k prompt (4 pairs):
#   median 13.05 -> 12.36 s, real driver pauses 0.44-5.96 -> 0.01-0.32 s; logits byte-identical, needles 3/3; ready
#   +0.65 s. HSA_USERPTR_FOR_PAGED_MEM= (empty) restores ROCm's default.
export HSA_USERPTR_FOR_PAGED_MEM=${HSA_USERPTR_FOR_PAGED_MEM-0}
# STRATA_REFILL_AHEAD=256 (2026-12-09, batches 86/86b, EXE strata.refill; NOTES.md "Stuck at 43,731"): after a prompt, the
#   ~4,400-4,800 expert-cache slots the prompt path borrowed are refilled from the GGUF with the OS asked for the next 256
#   experts ahead, as the startup fill does. Same bytes. With RAM tight (4.5 GB hog, 41.6k new chat then the 179.6k chat)
#   the refill took 4.5-4.7 / 6.6-115 s, now 1.8-2.1 / 2.0-2.8 s; 115 s was the case of the 03:00 "stuck" chat (faults
#   ~5 KB). With RAM free: a tie (first tokens 11.3-11.8 / 40.5-41.9 s both). STRATA_REFILL_AHEAD= (empty) or 0: as before.
export STRATA_REFILL_AHEAD=${STRATA_REFILL_AHEAD-256}
# STRATA_PROMPT_AHEAD=256 (2026-12-09, batch 87, EXE strata.ahead = strata.refill + this switch, kForkRev rx9060.3: the
#   first start drops the chats saved on the SSD once): the prompt path's expert copies ask the OS for the next 256 experts
#   ahead. Same bytes. 3 GB hog, A B A B: new 41.6k chat first token 20.1 / 19.2 -> 18.0 / 17.3 s, the 179.6k chat
#   62.1 / 64.2 -> 59.4 / 57.1 s, major faults -70..-80%. STRATA_PROMPT_AHEAD=0: as before.
export STRATA_PROMPT_AHEAD=${STRATA_PROMPT_AHEAD-256}
# STRATA_KV_HOST_GROW=1 (2026-12-09, batches 89/89b, EXE strata.grow = strata.ahead + this switch, kForkRev rx9060.4: the
#   first start drops the chats saved on the SSD once): the streamed K/V's host copy is pinned as the context grows (one
#   registration an array, re-pinned whole with the GPU idle) instead of 5.16 GiB at start. Same bytes. Start 0.23 GiB
#   pinned, ready 10.0 -> 6.0 s, lowest MemAvailable in the same suites 8.8 -> 14.7 GB; re-pins 2-60 ms each (500k
#   fill: 4 steps to 5.20 GiB); first-token KL across 0.057 / 0.172 vs the floor 0.136 / 0.174; pictures, oversize
#   park and restore, 500k needles 3/3. A pin the RAM refuses later fails that request (a line says so).
#   STRATA_KV_HOST_GROW=0: pinned whole at start, as before.
export STRATA_KV_HOST_GROW=${STRATA_KV_HOST_GROW-1}
# STRATA_ATTN_PRE75=1 (2026-12-10, batch 100, NOTES.md "MTP again"): decode attention through PR #540's chunk kernel (HIP: its
#   wave32 DPP form) in the verify and the MTP draft. qsa_merge_daily_parity: 1172 of 1172 cases bit-identical to the default
#   kernel on gfx1200, x3. Stories at 27k, A B A B: verify 16.51 / 16.66 -> 16.26 / 16.25 ms a window (-1.8%, batch 63 -0.32
#   ms too); kldec drift default vs default 0.0108, PRE75 vs PRE75 0.0089, across 0.0114-0.0133. STRATA_ATTN_PRE75=0: as before.
export STRATA_ATTN_PRE75=${STRATA_ATTN_PRE75:-1}
# STRATA_ATTN_NC=4 (2026-12-10, batch 102, NOTES.md "Decode levers, 2026-12-10 morning"; needs EXE strata.nc4 or later,
#   kForkRev rx9060.8; the first start of a new build drops the chats saved on the SSD once): PRE75's score phase takes 4 cells a step
#   instead of 8. The same scores bit for bit (qsa_merge_daily_parity: 1172 of 1172 cases), but 114 VGPRs instead of 139,
#   so 12 waves a SIMD instead of 10. Microbench, int8 K/V: 3 tokens over 2051 cells 63-69 -> 53-54 us, 1 token +3%.
#   Stories at 27k, A B C A B C: ms a window strata.grow 18.16 / 17.94, strata.nc4 as is 17.87 / 17.92, with NC 4
#   17.81 / 17.75 (verify 15.76 / 15.77 -> 15.73 / 15.65, draft 2.03 / 2.05 -> 1.97 / 2.01): -0.6%, small but the same way
#   in both rounds; kldec drift NC 8 vs NC 4 0.0091 / 0.0068, within the floor. STRATA_ATTN_NC=8: as before.
export STRATA_ATTN_NC=${STRATA_ATTN_NC:-4}
# STRATA_WAVE_PAD=1 (2026-12-10, batches 105-110, NOTES.md "Decode levers, 2026-12-10 morning"; needs EXE strata.pad or later,
#   strata.pad4 = kForkRev rx9060.12): one idle block more in some launches. On this card some grid shapes read memory far
#   below its rate (a grid of exactly 1,024 waves: a cold 2.2 MB read 13.1 -> 8.8 us with one block more); the extra block
#   loads and writes nothing, so the output is the same bit for bit (hc up: byte compare, T 1-4; BF16: mmvf parity 576
#   cases, 0 mismatches). Kernel traces, stories at 27k: the attention layers' K / V projections (Q8_0, 512 rows, 20 a
#   window) 17.0 -> 5.6 us; the T = 3 BF16 projection (128 rows, 10 a window) 13.6 -> 3.3 us; the drafter's small-K matrix
#   kernels (512 blocks, ~4 a window) 17 -> 6 us; every other padded kernel within +-1%. Window A/B, strata.grow -> strata.pad
#   (batch 108): stories 17.97 -> 17.71 ms, chat 17.37 -> 17.16 ms; kldec drift within the run-to-run noise.
#   strata.pad6 (kForkRev rx9060.14, batches 113-115, NOTES.md "Pads, 2026-12-10 afternoon") pads three more short
#   kernels the same way, still bit for bit (BF16 576 cases byte-identical; the MoE row's extra blocks return at the
#   existing n_groups check). Kernel traces, medians: the drafter's hc up 25.9 -> 17.2 us, its Q8_0 gate-up
#   44.6 -> 38.9 us, the 1/2/4-token BF16 128-row projection ~14 -> 3-4 us; about -0.05 ms a window in all. Window A/B,
#   strata.pad4 -> strata.pad6, two rounds (batch 115): 17.58 / 17.59 -> 17.63 / 17.57 ms a window, i.e. within the
#   noise; kldec drift 0.009-0.010 (pad4 against itself 0.006, pad6 against itself 0.013), within the floor.
#   STRATA_WAVE_PAD=0: as before.
export STRATA_WAVE_PAD=${STRATA_WAVE_PAD:-1}
# REASONING_LOOP_RECOVERY=wrap (2026-12-08, NOTES.md "Thinking-loop investigation"; serve/server.py, this fork): past ~125k
#   tokens Qwen4 sometimes thinks "OK. / Executing. / Let me run it." for up to 24k tokens until the thinking budget wraps it
#   up, and pi keeps that in the history (osu-guessr chat: 157k -> 246k in four turns, then compaction). "wrap" ends such a
#   loop the way the budget does (the same wrap-up text; the next prompt is still a prefix the engine holds). The detector
#   reads the thinking's prose only (12-word passages seen 3 times on 25% of it, or 100 lines with < 25 distinct): on all
#   1,486 qwen4 pi thinking turns it fires on the 10 loops and nothing else, 13-48% into the four 16-24k ones (~75k
#   tokens of looping in all). Not yet run on the engine. REASONING_LOOP_RECOVERY= (empty) turns it off.
export REASONING_LOOP_RECOVERY=${REASONING_LOOP_RECOVERY-wrap}
# 2026-12-09 on the engine (NOTES.md "Loop wrap on the engine, and reply re-reads"): 181k replays loop in ~5 of 6, wrap
#   ends each at 5.6-11.8k tokens and a tool call follows; with serve's held_prefix and drain fixes no answer pass or next
#   turn re-read the reply (0 of 18 requests; before: 2 of 6 answer passes, 5 of 12 next turns).
# Park up to 6 GiB in RAM. CONV_CACHE_MIB= uses the engine's automatic RAM budget.
cc=${CONV_CACHE_MIB-6144}
export STRATA_SERVE_TERM_QUIT=${STRATA_SERVE_TERM_QUIT-1}
# CTX=524288 (512k) default since 2026-12-09 (user's call; NOTES.md "512k context, measured"; was 262144). The model is
#   natively 1,048,576 (GGUF qwen4exp.context_length; upstream qwen4_fit.py: no YaRN ever); the engine's "trained context
#   of 262144" warning is its generic fallback, not this model's: 468,651-token prompt read at 2,733 t/s (171.5 s), needles 3/3 to ~422k, decode 83.4 t/s at
#   468k. Costs ~6% short-chat decode (112.0 vs 119.2 t/s mean, one rep each) and 2.58 GiB more pinned K/V. pi's window
#   (models.json contextWindow 500000) leaves ~40k for the reply at its compaction point. CTX=262144 for the old size.
# WARM=1: read the trunk into the page cache in the background (idle I/O class) while the engine loads, so the first
# prompt after a start streams its experts from RAM, not the SSD. Writes STATE/warm.done with the seconds it took.
if [ "${WARM:-0}" = 1 ]; then
    mkdir -p "$st"; rm -f "$st/warm.done"
    ( t0=$(date +%s.%N); nice -n 19 ionice -c 3 cat "$TRUNK" > /dev/null
      echo "warm $(echo "$(date +%s.%N) - $t0" | bc) s" > "$st/warm.done" ) &
fi
LOOKUP_CHAIN=${LOOKUP_CHAIN---lookup-chain 6 --lookup-chain-min 8}   # word-split on purpose: engine flags
# HEADROOM (MiB, default 800): the VRAM left free for the desktop and for prompts. RESERVE=N sets the engine's reserve itself.
#   Up to rx39, resident experts with the GPU picture reader: the engine holds back at least 2048 MiB by itself, so HEADROOM goes in as it is.
#   Every other mode, and rx64 on in all modes (2026-12-23: 92 MiB free with a flat 800, --q4ks), takes the reserve literally, and ROCm's free figure leaves out the desktop's VRAM, so that is added.
#   Without it (2026-12-23, --mmap-experts, 25k-token prompts) the driver evicted VRAM mid-prompt and replies ended in
#   non-finite logits on rx32 and rx39; with it, none.
if [[ -z ${RESERVE:-} ]]; then
    RESERVE=${HEADROOM:-800}
    if (( literal_reserve || ! ${#expert_mode[@]} )) || [[ ${VISION_GPU:-0} != 1 || ${VISION:-1} != 1 ]]; then
        gpu=$(for c in /sys/class/drm/card[0-9]*/device; do echo "$(cat "$c/mem_info_vram_total" 2>/dev/null || echo 0) $c"; done | sort -n | tail -1 | cut -d" " -f2)
        RESERVE=$(( RESERVE + $(cat "$gpu/mem_info_vram_used") / 1048576 ))
    fi
fi
# v0.2.38's layer-major prompt mode (off above; STRATA_PREFILL_LAYER_MAJOR=1 forces it) takes ~1,000 MiB more while it reads a prompt and keeps
# only 192 MiB free by itself: it gets the same reserve.
if (( literal_reserve )); then export STRATA_PREFILL_LM_MARGIN_MIB=${STRATA_PREFILL_LM_MARGIN_MIB-$RESERVE}; fi
# DRAFTER=dflash2 (opt-in): the DFlash2 block drafter (DF2_PACK) in place of the MTP layer, up to 7 drafts a window (DF2_SPEC 8 rows). Sampled chats draw
#   its drafts and judge them by rejection sampling, as the MTP's are (strata.rx72 on). DF2_ROW_CONF: draft j joins the window while the chance that all
#   drafts up to it hold is at least the j-th number (rx73; fitted to this card's cost of a row; empty = --draft-conf DF2_CONF).
#   Measured 2026-12-23, --q4ks at ~25k tokens, stories / code t/s: MTP 108.6 / 123.0 and 106.6 / 121.1, DFlash2 103.6 / 127.0. --iq3xxs: MTP 128.0 / 147.2,
#   DFlash2 124.0 / 144.6. More tokens a window (2.31 against 2.06), but its draft step takes 2.8 ms against 2.0 and it drafts wider. So the MTP stays the default.
#   DF2_PACK: quant-mind's drafter trained on Swift (RadixArk's: ...-dflash2/). DF2_RESERVE_MIB: extra VRAM kept free for its pack and buffers.
if [ "${DRAFTER:-mtp}" = dflash2 ]; then   # (through the run config, serve.sh DF2_CONFIG: the server strips drafter flags from the engine's arguments)
    export DF2_CONFIG=1 DF2_PACK=${DF2_PACK:-$HOME/Documents/Strata/packs/qwen4-35b-a3b-dflash2-swift/dflash2-q8.pack}
    export DF2_USER_ARGS="--spec ${DF2_SPEC:-8} --draft-cap ${DF2_SPEC:-8} --draft-conf ${DF2_CONF:-0.35}"
    export STRATA_DF2_ROW_CONF=${DF2_ROW_CONF-0.15,0.15,0.18,0.21,0.27,0.28,0.45}
    DRAFT_ARGS=()
    RESERVE=$(( RESERVE + ${DF2_RESERVE_MIB:-100} ))
else
    DRAFT_ARGS=(--mtp "$MTP" --mtp-window "${MTP_WINDOW:-8192}" --spec "${SPEC:-3}" --spec-min-p "${SPEC_MIN_P:-0.25}" --mtp-q4 all)
fi
ELASTIC=
if [ "${VIDEO:-0}" = 1 ] && [ "$VISION" = 1 ]; then   # the readers and the control copy that know frame pairs
    readers=$here/../build-q4opt/vision-video
    export STRATA_VIDEO_FPS=${STRATA_VIDEO_FPS:-10} STRATA_VIDEO_MAX_FRAMES=${STRATA_VIDEO_MAX_FRAMES:-1200}
    export STRATA_VIDEO_720P=1
    export VIDEO VISION_CPU_EXE=${VISION_CPU_EXE:-$readers/strata-vision} CTRL=${CTRL:-$HOME/.local/share/strata-rx9060/control-0.1.75.0-video}
else
    readers=$here/../build-q4opt/vision; export VIDEO=0
fi
if [ "${VISION_GPU:-0}" = 1 ] && [ "$VISION" = 1 ]; then   # the control copy whose server gives the VRAM back before the prompt, and the reader without its warm-up picture
    export VISION_GPU VISION_GPU_MIN=${VISION_GPU_MIN:-500} VISION_GPU_EXE=${VISION_GPU_EXE:-$readers/strata-vision-hip} \
        STRATA_VIT_WARMUP=${STRATA_VIT_WARMUP-0} CTRL=${CTRL:-$HOME/.local/share/strata-rx9060/control-0.1.75.0-elastic}
    ELASTIC=--vram-elastic
else
    export VISION_GPU=0
fi
exec "$here/serve.sh" "$st" $ELASTIC \
    --kv int8 --max-context "${CTX:-524288}" --kv-resident 32768 --ple-io direct --vram-reserve-mib "$RESERVE" "${expert_mode[@]}" \
    "${prefill[@]}" "${short_read[@]}" "${DRAFT_ARGS[@]}" --mtp-draft-vocab "${DRAFT_VOCAB:-$here/../terminal/data/draft_vocab_en.bin}" \
    --pcie-frac 0 --adapt-every 2 --adapt-swaps 48 ${cc:+--conversation-cache-mib "$cc"} $LOOKUP_CHAIN "$@"
