#!/usr/bin/env bash
# Tuned Qwen4 launcher for the RX 9060 XT 16 GB. See rx9060/README.md.
args=()
for a in "$@"; do
    if [ "$a" = --abliterated ]; then export ABLITERATED=1; else args+=("$a"); fi
done
set -- "${args[@]}"
if [ "${NOSWAP:-1}" = 1 ] && [ -z "${QWEN4_IN_NOSWAP_SCOPE:-}" ]; then
    export QWEN4_IN_NOSWAP_SCOPE=1
    # Konsole may move the server back into its tab scope.
    tabcg=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
    case $tabcg in */tab\(*\).scope) [ -w "$tabcg/memory.swap.max" ] && echo 0 > "$tabcg/memory.swap.max" ;; esac
    if systemd-run --user --scope --quiet --collect -p MemorySwapMax=0 true 2>/dev/null; then
        exec systemd-run --user --scope --quiet --collect -p MemorySwapMax=0 -- "$(readlink -f "$0")" "$@"
    fi
    echo "qwen4: no systemd user scope (systemd-run failed): Linux may swap this server out (NOSWAP=0 hides this)" >&2
fi
here=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
export MODEL_DIR=${MODEL_DIR:-$HOME/Documents/Strata/models/qwen4-35b-a3b}
M=$MODEL_DIR
q=gsq; [ "${ABLITERATED:-0}" = 1 ] && q=gsqabl
Q=$(echo "$q" | tr a-z A-Z)
export TRUNK=${TRUNK:-$M/trunk40-$Q-IQ3_XXS.gguf} PACK=${PACK:-$HOME/Documents/Strata/packs/qwen4-35b-a3b-$q-iq3_xxs}
MTP=${MTP:-$M/mtp-rt-gsq-native-20261207}
# Leave room for the desktop in addition to the requested free VRAM.
gpu=$(for c in /sys/class/drm/card[0-9]*/device; do echo "$(cat "$c/mem_info_vram_total" 2>/dev/null || echo 0) $c"; done | sort -n | tail -1 | cut -d" " -f2)
used=$(( $(cat "$gpu/mem_info_vram_used") / 1048576 ))
RESERVE=${RESERVE:-$(( ${HEADROOM:-800} + used ))}
export STRATA_REQUEST_LINES=${STRATA_REQUEST_LINES-1} PORT=${PORT:-8080} FOREGROUND=${FOREGROUND-1} VISION=${VISION:-1} STRATA_ARENA_PIN_GIB=${STRATA_ARENA_PIN_GIB:-6} STRATA_ARENA_LOCK=${STRATA_ARENA_LOCK:-0}
export EXE=${EXE:-$here/../build-q4opt/strata} PROFILE=${PROFILE:-$here/expert-profile-trace.bin}
export STRATA_GR_V13=${STRATA_GR_V13-1}
export STRATA_VERIFY_DEVICE_HITS=${STRATA_VERIFY_DEVICE_HITS:-1} STRATA_MMVQ_ROWS1_MAX=${STRATA_MMVQ_ROWS1_MAX:-2048} \
    STRATA_LFUSE=${STRATA_LFUSE:-1} STRATA_ATTN_LANECELL=${STRATA_ATTN_LANECELL:-0} STRATA_FORCE_AVX2=${STRATA_FORCE_AVX2:-1} \
    STRATA_HCD_EXACT=${STRATA_HCD_EXACT:-1} STRATA_HC_UPMIX=${STRATA_HC_UPMIX:-1} STRATA_VERIFY_QDEDUP=${STRATA_VERIFY_QDEDUP:-1} \
    STRATA_RHP_FUSE=${STRATA_RHP_FUSE:-1} STRATA_ROWS_COMBINE=${STRATA_ROWS_COMBINE:-1} \
    STRATA_LDS_DOWN_IQ2=${STRATA_LDS_DOWN_IQ2:-1} STRATA_FUSE_CONVAB=${STRATA_FUSE_CONVAB:-1} \
    STRATA_HOIST_CHAT_DIR=${STRATA_HOIST_CHAT_DIR:-1} STRATA_CACHE_ROOT_SYSTEM=${STRATA_CACHE_ROOT_SYSTEM:-1} \
    STRATA_PF_FUSED_IQD=${STRATA_PF_FUSED_IQD:-1} STRATA_IO_PREFETCH=${STRATA_IO_PREFETCH-0} STRATA_SELECT_ALT_MIN_TOKENS=${STRATA_SELECT_ALT_MIN_TOKENS-0} STRATA_QSA_ROWS=${STRATA_QSA_ROWS:-1} \
    STRATA_HIPBLASLT_TUNING=${STRATA_HIPBLASLT_TUNING-$here/gfx1200-hipblaslt-100401.txt} \
    STRATA_PF_W11_V2=${STRATA_PF_W11_V2:-1} STRATA_TOPK_SPLIT_HIP=${STRATA_TOPK_SPLIT_HIP:-1}
export HSA_USERPTR_FOR_PAGED_MEM=${HSA_USERPTR_FOR_PAGED_MEM-0}
export STRATA_PARK_OVERSIZE_SPILL=${STRATA_PARK_OVERSIZE_SPILL:-1}
export STRATA_REFILL_AHEAD=${STRATA_REFILL_AHEAD-256}
export STRATA_PROMPT_AHEAD=${STRATA_PROMPT_AHEAD-256}
export STRATA_KV_HOST_GROW=${STRATA_KV_HOST_GROW-1}
export STRATA_ATTN_PRE75=${STRATA_ATTN_PRE75:-1}
export STRATA_ATTN_NC=${STRATA_ATTN_NC:-4}
export STRATA_WAVE_PAD=${STRATA_WAVE_PAD:-1}
export REASONING_LOOP_RECOVERY=${REASONING_LOOP_RECOVERY-wrap}
cc=${CONV_CACHE_MIB-1024}
sp=${SPILL_PERSIST-1}
st=${STATE:-$HOME/.local/state/strata-rx9060}
if [ "${WARM:-0}" = 1 ]; then
    mkdir -p "$st"; rm -f "$st/warm.done"
    ( t0=$(date +%s.%N); nice -n 19 ionice -c 3 cat "$TRUNK" > /dev/null
      echo "warm $(echo "$(date +%s.%N) - $t0" | bc) s" > "$st/warm.done" ) &
fi
LOOKUP_CHAIN=${LOOKUP_CHAIN---lookup-chain 6 --lookup-chain-min 8}
if [ "${DRAFTER:-mtp}" = dflash2 ]; then
    export DF2_CONFIG=1 DF2_PACK=${DF2_PACK:-$HOME/Documents/Strata/packs/qwen4-35b-a3b-dflash2/dflash2-q8.pack}
    export DF2_USER_ARGS="--spec ${DF2_SPEC:-8} --draft-cap ${DF2_SPEC:-8} --draft-conf ${DF2_CONF:-0.35}${DF2_SHORT_READ:+ --short-read $DF2_SHORT_READ}"
    DRAFT_ARGS=()
    RESERVE=$(( RESERVE + ${DF2_RESERVE_MIB:-700} ))
else
    DRAFT_ARGS=(--mtp "$MTP" --mtp-window "${MTP_WINDOW:-8192}" --spec 3 --spec-min-p 0.25 --mtp-q4 all)
fi
exec "$here/serve.sh" "$st" \
    --kv int8 --max-context "${CTX:-524288}" --kv-resident 32768 --ple-io direct --vram-reserve-mib "$RESERVE" --mmap-experts \
    --prefill 32768 "${DRAFT_ARGS[@]}" --mtp-draft-vocab "${DRAFT_VOCAB:-$here/../terminal/data/draft_vocab_en.bin}" \
    --pcie-frac 0 --adapt-every 2 --adapt-swaps 48 ${cc:+--conversation-cache-mib "$cc"} ${sp:+--conversation-spill-persist} $LOOKUP_CHAIN "$@"
