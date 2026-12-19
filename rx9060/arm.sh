#!/usr/bin/env bash
# One decode/prefill arm on the launcher's recipe plus extra engine args.
# usage: arm.sh NAME "SUITES" [extra engine args...]   env: REPS, EXE, STRATA_*
here=$(cd "$(dirname "$0")" && pwd)
name=$1; suites=$2; shift 2
MTP=$HOME/Documents/Strata/models/qwen4-35b-a3b/mtp-rt-gsq-native-20261207
# ROCm's free-VRAM figure ignores the desktop's graphics memory: keep the tested headroom (2560 MiB at a 1280 MiB desktop).
gpu=$(for c in /sys/class/drm/card[0-9]*/device; do echo "$(cat "$c/mem_info_vram_total" 2>/dev/null || echo 0) $c"; done | sort -n | tail -1 | cut -d" " -f2)
used=$(( $(cat "$gpu/mem_info_vram_used") / 1048576 ))
RESERVE=${RESERVE:-$(( 2560 + (used > 1280 ? used - 1280 : 0) ))}
echo "arm $name: desktop VRAM ${used} MiB, reserve ${RESERVE} MiB"
export STRATA_ARENA_PIN_GIB=${STRATA_ARENA_PIN_GIB:-6} STRATA_ARENA_LOCK=${STRATA_ARENA_LOCK:-0} STRATA_DECODE_TIMING=${STRATA_DECODE_TIMING:-1}
exec "$here/run.sh" "$here/runs/$name" "$suites" --kv int8 --max-context "${CTX:-262144}" --kv-resident 32768 --ple-io direct \
    --vram-reserve-mib "$RESERVE" --mmap-experts --prefill 32768 --mtp "${MTPDIR:-$MTP}" \
    --mtp-draft-vocab "$here/../terminal/data/draft_vocab_en.bin" "$@"
