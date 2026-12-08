#!/usr/bin/env bash
# The stock engine on the same model files and engine flags as run-qwen4-strata.sh, with none of the launcher's STRATA_*
# switches or ROCm settings: the reference for "what do our changes cost or gain". EXE (default: the v0.2.29 build in
# ../../strata-v0229), PORT, STATE, VISION as the launcher. Used through launch-check.sh with LAUNCHER=this file.
here=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export TRUNK=${TRUNK:-$M/trunk40-GSQABL-IQ3_XXS.gguf} PACK=${PACK:-$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsqabl-iq3_xxs}
MTP=${MTP:-$M/mtp-rt-gsq-native-20261207}
gpu=$(for c in /sys/class/drm/card[0-9]*/device; do echo "$(cat "$c/mem_info_vram_total" 2>/dev/null || echo 0) $c"; done | sort -n | tail -1 | cut -d" " -f2)
RESERVE=${RESERVE:-$(( ${HEADROOM:-800} + $(cat "$gpu/mem_info_vram_used") / 1048576 ))}
export STRATA_REQUEST_LINES=1 PORT=${PORT:-8080} FOREGROUND=${FOREGROUND-1} VISION=${VISION:-0} \
    EXE=${EXE:-$here/../../strata-v0229/build-gfx1200/strata} PROFILE=${PROFILE:-$M/expert-profile-trace.bin}
exec "$here/serve.sh" "${STATE:-$HOME/.local/state/strata-stock}" \
    --kv int8 --max-context "${CTX:-262144}" --kv-resident 32768 --ple-io direct --vram-reserve-mib "$RESERVE" --mmap-experts \
    --prefill 32768 --mtp "$MTP" --mtp-window "${MTP_WINDOW:-8192}" --spec 3 --spec-min-p 0.25 --mtp-draft-vocab "$here/../terminal/data/draft_vocab_en.bin" \
    --pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48 "$@"
