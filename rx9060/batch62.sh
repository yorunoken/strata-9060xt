#!/usr/bin/env bash
# Round 62 (2026-12-07): STRATA_QSA_ROWS=1 (the decode block scorer as block_scores_rows_kernel, the same bits) at the
# depths batch 61 did not cover: storyn on the 27k prefix and the decode suite (short prompts, greedy: the replies
# must match the default's word for word).
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f "[c]make --build" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export REPS=2 VISION=0 STRATA_DECODE_TIMING=1 VRAM_GUARD_MIB=300
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
for k in 1 2; do
  arm qr-base$k "decode storyn"
  arm qr-rows$k "decode storyn" STRATA_QSA_ROWS=1
done
