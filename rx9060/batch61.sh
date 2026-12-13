#!/usr/bin/env bash
# Round 61 (2026-12-07): decode at depth (storyn on a ~105k prefix, STORY_N=6): the decode block scorer
# (block_scores_multi_kernel, a warp per block with 5 shuffles a head) vs its two bit-exact alternatives,
# STRATA_QSA_ROWS=1 (block_scores_rows_kernel) and STRATA_SCORES_HALVE=1 (block_scores_halve_kernel).
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f "[c]make --build" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export REPS=1 VISION=0 STRATA_DECODE_TIMING=1 VRAM_GUARD_MIB=300 STORY_CTX=105000 STORY_N=6
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
for k in 1 2; do
  arm ds-base$k "storyn"
  arm ds-rows$k "storyn" STRATA_QSA_ROWS=1
  arm ds-halve$k "storyn" STRATA_SCORES_HALVE=1
done
