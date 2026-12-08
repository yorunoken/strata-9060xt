#!/usr/bin/env bash
# Round 58 (2026-12-07): the fused prompt experts' resident blocks per WGP on this 32-CU card (upstream measured its
# gfx12 rule on the 64-CU R9700): STRATA_PF_OCC_W (the occupancy variants: gate/up, default 4) and STRATA_PF_OCC (the
# plain launches: the downs, default 2x the occupancy API's answer). Same work items and arithmetic: outputs unchanged.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f "[c]make --build" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export REPS=1 VISION=0 STRATA_PREFILL_TIMING=1 VRAM_GUARD_MIB=300 DEEP=112000
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
for k in 1 2; do
  arm oc-base$k "cold deep"
  arm oc-w3$k "cold deep" STRATA_PF_OCC_W=3
  arm oc-w6$k "cold deep" STRATA_PF_OCC_W=6
  arm oc-d4$k "cold deep" STRATA_PF_OCC=4
done
