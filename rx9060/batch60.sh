#!/usr/bin/env bash
# Round 60 (2026-12-07): --lookup-chain 6 vs off on apply_patch-style diffs (suite patch), the closest to how Codex
# edits files; batch 59 measured whole-file edits (+13%) and stories (-0.5..-1.5%).
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f "[c]make --build" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export REPS=2 VISION=0 STRATA_DECODE_TIMING=1 VRAM_GUARD_MIB=300
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
for k in 1 2; do
  arm pt0$k "patch"
  arm pt6$k "patch" EXTRA="--lookup-chain 6"
done
