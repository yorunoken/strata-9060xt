#!/usr/bin/env bash
# Round 88 (2026-12-09): --lookup-chain 6 gated by --lookup-chain-min M (the shortest context match it extends on;
# batch 59/60 ran the default 3). Batch 59: whole-file edits +13%, stories -0.5..-1.5%; batch 60: apply_patch diffs
# +0-2%. A longer minimum should keep the edit gain and drop the prose loss (fewer short, wrong matches). Exact
# (verification), so only speed moves. Launcher defaults (ISTA GSQ, strata.refill), suites edit, patch, storyn.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f "[c]make --build" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export REPS=1 VISION=0 STRATA_DECODE_TIMING=1 VRAM_GUARD_MIB=300
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQ-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
for k in 1 2; do
  arm lm-off$k "edit patch storyn"
  arm lm-3-$k "edit patch storyn" EXTRA="--lookup-chain 6"
  arm lm-8-$k "edit patch storyn" EXTRA="--lookup-chain 6 --lookup-chain-min 8"
  arm lm-16-$k "edit patch storyn" EXTRA="--lookup-chain 6 --lookup-chain-min 16"
done
