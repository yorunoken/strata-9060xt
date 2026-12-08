#!/usr/bin/env bash
# Round 59 (2026-12-07): --lookup-chain K (opt-in engine flag: after the MTP's drafts, up to K prompt-lookup drafts
# that continue a context match of >= 3 tokens; verification is exact, so only speed moves). Suites edit (4 whole-file
# code edits, greedy, thinking off) and storyn (stories, thinking on, sampled: where lookups rarely match).
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f "[c]make --build" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export REPS=1 VISION=0 STRATA_DECODE_TIMING=1 VRAM_GUARD_MIB=300
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
for k in 1 2; do
  arm lc0$k "edit storyn"
  arm lc3$k "edit storyn" EXTRA="--lookup-chain 3"
  arm lc6$k "edit storyn" EXTRA="--lookup-chain 6"
done
