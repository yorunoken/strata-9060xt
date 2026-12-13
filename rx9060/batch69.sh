#!/usr/bin/env bash
# Round 69 (2026-12-07): Codex's two bit-exact switches together, build-q4opt/strata.topk (built after strata.w11, so it
# has both): STRATA_PF_W11_V2=1 (fused int8 prompt experts reworked: rx9060-w11-REPORT.md) and STRATA_TOPK_SPLIT_HIP=1
# (multi-workgroup decode top-k: rx9060-topk-REPORT.md), vs the launcher as it is (strata.iqd + the hipBLASLt table).
# Part 1: kl (expect 0: both switches are bitwise), cold, deep (105.5k). Part 2: decode at depth, storyn on a 105k prefix.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f "[c]make --build" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export REPS=1 VISION=0 STRATA_DECODE_TIMING=1 STRATA_PREFILL_TIMING=1 VRAM_GUARD_MIB=300 DEEP=112000
NEW=(EXE=$here/../build-q4opt/strata.topk STRATA_PF_W11_V2=1 STRATA_TOPK_SPLIT_HIP=1)
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
arm wt-base1 "kl cold deep"
arm wt-new1 "kl cold deep" "${NEW[@]}"
arm wt-base2 "cold deep"
arm wt-new2 "cold deep" "${NEW[@]}"
printf "kl new vs base: "; python3 "$here/klsrv.py" --cmp "$here/runs/wt-base1/kl.json" "$here/runs/wt-new1/kl.json"
export STORY_CTX=105000 STORY_N=6
for k in 1 2; do
  arm wd-base$k "storyn"
  arm wd-new$k "storyn" "${NEW[@]}"
done
