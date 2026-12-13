#!/usr/bin/env bash
# Round 67 (2026-12-07): the launcher's hipBLASLt table (6 token buckets, 90 rows) vs one calibrated at 14 buckets
# (64 .. 16384, 210 rows), for prompts between the old buckets (follow-up chat turns of 1-6k tokens). Suites kl (24
# prompts of 800-6000 tokens; GPU timeline per prompt) and cold; A B A B.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f "[c]make --build" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export REPS=1 VISION=0 STRATA_PREFILL_TIMING=1 VRAM_GUARD_MIB=300
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
for k in 1 2; do
  arm lb-b6$k "kl cold"
  arm lb-b14$k "kl cold" STRATA_HIPBLASLT_TUNING=$here/gfx1200-hipblaslt-100401-b14.txt
done
for r in lb-b61 lb-b141 lb-b62 lb-b142; do
  grep -a -o "prefill timing: [0-9]* tokens, GPU timeline [0-9]* ms" "$here/runs/$r/engine.log" | awk -v r=$r '$3>=700 && $3<8000 {n++; t+=$3; ms+=$6} $3>=8000 {big=big" "$3":"$6} END {printf "%-8s %d prompts of 0.7-8k: %d tokens in %d ms (%.0f t/s GPU)  big:%s\n", r, n, t, ms, t/ms*1000, big}'
done
printf "kl b14 vs b6: "; python3 "$here/klsrv.py" --cmp "$here/runs/lb-b61/kl.json" "$here/runs/lb-b141/kl.json"
