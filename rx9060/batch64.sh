#!/usr/bin/env bash
# Round 64 (2026-12-07): STRATA_ATTN_PRE75=1 decode quality. kldec (12 prompts x 200 greedy tokens, top-20 logprobs at
# every token): KL(default, PRE75) against the run-to-run floor KL(default, default).
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f "[c]make --build" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export REPS=1 VISION=0 VRAM_GUARD_MIB=300
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
arm kd-base1 kldec
arm kd-pre1 kldec STRATA_ATTN_PRE75=1
arm kd-base2 kldec
arm kd-pre2 kldec STRATA_ATTN_PRE75=1
for t in kd-base2 kd-pre1 kd-pre2; do printf "%-9s " $t; python3 "$here/kldec.py" --cmp "$here/runs/kd-base1/kldec.json" "$here/runs/$t/kldec.json" | tail -1; done
printf "%-9s " "pre1/pre2"; python3 "$here/kldec.py" --cmp "$here/runs/kd-pre1/kldec.json" "$here/runs/kd-pre2/kldec.json" | tail -1
