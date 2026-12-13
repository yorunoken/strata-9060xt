#!/usr/bin/env bash
# Round 57 (2026-12-07): batch 56's two prompt wins checked for quality and decode. Arms: the launcher (ref, twice: the
# second run gives the run-to-run KL floor), STRATA_SELECT_ALT_MIN_TOKENS=0 (the matrix-core block scorer, FP32-level, at
# every length), and that + STRATA_PA_FAST=1 (FP16 q and p in the prompt attention). Suites kl (klsrv first-token
# top-20, 24 prompts of 800-6000 tokens), cold, storyn (decode medians after a 27k prompt).
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f "[c]make --build" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export REPS=1 VISION=0 STRATA_DECODE_TIMING=1 STRATA_PREFILL_TIMING=1 VRAM_GUARD_MIB=300
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
arm q-ref1 "kl cold storyn"
arm q-sel1 "kl cold storyn" STRATA_SELECT_ALT_MIN_TOKENS=0
arm q-selpa1 "kl cold storyn" STRATA_SELECT_ALT_MIN_TOKENS=0 STRATA_PA_FAST=1
arm q-ref2 "kl cold storyn"
arm q-sel2 "cold storyn" STRATA_SELECT_ALT_MIN_TOKENS=0
arm q-selpa2 "cold storyn" STRATA_SELECT_ALT_MIN_TOKENS=0 STRATA_PA_FAST=1
for t in q-ref2 q-sel1 q-selpa1; do printf "%-9s " $t; python3 "$here/klsrv.py" --cmp "$here/runs/q-ref1/kl.json" "$here/runs/$t/kl.json"; done
printf "%-9s " "sel/selpa"; python3 "$here/klsrv.py" --cmp "$here/runs/q-sel1/kl.json" "$here/runs/q-selpa1/kl.json"
