#!/usr/bin/env bash
# Round 66 (2026-12-07): a hipBLASLt table calibrated on this card (rx9060/gfx1200-hipblaslt-100401.txt, tune_hipblaslt on
# the prompt's GEMM shapes) vs the engine's gfx12 default (no table: plain hipBLAS). Suites kl, cold, deep; A B A B.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f "[c]make --build" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export REPS=1 VISION=0 STRATA_DECODE_TIMING=1 STRATA_PREFILL_TIMING=1 VRAM_GUARD_MIB=300 DEEP=112000
T=$here/gfx1200-hipblaslt-100401.txt
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
arm lt-base1 "kl cold deep"
arm lt-tab1 "kl cold deep" STRATA_HIPBLASLT_TUNING=$T STRATA_HIPBLASLT_VERBOSE=1
arm lt-base2 "cold deep"
arm lt-tab2 "cold deep" STRATA_HIPBLASLT_TUNING=$T
printf "%-9s " lt-tab1; python3 "$here/klsrv.py" --cmp "$here/runs/lt-base1/kl.json" "$here/runs/lt-tab1/kl.json"
python3 "$here/phases.py" "$here/runs/lt-base1" "$here/runs/lt-tab1" "$here/runs/lt-base2" "$here/runs/lt-tab2"
for r in lt-base1 lt-tab1 lt-base2 lt-tab2; do echo "== $r"; grep -a -o "prefill timing: [0-9]* tokens, GPU timeline [0-9]* ms.*" "$here/runs/$r/engine.log" | awk '$3>=3000' | sed -E 's/host staging [0-9]+ ms: //' | grep -o -E "^prefill timing: [0-9]+ tokens, GPU timeline [0-9]+ ms|gdn [0-9]+|qsa proj [0-9]+|router\+shared [0-9]+|gdn out proj [0-9]+" | paste -sd' ' | sed 's/prefill timing/\nprefill timing/g'; done
