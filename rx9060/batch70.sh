#!/usr/bin/env bash
# Round 70 (2026-12-07): where batch 69's first-token KL 0.007 (strata.topk + W11_V2 + TOPK_SPLIT_HIP vs the launcher)
# comes from. kl suite only, each arm vs wt-base1: the launcher again (floor), strata.topk with no switch, W11_V2 only,
# TOPK_SPLIT_HIP only.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f "[c]make --build" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export REPS=1 VISION=0 VRAM_GUARD_MIB=300
B=$here/../build-q4opt/strata.topk
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
arm wk-base "kl"
arm wk-bin "kl" EXE=$B
arm wk-w11 "kl" EXE=$B STRATA_PF_W11_V2=1
arm wk-topk "kl" EXE=$B STRATA_TOPK_SPLIT_HIP=1
for t in wk-base wk-bin wk-w11 wk-topk wt-new1; do printf "%-8s vs wt-base1: " $t; python3 "$here/klsrv.py" --cmp "$here/runs/wt-base1/kl.json" "$here/runs/$t/kl.json"; done
