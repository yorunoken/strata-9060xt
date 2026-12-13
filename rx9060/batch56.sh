#!/usr/bin/env bash
# Round 56 (2026-12-07): prompt switches the engine has but leaves off on gfx1200 (not in these notes before):
# STRATA_PA_FAST=1 (prompt attention with single FP16 q and p), STRATA_PF_GEMM=1 + STRATA_PF_PAD=1 (the prompt's FP16
# projections on Strata's own 128 x 256 WMMA GEMM instead of hipBLASLt), STRATA_SELECT_ALT_MIN_TOKENS=0 (the matrix-core
# block scorer at every length, not only past 28,672). Suites cold (4k / 16k / 30k + the 25.5k prefix) and deep (105.5k).
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export REPS=1 VISION=0 STRATA_DECODE_TIMING=1 STRATA_PREFILL_TIMING=1 VRAM_GUARD_MIB=300 DEEP=112000
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
for k in 1 2; do
  arm sw-base$k "cold deep"
  arm sw-pa$k "cold deep" STRATA_PA_FAST=1
  arm sw-gemm$k "cold deep" STRATA_PF_GEMM=1 STRATA_PF_PAD=1
  arm sw-sel$k "cold deep" STRATA_SELECT_ALT_MIN_TOKENS=0
done
