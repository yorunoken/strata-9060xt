#!/usr/bin/env bash
# Round 63 (2026-12-07): decode attention variants HIP can run when forced: STRATA_ATTN_PRE75=1 (PR #540's chunk kernel,
# the default kernel's partials bit for bit; default only on gfx103x) and STRATA_ATTN_V3=1 (Turing's default). storyn
# at 27k; attn_chunk_kernel is ~0.95 ms a window at any depth, ~4x its bandwidth floor.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f "[c]make --build" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export REPS=1 VISION=0 STRATA_DECODE_TIMING=1 VRAM_GUARD_MIB=300
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
for k in 1 2; do
  arm at-base$k "smoke storyn"
  arm at-pre$k "smoke storyn" STRATA_ATTN_PRE75=1
  arm at-v3$k "smoke storyn" STRATA_ATTN_V3=1
done
