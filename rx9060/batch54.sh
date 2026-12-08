#!/usr/bin/env bash
# Round 54 (2026-12-07): prompt chunk size with the fused int8 experts (no per-chunk FP16 dequant any more). The launcher
# passes --prefill 32768, which the engine halves to 16384 so the chunk buffers fit in the expert cache (they borrow its
# slots). Arms: launcher (16384), --prefill 8192, --prefill 4096 (extra args override). Suites cold (new 4k / 16k / 30k)
# and storyn (27k prefix, then 10 x 500-token decode on it: winmed medians). A B C A B C.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export REPS=1 VISION=0 STRATA_DECODE_TIMING=1 STRATA_PREFILL_TIMING=1 VRAM_GUARD_MIB=300
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
for k in 1 2; do
  arm pc16$k "cold storyn"
  arm pc8$k "cold storyn" EXTRA="--prefill 8192"
  arm pc4$k "cold storyn" EXTRA="--prefill 4096"
done
LAST=10 python3 "$here/winmed.py" "$here"/runs/pc161 "$here"/runs/pc81 "$here"/runs/pc41 "$here"/runs/pc162 "$here"/runs/pc82 "$here"/runs/pc42
