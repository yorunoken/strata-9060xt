#!/usr/bin/env bash
# Round 65 (2026-12-07): list the prompt path's hipBLASLt GEMM shapes (a one-row table makes every shape print its
# "no calibration" line), for a gfx1200 / hipBLASLt 1.4.1 (100401) table.
set -u
here=$(cd "$(dirname "$0")" && pwd)
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f "[c]make --build" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export REPS=1 VISION=0 VRAM_GUARD_MIB=300
env STRATA_HIPBLASLT_TUNING=/tmp/claude-1000/s/533515463969/scratchpad/dummy-lt.txt STRATA_HIPBLASLT_VERBOSE=1 \
  "$here/launch-check.sh" lt-shapes "smoke cold"
grep -a "no calibration" "$here/runs/lt-shapes/engine.log" | sed 's/.*dtype=//' | sort | uniq -c
