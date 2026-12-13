#!/usr/bin/env bash
# Round 53 (2026-12-07): STRATA_MLP_FUSE when it engages (needs STRATA_TSUM=0; batch 51's trace: 883 kernels a window vs
# ~1040), measured as medians over 10 story requests a arm on a cached 27k prefix (storyn, winmed.py), since the desktop
# gives 1-6 s driver pauses a request. strata.mlp, arms: default (TSUM on), TSUM=0, TSUM=0 + MLP_FUSE=3. A B C A B C.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export REPS=1 VISION=0 STRATA_DECODE_TIMING=1 VRAM_GUARD_MIB=300 EXE=$here/../build-q4opt/strata.mlp
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
for k in 1 2; do
  arm mfd$k storyn
  arm mft$k storyn STRATA_TSUM=0
  arm mff$k storyn STRATA_TSUM=0 STRATA_MLP_FUSE=3
done
LAST=10 python3 "$here/winmed.py" "$here"/runs/mfd1 "$here"/runs/mft1 "$here"/runs/mff1 "$here"/runs/mfd2 "$here"/runs/mft2 "$here"/runs/mff2
