#!/usr/bin/env bash
# Round 55 (2026-12-07): prompt chunk size at long context: a 105.5k needle fill (suite deep, DEEP=112000) with the
# launcher's 16384 chunks vs --prefill 8192 vs --prefill 4096, then the cold-start first prompt (model files dropped from
# the page cache, suite story's 25.5k prompt) 16384 vs 4096. Batch 54: smaller chunks no slower at 4k-30k, fewer pauses.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
P=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsqabl-iq3_xxs
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export REPS=1 VISION=0 STRATA_DECODE_TIMING=1 STRATA_PREFILL_TIMING=1 VRAM_GUARD_MIB=300 DEEP=112000
drop() { python3 - "$@" <<'PY'
import os, sys
for top in sys.argv[1:]:
    for root, _, files in os.walk(top):
        for f in files:
            fd = os.open(os.path.join(root, f), os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
PY
}
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
carm() { local n=$1 s=$2; shift 2; drop "$M" "$P"; env "$@" "$here/launch-check.sh" "$n" "$s"; }
for k in 1 2; do
  arm dp16$k deep
  arm dp8$k deep EXTRA="--prefill 8192"
  arm dp4$k deep EXTRA="--prefill 4096"
done
for k in 1 2; do
  carm cs16$k story
  carm cs4$k story EXTRA="--prefill 4096"
done
