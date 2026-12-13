#!/usr/bin/env bash
# Round 44 (2026-12-07): STRATA_IO_PREFETCH=0 over a session from a cold start. Batch 43's t-iopf1 read the cold 25.5k
# prompt in 11.4 s (12.6-13.0 s with the read-ahead on) and the SSD read 19.6 GB instead of 31-36 GB; the read-ahead had
# fetched 20+ GB of blobs it never used. Each arm: the model files dropped from the page cache (as after a restart), the
# launcher (launch-check.sh), suites story (25.5k prompt + 3000 + follow-up 2500 tokens) then cold (new 4k / 16k / 30k
# prompts). A B A B.
set -u
here=$(cd "$(dirname "$0")" && pwd)
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
P=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsqabl-iq3_xxs
export REPS=1 VISION=0 STRATA_DECODE_TIMING=1 STRATA_PREFILL_TIMING=1 VRAM_GUARD_MIB=300
drop() {
  python3 - "$@" <<'PY'
import os, sys
for top in sys.argv[1:]:
    for root, _, files in os.walk(top):
        for f in files:
            fd = os.open(os.path.join(root, f), os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
PY
}
arm() {
  local n=$1; shift
  drop "$M" "$P"
  echo "== $n: $(grep -E '^(MemAvailable|Cached):' /proc/meminfo | tr -s ' ' | tr '\n' ' ')"
  env "$@" "$here/launch-check.sh" "$n" "story cold"
}
for k in 1 2; do
  arm io-base$k STRATA_IO_PREFETCH=
  arm io-off$k STRATA_IO_PREFETCH=0
done
python3 "$here/winsum.py" "$here"/runs/io-base1 "$here"/runs/io-off1 "$here"/runs/io-base2 "$here"/runs/io-off2
