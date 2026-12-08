#!/usr/bin/env bash
# Round 43 (2026-12-07): the first request after a start (TTFT). Each arm drops the model files from the page cache
# (posix_fadvise DONTNEED, as after a restart), starts the launcher (launch-check.sh) and runs the story suite (25.5k
# prompt, then decode). Arms: base; WARM=1 (the launcher reads the trunk in the background at idle I/O priority while
# the engine loads; the bench waits for that read to finish, as a user would type for a few seconds); STRATA_IO_PREFETCH=0
# (the file tier's Linux read-ahead off: c1-base's first request read 22.8 GB ahead and used 451 of 3681 blobs).
# A B C A B C.
set -u
here=$(cd "$(dirname "$0")" && pwd)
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
  env "$@" "$here/launch-check.sh" "$n" story
  [ -f "$here/runs/$n/warm.done" ] && cat "$here/runs/$n/warm.done"
}
for k in 1 2; do
  arm t-base$k WARM=0
  arm t-warm$k WARM=1 WAIT_WARM=1
  arm t-iopf$k WARM=0 STRATA_IO_PREFETCH=0
done
