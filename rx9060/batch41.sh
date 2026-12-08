#!/usr/bin/env bash
# Batch 41: THP defrag "never" vs the system's own setting (defer+madvise), against the GPU driver pauses ("Linux moved
# memory the GPU uses") on a cold start. Order A B B A (two flips). Each arm: the model files dropped from the page cache
# (posix_fadvise DONTNEED, so the first request reads its experts from the SSD as after a restart), the launcher started
# by launch-check.sh, suites codexnew + story. sudo for the THP file: asks once, kept fresh; the setting is restored on exit.
set -u
here=$(cd "$(dirname "$0")" && pwd)
F=/sys/kernel/mm/transparent_hugepage/defrag
orig=$(sed 's/.*\[\(.*\)\].*/\1/' "$F")
sudo -v || exit 1
( while sleep 50; do sudo -n -v || exit; done ) &
keep=$!
trap 'echo "$orig" | sudo -n tee "$F" > /dev/null; kill $keep 2>/dev/null; echo "THP defrag back to: $(cat "$F")"' EXIT
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
P=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsqabl-iq3_xxs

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

for arm in "base:$orig" never:never never2:never "base2:$orig"; do
  name=${arm%%:*}; val=${arm#*:}
  echo "$val" | sudo -n tee "$F" > /dev/null || { echo "could not set $F"; exit 1; }
  drop "$M" "$P"
  echo "== b41-$name: defrag $(cat "$F"); $(grep -E '^(MemAvailable|Cached):' /proc/meminfo | tr -s ' ' | tr '\n' ' ')"
  "$here/launch-check.sh" "b41-$name" "codexnew story"
done
