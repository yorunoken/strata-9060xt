#!/usr/bin/env bash
# Round 86b (2026-12-09): batch 86 under memory pressure, the condition of the 12-09 ~03:00 stall (MemAvailable ~7 GB with
# qwen4 running, 10 GB in zram, GGUF 3.5 of 14 GB cached, refill faults ~10 KB each). Batch 86 had ~9.8 GB available and
# its faults averaged ~800 KB: the kernel's own read-ahead worked and the arms tied. Here a hog holds HOG_GB (default
# 4.5) of incompressible memory (zram cannot shrink it) from before the start to the end of each arm, and STRATA_TRACE=1
# times the refill itself ("strata trace: refilled N slots ... in X ms"). A B A B.
set -u
here=$(cd "$(dirname "$0")" && pwd)
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"; [ -n "${hog:-}" ] && kill "$hog" 2>/dev/null' EXIT
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
P=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsqabl-iq3_xxs
export VISION=1 EXE=$here/../build-q4opt/strata.refill CLIENT=$here/persistcheck.py STRATA_TRACE=1
cmds=$here/runs/batch86.cmds
echo "$here/runs/loop-caps/req181.json new:Say-hello. chat" > "$cmds"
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
  local n=$1 ahead=$2
  drop "$M" "$P"
  rm -f "$here/runs/hog.ready"
  python3 -c "import os, sys, time; b = os.urandom(int(float(sys.argv[1]) * 2**30)); open(sys.argv[2], 'w').write(str(len(b) >> 20)); time.sleep(3600)" "${HOG_GB:-4.5}" "$here/runs/hog.ready" &
  hog=$!
  until [ -f "$here/runs/hog.ready" ]; do kill -0 "$hog" 2>/dev/null || { echo "hog died"; exit 1; }; sleep 1; done
  echo "== $n (STRATA_REFILL_AHEAD=$ahead, hog ${HOG_GB:-4.5} GB): $(grep -E '^(MemAvailable|Cached):' /proc/meminfo | tr -s ' ' | tr '\n' ' ')"
  STRATA_REFILL_AHEAD=$ahead "$here/loopcheck.sh" "$n" "$cmds"
  kill "$hog" 2>/dev/null; wait "$hog" 2>/dev/null; hog=
  grep -E "refill asks|refilled|^strata serve: prompt |file tier I/O|no step finished|paused the GPU" "$here/runs/$n/engine.log" 2>/dev/null
  awk '{print $3}' "$here/runs/$n/mem.log" | sort -n | head -1 | sed 's/^/lowest MemAvailable MiB: /'
}
for k in 1 2; do
  arm "refill-pr-off$k" 0
  arm "refill-pr-on$k" 256
done
