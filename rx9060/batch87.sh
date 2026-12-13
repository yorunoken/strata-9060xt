#!/usr/bin/env bash
# Round 87 (2026-12-09): STRATA_PROMPT_AHEAD (the prompt path's expert copies ask for N experts ahead) under memory
# pressure. Batch 86b's chat request (req181, 137,960 tokens read at 41,615 reused) read its prompt in 59.8 s with ~0.27 M
# faults in one arm and 81.4 s with 9.5 M (~4.9 KB each) in another: the prompt path's own reads, which STRATA_REFILL_AHEAD
# does not touch. Real use 12-09 03:42: a 21k read at 186k depth took 125 s (76 GB read for 20 GB). Same setup as 86b
# (model files dropped, a hog of HOG_GB incompressible memory per arm, launcher defaults with pictures, REFILL_AHEAD=256
# from the launcher in every arm); the hog defaults to 6 GB here (86b's 4.5 left ~6.2 GB available at the lowest).
# A B A B over AHEADS (default "0 256").
set -u
here=$(cd "$(dirname "$0")" && pwd)
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"; [ -n "${hog:-}" ] && kill "$hog" 2>/dev/null' EXIT
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export VISION=1 EXE=$here/../build-q4opt/strata.ahead CLIENT=$here/persistcheck.py STRATA_TRACE=1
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
  drop "$M" "$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs" "$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsqabl-iq3_xxs"
  rm -f "$here/runs/hog.ready"
  python3 -c "import os, sys, time; b = os.urandom(int(float(sys.argv[1]) * 2**30)); open(sys.argv[2], 'w').write(str(len(b) >> 20)); time.sleep(3600)" "${HOG_GB:-6}" "$here/runs/hog.ready" &
  hog=$!
  until [ -f "$here/runs/hog.ready" ]; do kill -0 "$hog" 2>/dev/null || { echo "hog died"; exit 1; }; sleep 1; done
  echo "== $n (STRATA_PROMPT_AHEAD=$ahead, hog ${HOG_GB:-6} GB): $(grep -E '^(MemAvailable|Cached):' /proc/meminfo | tr -s ' ' | tr '\n' ' ')"
  STRATA_PROMPT_AHEAD=$ahead "$here/loopcheck.sh" "$n" "$cmds"
  kill "$hog" 2>/dev/null; wait "$hog" 2>/dev/null; hog=
  grep -E "experts ahead|refilled|^strata serve: prompt |file tier I/O|no step finished|paused the GPU" "$here/runs/$n/engine.log" 2>/dev/null
  awk '{print $3}' "$here/runs/$n/mem.log" | sort -n | head -1 | sed 's/^/lowest MemAvailable MiB: /'
}
for k in 1 2; do
  for a in ${AHEADS:-0 256}; do arm "pahead-$a-$k" "$a"; done
done
