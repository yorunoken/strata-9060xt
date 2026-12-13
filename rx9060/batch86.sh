#!/usr/bin/env bash
# Round 86 (2026-12-09): STRATA_REFILL_AHEAD (strata.refill, kForkRev rx9060.2). After a prompt, the slots the prompt path
# borrowed from the VRAM expert cache are refilled from the mapped GGUF one page fault at a time; on 12-09 ~03:00 that
# held a new pi chat's first token 84 s (9.5 GB at ~110 MB/s, NOTES.md "Stuck at 43,731"). The arm with 256 asks the OS
# for the next 256 lent experts ahead, as the startup profile fill does (STRATA_FILL_AHEAD, 4.5 GB/s there).
# Each arm: the model files dropped from the page cache, the launcher with the real defaults (512k, pictures on) through
# loopcheck.sh, then req181's system prompt as a new chat (41.6k read from 0) and req181's whole chat (~138k more read).
# Compare per arm: first token of each step, and the engine's "prompt ... read in" and "file tier I/O" lines.
# A B A B. Needs the GPU to itself: qwen4 stopped, no game.
set -u
here=$(cd "$(dirname "$0")" && pwd)
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
P=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsqabl-iq3_xxs
export VISION=1 EXE=$here/../build-q4opt/strata.refill CLIENT=$here/persistcheck.py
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
  echo "== $n (STRATA_REFILL_AHEAD=$ahead): $(grep -E '^(MemAvailable|Cached):' /proc/meminfo | tr -s ' ' | tr '\n' ' ')"
  STRATA_REFILL_AHEAD=$ahead "$here/loopcheck.sh" "$n" "$cmds"
  grep -E "refill asks|^strata serve: prompt |file tier I/O|no step finished" "$here/runs/$n/engine.log" 2>/dev/null
}
for k in 1 2; do
  arm "refill-off$k" 0
  arm "refill-on$k" 256
done
