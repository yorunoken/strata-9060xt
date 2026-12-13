#!/usr/bin/env bash
# One GPU job at a time: waits for runs/BENCH.lock, takes it, runs CMD with a time limit, gives it back (2026-12-12).
# usage: gpu.sh [-t SECONDS] CMD...   never runs beside a game or the user's own engine; exit 75 when it could not start
set -u
here=$(cd "$(dirname "$0")" && pwd); L=$here/runs/BENCH.lock; lim=300
[ "${1:-}" = -t ] && { lim=$2; shift 2; }
busy() { "$here/game.sh" > /dev/null || pgrep -x 'strata\..*|strata-host' > /dev/null; }
hold() { [ -e "$here/runs/GPU-HOLD" ] && { echo "gpu.sh: GPU ON HOLD, the user is using the card. Nothing was run. Do not retry and do not go around this script: go on with code, ISA reading and builds (nice -n 19), and list the GPU checks that are still open in your report." >&2; exit 75; }; }
for _ in $(seq 1 900); do
  hold
  if ! busy && ( set -C; echo "$$ $*" > "$L" ) 2>/dev/null; then
    trap 'rm -f "$L"' EXIT
    timeout -k 10 "$lim" "$@"; exit $?
  fi
  sleep 2
done
echo "gpu.sh: the GPU stayed busy for 30 minutes: not started" >&2; exit 75
