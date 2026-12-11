#!/usr/bin/env bash
# The launcher itself (run-qwen4-strata.sh, what `qwen4` runs) on a spare port and state folder: start, wait for ready,
# run sbench suites, stop. RAM guard as run.sh; the VRAM guard trips below VRAM_GUARD_MIB free (default 400: the launcher
# leaves ~800 MiB free after load by design, so run.sh's 1024 trips on a normal start).
# usage: launch-check.sh NAME "SUITES"   env: PORT (8098), anything the launcher reads (VISION, EXE, STRATA_*, ...)
set -u
here=$(cd "$(dirname "$0")" && pwd)
out=$here/runs/$1; suites=$2
export PORT=${PORT:-8098} STATE=$out FOREGROUND= SPILL_PERSIST=${SPILL_PERSIST-}
# (persist off unless set: a test engine of another identity would empty the real chats kept on the SSD; with
# SPILL_PERSIST=1 give it its own folder, EXTRA="--conversation-spill-dir DIR")
[ -e "$out/server.log" ] && { echo "run dir $out already has a server.log: pick a new name"; exit 1; }
mkdir -p "$out"
started_ns=$(date +%s%N)
setsid "${LAUNCHER:-$here/run-qwen4-strata.sh}" ${EXTRA:-} &   # EXTRA: engine args, word-split; LAUNCHER: another start script (stock-qwen4.sh)
pg=$!
stop() { kill -TERM -- -"$pg" 2>/dev/null; for _ in $(seq 60); do kill -0 "$pg" 2>/dev/null || break; sleep 1; done; kill -KILL -- -"$pg" 2>/dev/null; }
trap stop EXIT
( while kill -0 "$pg" 2>/dev/null; do
    a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    v=$(( $(cat /sys/class/drm/card1/device/mem_info_vram_used) / 1048576 ))
    echo "$(date +%T) avail ${a} MiB vram ${v} MiB" >> "$out/mem.log"
    if [[ ${SBENCH_EXCLUSIVE:-0} == 1 ]] && ps -eo ppid=,pgid=,comm= | awk -v g="$pg" '$1 != g && $2 != g && $3 ~ /^strata/ {found=1} END {exit !found}'; then
      echo "another engine started" | tee "$out/TRIP"; kill -TERM -- -"$pg"; break
    fi
    if [ "$a" -lt 4096 ]; then echo "RAM guard: ${a} MiB" | tee "$out/TRIP"; kill -TERM -- -"$pg"; fi
    if [ $(( 16304 - v )) -lt "${VRAM_GUARD_MIB:-400}" ]; then echo "VRAM guard: ${v} MiB used" | tee "$out/TRIP"; kill -TERM -- -"$pg"; fi
    sleep 2; done ) &
t0=$(date +%s)
until grep -q '^ready:' "$out/server.log" 2>/dev/null; do
  kill -0 "$pg" 2>/dev/null || { echo "server exited before ready"; tail -20 "$out/server.log"; exit 1; }
  [ $(( $(date +%s) - t0 )) -gt 600 ] && { echo "no ready after 600 s"; exit 1; }
  sleep "${READY_POLL_S:-2}"
done
echo "$(( ($(date +%s%N) - started_ns) / 1000000 ))" > "$out/ready-ms.txt"
echo "ready after $(( $(date +%s) - t0 )) s; $(grep -a -i -E 'vision|picture' "$out/server.log" | head -3 | tr '\n' ' ')"
if [ -n "${WAIT_WARM:-}" ]; then   # WARM=1: wait for the launcher's page-cache read, as a user types for a few seconds
  until [ -f "$out/warm.done" ]; do sleep 1; done
  echo "warm read done $(( $(date +%s) - t0 )) s after the start: $(cat "$out/warm.done")"
fi
SBENCH_PGID=$pg python3 "$here/sbench.py" "$PORT" "$out" "$1" $suites || exit $?
awk '{print $3}' "$out/mem.log" | sort -n | head -1 | sed 's/^/min MemAvailable MiB: /'
awk '{print $6}' "$out/mem.log" | sort -n | tail -1 | sed 's/^/peak VRAM MiB: /'
