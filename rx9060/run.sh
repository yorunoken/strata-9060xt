#!/usr/bin/env bash
# One arm: start the server, wait for ready, run the suites, stop. The guard (as qwen4-bench's) stops the server below
# 4 GiB MemAvailable or VRAM_GUARD_MIB (default 1024) of free VRAM.
# usage: run.sh OUT "SUITES" [engine args...]   env: EXE, PORT, STRATA_* (engine switches)
set -u
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "$1"); suites=$2; shift 2
PORT=${PORT:-8099}; export PORT
[ -e "$out/server.log" ] && { echo "run dir $out already has a server.log: pick a new name"; exit 1; }
mkdir -p "$out"
setsid "$here/serve.sh" "$out" "$@" &
pg=$!
stop() { kill -TERM -- -"$pg" 2>/dev/null; for _ in $(seq 60); do kill -0 "$pg" 2>/dev/null || break; sleep 1; done; kill -KILL -- -"$pg" 2>/dev/null; }
trap stop EXIT
( while kill -0 "$pg" 2>/dev/null; do
    a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    v=$(( $(cat /sys/class/drm/card1/device/mem_info_vram_used) / 1048576 ))
    echo "$(date +%T) avail ${a} MiB vram ${v} MiB" >> "$out/mem.log"
    if [ "$a" -lt 4096 ]; then echo "RAM guard: ${a} MiB" | tee "$out/TRIP"; kill -TERM -- -"$pg"; fi
    if [ $(( 16304 - v )) -lt "${VRAM_GUARD_MIB:-1024}" ]; then echo "VRAM guard: ${v} MiB used" | tee "$out/TRIP"; kill -TERM -- -"$pg"; fi
    sleep 2; done ) &
t0=$(date +%s)
until grep -q '^ready:' "$out/server.log" 2>/dev/null; do
  kill -0 "$pg" 2>/dev/null || { echo "server exited before ready"; tail -20 "$out/server.log"; exit 1; }
  [ $(( $(date +%s) - t0 )) -gt 600 ] && { echo "no ready after 600 s"; exit 1; }
  sleep 2
done
echo "ready after $(( $(date +%s) - t0 )) s; $(grep -a -E 'expert cache [0-9]+ slots|prompt kernels|VRAM free with' "$out/engine.log" | head -3 | tr '\n' ' ')"
python3 "$here/sbench.py" "$PORT" "$out" "$(basename "$out")" $suites
grep -a -E 'prompt kernels' "$out/engine.log" | sort | uniq -c | head -5
awk '{print $3}' "$out/mem.log" | sort -n | head -1 | sed 's/^/min MemAvailable MiB: /'
awk '{print $6}' "$out/mem.log" | sort -n | tail -1 | sed 's/^/peak VRAM MiB: /'
