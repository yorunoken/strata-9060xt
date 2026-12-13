#!/usr/bin/env bash
# Start the launcher (or LAUNCHER=) on a spare port, wait for ready, run each line of CMDS (a file of loopreplay.py
# argument lists, PORT filled in; CLIENT= another client, e.g. persistcheck.py), stop. RAM guard as launch-check.sh.
# usage: loopcheck.sh NAME CMDS
set -u
here=$(cd "$(dirname "$0")" && pwd)
out=$here/runs/$1; cmds=$2
# RAM only unless the benchmark supplies its own --chat-cache-dir.
export PORT=${PORT:-8098} STATE=$out FOREGROUND= VISION=${VISION:-0} CHAT_CACHE_DIR=
[ -e "$out/server.log" ] && { echo "run dir $out already has a server.log: pick a new name"; exit 1; }
mkdir -p "$out"
setsid "${LAUNCHER:-$here/run-qwen4-strata.sh}" ${EXTRA:-} &
pg=$!
# STOPALL=1: SIGTERM to the launcher's group AND every process under it at once (the engine runs in a group of its own), as
# systemd stops the launcher's scope at a shutdown or logout; otherwise the group only (the server, which sends QUIT)
tree() { local p; for p in $(ps -o pid= --ppid "$1"); do echo "$p"; tree "$p"; done; }
stop() {
  if [ -n "${STOPALL:-}" ]; then kill -TERM -- -"$pg" $(tree "$pg") 2>/dev/null; else kill -TERM -- -"$pg" 2>/dev/null; fi
  for _ in $(seq 60); do kill -0 "$pg" 2>/dev/null || break; sleep 1; done; kill -KILL -- -"$pg" 2>/dev/null; }
trap stop EXIT
( while kill -0 "$pg" 2>/dev/null; do
    a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    echo "$(date +%T) avail ${a} MiB" >> "$out/mem.log"
    if [ "$a" -lt 3072 ]; then echo "RAM guard: ${a} MiB" | tee "$out/TRIP"; kill -TERM -- -"$pg"; fi
    sleep 2; done ) &
t0=$(date +%s)
until grep -q '^ready:' "$out/server.log" 2>/dev/null; do
  kill -0 "$pg" 2>/dev/null || { echo "server exited before ready"; tail -20 "$out/server.log"; exit 1; }
  [ $(( $(date +%s) - t0 )) -gt 600 ] && { echo "no ready after 600 s"; exit 1; }
  sleep 2
done
echo "ready after $(( $(date +%s) - t0 )) s"
while read -r line; do
  [ -z "$line" ] && continue
  case $line in \#*) continue;; esac
  echo "== $line"
  eval python3 "${CLIENT:-$here/loopreplay.py}" "$PORT" $line
done < "$cmds"
