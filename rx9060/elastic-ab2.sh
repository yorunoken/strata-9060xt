#!/usr/bin/env bash
# rx30c with --vram-elastic (flag) / without (base) / rx29 (old): replyturn.py, two servers an arm, interleaved
cd "$(dirname "$0")/.."; export RESERVE=2850 VISION=0 CHAT_CACHE_DIR= FOREGROUND= PORT=8098; i=0
for a in ${ARMS:-flag base old old base flag}; do i=$((i+1)); export STATE=$PWD/rx9060/runs/${TAG:-elr}-$i-$a; mkdir -p "$STATE"
  case $a in flag) EXE=$PWD/build-q4opt/strata.rx30c; X=--vram-elastic;; base) EXE=$PWD/build-q4opt/strata.rx30c; X=;; old) EXE=$PWD/build-q4opt/strata.rx29; X=;; esac; export EXE
  setsid rx9060/run-qwen4-strata.sh $X >/dev/null 2>&1 & pg=$!
  for _ in $(seq 200); do grep -q '^ready:' "$STATE/server.log" 2>/dev/null && break; sleep 1; done
  python3 rx9060/replyturn.py 8098 "$STATE" "$a" 10
  kill -TERM -- -$pg; for _ in $(seq 60); do kill -0 $pg 2>/dev/null || break; sleep 1; done
done
