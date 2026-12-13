#!/usr/bin/env bash
# auxab.sh TAG ARM...: the launcher with engine args per arm, replyturn.py (25k cold prompt, 10 x reply + ~1,700-token tool result). An arm is NAME or NAME:ENV=V:...:--arg=value
cd "$(dirname "$0")/.."; tag=$1; shift; export VISION=0 CHAT_CACHE_DIR= FOREGROUND= PORT=8098 RESERVE=${RESERVE:-2850}; i=0
for arm in "$@"; do i=$((i+1)); IFS=: read -r name rest <<<"$arm"; X=(); E=(); IFS=: read -ra parts <<<"$rest"
  for p in "${parts[@]}"; do [[ $p == --* ]] && X+=("${p%%=*}" "${p#*=}") || E+=("$p"); done
  export STATE=$PWD/rx9060/runs/$tag-$i-$name; mkdir -p "$STATE"
  setsid env "${E[@]}" rx9060/run-qwen4-strata.sh "${X[@]}" >/dev/null 2>&1 & pg=$!
  for _ in $(seq 200); do grep -q '^ready:' "$STATE/server.log" 2>/dev/null && break; sleep 1; done
  python3 rx9060/replyturn.py 8098 "$STATE" "$(printf %-9s "$name")" "${ROUNDS:-10}"
  kill -TERM -- -$pg; for _ in $(seq 60); do kill -0 $pg 2>/dev/null || break; sleep 1; done
done
