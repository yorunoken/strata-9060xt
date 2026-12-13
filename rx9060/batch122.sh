#!/usr/bin/env bash
# Round 122 (2026-12-10): STRATA_SERVE_TERM_QUIT (strata.rx17, kForkRev rx9060.17). A system shutdown stops the launcher's
# systemd scope with SIGTERM to every process at once; the engine died before the server's QUIT and kept no chats
# (12-09 06:29). Each arm: a chat (pi's system prompt, ~41.6k), stopped as systemd does (STOPALL=1), then a new engine on
# the same chat folder and the same chat plus a short follow-up. Pass: the switch's arm logs "kept for the next start"
# and its second start reads the chat back from the SSD; the arm without it shows the old loss (a full read).
# Needs the GPU to itself (no game, qwen4 stopped). ~3 min.
set -u
here=$(cd "$(dirname "$0")" && pwd)
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=0 CLIENT=$here/shortcheck.py EXE=$here/../build-q4opt/strata.rx17
R=$here/runs/loop-caps/req181.json
arm() {
  local n=$1 on=$2 sd=$here/runs/b122-spill-$1 st=$here/runs/b122-$1.json
  rm -rf "$sd"; mkdir -p "$sd"
  echo "$R new:Say-hello. save:$st" > "$here/runs/b122-$n-1.cmds"
  echo "$R load:$st add:Thanks." > "$here/runs/b122-$n-2.cmds"
  echo "== $n (STRATA_SERVE_TERM_QUIT=$on)"
  STRATA_SERVE_TERM_QUIT=$on STOPALL=1 EXTRA="--chat-cache-dir $sd" "$here/loopcheck.sh" "b122-$n-a" "$here/runs/b122-$n-1.cmds"
  grep -a -E "SIGTERM|kept for the next start" "$here/runs/b122-$n-a/engine.log" | cut -c1-200
  STRATA_SERVE_TERM_QUIT=$on EXTRA="--chat-cache-dir $sd" "$here/loopcheck.sh" "b122-$n-b" "$here/runs/b122-$n-2.cmds"
  grep -a -E "^strata serve: (prompt |conversation cache: (read|restored))" "$here/runs/b122-$n-b/engine.log" | cut -c1-200
  rm -rf "$sd"
}
arm off 0
arm on 1
