#!/usr/bin/env bash
# Round 121 (2026-12-10, user: "especially during cold starts, or just randomly, it takes 8 seconds to ingest like 10
# tokens"). Real log since the read-ahead fixes (12-09 20:39): 4 of 134 short appends >= 0.8 s; the worst, 2.2 s for 89
# tokens, was the first request after a restart (a 106k chat read back from the SSD). This reproduces that with
# STRATA_TRACE=1 (lent / refilled slots per prompt) on the launcher's defaults (strata.rx16, pictures on), chats kept in
# a test folder (the user's saved chats are not touched):
#   1 warm:  pi's chat cut at ~100k (read from 0), then short follow-ups (a few words, ~90 words): the warm baseline;
#            the engine stops cleanly, so the chat is kept for the next start.
#   2 cold:  model files dropped from the page cache, a new engine, the same chat plus a short follow-up (read back
#            from the SSD), then more short follow-ups.
#   3 warm restart: the same as 2 with the page cache left as 2 left it.
# Needs the GPU to itself (no game, qwen4 stopped). ~6 min.
set -u
here=$(cd "$(dirname "$0")" && pwd)
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
P=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs
sd=$here/runs/b121-spill; st=$here/runs/b121-chat.json
rm -rf "$sd"; mkdir -p "$sd"
export VISION=1 CLIENT=$here/shortcheck.py STRATA_TRACE=1 EXTRA="--chat-cache-dir $sd"
R=$here/runs/loop-caps/req181.json
echo "$R cut:54 add:ok addn:90 add:Thanks. save:$st" > "$here/runs/b121-1.cmds"
echo "$R load:$st add:What-next? addn:90 add:ok save:$st" > "$here/runs/b121-2.cmds"
echo "$R load:$st add:Go-on. addn:90 add:ok" > "$here/runs/b121-3.cmds"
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
show() {
  grep -a -E "^strata serve: (prompt |conversation cache: (read|restored|kept))|^strata trace: (lent|refilled)|file tier I/O|paused the GPU|no step finished|KV streaming: the" "$here/runs/$1/engine.log" 2>/dev/null | cut -c1-240
}
echo "== 1 warm: $(grep -E '^(MemAvailable|Cached):' /proc/meminfo | tr -s ' ' | tr '\n' ' ')"
"$here/loopcheck.sh" b121-warm "$here/runs/b121-1.cmds"; show b121-warm
drop "$M" "$P"
echo "== 2 cold restart: $(grep -E '^(MemAvailable|Cached):' /proc/meminfo | tr -s ' ' | tr '\n' ' ')"
"$here/loopcheck.sh" b121-cold "$here/runs/b121-2.cmds"; show b121-cold
echo "== 3 warm restart: $(grep -E '^(MemAvailable|Cached):' /proc/meminfo | tr -s ' ' | tr '\n' ' ')"
"$here/loopcheck.sh" b121-rest "$here/runs/b121-3.cmds"; show b121-rest
rm -rf "$sd"
