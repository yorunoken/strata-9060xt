#!/usr/bin/env bash
# Round 124 (2026-12-10 night): speed for the publish, next to batch 123's quality. Stock v0.2.29 (stock-qwen4.sh: the
# same model files, MTP head and engine flags, none of our switches) against the launcher as `qwen4` runs it
# (strata.rx16, every switch) and the launcher with its one lossy switch off (STRATA_PF_FUSED_IQD=0), A B C A B C, each
# on a fresh engine: cold prompts 4k / 16k / 30k, decode (prose / code / chat,
# 320 tokens, x2), think (thinking on, default sampling, 1,500-token replies, x2). Waits for batch 123 (BENCH.lock) and
# while a game runs; a game that starts mid-arm stops that arm's server (its process group, found by its run folder).
set -u
here=$(cd "$(dirname "$0")" && pwd)
G="net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|steamapps/common|SteamLaunch|DyingLight"
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f -i "$G" > /dev/null || pgrep -x 'strata.*' > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"
( while sleep 5; do
    pgrep -f -i "$G" > /dev/null || continue
    for p in $(pgrep -f -- "$here/runs/s124-"); do
      g=$(ps -o pgid= -p "$p" | tr -d ' '); [ -n "$g" ] && kill -TERM -- -"$g" 2>/dev/null && echo "$(date +%T) game: stopped group $g" >> "$here/runs/s124-watchdog.log"
    done
  done ) &
wd=$!
trap 'kill $wd 2>/dev/null; rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=0 VRAM_GUARD_MIB=300
S="cold decode think"
for i in 1 2; do
    while pgrep -f -i "$G" > /dev/null; do sleep 30; done
    LAUNCHER=$here/stock-qwen4.sh "$here/launch-check.sh" s124-stock$i "$S" > "$here/runs/s124-stock$i.out" 2>&1
    while pgrep -f -i "$G" > /dev/null; do sleep 30; done
    "$here/launch-check.sh" s124-ours$i "$S" > "$here/runs/s124-ours$i.out" 2>&1
    while pgrep -f -i "$G" > /dev/null; do sleep 30; done
    STRATA_PF_FUSED_IQD=0 "$here/launch-check.sh" s124-noiqd$i "$S" > "$here/runs/s124-noiqd$i.out" 2>&1
done
python3 "$here/summ.py" "$here"/runs/s124-stock1 "$here"/runs/s124-stock2 "$here"/runs/s124-ours1 "$here"/runs/s124-ours2 \
    "$here"/runs/s124-noiqd1 "$here"/runs/s124-noiqd2
for r in stock1 stock2 ours1 ours2 noiqd1 noiqd2; do
    printf "%-8s cold " "$r"; grep -E '^cold ' "$here/runs/s124-$r.out" | awk '{printf "%s %s  ", $2, $6}'; echo
done
[ -s "$here/runs/s124-watchdog.log" ] && cat "$here/runs/s124-watchdog.log"
echo "== $(date +%T) done"
