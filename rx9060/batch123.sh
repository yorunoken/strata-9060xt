#!/usr/bin/env bash
# Round 123 (2026-12-10 night): what a user of this fork gets. Quality of this fork (strata.rx16 + every engine switch of
# run-qwen4-strata.sh, rx9060/qq-ours.json) against stock v0.2.29 (rx9060/qq-stock.json, no switches) on the same files
# (ISTA's GSQ-RCO IQ3_XXS), for the publish. User: "do whatever tests you want, im gonna publish this to github soon".
# A: decode path, upstream's yardstick (terminal/tools/quant_quality.py run: 5 x 1,000 tokens of terminal/data/quant_quality/v1
#    teacher-forced through the decode windows; FP16 K/V, no adaptation): 5,000 experts on the GPU (as in use), twice per build;
#    the experts on the CPU (the yardstick's own setting) once each.
# B: the prompt path as a reply sees it (rx9060/qqcont.py: a 16,000-token prompt read batched, then 1,200 tokens of the same
#    text teacher-forced through the windows; int8 K/V as the launcher, 5,000 experts, no adaptation): stock x2, ours x2,
#    ours with STRATA_PF_FUSED_IQD=0, ours with STRATA_PA_FAST=1 (the launcher's documented lossy opt-in, for scale).
# C: upstream's prompt check (quant_quality.py prompt: the next token's whole distribution after 20 prompts of 256-1,000 tokens).
# Every arm waits while a game or another engine runs; a watchdog kills the test engine (only it: --adapt-every 100000) if a
# game starts. ~40 min.
set -u
here=$(cd "$(dirname "$0")" && pwd)
QQ="python3 $here/../terminal/tools/quant_quality.py"
O=$here/runs/b123; mkdir -p "$O"
G="net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|steamapps/common|SteamLaunch|DyingLight"
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f -i "$G" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"
( while sleep 5; do
    if pgrep -f -i "$G" > /dev/null && pkill -f -- '--adapt-every 100000'; then echo "$(date +%T) game: test engine killed" >> "$O/watchdog.log"; fi
  done ) &
wd=$!
trap 'kill $wd 2>/dev/null; rm -f "$here/runs/BENCH.lock"' EXIT
free_gpu() { while pgrep -f -i "$G" > /dev/null || pgrep -x 'strata.*' > /dev/null; do sleep 20; done; }
ours=$here/qq-ours.json stock=$here/qq-stock.json
a() { local n=$1 cfg=$2; shift 2; free_gpu; echo "== $(date +%T) $n"
      $QQ run --config "$cfg" --out "$O/$n.tsv" --min-free-gb 5 "$@" > "$O/$n.out" 2>&1; tail -5 "$O/$n.out"; }
b() { local n=$1 cfg=$2; shift 2; free_gpu; echo "== $(date +%T) $n"
      python3 "$here/qqcont.py" run --config "$cfg" --out "$O/$n.tsv" "$@" > "$O/$n.out" 2>&1; tail -3 "$O/$n.out"; }
c() { local n=$1 cfg=$2; shift 2; free_gpu; echo "== $(date +%T) $n"
      $QQ prompt --config "$cfg" --out "$O/$n" --gpu-experts --min-free-gb 5 "$@" > "$O/$n.out" 2>&1; tail -1 "$O/$n.out"; }
ok() { [ -s "$O/$1.tsv.seg.json" ] || { echo "$1 failed: stop"; exit 1; }; }

b b-ours1 "$ours";                                   ok b-ours1
a a-ours-g1 "$ours" --gpu-experts 5000;              ok a-ours-g1
b b-stock1 "$stock";                                 ok b-stock1
a a-stock-g1 "$stock" --gpu-experts 5000;            ok a-stock-g1
b b-noiqd "$ours" --env STRATA_PF_FUSED_IQD=0
b b-pafast "$ours" --env STRATA_PA_FAST=1
a a-ours-g2 "$ours" --gpu-experts 5000
a a-stock-g2 "$stock" --gpu-experts 5000
b b-ours2 "$ours"
b b-stock2 "$stock"
c c-ours1 "$ours"
c c-stock1 "$stock"
c c-noiqd "$ours" --env STRATA_PF_FUSED_IQD=0
c c-ours2 "$ours"
c c-stock2 "$stock"
a a-ours-cpu "$ours"
a a-stock-cpu "$stock"

echo "== decode (A), against stock with GPU experts"
$QQ compare "$O/a-stock-g1.tsv" "$O/a-stock-g2.tsv" "$O/a-ours-g1.tsv" "$O/a-ours-g2.tsv" --segments --json "$O/a-vs-stock.json"
echo "== decode (A), against ours; CPU experts = the engine's own rounding difference for a missed expert"
$QQ compare "$O/a-ours-g1.tsv" "$O/a-ours-g2.tsv" "$O/a-ours-cpu.tsv" "$O/a-stock-g1.tsv" --json "$O/a-vs-ours.json"
echo "== decode (A), the yardstick's own setting (experts on the CPU)"
$QQ compare "$O/a-stock-cpu.tsv" "$O/a-ours-cpu.tsv" --segments --json "$O/a-cpu.json"
echo "== prompt path (B), against stock"
$QQ compare "$O/b-stock1.tsv" "$O/b-stock2.tsv" "$O/b-ours1.tsv" "$O/b-ours2.tsv" "$O/b-noiqd.tsv" "$O/b-pafast.tsv" --segments --json "$O/b-vs-stock.json"
echo "== prompt path (B), against ours"
$QQ compare "$O/b-ours1.tsv" "$O/b-ours2.tsv" "$O/b-noiqd.tsv" "$O/b-pafast.tsv" "$O/b-stock1.tsv" --segments --json "$O/b-vs-ours.json"
echo "== first token after 20 prompts (C)"
$QQ pcompare "$O/c-stock1" "$O/c-stock2" "$O/c-ours1" "$O/c-ours2" "$O/c-noiqd"
$QQ pcompare "$O/c-ours1" "$O/c-ours2" "$O/c-noiqd" "$O/c-stock1"
grep -h -E "expert cache|prompt chunk" "$O"/*.stderr.txt "$O"/*/stderr.txt 2>/dev/null | sed -E 's/^.{0,40}//' | sort | uniq -c | head -20
[ -s "$O/watchdog.log" ] && cat "$O/watchdog.log"
echo "== $(date +%T) done"
