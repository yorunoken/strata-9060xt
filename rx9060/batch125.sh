#!/usr/bin/env bash
# Round 125 (2026-12-10 night): positive controls for batch 123's scale, after batch 124 (speed). What these tests show for
# a change that is known to move the output: the fork with fp16 K/V instead of int8 (upstream's default, in both builds),
# and stock on SC117's abliterated copy of the same GSQ file (a real edit of the weights; KLD 0.058 by its makers).
set -u
here=$(cd "$(dirname "$0")" && pwd)
while [ -n "${AFTER:-}" ] && kill -0 "$AFTER" 2>/dev/null; do sleep 15; done
G="net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|steamapps/common|SteamLaunch|DyingLight"
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f -i "$G" > /dev/null || pgrep -x 'strata.*' > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"
( while sleep 5; do
    if pgrep -f -i "$G" > /dev/null && pkill -f -- '--adapt-every 100000'; then echo "$(date +%T) game: test engine killed" >> "$here/runs/b123/watchdog125.log"; fi
  done ) &
wd=$!
trap 'kill $wd 2>/dev/null; rm -f "$here/runs/BENCH.lock"' EXIT
O=$here/runs/b123
free_gpu() { while pgrep -f -i "$G" > /dev/null || pgrep -x 'strata.*' > /dev/null; do sleep 20; done; }
b() { local n=$1 cfg=$2; shift 2; free_gpu; echo "== $(date +%T) $n"
      python3 "$here/qqcont.py" run --config "$cfg" --out "$O/$n.tsv" "$@" > "$O/$n.out" 2>&1; tail -3 "$O/$n.out"; }
b b-ourskv16 "$here/qq-ours.json" --kv fp16
b b-stockabl "$here/qq-stock-abl.json"
free_gpu; echo "== $(date +%T) a-stockabl"
python3 "$here/../terminal/tools/quant_quality.py" run --config "$here/qq-stock-abl.json" --out "$O/a-stockabl.tsv" --min-free-gb 5 --gpu-experts 5000 > "$O/a-stockabl.out" 2>&1; tail -3 "$O/a-stockabl.out"
P="python3 $here/qqpaired.py"; Q="python3 $here/../terminal/tools/quant_quality.py"
$Q compare "$O/b-stock1.tsv" "$O/b-ourskv16.tsv" "$O/b-stockabl.tsv"; $Q compare "$O/b-ours1.tsv" "$O/b-ourskv16.tsv"
$Q compare "$O/a-stock-g1.tsv" "$O/a-stockabl.tsv" --segments
$P "$O/b-stock1.tsv" "$O/b-ourskv16.tsv" "$O/b-stockabl.tsv"; $P "$O/b-ours1.tsv" "$O/b-ourskv16.tsv"; $P "$O/a-stock-g1.tsv" "$O/a-stockabl.tsv"
echo "== $(date +%T) done"
