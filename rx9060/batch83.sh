#!/usr/bin/env bash
# Round 83 (2026-12-08): stock Strata v0.2.29 (engine 0.1.77, ../../strata-v0229/build-gfx1200/strata, clean environment,
# stock-qwen4.sh) against our launcher (strata.spill and every switch), same model files and engine flags, A B A B, each
# on a fresh engine: klseq (48 prompts, first token + 31 decode positions), then cold 4k/16k/30k, then decode.
set -u
here=$(cd "$(dirname "$0")" && pwd)
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f "[n]inja|[c]make --build" > /dev/null || pgrep -x strata > /dev/null; do sleep 15; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=0 VRAM_GUARD_MIB=300
S="klseq cold decode"
for i in 1 2; do
    LAUNCHER=$here/stock-qwen4.sh "$here/launch-check.sh" k-stock$i "$S"
    "$here/launch-check.sh" k-ours$i "$S"
done
k() { printf "%-22s" "$1 vs $2:"; python3 "$here/klseq.py" --cmp "$here/runs/$1/klseq.json" "$here/runs/$2/klseq.json"; }
echo "== floors"; k k-stock1 k-stock2; k k-ours1 k-ours2
echo "== ours vs stock"; k k-stock1 k-ours1; k k-stock2 k-ours2; k k-stock1 k-ours2; k k-stock2 k-ours1
