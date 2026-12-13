#!/bin/sh
# batch 117: hc pair bench, V12 up x WAVE_PAD (2026-12-10 evening); dumps for a byte compare
set -e
cd "$(dirname "$0")/.."
if pgrep -f -i '[n]et.minecraft|[m]inecraft/|[o]rg.prismlauncher.EntryPoint|[s]team_app|[s]teamapps/common|[S]teamLaunch|[D]yingLight' >/dev/null; then echo "a game runs: stop"; exit 1; fi
[ -e rx9060/runs/BENCH.lock ] && { echo "BENCH.lock held"; exit 1; }
touch rx9060/runs/BENCH.lock; trap 'rm -f rx9060/runs/BENCH.lock' EXIT
out=rx9060/runs/batch117; mkdir -p $out
for cfg in "0 0" "1 1" "0 0" "1 1" "1 0" "0 1"; do
  set -- $cfg
  tag=pad$1-v12$2
  env STRATA_WAVE_PAD=$1 $( [ $2 = 1 ] && echo STRATA_GR_V12=1 ) build-q4test/gr_hc13_bench > $out/$tag.txt 2>&1
  env STRATA_WAVE_PAD=$1 $( [ $2 = 1 ] && echo STRATA_GR_V12=1 ) build-q4test/gr_hc13_bench --dump $out/$tag.dump > /dev/null 2>&1
  echo "== $tag"; grep -E 'V12|PHASE T. stock' $out/$tag.txt
done
for tag in pad1-v120 pad0-v121 pad1-v121; do cmp -s $out/pad0-v120.dump $out/$tag.dump && echo "$tag dump identical" || echo "$tag dump DIFFERS"; done
