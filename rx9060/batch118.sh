#!/bin/sh
# batch 118: hc up V12 vs V13 (early loads), both with WAVE_PAD; pair graph times, rocprof medians, byte compare
set -e
cd "$(dirname "$0")/.."
if pgrep -f -i '[n]et.minecraft|[m]inecraft/|[o]rg.prismlauncher.EntryPoint|[s]team_app|[s]teamapps/common|[S]teamLaunch|[D]yingLight' >/dev/null; then echo "a game runs: stop"; exit 1; fi
[ -e rx9060/runs/BENCH.lock ] && { echo "BENCH.lock held"; exit 1; }
touch rx9060/runs/BENCH.lock; trap 'rm -f rx9060/runs/BENCH.lock' EXIT
out=rx9060/runs/batch118; mkdir -p $out
B=build-q4test/gr_hc13_bench
STRATA_WAVE_PAD=1 $B --dump $out/stock.dump >/dev/null 2>&1
STRATA_WAVE_PAD=1 STRATA_GR_V12=1 $B --dump $out/v12.dump >/dev/null 2>&1
STRATA_WAVE_PAD=1 STRATA_GR_V13=1 $B --dump $out/v13.dump > $out/v13-dump.log 2>&1
grep V13 $out/v13-dump.log || true
cmp -s $out/stock.dump $out/v12.dump && echo "v12 dump identical" || echo "v12 dump DIFFERS"
cmp -s $out/stock.dump $out/v13.dump && echo "v13 dump identical" || echo "v13 dump DIFFERS"
for r in 1 2; do for v in V12 V13; do
  echo "== $v round $r"; env STRATA_WAVE_PAD=1 STRATA_GR_$v=1 $B 2>&1 | tee $out/$v-$r.txt | grep -E 'PHASE T. stock|RESOURCE stock T. up'
done; done
for v in V12 V13; do echo "== rocprof $v"; env STRATA_WAVE_PAD=1 STRATA_GR_$v=1 rocprofv3 -d stdout -f csv --kernel-trace -- $B --trace 2>/dev/null | python3 rx9060/hcprof.py | grep -E 'q8_fast_kernel<[1-4]|v12_kernel<[1-4], true'; done
