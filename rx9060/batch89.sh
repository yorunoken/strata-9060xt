#!/usr/bin/env bash
# Round 89 (2026-12-09): STRATA_KV_HOST_GROW=1 (the K/V host copy pinned as the context grows; rx9060/hostreg_probe:
# registered pieces are at their host address and contiguous on gfx1200). build-q4opt/strata.grow, launcher defaults
# (512k, ISTA, pictures). Checks: start-up pinned RAM and MemAvailable; quality vs the same binary with the switch off
# (klsrv twice per arm: the floor within an arm, then across); pictures; decode speed; oversize (a park over the RAM
# budget goes to the SSD tier and comes back: the restore path); deep 500k (needles to ~422k: every pin step).
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f "[c]make --build" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=1 EXE=$here/../build-q4opt/strata.grow VRAM_GUARD_MIB=300 STRATA_DECODE_TIMING=1
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQ-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
arm hg-off1 "kl kl2 smoke vision decode oversize"
arm hg-on1 "kl kl2 smoke vision decode oversize" STRATA_KV_HOST_GROW=1
arm hg-deep "deep" STRATA_KV_HOST_GROW=1 DEEP=500000
for n in hg-off1 hg-on1 hg-deep; do
  echo "== $n"
  grep -E "pinned RAM|pinned now|pinned as the context|cannot pin|not at its host|ERR|memory access|fault" "$here/runs/$n/engine.log" | sort | uniq -c | head
  awk '{print $3}' "$here/runs/$n/mem.log" | sort -n | head -1 | sed 's/^/lowest MemAvailable MiB: /'
  head -3 "$here/runs/$n/mem.log" | sed 's/^/  start: /'
done
echo "== kl floor off / on, then off vs on"
python3 "$here/klsrv.py" --cmp "$here/runs/hg-off1/kl.json" "$here/runs/hg-off1/kl2.json"
python3 "$here/klsrv.py" --cmp "$here/runs/hg-on1/kl.json" "$here/runs/hg-on1/kl2.json"
python3 "$here/klsrv.py" --cmp "$here/runs/hg-off1/kl.json" "$here/runs/hg-on1/kl.json"
python3 "$here/klsrv.py" --cmp "$here/runs/hg-off1/kl2.json" "$here/runs/hg-on1/kl2.json"
