#!/usr/bin/env bash
# Round 89b (2026-12-09): STRATA_KV_HOST_GROW=1 again after batch 89's "kv_stream: stage: invalid argument" (a
# cudaMemcpy of the host copy across two registrations; now each array is one registration, re-registered whole as it
# grows, with the device idle). hg-off1 from batch 89 is the reference. hg-small: steps of 256 cells, so the decode
# windows re-pin many times mid-reply (the quiesce path). hg-deep2: one 500k fill, needles to ~422k.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
while [ -e "$here/runs/BENCH.lock" ] || pgrep -x cmake > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=1 EXE=$here/../build-q4opt/strata.grow VRAM_GUARD_MIB=300 STRATA_DECODE_TIMING=1
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQ-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
arm hg-on2 "kl kl2 smoke vision decode oversize" STRATA_KV_HOST_GROW=1
arm hg-small "smoke decode oversize" STRATA_KV_HOST_GROW=1 STRATA_KV_HOST_GROW_STEP=256
arm hg-deep2 "deep" STRATA_KV_HOST_GROW=1 DEEP=500000
for n in hg-off1 hg-on2 hg-small hg-deep2; do
  echo "== $n"
  grep -E "pinned RAM|pinned now|cannot pin|not at its host|could not unpin|invalid argument|memory access|Memory access" "$here/runs/$n/engine.log" | sort | uniq -c | head
  grep -c "K/V host copy pinned for" "$here/runs/$n/engine.log" | sed 's/^/re-pins: /'
  grep "K/V host copy pinned for" "$here/runs/$n/engine.log" | sed 's/.*pinned for //' | sort -t' ' -k1 -n | tail -4
  awk '{print $3}' "$here/runs/$n/mem.log" | sort -n | head -1 | sed 's/^/lowest MemAvailable MiB: /'
  head -2 "$here/runs/$n/mem.log" | sed 's/^/  start: /'
  cat "$here/runs/$n/ready-ms.txt" 2>/dev/null | sed 's/^/ready ms: /'
done
echo "== kl: floor in hg-off1, in hg-on2, then across"
python3 "$here/klsrv.py" --cmp "$here/runs/hg-off1/kl.json" "$here/runs/hg-off1/kl2.json"
python3 "$here/klsrv.py" --cmp "$here/runs/hg-on2/kl.json" "$here/runs/hg-on2/kl2.json"
python3 "$here/klsrv.py" --cmp "$here/runs/hg-off1/kl.json" "$here/runs/hg-on2/kl.json"
python3 "$here/klsrv.py" --cmp "$here/runs/hg-off1/kl2.json" "$here/runs/hg-on2/kl2.json"
