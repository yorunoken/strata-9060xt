#!/usr/bin/env bash
# Round 85 (2026-12-08): confirm batch 84's in-the-noise candidates. Decode: STRATA_ONE_TOKEN_COMMIT=1 vs base, A B B A A B.
# Prompts: STRATA_PREFILL_ROUTED_STREAM=1 + STRATA_I8_DEFER=1 + STRATA_PLE_COMPACT=1 + STRATA_PLE_COPY_STREAM=1 ("pfx") vs
# base, A B B A on cold + deep. Then kl-only arms of each (vs k1-ours1/2: floor 0.009) for the bitwise-exact claim.
set -u
here=$(cd "$(dirname "$0")" && pwd)
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f "[n]inja|[c]make --build" > /dev/null; do sleep 15; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=0 VRAM_GUARD_MIB=300
PFX="STRATA_PREFILL_ROUTED_STREAM=1 STRATA_I8_DEFER=1 STRATA_PLE_COMPACT=1 STRATA_PLE_COPY_STREAM=1"
arm() { local n=$1 s=$2; shift 2; echo "## $n $*"; env "$@" "$here/launch-check.sh" "$n" "$s"; }
i=0; for a in base one one base base one; do i=$((i+1))
    if [ $a = one ]; then arm b85-d$i-one decode STRATA_ONE_TOKEN_COMMIT=1; else arm b85-d$i-base decode; fi; done
i=0; for a in base pfx pfx base; do i=$((i+1))
    if [ $a = pfx ]; then arm b85-p$i-pfx "cold deep" $PFX; else arm b85-p$i-base "cold deep"; fi; done
arm k1-one kl STRATA_ONE_TOKEN_COMMIT=1
arm k1-pfx kl $PFX
for t in k1-one k1-pfx; do printf "%-8s vs k1-ours1: " $t; python3 "$here/klsrv.py" --cmp "$here/runs/k1-ours1/kl.json" "$here/runs/$t/kl.json"; done
