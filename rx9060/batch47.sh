#!/usr/bin/env bash
# Round 47 (2026-12-07): --mtp-window 8192 (launcher) vs 4096 vs 2048 on stories at 25-28k. At 8192 the draft layer's
# attention is ~0.13 ms of each draft graph (round and step, batch 46's STRATA_MTP_PROFILE); a shorter window halves it
# if acceptance holds. A B C A B C, trunk read into the page cache before each arm. Holds runs/BENCH.lock while it runs
# (Codex waits on it before building).
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export REPS=1 VISION=0 STRATA_DECODE_TIMING=1 STRATA_PREFILL_TIMING=1 VRAM_GUARD_MIB=300
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
for k in 1 2; do
  arm mw8k$k story MTP_WINDOW=8192
  arm mw4k$k story MTP_WINDOW=4096
  arm mw2k$k story MTP_WINDOW=2048
done
python3 "$here/winsum.py" "$here"/runs/mw8k1 "$here"/runs/mw4k1 "$here"/runs/mw2k1 "$here"/runs/mw8k2 "$here"/runs/mw4k2 "$here"/runs/mw2k2
