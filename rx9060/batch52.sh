#!/usr/bin/env bash
# Round 52 (2026-12-07): a smaller draft-head subset. The head reads 46.7 MB a draft graph over the 40,525 ids of
# draft_vocab_en.bin (Q4_0, ~171 us, ~0.31 ms a window at 25-28k). draft_vocab_en20k / en30k = its ids below 20,000 /
# 30,000 (BPE ids follow merge order, roughly frequency). Drafts are verified exactly: only speed and acceptance move.
# strata.iqd (the launcher's), arms en / 30k / 20k, suites decode (short code + prose) and storyn (10 x 500 tokens on a cached 27k prefix; winmed.py medians), A B C A B C.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export REPS=1 VISION=0 STRATA_DECODE_TIMING=1 VRAM_GUARD_MIB=300
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
for k in 1 2; do
  arm dv40$k "decode storyn"
  arm dv30$k "decode storyn" DRAFT_VOCAB=$here/draft_vocab_en30k.bin
  arm dv20$k "decode storyn" DRAFT_VOCAB=$here/draft_vocab_en20k.bin
done
echo "storyn (last 10):"; LAST=10 python3 "$here/winmed.py" "$here"/runs/dv401 "$here"/runs/dv301 "$here"/runs/dv201 "$here"/runs/dv402 "$here"/runs/dv302 "$here"/runs/dv202
echo "decode (short prompts):"; FIRST=5 MIN=50 python3 "$here/winmed.py" "$here"/runs/dv401 "$here"/runs/dv301 "$here"/runs/dv201 "$here"/runs/dv402 "$here"/runs/dv302 "$here"/runs/dv202
