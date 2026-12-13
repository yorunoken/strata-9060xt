#!/usr/bin/env bash
# Round 14 (GSQ IQ3_XXS): which part of the new decode config slows prompts (238k fill 2172 vs 2680 on the old config).
# Cold 4k/16k/30k twice per fresh server (the second pass reads a warm file), STRATA_PREFILL_TIMING=1.
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=1 PROFILE=$PWD/runs/trace/profile-trace.bin EXE=$PWD/../build-q4opt/strata STRATA_PREFILL_TIMING=1
export TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native
NEW="STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1"
B="--spec 3 --spec-min-p 0.5 --mtp-q4 all --adapt-every 2 --adapt-swaps 48"
env $NEW ./arm.sh l-new "cold cold" $B --pcie-frac 0
./arm.sh l-old "cold cold" --spec 3
env $NEW STRATA_FORCE_AVX2=0 ./arm.sh l-noavx "cold cold" $B --pcie-frac 0
env $NEW ./arm.sh l-nopf "cold cold" $B
env $NEW STRATA_VERIFY_DEVICE_HITS=0 ./arm.sh l-nodh "cold cold" $B --pcie-frac 0
for r in l-new l-old l-noavx l-nopf l-nodh; do echo "== $r"; python3 - "$r" <<PY
import json,sys
for l in open(f"runs/{sys.argv[1]}/requests.jsonl"):
    r=json.loads(l); print(r["name"], r["read"], r["prefill_tps"])
PY
done
