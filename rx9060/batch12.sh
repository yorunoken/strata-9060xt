#!/usr/bin/env bash
# Decode A/B round 12: unsloth UD-IQ3_S vs ISTA-DASLab GSQ-RCO IQ3_XXS (experts 14.45 vs 11.28 GiB), both on the
# best config so far (ROWS1_MAX 2048 + LFUSE + ATTN_LANECELL=0 + --mtp-q4 all + adapt every 2 / 48 swaps), interleaved.
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=4 PROFILE=$PWD/runs/trace/profile-trace.bin EXE=$PWD/../build-q4opt/strata
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0
B="--spec 3 --spec-min-p 0.5 --pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48"
ud() { MTPDIR=$M/mtp-rt-native ./arm.sh "$@"; }
gsq() { TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native ./arm.sh "$@"; }
REPS=1 gsq g-warm "decode" $B
ud u-a "decode" $B
gsq g-a "decode" $B
ud u-b "decode" $B
gsq g-b "decode" $B
python3 summ.py runs/u-* runs/g-*
