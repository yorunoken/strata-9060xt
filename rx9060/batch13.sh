#!/usr/bin/env bash
# Round 13: STRATA_FORCE_AVX2=1 (the CPU pool's AVX2 IQ kernels beat its AVX-512 ones at 1 token on Zen 5:
# IQ3_S 124 vs 215 us, IQ3_XXS 120 vs 148, IQ2_S 84 vs 103) on both models, grouped per model so the page cache holds
# the file being measured (batch 12 alternated and evicted it: unsloth host 5.6-6.9 ms vs 2.7 warm).
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=3 PROFILE=$PWD/runs/trace/profile-trace.bin EXE=$PWD/../build-q4opt/strata
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0
B="--spec 3 --spec-min-p 0.5 --pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48"
ud() { MTPDIR=$M/mtp-rt-native ./arm.sh "$@"; }
gsq() { TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native ./arm.sh "$@"; }
REPS=1 gsq h-gwarm "decode" $B
gsq h-g1 "decode" $B
STRATA_FORCE_AVX2=1 gsq h-gx1 "decode" $B
gsq h-g2 "decode" $B
STRATA_FORCE_AVX2=1 gsq h-gx2 "decode" $B
REPS=1 ud h-uwarm "decode" $B
ud h-u1 "decode" $B
STRATA_FORCE_AVX2=1 ud h-ux1 "decode" $B
ud h-u2 "decode" $B
STRATA_FORCE_AVX2=1 ud h-ux2 "decode" $B
python3 summ.py runs/h-*
