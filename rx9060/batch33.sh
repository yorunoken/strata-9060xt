#!/usr/bin/env bash
# Round 33: story suite at 25-28k depth (qwen4 recipe, strata.r22, STRATA_DECODE_TIMING=1). Lossless-output levers:
# --mtp-window 4096 / 8192 (the draft layer attends to its last N cells; default 32768 = the whole 27k chat) and
# STRATA_VERIFY_QDEDUP=1 (the shared expert reads the experts' q8_1 image: -40 kernels a window, bitwise). Two rounds.
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=1 VRAM_GUARD_MIB=512 RESERVE=${RESERVE:-2871} PROFILE=$M/expert-profile-trace.bin EXE=$PWD/../build-q4opt/strata.r22
export TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1
export STRATA_HCD_EXACT=1 STRATA_HC_UPMIX=1 STRATA_DECODE_TIMING=1
B="--pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48 --spec 3 --spec-min-p 0.25"
for k in 1 2; do
  ./arm.sh m-base$k story $B
  ./arm.sh m-w4k$k story $B --mtp-window 4096
  ./arm.sh m-w8k$k story $B --mtp-window 8192
  STRATA_VERIFY_QDEDUP=1 ./arm.sh m-qd$k story $B
done
python3 winsum.py runs/m-base1 runs/m-w4k1 runs/m-w8k1 runs/m-qd1 runs/m-base2 runs/m-w4k2 runs/m-w8k2 runs/m-qd2
