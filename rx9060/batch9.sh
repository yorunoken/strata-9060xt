#!/usr/bin/env bash
# Decode A/B round 9 (build-q4opt with STRATA_MMVQ_ROWS1_MAX and Codex's LFUSE on the device-hits path): STRATA_LFUSE=1,
# and the QSA decode attention's lane-cell scores off (Qwen4's 16 query heads a KV head spill its 4x32 accumulators).
cd "$(dirname "$0")"
export REPS=4 MTPDIR=$HOME/Documents/Strata/models/qwen4-35b-a3b/mtp-rt-native PROFILE=$PWD/runs/trace/profile-trace.bin EXE=$PWD/../build-q4opt/strata
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048
B="--spec 3 --spec-min-p 0.5 --pcie-frac 0"
REPS=1 ./arm.sh w-warm "decode" $B
./arm.sh w-base "decode" $B
STRATA_LFUSE=1 ./arm.sh w-lfuse "decode" $B
STRATA_ATTN_LANECELL=0 ./arm.sh w-lc0 "decode" $B
STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 ./arm.sh w-both "decode" $B
./arm.sh w-base2 "decode" $B
STRATA_LFUSE=1 ./arm.sh w-lfuse2 "decode" $B
STRATA_ATTN_LANECELL=0 ./arm.sh w-lc02 "decode" $B
python3 summ.py runs/w-*
