#!/usr/bin/env bash
# Decode A/B round 10 on base = ROWS1_MAX 2048 + LFUSE (device hits) + ATTN_LANECELL=0: the adaptive tier's churn (decay,
# swap cap, interval), QFUSE, 4-bit draft parts.
cd "$(dirname "$0")"
export REPS=4 MTPDIR=$HOME/Documents/Strata/models/qwen4-35b-a3b/mtp-rt-native PROFILE=$PWD/runs/trace/profile-trace.bin EXE=$PWD/../build-q4opt/strata
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0
B="--spec 3 --spec-min-p 0.5 --pcie-frac 0"
REPS=1 ./arm.sh y-warm "decode" $B
./arm.sh y-base "decode" $B
./arm.sh y-dc85 "decode" $B --adapt-decay 0.85
./arm.sh y-sw48 "decode" $B --adapt-swaps 48
./arm.sh y-ev2 "decode" $B --adapt-every 2 --adapt-swaps 48
STRATA_QFUSE=1 ./arm.sh y-qf "decode" $B
./arm.sh y-q4all "decode" $B --mtp-q4 all
./arm.sh y-base2 "decode" $B
python3 summ.py runs/y-*
