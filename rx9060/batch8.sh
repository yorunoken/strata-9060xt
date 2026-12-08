#!/usr/bin/env bash
# Decode A/B round 8 on base + STRATA_MMVQ_ROWS1_MAX=2048 (frozen binary build-q4opt/strata.m2048): the adaptive tier's
# copies given two windows to land (STRATA_ADAPT_LAG=2, +NOWAIT), 4-bit draft parts.
cd "$(dirname "$0")"
export REPS=4 MTPDIR=$HOME/Documents/Strata/models/qwen4-35b-a3b/mtp-rt-native PROFILE=$PWD/runs/trace/profile-trace.bin EXE=$PWD/../build-q4opt/strata.m2048
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048
B="--spec 3 --spec-min-p 0.5 --pcie-frac 0"
REPS=1 ./arm.sh v-warm "decode" $B
./arm.sh v-base "decode" $B
STRATA_ADAPT_LAG=2 ./arm.sh v-lag2 "decode" $B
STRATA_ADAPT_LAG=2 STRATA_ADAPT_NOWAIT=1 ./arm.sh v-lag2nw "decode" $B
./arm.sh v-q4all "decode" $B --mtp-q4 all
./arm.sh v-q4proj "decode" $B --mtp-q4 proj
STRATA_ADAPT_LAG=2 ./arm.sh v-lag2b "decode" $B
./arm.sh v-base2 "decode" $B
python3 summ.py runs/v-*
