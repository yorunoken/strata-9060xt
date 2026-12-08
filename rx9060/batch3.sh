#!/usr/bin/env bash
# Decode A/B round 3 on the qwen4-opt build (build-q4opt): MTP Q4_K, traced profile; a throwaway first arm.
cd "$(dirname "$0")"
export REPS=3 MTPDIR=$HOME/Documents/Strata/models/qwen4-35b-a3b/mtp-rt-native PROFILE=$PWD/runs/trace/profile-trace.bin EXE=$PWD/../build-q4opt/strata
B="--spec-min-p 0.5"
REPS=1 ./arm.sh q-warm "decode" --spec 3 $B
./arm.sh q-s3 "decode" --spec 3 $B
STRATA_VERIFY_DEVICE_HITS=1 ./arm.sh q-s3-pf0-dh "decode" --spec 3 $B --pcie-frac 0
STRATA_LFUSE=1 ./arm.sh q-s3-lf "decode" --spec 3 $B
STRATA_QFUSE=1 ./arm.sh q-s3-qf "decode" --spec 3 $B
STRATA_VERIFY_DEVICE_PLAN=1 ./arm.sh q-s3-dp "decode" --spec 3 $B
./arm.sh q-s3-mp0 "decode" --spec 3
./arm.sh q-s3-mp3 "decode" --spec 3 --spec-min-p 0.3
./arm.sh q-s4 "decode" --spec 4 $B
./arm.sh q-s3-again "decode" --spec 3 $B
python3 summ.py runs/q-*
