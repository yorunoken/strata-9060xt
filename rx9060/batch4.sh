#!/usr/bin/env bash
# Decode A/B round 4: qwen4-opt + --pcie-frac 0 + device hit plans as the base; adaptive-tier switches, min-p, QFUSE.
cd "$(dirname "$0")"
export REPS=4 MTPDIR=$HOME/Documents/Strata/models/qwen4-35b-a3b/mtp-rt-native PROFILE=$PWD/runs/trace/profile-trace.bin EXE=$PWD/../build-q4opt/strata
export STRATA_VERIFY_DEVICE_HITS=1
B="--spec 3 --spec-min-p 0.5 --pcie-frac 0"
REPS=1 ./arm.sh r-warm "decode" $B
./arm.sh r-base "decode" $B
STRATA_ADAPT_OVERLAP=1 ./arm.sh r-aov "decode" $B
./arm.sh r-async "decode" $B --adapt-async 1
./arm.sh r-mp3 "decode" --spec 3 --spec-min-p 0.3 --pcie-frac 0
STRATA_QFUSE=1 ./arm.sh r-qf "decode" $B
./arm.sh r-ae8 "decode" $B --adapt-every 8
STRATA_VERIFY_DEVICE_HITS= STRATA_ADAPT_FETCH=2 ./arm.sh r-fetch2 "decode" --spec 3 --spec-min-p 0.5
./arm.sh r-base2 "decode" $B
python3 summ.py runs/r-*
