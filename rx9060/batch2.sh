#!/usr/bin/env bash
# Decode A/B round 2: MTP experts as the GGUF's Q4_K, --spec-min-p 0.5, the traced expert profile; one switch per arm.
cd "$(dirname "$0")"
export REPS=3 MTPDIR=$HOME/Documents/Strata/models/qwen4-35b-a3b/mtp-rt-native PROFILE=${PROFILE:-$PWD/runs/trace/profile-trace.bin}
B="--spec-min-p 0.5"
./arm.sh c-s3 "decode" --spec 3 $B
./arm.sh c-s4 "decode" --spec 4 $B
STRATA_ROUTE_WIN=1 ./arm.sh c-s3-rw "decode" --spec 3 $B
./arm.sh c-s3-pf0 "decode" --spec 3 $B --pcie-frac 0
STRATA_VERIFY_DEVICE_HITS=1 ./arm.sh c-s3-pf0-dh "decode" --spec 3 $B --pcie-frac 0
STRATA_VERIFY_DEVICE_PLAN=1 ./arm.sh c-s3-dp "decode" --spec 3 $B
STRATA_QFUSE=1 ./arm.sh c-s3-qf "decode" --spec 3 $B
STRATA_LFUSE=1 ./arm.sh c-s3-lf "decode" --spec 3 $B
[ -x ../build-q4opt/strata ] && EXE=$PWD/../build-q4opt/strata ./arm.sh c-s3-q4o "decode" --spec 3 $B
PROFILE=$HOME/Documents/Strata/models/qwen4-35b-a3b/expert-profile-40x256.bin ./arm.sh c-s3-neutral "decode" --spec 3 $B
./arm.sh c-s3-again "decode" --spec 3 $B
python3 summ.py runs/c-*
