#!/usr/bin/env bash
# Decode A/B round 5 on the batch-4 base: RAM copy of the uncached experts, 4-bit draft parts, L3 prefetch, pool size.
cd "$(dirname "$0")"
export REPS=4 MTPDIR=$HOME/Documents/Strata/models/qwen4-35b-a3b/mtp-rt-native PROFILE=$PWD/runs/trace/profile-trace.bin EXE=$PWD/../build-q4opt/strata
export STRATA_VERIFY_DEVICE_HITS=1
B="--spec 3 --spec-min-p 0.5 --pcie-frac 0"
REPS=1 ./arm.sh s-warm "decode" $B
./arm.sh s-base "decode" $B
./arm.sh s-rcpu "decode" $B --resident-cpu-experts
./arm.sh s-q4head "decode" $B --mtp-q4 head
./arm.sh s-q4all "decode" $B --mtp-q4 all
STRATA_L3_PF=1 ./arm.sh s-l3pf "decode" $B
./arm.sh s-pw11 "decode" $B --pool-workers 11
./arm.sh s-base2 "decode" $B
python3 summ.py runs/s-*
