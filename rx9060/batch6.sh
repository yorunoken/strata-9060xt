#!/usr/bin/env bash
# Decode A/B round 6 on the batch-5 base: bitwise-equal kernel layout switches (mmvq one row a block, packed Q6_K/Q8_0
# heads, bf16 multi-row GEMV, GDN split) and the shared expert on its own stream.
cd "$(dirname "$0")"
export REPS=4 MTPDIR=$HOME/Documents/Strata/models/qwen4-35b-a3b/mtp-rt-native PROFILE=$PWD/runs/trace/profile-trace.bin EXE=$PWD/../build-q4opt/strata
export STRATA_VERIFY_DEVICE_HITS=1
B="--spec 3 --spec-min-p 0.5 --pcie-frac 0"
REPS=1 ./arm.sh t-warm "decode" $B
./arm.sh t-base "decode" $B
STRATA_NO_MMVQ_ROWS2=1 ./arm.sh t-rows1 "decode" $B
STRATA_SH_STREAM=1 ./arm.sh t-shs "decode" $B
STRATA_Q6_PACKED=1 ./arm.sh t-q6p "decode" $B
STRATA_Q8_PACKED=1 ./arm.sh t-q8p "decode" $B
STRATA_MMVF_ROWS=1 ./arm.sh t-mmvf "decode" $B
STRATA_GDN_SPLIT=1 ./arm.sh t-gdns "decode" $B
./arm.sh t-base2 "decode" $B
python3 summ.py runs/t-*
