#!/usr/bin/env bash
# Decode A/B round 7: mmvq one row a block globally vs per n_out threshold (STRATA_MMVQ_ROWS1_MAX), and the hyper-connection
# Q8 read's rows a warp (STRATA_GR_DOWN_RPW) and up grouping (STRATA_GR_Q32_G, gfx12 table: 2). All bitwise layout switches.
cd "$(dirname "$0")"
export REPS=4 MTPDIR=$HOME/Documents/Strata/models/qwen4-35b-a3b/mtp-rt-native PROFILE=$PWD/runs/trace/profile-trace.bin EXE=$PWD/../build-q4opt/strata
export STRATA_VERIFY_DEVICE_HITS=1
B="--spec 3 --spec-min-p 0.5 --pcie-frac 0"
REPS=1 STRATA_NO_MMVQ_ROWS2=1 ./arm.sh u-warm "decode" $B
STRATA_NO_MMVQ_ROWS2=1 ./arm.sh u-rows1 "decode" $B
STRATA_MMVQ_ROWS1_MAX=2048 ./arm.sh u-m2048 "decode" $B
STRATA_MMVQ_ROWS1_MAX=512 ./arm.sh u-m512 "decode" $B
STRATA_MMVQ_ROWS1_MAX=2048 STRATA_GR_DOWN_RPW=2 ./arm.sh u-rpw2 "decode" $B
STRATA_MMVQ_ROWS1_MAX=2048 STRATA_GR_DOWN_RPW=1 ./arm.sh u-rpw1 "decode" $B
STRATA_MMVQ_ROWS1_MAX=2048 STRATA_GR_Q32_G=4 ./arm.sh u-q32g4 "decode" $B
STRATA_MMVQ_ROWS1_MAX=2048 STRATA_GR_Q32_G=1 ./arm.sh u-q32g1 "decode" $B
STRATA_NO_MMVQ_ROWS2=1 ./arm.sh u-rows1b "decode" $B
STRATA_MMVQ_ROWS1_MAX=2048 ./arm.sh u-m2048b "decode" $B
python3 summ.py runs/u-*
