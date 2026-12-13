#!/usr/bin/env bash
# Round 17 (GSQ): --spec-min-p below 0.5 on thinking chats (temperature 1.0) and on the temperature-0 decode suite.
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=2 RESERVE=3900 PROFILE=$M/expert-profile-trace.bin EXE=$PWD/../build-q4opt/strata.base
export TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1
B="--pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48"
./arm.sh u-mp5 "think decode" $B --spec 3 --spec-min-p 0.5
./arm.sh u-mp3 "think decode" $B --spec 3 --spec-min-p 0.3
./arm.sh u-mp2 "think decode" $B --spec 3 --spec-min-p 0.2
./arm.sh u-mp1 "think decode" $B --spec 3 --spec-min-p 0.1
./arm.sh u-s4mp3 "think decode" $B --spec 4 --spec-min-p 0.3
./arm.sh u-mp3b "think decode" $B --spec 3 --spec-min-p 0.3
