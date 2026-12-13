#!/usr/bin/env bash
# Round 16 (GSQ IQ3_XXS): draft settings on chats as the user runs them (thinking on, temperature 1.0, ~1500-token
# replies; rounds 1-15 tuned at temperature 0). Same binary (strata.base), fixed reserve, one model.
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=2 RESERVE=3900 PROFILE=$M/expert-profile-trace.bin EXE=$PWD/../build-q4opt/strata.base
export TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1
B="--pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48"
./arm.sh t-base1 "think" $B --spec 3 --spec-min-p 0.5
./arm.sh t-mp3 "think" $B --spec 3 --spec-min-p 0.3
./arm.sh t-mp7 "think" $B --spec 3 --spec-min-p 0.7
./arm.sh t-s2 "think" $B --spec 2 --spec-min-p 0.5
./arm.sh t-s4 "think" $B --spec 4 --spec-min-p 0.5
./arm.sh t-base2 "think" $B --spec 3 --spec-min-p 0.5
python3 summ.py runs/t-base1 runs/t-mp3 runs/t-mp7 runs/t-s2 runs/t-s4 runs/t-base2
