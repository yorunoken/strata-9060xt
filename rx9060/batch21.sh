#!/usr/bin/env bash
# Round 21 (GSQ decode): STRATA_ROUTE_WIN=1 (the router once per window instead of per token; bitwise; +4.7% on the
# base build in batch 2, never measured on build-q4opt), A/B/A/B on strata.v12, thinking chats + temperature-0 decode.
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=2 RESERVE=3900 PROFILE=$M/expert-profile-trace.bin EXE=$PWD/../build-q4opt/strata.v12
export TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1
export STRATA_GR_V12=${V12:-1}
B="--pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48 --spec 3 --spec-min-p 0.25"
./arm.sh y-rw0a "think decode" $B
STRATA_ROUTE_WIN=1 ./arm.sh y-rw1a "think decode" $B
./arm.sh y-rw0b "think decode" $B
STRATA_ROUTE_WIN=1 ./arm.sh y-rw1b "think decode" $B
grep -h "ROUTE_WIN\|router" runs/y-rw1a/engine.log | head -3
python3 thinksum.py runs/y-rw0a runs/y-rw1a runs/y-rw0b runs/y-rw1b
