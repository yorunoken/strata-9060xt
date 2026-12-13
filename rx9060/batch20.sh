#!/usr/bin/env bash
# Round 20 (GSQ decode): Codex's gfx1200 hc up kernel (STRATA_GR_V12=1, bitwise; microbench 1.00-1.03x at T=1-3,
# 1.26-1.33x at T=4-5) on the new build-q4opt binary, A/B/A/B, thinking chats + temperature-0 decode, min-p 0.25.
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=2 RESERVE=3900 PROFILE=$M/expert-profile-trace.bin EXE=$PWD/../build-q4opt/strata.v12
export TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1
B="--pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48 --spec 3 --spec-min-p 0.25"
./arm.sh x-off1 "think decode" $B
STRATA_GR_V12=1 ./arm.sh x-v12a "think decode" $B
./arm.sh x-off2 "think decode" $B
STRATA_GR_V12=1 ./arm.sh x-v12b "think decode" $B
grep -h "GR_V12" runs/x-v12a/engine.log | head -2
python3 thinksum.py runs/x-off1 runs/x-v12a runs/x-off2 runs/x-v12b
