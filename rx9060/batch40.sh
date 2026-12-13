#!/usr/bin/env bash
# Round 40: SC117's abliterated GSQ-RCO IQ3_XXS (78 of 911 tensors changed in L8-L33, same types and sizes, MTP layer
# byte-identical) against ISTA's GSQ-RCO IQ3_XXS, both on the launcher stack (strata.rows + its switches). Story suite at
# 25-28k, A B A B; each arm's trunk is read into the page cache first so neither starts cold.
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
P=$HOME/Documents/Strata/packs
export REPS=1 VRAM_GUARD_MIB=512 RESERVE=${RESERVE:-2871} PROFILE=$M/expert-profile-trace.bin MTPDIR=$M/mtp-rt-gsq-native
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1
export STRATA_HCD_EXACT=1 STRATA_HC_UPMIX=1 STRATA_VERIFY_QDEDUP=1 STRATA_DECODE_TIMING=1
export STRATA_RHP_FUSE=1 STRATA_ROWS_COMBINE=1 STRATA_LDS_DOWN_IQ2=1 STRATA_FUSE_CONVAB=1 EXE=$PWD/../build-q4opt/strata.rows
B="--pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48 --spec 3 --spec-min-p 0.25 --mtp-window 8192"
arm() { cat "$2" > /dev/null; TRUNK=$2 PACK=$3 ./arm.sh "$1" story $B; }
for k in 1 2; do
  arm ab-orig$k $M/trunk40-GSQ-IQ3_XXS.gguf $P/qwen4-35b-a3b-gsq-iq3_xxs
  arm ab-abl$k $M/trunk40-GSQABL-IQ3_XXS.gguf $P/qwen4-35b-a3b-gsqabl-iq3_xxs
done
python3 winsum.py runs/ab-orig1 runs/ab-abl1 runs/ab-orig2 runs/ab-abl2
