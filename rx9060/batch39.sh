#!/usr/bin/env bash
# Round 39 (confirm, A B A B x2): the exact stack from batch 38 (strata.rows + STRATA_RHP_FUSE + STRATA_ROWS_COMBINE +
# STRATA_LDS_DOWN_IQ2 + STRATA_FUSE_CONVAB, each proven bitwise) against the r22 launcher config. Story suite at 25-28k;
# GPU ms a window (winsum.py). GR_RDNA / GR_FUSED are out: a null-address fault in rdna_gr_up with STRATA_HC_Q8 on.
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=1 VRAM_GUARD_MIB=512 RESERVE=${RESERVE:-2871} PROFILE=$M/expert-profile-trace.bin
export TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1
export STRATA_HCD_EXACT=1 STRATA_HC_UPMIX=1 STRATA_VERIFY_QDEDUP=1 STRATA_DECODE_TIMING=1
B="--pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48 --spec 3 --spec-min-p 0.25 --mtp-window 8192"
S="STRATA_RHP_FUSE=1 STRATA_ROWS_COMBINE=1 STRATA_LDS_DOWN_IQ2=1 STRATA_FUSE_CONVAB=1"
for k in 1 2; do
  EXE=$PWD/../build-q4opt/strata.r22 ./arm.sh h-base$k story $B
  env $S EXE=$PWD/../build-q4opt/strata.rows ./arm.sh h-all$k story $B
done
python3 winsum.py runs/h-base1 runs/h-all1 runs/h-base2 runs/h-all2
