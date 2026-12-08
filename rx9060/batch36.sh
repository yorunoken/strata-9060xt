#!/usr/bin/env bash
# Round 36: HIP_FORCE_DEV_KERNARG=1 (kernel arguments in device memory instead of pinned host memory; aims at the ~2.3 us
# per dependent kernel of the ~1140-kernel verify window) against the new launcher config (--mtp-window 8192 +
# STRATA_VERIFY_QDEDUP=1). Story suite at 25-28k, A B A B; judge by GPU ms a window (winsum.py), then t/s.
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=1 VRAM_GUARD_MIB=512 RESERVE=${RESERVE:-2871} PROFILE=$M/expert-profile-trace.bin EXE=$PWD/../build-q4opt/strata.r22
export TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1
export STRATA_HCD_EXACT=1 STRATA_HC_UPMIX=1 STRATA_VERIFY_QDEDUP=1 STRATA_DECODE_TIMING=1
B="--pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48 --spec 3 --spec-min-p 0.25 --mtp-window 8192"
for k in 1 2; do
  ./arm.sh d-base$k story $B
  HIP_FORCE_DEV_KERNARG=1 ./arm.sh d-kern$k story $B
done
python3 winsum.py runs/d-base1 runs/d-kern1 runs/d-base2 runs/d-kern2
