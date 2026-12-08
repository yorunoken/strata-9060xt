#!/usr/bin/env bash
# Round 37: STRATA_RHP_FUSE=1 (route_topk_logits + resident_hits_plan + doorbell_publish_res in one launch, strata.rhp;
# rhp_parity: bitwise the three launches) against the launcher config on strata.r22. Story suite at 25-28k, A B A B;
# judge by GPU ms a window (winsum.py), then t/s.
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=1 VRAM_GUARD_MIB=512 RESERVE=${RESERVE:-2871} PROFILE=$M/expert-profile-trace.bin
export TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1
export STRATA_HCD_EXACT=1 STRATA_HC_UPMIX=1 STRATA_VERIFY_QDEDUP=1 STRATA_DECODE_TIMING=1
B="--pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48 --spec 3 --spec-min-p 0.25 --mtp-window 8192"
for k in 1 2; do
  EXE=$PWD/../build-q4opt/strata.r22 ./arm.sh e-base$k story $B
  EXE=$PWD/../build-q4opt/strata.rhp STRATA_RHP_FUSE=1 ./arm.sh e-rhp$k story $B
done
python3 winsum.py runs/e-base1 runs/e-rhp1 runs/e-base2 runs/e-rhp2
