#!/usr/bin/env bash
# Round 31 (profile, no A/B): where a story decode window goes at 25-28k depth on the qwen4 recipe (strata.r22).
# r-timing: STRATA_DECODE_TIMING=1 (window split: GPU, per-layer host, draft, adapt); r-stages: STRATA_VERIFY_PROFILE=1
# (GPU stages a window; adds ~2 ms of stamps, so its t/s is not comparable).
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=1 VRAM_GUARD_MIB=512 RESERVE=${RESERVE:-2871} PROFILE=$M/expert-profile-trace.bin EXE=$PWD/../build-q4opt/strata.r22
export TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1
export STRATA_HCD_EXACT=1 STRATA_HC_UPMIX=1
B="--pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48 --spec 3 --spec-min-p 0.25"
STRATA_DECODE_TIMING=1 ./arm.sh r-timing "story decode" $B
STRATA_DECODE_TIMING=0 STRATA_VERIFY_PROFILE=1 ./arm.sh r-stages story $B
