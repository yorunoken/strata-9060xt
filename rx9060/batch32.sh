#!/usr/bin/env bash
# Round 32 (profile): rocprofv3 kernel trace of one story decode at 27k depth on the qwen4 recipe (strata.r22), to rank kernels
# per window against their byte floors. Last request = decode only (prefix cached by a first request).
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=1 VRAM_GUARD_MIB=512 RESERVE=${RESERVE:-2871} PROFILE=$M/expert-profile-trace.bin STORY_MAX=600
export EXE=$PWD/prof-wrap.sh REAL_EXE=$PWD/../build-q4opt/strata.r22 PROF_DIR=$PWD/runs/s-prof27k/prof
export TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1
export STRATA_HCD_EXACT=1 STRATA_HC_UPMIX=1 STRATA_DECODE_TIMING=1
./arm.sh s-prof27k storyprof --pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48 --spec 3 --spec-min-p 0.25
