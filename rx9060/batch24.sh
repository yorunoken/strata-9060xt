#!/usr/bin/env bash
# Round 24: the fused up + mix moved after the inject GEMM (strata.upmix2): KL and timing against x-ref.
# adopted STRATA_HCD_EXACT=1, same binary (strata.upmix) for both arms. x-upchk: STRATA_HC_UPMIX_CHECK lines (mixed vs
# the default pair) on a kl-only server, kept apart from the timing arm.
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=1 RESERVE=3900 COLD="30000" DEEP=120000 PROFILE=$M/expert-profile-trace.bin EXE=$PWD/../build-q4opt/strata.upmix2
export TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1
export STRATA_PREFILL_TIMING=1 STRATA_HCD_EXACT=1
B="--pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48 --spec 3 --spec-min-p 0.25"
STRATA_HC_UPMIX=1 ./arm.sh x-upmix2 "kl cold deep" $B
python3 phases.py runs/x-ref runs/x-upmix runs/x-upmix2
printf "x-upmix2  "; python3 klsrv.py --cmp runs/x-ref/kl.json runs/x-upmix2/kl.json
