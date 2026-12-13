#!/usr/bin/env bash
# Round 27 (diagnostic): STRATA_HC_TRACE2, layer 0 first half arrays, default vs fused.
# adopted STRATA_HCD_EXACT=1, same binary (strata.upmix) for both arms. x-upchk: STRATA_HC_UPMIX_CHECK lines (mixed vs
# the default pair) on a kl-only server, kept apart from the timing arm.
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=1 RESERVE=3900 COLD="30000" DEEP=120000 PROFILE=$M/expert-profile-trace.bin EXE=$PWD/../build-q4opt/strata.upchk
export TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1
export STRATA_PREFILL_TIMING=1 STRATA_HCD_EXACT=1
B="--pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48 --spec 3 --spec-min-p 0.25"
STRATA_HC_TRACE2=$PWD/runs/tr2-ref.bin ./arm.sh x-tr2ref kl $B
STRATA_HC_TRACE2=$PWD/runs/tr2-um.bin STRATA_HC_UPMIX=1 ./arm.sh x-tr2um kl $B
python3 tr2cmp.py runs/tr2-ref.bin runs/tr2-um.bin
printf "x-tr2um    "; python3 klsrv.py --cmp runs/x-tr2ref/kl.json runs/x-tr2um/kl.json
