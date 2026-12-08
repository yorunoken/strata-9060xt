#!/usr/bin/env bash
# Round 19 (GSQ prefill): STRATA_PREFILL_TIMING=1 breakdown on a cold 30k and a 120k prompt, and the opt-in prompt-path
# hyper-connection switches: STRATA_HCD_EXACT=1 (bitwise), STRATA_PF_HCDOWN=1 (rounding-level), STRATA_HC_UPMIX=1.
# kl first (fresh server): first-token KL vs w-ref for the rounding-level ones.
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=1 RESERVE=3900 COLD="30000" DEEP=120000 PROFILE=$M/expert-profile-trace.bin EXE=$PWD/../build-q4opt/strata.base
export TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1
export STRATA_PREFILL_TIMING=1
B="--pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48 --spec 3 --spec-min-p 0.25"
./arm.sh w-ref "kl cold deep" $B
STRATA_HCD_EXACT=1 ./arm.sh w-hcdx "kl cold deep" $B
STRATA_PF_HCDOWN=1 ./arm.sh w-hcdown "kl cold deep" $B
STRATA_HC_UPMIX=1 ./arm.sh w-upmix "kl cold deep" $B
for a in w-ref w-hcdx w-hcdown w-upmix; do echo "== $a"; grep -h "prefill timing: [0-9]* tokens" runs/$a/engine.log | sed 's/(\([0-9.]*%\))/\1/g' | cut -c1-160; done
for a in w-hcdx w-hcdown w-upmix; do printf "%-9s " $a; python3 klsrv.py --cmp runs/w-ref/kl.json runs/$a/kl.json; done
