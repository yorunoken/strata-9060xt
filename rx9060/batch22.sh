#!/usr/bin/env bash
# Round 22 (GSQ prefill): Codex's gfx12 port of the fused hyper-connection up + mix (STRATA_HC_UPMIX=1), on top of the
# adopted STRATA_HCD_EXACT=1, same binary (strata.upmix) for both arms. x-upchk: STRATA_HC_UPMIX_CHECK lines (mixed vs
# the default pair) on a kl-only server, kept apart from the timing arm.
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=1 RESERVE=3900 COLD="30000" DEEP=120000 PROFILE=$M/expert-profile-trace.bin EXE=$PWD/../build-q4opt/strata.upmix
export TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1
export STRATA_PREFILL_TIMING=1 STRATA_HCD_EXACT=1
B="--pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48 --spec 3 --spec-min-p 0.25"
STRATA_HC_UPMIX=1 STRATA_HC_UPMIX_CHECK=4 ./arm.sh x-upchk kl $B
./arm.sh x-ref "kl cold deep" $B
STRATA_HC_UPMIX=1 ./arm.sh x-upmix "kl cold deep" $B
./arm.sh x-ple1k "cold deep" $B --ple-inflight 1024
grep -h "STRATA_HC_UPMIX\|(upmix)" runs/x-upchk/engine.log | head -12
python3 phases.py runs/w-ref runs/w-hcdx runs/x-ref runs/x-upmix runs/x-ple1k
for a in x-upchk x-upmix; do printf "%-9s " $a; python3 klsrv.py --cmp runs/x-ref/kl.json runs/$a/kl.json; done
