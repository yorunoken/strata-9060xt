#!/usr/bin/env bash
# Round 23: STRATA_HC_UPMIX_CHECK on every read, with the 16-bit images (strata.upchk), to find where batch 22's KL 0.38 comes from.
# adopted STRATA_HCD_EXACT=1, same binary (strata.upmix) for both arms. x-upchk: STRATA_HC_UPMIX_CHECK lines (mixed vs
# the default pair) on a kl-only server, kept apart from the timing arm.
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=1 RESERVE=3900 COLD="30000" DEEP=120000 PROFILE=$M/expert-profile-trace.bin EXE=$PWD/../build-q4opt/strata.upchk
export TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1
export STRATA_PREFILL_TIMING=1 STRATA_HCD_EXACT=1
B="--pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48 --spec 3 --spec-min-p 0.25"
STRATA_HC_UPMIX=1 STRATA_HC_UPMIX_CHECK=100000 ./arm.sh x-upchk2 kl $B
grep -h "UPMIX_CHECK" runs/x-upchk2/engine.log | awk '{rms=$11; sub(",","",rms); if (rms+0 > m) m = rms+0; n++} END {print n, "reads, max mixed rel RMS", m}'
grep -h "UPMIX_CHECK" runs/x-upchk2/engine.log | sort -t'%' -k1 | awk -F'images differing ' '{print $2}' | sort | uniq -c | sort -rn | head -5
grep -h "UPMIX_CHECK" runs/x-upchk2/engine.log | awk '{split($0,a,"bf "); split(a[2],b,"%"); if (b[1]+0 > 0.1) print}' | head -10
printf "x-upchk2  "; python3 klsrv.py --cmp runs/x-ref/kl.json runs/x-upchk2/kl.json
