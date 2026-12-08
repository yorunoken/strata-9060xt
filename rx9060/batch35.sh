#!/usr/bin/env bash
# Round 35: output check per switch (batch 34's combo moved kldec 0.0135 vs a 0.0071 base floor, but combo-to-combo was
# 0.0137 too). kldec only (12 greedy 200-token replies, top-20 logprobs): base / STRATA_VERIFY_QDEDUP=1 / --mtp-window 8192,
# twice, so each switch has its own floor.
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=1 VRAM_GUARD_MIB=512 RESERVE=${RESERVE:-2871} PROFILE=$M/expert-profile-trace.bin EXE=$PWD/../build-q4opt/strata.r22
export TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1
export STRATA_HCD_EXACT=1 STRATA_HC_UPMIX=1
B="--pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48 --spec 3 --spec-min-p 0.25"
for k in 1 2; do
  ./arm.sh k-base$k kldec $B
  STRATA_VERIFY_QDEDUP=1 ./arm.sh k-qd$k kldec $B
  ./arm.sh k-w8k$k kldec $B --mtp-window 8192
done
c() { printf '%-22s' "$1 vs $2:"; python3 kldec.py --cmp runs/$1/kldec.json runs/$2/kldec.json | tail -1; }
c k-base1 k-base2; c k-qd1 k-qd2; c k-w8k1 k-w8k2
c k-base1 k-qd1; c k-base2 k-qd2; c k-base1 k-w8k1; c k-base2 k-w8k2
