#!/usr/bin/env bash
# Round 18 (GSQ): STRATA_ROUTE_TAIL_SKIP (lossy: a missed expert every token of a window ranks >= R is skipped) on
# speed (thinking chats, temperature-0 decode) and on decode-path quality (kldec.py: greedy replies' per-token KL vs
# v-ref; v-ref2 = the floor; v-mp5 checks that --spec-min-p changes nothing at temperature 0).
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
MP=${MP:-0.2}
export REPS=2 RESERVE=3900 PROFILE=$M/expert-profile-trace.bin EXE=$PWD/../build-q4opt/strata.base
export TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1
B="--pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48 --spec 3"
./arm.sh v-ref "kldec think decode" $B --spec-min-p $MP
STRATA_ROUTE_TAIL_SKIP=7 ./arm.sh v-tail7 "kldec think decode" $B --spec-min-p $MP
STRATA_ROUTE_TAIL_SKIP=6 ./arm.sh v-tail6 "kldec think decode" $B --spec-min-p $MP
./arm.sh v-ref2 "kldec think decode" $B --spec-min-p $MP
./arm.sh v-mp5 "kldec" $B --spec-min-p 0.5
python3 thinksum.py runs/v-ref runs/v-tail7 runs/v-tail6 runs/v-ref2
for a in v-tail7 v-tail6 v-ref2 v-mp5; do printf "%-8s " $a; python3 kldec.py --cmp runs/v-ref/kldec.json runs/$a/kldec.json; done
