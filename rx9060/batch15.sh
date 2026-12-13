#!/usr/bin/env bash
# Round 15 (GSQ IQ3_XXS): new decode config vs the old launcher's, A/B/A/B on a 120k-token prompt (needles, 256-token
# answer), fixed reserve so both have the same expert cache. Short cold prompts were too noisy (batch 14).
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=1 DEEP=120000 RESERVE=3900 PROFILE=$PWD/runs/trace/profile-trace.bin EXE=$PWD/../build-q4opt/strata
export TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native
NEW="STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1"
B="--spec 3 --spec-min-p 0.5 --pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48"
env $NEW ./arm.sh m-new1 "deep" $B
./arm.sh m-old1 "deep" --spec 3
env $NEW ./arm.sh m-new2 "deep" $B
./arm.sh m-old2 "deep" --spec 3
for r in m-new1 m-old1 m-new2 m-old2; do printf "%-7s " $r; grep -hE "^deep   fill" runs/batch15.log | sed -n "$(( $(echo m-new1 m-old1 m-new2 m-old2 | tr ' ' '\n' | grep -n "^$r$" | cut -d: -f1) ))p"; done
