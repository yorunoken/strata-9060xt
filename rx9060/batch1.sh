#!/usr/bin/env bash
cd "$(dirname "$0")"
export REPS=3
./arm.sh b1-base "decode" --spec 3
./arm.sh b1-s3-mp5 "decode" --spec 3 --spec-min-p 0.5
./arm.sh b1-s4-mp5 "decode" --spec 4 --spec-min-p 0.5
./arm.sh b1-s5-mp5 "decode" --spec 5 --spec-min-p 0.5
./arm.sh b1-s3-hn "decode" --spec 3 --mtp-hnorm stream
./arm.sh b1-s3-ad0 "decode" --spec 3 --adapt-every 0
MTPDIR=$HOME/Documents/Strata/models/qwen4-35b-a3b/mtp-rt-native ./arm.sh b1-s3-q4k "decode" --spec 3
python3 summ.py runs/b1-*
