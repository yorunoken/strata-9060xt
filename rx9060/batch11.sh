#!/usr/bin/env bash
# Decode A/B round 11 on base = ROWS1_MAX 2048 + LFUSE + ATTN_LANECELL=0 + --mtp-q4 all: the adaptive tier's interval / cap,
# and ROCclr staging the swaps' pageable copies (GPU_PINNED_MIN_XFER_SIZE=1000000 MiB) instead of pinning each source in place.
cd "$(dirname "$0")"
export REPS=4 MTPDIR=$HOME/Documents/Strata/models/qwen4-35b-a3b/mtp-rt-native PROFILE=$PWD/runs/trace/profile-trace.bin EXE=$PWD/../build-q4opt/strata
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0
B="--spec 3 --spec-min-p 0.5 --pcie-frac 0 --mtp-q4 all"
REPS=1 ./arm.sh z-warm "decode" $B
./arm.sh z-base "decode" $B
./arm.sh z-ev2 "decode" $B --adapt-every 2 --adapt-swaps 48
GPU_PINNED_MIN_XFER_SIZE=1000000 ./arm.sh z-xfer "decode" $B
GPU_PINNED_MIN_XFER_SIZE=1000000 ./arm.sh z-ev2x "decode" $B --adapt-every 2 --adapt-swaps 48
./arm.sh z-ev1 "decode" $B --adapt-every 1 --adapt-swaps 24
./arm.sh z-ev2s32 "decode" $B --adapt-every 2 --adapt-swaps 32
./arm.sh z-base2 "decode" $B
./arm.sh z-ev2b "decode" $B --adapt-every 2 --adapt-swaps 48
python3 summ.py runs/z-*
