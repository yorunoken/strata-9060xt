#!/usr/bin/env bash
# Round 38 (screen, one round): on strata.rows (STRATA_RHP_FUSE build + STRATA_ROWS_COMBINE) each switch next to the
# r22 launcher config, each arm adding one switch to the previous: RHP_FUSE, ROWS_COMBINE (exact, verify_fuse_parity),
# LDS_DOWN_IQ2 (exact, native_expert_parity), FUSE_CONVAB (exact, 143-amdk), GR_RDNA (the split-K hc read: not bitwise,
# checked at start with a tolerance), GR_FUSED (its down + up in one grid-barrier launch). Story suite at 25-28k; judge by
# GPU ms a window (winsum.py).
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=1 VRAM_GUARD_MIB=512 RESERVE=${RESERVE:-2871} PROFILE=$M/expert-profile-trace.bin
export TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1
export STRATA_HCD_EXACT=1 STRATA_HC_UPMIX=1 STRATA_VERIFY_QDEDUP=1 STRATA_DECODE_TIMING=1
B="--pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48 --spec 3 --spec-min-p 0.25 --mtp-window 8192"
N=$PWD/../build-q4opt/strata.rows
EXE=$PWD/../build-q4opt/strata.r22 ./arm.sh f-base story $B
EXE=$N STRATA_RHP_FUSE=1 ./arm.sh f-rhp story $B
EXE=$N STRATA_RHP_FUSE=1 STRATA_ROWS_COMBINE=1 ./arm.sh f-rows story $B
export STRATA_LDS_DOWN_IQ2=1
EXE=$N STRATA_RHP_FUSE=1 STRATA_ROWS_COMBINE=1 ./arm.sh f-iq2 story $B
EXE=$N STRATA_RHP_FUSE=1 STRATA_ROWS_COMBINE=1 STRATA_FUSE_CONVAB=1 ./arm.sh f-convab story $B
EXE=$N STRATA_RHP_FUSE=1 STRATA_ROWS_COMBINE=1 STRATA_FUSE_CONVAB=1 STRATA_GR_RDNA=1 ./arm.sh f-rdna story $B
EXE=$N STRATA_RHP_FUSE=1 STRATA_ROWS_COMBINE=1 STRATA_FUSE_CONVAB=1 STRATA_GR_RDNA=1 STRATA_GR_FUSED=1 ./arm.sh f-rdnaf story $B
unset STRATA_LDS_DOWN_IQ2
EXE=$PWD/../build-q4opt/strata.r22 ./arm.sh f-base2 story $B
python3 winsum.py runs/f-base runs/f-rhp runs/f-rows runs/f-iq2 runs/f-convab runs/f-rdna runs/f-rdnaf runs/f-base2
grep -a -h "strata hc" runs/f-rdna/engine.log runs/f-rdnaf/engine.log | sort | uniq -c
