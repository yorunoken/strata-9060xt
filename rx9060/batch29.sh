#!/usr/bin/env bash
# Round 29: the driver's GPU pauses (KFD queue evictions on page migration) in the user's real use. Story suite = a ~27k-token
# system prompt + a long story with thinking on + a follow-up turn, on the qwen4 launcher's exact recipe (strata.r22).
# Arms: base / GPU_PINNED_MIN_XFER_SIZE=1000000 (pageable swap copies staged by ROCclr, not pinned in place as userptrs)
# A B A B, then base with the iGPU hidden from ROCr (one GPU to evict and restore). Judge by paused ms and decode t/s.
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=1 RESERVE=${RESERVE:-2871} PROFILE=$M/expert-profile-trace.bin EXE=$PWD/../build-q4opt/strata.r22 STRATA_DECODE_TIMING=0
export TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1
export STRATA_HCD_EXACT=1 STRATA_HC_UPMIX=1
B="--pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48 --spec 3 --spec-min-p 0.25"
./arm.sh p-base story $B
GPU_PINNED_MIN_XFER_SIZE=1000000 ./arm.sh p-xfer story $B
./arm.sh p-base2 story $B
GPU_PINNED_MIN_XFER_SIZE=1000000 ./arm.sh p-xfer2 story $B
( sleep 120; ls /sys/class/kfd/kfd/proc/"$(pgrep -n -f -- '--serve --pack')"/ ) > /tmp/claude-1000/s/136470308738/scratchpad/p-hide-kfd.txt 2>&1 &
ROCR_VISIBLE_DEVICES=GPU-cdcd232b1f836d96 ./arm.sh p-hide story $B
for r in p-base p-xfer p-base2 p-xfer2 p-hide; do
  printf '%-8s ' $r; python3 -c "
import json,sys
for l in open('runs/$r/requests.jsonl'):
    d=json.loads(l); print(f\"{d['name']:8} {d.get('gen','?'):>5} tok {d.get('decode_tps','?'):>6} t/s paused {d['pause_ms']} ms migrated {d['pgmigrate_success']} stalls {d['compact_stall']}\", end=' | ')
print()" 2>/dev/null || echo "no requests"
done
