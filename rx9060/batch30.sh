#!/usr/bin/env bash
# Round 30: round 29 (the driver's GPU pauses in the user's real use, story suite) again with the bench VRAM guard at 512 MiB:
# the 27k-token prompt peaks at ~0.9 GiB free, as qwen4 itself runs. Arms, two rounds: base / GPU_PINNED_MIN_XFER_SIZE=1000000
# (pageable swap copies staged, not pinned in place) / p-room: 1 GiB more VRAM headroom (VRAM pressure: TTM evicting KFD
# buffers?) / p-hide: the iGPU hidden from ROCr (one GPU to evict and restore). Judge by real paused ms and decode t/s.
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=1 VRAM_GUARD_MIB=512 PROFILE=$M/expert-profile-trace.bin EXE=$PWD/../build-q4opt/strata.r22 STRATA_DECODE_TIMING=0
export TRUNK=$M/trunk40-GSQ-IQ3_XXS.gguf PACK=$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs MTPDIR=$M/mtp-rt-gsq-native
export STRATA_VERIFY_DEVICE_HITS=1 STRATA_MMVQ_ROWS1_MAX=2048 STRATA_LFUSE=1 STRATA_ATTN_LANECELL=0 STRATA_FORCE_AVX2=1
export STRATA_HCD_EXACT=1 STRATA_HC_UPMIX=1
B="--pcie-frac 0 --mtp-q4 all --adapt-every 2 --adapt-swaps 48 --spec 3 --spec-min-p 0.25"
R=2871
for k in 1 2; do
  RESERVE=$R ./arm.sh q-base$k story $B
  RESERVE=$R GPU_PINNED_MIN_XFER_SIZE=1000000 ./arm.sh q-xfer$k story $B
  RESERVE=$((R + 1024)) ./arm.sh q-room$k story $B
  RESERVE=$R ROCR_VISIBLE_DEVICES=GPU-cdcd232b1f836d96 ./arm.sh q-hide$k story $B
done
for r in q-base1 q-xfer1 q-room1 q-hide1 q-base2 q-xfer2 q-room2 q-hide2; do
  printf '%-8s %s ' $r "$(grep -o 'expert cache [0-9]* slots' runs/$r/engine.log | head -1)"; python3 -c "
import json
for l in open('runs/$r/requests.jsonl'):
    d=json.loads(l); print(f\"{d['name']:8} {d.get('gen','?'):>5} tok {d.get('decode_tps','?'):>6} t/s paused {d['pause_ms']} ms gpus {d['kfd_gpus']} migrated {d['pgmigrate_success']} stalls {d['compact_stall']}\", end=' | ')
print()" 2>/dev/null || echo "no requests"
  [ -e runs/$r/TRIP ] && cat runs/$r/TRIP
done
