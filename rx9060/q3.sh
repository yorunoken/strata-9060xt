#!/usr/bin/env bash
# Queue 3: decode, MTP drafter from the GGUF's blk.40 (IQ4_NL experts) vs none. 256k, mmap experts, reserve 2560, prompt chunks 32768.
cd "$(dirname "$0")"
MTP=$HOME/Documents/Strata/models/qwen4-35b-a3b/mtp-rt-ud-iq3s
common=(--kv int8 --max-context 262144 --kv-resident 32768 --ple-io direct --vram-reserve-mib 2560 --mmap-experts --prefill 32768)
arm() { name=$1; shift; echo "== $name"; STRATA_ARENA_PIN_GIB=6 STRATA_ARENA_LOCK=0 ./run.sh runs/$name "smoke decode" "${common[@]}" "$@"; [ ! -f runs/$name/TRIP ]; }
STRATA_DECODE_TIMING=1 arm d1-nomtp --spec 2 &&
arm d2-mtp-s4 --mtp "$MTP" --spec 4 &&
arm d3-mtp-s2 --mtp "$MTP" --spec 2 &&
arm d4-mtp-s3 --mtp "$MTP" --spec 3
