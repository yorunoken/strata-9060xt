#!/usr/bin/env bash
# Queue 4: decode with MTP spec 3: English draft-vocab subset, 4-bit draft head, all misses over PCIe.
cd "$(dirname "$0")"
MTP=$HOME/Documents/Strata/models/qwen4-35b-a3b/mtp-rt-gsq-native-20261207
DV=$PWD/../terminal/data/draft_vocab_en.bin
common=(--kv int8 --max-context 262144 --kv-resident 32768 --ple-io direct --vram-reserve-mib 2560 --mmap-experts --prefill 32768 --mtp "$MTP")
arm() { name=$1; shift; echo "== $name"; STRATA_ARENA_PIN_GIB=6 STRATA_ARENA_LOCK=0 STRATA_DECODE_TIMING=1 ./run.sh runs/$name "smoke decode" "${common[@]}" "$@"; [ ! -f runs/$name/TRIP ]; }
arm e1-s3-dven --spec 3 --mtp-draft-vocab "$DV" &&
arm e2-s3-dven-q4h --spec 3 --mtp-draft-vocab "$DV" --mtp-q4 head &&
arm e3-s3-dven-pcie1 --spec 3 --mtp-draft-vocab "$DV" --pcie-frac 1 &&
arm e4-s4-dven-q4h --spec 4 --mtp-draft-vocab "$DV" --mtp-q4 head
