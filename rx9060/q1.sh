#!/usr/bin/env bash
# Queue 1: prompt chunk size (--prefill) at 256k, mmap experts, reserve 2560.
cd "$(dirname "$0")"
common=(--kv int8 --spec 2 --max-context 262144 --kv-resident 32768 --ple-io direct --vram-reserve-mib 2560 --mmap-experts)
for p in 4096 8192; do
  echo "== prefill $p"
  STRATA_ARENA_PIN_GIB=6 STRATA_ARENA_LOCK=0 STRATA_PREFILL_TIMING=1 ./run.sh runs/a3-p$p "cold" "${common[@]}" --prefill $p
  [ -f runs/a3-p$p/TRIP ] && break
done
