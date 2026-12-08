#!/usr/bin/env bash
# First-token KL of the fused UD kernels: the fused build with STRATA_PF_FUSED_UD=0 (FP16 path) and =1.
cd "$(dirname "$0")"
F=$HOME/Applications/AI/strata-rx9060-fused/build-gfx1200/strata
common=(--kv int8 --max-context 65536 --kv-resident 32768 --ple-io direct --vram-reserve-mib 2560 --mmap-experts --prefill 32768 --spec 2)
for ud in 0 1; do
  echo "== UD=$ud"
  EXE=$F STRATA_PF_FUSED_UD=$ud STRATA_ARENA_PIN_GIB=6 STRATA_ARENA_LOCK=0 ./run.sh runs/kl-ud$ud "smoke kl" "${common[@]}"
done
python3 klsrv.py --cmp runs/kl-ud0/kl.json runs/kl-ud1/kl.json
