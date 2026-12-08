#!/usr/bin/env bash
# The fused worktree's UD_PARITY check on klsrv prompt I (fresh server): parity.sh OUT I [MASK]
here=$(cd "$(dirname "$0")" && pwd); out=$here/runs/$1; i=$2; mkdir -p "$out"
export PORT=8094 EXE=$HOME/Applications/AI/strata-rx9060-fused/build-gfx1200/strata STRATA_ARENA_PIN_GIB=6 STRATA_ARENA_LOCK=0
export STRATA_PF_UD_PARITY=1 STRATA_PF_FUSED=1 STRATA_PF_FUSED_UD=1 STRATA_PF_FUSED_UD_MASK=${3:-7}
gpu=$(for c in /sys/class/drm/card[0-9]*/device; do echo "$(cat "$c/mem_info_vram_total" 2>/dev/null || echo 0) $c"; done | sort -n | tail -1 | cut -d" " -f2)
used=$(( $(cat "$gpu/mem_info_vram_used") / 1048576 )); R=$(( 2560 + (used > 1280 ? used - 1280 : 0) ))
setsid "$here/serve.sh" "$out" --kv int8 --max-context 65536 --kv-resident 32768 --ple-io direct --vram-reserve-mib $R --mmap-experts \
  --prefill 32768 --spec 2 &
pg=$!; trap 'kill -TERM -- -$pg 2>/dev/null; wait $pg 2>/dev/null' EXIT
until grep -q '^ready:' "$out/server.log" 2>/dev/null; do kill -0 $pg 2>/dev/null || { tail "$out/server.log"; exit 1; }; sleep 2; done
python3 "$here/klone.py" 8094 "$i"
grep -a 'UD_PARITY' "$out/engine.log"
