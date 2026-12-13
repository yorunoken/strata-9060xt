#!/usr/bin/env bash
# Routing trace of the profile corpus (thinking on and off) on the launcher recipe: runs/trace/routing.bin
here=$(cd "$(dirname "$0")" && pwd)
out=$here/runs/trace; mkdir -p "$out"
used=$(( $(cat /sys/class/drm/card1/device/mem_info_vram_used) / 1048576 ))
RESERVE=$(( 2560 + (used > 1280 ? used - 1280 : 0) ))
export PORT=8098 STRATA_ARENA_PIN_GIB=6 STRATA_ARENA_LOCK=0
setsid "$here/serve.sh" "$out" --kv int8 --max-context 262144 --kv-resident 32768 --ple-io direct --vram-reserve-mib $RESERVE \
  --mmap-experts --prefill 32768 --mtp $HOME/Documents/Strata/models/qwen4-35b-a3b/mtp-rt-native --spec 3 --spec-min-p 0.5 \
  --mtp-draft-vocab "$here/../terminal/data/draft_vocab_en.bin" --dump-routing "$out/routing.bin" &
pg=$!
trap 'kill -TERM -- -$pg 2>/dev/null; wait $pg 2>/dev/null' EXIT
until grep -q '^ready:' "$out/server.log" 2>/dev/null; do kill -0 $pg 2>/dev/null || { tail "$out/server.log"; exit 1; }; sleep 2; done
python3 "$here/trace.py" 8098 300
