#!/usr/bin/env bash
# Round 102 (2026-12-10 morning): STRATA_ATTN_NC=4 (PR #540's decode attention with 4 cells a score step instead of 8: 114 VGPRs
# instead of 139, 12 waves a SIMD instead of 10; bitwise by qsa_merge_daily_parity, 1172 cases; chunk pass at 3 tokens over 2051
# cells 63-69 -> 53-54 us). Binary build-q4opt/strata.nc4 (rx9060.8 = today's source: the DFlash2 port, off by default, + the
# switch). A B C A B C through the launcher: A strata.grow (the launcher's EXE), B strata.nc4 as is, C strata.nc4 with
# STRATA_ATTN_NC=4. kldec (12 x 200 greedy tokens, kldec.py --cmp) + storyn (27k, 6 x 400, STRATA_DECODE_TIMING).
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
G="net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|steamapps/common|SteamLaunch|DyingLight"
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f -i "$G" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=1 VRAM_GUARD_MIB=300 STRATA_DECODE_TIMING=1 STORY_N=6 STORY_MAX=400
NEW=$here/../build-q4opt/strata.nc4
arm() { local n=$1; shift; while pgrep -f -i "$G" > /dev/null; do sleep 30; done; cat "$M/trunk40-GSQ-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "kldec storyn" > "$here/runs/$n.out" 2>&1; }
for r in 1 2; do
    arm nc-grow$r
    arm nc-new8$r EXE="$NEW"
    arm nc-new4$r EXE="$NEW" STRATA_ATTN_NC=4
done
k() { find "$here/runs/$1" -name kldec.json | head -1; }
for p in "grow1 grow2" "new81 new82" "new41 new42" "grow1 new81" "grow2 new82" "new81 new41" "new82 new42"; do
    set -- $p; echo "== kldec $1 vs $2"; python3 "$here/kldec.py" --cmp "$(k nc-$1)" "$(k nc-$2)"
done
python3 "$here/g1sum.py" "$here/runs" nc grow new8 new4
