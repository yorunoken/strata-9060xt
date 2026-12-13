#!/usr/bin/env bash
# Round 100 (2026-12-10): STRATA_ATTN_PRE75=1 again (PR #540's decode-attention chunk kernel; batch 63: -1.9% a window, batch 64:
# rejected for divergent replies). qsa_merge_daily_parity now builds for HIP and passes bit-identical on gfx1200 (1172 cases, x3
# with the production entries on PRE75), so this re-measures on the launcher (strata.grow): A B A B, kldec (12 x 200 greedy tokens,
# replies compared with kldec.py --cmp) + storyn (27k, 6 x 400, STRATA_DECODE_TIMING).
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
G="net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|DyingLight"
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f -i "$G" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=1 VRAM_GUARD_MIB=300 STRATA_DECODE_TIMING=1 STORY_N=6 STORY_MAX=400
arm() { local n=$1; shift; while pgrep -f -i "$G" > /dev/null; do sleep 30; done; cat "$M/trunk40-GSQ-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "kldec storyn" > "$here/runs/$n.out" 2>&1; }
arm pa-def1 STRATA_ATTN_PRE75=0
arm pa-pre1 STRATA_ATTN_PRE75=1
arm pa-def2 STRATA_ATTN_PRE75=0
arm pa-pre2 STRATA_ATTN_PRE75=1
k() { find "$here/runs/$1" -name kldec.json | head -1; }
for p in "def1 def2" "pre1 pre2" "def1 pre1" "def2 pre2" "def1 pre2"; do set -- $p; echo "== kldec $1 vs $2"; python3 "$here/kldec.py" --cmp "$(k pa-$1)" "$(k pa-$2)"; done
python3 "$here/g1sum.py" "$here/runs" pa def pre
