#!/usr/bin/env bash
# Round 99 (2026-12-10): resume after the 05:39-05:44 Minecraft overlap. Reruns batch 95's round-2 DFlash2 arms (g2-s42, g2-s52; the
# overlapped ones are kept as *-void), then batches 96, 97 and 98 in turn. Every arm waits while a game runs.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
G="net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|DyingLight"
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f -i "$G" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"
export VISION=1 EXE=$here/../build-q4opt/strata.df2b VRAM_GUARD_MIB=300 STRATA_DECODE_TIMING=1 REPS=2 STORY_N=6 STORY_MAX=400
arm() { local n=$1 s=$2; shift 2; while pgrep -f -i "$G" > /dev/null; do sleep 30; done; cat "$M/trunk40-GSQ-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s" > "$here/runs/$n.out" 2>&1; }
arm g2-s42 "think patch storyn" DRAFTER=dflash2 DF2_CONF=0.35 DF2_SPEC=4
arm g2-s52 "think patch storyn" DRAFTER=dflash2 DF2_CONF=0.35 DF2_SPEC=5
rm -f "$here/runs/BENCH.lock"
python3 "$here/g1sum.py" "$here/runs" g2 mtp s4 s5 > "$here/runs/batch95.out" 2>&1
"$here/batch96.sh" > "$here/runs/batch96.out" 2>&1
"$here/batch97.sh" > "$here/runs/batch97.out" 2>&1
"$here/batch98.sh" > "$here/runs/batch98.out" 2>&1
