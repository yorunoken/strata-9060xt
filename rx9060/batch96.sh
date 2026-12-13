#!/usr/bin/env bash
# Round 96 (2026-12-10): DFlash2 with the draft skipped for a long lookup match (STRATA_DF2_LOOKUP_SKIP=N, window_rule.hpp; Metal's
# default is 8, others 0), conf 0.35 --spec 8, against the MTP launcher; two rounds, think + patch + storyn as batch 94.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
while [ -e "$here/runs/BENCH.lock" ] || pgrep -x cmake > /dev/null || pgrep -x ninja > /dev/null || pgrep -f batch95.sh > /dev/null; do sleep 20; done
while pgrep -f -i "net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|DyingLight" > /dev/null; do sleep 30; done   # the user's games come first
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=1 EXE=$here/../build-q4opt/strata.df2b VRAM_GUARD_MIB=300 STRATA_DECODE_TIMING=1 REPS=2 STORY_N=6 STORY_MAX=400
arm() { local n=$1 s=$2; shift 2; while pgrep -f -i "net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|DyingLight" > /dev/null; do sleep 30; done; cat "$M/trunk40-GSQ-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s" > "$here/runs/$n.out" 2>&1; }
for r in 1 2; do
    arm g3-mtp$r "think patch storyn"
    arm g3-k8$r "think patch storyn" DRAFTER=dflash2 DF2_CONF=0.35 STRATA_DF2_LOOKUP_SKIP=8
    arm g3-k4$r "think patch storyn" DRAFTER=dflash2 DF2_CONF=0.35 STRATA_DF2_LOOKUP_SKIP=4
done
python3 "$here/g1sum.py" "$here/runs" g3 mtp k8 k4
