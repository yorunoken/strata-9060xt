#!/usr/bin/env bash
# Round 109 (2026-12-10 morning): rocprofv3 kernel trace of strata.pad2 (rx9060.10: STRATA_WAVE_PAD also pads block_scores_rows_kernel
# and the T = 3 BF16 projection grid), STRATA_WAVE_PAD=1, launcher defaults otherwise; compared with batch 106's wp-prof1 (strata.pad).
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
G="net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|steamapps/common|SteamLaunch|DyingLight"
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f -i "$G" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=1 VRAM_GUARD_MIB=300 STRATA_DECODE_TIMING=1 STORY_MAX=500 EXE=$here/prof-wrap.sh REAL_EXE=$here/../build-q4opt/strata.pad2
for p in 1; do
    while pgrep -f -i "$G" > /dev/null; do sleep 30; done
    cat "$M/trunk40-GSQ-IQ3_XXS.gguf" > /dev/null
    STRATA_WAVE_PAD=$p PROF_DIR=$here/runs/wp-prof2/prof "$here/launch-check.sh" wp-prof2 storyprof
done
