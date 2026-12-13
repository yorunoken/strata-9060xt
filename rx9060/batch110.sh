#!/usr/bin/env bash
# Round 110 (2026-12-10 morning): rocprofv3 kernel trace of strata.pad4 (rx9060.12: STRATA_WAVE_PAD also pads native_small_mmvq_kernel;
# the block-score pad is gone again), STRATA_WAVE_PAD=1, launcher defaults otherwise; compared with batch 109's wp-prof2 (strata.pad2).
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
G="net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|steamapps/common|SteamLaunch|DyingLight"
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f -i "$G" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=1 VRAM_GUARD_MIB=300 STRATA_DECODE_TIMING=1 STORY_MAX=500 EXE=$here/prof-wrap.sh REAL_EXE=$here/../build-q4opt/strata.pad4
for p in 1; do
    while pgrep -f -i "$G" > /dev/null; do sleep 30; done
    cat "$M/trunk40-GSQ-IQ3_XXS.gguf" > /dev/null
    STRATA_WAVE_PAD=$p PROF_DIR=$here/runs/wp-prof3/prof "$here/launch-check.sh" wp-prof3 storyprof
done
