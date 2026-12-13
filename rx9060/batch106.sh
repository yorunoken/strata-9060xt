#!/usr/bin/env bash
# Round 106 (2026-12-10 morning): batch 105 was not clear at the window level (stories 17.97 -> 17.63 ms in round 1, 17.91
# vs 17.93 in round 2). rocprofv3 kernel traces of the same story run with STRATA_WAVE_PAD 0 and 1 (strata.pad, launcher
# defaults otherwise), to compare the padded kernels' own times.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
G="net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|steamapps/common|SteamLaunch|DyingLight"
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f -i "$G" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=1 VRAM_GUARD_MIB=300 STRATA_DECODE_TIMING=1 STORY_MAX=500 EXE=$here/prof-wrap.sh REAL_EXE=$here/../build-q4opt/strata.pad
for p in 0 1; do
    while pgrep -f -i "$G" > /dev/null; do sleep 30; done
    cat "$M/trunk40-GSQ-IQ3_XXS.gguf" > /dev/null
    STRATA_WAVE_PAD=$p PROF_DIR=$here/runs/wp-prof$p/prof "$here/launch-check.sh" wp-prof$p storyprof
done
