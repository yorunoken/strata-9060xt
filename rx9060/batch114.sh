#!/usr/bin/env bash
# Round 114 (2026-12-10 ~13:30): rocprofv3 kernel trace of strata.pad5 (rx9060.13: STRATA_WAVE_PAD also pads the drafter hc up,
# the MoE gate-up / down at 1,024 / 2,048 waves, the pre75 attention and every BF16 mmvf window size), launcher defaults
# otherwise; compared with batch 110's wp-prof3 (strata.pad4).
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
G="net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|steamapps/common|SteamLaunch|DyingLight"
while [ -e "$here/runs/BENCH.lock" ] || pgrep -f -i "$G" > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=1 VRAM_GUARD_MIB=300 STRATA_DECODE_TIMING=1 STORY_MAX=500 EXE=$here/prof-wrap.sh REAL_EXE=$here/../build-q4opt/strata.pad5
for p in 1; do
    while pgrep -f -i "$G" > /dev/null; do sleep 30; done
    cat "$M/trunk40-GSQ-IQ3_XXS.gguf" > /dev/null
    STRATA_WAVE_PAD=$p PROF_DIR=$here/runs/wp-prof4/prof "$here/launch-check.sh" wp-prof4 storyprof
done
