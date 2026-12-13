#!/usr/bin/env bash
# Round 101 (2026-12-10 08:00): batch 93's rocprofv3 trace again (story decode at 27k through the launcher's config,
# strata.grow, lookup chain on), now with STRATA_ATTN_PRE75=1 (the launcher's since batch 100) and after the 06:56 reboot
# into Linux 7.3.8. Re-ranks the verify and draft kernels against their byte floors before the hc and attention work.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
G="net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|steamapps/common|SteamLaunch|DyingLight"
while [ -e "$here/runs/BENCH.lock" ] || pgrep -x cmake > /dev/null || pgrep -x ninja > /dev/null; do sleep 20; done
while pgrep -f -i "$G" > /dev/null; do sleep 30; done   # the user's games come first
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
cat "$M/trunk40-GSQ-IQ3_XXS.gguf" > /dev/null   # the reboot left the page cache cold
export VISION=1 VRAM_GUARD_MIB=300 STRATA_DECODE_TIMING=1 STORY_MAX=500
export EXE=$here/prof-wrap.sh REAL_EXE=$here/../build-q4opt/strata.grow PROF_DIR=$here/runs/d-prof2/prof
"$here/launch-check.sh" d-prof2 storyprof
ls -la "$here/runs/d-prof2/prof" | head
