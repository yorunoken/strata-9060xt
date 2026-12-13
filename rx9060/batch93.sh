#!/usr/bin/env bash
# Round 93 (2026-12-10): rocprofv3 kernel trace of story decode at 27k through the launcher's own config (strata.grow = the launcher's EXE, lookup
# chain on), to rank the MTP draft step's kernels against their byte floors (NOTES: "the draft steps run at ~2x their bandwidth
# floor", ~1.9 ms a window). Last request of storyprof = decode on a cached 27k prefix.
set -u
here=$(cd "$(dirname "$0")" && pwd)
while [ -e "$here/runs/BENCH.lock" ] || pgrep -x cmake > /dev/null || pgrep -x ninja > /dev/null; do sleep 20; done
while pgrep -f -i "net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|DyingLight" > /dev/null; do sleep 30; done   # the user's games come first
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=1 VRAM_GUARD_MIB=300 STRATA_DECODE_TIMING=1 STORY_MAX=500
export EXE=$here/prof-wrap.sh REAL_EXE=$here/../build-q4opt/strata.grow PROF_DIR=$here/runs/d-prof/prof
"$here/launch-check.sh" d-prof storyprof
ls -la "$here/runs/d-prof/prof" | head
