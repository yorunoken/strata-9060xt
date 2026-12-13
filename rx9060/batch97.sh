#!/usr/bin/env bash
# Round 97 (2026-12-10): rocprofv3 kernel trace of the DFlash2 launcher (strata.df2b, conf 0.35, --spec 8) on story decode at 27k
# (storyprof, last request = decode on a cached prefix), to rank the draft round's kernels: it takes 3.0 ms a window against a
# ~1.2 ms byte floor (250 MiB of layer weights + 65 MiB draft head + 21 MiB fc a round; NOTES batch 94).
set -u
here=$(cd "$(dirname "$0")" && pwd)
while [ -e "$here/runs/BENCH.lock" ] || pgrep -x cmake > /dev/null || pgrep -x ninja > /dev/null || pgrep -f "batch9[56].sh" > /dev/null; do sleep 20; done
while pgrep -f -i "net.minecraft|minecraft/|org.prismlauncher.EntryPoint|steam_app|DyingLight" > /dev/null; do sleep 30; done   # the user's games come first
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=1 VRAM_GUARD_MIB=300 STRATA_DECODE_TIMING=1 STORY_MAX=500 DRAFTER=dflash2 DF2_CONF=0.35
export EXE=$here/prof-wrap.sh REAL_EXE=$here/../build-q4opt/strata.df2b PROF_DIR=$here/runs/df2-prof/prof
"$here/launch-check.sh" df2-prof storyprof
ls -la "$here/runs/df2-prof/prof" | head
