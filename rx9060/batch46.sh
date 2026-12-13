#!/usr/bin/env bash
# Round 46 (2026-12-07): where the decode window goes now, at the user's depth, on the launcher as it is (strata.root).
# p-mtp: STRATA_MTP_PROFILE=1 + STRATA_DRAFT_TIMING=1 (the draft layer's stages, host gaps between draft steps), story
# suite. p-trace: rocprofv3 kernel trace (prof-wrap.sh), storyprof (27k prefix, then a 600-token story on it); rank the
# tail with ktail.py TRACE 6 gdn_step_commit_layers.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=1 VISION=0 STRATA_DECODE_TIMING=1 VRAM_GUARD_MIB=300
cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null
STRATA_MTP_PROFILE=1 STRATA_DRAFT_TIMING=1 "$here/launch-check.sh" p-mtp story
grep -a -E "mtp profile|mtp draft timing" "$here/runs/p-mtp/engine.log" | tail -4
mkdir -p "$here/runs/p-trace/prof"
EXE=$here/prof-wrap.sh REAL_EXE=$here/../build-q4opt/strata.root PROF_DIR=$here/runs/p-trace/prof STORY_MAX=600 \
    "$here/launch-check.sh" p-trace storyprof
python3 "$here/ktail.py" "$(ls "$here"/runs/p-trace/prof/*kernel_trace.csv | head -1)" 6 gdn_step_commit_layers | head -50
