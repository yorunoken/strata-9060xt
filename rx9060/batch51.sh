#!/usr/bin/env bash
# Round 51 (2026-12-07): STRATA_MLP_FUSE never engaged in batch 50 (no mlp_* kernels in the trace): its shared-expert path
# requires STRATA_TSUM=0, and TSUM is a gfx12 default. What is the fusion worth when it engages? strata.mlp, arms: default;
# STRATA_TSUM=0; STRATA_TSUM=0 STRATA_MLP_FUSE=3. Stories at 25-28k, A B C A B C, then a short trace of the third arm.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export REPS=1 VISION=0 STRATA_DECODE_TIMING=1 VRAM_GUARD_MIB=300 EXE=$here/../build-q4opt/strata.mlp
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
for k in 1 2; do
  arm ts-def$k story
  arm ts-off$k story STRATA_TSUM=0
  arm ts-mf$k story STRATA_TSUM=0 STRATA_MLP_FUSE=3
done
python3 "$here/winsum.py" "$here"/runs/ts-def1 "$here"/runs/ts-off1 "$here"/runs/ts-mf1 "$here"/runs/ts-def2 "$here"/runs/ts-off2 "$here"/runs/ts-mf2
for d in ts-def1 ts-off1 ts-mf1 ts-def2 ts-off2 ts-mf2; do
  grep -a 'decode timing:' "$here/runs/$d/engine.log" | awk '$4+0>=1000' | head -1 | grep -o "[0-9.]* tokens/window, [0-9.]* ms/window\|GPU-reach wait [0-9.]*\|draft [0-9.]*" | tr '\n' ' ' | sed "s/^/$d main: /"; echo
done
mkdir -p "$here/runs/ts-mf-trace/prof"; cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null
STRATA_TSUM=0 STRATA_MLP_FUSE=3 EXE=$here/prof-wrap.sh REAL_EXE=$here/../build-q4opt/strata.mlp PROF_DIR=$here/runs/ts-mf-trace/prof STORY_MAX=400 \
    "$here/launch-check.sh" ts-mf-trace storyprof
f=$(ls "$here"/runs/ts-mf-trace/prof/*kernel_trace.csv | head -1)
grep -o '"[^"]*mlp[^"]*"' "$f" | sort | uniq -c | head -5
python3 "$here/ktail.py" "$f" 4 gdn_step_commit_layers | head -3
