#!/usr/bin/env bash
# Round 50 (2026-12-07): STRATA_MLP_FUSE on build-q4opt/strata.mlp (Codex, rx9060-mlp-REPORT.md; verify_fuse_parity --mlp:
# 452 bitwise cases, 64 graph replays a window size). 1: router + shared gate/up in one launch, the shared down (with its
# own swiglu + q8_1) in the routed down's launch; 3: also the route publish by the router's last block. Expected 7 -> 4
# / 3 launches a layer before the combine. Stories at 25-28k, A B C A B C, then a short trace of =3 for the kernel count.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export REPS=1 VISION=0 STRATA_DECODE_TIMING=1 STRATA_PREFILL_TIMING=1 VRAM_GUARD_MIB=300 EXE=$here/../build-q4opt/strata.mlp
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
for k in 1 2; do
  arm mf0$k story STRATA_MLP_FUSE=0
  arm mf1$k story STRATA_MLP_FUSE=1
  arm mf3$k story STRATA_MLP_FUSE=3
done
python3 "$here/winsum.py" "$here"/runs/mf01 "$here"/runs/mf11 "$here"/runs/mf31 "$here"/runs/mf02 "$here"/runs/mf12 "$here"/runs/mf32
for d in mf01 mf11 mf31 mf02 mf12 mf32; do
  grep -a 'decode timing:' "$here/runs/$d/engine.log" | awk '$4+0>=1000' | head -1 | grep -o "[0-9.]* tokens/window, [0-9.]* ms/window\|GPU-reach wait [0-9.]*\|draft [0-9.]*" | tr '\n' ' ' | sed "s/^/$d main request: /"; echo
done
mkdir -p "$here/runs/mf3-trace/prof"
cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null
STRATA_MLP_FUSE=3 EXE=$here/prof-wrap.sh REAL_EXE=$here/../build-q4opt/strata.mlp PROF_DIR=$here/runs/mf3-trace/prof STORY_MAX=400 \
    "$here/launch-check.sh" mf3-trace storyprof
python3 "$here/ktail.py" "$(ls "$here"/runs/mf3-trace/prof/*kernel_trace.csv | head -1)" 4 gdn_step_commit_layers | head -25
