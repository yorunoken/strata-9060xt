#!/usr/bin/env bash
# Round 95 (2026-12-10, user: "can't we request less drafts from dflash2?"): DFlash2 with fewer drafts a window. --spec 4 / 5
# (3 / 4 drafts at most) at --draft-conf 0.35, against the MTP launcher, two rounds; think + patch + storyn as batch 94.
# The draft round costs the same at any cap (the 8-row block is one pass, bound by its weight reads); only verify time shrinks.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
while [ -e "$here/runs/BENCH.lock" ] || pgrep -x cmake > /dev/null || pgrep -x ninja > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=1 EXE=$here/../build-q4opt/strata.df2b VRAM_GUARD_MIB=300 STRATA_DECODE_TIMING=1 REPS=2 STORY_N=6 STORY_MAX=400
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQ-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s" > "$here/runs/$n.out" 2>&1; }
for r in 1 2; do
    arm g2-mtp$r "think patch storyn"
    arm g2-s4$r "think patch storyn" DRAFTER=dflash2 DF2_CONF=0.35 DF2_SPEC=4
    arm g2-s5$r "think patch storyn" DRAFTER=dflash2 DF2_CONF=0.35 DF2_SPEC=5
done
python3 "$here/g1sum.py" "$here/runs" g2 mtp s4 s5
