#!/usr/bin/env bash
# Round 42 (2026-12-07): coupled draft sampling on the launcher as it is. STRATA_SPEC_COUPLED=1 makes the MTP layer
# SAMPLE its draft with the target's own chain and the same Philox uniform the verify row will draw, instead of
# proposing its argmax; STRATA_SPEC_GUMBEL=1 makes both sides a Gumbel-max pick keyed by token id. Verification stays
# exact-match against the target's own sample, so the text is a function of the seed alone (coupled_draft.hpp): only
# the accepted drafts a window can move. Story suite (temperature 1.0, thinking on) at 25-28k, A B C A B C, trunk read
# into the page cache before each arm. Judge by tokens a window and ms a window (winsum.py).
cd "$(dirname "$0")"
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=1 VISION=0 STRATA_DECODE_TIMING=1 VRAM_GUARD_MIB=300
arm() { local n=$1; shift; cat $M/trunk40-GSQABL-IQ3_XXS.gguf > /dev/null; env "$@" ./launch-check.sh "$n" story; }
for k in 1 2; do
  arm cp-base$k STRATA_SPEC_COUPLED=0
  arm cp-coup$k STRATA_SPEC_COUPLED=1
  arm cp-gumb$k STRATA_SPEC_COUPLED=1 STRATA_SPEC_GUMBEL=1
done
python3 winsum.py runs/cp-base1 runs/cp-coup1 runs/cp-gumb1 runs/cp-base2 runs/cp-coup2 runs/cp-gumb2
