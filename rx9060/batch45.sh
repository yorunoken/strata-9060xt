#!/usr/bin/env bash
# Round 45 (2026-12-07): STRATA_PF_FUSED_IQD=1 (fused int8 experts for GSQ's IQ2/IQ3 down types, 39 of 40 layers; Codex,
# rx9060-iqd-REPORT.md) on build-q4opt/strata.iqd. Stage "par": the parity check (STRATA_PF_UD_PARITY=1) on a 4k cold
# prompt. Stage "ab": off / on A B A B, trunk read into the page cache before each arm, suites cold (new 4k / 16k / 30k)
# and story (25.5k prompt, decode, a ~1.5-2k follow-up chunk). Stage "q": on, smoke + refuse + a 112k needle fill.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
export REPS=1 VISION=0 STRATA_DECODE_TIMING=1 STRATA_PREFILL_TIMING=1 VRAM_GUARD_MIB=300 EXE=$here/../build-q4opt/strata.iqd
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
case "${1:-ab}" in
par) arm iqd-par "cold smoke" COLD=4096 STRATA_PF_FUSED_IQD=1 STRATA_PF_UD_PARITY=1
     grep -a -E "prompt kernels|UD_PARITY" "$here/runs/iqd-par/engine.log" | sort | uniq -c | cut -c1-260 ;;
ab)  for k in 1 2; do
       arm iqd-off$k "cold story" STRATA_PF_FUSED_IQD=0
       arm iqd-on$k "cold story" STRATA_PF_FUSED_IQD=1
     done
     python3 "$here/winsum.py" "$here"/runs/iqd-off1 "$here"/runs/iqd-on1 "$here"/runs/iqd-off2 "$here"/runs/iqd-on2 ;;
q)   arm iqd-q "smoke refuse deep" DEEP=112000 STRATA_PF_FUSED_IQD=1 ;;
esac
