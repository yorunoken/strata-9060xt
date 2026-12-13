#!/usr/bin/env bash
# The GPU checks that piled up while the card was in use (2026-12-12 night), cheapest first.  Run detached once runs/GPU-HOLD is
# gone: setsid nohup rx9060/gpuchecks.sh > rx9060/runs/gpuchecks.log 2>&1 &   usage: gpuchecks.sh [micro|columns|ab|overlap|short|prompt|keep ...]
set -u
here=$(cd "$(dirname "$0")" && pwd); F=$(cd "$here/../../strata-rx9060-fast" && pwd); B=$F/build-q4opt/bench
EXE=${EXE:-$F/build-q4opt/strata.r28}; g() { echo "--- $(date +%T) $*"; "$here/gpu.sh" -t 280 "$@" || echo "exit $?"; }
micro() {
  cd "$B" || exit 1
  g ./cohbench cohk.co
  STRATA_SAMPLER_RANK=1 g "$F/build-q4opt/sampler_parity" --selftest | tail -15
  STRATA_SAMPLER_RANK=0 g "$F/build-q4opt/sampler_parity" --selftest | tail -15
  g ./flatbench --check
  g ./prebench; g ./prebench 5 450; g ./prebench 3 900
  for x in "" "5 450"; do g env LD_PRELOAD=$B/aqlhook.so AQLH_NOBAR=side_prefetch,side_load ./prebench $x; done   # prefetches beside the kernel before them
  g ./headbench "$F/build-q4opt/head-swift.q6k"
  g ./expbench
  g ./pfbench
}
columns() {   # real head columns from sampled chats, every screened pick compared with the whole head
  "$here/ab.sh" g1 "screen|storyn codeq|EXE=$EXE STORY_N=2 STORY_CTX=27000 STRATA_SPEC_PROB=1 STRATA_SPEC_PROB_GATE=top STRATA_MMVQ_FLAT=1 STRATA_HEAD_SCREEN=3 STRATA_HEAD_SCREEN_CHECK=1 STRATA_HEAD_SCREEN_DUMP=$F/build-q4opt/columns.f32"
  grep -h 'head screen' "$here/runs/g1-screen/engine.log" | tail -4
  g "$B/headbench" "$F/build-q4opt/head-swift.q6k" "$F/build-q4opt/columns.f32"
}
ab() {
  local b="EXE=$EXE STORY_N=4 STORY_CTX=27000 STRATA_SPEC_DEPTH=1 STRATA_SPEC_PROB=1 STRATA_SPEC_PROB_GATE=top" f="STRATA_MMVQ_FLAT=1" s="storyn codeq"
  "$here/ab.sh" g2 "base|$s|$b" "flat|$s|$b $f" "exp|$s|$b $f STRATA_EXPERTS_FLAT=1" "rank|$s|$b $f STRATA_EXPERTS_FLAT=1 STRATA_SAMPLER_RANK=1" \
    "ple|$s|$b $f STRATA_EXPERTS_FLAT=1 STRATA_SAMPLER_RANK=1 STRATA_DF_PLE=1" \
    "head3|$s|$b $f STRATA_EXPERTS_FLAT=1 STRATA_SAMPLER_RANK=1 STRATA_DF_PLE=1 STRATA_HEAD_SCREEN=3" \
    "head2|$s|$b $f STRATA_EXPERTS_FLAT=1 STRATA_SAMPLER_RANK=1 STRATA_DF_PLE=1 STRATA_HEAD_SCREEN=2" "base2|$s|$b"
}
overlap() {   # launches that do not wait for the one before them (packet hook); experts: the gate/up beside the shared expert's down
  local f="STORY_N=4 STORY_CTX=27000 STRATA_SPEC_DEPTH=1 STRATA_SPEC_PROB=1 STRATA_SPEC_PROB_GATE=top STRATA_MMVQ_FLAT=1 STRATA_EXPERTS_FLAT=1 STRATA_SAMPLER_RANK=1" s="storyn codeq"
  local h="EXE=$B/hook-wrap.sh REAL_EXE=$EXE"
  "$here/ab.sh" g3 "plain|$s|$h $f" "side15|$s|$h $f STRATA_SIDE_PF=15 AQLH_NOBAR=side_prefetch" "exp|$s|$h $f AQLH_NOBAR=7gate_upI" \
    "both|$s|$h $f STRATA_SIDE_PF=15 AQLH_NOBAR=side_prefetch,7gate_upI" "side4|$s|$h $f STRATA_SIDE_PF=4 AQLH_NOBAR=side_prefetch" "io64|$s|$h $f STRATA_IO_THREADS=64" "plain2|$s|$h $f"
}
short() {   # tool results on a long chat: what moves experts to the card, then the refill ring, the GPU alone, experts streamed ahead
  ( cd "$B" && g ./h2dbench "$HOME/Documents/Strata/models/qwen4-35b-a3b/trunk40-SWIFT-IQ3_XXS.gguf" )
  local t="EXE=$EXE TURNS_TAG=g4 TURNS_CTX=60000 REPS=2 STRATA_TRACE=1 STRATA_PREFILL_TIMING=1" r="STRATA_REFILL_RING=1"
  "$here/ab.sh" g4 "check|turns|$t REPS=1 $r STRATA_KV_STAGE_FIT=1 STRATA_REFILL_CHECK=1" "base|turns|$t" "ring|turns|$t $r" "fit|turns|$t $r STRATA_KV_STAGE_FIT=1" "gpu|turns|$t $r STRATA_PREFILL_CPU_SHARE=0" \
    "ahead|turns|$t $r STRATA_PREFILL_CPU_SHARE=0 STRATA_PREFILL_STREAM_MIN=65" "base2|turns|$t"
  grep -h 'refill check\|refilled\|lent ' "$here"/runs/g4-{check,base,ring,fit}/engine.log | sort | uniq -c | tail -20
}
prompt() {   # long prompts: Codex's three kernels, then the three switches that were never tried here, one at a time
  local p="EXE=$EXE STRATA_PREFILL_TIMING=1" k="STRATA_PF_PA_PACK=1 STRATA_PF_W11_FLAT=1 STRATA_PF_SCORE16=1"
  "$here/ab.sh" g6 "base|cold43|$p" "pack|cold43|$p STRATA_PF_PA_PACK=1" "w11|cold43|$p STRATA_PF_W11_FLAT=1" "score|cold43|$p STRATA_PF_SCORE16=1" "all3|cold43|$p $k" "hcreg|cold43|$p $k STRATA_PF_HC_REGION=1" \
    "emb|cold43|$p $k STRATA_EMB_REUSE_ACCOUNT=1" "fit|cold43|$p $k STRATA_KV_STAGE_FIT=1" "io64|cold43|$p $k STRATA_IO_THREADS=64" "base2|cold43|$p"
}
keep() {   # experts outside VRAM kept in the page cache; the pages of the model file dropped by the 100k prompt itself
  local k="EXE=$EXE STORY_N=4 STORY_CTX=105000"
  "$here/ab.sh" g5 "base|storyn codeq|$k" "keep|storyn codeq|$k STRATA_HOST_KEEP=1" "base2|storyn codeq|$k" "keep2|storyn codeq|$k STRATA_HOST_KEEP=1"
  grep -h 'host-only experts' "$here"/runs/g5-keep*/engine.log | tail -12
}
[ $# -gt 0 ] || set -- micro columns ab overlap short prompt keep
for x in "$@"; do "$x"; done
