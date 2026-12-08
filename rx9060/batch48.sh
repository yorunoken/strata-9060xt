#!/usr/bin/env bash
# Round 48 (2026-12-07), all arms on build-q4opt/strata.cmt (= strata.iqd + two opt-in switches, Codex,
# rx9060-cmt-REPORT.md; gdn_parity bitwise 112 cases). The draft round waits ~380 us a window behind the GDN state commit
# (batch 46). Arms: base; STRATA_GDN_COMMIT_BLOCKS=32 and =64 (the commit as a persistent grid, bitwise); =64 with
# STRATA_MTP_NORM256=1 (drafter norms at 256 threads, drafts only); and two ROCm runtime switches that may shorten the
# ~2.3 us gap between dependent kernels: ROC_SYSTEM_SCOPE_SIGNAL=0, ROC_USE_FGS_KERNARG=0. Stories at 25-28k, two
# rounds, trunk read into the page cache before each arm. Holds runs/BENCH.lock while it runs.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export REPS=1 VISION=0 STRATA_DECODE_TIMING=1 STRATA_PREFILL_TIMING=1 VRAM_GUARD_MIB=300 EXE=$here/../build-q4opt/strata.cmt
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
for k in 1 2; do
  arm cmb$k story
  arm cb32$k story STRATA_GDN_COMMIT_BLOCKS=32
  arm cb64$k story STRATA_GDN_COMMIT_BLOCKS=64
  arm cb64n$k story STRATA_GDN_COMMIT_BLOCKS=64 STRATA_MTP_NORM256=1
  arm rocss$k story ROC_SYSTEM_SCOPE_SIGNAL=0
  arm rocfgs$k story ROC_USE_FGS_KERNARG=0
done
r=(); for k in 1 2; do for a in cmb cb32 cb64 cb64n rocss rocfgs; do r+=("$here/runs/$a$k"); done; done
python3 "$here/winsum.py" "${r[@]}"
