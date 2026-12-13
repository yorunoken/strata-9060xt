#!/usr/bin/env bash
# Round 49 (2026-12-07): does the draft round still wait behind the GDN commit? Batch 48's stories were swamped by 1.5-7.5 s
# driver pauses (desktop busy), so this reads the mechanism directly: STRATA_MTP_PROFILE + STRATA_DRAFT_TIMING (per 300
# rounds; take the median line) on strata.cmt, base vs STRATA_GDN_COMMIT_BLOCKS=64 / 128, and 64 + STRATA_MTP_NORM256=1.
# Expect the round's "embed+fc_emb" stage (0.435 ms in batch 46) to drop if the commit leaves room.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export REPS=1 VISION=0 STRATA_DECODE_TIMING=1 STRATA_MTP_PROFILE=1 STRATA_DRAFT_TIMING=1 VRAM_GUARD_MIB=300 EXE=$here/../build-q4opt/strata.cmt
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQABL-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
for k in 1 2; do
  arm pm-base$k story
  arm pm-cb64$k story STRATA_GDN_COMMIT_BLOCKS=64
  arm pm-cb128$k story STRATA_GDN_COMMIT_BLOCKS=128
  arm pm-cb64n$k story STRATA_GDN_COMMIT_BLOCKS=64 STRATA_MTP_NORM256=1
done
for k in 1 2; do for a in base cb64 cb128 cb64n; do
  f=$here/runs/pm-$a$k/engine.log
  echo "== pm-$a$k"
  python3 - "$f" <<'PY'
import re, sys, statistics as st
t = open(sys.argv[1], errors="replace").read()
for kind in ("round", "step"):
    lines = re.findall(r"mtp profile \(" + kind + r", ms per graph over \d+\):(.*?)\| total ([\d.]+)", t)
    if not lines: continue
    tot = [float(x[1]) for x in lines]
    first = [float(re.search(r"embed\+fc_emb ([\d.]+)", x[0]).group(1)) for x in lines]
    print(f"  {kind}: n {len(lines)} total median {st.median(tot):.3f}  embed+fc_emb median {st.median(first):.3f}")
w = [float(x) for x in re.findall(r"mtp draft timing: \d+ rounds, [\d.]+ steps/round: wall ([\d.]+)", t)]
if w: print(f"  draft wall median {st.median(w):.3f} ms (n {len(w)})")
PY
done; done
python3 "$here/winsum.py" "$here"/runs/pm-base1 "$here"/runs/pm-cb641 "$here"/runs/pm-cb1281 "$here"/runs/pm-cb64n1 "$here"/runs/pm-base2 "$here"/runs/pm-cb642 "$here"/runs/pm-cb1282 "$here"/runs/pm-cb64n2
