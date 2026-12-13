#!/usr/bin/env bash
# Round 91 (2026-12-10), DFlash2 Gate 0 (rx9060/DFLASH2-PORT.md): what a verify window of T tokens costs on this card, measured with the
# MTP forced to full windows (--spec-min-p 0, lookup chain off): --spec 3 / 5 / 8 on stories at 27k (storyn, 6 x 400 tokens, thinking
# on) and whole-file code edits (edit). STRATA_DECODE_TIMING gives avg T, ms/window and the draft's ms; the verify cost is
# ms/window - draft. DFlash2 replaces the draft part (~1.4 ms estimated) and needs acceptance length > W(T) / W(today) x 2.09.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
while [ -e "$here/runs/BENCH.lock" ] || pgrep -x cmake > /dev/null || pgrep -x ninja > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=1 EXE=$here/../build-q4opt/strata.pwin VRAM_GUARD_MIB=300 STRATA_DECODE_TIMING=1 LOOKUP_CHAIN= STORY_N=6 STORY_MAX=400 REPS=1
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQ-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s"; }
for t in 3 5 8; do arm g0-s$t "storyn edit" "EXTRA=--spec $t --spec-min-p 0"; done
python3 - "$here/runs" <<'EOF'
import re, sys, statistics as st
R = re.compile(r"decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window = .*?draft ([\d.]+)")
print("arm      kind   n  avg T  tok/win  ms/win  draft  verify(ms/win-draft)")
for t in (3, 5, 8):
    log = open(f"{sys.argv[1]}/g0-s{t}/engine.log", errors="replace").read().split("\n")
    rows = [tuple(map(float, m.groups())) for l in log if (m := R.search(l)) and float(m.group(1)) >= 50]
    # storyn: the prefix request has few windows; its 6 stories come first, then edit's 4 files
    for kind, sel in (("story", rows[:6]), ("edit", rows[6:])):
        if not sel: continue
        med = lambda i: st.median(r[i] for r in sel)
        print(f"g0-s{t:<4} {kind:6} {len(sel):2}  {med(1):5.2f}  {med(2):7.2f}  {med(3):6.2f}  {med(4):5.2f}  {med(3) - med(4):6.2f}")
EOF
