#!/usr/bin/env bash
# Round 94 (2026-12-10), DFlash2 Gate 1 (rx9060/DFLASH2-PORT.md): the RadixArk Qwen4 drafter (strata.df2b = the shape port + block-input
# prompt taps, rx9060.7) against the MTP launcher, same binary. Arms: mtp (DRAFTER unset), d35 / d50 / d20 (DRAFTER=dflash2, --spec 8,
# --draft-conf 0.35 / 0.5 / 0.2), two rounds; suites think (REPS 2, chat with thinking, ~1500 tokens), patch (Codex-style diffs of 4 files),
# storyn (27k prefix read batched, 6 x 400 tokens). d35w (round 1 only): storyn with every prompt read through windows (verifier taps):
# its tokens a window should equal d35's if the batched path's new block-input taps are right.
set -u
here=$(cd "$(dirname "$0")" && pwd)
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
while [ -e "$here/runs/BENCH.lock" ] || pgrep -x cmake > /dev/null || pgrep -x ninja > /dev/null; do sleep 20; done
touch "$here/runs/BENCH.lock"; trap 'rm -f "$here/runs/BENCH.lock"' EXIT
export VISION=1 EXE=$here/../build-q4opt/strata.df2b VRAM_GUARD_MIB=300 STRATA_DECODE_TIMING=1 REPS=2 STORY_N=6 STORY_MAX=400
arm() { local n=$1 s=$2; shift 2; cat "$M/trunk40-GSQ-IQ3_XXS.gguf" > /dev/null; env "$@" "$here/launch-check.sh" "$n" "$s" > "$here/runs/$n.out" 2>&1; }
for r in 1 2; do
    arm g1-mtp$r "think patch storyn"
    arm g1-d35$r "think patch storyn" DRAFTER=dflash2 DF2_CONF=0.35
    arm g1-d50$r "think patch storyn" DRAFTER=dflash2 DF2_CONF=0.5
    arm g1-d20$r "think patch storyn" DRAFTER=dflash2 DF2_CONF=0.2
    [ $r = 1 ] && arm g1-d35w storyn DRAFTER=dflash2 DF2_CONF=0.35 DF2_SHORT_READ=100000
done
python3 - "$here/runs" <<'EOF'
import re, sys, statistics as st, glob, os
R = re.compile(r"^(\w+)\s+(\S+)\s+prompt\s+\d+ @\s+[\d.]+ t/s\s+gen\s+(\d+) @\s+([\d.]+) t/s")
T = re.compile(r"decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window.*? draft ([\d.]+)")
runs = sys.argv[1]
arms = ["mtp", "d35", "d50", "d20", "d35w"]
print("decode t/s, median over requests (round 1 | round 2); tokens a window and ms a window from the engine (all requests >= 50 windows)")
for a in arms:
    for kind in ("think", "patch", "story"):
        row = []
        for r in ("1", "2", ""):
            f = f"{runs}/g1-{a}{r}.out"
            if not os.path.exists(f) or (a == "d35w") != (r == ""): continue
            v = [float(m.group(4)) for l in open(f, errors="replace") if (m := R.match(l)) and m.group(1) == kind and int(m.group(3)) >= 200]
            row.append(f"{st.median(v):6.1f}" if v else "     -")
        if any(x.strip() != "-" for x in row): print(f"{a:5} {kind:6} " + " | ".join(row))
for a in arms:
    for r in ("1", "2", ""):
        d = f"{runs}/g1-{a}{r}"
        if not os.path.exists(f"{d}/engine.log") or (a == "d35w") != (r == ""): continue
        rows = [tuple(map(float, m.groups())) for l in open(f"{d}/engine.log", errors="replace") if (m := T.search(l)) and float(m.group(1)) >= 50]
        if rows:
            w = sum(x[0] for x in rows)
            tok = sum(x[0] * x[2] for x in rows) / w; ms = sum(x[0] * x[3] for x in rows) / w; dr = sum(x[0] * x[4] for x in rows) / w
            print(f"{a}{r:2} windows {int(w):6}  tokens/window {tok:5.2f}  ms/window {ms:6.2f}  draft {dr:5.2f}  => {1000 * tok / ms:6.1f} t/s")
EOF
