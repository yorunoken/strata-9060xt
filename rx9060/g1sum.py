"""DFlash2 gate batches (94, 95): per arm, the median decode t/s of each suite per round, and the engine's tokens a window, ms a window and
draft ms (STRATA_DECODE_TIMING, requests with >= 50 windows, weighted by windows).
usage: g1sum.py RUNS PREFIX ARM... (run dirs RUNS/PREFIX-ARM1, -ARM2, ... and their .out files)"""
import os, re, statistics as st, sys

R = re.compile(r"^(\w+)\s+(\S+)\s+prompt\s+\d+ @\s+[\d.]+ t/s\s+gen\s+(\d+) @\s+([\d.]+) t/s")
T = re.compile(r"decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window.*? draft ([\d.]+)")
runs, prefix, arms = sys.argv[1], sys.argv[2], sys.argv[3:]
names = lambda a: [n for n in (f"{prefix}-{a}{r}" for r in ("1", "2", "")) if os.path.exists(f"{runs}/{n}.out")]
print("decode t/s, median over requests of >= 200 tokens, per round")
for a in arms:
    for kind in ("think", "patch", "story"):
        row = []
        for n in names(a):
            v = [float(m.group(4)) for l in open(f"{runs}/{n}.out", errors="replace") if (m := R.match(l)) and m.group(1) == kind and int(m.group(3)) >= 200]
            if v: row.append(f"{st.median(v):6.1f}")
        if row: print(f"{a:5} {kind:6} " + " | ".join(row))
for a in arms:
    for n in names(a):
        log = f"{runs}/{n}/engine.log"
        if not os.path.exists(log): continue
        rows = [tuple(map(float, m.groups())) for l in open(log, errors="replace") if (m := T.search(l)) and float(m.group(1)) >= 50]
        if rows:
            w = sum(x[0] for x in rows)
            avg = lambda i: sum(x[0] * x[i] for x in rows) / w
            print(f"{n:12} windows {int(w):6}  avg T {avg(1):4.2f}  tokens/window {avg(2):5.2f}  ms/window {avg(3):6.2f}  draft {avg(4):5.2f}  => {1000 * avg(2) / avg(3):6.1f} t/s")
