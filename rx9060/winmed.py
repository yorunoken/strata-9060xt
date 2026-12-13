"""Per arm: the median (and the spread) over requests of STRATA_DECODE_TIMING's ms/window, tokens/window and GPU-reach
wait, for requests with >= MIN windows (default 100). Robust to a few requests hit by driver pauses. With several arms
named NAME1, NAME2 ... it also prints the median over all rounds per arm name (the last digit, the round, dropped).
usage: winmed.py RUN_DIR... (MIN=N to change the floor; LAST=N / FIRST=N keep only the last / first N such requests)"""
import os, re, statistics as st, sys
from collections import defaultdict

R = re.compile(r"decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window = .*?"
               r"GPU-reach wait ([\d.]+).*? draft ([\d.]+)")
lo = int(os.environ.get("MIN", 100))
per_name = defaultdict(list)
for d in sys.argv[1:]:
    rows = [tuple(map(float, m)) for m in R.findall(open(os.path.join(d, "engine.log"), errors="replace").read())]
    rows = [r for r in rows if r[0] >= lo]
    if os.environ.get("LAST"): rows = rows[-int(os.environ["LAST"]):]
    if os.environ.get("FIRST"): rows = rows[:int(os.environ["FIRST"])]
    name = os.path.basename(d.rstrip("/"))
    if not rows:
        print(f"{name:12} no windows"); continue
    ms = [r[3] for r in rows]
    per_name[re.sub(r"\d$", "", name)] += rows
    q = sorted(ms)
    print(f"{name:12} n {len(rows):2}  ms/win median {st.median(ms):5.2f} (q1 {q[len(q) // 4]:5.2f} q3 {q[3 * len(q) // 4]:5.2f})  "
          f"tok/win {st.median(r[2] for r in rows):.3f}  GPU {st.median(r[4] for r in rows):5.2f}  draft {st.median(r[5] for r in rows):4.2f}  "
          f"t/s {1000 * st.median(r[2] for r in rows) / st.median(ms):5.1f}")
if len(per_name) < len(sys.argv) - 1:
    for n, rows in per_name.items():
        ms = [r[3] for r in rows]
        print(f"ALL {n:8} n {len(rows):2}  ms/win median {st.median(ms):5.2f}  tok/win {st.median(r[2] for r in rows):.3f}  "
              f"GPU {st.median(r[4] for r in rows):5.2f}  draft {st.median(r[5] for r in rows):4.2f}")
