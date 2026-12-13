"""Per-kernel GPU time of the last request in a rocprofv3 kernel trace (the window after the last idle gap > GAP s).
usage: kprof.py TRACE.csv [TOKENS] [GAP]"""
import csv, re, sys
from collections import defaultdict
rows = []
with open(sys.argv[1]) as f:
    r = csv.DictReader(f)
    for x in r:
        rows.append((int(x["Start_Timestamp"]), int(x["End_Timestamp"]), x["Kernel_Name"], int(x["Scratch_Size"] or 0), int(x["VGPR_Count"] or 0)))
rows.sort()
gap = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
start = 0
for i in range(1, len(rows)):
    if rows[i][0] - rows[i - 1][1] > gap * 1e9:
        start = i
w = rows[start:]
t0, t1 = w[0][0], max(e for _, e, *_ in w)
tok = int(sys.argv[2]) if len(sys.argv) > 2 else 1
agg = defaultdict(lambda: [0, 0, 0, 0])
busy = 0
for s, e, n, scr, vg in w:
    short = re.sub(r"\(.*", "", n.replace("(anonymous namespace)::", ""))[:110]
    a = agg[short]; a[0] += e - s; a[1] += 1; a[2] = max(a[2], scr); a[3] = vg
    busy += e - s
print(f"window {(t1 - t0) / 1e9:.2f} s, {len(w)} kernels, GPU busy {busy / 1e9:.2f} s ({100 * busy / (t1 - t0):.0f}%), per token {busy / 1e6 / tok:.2f} ms busy, {(t1 - t0) / 1e6 / tok:.2f} ms wall")
for n, (t, c, scr, vg) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:30]:
    print(f"{t / 1e6 / tok:7.3f} ms/tok {100 * t / busy:5.1f}%  {c / tok:6.1f}/tok  vgpr {vg:3d} scr {scr:5d}  {n}")
