"""Kernel time per decode window from a rocprofv3 trace: kernels in the last TAIL seconds, per window = WINDOWS (counted by
the most frequent once-per-window kernel if given as a name substring). usage: ktail.py TRACE.csv TAIL [KEY]"""
import csv, re, sys
from collections import defaultdict
rows = []
for x in csv.DictReader(open(sys.argv[1])):
    rows.append((int(x["Start_Timestamp"]), int(x["End_Timestamp"]), x["Kernel_Name"], int(x["VGPR_Count"] or 0),
                 int(x.get("Grid_Size") or x.get("Grid_Size_X") or 0), int(x.get("Workgroup_Size") or x.get("Workgroup_Size_X") or 0)))
rows.sort()
t_end = max(e for _, e, *_ in rows)
w = [r for r in rows if r[0] >= t_end - float(sys.argv[2]) * 1e9]
agg = defaultdict(lambda: [0, 0, 0, 0, 0])
busy = sum(e - s for s, e, *_ in w)
for s, e, n, vg, gs, ws in w:
    short = re.sub(r"\(.*", "", n.replace("(anonymous namespace)::", ""))[:100]
    a = agg[short]; a[0] += e - s; a[1] += 1; a[2] = vg; a[3] = gs; a[4] = ws
key = sys.argv[3] if len(sys.argv) > 3 else None
win = max((c for n, (t, c, *_) in agg.items() if key and key in n), default=None) or 1
span = (w[-1][1] - w[0][0]) / 1e6
print(f"{len(w)} kernels in {span:.0f} ms, busy {busy/1e6:.0f} ms ({100*busy/1e6/span:.0f}%), windows {win} -> {span/win:.2f} ms/window, busy {busy/1e6/win:.2f}, {len(w)/win:.0f} kernels/window")
for n, (t, c, vg, gs, ws) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:40]:
    print(f"{t/1e6/win:6.3f} ms/win {100*t/busy:5.1f}% {c/win:6.1f}/win {t/c/1e3:7.1f} us  vgpr {vg:3d} grid {gs:7d} wg {ws:4d}  {n}")
