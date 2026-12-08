"""Kernel sequence of one decode window from a rocprofv3 trace: the window between the Nth-from-last and the next
gdn_step_commit_layers_kernel. usage: kseq.py TRACE.csv [N] [FIRST] [COUNT]"""
import csv, re, sys
rows = []
for x in csv.DictReader(open(sys.argv[1])):
    rows.append((int(x["Start_Timestamp"]), int(x["End_Timestamp"]), x["Kernel_Name"], x["Queue_Id"], x["Stream_Id"]))
rows.sort()
commits = [i for i, r in enumerate(rows) if "gdn_step_commit_layers" in r[2]]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
a, b = commits[-n - 1], commits[-n]
w = rows[a:b + 1]
t0 = w[0][0]
first = int(sys.argv[3]) if len(sys.argv) > 3 else 0
cnt = int(sys.argv[4]) if len(sys.argv) > 4 else 120
print(f"window: {len(w)} kernels, {(w[-1][1]-t0)/1e3:.0f} us")
prev_end = t0
for s, e, k, q, st in w[first:first + cnt]:
    short = re.sub(r"\(.*", "", k.replace("(anonymous namespace)::", "").replace("strata::kernels::", ""))[:70]
    print(f"{(s-t0)/1e3:8.1f} +{(e-s)/1e3:6.1f} gap {(s-prev_end)/1e3:6.1f}  q{q} s{st}  {short}")
    prev_end = max(prev_end, e)
