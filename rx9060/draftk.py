"""The MTP drafter's kernels per decode window, from a rocprofv3 kernel trace: windows are cut at gdn_step_commit_layers (one a
window, on the verify queue); the drafter's queue is the busiest other one (auto). Prints the median per window of
each kernel's summed time and count, the drafter's busy time and its span (first start to last end).
usage: draftk.py TRACE.csv [LAST_WINDOWS (default 200)]"""
import csv, re, statistics as st, sys
from collections import Counter, defaultdict

rows = sorted((int(x["Start_Timestamp"]), int(x["End_Timestamp"]), x["Kernel_Name"], x["Queue_Id"])
              for x in csv.DictReader(open(sys.argv[1])))
short = lambda k: re.sub(r"\(.*", "", k.replace("(anonymous namespace)::", "").replace("strata::kernels::", ""))[:64]
vq = Counter(r[3] for r in rows if "gdn_step_commit_layers" in r[2]).most_common(1)[0][0]   # the verify queue
commits = [r[0] for r in rows if "gdn_step_commit_layers" in r[2]]
last = int(sys.argv[2]) if len(sys.argv) > 2 else 200
cuts = commits[-last - 1:]
# the drafter's: the busiest other queue during these windows (the prompt read uses other queues)
dq = Counter(r[3] for r in rows if r[0] >= cuts[0] and r[3] != vq and "rocclr" not in r[2]).most_common(1)[0][0]
per = defaultdict(lambda: [[0.0, 0] for _ in range(len(cuts) - 1)])
busy, span, nk = [], [], []
i = 0
d = [r for r in rows if r[3] == dq and r[0] >= cuts[0]]
for w in range(len(cuts) - 1):
    a, b = cuts[w], cuts[w + 1]
    ks = [r for r in d if a <= r[0] < b]
    if not ks:
        continue
    busy.append(sum(e - s for s, e, _, _ in ks) / 1e3)
    span.append((max(e for _, e, _, _ in ks) - min(s for s, _, _, _ in ks)) / 1e3)
    nk.append(len(ks))
    for s, e, k, _ in ks:
        per[short(k)][w][0] += (e - s) / 1e3
        per[short(k)][w][1] += 1
print(f"drafter queue {dq}: {len(busy)} windows; per window median: {st.median(nk)} kernels, busy {st.median(busy):.0f} us, span {st.median(span):.0f} us")
tab = sorted(((st.median(v[0] for v in ws), st.median(v[1] for v in ws), k) for k, ws in per.items()), reverse=True)
for us, n, k in tab[:30]:
    print(f"{us:8.1f} us  x{n:4.0f}  {k}")
