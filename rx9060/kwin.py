"""Decode windows in rocprofv3 kernel traces: the time from one gdn_step_commit_layers_kernel to the next (one verify
window), median and quartiles over the last TAIL windows, plus the kernels a window and their summed busy time. The
median ignores the windows a driver pause stretched, which the engine's per-request averages cannot. The tracer adds
~1 us a dependent kernel, so compare arms traced the same way only.
usage: kwin.py [--tail N] RUN_DIR_OR_CSV..."""
import csv, glob, os, statistics as st, sys

args = sys.argv[1:]
tail = 400
if args[:1] == ["--tail"]:
    tail, args = int(args[1]), args[2:]
for a in args:
    f = a if a.endswith(".csv") else (glob.glob(os.path.join(a, "prof", "*kernel_trace.csv")) or [""])[0]
    if not f:
        print(f"{a}: no trace"); continue
    rows = sorted((int(r["Start_Timestamp"]), int(r["End_Timestamp"])) + (r["Kernel_Name"],) for r in csv.DictReader(open(f)))
    commits = [i for i, r in enumerate(rows) if "gdn_step_commit_layers" in r[2]]
    wins = []
    for a_i, b_i in list(zip(commits, commits[1:]))[-tail:]:
        w = rows[a_i + 1:b_i + 1]
        busy = sum(e - s for s, e, _ in w)
        wins.append(((rows[b_i][1] - rows[a_i][1]) / 1e3, len(w), busy / 1e3))
    if not wins:
        print(f"{os.path.basename(a)}: no windows"); continue
    ms = sorted(x[0] for x in wins)
    q = lambda p: ms[min(len(ms) - 1, int(p * len(ms)))]
    print(f"{os.path.basename(os.path.normpath(a)):12} windows {len(wins):4}  median {st.median(ms):6.0f} us  "
          f"p25 {q(.25):6.0f}  p75 {q(.75):6.0f}  kernels {st.median(x[1] for x in wins):5.0f}  "
          f"busy {st.median(x[2] for x in wins):6.0f} us")
