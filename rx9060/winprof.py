"""Where a decode window's wall time goes, from a rocprofv3 kernel trace: every microsecond between two commits is given to one
kernel, as its own run time past all earlier kernels, or as the idle gap before it. Means over the last TAIL windows without the
slowest 10% (driver pauses). The tracer adds ~1 us a launch. usage: winprof.py [--tail N] [--top N] TRACE_DIR_OR_CSV..."""
import csv, glob, os, re, sys, collections
args = sys.argv[1:]; tail = 300; top = 45
while args and args[0] in ("--tail", "--top"):
    if args[0] == "--tail": tail = int(args[1])
    else: top = int(args[1])
    args = args[2:]
def nm(k): return re.sub(r"\(.*", "", re.sub(r"\(anonymous namespace\)::|strata::kernels::|^void |\(bool\)|\(int\)", "", k))[:78]
for a in args:
    f = a if a.endswith(".csv") else (glob.glob(os.path.join(a, "prof", "*kernel_trace.csv")) or [""])[0]
    rows = sorted((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"]) for r in csv.DictReader(open(f)))
    c = [i for i, r in enumerate(rows) if "gdn_step_commit_layers" in r[2]]
    wins = []
    for i, j in list(zip(c, c[1:]))[-tail:]:
        run = collections.Counter(); gap = collections.Counter(); cnt = collections.Counter(); end = rows[i][1]
        for s, e, k in rows[i + 1:j + 1]:
            n = nm(k); cnt[n] += 1
            if s > end: gap[n] += s - end; end = s
            if e > end: run[n] += e - end; end = e
        wins.append((rows[j][1] - rows[i][1], run, gap, cnt))
    wins.sort(key=lambda w: w[0]); wins = wins[:max(1, len(wins) * 9 // 10)]; n = len(wins)
    R = collections.Counter(); G = collections.Counter(); C = collections.Counter()
    for _, r, g, k in wins: R.update(r); G.update(g); C.update(k)
    tot = sum(w[0] for w in wins) / n / 1e3
    print(f"== {a}: {n} windows, {tot:.0f} us a window, {sum(C.values())/n:.0f} kernels, run {sum(R.values())/n/1e3:.0f}, idle {sum(G.values())/n/1e3:.0f}")
    print("   run us  gap us  launches  us/launch  kernel")
    for k, _ in sorted(((k, R[k] + G[k]) for k in C), key=lambda x: -x[1])[:top]:
        print(f"{R[k]/n/1e3:9.1f} {G[k]/n/1e3:7.1f} {C[k]/n:9.1f} {R[k]/C[k]/1e3:10.1f}  {k}")
