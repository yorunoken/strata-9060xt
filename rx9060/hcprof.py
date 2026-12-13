#!/usr/bin/env python3
# rocprofv3 csv (stdin) -> median duration of every kernel instantiation whose name holds argv[1] (default gr_)
import csv, re, sys, statistics as s
by = {}
for r in csv.reader(sys.stdin):
    if len(r) > 10 and r[0] == "KERNEL_DISPATCH" and (sys.argv[1] if len(sys.argv) > 1 else "gr_") in r[7]:
        name = re.sub(r"\(.*", "", r[7].replace("(anonymous namespace)::", "").replace("strata::kernels::", "").replace("void ", ""))
        by.setdefault(name, []).append((int(r[10]) - int(r[9])) / 1000)
for name, us in sorted(by.items(), key=lambda kv: (re.findall(r"<(\d+)", kv[0]) or ["0"])[0] + kv[0]):
    q = s.quantiles(us, n=4) if len(us) > 1 else [us[0]] * 3
    print(f"{name:44s} n {len(us):4d} median {s.median(us):6.2f} us  p25 {q[0]:6.2f} p75 {q[2]:6.2f}")
