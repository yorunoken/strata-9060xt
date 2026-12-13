#!/usr/bin/env python3
"""Acceptance by draft depth of one or more runs (STRATA_SPEC_DEPTH=1): depth.py RUN_DIR..."""
import re, sys
for d in sys.argv[1:]:
    t = [[0, 0] for _ in range(8)]
    for l in open(d + "/engine.log", errors="replace"):
        if "spec depth: accepted/tested" in l:
            for i, (a, n) in enumerate(re.findall(r"(\d+)/(\d+)", l.split("tested", 1)[1])):
                t[i][0] += int(a); t[i][1] += int(n)
    print(f"{d.rstrip('/').split('/')[-1]:14}", "  ".join(f"d{i+1} {a/n:.3f} ({n})" for i, (a, n) in enumerate(t) if n))
