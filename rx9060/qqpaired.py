#!/usr/bin/env python3
"""Paired perplexity difference of runs against a reference, with a 95% interval. The rows are quant_quality.py's
(`run`, or rx9060/qqcont.py): both runs score the same text, so the per-position difference of the target's
log-probability is paired, and its mean says which run predicts the text better. The interval resamples blocks of
--block consecutive positions (neighbouring positions are not independent).

    qqpaired.py REF.tsv RUN.tsv [RUN.tsv ...] [--block 50] [--draws 4000]
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random


def read(path: str) -> dict:
    rows = open(path).read().splitlines()
    out = {}
    for s in json.load(open(path + ".seg.json"))["segments"]:
        for line in rows[s["first_line"]:s["end_line"]]:
            f = line.split("\t")
            out[(s["name"], int(f[0]))] = (int(f[1]), float(f[2]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--block", type=int, default=50)
    ap.add_argument("--draws", type=int, default=4000)
    a = ap.parse_args()
    ref = read(a.ref)
    print(f"reference: {a.ref}  (PPL ratio = run / reference; < 1: the run predicts the text better)")
    for path in a.runs:
        run = read(path)
        keys = sorted(set(ref) & set(run))
        d = []
        for k in keys:
            if ref[k][0] != run[k][0]:
                raise SystemExit(f"{path} {k}: another target token (not the same text)")
            d.append(ref[k][1] - run[k][1])   # NLL(run) - NLL(ref), nats
        blocks = [d[i:i + a.block] for i in range(0, len(d), a.block)]
        rng = random.Random(0)
        means = []
        for _ in range(a.draws):
            pick = [blocks[rng.randrange(len(blocks))] for _ in blocks]
            means.append(sum(map(sum, pick)) / sum(map(len, pick)))
        means.sort()
        m = sum(d) / len(d)
        lo, hi = means[int(0.025 * a.draws)], means[int(0.975 * a.draws) - 1]
        print(f"{pathlib.Path(path).name[:34]:34s} {len(d):5d} positions  PPL ratio {math.exp(m):.4f}  "
              f"95% {math.exp(lo):.4f}-{math.exp(hi):.4f}  ({100 * (math.exp(m) - 1):+.2f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
