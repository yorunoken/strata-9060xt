"""Decode summary of arms: mean decode t/s per prompt kind (excluding warmup/smoke), tokens/window, ms/window.
usage: summ.py RUN_DIR..."""
import json, re, sys, os
from collections import defaultdict
for d in sys.argv[1:]:
    rq = [json.loads(l) for l in open(os.path.join(d, "requests.jsonl"))] if os.path.exists(os.path.join(d, "requests.jsonl")) else []
    by = defaultdict(list)
    for r in rq:
        if r["suite"] in ("decode", "think") and "#" in r["name"] and "decode_tps" in r:
            by[r["name"].split("#")[0]].append(r["decode_tps"])
    log = open(os.path.join(d, "engine.log"), errors="replace").read() if os.path.exists(os.path.join(d, "engine.log")) else ""
    w = re.findall(r"decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window = .*?verify ([\d.]+) \(GPU-reach wait ([\d.]+) \+ per-layer host ([\d.]+).*?draft ([\d.]+) \+ adapt join ([\d.]+)", log)
    w = [tuple(map(float, x)) for x in w if int(x[0]) >= 100]
    def avg(i): return sum(x[i] * x[0] for x in w) / max(1, sum(x[0] for x in w))
    kinds = " ".join(f"{k} {sum(v)/len(v):5.1f}" for k, v in sorted(by.items()))
    allv = [x for v in by.values() for x in v]
    mean = sum(allv) / len(allv) if allv else 0
    hr = [float(x) for x in re.findall(r"hit rate: ([\d.]+)%", log)][-6:]
    acc = [tuple(map(int, r["drafts"].split("/"))) for r in rq if r["suite"] in ("decode", "think") and "#" in r["name"] and "drafts" in r]
    accs = f"acc {100 * sum(a for a, _ in acc) / max(1, sum(o for _, o in acc)):.0f}%" if acc else ""
    hrs = f"hit {sum(hr) / len(hr):.1f}%" if hr else ""
    trip = " TRIP" if os.path.exists(os.path.join(d, "TRIP")) else ""
    print(f"{os.path.basename(d):28} mean {mean:5.1f}  {kinds}  | T {avg(1):.2f} tok/win {avg(2):.2f} ms/win {avg(3):5.2f} gpu {avg(5):5.2f} host {avg(6):4.2f} draft {avg(7):4.2f} adapt {avg(8):4.2f} {hrs} {accs}{trip}")
