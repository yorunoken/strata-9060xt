"""Per arm: decode windows weighted over requests with >= 100 windows (STRATA_DECODE_TIMING lines): tokens/window,
ms/window, t/s = their ratio, GPU-reach wait, per-layer host, draft. usage: winsum.py RUN_DIR..."""
import os, re, sys

R = re.compile(r"decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window = .*?"
               r"GPU-reach wait ([\d.]+) \+ per-layer host ([\d.]+).*? draft ([\d.]+)")
for d in sys.argv[1:]:
    rows = [tuple(map(float, m)) for m in R.findall(open(os.path.join(d, "engine.log"), errors="replace").read())]
    rows = [r for r in rows if r[0] >= 100]
    w = sum(r[0] for r in rows)
    if not w:
        print(f"{os.path.basename(d):10} no windows"); continue
    avg = lambda i: sum(r[0] * r[i] for r in rows) / w
    print(f"{os.path.basename(d):10} windows {int(w):5}  tok/win {avg(2):.3f}  ms/win {avg(3):5.2f}  t/s {1000 * avg(2) / avg(3):5.1f}  "
          f"GPU {avg(4):5.2f}  host {avg(5):4.2f}  draft {avg(6):4.2f}")
