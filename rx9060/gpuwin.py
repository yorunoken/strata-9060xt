"""GPU-side time a decode window from STRATA_DECODE_TIMING lines (judge GPU-only changes by it: t/s is noisy host-side).
Per arm: windows, mean T, GPU-reach wait ms a window, and that wait per window token (T), weighted by windows.
usage: gpuwin.py RUN_DIR..."""
import os, re, sys

R = re.compile(r"decode timing: (\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window = .*?GPU-reach wait ([\d.]+) \+ per-layer host ([\d.]+)")
for d in sys.argv[1:]:
    rows = [tuple(map(float, m)) for m in R.findall(open(os.path.join(d, "engine.log"), errors="replace").read())]
    rows = [r for r in rows if r[0] >= 100]
    w = sum(r[0] for r in rows)
    if not w:
        print(f"{os.path.basename(d):9} no windows"); continue
    avg = lambda i: sum(r[0] * r[i] for r in rows) / w
    print(f"{os.path.basename(d):9} windows {int(w):6}  T {avg(1):.2f}  ms/win {avg(3):5.2f}  GPU {avg(4):5.2f}  host {avg(5):4.2f}  "
          f"GPU/T {sum(r[0] * r[4] for r in rows) / sum(r[0] * r[1] for r in rows):.3f}")
