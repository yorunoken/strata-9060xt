#!/usr/bin/env python3
"""Per-request decode speed vs driver pauses and SSD reads, from the launcher's engine.log.

usage: disturb.py ENGINE_LOG FROM TO [PAUSE_MS] [READ_MB]
FROM/TO are 'YYYY-MM-DD HH:MM:SS' bounds on engine start time (a start's requests belong to it).
"""
import re, sys, statistics as st

log, t0, t1 = sys.argv[1], sys.argv[2], sys.argv[3]
PAUSE = float(sys.argv[4]) if len(sys.argv) > 4 else 150
READ = float(sys.argv[5]) if len(sys.argv) > 5 else 300

start_re = re.compile(r"^\[strata\] (\S+ \S+) engine started: (\S+).*?--pack (\S+)")
req_re = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms.*?, (\d+) generated in (\d+) ms \(([\d.]+) tok/s\)(?:, drafts accepted (\d+) of (\d+))?")
pause_re = re.compile(r"paused the GPU for (\d+) ms during this request")
read_re = re.compile(r"the OS read ([\d.]+) MB from storage")

reqs, cur, seg = [], None, None
for line in open(log, errors="replace"):
    m = start_re.search(line)
    if m:
        seg = (m.group(1), m.group(2).rsplit("/", 1)[-1], m.group(3).rsplit("/", 1)[-1])
        cur = None
        continue
    m = req_re.search(line)
    if m:
        p, r, rd, pms, g, gms, tps, a, b = m.groups()
        cur = dict(seg=seg, prompt=int(p), gen=int(g), gms=int(gms), tps=float(tps),
                   acc=(int(a) / int(b)) if b and int(b) else None, pause=0.0, read=0.0)
        reqs.append(cur)
        continue
    if cur is None:
        continue
    m = pause_re.search(line)
    if m:
        cur["pause"] += float(m.group(1))
    m = read_re.search(line)
    if m:
        cur["read"] += float(m.group(1))

sel = [q for q in reqs if q["seg"] and t0 <= q["seg"][0] <= t1 and q["gen"] >= 200]
print(f"starts {t0} .. {t1}: {len(sel)} requests with 200+ generated tokens "
      f"(undisturbed = pause < {PAUSE:g} ms and SSD read < {READ:g} MB)")
for k in sorted({q["seg"][1:] for q in sel}):
    print("  binary/pack:", k, sum(1 for q in sel if q["seg"][1:] == k))

def kind(q):
    p, s = q["pause"] >= PAUSE, q["read"] >= READ
    return "both" if p and s else "pause" if p else "ssd" if s else "clean"

counts = {k: sum(1 for q in sel if kind(q) == k) for k in ("clean", "pause", "ssd", "both")}
n = len(sel) or 1
print("  clean %d, pause only %d, SSD only %d, both %d -> disturbed %.0f%%" % (
    counts["clean"], counts["pause"], counts["ssd"], counts["both"], 100 * (n - counts["clean"]) / n))

bands = [(0, 40e3), (40e3, 60e3), (60e3, 100e3), (100e3, 150e3), (150e3, 200e3), (200e3, 260e3), (260e3, 600e3)]
print("  depth band      n  clean-med  dist-med  (clean n / dist n)")
extra = 0.0
total = sum(q["gms"] for q in sel) / 1000
for lo, hi in bands:
    b = [q for q in sel if lo <= q["prompt"] < hi]
    c = [q["tps"] for q in b if kind(q) == "clean"]
    d = [q for q in b if kind(q) != "clean"]
    if not b:
        continue
    cm = st.median(c) if c else None
    dm = st.median([q["tps"] for q in d]) if d else None
    if cm:
        for q in d:  # time lost vs running at the clean median of the band
            extra += q["gms"] / 1000 - q["gen"] / cm
    print(f"  {int(lo/1e3):>3}-{int(hi/1e3):<3}k  {len(b):>5}  {cm if cm else float('nan'):>9.1f}  "
          f"{dm if dm else float('nan'):>8.1f}  ({len(c)} / {len(d)})")
print(f"  decode time {total:.0f} s; disturbed requests added ~{extra:.0f} s ({100*extra/total if total else 0:.1f}%) vs the clean band medians")
pauses = sorted(q["pause"] for q in sel if q["pause"] > 0)
reads = sorted(q["read"] for q in sel)
if pauses:
    print(f"  pauses during requests: {len(pauses)} requests, median {st.median(pauses):.0f} ms, max {pauses[-1]:.0f} ms, sum {sum(pauses)/1000:.1f} s")
print(f"  SSD read per request: median {st.median(reads):.0f} MB, p90 {reads[int(0.9*(len(reads)-1))]:.0f} MB, max {reads[-1]:.0f} MB" if reads else "")
acc = [q["acc"] for q in sel if q["acc"] is not None and kind(q) == "clean"]
if acc:
    print(f"  clean requests' draft acceptance median {st.median(acc):.2f}")
