"""Prefill phase times (ms) for the big cold/deep prompts from STRATA_PREFILL_TIMING=1 lines.
usage: phases.py RUN_DIR... [--min-tokens N]"""
import re, sys

args = [a for a in sys.argv[1:] if not a.startswith("--")]
mint = int(sys.argv[sys.argv.index("--min-tokens") + 1]) if "--min-tokens" in sys.argv else 20000
args = [a for a in args if not a.isdigit()]
keys = ["hc write", "hc read: down+silu", "hc read: up", "hc read: mix", "ple", "gemm gate/up", "gemm down"]
for d in args:
    for line in open(f"{d}/engine.log", errors="replace"):
        m = re.search(r"prefill timing: (\d+) tokens, GPU timeline (\d+) ms", line)
        if not m or int(m.group(1)) < mint: continue
        ph = dict((k.strip(), int(v)) for k, v in re.findall(r"([a-z+:/ ]+?) (\d+) \(", line.split("ms: ", 1)[1]))
        up_mix = ph.get("hc read: up", 0) + ph.get("hc read: mix", 0)
        print(f"{d.split('/')[-1]:10} {m.group(1):>6} tok GPU {m.group(2):>6} ms  up+mix {up_mix:5}  " +
              "  ".join(f"{k.replace('hc read: ', '')} {ph.get(k, 0)}" for k in keys))
