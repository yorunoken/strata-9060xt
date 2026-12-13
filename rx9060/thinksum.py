"""Totals per suite from each arm's requests.jsonl (sbench.py sums every engine call of a request): tokens, t/s
(tokens / decode time), acceptance, drafts and tokens a window, ms a window.
usage: thinksum.py RUN_DIR..."""
import json, os, sys

for d in sys.argv[1:]:
    rq = [json.loads(l) for l in open(os.path.join(d, "requests.jsonl"))]
    out = []
    for suite in ("think", "decode"):
        rs = [r for r in rq if r["suite"] == suite and "#" in r["name"] and "gen_ms" in r]
        if not rs: continue
        gen = sum(r["gen"] for r in rs); ms = sum(r["gen_ms"] for r in rs)
        acc = sum(int(r["drafts"].split("/")[0]) for r in rs); off = sum(int(r["drafts"].split("/")[1]) for r in rs)
        win = max(1, gen - acc)
        out.append(f"{suite} {gen:5} tok {gen / ms * 1000:6.1f} t/s acc {acc / max(1, off) * 100:4.1f}% "
                   f"dr/win {off / win:.2f} tok/win {gen / win:.2f} ms/win {ms / win:5.2f}")
    print(f"{os.path.basename(d):9} " + "  |  ".join(out))
