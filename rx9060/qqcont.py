#!/usr/bin/env python3
"""The prompt path's quality as a reply sees it. A long prompt is read by the batched prompt path (where this fork's
prompt switches act: fused int8 experts, the block scorer, the hipBLASLt table, the hc up-mix), then the next tokens of
the same text are read through the decode windows, teacher-forced: per position the engine writes the log-probability of
the text's next token and its 64 most likely tokens (STRATA_LOGPOS, as terminal/tools/quant_quality.py does). Every
continuation token attends to the prompt's K/V and carries its recurrent state, so a less exact prompt read shows up as
a worse continuation. The rows are quant_quality.py's format: `quant_quality.py compare REF.tsv RUN.tsv` scores runs.

    qqcont.py ids [--out rx9060/qq-cont.ids.json]       (the control component's Python: the tokenizer needs `regex`)
    qqcont.py run --config CFG.json --out RUN.tsv [--ids FILE] [--env K=V ...] [--expert-cache N] [--kv int8]

The texts are public files of upstream commit 209be8e61 (read with `git show`), so the ids file is reproducible.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "terminal" / "tools"))
import quant_quality as QQ  # noqa: E402

BASE = "209be8e61"
DOCS = [("prose", "docs/DETAILS.md"), ("cpp", "engine/src/program/generate.cpp"), ("python", "terminal/serve/frontend.py")]
TOKENIZER = pathlib.Path.home() / "Documents/Strata/packs/qwen4-35b-a3b-swift-iq3_xxs/tokenizer"
CTRL = pathlib.Path.home() / ".local/share/strata/components/control/0.1.75.0"


def cmd_ids(a) -> int:
    sys.path.insert(0, str(CTRL / "tools"))
    import strata_tokenizer as ST
    vocab = json.loads((TOKENIZER / "vocab.json").read_text(encoding="utf-8"))
    toks = [None] * len(vocab)
    for t, i in vocab.items():
        toks[i] = t
    tcfg = json.loads((TOKENIZER / "tokenizer.json").read_text(encoding="utf-8"))
    tok = ST.Tokenizer(toks, (TOKENIZER / "merges.txt").read_text(encoding="utf-8").split("\n"),
                       json.loads((TOKENIZER / "token_type.json").read_text()), tcfg.get("pre") or "qwen35",
                       tcfg.get("special_ids") or None, normalizer=tcfg.get("normalizer"))
    segs = []
    for name, path in DOCS:
        text = subprocess.run(["git", "-C", str(ROOT), "show", f"{BASE}:{path}"], check=True, capture_output=True,
                              text=True).stdout
        ids = tok.encode(text)
        need = a.prompt + a.cont
        if len(ids) < need:
            raise SystemExit(f"{path}: {len(ids)} tokens (< {need})")
        segs.append({"name": name, "file": f"{BASE}:{path}", "ids": ids[:need]})
        print(f"{name}: {path} {len(ids)} tokens, kept {need}")
    pathlib.Path(a.out).write_text(json.dumps({"prompt": a.prompt, "cont": a.cont, "vocab_size": len(toks),
                                               "segments": segs}))
    print(f"wrote {a.out}")
    return 0


def cmd_run(a) -> int:
    cfg = json.load(open(a.config, encoding="utf-8-sig"))
    st = json.load(open(a.ids))
    P, C = st["prompt"], st["cont"]
    out = pathlib.Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    env = dict(os.environ)
    env.update(cfg.get("env", {}))
    env.update(QQ.FIXED_ENV)
    for kv in a.env or []:
        k, _, v = kv.partition("=")
        env[k] = v
    env["STRATA_LOGPOS"] = str(out)
    env["STRATA_LOGPOS_TOPK"] = str(QQ.TOPK)
    # the launcher's prompt settings (--prefill 32768: the engine sizes the chunk to the expert cache), its K/V type, a
    # fixed expert cache with no adaptation (the same experts on the GPU in every arm), every continuation through windows
    args = [cfg["exe"], "--serve", *cfg["args"], "--expert-cache", str(a.expert_cache), "--adapt-every", "100000",
            "--pcie-frac", "0", "--suffix-draft", "0", "--kv", a.kv, "--max-context", str(P + C + 1024),
            "--short-read", str(C + 64), "--prefill", "32768"]
    errf = open(str(out) + ".stderr.txt", "w")
    print("engine:", " ".join(args), flush=True)
    p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf, text=True, env=env, bufsize=1)
    for line in p.stdout:
        if line.startswith("READY"):
            break
    else:
        raise SystemExit(f"the engine ended before READY (exit {p.wait()}); see {out}.stderr.txt")

    def lines() -> int:
        return sum(1 for _ in open(out)) if out.exists() else 0

    def request(text: str, what: str) -> str:
        p.stdin.write(text + "\n")
        p.stdin.flush()
        for line in p.stdout:
            if line.startswith(("DONE", "ERR")):
                if not line.startswith("DONE") or "nonfinite" in line:
                    p.kill()
                    raise SystemExit(f"{what}: the engine answered {line.strip()!r}; see {out}.stderr.txt")
                return line.strip()
        p.kill()
        raise SystemExit(f"{what}: the engine ended; see {out}.stderr.txt")

    segs = []
    for s in st["segments"]:
        ids = s["ids"]
        n0, t0 = lines(), time.time()
        request("GEN 0 prefill=1 " + ",".join(map(str, ids[:P])), f"{s['name']} prompt")
        n1, t1 = lines(), time.time()
        request("GEN 1 " + ",".join(map(str, ids[:P + C])), f"{s['name']} continuation")
        n2, t2 = lines(), time.time()
        segs.append({"name": s["name"], "first_line": n1, "end_line": n2})
        print(f"{s['name']}: prompt {P} tokens {t1 - t0:.1f} s ({n1 - n0} rows), continuation {n2 - n1} positions "
              f"{t2 - t1:.1f} s", flush=True)
        if n1 != n0 or n2 - n1 < C // 2:
            p.kill()
            raise SystemExit(f"{s['name']}: the prompt wrote {n1 - n0} rows and the continuation {n2 - n1}: the reads "
                             "did not take the batched path and then the windows")
    p.stdin.write("QUIT\n")
    p.stdin.flush()
    try:
        p.wait(timeout=600)
    except subprocess.TimeoutExpired:
        p.kill()
    errf.close()
    err = pathlib.Path(str(out) + ".stderr.txt").read_text(errors="replace")
    keep = [l for l in err.splitlines() if "expert cache" in l or "prompt chunk" in l or "prompt kernels" in l][:8]
    pathlib.Path(str(out) + ".seg.json").write_text(json.dumps({"segments": segs, "config": a.config, "args": args,
                                                                 "env": a.env or [], "expert_cache_lines": keep}, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ids")
    p.add_argument("--out", default=str(HERE / "qq-cont.ids.json"))
    p.add_argument("--prompt", type=int, default=16000)
    p.add_argument("--cont", type=int, default=1200)
    p = sub.add_parser("run")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ids", default=str(HERE / "qq-cont.ids.json"))
    p.add_argument("--env", action="append")
    p.add_argument("--expert-cache", type=int, default=5000)
    p.add_argument("--kv", default="int8")
    a = ap.parse_args()
    return {"ids": cmd_ids, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
