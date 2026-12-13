#!/usr/bin/env python3
"""Short follow-ups after a long prompt (2026-12-10, user: "it takes 8 seconds to ingest like 10 tokens").  Each STEP is
one request, MAXTOK tokens at most (env, default 24): `new:TEXT` starts a chat with REQ's system prompt and tools and one
user message; `cut:K` sends REQ's first K messages (the last one a user or tool message); `add:TEXT` appends the last
reply (as an assistant turn) and a new user message to the running chat; `addn:N` appends a user message of about N
words; `save:PATH` / `load:PATH` keep the running chat across engine restarts (no request).  Prints each request's time to first token and wall time; the engine's
"prompt ... read in" lines are in the run's engine.log.  usage: shortcheck.py PORT REQ STEP...  (loopcheck.sh: CLIENT=)"""
import json
import os
import sys
import time
import urllib.request

port, req, steps = sys.argv[1], sys.argv[2], sys.argv[3:]
base = json.load(open(req))
maxtok = int(os.environ.get("MAXTOK", "24"))
words = ("the engine reads a short follow-up after a long prompt and the user waits for the first token while it "
         "does so we time it here with the page cache cold and warm to see where the seconds go").split()
msgs, last = None, None
for step in steps:
    kind, _, arg = step.partition(":")
    if kind == "save":
        json.dump({"msgs": msgs, "last": last}, open(arg, "w"))
        continue
    if kind == "load":
        st = json.load(open(arg))
        msgs, last = st["msgs"], st["last"]
        continue
    if kind == "cut":
        msgs = base["messages"][:int(arg)]
    elif kind == "new":
        msgs = [base["messages"][0], {"role": "user", "content": arg.replace("-", " ")}]
    elif kind in ("add", "addn"):
        text = arg.replace("-", " ") if kind == "add" else " ".join(words[i % len(words)] for i in range(int(arg)))
        msgs = msgs + [last, {"role": "user", "content": text}]
    else:
        sys.exit(f"unknown step {step!r}")
    body = dict(base, messages=msgs, stream=True, max_completion_tokens=maxtok, seed=1)
    t0, ttft, usage, content, reasoning = time.time(), None, {}, [], []
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                                      data=json.dumps(body).encode(),
                                                      headers={"Content-Type": "application/json"}), timeout=3600)
    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        d = json.loads(line[5:])
        usage = d.get("usage") or usage
        for c in d.get("choices", []):
            dl = c.get("delta", {})
            content.append(dl.get("content") or "")
            reasoning.append(dl.get("reasoning_content") or "")
            if ttft is None and any(dl.get(k) for k in ("reasoning_content", "content", "tool_calls")):
                ttft = time.time() - t0
    last = {"role": "assistant", "content": "".join(content)}
    if any(reasoning):
        last["reasoning_content"] = "".join(reasoning)
    print(f"{step[:24]:24s} first token {ttft or 0:6.2f} s, {time.time() - t0:6.2f} s in all, "
          f"prompt {usage.get('prompt_tokens')}", flush=True)
