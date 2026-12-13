#!/usr/bin/env python3
"""Restart check for the SSD tier (--conversation-spill-persist).  Each STEP is one request, 64 tokens at most:
`chat` sends REQ's conversation (its messages before the last two, as loopreplay.py does), `new:TEXT` a new chat with
REQ's system prompt and tools and one user message.  Prints each request's time to first token and wall time; the
engine's reuse lines are in the run's engine.log.  usage: persistcheck.py PORT REQ STEP...  (loopcheck.sh: CLIENT=)"""
import json
import sys
import time
import urllib.request

port, req, steps = sys.argv[1], sys.argv[2], sys.argv[3:]
base = json.load(open(req))
for step in steps:
    body = dict(base, stream=True, max_completion_tokens=64, seed=1)
    if step == "chat":
        body["messages"] = base["messages"][:-2]
    elif step.startswith("new:"):
        body["messages"] = [base["messages"][0], {"role": "user", "content": step[4:]}]
    else:
        sys.exit(f"unknown step {step!r}")
    t0, ttft, usage = time.time(), None, {}
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                                      data=json.dumps(body).encode(),
                                                      headers={"Content-Type": "application/json"}), timeout=3600)
    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        d = json.loads(line[5:])
        usage = d.get("usage") or usage
        if ttft is None and any(c.get("delta", {}).get(k) for c in d.get("choices", [])
                                for k in ("reasoning_content", "content", "tool_calls")):
            ttft = time.time() - t0
    print(f"{step[:24]}: first token {ttft or 0:.2f} s, {time.time() - t0:.2f} s in all, "
          f"prompt {usage.get('prompt_tokens')}", flush=True)
