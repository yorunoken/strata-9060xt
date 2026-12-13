#!/usr/bin/env python3
"""Replay a captured pi request (stub capture of what opencodex sends to :8080) N times and measure thinking loops.

usage: loopreplay.py PORT REQ.json OUTDIR N [--max M] [--seed0 S] [--set key=json ...] [--cut-reasoning IDX:LINES ...]
  REQ.json: the captured body; its last two messages (the capture's "ping" and the goal note) are dropped.
  --max: max_completion_tokens (the server's thinking budget follows it).  --set: extra body keys (temperature=0.6 ...).
  --cut-reasoning IDX:LINES: keep only the first LINES lines of message IDX's reasoning_content (history-copy test).
  --keep: read on past a loop (to see the server's own loop handling, reasoning_loop_recovery "wrap").
  --next: after each run send the next turn (the reply as streamed + an "ok" tool result, 1 token) so the engine log
  shows how much of the reply it reused ("prompt N tokens = R reused + X read").
  --side: before that next turn, a short unrelated chat (as pi's memory reviews do), so the engine parks this one.
  --next-max M: tokens the next turn may generate (default 1; more measures decode after the park comes back).
Each run writes OUTDIR/run-K.json (text, timings, usage) and prints one line; a summary line at the end.
A run counts as looped when 100 non-empty thinking lines in a row hold fewer than 25% distinct lines; the run is then
stopped there (the stream is closed, which cancels the request)."""
import json, sys, time, urllib.request, argparse

ap = argparse.ArgumentParser()
ap.add_argument("port"); ap.add_argument("req"); ap.add_argument("out"); ap.add_argument("n", type=int)
ap.add_argument("--max", type=int, default=12000); ap.add_argument("--seed0", type=int, default=1)
ap.add_argument("--upto", type=int, default=None)   # keep messages[:UPTO] (must end with a tool result) instead of dropping the last two
ap.add_argument("--set", action="append", default=[]); ap.add_argument("--cut-reasoning", action="append", default=[])
ap.add_argument("--keep", action="store_true"); ap.add_argument("--next", action="store_true")
ap.add_argument("--side", action="store_true"); ap.add_argument("--next-max", type=int, default=1)
a = ap.parse_args()

import os
os.makedirs(a.out, exist_ok=True)
body = json.load(open(a.req))
body["messages"] = body["messages"][:a.upto] if a.upto else body["messages"][:-2]
assert body["messages"][-1]["role"] == "tool", body["messages"][-1]["role"]
for c in a.cut_reasoning:
    idx, n = (int(x) for x in c.split(":"))
    m = body["messages"][idx]
    lines = (m.get("reasoning_content") or "").split("\n")
    m["reasoning_content"] = "\n".join(lines[:n])
body["max_completion_tokens"] = a.max
for s in a.set:
    k, v = s.split("=", 1)
    body[k] = json.loads(v)


WIN, RATIO = 100, 0.25


def window_loop(lines):
    """True when the last WIN non-empty lines hold fewer than RATIO * WIN distinct lines."""
    return len(lines) >= WIN and len(set(lines[-WIN:])) < RATIO * WIN


looped = 0
for k in range(a.n):
    body["seed"] = a.seed0 + k
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; think = []; text = []; tools = {}; usage = None; finish = None
    lp = False; loop_at = None; buf = ""; tlines = []
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices", []):
                de = ch.get("delta", {})
                if ttft is None and (de.get("reasoning_content") or de.get("content") or de.get("tool_calls")):
                    ttft = time.time() - t0
                if de.get("reasoning_content"):
                    think.append(de["reasoning_content"]); buf += de["reasoning_content"]
                    *done, buf = buf.split("\n")
                    tlines += [x.strip() for x in done if x.strip()]
                    if done and window_loop(tlines):
                        lp = True; loop_at = len("".join(think)) - len(buf)
                if de.get("content"): text.append(de["content"])
                for tc in de.get("tool_calls") or []:
                    t = tools.setdefault(tc.get("index", 0), {"id": "", "name": "", "args": ""})
                    t["id"] += tc.get("id") or ""
                    f = tc.get("function") or {}
                    t["name"] += f.get("name") or ""; t["args"] += f.get("arguments") or ""
                if ch.get("finish_reason"): finish = ch["finish_reason"]
            if lp and not a.keep:
                finish = "loop"
                break
    dt = time.time() - t0
    th = "".join(think)
    n, u = len(tlines), len(set(tlines))
    looped += lp
    rec = {"seed": body["seed"], "ttft_s": ttft, "total_s": dt, "usage": usage, "finish": finish, "lines": n, "unique": u,
           "looped": lp, "loop_at_char": loop_at, "tools": [t["name"] for t in tools.values()], "thinking": th, "text": "".join(text),
           "tool_args": [t["args"] for t in tools.values()]}
    json.dump(rec, open(f"{a.out}/run-{k + 1}.json", "w"), indent=1)
    if a.next and tools:
        am = {"role": "assistant", "content": rec["text"], "reasoning_content": th,
              "tool_calls": [{"id": t["id"], "type": "function", "function": {"name": t["name"], "arguments": t["args"]}}
                             for t in tools.values()]}
        if a.side:
            t1 = time.time()
            urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", data=json.dumps(
                {"model": body.get("model"), "messages": [{"role": "user", "content": f"Name three rivers in Europe. ({k})"}],
                 "max_completion_tokens": 200, "reasoning_effort": "none"}).encode(), headers={"Content-Type": "application/json"}), timeout=600).read()
            print(f"  side request: {time.time() - t1:.2f} s", flush=True)
        nb = dict(body, stream=False, max_completion_tokens=a.next_max)
        nb.pop("stream_options", None)
        nb["messages"] = body["messages"] + [am] + [{"role": "tool", "tool_call_id": t["id"], "content": "ok"} for t in tools.values()]
        t1 = time.time()
        r2 = json.load(urllib.request.urlopen(urllib.request.Request(
            f"http://127.0.0.1:{a.port}/v1/chat/completions", data=json.dumps(nb).encode(),
            headers={"Content-Type": "application/json"}), timeout=3600))
        print(f"  next turn: {time.time() - t1:.2f} s, prompt {r2.get('usage', {}).get('prompt_tokens')}", flush=True)
    ct = (usage or {}).get("completion_tokens")
    print(f"run {k + 1} seed {body['seed']}: ttft {ttft or 0:.1f} s, total {dt:.1f} s, out {ct}, finish {finish}, "
          f"thinking {len(th)} chars {n} lines {u} unique, looped {lp} (at char {loop_at}), tools {rec['tools']}", flush=True)
print(f"SUMMARY {a.out}: looped {looped} of {a.n}", flush=True)
