#!/usr/bin/env python3
"""Tool-call round trip: does the next turn reuse the whole reply?  rtprobe.py PORT ENGINE_LOG [N]
Asks for a few pi-style tool calls (pi's own tool list from runs/loop-caps/req181.json), sends each reply back as pi does
(content, reasoning_content, tool_calls) with an "ok" tool result, and reads the engine log's reuse line for that turn."""
import json, re, sys, time, urllib.request
port, elog = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1
tools = json.load(open(__file__.rsplit("/", 1)[0] + "/runs/loop-caps/req181.json"))["tools"]
SYS = "You are a coding agent. Work in /tmp/rt. Call exactly one tool, then stop."
ASKS = {
    "edit": "In /tmp/rt/app.ts replace the line `const a = 1;` with `const a = 2;` and the line `let b = \"x\";` with `let b = 'y';`. Use the edit tool with both edits in one call.",
    "bash": "Run `ls -la /tmp/rt && echo done` with the bash tool, timeout 30.",
    "read": "Read /tmp/rt/app.ts from line 10, 20 lines, with the read tool.",
    "write": "Write /tmp/rt/notes.md containing a heading `# Notes` and two bullet points about \"quotes\" and <tags>.",
    "grep": "Search for TODO in /tmp/rt, case-insensitive, with the grep tool.",
}
def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))
def last_reuse():
    lines = [l for l in open(elog, errors="replace") if re.search(r"prompt \d+ tokens = ", l)]
    return lines[-1].strip() if lines else ""
for rep in range(n):
    for name, ask in ASKS.items():
        msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": ask}]
        base = {"model": "qwen4", "tools": tools, "reasoning_effort": "high", "max_completion_tokens": 4000, "seed": 1 + rep}
        r = post(dict(base, messages=msgs))
        m = r["choices"][0]["message"]
        tcs = m.get("tool_calls") or []
        if not tcs:
            print(f"{name}: no tool call ({r['choices'][0].get('finish_reason')})"); continue
        am = {"role": "assistant", "content": m.get("content") or "", "reasoning_content": m.get("reasoning_content") or "", "tool_calls": tcs}
        nxt = msgs + [am] + [{"role": "tool", "tool_call_id": t["id"], "content": "ok"} for t in tcs]
        post(dict(base, messages=nxt, max_completion_tokens=1))
        reuse = last_reuse()
        mm = re.search(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read", reuse)
        print(f"{name} #{rep + 1}: next turn read {mm.group(3) if mm else '?'} of {mm.group(1) if mm else '?'} | args {tcs[0]['function']['arguments'][:160]}", flush=True)
