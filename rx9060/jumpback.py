"""jumpback.py OUT DEPTH: what a user's jumps cost in one long chat: a cold read of a many-turn chat of DEPTH tokens, then next turn, regenerate, an edited last
message, a tool result, an edit of the message before the last, another chat and back. Prints what was reused, what was read, and the time to the first token.
Thinking stays on for every request, as a client does. env: whatever the launcher reads (STRATA_CACHE_MESSAGE_BOUNDARY, EXE, ...)."""
import http.client, json, os, random, re, signal, subprocess, sys, time
here = os.path.dirname(os.path.abspath(__file__)); out = os.path.abspath(sys.argv[1]); depth = int(sys.argv[2]); port = int(os.environ.get("PORT", 8098)); os.makedirs(out)
srv = subprocess.Popen(["setsid", here + "/run-qwen4-strata.sh", *os.environ.get("EXTRA", "").split()], env=dict(os.environ, PORT=str(port), STATE=out, FOREGROUND="", CHAT_CACHE_DIR=""))
log = lambda n="server.log": open(f"{out}/{n}", errors="ignore").read() if os.path.exists(f"{out}/{n}") else ""
def stop():
    try: os.killpg(srv.pid, signal.SIGTERM)
    except ProcessLookupError: return
    for _ in range(90):
        if srv.poll() is not None: return
        time.sleep(1)
    os.killpg(srv.pid, signal.SIGKILL)
PR = re.compile(r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read")
def ask(name, msgs, n=120):
    seen = len(PR.findall(log("engine.log"))); t = time.time(); c = http.client.HTTPConnection("127.0.0.1", port, timeout=3600); first = None; txt = think = ""
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": msgs, "max_tokens": n, "stream": True, "temperature": 0, "reasoning_effort": "low"}).encode(), {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200: raise SystemExit(f"HTTP {r.status}: {r.read()[:300]}")
    for line in r:
        if not line.startswith(b"data: {"): continue
        d = (json.loads(line[6:]).get("choices") or [{}])[0].get("delta") or {}
        if (d.get("content") or d.get("reasoning_content")) and first is None: first = time.time() - t
        txt += d.get("content") or ""; think += d.get("reasoning_content") or ""
    for _ in range(80):
        got = PR.findall(log("engine.log"))
        if len(got) > seen: break
        time.sleep(0.1)
    p, u, rd = map(int, got[seen]); print(f"{name:34} prompt {p:7} reused {u:7} read {rd:7}  first token {first or 0:6.2f} s", flush=True)
    return txt.strip() or "Done."
root = "/home/yorunoken/Applications/AI/llama.cpp"; files = sorted(subprocess.check_output(["git", "-C", root, "ls-files", "*.cpp", "*.h", "*.py", "*.md"], text=True).split())
random.Random(11).shuffle(files); src = "".join(f"\n// ==== {f}\n" + open(f"{root}/{f}", errors="replace").read() for f in files if os.path.getsize(f"{root}/{f}") < 200000)
U = lambda s: {"role": "user", "content": s}; A = lambda s: {"role": "assistant", "content": s}
try:
    t0 = time.time()
    while not re.search("^ready:", log(), re.M):
        if srv.poll() is not None or time.time() - t0 > 600: print(log()[-2500:]); sys.exit("no ready")
        time.sleep(1)
    msgs, pos, step = [{"role": "system", "content": "You are a careful programmer's assistant."}], random.randrange(200000), 9000
    for k in range(max(1, int(depth * 3.1 / step))):
        msgs += [U(f"Part {k}:\n{src[pos:pos+step]}\nReply with one line."), A(f"Part {k} read: it continues the code above.")]; pos += step
    ask("hi", [U("Say hi.")], 8)
    q1 = U("Which of these parts would you refactor first, and why? Two sentences."); a1 = ask("cold read", msgs + [q1])
    ask("  regenerate after the cold read", msgs + [q1]); ask("  edited message after it", msgs + [U("Name one file you saw. Short.")])
    m = msgs + [q1, A(a1)]; q2 = U("And what would you test before that?\n" + src[:6000]); a2 = ask("next turn", m + [q2])
    ask("  regenerate", m + [q2]); ask("  edited message", m + [U("What would you test before that? One line.\n" + src[6000:12000])])
    m2 = m + [q2, A(a2)]; q3 = U("Thanks. Which part was the longest?"); a3 = ask("next turn", m2 + [q3]); m3 = m2 + [q3, A(a3)]
    call = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"a.txt\"}"}}]}
    t = ask("tool result", m3 + [U("Read a.txt."), call, {"role": "tool", "tool_call_id": "c1", "content": src[20000:25000]}])
    ask("edit two turns back", m + [U("Forget that. Write one line about the first part.")])
    ask("another chat", [U("Explain mmap in one sentence.")]); ask("back to the long chat", m3 + [U("One more: is there any Python in here?")])
finally:
    stop()
