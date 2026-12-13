"""ctxbench.py OUT DEPTH...: one growing chat through the launcher as `qwen4` starts it (env CTX sets the context). At each depth (tokens): the read of
the text added since the last one, replies with the server's own sampling and thinking on (3 tasks, 400 tokens), a ~1,600-token tool-like turn, a short
question, and planted codes (the first, a middle one, the newest; every one at the last depth). Writes OUT/ctx.json. The server stays the same throughout."""
import glob, http.client, json, os, random, re, signal, subprocess, sys, threading, time
here = os.path.dirname(os.path.abspath(__file__)); out = os.path.abspath(sys.argv[1]); depths = [int(x) for x in sys.argv[2:]]; port = int(os.environ.get("PORT", 8098)); os.makedirs(out)
vf = max(glob.glob("/sys/class/drm/card*/device/mem_info_vram_total"), key=lambda p: int(open(p).read())).replace("total", "used")
used = lambda: int(open(vf).read()) >> 20
mem = lambda: {k: int(v) >> 10 for k, v in re.findall(r"(MemAvailable|SwapFree|Mlocked|Cached):\s+(\d+)", open("/proc/meminfo").read())}
env = dict(os.environ, PORT=str(port), STATE=out, FOREGROUND="", CHAT_CACHE_DIR="")
srv = subprocess.Popen(["setsid", here + "/run-qwen4-strata.sh", *os.environ.get("EXTRA", "").split()], env=env)
log = lambda n="server.log": open(f"{out}/{n}", errors="ignore").read() if os.path.exists(f"{out}/{n}") else ""
def stop(*_):
    try: os.killpg(srv.pid, signal.SIGTERM)
    except ProcessLookupError: return
    for _ in range(90):
        if srv.poll() is not None: return
        time.sleep(1)
    os.killpg(srv.pid, signal.SIGKILL)
LINE = re.compile(r"request prompt (\d+) cached (\d+) output (\d+) prompt_read (\d+) ms total (\d+) ms prefill ([\d.]+) tok/s decode ([\d.]+) tok/s")
def ask(msgs, n, think=False):
    seen = len(LINE.findall(log())); body = {"messages": msgs, "max_tokens": n}
    # ONEMODE=1: thinking off for every request. Switching it changes the start of the prompt, so the whole chat is read again (ctx512-a did, twice a depth)
    if not think or os.environ.get("ONEMODE"): body["chat_template_kwargs"] = {"enable_thinking": False}
    if not think: body["temperature"] = 0
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=3600); t = time.time()
    c.request("POST", "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = c.getresponse(); d = json.loads(r.read()); wall = time.time() - t
    if r.status != 200: raise SystemExit(f"HTTP {r.status}: {str(d)[:400]}")
    for _ in range(50):
        got = LINE.findall(log())
        if len(got) > seen: break
        time.sleep(0.1)
    new = got[seen:]; g = sum(int(x[2]) for x in new); ms = sum(int(x[2]) / float(x[6]) for x in new if float(x[6]))
    return {"text": d["choices"][0]["message"].get("content") or "", "prompt": int(new[0][0]), "cached": int(new[0][1]), "read_ms": int(new[0][3]), "prefill": float(new[0][5]),
            "gen": g, "decode": round(g / ms, 1) if ms else 0, "wall": round(wall, 2)}
root = "/home/yorunoken/Applications/AI/llama.cpp"; files = sorted(subprocess.check_output(["git", "-C", root, "ls-files", "*.cpp", "*.h", "*.py", "*.md", "*.cu", "*.m"], text=True).split())
random.Random(7).shuffle(files); src = "".join(f"\n// ==== {f}\n" + open(f"{root}/{f}", errors="replace").read() for f in files if os.path.getsize(f"{root}/{f}") < 400000)
rng = random.Random(); codes = []; pos = 0; cpt = 3.2
TASKS = {"story": "Forget the files for a moment: write a short story about a night bus driver and a strange passenger.",
         "code": "Write a Python script that renames photos in a folder by their EXIF date, with a dry-run flag.",
         "explain": "Explain how CPU caches work and why a linked list is slower to walk than an array."}
TOOL = "Tool output:\n" + src[-5200:] + "\n\nIn one sentence, what is this?"
def guard():   # the desktop comes first: end the run when RAM gets short
    low = 0
    while srv.poll() is None:
        low = low + 1 if mem()["MemAvailable"] < 2000 else 0
        if low >= 5: print(f"RAM guard: {mem()}", flush=True); os.killpg(srv.pid, signal.SIGTERM); return
        time.sleep(1)
threading.Thread(target=guard, daemon=True).start()
res = []; signal.signal(signal.SIGTERM, lambda *a: sys.exit(1))
try:
    t0 = time.time()
    while not re.search("^ready:", log(), re.M):
        if srv.poll() is not None or time.time() - t0 > 600: print(log()[-2500:]); sys.exit("no ready")
        time.sleep(1)
    print(f"ready {time.time()-t0:.0f} s, VRAM {used()} MiB, {mem()}; {len(src)/1e6:.1f} MB of text", flush=True)
    ask([{"role": "user", "content": "Say hi."}], 8); msgs = []; at = 0; warned = False
    for d in depths:
        row = {"depth": d}
        while d and d - at > 600:   # add text until the prompt is d tokens long (chars a token measured on the way)
            want = int((d - at) * cpt * (0.97 if d - at > 20000 else 0.99)); text = src[pos:pos + want]; pos += want
            if len(text) < want: pos = 0
            code = "".join(rng.choice("ACEFHKLMNPRTUVWXY34679") for _ in range(6)); n = len(codes) + 1; codes.append((n, at, code)); k = len(text) // 3
            msgs += [{"role": "user", "content": f"Part {n}:\n{text[:k]}\nNote: the access code for door {n} is {code}.\n{text[k:]}\n\nReply with: noted."}]
            r = ask(msgs, 6); msgs.append({"role": "assistant", "content": r["text"] or "noted."}); added = r["prompt"] - r["cached"]
            cpt = min(6.0, max(2.0, len(text) / max(1, r["prompt"] - at))); at = r["prompt"] + r["gen"]
            if "read" not in row: row["read"] = {"tokens": added, "ms": r["read_ms"], "tps": r["prefill"]}
        row["at"] = at
        for name, q in TASKS.items():
            r = ask(msgs + [{"role": "user", "content": q}], 400, think=True); row[name] = r["decode"]
        r = ask(msgs + [{"role": "user", "content": TOOL}], 40); row["tool"] = {"tokens": r["prompt"] - r["cached"], "ms": r["read_ms"], "tps": r["prefill"]}
        r = ask(msgs + [{"role": "user", "content": "What is 17*23? Number only."}], 8); row["short_ms"] = int(r["wall"] * 1000); ok = "391" in r["text"]
        if codes:
            pick = codes if d == depths[-1] else [codes[i] for i in sorted({0, len(codes) // 2, len(codes) - 1})]; hit = 0
            for n, where, code in pick:
                a = ask(msgs + [{"role": "user", "content": f"What is the access code for door {n}? Code only."}], 14)["text"]; hit += code in a
                if code not in a: print(f"   door {n} (around token {where}): wanted {code}, got {a[:50]!r}", flush=True)
            row["needles"] = f"{hit}/{len(pick)}"
        row.update(math=ok, vram=used(), avail=mem()["MemAvailable"], mean=round(sum(row[t] for t in TASKS) / 3, 1)); res.append(row); json.dump(res, open(out + "/ctx.json", "w"), indent=1)
        print(f"{at:8}  read {row.get('read', {}).get('tokens', 0):6} @ {row.get('read', {}).get('tps', 0):6.0f}  decode {row['mean']:6.1f} (story {row['story']} code {row['code']} explain {row['explain']})  tool {row['tool']['tokens']} in {row['tool']['ms']} ms  "
              f"short {row['short_ms']} ms  codes {row.get('needles', '-')} math {'ok' if ok else 'BAD'}  VRAM {row['vram']} RAM free {row['avail']}", flush=True)
finally:
    stop()
