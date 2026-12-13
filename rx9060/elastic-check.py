"""elastic-check.py OUT CYCLES: the launcher with --vram-elastic on a spare port (RAM-only chat cache, no pictures through the server).
Each cycle: replies at full size, shrink by 1664 MiB, the GPU picture reader in the freed room, replies while shrunk, grow, replies again.
env EXE, EXTRA (more engine args), LONG=1 (a ~30k prompt in the cycles too)."""
import glob, hashlib, http.client, json, os, re, signal, subprocess, sys, time
here = "/home/yorunoken/Applications/AI/strata-rx9060/rx9060"
out, cycles, port = os.path.abspath(sys.argv[1]), int(sys.argv[2]), int(os.environ.get("PORT", 8098))
os.makedirs(out)
vf = max(glob.glob("/sys/class/drm/card*/device/mem_info_vram_total"), key=lambda p: int(open(p).read())).replace("total", "used")
used = lambda: int(open(vf).read()) >> 20
env = dict(os.environ, PORT=str(port), STATE=out, FOREGROUND="", CHAT_CACHE_DIR="", VISION="0")
srv = subprocess.Popen(["setsid", here + "/run-qwen4-strata.sh", "--vram-elastic", *os.environ.get("EXTRA", "").split()], env=env)
def stop(*_):
    try: os.killpg(srv.pid, signal.SIGTERM)
    except ProcessLookupError: return
    for _ in range(60):
        if srv.poll() is not None: return
        time.sleep(1)
    os.killpg(srv.pid, signal.SIGKILL)
def post(path, body, timeout=900):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("POST", path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = c.getresponse(); d = json.loads(r.read())
    if r.status != 200: raise RuntimeError(f"{path} HTTP {r.status}: {str(d)[:300]}")
    return d
src = "".join(open(f, errors="replace").read() for f in sorted(glob.glob("/home/yorunoken/Applications/AI/llama.cpp/src/*.cpp")))
ASK = {"math": "Compute 17*23, then 391+109. Reply with the two numbers only.",
       "code": "Write a Python function that returns the n-th Fibonacci number iteratively. Code only.",
       "prose": "Explain in four sentences why the sky is blue."}
def replies(tag, n):
    res = []
    for k, q in ASK.items():
        t = time.time(); r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": q}], "max_tokens": 200, "temperature": 0,
                                                          "chat_template_kwargs": {"enable_thinking": False}})
        res.append((k, r["choices"][0]["message"]["content"], r["usage"]["completion_tokens"] / (time.time() - t)))
    if os.environ.get("LONG") and n % 2 == 0:
        key = f"{n}{tag}-" + hashlib.md5(f"{n}{tag}".encode()).hexdigest()[:8]
        doc = f"[{key}]\n" + src[n * 5000: n * 5000 + 45000] + f"\nThe vault code is {key}.\n" + src[200000:245000]
        t = time.time(); r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": doc + "\n\nWhat is the vault code? Reply with the code only."}],
                                                          "max_tokens": 40, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        a = r["choices"][0]["message"]["content"]; res.append(("needle", "OK" if key in a else "MISS " + a[:60], r["usage"]["prompt_tokens"] / (time.time() - t)))
    ok = "391" in res[0][1] and "500" in res[0][1] and "def " in res[1][1]
    print(f"  {tag:7}", "sane" if ok else "BAD: " + repr(res[0][1][:80]), " ".join(f"{k} {h}" if k == "needle" else f"{k} {hashlib.md5(h.encode()).hexdigest()[:6]} {s:.0f}t/s" for k, h, s in res), flush=True)
    return ok and all("MISS" not in h for _, h, _ in res)
signal.signal(signal.SIGTERM, lambda *a: sys.exit(1))
try:
    t0 = time.time()
    while not (os.path.exists(out + "/server.log") and re.search("^ready:", open(out + "/server.log", errors="ignore").read(), re.M)):
        if srv.poll() is not None or time.time() - t0 > 400: print(open(out + "/server.log", errors="ignore").read()[-1500:]); sys.exit("no ready")
        time.sleep(1)
    cmd = open(out + "/cmd.txt").read(); base = int(re.search(r"--vram-reserve-mib (\d+)", cmd)[1])
    print(f"ready in {time.time()-t0:.0f} s, reserve {base} MiB, VRAM used {used()} MiB", flush=True)
    R = os.path.expanduser("~/.local/share/strata/components/shapes/q4_lite/engine/0.1.75.1-linux-x86_64-hip-rx9070/strata-vision-hip")
    M = os.path.expanduser("~/Documents/Strata/models/qwen4-35b-a3b/mmproj-BF16.gguf"); S = os.path.dirname(os.environ["FRAME"])
    bad = 0; ref = None; bad += not replies("full", 0)
    for n in range(cycles):
        u0 = used(); t = time.time(); a = post("/v1/vram", {"reserve_mib": base + 1664}); ts = time.time() - t; u1 = used()
        t = time.time(); p = subprocess.Popen([R, "--mmproj", M, "--max-tokens", "2048", "--gpu"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        l = p.stdout.readline(); up = time.time() - t; u2 = used()
        p.stdin.write(f"ENC {os.environ['FRAME']} {out}/v.sve\n"); p.stdin.flush(); enc = p.stdout.readline().strip()
        h = hashlib.md5(open(out + "/v.sve", "rb").read()).hexdigest()[:8]; ref = ref or h; bad += h != ref or not enc.startswith("OK")
        bad += not replies("shrunk", n + 1) if n % 2 == 0 else 0
        p.stdin.write("QUIT\n"); p.stdin.flush(); p.wait()
        t = time.time(); b = post("/v1/vram", {"reserve_mib": base}); tg = time.time() - t
        print(f"cycle {n}: shrink {ts:.2f} s {a['expert_slots_full']}->{a['expert_slots']} slots, VRAM {u0}->{u1}, reader {l.split()[0] if l else 'DEAD'} {up:.1f} s at {u2}, {enc} {h}, "
              f"grow {tg:.2f} s ->{b['expert_slots']} slots, chunk {a['prompt_chunk']}->{b['prompt_chunk']}, VRAM {used()}", flush=True)
        bad += not replies("grown", n + 1)
    print("bad", bad)
finally:
    stop()
    for pat in ("CHECK", "check", "elastic", "wrong", "mismatch", "ERR"):
        hits = [l for l in open(out + "/engine.log", errors="ignore") if pat in l]
        if hits: print(f"[{pat}] {len(hits)} lines, last: {hits[-1].strip()[:220]}")
