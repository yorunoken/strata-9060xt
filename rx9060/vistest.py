"""vistest.py OUT: end-to-end picture turns through the launcher on a spare port. Every picture is new (a random code in it), so nothing
comes from the server's picture cache. Prints wall time, whether the code was read, card-wide VRAM and the server's line for the turn.
env: whatever the launcher reads (EXE, CTRL, VISION_GPU, ...); ROUNDS (2); EXTRA engine args."""
import base64, http.client, io, json, os, random, re, signal, subprocess, sys, time, glob
from PIL import Image, ImageDraw, ImageFont
here = os.path.dirname(os.path.abspath(__file__)); out = os.path.abspath(sys.argv[1]); port = int(os.environ.get("PORT", 8098)); os.makedirs(out)
vf = max(glob.glob("/sys/class/drm/card*/device/mem_info_vram_total"), key=lambda p: int(open(p).read())).replace("total", "used")
used = lambda: int(open(vf).read()) >> 20
env = dict(os.environ, PORT=str(port), STATE=out, FOREGROUND="", CHAT_CACHE_DIR="", VISION="1")
srv = subprocess.Popen(["setsid", here + "/run-qwen4-strata.sh", *os.environ.get("EXTRA", "").split()], env=env)
log = lambda n="server.log": open(f"{out}/{n}", errors="ignore").read() if os.path.exists(f"{out}/{n}") else ""
def stop():
    try: os.killpg(srv.pid, signal.SIGTERM)
    except ProcessLookupError: return
    for _ in range(60):
        if srv.poll() is not None: return
        time.sleep(1)
    os.killpg(srv.pid, signal.SIGKILL)
def post(messages, n=60, **kw):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=600); t = time.time()
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": messages, "max_tokens": n, "temperature": 0,
              "chat_template_kwargs": {"enable_thinking": False}, **kw}).encode(), {"Content-Type": "application/json"})
    r = c.getresponse(); d = json.loads(r.read())
    if r.status != 200: return f"HTTP {r.status} {str(d)[:200]}", time.time() - t, 0
    return d["choices"][0]["message"].get("content") or "", time.time() - t, d["usage"]["prompt_tokens"]
font = next(f for f in glob.glob("/usr/share/fonts/**/*.ttf", recursive=True) if re.search(r"(DejaVuSans|NotoSans-Regular|LiberationSans-Regular|Hack-Regular)", f))
rng = random.Random()
def pic(w, h):
    code = "".join(rng.choice("ACEFHKLMNPRTUVWXY34679") for _ in range(6))
    im = Image.new("RGB", (w, h), tuple(rng.randrange(200, 256) for _ in range(3))); d = ImageDraw.Draw(im); f = ImageFont.truetype(font, max(14, h // 45))
    for y in range(0, h, h // 24): d.text((10, y), " ".join(str(rng.randrange(10**5)) for _ in range(w // 60)), fill=(90, 90, 90), font=f)
    x, y = rng.randrange(w // 8, w // 2), rng.randrange(h // 8, h * 3 // 4); big = ImageFont.truetype(font, h // 14)
    d.rectangle((x - 8, y - 4, x + h // 14 * 6, y + h // 10), fill=(255, 255, 255), outline=(200, 0, 0), width=3); d.text((x, y), code, fill=(0, 0, 0), font=big)
    b = io.BytesIO(); im.save(b, "PNG"); return code, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}}
ASK = {"type": "text", "text": "Each picture has one six-character code in a white box with a red frame. Reply with the codes only, in order, separated by spaces."}
signal.signal(signal.SIGTERM, lambda *a: sys.exit(1)); bad = 0
try:
    t0 = time.time()
    while not re.search("^ready:", log(), re.M):
        if srv.poll() is not None or time.time() - t0 > 400: print(log()[-1500:]); sys.exit("no ready")
        time.sleep(1)
    print(f"ready {time.time()-t0:.0f} s, VRAM {used()} MiB"); post([{"role": "user", "content": "Say hi."}], 8)
    sizes = {"360p": [(640, 360)], "720p": [(1280, 720)], "1080p": [(1920, 1080)], "1440p": [(2560, 1440)], "3x720p": [(1280, 720)] * 3, "4x360p": [(640, 360)] * 4}
    for rnd in range(int(os.environ.get("ROUNDS", 2))):
        for name, wh in sizes.items():
            made = [pic(*s) for s in wh]; at = len(log()); a, s, p = post([{"role": "user", "content": [m[1] for m in made] + [ASK]}])
            ok = all(c in a.replace("O", "0") or c in a for c, _ in made); bad += not ok; time.sleep(0.3)
            line = " ".join(re.findall(r"\[strata\] images: (.*)", log()[at:])); print(f"{name:7} {s:6.2f} s  prompt {p:5}  {'OK ' if ok else 'BAD ' + repr(a[:60]) + str([c for c,_ in made])}  VRAM {used()}  {line}", flush=True)
            text, s2, _ = post([{"role": "user", "content": [m[1] for m in made] + [ASK]}, {"role": "assistant", "content": a}, {"role": "user", "content": "How many pictures did I send? Digit only."}], 8)
            if str(len(wh)) not in text: bad += 1; print("   follow-up BAD", repr(text[:60]))
        code, part = pic(1920, 1080)   # a tool result with a picture
        tool = [{"role": "user", "content": "Read shot.png and tell me the code in it. Code only."}, {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"shot.png\"}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": [part]}]
        a, s, p = post(tool, tools=[{"type": "function", "function": {"name": "read", "description": "Read a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}])
        ok = code in a; bad += not ok; print(f"tool    {s:6.2f} s  prompt {p:5}  {'OK' if ok else 'BAD ' + repr(a[:80]) + code}  VRAM {used()}", flush=True)
    t = time.time(); a, s, _ = post([{"role": "user", "content": "Write a 300-word story about a lighthouse."}], 400); print(f"text after pictures: {s:.1f} s, VRAM {used()}"); print("bad", bad)
finally:
    stop()
