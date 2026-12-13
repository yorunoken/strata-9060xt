"""vidtest.py OUT: end-to-end video turns through the launcher on a spare port. Every clip is made here with random codes, so nothing comes
from a cache: codes at known times (order and timestamps), a moving ball (needs more than one frame), a long 1080p clip, a phone's rotated
clip, a clip beside a picture, the second turn, a broken file. Prints wall time, prompt tokens, VRAM and the server's line for the turn.
env: whatever the launcher reads (EXE, CTRL, VISION_GPU, ...); ROUNDS (2); EXTRA engine args."""
import base64, http.client, io, json, os, random, re, signal, subprocess, sys, time, glob, tempfile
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
    if r.status != 200: return f"HTTP {r.status} {str(d)[:300]}", time.time() - t, 0
    return d["choices"][0]["message"].get("content") or "", time.time() - t, d["usage"]["prompt_tokens"]
font = next(f for f in glob.glob("/usr/share/fonts/**/*.ttf", recursive=True) if re.search(r"(DejaVuSans|NotoSans-Regular|LiberationSans-Regular|Hack-Regular)", f))
rng = random.Random(); tmp = tempfile.mkdtemp(dir=out)
code = lambda: "".join(rng.choice("ACEFHKLMNPRTUVWXY34679") for _ in range(5))
def clip(w, h, seconds, draw, fps=10, extra=()):   # draw(d, t): one frame at t seconds
    p = f"{tmp}/{rng.randrange(10**9)}.mp4"
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                           "-preset", "veryfast", "-pix_fmt", "yuv420p", p], stdin=subprocess.PIPE)
    for k in range(int(seconds * fps)):
        im = Image.new("RGB", (w, h), (235, 235, 225)); draw(ImageDraw.Draw(im), k / fps); ff.stdin.write(im.tobytes())
    ff.stdin.close(); assert ff.wait() == 0
    if extra:
        q = p[:-4] + "r.mp4"; subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *extra, "-i", p, "-c", "copy", q], check=True); p = q
    return p
part = lambda p: {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + base64.b64encode(open(p, "rb").read()).decode()}}
txt = lambda s: {"type": "text", "text": s}
def text(d, w, h, s, at=0.5, size=6): f = ImageFont.truetype(font, h // size); d.text((w * at, h * 0.5), s, fill=(0, 0, 0), font=f, anchor="mm")
def codes_clip(w, h, n, each, **kw):
    cs = [code() for _ in range(n)]
    return cs, clip(w, h, n * each, lambda d, t: text(d, w, h, cs[min(n - 1, int(t / each))]), **kw)
norm = lambda s: s.upper().replace("O", "0")
listed = lambda a, cs: [w for w in re.findall(r"[A-Z0-9]{5}", norm(a)) if re.search(r"\d", w) or w in map(norm, cs)] == [norm(c) for c in cs] or norm(a).split()[-len(cs):] == [norm(c) for c in cs]
bad = 0
def check(name, ok, a, s, p, at):
    global bad
    bad += not ok; time.sleep(0.3); line = " ".join(re.findall(r"\[strata\] images: (.*)", log()[at:]))
    print(f"{name:22} {s:6.2f} s  prompt {p:6}  {'OK ' if ok else 'BAD ' + repr(a[:120])}  VRAM {used()}  {line}", flush=True)
signal.signal(signal.SIGTERM, lambda *a: sys.exit(1))
try:
    t0 = time.time()
    while not re.search("^ready:", log(), re.M):
        if srv.poll() is not None or time.time() - t0 > 400: print(log()[-1500:]); sys.exit("no ready")
        time.sleep(1)
    print(f"ready {time.time()-t0:.0f} s, VRAM {used()} MiB"); post([{"role": "user", "content": "Say hi."}], 8)
    for rnd in range(int(os.environ.get("ROUNDS", 2))):
        cs, p = codes_clip(640, 360, 4, 3); at = len(log()); msgs = [{"role": "user", "content": [part(p), txt("Codes appear one after another in this video. List them in order, separated by spaces, nothing else.")]}]
        a, s, n = post(msgs); want = [norm(c) for c in cs]; got = norm(a).split(); check("4 codes in order 12 s", got == want, f"{a} / {cs}", s, n, at)
        at = len(log()); a, s, n = post(msgs + [{"role": "assistant", "content": a}, {"role": "user", "content": "Which code is on screen at second 7? Code only."}], 12); check("  second turn: at 7 s", norm(cs[2]) in norm(a), f"{a} / {cs}", s, n, at)
        left = rng.random() < 0.5; at = len(log())
        p = clip(640, 360, 4, lambda d, t: d.ellipse((lambda x: (x - 25, 155, x + 25, 205))(40 + 140 * t if not left else 600 - 140 * t), fill=(200, 20, 20)), fps=20)
        a, s, n = post([{"role": "user", "content": [part(p), txt("Does the red ball move to the left or to the right? One word.")]}], 8); check("ball direction 4 s", ("left" if left else "right") in a.lower(), f"{a} left={left}", s, n, at)
        cs, p = codes_clip(1920, 1080, 6, 10, fps=5); at = len(log())
        a, s, n = post([{"role": "user", "content": [part(p), txt("Codes appear one after another in this video. List them in order, separated by spaces, nothing else.")]}], 80); check("6 codes 60 s 1080p", listed(a, cs), f"{a} / {cs}", s, n, at)
        long = [{"role": "user", "content": [part(p), txt("Codes appear one after another in this video. List them in order, separated by spaces, nothing else.")]}]
        at = len(log()); a, s, n = post(long + [{"role": "assistant", "content": a}, {"role": "user", "content": "Which code is on screen at second 35? Code only."}], 12); check("  second turn: at 35 s", norm(cs[3]) in norm(a), f"{a} / {cs}", s, n, at)
        when = rng.randrange(20, 160); c = code(); at = len(log()); p = clip(1280, 720, 180, lambda d, t: text(d, 1280, 720, c if when <= t < when + 4 else "waiting", size=5), fps=4)
        a, s, n = post([{"role": "user", "content": [part(p), txt("The word on screen changes once for a few seconds. At which second does that happen, and what does it say? Answer as: second, code.")]}], 30)
        m = re.search(r"\d+(\.\d+)?", a); check("one event in 180 s", norm(c) in norm(a) and m is not None and abs(float(m.group()) - when) <= 4, f"{a} / {when} {c}", s, n, at)
        cs, p = codes_clip(640, 360, 2, 2, extra=("-display_rotation", "90")); at = len(log())
        a, s, n = post([{"role": "user", "content": [part(p), txt("Codes appear one after another, the text may be sideways. List them in order, separated by spaces, nothing else.")]}], 40); check("rotated (phone) 4 s", listed(a, cs), f"{a} / {cs}", s, n, at)
        cs, p = codes_clip(320, 192, 1, 2); pc = code(); im = Image.new("RGB", (640, 360), (255, 255, 255)); text(ImageDraw.Draw(im), 640, 360, pc); b = io.BytesIO(); im.save(b, "PNG"); at = len(log())
        a, s, n = post([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}}, part(p), txt("First a picture, then a video, each with a code. Give the picture's code, then the video's, separated by a space.")]}], 30)
        check("picture + small video", norm(a).split() == [norm(pc), norm(cs[0])], f"{a} / {pc} {cs}", s, n, at)
    at = len(log()); a, s, n = post([{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + base64.b64encode(b"not a video" * 50).decode()}}, txt("What is this?")]}]); check("broken file", a.startswith("HTTP 400"), a, s, n, at); print("   ", a[:200])
    a, s, _ = post([{"role": "user", "content": "Write a 300-word story about a lighthouse."}], 400); print(f"text after videos: {s:.1f} s, VRAM {used()}"); print("bad", bad)
finally:
    stop()
