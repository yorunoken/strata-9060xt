"""vidres.py OUT: how sharp a video has to be. 1080p clips that look like a screen recording, with codes in letters of 18-48 pixels, and two real recordings, through
the launcher on a spare port. Run once per STRATA_VIDEO_MAX_TOKENS. Prints codes read per letter size, the whole turn's time and the prompt tokens."""
import base64, http.client, json, os, random, re, signal, subprocess, sys, tempfile, time, glob
from PIL import Image, ImageDraw, ImageFont
here = os.path.dirname(os.path.abspath(__file__)); out = os.path.abspath(sys.argv[1]); port = int(os.environ.get("PORT", 8098)); os.makedirs(out)
srv = subprocess.Popen(["setsid", here + "/run-qwen4-strata.sh"], env=dict(os.environ, PORT=str(port), STATE=out, FOREGROUND="", CHAT_CACHE_DIR="", VISION="1"))
log = lambda: open(out + "/server.log", errors="ignore").read() if os.path.exists(out + "/server.log") else ""
def stop():
    try: os.killpg(srv.pid, signal.SIGTERM)
    except ProcessLookupError: return
    for _ in range(60):
        if srv.poll() is not None: return
        time.sleep(1)
    os.killpg(srv.pid, signal.SIGKILL)
def post(content, n):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=900); t = time.time()
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": content}], "max_tokens": n, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}).encode(), {"Content-Type": "application/json"})
    r = c.getresponse(); d = json.loads(r.read()); return (d["choices"][0]["message"].get("content") or "" if r.status == 200 else f"HTTP {r.status} {d}"), time.time() - t, (d.get("usage") or {}).get("prompt_tokens", 0)
font = next(f for f in glob.glob("/usr/share/fonts/**/*.ttf", recursive=True) if re.search(r"(DejaVuSans|NotoSans-Regular|LiberationSans-Regular)", f)); F = lambda s: ImageFont.truetype(font, s)
SIZES = [18, 24, 32, 48]; rng = random.Random(int(os.environ.get("SEED", 5))); tmp = tempfile.mkdtemp(dir=out)
def screen(seconds):   # every 10 s another window: four lines "Name: code", one per letter size, among grey filler
    want = []; p = f"{tmp}/{seconds}.mp4"
    ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", "2", "-i", "-", "-r", "30", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", p], stdin=subprocess.PIPE)
    for w in range(seconds // 10):
        im = Image.new("RGB", (1920, 1080), (32, 36, 44)); d = ImageDraw.Draw(im); d.rectangle((300, 120, 1620, 960), fill=(245, 245, 245)); d.text((320, 135), f"Window {w + 1}", fill=(0, 0, 0), font=F(40))
        for k in range(12): d.text((340, 620 + 26 * k), " ".join("".join(rng.choice("abcdefghijkl") for _ in range(rng.randrange(3, 9))) for _ in range(14)), fill=(150, 150, 150), font=F(17))
        for k, s in enumerate(SIZES): c = "".join(rng.choice("ACEFHKLMNPRTUVWXY34679") for _ in range(5)); want.append((w + 1, s, c)); d.text((360, 220 + 90 * k), f"Line {k + 1}: {c}", fill=(10, 10, 10), font=F(s))
        for _ in range(20): ff.stdin.write(im.tobytes())
    ff.stdin.close(); assert ff.wait() == 0; return p, want
part = lambda p: {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + base64.b64encode(open(p, "rb").read()).decode()}}; txt = lambda s: {"type": "text", "text": s}
signal.signal(signal.SIGTERM, lambda *a: sys.exit(1)); line = lambda at: " ".join(re.findall(r"encode [\d.]+ s", log()[at:]))
try:
    t0 = time.time()
    while not re.search("^ready:", log(), re.M):
        if srv.poll() is not None or time.time() - t0 > 400: print(log()[-1500:]); sys.exit("no ready")
        time.sleep(1)
    print("budget", os.environ.get("STRATA_VIDEO_MAX_TOKENS", "default")); post([txt("Say hi.")], 8)
    for seconds in (30, 60, 180):
        p, want = screen(seconds); at = len(log()); n = seconds // 10
        a, s, tok = post([part(p), txt(f"This recording shows {n} windows, one after another, each with Line 1 to Line 4. For every window write one row: window number, then its four codes in order, separated by spaces. Nothing else.")], 60 * n)
        rows = {int(m[0]): m[1].upper().replace("O", "0").split() for m in re.findall(r"^\W*(?:Window )?(\d+)\W+(.*)$", a, re.M)}
        hit = {z: sum(c in rows.get(w, []) for w, z2, c in want if z2 == z) for z in SIZES}; time.sleep(0.3)
        print(f"{seconds:4} s 1080p  {s:5.1f} s  prompt {tok:6}  " + "  ".join(f"{z} px {hit[z]}/{n}" for z in SIZES) + f"  {line(at)}", flush=True)
    for f, q in (("steam", "What is the name of the app in the window that is open at the start, as its logo writes it? And which five entries does its left side menu have? Short answer."), ("heroic", "What is the name of the app in the window that is open at the start, as its logo writes it? And which game is launched at the end? Short answer.")):
        at = len(log()); a, s, tok = post([part(f"/usr/share/goverlay/assets/video/bgmod-{f}.mp4"), txt(q)], 80); time.sleep(0.3); print(f"real {f:6}  {s:5.1f} s  prompt {tok:6}  {line(at)}  {a!r}", flush=True)
finally:
    stop()
