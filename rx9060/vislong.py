"""vislong.py OUT: pictures inside a long chat through the launcher as `qwen4` starts it: needles before and after, a text request beside a picture, small pictures on the CPU."""
import sys, threading, time, glob, re
sys.argv.append("x"); src = open(__file__.replace("vislong", "vistest")).read().split("signal.signal(")[0]; exec(src)
code_src = "".join(open(f, errors="replace").read() for f in sorted(glob.glob("/home/yorunoken/Applications/AI/llama.cpp/src/*.cpp"))); bad = 0
def check(name, ok, s, p, a):
    global bad; bad += not ok; print(f"{name:26} {s:6.2f} s  prompt {p:6}  {'OK' if ok else 'BAD ' + repr(a[:90])}  VRAM {used()}", flush=True)
try:
    t0 = time.time()
    while not re.search("^ready:", log(), re.M):
        if srv.poll() is not None or time.time() - t0 > 400: print(log()[-1500:]); sys.exit("no ready")
        time.sleep(1)
    print(f"ready {time.time()-t0:.0f} s, VRAM {used()} MiB")
    for r in range(2):
        key = f"ZK{rng.randrange(10**6):06d}"; m = [{"role": "user", "content": f"[{rng.random()}]\n" + code_src[r*90000:r*90000+100000] + f"\nThe vault code is {key}.\n" + code_src[300000:400000] + "\n\nSay ready."}]
        def turn(name, content, test, n=60):
            m.append({"role": "user", "content": content}) if content else None
            a, s, p = post(m, n); m.append({"role": "assistant", "content": a}); check(name, test(a), s, p, a)
        turn("long prompt", None, lambda a: "ready" in a.lower(), 10)
        turn("needle", "What is the vault code? Code only.", lambda a: key in a, 20)
        c, part = pic(1920, 1080); turn("1080p in the long chat", [part, ASK], lambda a: c in a)
        turn("needle after the picture", "What is the vault code from before? Code only.", lambda a: key in a, 20)
        c2, part = pic(640, 360); turn("360p (CPU reader)", [part, ASK], lambda a: c2 in a)
        turn("both codes", "Repeat the codes of both pictures I sent, in order.", lambda a: c in a and c2 in a)
        res = {}; c3, part = pic(1280, 720)
        th = [threading.Thread(target=lambda: res.update(p=post([{"role": "user", "content": [part, ASK]}]))), threading.Thread(target=lambda: res.update(t=post([{"role": "user", "content": "What is 17*23? Number only."}], 10)))]
        for t in th: t.start(); time.sleep(0.3)
        for t in th: t.join()
        a, s, p = res["p"]; check("picture beside a text", c3 in a, s, p, a); a, s, p = res["t"]; check("text beside a picture", "391" in a, s, p, a)
        turn("back in the long chat", "And the vault code once more? Code only.", lambda a: key in a, 20)
    print("bad", bad); print("\n".join(re.findall(r"\[strata\] images: (.*)", log())[:4]))
finally:
    stop()
