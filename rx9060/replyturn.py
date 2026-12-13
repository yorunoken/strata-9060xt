"""replyturn.py PORT OUT LABEL [ROUNDS]: a 25k chat, then rounds of a ~500-token reply and a ~1,700-token tool-like message (what a reply does to the next prompt read)."""
import glob, http.client, json, re, secrets, sys, time
port, out, label = int(sys.argv[1]), sys.argv[2], sys.argv[3]; rounds = int(sys.argv[4]) if len(sys.argv) > 4 else 10
src = "".join(open(f, errors="replace").read() for f in sorted(glob.glob("/home/yorunoken/Applications/AI/llama.cpp/src/*.cpp")))
msgs = [{"role": "system", "content": f"[{secrets.token_hex(8)}]\n" + src[:85000]}]; res = []
for r in range(rounds + 1):
    msgs.append({"role": "user", "content": ("" if r == 0 else "Tool output:\n" + src[200000 + r * 5600: 205600 + r * 5600]) + "\n\nExplain what this code does in about 400 words."})
    t0 = time.time(); c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": msgs, "max_tokens": 500, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}).encode(), {"Content-Type": "application/json"})
    msgs.append({"role": "assistant", "content": json.loads(c.getresponse().read())["choices"][0]["message"]["content"]}); time.sleep(0.2)
    m = re.findall(r"request prompt \d+ cached (\d+) output (\d+) prompt_read (\d+) ms.*?prefill ([\d.]+) tok/s decode ([\d.]+)", open(out + "/server.log", errors="ignore").read())[-1]; res.append((int(m[2]), float(m[3]), float(m[4]), t0))
med = lambda v: sorted(v)[len(v) // 2]
print(label, "cold", res[0][1], "| turns prefill", " ".join(f"{x[1]:.0f}" for x in res[1:]), f"| median {med([x[1] for x in res[1:]]):.0f} t/s {med([x[0] for x in res[1:]])} ms, decode {med([x[2] for x in res[1:]]):.1f}", flush=True)
open(out + "/turns.json", "w").write(json.dumps(res))
