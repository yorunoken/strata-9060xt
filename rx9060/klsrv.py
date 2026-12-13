"""First-token top-20 logprobs for 24 prompts (slices of the KLD eval text, 800-6000 tokens): klsrv.py PORT OUT.json;
klsrv.py --cmp REF.json TEST.json -> KL over the reference's top 20 (a token the test lacks takes the test's 20th logprob) and top-1 agreement."""
import http.client, json, math, sys
if sys.argv[1] == "--cmp":
    a, b = json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
    kls, top = [], 0
    for x, y in zip(a, b):
        floor = min(y.values())
        q = {t: y.get(t, floor) for t in x}           # both renormalized over the reference's top 20
        zx, zy = math.log(sum(math.exp(v) for v in x.values())), math.log(sum(math.exp(v) for v in q.values()))
        kls.append(sum(math.exp(v - zx) * ((v - zx) - (q[t] - zy)) for t, v in x.items()))
        top += max(x, key=x.get) == max(y, key=y.get)
    kls.sort()
    print(f"prompts {len(kls)}  KL mean {sum(kls) / len(kls):.5f}  median {kls[len(kls) // 2]:.5f}  max {kls[-1]:.5f}  top1 {top}/{len(kls)}")
    sys.exit()
port, out = int(sys.argv[1]), sys.argv[2]
text = open("/home/yorunoken/Applications/AI/llama.cpp/qwen4-bench/kld/eval.txt", errors="replace").read()
res = []
for i in range(24):
    n = (800, 3000, 6000)[i % 3] * 3            # ~3 chars a token
    start = (i * 37717) % max(1, len(text) - n)
    body = {"messages": [{"role": "user", "content": text[start:start + n] + "\n\nContinue the text above."}], "max_tokens": 1,
            "temperature": 0, "logprobs": True, "top_logprobs": 20, "chat_template_kwargs": {"enable_thinking": False}}
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    d = json.loads(c.getresponse().read())
    lp = d["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    res.append({e["token"]: e["logprob"] for e in lp})
json.dump(res, open(out, "w"))
print(len(res), "prompts")
