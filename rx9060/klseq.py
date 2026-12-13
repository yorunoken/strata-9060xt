"""Top-20 logprobs at every generated position, prompt end and decode: klseq.py PORT OUT.json [PROMPTS] [TOKENS]
(default 48 prompts of 800-6000 tokens from the KLD eval text, 32 greedy tokens each, thinking off).
klseq.py --cmp REF.json TEST.json: KL over the reference's top 20 (as klsrv.py) and top-1 agreement at every position
where both runs had the same context: position 0 (the prompt's last token, prefill path) and the decode positions up to
and including the first one where the chosen tokens differ (after it the two texts are different contexts)."""
import http.client, json, math, sys


def kl(x, y):
    floor = min(y.values())
    q = {t: y.get(t, floor) for t in x}   # both renormalized over the reference's top 20
    zx, zy = math.log(sum(math.exp(v) for v in x.values())), math.log(sum(math.exp(v) for v in q.values()))
    return sum(math.exp(v - zx) * ((v - zx) - (q[t] - zy)) for t, v in x.items())


def pct(a, p):
    return a[min(len(a) - 1, int(p * len(a)))]


if sys.argv[1] == "--cmp":
    a, b = json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
    first, dec, top0, topd, same = [], [], 0, 0, 0
    for ra, rb in zip(a, b):
        for i, (pa, pb) in enumerate(zip(ra, rb)):
            k = kl(pa["top"], pb["top"])
            agree = max(pa["top"], key=pa["top"].get) == max(pb["top"], key=pb["top"].get)
            if i == 0:
                first.append(k); top0 += agree
            else:
                dec.append(k); topd += agree
            if pa["tok"] != pb["tok"]:
                break
        else:
            same += len(ra) == len(rb)
    allk = sorted(first + dec)
    first.sort(); dec.sort()
    n = len(allk)
    print(f"positions {n} (first {len(first)}, decode {len(dec)})  KL mean {sum(allk) / n:.5f}  median {pct(allk, .5):.5f}  "
          f"p99 {pct(allk, .99):.4f}  max {allk[-1]:.4f}  top1 {100 * (top0 + topd) / n:.2f}%")
    print(f"  first token: KL mean {sum(first) / len(first):.5f}  top1 {top0}/{len(first)};  decode: KL mean "
          f"{sum(dec) / max(1, len(dec)):.5f}  top1 {topd}/{len(dec)};  whole replies identical {same}/{len(a)}")
    sys.exit()
port, out = int(sys.argv[1]), sys.argv[2]
n_prompts = int(sys.argv[3]) if len(sys.argv) > 3 else 48
n_tok = int(sys.argv[4]) if len(sys.argv) > 4 else 32
text = open("/home/yorunoken/Applications/AI/llama.cpp/qwen4-bench/kld/eval.txt", errors="replace").read()
res = []
for i in range(n_prompts):
    n = (800, 3000, 6000)[i % 3] * 3            # ~3 chars a token
    start = (i * 37717) % max(1, len(text) - n)
    body = {"messages": [{"role": "user", "content": text[start:start + n] + "\n\nContinue the text above."}],
            "max_tokens": n_tok, "temperature": 0, "logprobs": True, "top_logprobs": 20,
            "chat_template_kwargs": {"enable_thinking": False}}
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    d = json.loads(c.getresponse().read())
    res.append([{"tok": e["token"], "top": {t["token"]: t["logprob"] for t in e["top_logprobs"]}}
                for e in d["choices"][0]["logprobs"]["content"]])
json.dump(res, open(out, "w"))
print(len(res), "prompts,", sum(len(r) for r in res), "positions")
