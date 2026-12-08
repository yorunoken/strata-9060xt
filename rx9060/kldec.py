"""Decode-path quality check: greedy replies with top-20 logprobs at every generated token, for changes that only act
while decoding (prefill-only KL, klsrv.py, cannot see them).
  kldec.py PORT OUT.json             12 prompts x 200 tokens, thinking off, temperature 0
  kldec.py --cmp REF.json TEST.json  per-token KL over the reference's top 20 while both replies are still the same text
                                     (after the first different token the contexts differ), and where they part."""
import http.client, json, math, sys


def kl(x, y):
    floor = min(y.values())
    q = {t: y.get(t, floor) for t in x}          # both renormalized over the reference's top 20
    zx, zy = math.log(sum(math.exp(v) for v in x.values())), math.log(sum(math.exp(v) for v in q.values()))
    return sum(math.exp(v - zx) * ((v - zx) - (q[t] - zy)) for t, v in x.items())


if sys.argv[1] == "--cmp":
    a, b = json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
    kls, parts, same = [], [], 0
    for ra, rb in zip(a, b):
        n = min(len(ra), len(rb))
        k = 0
        while k < n and ra[k]["tok"] == rb[k]["tok"]:
            kls.append(kl(ra[k]["top"], rb[k]["top"]))
            k += 1
        if k < n:
            kls.append(kl(ra[k]["top"], rb[k]["top"]))   # the token where they part still shares its context
            parts.append(k)
        else:
            same += 1
    kls.sort()
    print(f"replies {len(a)}  same text {same}  parted at {sorted(parts)}  tokens compared {len(kls)}  "
          f"KL mean {sum(kls) / len(kls):.5f}  p99 {kls[int(len(kls) * 0.99)]:.4f}  max {kls[-1]:.4f}")
    sys.exit()

port, out = int(sys.argv[1]), sys.argv[2]
text = open("/home/yorunoken/Applications/AI/llama.cpp/qwen4-bench/kld/eval.txt", errors="replace").read()
asks = ["Explain how a hash map handles collisions.", "Write a C function that reverses a linked list.",
        "What are the trade-offs between SQLite and PostgreSQL for a small app?",
        "Summarize the causes of the French Revolution.", "Give me a bash one-liner to find the 10 largest files under a directory, and explain it.",
        "How does TCP congestion control work?"]
prompts = asks + [text[(i * 37717) % (len(text) - 6000):][:3000] + "\n\nContinue the text above." for i in range(6)]
res = []
for p in prompts:
    body = {"messages": [{"role": "user", "content": p}], "max_tokens": 200, "temperature": 0, "logprobs": True,
            "top_logprobs": 20, "chat_template_kwargs": {"enable_thinking": False}}
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    d = json.loads(c.getresponse().read())
    res.append([{"tok": e["token"], "top": {t["token"]: t["logprob"] for t in e["top_logprobs"]}}
                for e in d["choices"][0]["logprobs"]["content"]])
json.dump(res, open(out, "w"))
print(len(res), "replies,", sum(len(r) for r in res), "tokens")
