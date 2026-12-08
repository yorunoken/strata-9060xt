"""Send klsrv.py's prompt I (first token, top-20 logprobs) to a server and print the top 5: klone.py PORT I"""
import http.client, json, math, sys
port, i = int(sys.argv[1]), int(sys.argv[2])
text = open("/home/yorunoken/Applications/AI/llama.cpp/qwen4-bench/kld/eval.txt", errors="replace").read()
n = (800, 3000, 6000)[i % 3] * 3
start = (i * 37717) % max(1, len(text) - n)
body = {"messages": [{"role": "user", "content": text[start:start + n] + "\n\nContinue the text above."}], "max_tokens": 1,
        "temperature": 0, "logprobs": True, "top_logprobs": 20, "chat_template_kwargs": {"enable_thinking": False}}
c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
c.request("POST", "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
lp = json.loads(c.getresponse().read())["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
print(" ".join(f"{e['token']!r}:{math.exp(e['logprob']):.2f}" for e in lp[:5]))
