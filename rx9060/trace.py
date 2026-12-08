"""Send the profile corpus (tools/bench/profile_corpus.json) to a running server, thinking on and off, for a routing trace.
usage: trace.py PORT [MAX_TOKENS]"""
import http.client, json, sys, os
port = int(sys.argv[1]); mt = int(sys.argv[2]) if len(sys.argv) > 2 else 300
corpus = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../tools/bench/profile_corpus.json")))
for think in (True, False):
    for i, c in enumerate(corpus):
        body = {"messages": [{"role": "user", "content": c["p"]}], "max_tokens": mt, "temperature": 0.7,
                "chat_template_kwargs": {"enable_thinking": think}}
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
        conn.request("POST", "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = conn.getresponse(); d = json.loads(r.read())
        u = d.get("usage", {})
        print(f"{'think' if think else 'plain'} {i:2d} {c['d']:10} {r.status} gen {u.get('completion_tokens')}", flush=True)
