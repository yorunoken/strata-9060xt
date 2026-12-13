# Per-window time split of a rocprofv3 kernel trace: queue busy, union busy, idle gaps, categories.
import csv, sys, collections, re
rows = list(csv.DictReader(open(sys.argv[1])))
end = max(int(x["End_Timestamp"]) for x in rows)
W = sorted((x for x in rows if int(x["Start_Timestamp"]) >= end - 6e9), key=lambda x: int(x["Start_Timestamp"]))
def nm(x):
    n = re.sub(r"strata::kernels::|\(anonymous namespace\)::|^void ", "", x["Kernel_Name"]); return n[:n.find("(")] if "(" in n else n
lm = [x for x in W if ("Q6KTraits" in x["Kernel_Name"] and "native_mmvq_multi_kernel" in x["Kernel_Name"] or "native_q6_k_mmvq_kernel" in x["Kernel_Name"]) and int(x["End_Timestamp"]) - int(x["Start_Timestamp"]) > 900e3]
nwin = len(lm); t0, t1 = int(W[0]["Start_Timestamp"]), max(int(x["End_Timestamp"]) for x in W)
span = (t1 - t0) / 1e6
print(f"windows {nwin} in {span/1e3:.2f} s: {span/nwin:.2f} ms a window under the tracer")
def union(iv):
    tot, cur_s, cur_e = 0, None, None
    for s, e in sorted(iv):
        if cur_e is None or s > cur_e:
            if cur_e is not None: tot += cur_e - cur_s
            cur_s, cur_e = s, e
        else: cur_e = max(cur_e, e)
    if cur_e is not None: tot += cur_e - cur_s
    return tot
byq = collections.defaultdict(list)
for x in W: byq[x["Queue_Id"]].append((int(x["Start_Timestamp"]), int(x["End_Timestamp"])))
for q, iv in sorted(byq.items()): print(f"queue {q}: busy {union(iv)/1e6/nwin:6.2f} ms a window, {len(iv)/nwin:6.1f} kernels a window")
allv = [iv for v in byq.values() for iv in v]
ub = union(allv) / 1e6 / nwin
print(f"GPU busy (union) {ub:.2f} ms a window, idle {span/nwin - ub:.2f} ms")
# idle gaps on the union timeline
gaps = []; cur_e = None; prev = None
for x in W:
    s, e = int(x["Start_Timestamp"]), int(x["End_Timestamp"])
    if cur_e is not None and s > cur_e: gaps.append(((s - cur_e) / 1e3, prev, nm(x)))
    if cur_e is None or e > cur_e: cur_e, prev = e, nm(x)
h = collections.Counter()
for g, _, _ in gaps:
    h["<5us" if g < 5 else "5-20us" if g < 20 else "20-100us" if g < 100 else "100-500us" if g < 500 else ">=500us"] += g
print("idle by gap size (ms a window):", {k: round(v / 1e3 / nwin, 3) for k, v in h.items()})
big = collections.Counter(); bign = collections.Counter()
for g, a, b in gaps:
    if g >= 20: big[(a[:48], b[:48])] += g; bign[(a[:48], b[:48])] += 1
print("largest idle gaps by the kernels around them (ms a window, count a window):")
for (a, b), v in big.most_common(10): print(f"  {v/1e3/nwin:6.3f}  {bign[(a,b)]/nwin:5.2f}  after {a}  before {b}")
cat = collections.Counter()
rules = [("LM head (verify)", lambda n, x: ("Q6KTraits" in x["Kernel_Name"] and "native_mmvq_multi_kernel" in n or n.startswith("native_q6_k_mmvq_kernel")) and int(x["End_Timestamp"]) - int(x["Start_Timestamp"]) > 900e3),
         ("drafter (queue 5)", lambda n, x: x["Queue_Id"] == "5"),
         ("MoE gate-up", lambda n, x: n.startswith("native_gu_fused") or "gu_" in n and "moe" in n),
         ("MoE down", lambda n, x: n.startswith("native_down")),
         ("hc gr_*", lambda n, x: n.startswith("gr_")),
         ("attention + QSA", lambda n, x: n.startswith(("attn_", "block_scores", "block_topk", "qsa", "combine_k", "kv_", "rope", "native_rope"))),
         ("GDN", lambda n, x: n.startswith("gdn")),
         ("dense mmvq", lambda n, x: "mmvq" in n or "mmvf" in n or "iq4_xs" in n),
         ("routing / moe glue", lambda n, x: n.startswith(("route", "moe", "native_router", "topk", "router"))),
        ]
other = collections.Counter()
for x in W:
    n = nm(x); d = int(x["End_Timestamp"]) - int(x["Start_Timestamp"])
    for c, f in rules:
        if f(n, x): cat[c] += d; break
    else: cat["other"] += d; other[n[:60]] += d
print("kernel time by part (ms a window, sum of durations):")
for c, v in cat.most_common(): print(f"  {v/1e6/nwin:6.2f}  {c}")
print("top 'other':", [(n, round(v/1e6/nwin, 3)) for n, v in other.most_common(8)])
