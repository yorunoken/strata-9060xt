"""Compare two STRATA_HC_TRACE files (last row of `mixed` at every hyper-connection read): per read, the relative L2
difference; printed per layer as the median and max over the prompts.  usage: trcmp.py A.bin B.bin"""
import struct, sys, collections, math
N = 2048
def load(p):
    b = open(p, "rb").read(); rec = 12 + 4 * N; out = []
    for i in range(0, len(b) - rec + 1, rec):
        l, h, t = struct.unpack_from("3i", b, i); out.append((l, h, t, struct.unpack_from(f"{N}f", b, i + 12)))
    return out
a, b = load(sys.argv[1]), load(sys.argv[2])
print(len(a), len(b), "reads")
per = collections.defaultdict(list)
for x, y in zip(a, b):
    assert x[:3] == y[:3], (x[:3], y[:3])
    d = math.sqrt(sum((u - v) ** 2 for u, v in zip(x[3], y[3]))); r = math.sqrt(sum(u * u for u in x[3])) or 1e-30
    per[(x[0], x[1])].append(d / r)
for k in sorted(per):
    v = sorted(per[k])
    if k[0] % 4 == 0 or k[0] >= 36 or k[0] <= 2: print(f"layer {k[0]:2} half {k[1]}  median {v[len(v)//2]:.2e}  max {v[-1]:.2e}")
