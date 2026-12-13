"""Rank (layer, expert) pairs by routed frequency in --dump-routing traces and write an STRP v1 profile (40 x 256).
usage: mkprof.py OUT.bin TRACE...   Records: int32 layer, int32 k, k int32 ids, k float weights."""
import struct, sys
from collections import Counter
NL, NE = 40, 256
cnt = Counter(); recs = 0
for path in sys.argv[2:]:
    b = open(path, "rb").read(); o = 0
    while o + 8 <= len(b):
        l, k = struct.unpack_from("<ii", b, o); o += 8
        ids = struct.unpack_from(f"<{k}i", b, o); o += 8 * k
        if 0 <= l < NL:
            for e in ids:
                if 0 <= e < NE: cnt[(l, e)] += 1
        recs += 1
ranked = [p for p, _ in cnt.most_common()]
seen = set(ranked)
rest = [(l, e) for e in range(NE) for l in range(NL) if (l, e) not in seen]
ranked += rest
table = [[-1] * NE for _ in range(NL)]
for s, (l, e) in enumerate(ranked): table[l][e] = s
with open(sys.argv[1], "wb") as f:
    f.write(b"STRP" + struct.pack("<5I", 1, NL, NE, len(ranked), len(ranked)))
    for l, e in ranked: f.write(struct.pack("<HH", l, e))
    for l in range(NL): f.write(struct.pack(f"<{NE}i", *table[l]))
tot = sum(cnt.values())
for n in (4096, 5000, 5600, 6400, 7000):
    print(f"top {n} pairs cover {100 * sum(c for _, c in cnt.most_common(n)) / tot:.1f}% of {tot} routings")
print(f"{recs} records, {len(cnt)} pairs seen, wrote {sys.argv[1]}")
