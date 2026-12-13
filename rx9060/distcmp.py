"""Two arms' sampled replies (sbench.py's dist suite): is there a difference in distribution?  usage: distcmp.py RUN_A RUN_B
For each prompt and each length k (1, 2, 3, 5 words) the total variation distance between the arms' first-k-word prefixes, and how often a
random split of the pooled replies gives as much (2,000 shuffles).  A wrong accept rule shows as a small p; fair arms give p spread over 0..1."""
import collections, json, random, sys
A, B = (json.load(open(f"{d}/dist.json")) for d in sys.argv[1:3])
rnd = random.Random(1)
def tv(x, y):
    c, d = collections.Counter(x), collections.Counter(y)
    return sum(abs(c[k] / len(x) - d[k] / len(y)) for k in c.keys() | d.keys()) / 2
ps = []
for q in A:
    for k in (1, 2, 3, 5):
        a, b = ([" ".join(t.split()[:k]) for t in X[q]] for X in (A, B))
        t, pool, n = tv(a, b), a + b, 0
        for _ in range(2000):
            rnd.shuffle(pool); n += tv(pool[:len(a)], pool[len(a):]) >= t - 1e-12
        ps.append((n + 1) / 2001)
        print(f"{q[:36]:36} first {k} words: {len(set(pool)):3} kinds, distance {t:.3f}, p {ps[-1]:.3f}")
print(f"smallest p {min(ps):.3f} of {len(ps)} (Bonferroni limit at 5%: {0.05 / len(ps):.4f})")
