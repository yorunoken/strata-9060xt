"""KL(ref || test) per dumped row of two --dump-logits files (int32 n_vocab, n_rows; then float32 rows): mean, p99, max, top-1 agreement."""
import sys
import numpy as np
def load(p):
    h = np.fromfile(p, dtype=np.int32, count=2)
    return np.fromfile(p, dtype=np.float32, offset=8).reshape(int(h[1]), int(h[0]))
a, b = load(sys.argv[1]), load(sys.argv[2])
n = min(len(a), len(b))
a, b = a[:n].astype(np.float64), b[:n].astype(np.float64)
la = a - a.max(1, keepdims=True); la -= np.log(np.exp(la).sum(1, keepdims=True))
lb = b - b.max(1, keepdims=True); lb -= np.log(np.exp(lb).sum(1, keepdims=True))
kl = (np.exp(la) * (la - lb)).sum(1)
print(f"rows {n}  KL mean {kl.mean():.5f}  p99 {np.percentile(kl, 99):.5f}  max {kl.max():.5f}  top1 {100 * (a.argmax(1) == b.argmax(1)).mean():.1f}%")
