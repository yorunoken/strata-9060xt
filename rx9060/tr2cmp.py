"""Compare two STRATA_HC_TRACE2 files array by array: relative L2 difference (16-bit arrays read as FP16; act16 as
BF16) and the share of elements that differ.  usage: tr2cmp.py A.bin B.bin"""
import struct, sys
import numpy as np
def load(p):
    b = open(p, "rb").read(); i = 0; out = []
    while i < len(b):
        name = b[i:i + 16].split(b"\0")[0].decode(); kind, n = struct.unpack_from("2q", b, i + 16); i += 32
        es = 4 if kind == 0 else 2; raw = np.frombuffer(b, dtype=np.uint8, count=n * es, offset=i); i += n * es
        if kind == 0: v = raw.view(np.float32).astype(np.float64)
        elif kind == 1: v = raw.view(np.float16).astype(np.float64)
        else: v = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        out.append((name, v, raw))
    return out
for (na, a, ra), (nb, b, rb) in zip(load(sys.argv[1]), load(sys.argv[2])):
    ok = np.isfinite(a) & np.isfinite(b)
    rel = np.linalg.norm((a - b)[ok]) / max(np.linalg.norm(a[ok]), 1e-30)
    print(f"{na:9} n {a.size:9}  rel L2 {rel:.3e}  differing {np.mean(ra != rb) * 100:.4f}% of bytes  nonfinite {np.sum(~ok)}")
