"""Writes one tensor's raw bytes from a GGUF file (for headbench).  usage: gguf_tensor.py MODEL.gguf TENSOR OUT"""
import struct, sys
path, want, out = sys.argv[1:4]
f = open(path, "rb")
def u(fmt): return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
def s(): return f.read(u("Q")).decode("utf-8", "replace")
SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
def value(t):
    if t == 8: return s()
    if t == 9:
        et, n = u("I"), u("Q")
        if et == 8:
            for _ in range(n): f.seek(u("Q"), 1)
        else: f.seek(n * SIZE[et], 1)
        return None
    return int.from_bytes(f.read(SIZE[t]), "little")
assert f.read(4) == b"GGUF"
u("I"); nt, nk = u("Q"), u("Q"); align = 32
for _ in range(nk):
    k = s(); v = value(u("I"))
    if k == "general.alignment": align = v
ts = []
for _ in range(nt):
    name = s(); dims = [u("Q") for _ in range(u("I"))]; ts.append((name, dims, u("I"), u("Q")))
base = (f.tell() + align - 1) // align * align
ends = sorted(t[3] for t in ts) + [f.seek(0, 2) - base]
for name, dims, typ, off in ts:
    if name == want:
        n = next(e for e in ends if e > off) - off
        print(name, dims, "type", typ, n, "bytes"); f.seek(base + off)
        with open(out, "wb") as o:
            while n > 0: b = f.read(min(n, 1 << 24)); o.write(b); n -= len(b)
        break
else: sys.exit(want + ": not in this file")
