# Minimal GGUF header reader: tensor names, types, shapes, bytes (no data read).
import struct, sys, collections, re
TS = {0:(1,4),1:(1,2),2:(32,18),3:(32,20),6:(32,22),7:(32,24),8:(32,34),9:(32,36),10:(256,84),11:(256,110),12:(256,144),
      13:(256,176),14:(256,210),15:(256,292),16:(256,66),17:(256,74),18:(256,98),19:(256,50),20:(32,18),21:(256,110),
      22:(256,82),23:(256,136),24:(1,1),25:(1,2),26:(1,4),27:(1,8),28:(1,8),29:(256,56),30:(1,2)}
TN = {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",8:"Q8_0",10:"Q2_K",11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",
      16:"IQ2_XXS",17:"IQ2_XS",18:"IQ3_XXS",19:"IQ1_S",20:"IQ4_NL",21:"IQ3_S",22:"IQ2_S",23:"IQ4_XS",29:"IQ1_M",30:"BF16"}
f = open(sys.argv[1], "rb")
def rd(fmt): return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
def rs(): n = rd("Q"); return f.read(n).decode("utf-8", "replace")
SC = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
def rv(t):
    if t in SC: return rd(SC[t])
    if t == 8: return rs()
    if t == 9:
        it, n = rd("I"), rd("Q")
        return [rv(it) for _ in range(n)] if n < 64 else (f"<array {n}>", [rv(it) for _ in range(n)])[0]
    raise ValueError(t)
assert f.read(4) == b"GGUF"; ver = rd("I"); nt, nkv = rd("Q"), rd("Q")
kv = {}
for _ in range(nkv):
    k = rs(); kv[k] = rv(rd("I"))
want = sys.argv[2] if len(sys.argv) > 2 else ""
for k, v in kv.items():
    if any(s in k for s in ("block_count", "embedding_length", "expert", "head_count", "key_length", "value_length",
                            "ssm", "full_attention", "context_length", "feed_forward", "vocab", "hc", "interval")):
        print("kv", k, "=", v if not isinstance(v, list) or len(v) < 50 else f"[{len(v)} items]")
T = []
for _ in range(nt):
    name = rs(); nd = rd("I"); dims = [rd("Q") for _ in range(nd)]; t = rd("I"); rd("Q")
    n = 1
    for d in dims: n *= d
    be, bb = TS.get(t, (1, 0)); T.append((name, TN.get(t, str(t)), dims, n // be * bb))
by = collections.Counter()
for name, t, dims, b in T: by[re.sub(r"blk\.\d+\.", "blk.N.", name)] += b
for name, t, dims, b in T:
    if re.match(r"blk\.(0|3)\.", name) or not name.startswith("blk.") : print(f"{name:42} {t:8} {str(dims):28} {b/1e6:9.2f} MB")
print("total", round(sum(b for *_, b in T) / 1e9, 2), "GB in", len(T), "tensors")
for k, v in by.most_common(40): print(f"  all layers {k:40} {v/1e6:9.1f} MB")
