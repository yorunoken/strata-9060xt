"""Build an rt/ drafter directory (--mtp) from a fine-tuned Qwen4 MTP head in safetensors, with the routed experts in
Q4_K (the format of this fork's GGUF-native drafter, mtp-rt-gsq-native-*), or over an existing rt/ directory.

    mtp_head_native.py --safetensors mtp-coding-head.safetensors --ggml /path/libggml-base.so --out DIR
    mtp_head_native.py --safetensors mtp_head.safetensors --base BASE_RT_DIR --out DIR     (a head without experts)

The dense tensors are written with the names, kinds and order of BASE's dense.txt (default: the current drafter), so the
engine sees the same layout. Norms get +1.0 (Hugging Face stores them zero-centred, the engine applies w itself).
Drafts are verified by the target: a drafter moves speed, never the output distribution."""
import argparse, ctypes, json, shutil, struct
from pathlib import Path
import numpy as np

MAP = {"pre_fc_norm_embedding.weight": "mtp.pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight": "mtp.pre_fc_norm_hidden.weight",
       "fc_embedding.weight": "mtp.fc_embedding.weight", "fc_hidden.weight": "mtp.fc_hidden.weight"}
def hf(name): return MAP.get(name) or ("mtp." + name if name.startswith("hyper_connection_mixer.") else "mtp.layers.0." + name)

class SF:
    def __init__(self, p):
        self.f = open(p, "rb"); n = struct.unpack("<Q", self.f.read(8))[0]
        self.h = json.loads(self.f.read(n)); self.base = 8 + n; self.h.pop("__metadata__", None)
    def __contains__(self, k): return k in self.h
    def get(self, k):
        m = self.h[k]; a, b = m["data_offsets"]; self.f.seek(self.base + a); raw = self.f.read(b - a)
        if m["dtype"] == "BF16": x = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif m["dtype"] == "F32": x = np.frombuffer(raw, np.float32)
        elif m["dtype"] == "F16": x = np.frombuffer(raw, np.float16).astype(np.float32)
        else: raise SystemExit(f"{k}: dtype {m['dtype']}")
        if not np.isfinite(x).all(): raise SystemExit(f"{k}: non-finite values")
        return x.reshape(m["shape"])

def q8_0(x):
    b = x.reshape(-1, 32); am = np.abs(b).max(1); d = am / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1), 0)
    q = b * inv[:, None]; q = np.sign(q) * np.floor(np.abs(q) + 0.5)   # ggml's roundf
    out = np.zeros(len(b), np.dtype([("d", "<f2"), ("q", "i1", 32)])); out["d"] = d; out["q"] = q.astype(np.int8)
    return out.tobytes()
def bf16(x):
    u = np.ascontiguousarray(x, np.float32).view(np.uint32); return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16).tobytes()

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--safetensors", required=True); ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ggml"); a = ap.parse_args()
    sf, base, out = SF(a.safetensors), Path(a.base), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dense = bytearray((base / "dense.bin").read_bytes()); changed = 0
    for line in (base / "dense.txt").read_text().splitlines():
        name, kind, rows, cols, off, n = line.split(); rows, cols, off, n = int(rows), int(cols), int(off), int(n); k = hf(name)
        if k not in sf: print("kept from base:", name); continue
        x = sf.get(k)
        if x.size != rows * cols: raise SystemExit(f"{name}: {x.shape} is not {rows} x {cols}")
        raw = (np.ascontiguousarray(x, np.float32) + np.float32(1)).tobytes() if kind == "f32" else q8_0(x) if kind == "q8_0" else bf16(x)
        if len(raw) != n: raise SystemExit(f"{name}: {len(raw)} bytes, not {n}")
        old = bytes(dense[off:off + n]); changed += old != raw
        if kind == "bf16":   # how far the head moved from the base, a check that the mapping is right
            o = (np.frombuffer(old, np.uint16).astype(np.uint32) << 16).view(np.float32); y = x.ravel()
            print(f"{name:58} cos to base {float(o @ y / (np.linalg.norm(o) * np.linalg.norm(y))):.5f}")
        elif kind == "f32":
            o = np.frombuffer(old, np.float32); print(f"{name:58} mean {float(np.frombuffer(raw, np.float32).mean()):.4f} (base {float(o.mean()):.4f})")
        dense[off:off + n] = raw
    (out / "dense.bin").write_bytes(dense); shutil.copy(base / "dense.txt", out / "dense.txt"); shutil.copy(base / "experts.txt", out / "experts.txt")
    gu, dn = "mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.down_proj"
    if gu not in sf:
        print("experts: kept from base"); (out / "experts.bin").unlink(missing_ok=True); (out / "experts.bin").hardlink_to(base / "experts.bin")
    else:
        g = ctypes.CDLL(a.ggml); g.ggml_quantize_chunk.restype = ctypes.c_size_t
        g.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int64] * 3 + [ctypes.c_void_p]
        def q4k(x):
            x = np.ascontiguousarray(x, np.float32); buf = ctypes.create_string_buffer(x.size // 256 * 144)
            n = g.ggml_quantize_chunk(12, x.ctypes.data, buf, 0, x.shape[0], x.shape[1], None); return buf.raw[:n]
        G, D = sf.get(gu), sf.get(dn); NE, FF = D.shape[0], D.shape[2]
        with open(out / "experts.bin", "wb") as f:
            for e in range(NE):
                b = q4k(G[e, :FF]) + q4k(G[e, FF:]) + q4k(D[e]); assert len(b) == 1769472; f.write(b)
    print("dense tensors changed:", changed)
main()
