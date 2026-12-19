"""Optional full-vocabulary first-token KL on 10,000 identical prompts.

--kl-prompts exports the requests. --kl DIR reads DIR/swift.f32 and DIR/qwen4.f32
(BF16 reference logits, raw little-endian float32, one 248320-wide row per
request in prompts.jsonl order). Use the same Qwen4 template, thinking off.
"""

import hashlib
import json
from pathlib import Path
import tempfile
from rich.progress import Progress

N = 10000
VOCAB = 248320


def prompts(out):
    path = out / "prompts.jsonl"
    if not path.exists():
        text = (Path.home() / "Applications/AI/llama.cpp/qwen4-bench/kld/eval.txt").read_text(
            errors="replace"
        )
        tmp = path.with_suffix(".tmp")
        with tmp.open("w") as f:
            for i in range(N):
                start = i * 37717 % (len(text) - 1024)
                body = dict(
                    messages=[
                        dict(role="user", content=text[start : start + 1024] + "\n\nContinue the text above.")
                    ],
                    temperature=0,
                    max_tokens=1,
                    chat_template_kwargs=dict(enable_thinking=False),
                )
                print(json.dumps(body), file=f)
        tmp.replace(path)
    print(path)
    return path


def compare(out, db, models, session, request_completion, folder):
    import numpy as np

    requests = prompts(out).read_bytes().splitlines()
    if len(requests) != N:
        raise ValueError("Expected 10000 reference prompts")
    db.execute(
        "CREATE TABLE IF NOT EXISTS kl(model TEXT,item INTEGER,divergence REAL,agree INTEGER,PRIMARY KEY(model,item))"
    )
    for m in models:
        path = folder / ("swift.f32" if m.startswith("Swift") else "qwen4.f32")
        if not path.is_file() or path.stat().st_size != N * VOCAB * 4:
            raise ValueError(f"Expected {path} with {N} x {VOCAB} float32 reference logits. See fidelity.py.")
    for m in models:
        path = folder / ("swift.f32" if m.startswith("Swift") else "qwen4.f32")
        key = "kl-" + m
        version = json.dumps(
            [str(path.resolve()), path.stat().st_mtime_ns, hashlib.sha256(b"\n".join(requests)).hexdigest()]
        )
        with db:
            db.execute("INSERT OR IGNORE INTO files VALUES(?,?)", (key, version))
            if db.execute("SELECT version FROM files WHERE path=?", (key,)).fetchone()[0] != version:
                raise ValueError("Reference changed. Use a new --run NAME.")
        ref = np.memmap(path, mode="r", dtype="<f4", shape=(N, VOCAB))
        done = {i for (i,) in db.execute("SELECT item FROM kl WHERE model=?", (m,))}
        if len(done) < N:
            with (
                tempfile.TemporaryDirectory(dir="/dev/shm") as tmp,
                session(m, out, dump=Path(tmp) / "row") as attempt,
                Progress() as progress,
            ):
                task = progress.add_task(m, total=N, completed=len(done))

                def generate(body):
                    for stale in Path(tmp).glob("row.*"):
                        stale.unlink()
                    request_completion(body, 300)

                for i, body in enumerate(requests):
                    if i in done:
                        continue
                    attempt(f"KL #{i + 1}", generate, body)
                    files = list(Path(tmp).glob("row.*"))
                    if len(files) != 1:
                        raise RuntimeError("Expected one first-token logits dump")
                    a = ref[i].astype("float64")
                    b = np.fromfile(files[0], dtype="<f4").astype("float64")
                    files[0].unlink()
                    if len(b) != VOCAB or not np.isfinite(a).all() or not np.isfinite(b).all():
                        raise ValueError("Invalid logits")
                    for x in (a, b):
                        x -= x.max()
                        x -= np.log(np.exp(x).sum())
                    kl = float(np.exp(a) @ (a - b))
                    with db:
                        db.execute(
                            "INSERT INTO kl VALUES(?,?,?,?)", (m, i, kl, int(a.argmax() == b.argmax()))
                        )
                    progress.advance(task)
        kl, agree = db.execute("SELECT avg(divergence),avg(agree) FROM kl WHERE model=?", (m,)).fetchone()
        print(f"{m}  KL {kl:.6f}  top-1 agreement {agree:.2%}")
