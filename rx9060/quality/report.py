"""Offline quality report. Read committed samples without holding a lock during rendering."""

from datetime import datetime
import gzip
import json
from pathlib import Path
from statistics import median
import tempfile

import reference


def has_loop(replies):
    # Count non-overlapping chunks that have already occurred in this reply.
    # Requiring a substantial volume avoids short refrains and routine formatting.
    for reply in replies:
        text = reply["choice"]["message"].get("reasoning_content") or ""
        if len(text) < 1024:
            continue
        text = " ".join(text.casefold().split())
        # Overlapping matches catch loops whose period isn't a multiple of 64.
        end = repeated = 0
        seen = set()
        for i in range(0, len(text) - 63):
            chunk = hash(text[i : i + 64])
            if i >= end and chunk in seen:
                end = i + 64
                repeated += 64
                if repeated >= 1024 and repeated >= len(text) * 0.35:
                    return True
            seen.add(chunk)
    return False


def loop_flag(data):
    return data["loop"] if "loop" in data else has_loop(data["replies"])


def token_stats(rows):
    thinking, answers, loops = zip(*rows)
    return median(thinking), round(sum(answers) / len(rows), 1), median(answers), sum(loops)


def question(path):
    try:
        with gzip.open(path) as f:
            case = json.load(f)
    except (OSError, ValueError, EOFError):
        return "Original prompt unavailable."
    prompt = case.get("prompt") or json.dumps(case.get("question"), ensure_ascii=False, indent=2)
    if "system" in case:
        prompt = case["system"] + "\n\n" + prompt
    if len(prompt) > 12000:
        prompt = prompt[:4000] + "\n\n[Long prompt shortened for display]\n\n" + prompt[-4000:]
    return prompt


def results(view, case_path):
    suites = {}
    for s in view.suites:
        models = {}
        prompts = {}
        for model in view.models:
            samples = []
            keys = view.by_suite[model, s]
            for key in keys:
                if key not in view.rows:
                    continue
                q, trial = view.item(s, key[2])
                if q not in prompts:
                    prompts[q] = question(case_path(s, q))
                ok, think, output, cap, _ = view.rows[key]
                raw = view.db.execute(
                    "SELECT reply FROM results WHERE model=? AND suite=? AND item=?", key
                ).fetchone()[0]
                data = json.loads(raw)
                answers = []
                for reply in data["replies"]:
                    msg = reply["choice"]["message"]
                    if msg.get("content"):
                        answers.append(msg["content"])
                    if msg.get("tool_calls"):
                        answers.append(json.dumps(msg["tool_calls"], ensure_ascii=False, indent=2))
                samples.append(
                    dict(
                        q=q,
                        trial=trial,
                        seed=data["replies"][0].get("seed"),
                        ok=ok,
                        think=think,
                        answer=output - think,
                        cap=cap,
                        loop=loop_flag(data),
                        id=data.get("id"),
                        detail=data.get("detail"),
                        text="\n\n".join(answers),
                    )
                )
            limit = view.spec[s][1]
            base, _, quant, _ = reference.comparison(model, s, None)
            models[model] = dict(samples=samples, target=len(keys), limit=limit, base=base, quant=quant)
        suites[s] = dict(models=models, prompts=prompts)
    return suites


def write(view, out, case_path):
    if not any(k in view.rows for k in view.plan):
        raise ValueError("No saved answers for this selection.")
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = out / "report.html"
    template = Path(__file__).with_name("report.html").read_text()
    payload = dict(
        run=out.name,
        date=datetime.now().astimezone().strftime("%d %b %Y · %H:%M %Z"),
        suites=results(view, case_path),
    )
    # Never let model output terminate the data element, even in a file opened locally.
    with tempfile.NamedTemporaryFile("w", dir=out, delete=False) as f:
        tmp = Path(f.name)
        try:
            before, after = template.split("<!--DATA-->")
            f.write(before)
            for chunk in json.JSONEncoder(ensure_ascii=False, separators=(",", ":")).iterencode(payload):
                f.write(chunk.replace("<", "\\u003c"))
            f.write(after)
            f.flush()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return path
