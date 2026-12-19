#!/home/yorunoken/Applications/AI/EvalScope/.venv/bin/python
"""Run the local Qwen4 comparison. Ctrl+C pauses, the same command resumes."""

import argparse, contextlib, csv, fcntl, gzip, http.client, json, os
from pathlib import Path
import random, re, signal, socket, sqlite3, subprocess, sys, time
from datetime import datetime, timedelta
from rich.console import Console, Group
from rich.live import Live
from rich.table import Table
from rich.text import Text

HERE = Path(__file__).resolve().parent
DATA = Path.home() / ".local/share/qwen4-quality"
OUT = Path.home() / "Documents/Strata/quality"
ROOT = Path.home() / "Documents/Strata"
MODEL = ROOT / "models/qwen4-35b-a3b"
ENGINE = HERE.parents[1] / "build-q4opt/strata.rx32"
CTRL = Path.home() / ".local/share/strata-rx9060/control-0.1.75.0-video"
PORT = 8098
MODELS = {
    "Swift-XXS": "swift-iq3_xxs",
    "Swift-S": "swift-iq3_s",
}
# Fixed case IDs, maximum generated tokens per call, initial seconds per case for ETA.
# Start with rounded Swift-XXS timings where available. LCB has 20 medium and 20 hard.
AIME_PASSES = 3
SUITES = {
    "IFEval": (range(1, 51), 8192, 13),
    "IFBench": (range(1, 51), 8192, 25),
    "GPQA": (range(1, 101), 16384, 19),
    "AIME": (range(1, 31), 32768, 59),
    "LCB": ((*range(1, 40), 41), 24576, 18),
    "BFCL": (range(1, 51), 8192, 90),
    "R32k": (range(1, 11), 1024, 13),
}
sys.path.insert(0, str(HERE))
import reference
import report


sys.path.insert(0, str(DATA / "lib"))
os.environ.update(NLTK_DATA=str(DATA / "nltk"), OPENBLAS_NUM_THREADS="1", HF_HUB_OFFLINE="1")
console = Console()
clock = time.monotonic


def weights(model):
    slug = MODELS[model]
    return ROOT / "packs" / ("qwen4-35b-a3b-" + slug), MODEL / f"trunk40-{slug.upper()}.gguf"


def item(s, i):
    if s == "AIME":
        trial, q = divmod(i - 1, len(SUITES[s][0]))
        return q + 1, trial + 1
    return i, 1


def label(s, i):
    q, trial = item(s, i)
    return f"#{q} · pass {trial}/{AIME_PASSES}" if s == "AIME" else f"#{q}"


def case_path(s, i):
    q, _ = item(s, i)
    return DATA / "cases" / f"{s}-{q:02}.json.gz"


def sandbox(worker):
    cmd = [
        "bwrap",
        "--unshare-all",
        "--new-session",
        "--die-with-parent",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib",
        "/lib64",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--ro-bind",
        HERE / (worker + ".py"),
        "/job.py",
        "--clearenv",
        "--setenv",
        "OPENBLAS_NUM_THREADS",
        "1",
    ]
    if worker == "grade":
        cmd += ["--ro-bind", DATA / "testing_util.py", "/testing_util.py"]
    else:
        cmd += ["--ro-bind", DATA / "lib", "/bench"]
    return cmd + ["/usr/bin/python", "-IB", "/job.py"]


def score(s, r, text):
    if s in ("IFEval", "IFBench"):
        if s == "IFEval":
            from evalscope.benchmarks.ifeval import utils as checker
        else:
            from evalscope.benchmarks.ifbench import evaluation_lib as checker
        metrics = checker.process_results(r, [text])
        return bool(metrics["prompt_level_strict"]), metrics
    if s == "LCB":
        from evalscope.benchmarks.live_code_bench.extract_utils import extract_code_generation

        code = extract_code_generation(text)
        if not code.strip():
            return False, "missing code block"
        try:
            p = subprocess.run(
                sandbox("grade"),
                input=json.dumps([r["tests"], code]),
                text=True,
                capture_output=True,
                timeout=100,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
        if not p.stdout.startswith("READY\n"):
            raise RuntimeError("Python grader startup failed " + p.stderr[-500:])
        return p.returncode == 0 and p.stdout.endswith("\nPASS\n"), r["difficulty"]
    if s.startswith("R"):
        return r["answer"].lower() in text.lower(), r["answer"]
    pattern = r"[A-D]" if s == "GPQA" else r"\d{1,3}"
    cleaned = re.sub(r"\\(?:text|mathrm|mathbf)\{([^{}]+)\}", r"\1", text)
    matches = re.findall(r"\\boxed\{\s*(" + pattern + r")\s*\}", cleaned)
    if not matches:
        matches = re.findall(r"(?i)(?:^|\n|answer\s*(?:is|:)\s*)[\s*$]*(%s)[.*$\s]*$" % pattern, cleaned)
    ans = matches[-1].upper() if matches else ""
    if ans and s.startswith("AIME"):
        ans = str(int(ans))
    return ans == r["answer"], {"expected": r["answer"], "parsed": ans}


def bfcl(r, ask):
    with subprocess.Popen(sandbox("bf"), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:

        def send(obj):
            print(json.dumps(obj), file=p.stdin, flush=True)

        def receive():
            line = p.stdout.readline()
            if not line:
                raise RuntimeError("BFCL worker exited before scoring")
            return json.loads(line)

        try:
            send(r)
            history = []
            for turn, msgs in enumerate(r["question"]):
                history.extend(msgs)
                for step in range(20):
                    msg = ask(history, r["tools"], f"turn {turn + 1}/{len(r['question'])} · step {step + 1}")
                    history.append(msg)
                    calls = msg.get("tool_calls")
                    if not calls:
                        break
                    send([turn, [c["function"] for c in calls]])
                    results = receive()
                    if results is None:
                        return False, "invalid call"
                    for c, out in zip(calls, results, strict=True):
                        history.append(dict(role="tool", tool_call_id=c["id"], content=out))
                else:
                    return False, "step limit"
            send("check")
            return receive()
        finally:
            p.stdin.close()


class EngineFailure(RuntimeError):
    """Only launch failures and interrupted inference requests are retryable."""


def request_completion(body, timeout):
    try:
        with contextlib.closing(http.client.HTTPConnection("127.0.0.1", PORT, timeout=timeout)) as conn:
            conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
            response = conn.getresponse()
            raw = response.read()
    except (ConnectionError, TimeoutError, http.client.IncompleteRead) as exc:
        raise EngineFailure(str(exc)) from exc
    if response.status != 200:
        error = EngineFailure if response.status == 503 else RuntimeError
        raise error(f"HTTP {response.status} {raw[:400]!r}")
    return json.loads(raw)


def evaluate(s, i, view):
    random.seed(9060 + i)
    with gzip.open(case_path(s, i)) as f:
        r = json.load(f)
    replies = []

    def ask(messages, tools=None, stage="answering"):
        view.stage = stage
        request = dict(
            messages=messages,
            max_tokens=SUITES[s][1],
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            seed=9060 + i + 1000 * len(replies),
            reasoning_effort="high",
        )
        if tools:
            request["tools"] = tools
        data = request_completion(json.dumps(request).encode(), 1800)
        choice = data["choices"][0]
        if choice["finish_reason"] not in ("stop", "length", "tool_calls"):
            raise RuntimeError(str(choice["finish_reason"]))
        usage = data["usage"]
        if not usage["completion_tokens"] and choice["finish_reason"] != "stop":
            raise RuntimeError("Empty generation")
        replies.append(dict(choice=choice, usage=usage, seed=request["seed"]))
        return choice["message"]

    if s == "BFCL":
        passed, detail = bfcl(r, ask)
    else:
        messages = [dict(role="user", content=r["prompt"])]
        if "system" in r:
            messages.insert(0, dict(role="system", content=r["system"]))
        msg = ask(messages)
        view.stage = "grading"
        passed, detail = score(s, r, msg.get("content") or "")
    thinking = sum(a["usage"]["completion_tokens_details"]["reasoning_tokens"] for a in replies)
    output = sum(a["usage"]["completion_tokens"] for a in replies)
    capped = any(a["choice"]["finish_reason"] == "length" for a in replies)
    return (
        passed,
        thinking,
        output,
        capped,
        json.dumps(
            dict(
                id=r.get("id", r.get("key")),
                detail=detail,
                replies=replies,
                loop=report.has_loop(replies),
            )
        ),
    )


def launch_args(model, state):
    pack, trunk = weights(model)
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        in ("HOME", "USER", "PATH", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS", "LANG", "LD_LIBRARY_PATH")
    }
    env.update(
        STATE=str(state),
        PORT=str(PORT),
        CTRL=str(CTRL),
        EXE=str(ENGINE),
        PACK=str(pack),
        TRUNK=str(trunk),
        VISION="0",
        VIDEO="0",
        FOREGROUND="1",
        CHAT_CACHE_DIR="",
        CONV_CACHE_MIB="0",
        CTX="262144",
        PLE=str(MODEL / "Qwen4-35B-A3B-ngram-BF16.gguf"),
        STRATA_ARENA_PIN_GIB="6",
    )
    args = [
        HERE.parent / "run-qwen4-strata.sh",
        "--swift",
        "--iq3s" if model.endswith("-S") else "--iq3xxs",
        "--prefill",
        "4096",
        "--ple-row-cache",
        "131072",
    ]
    return args, env


@contextlib.contextmanager
def server(model, dump=None, folder=None):
    state = (folder or OUT) / model
    state.mkdir(exist_ok=True)
    log = state / "server.log"
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", PORT))
    for path in Path("/proc").glob("[0-9]*/exe"):
        try:
            exe = path.readlink().name
        except OSError:
            continue
        if exe.startswith("strata.rx") or exe == "llama-server":
            raise RuntimeError(f"{exe} is already running, leaving it alone.")
    args, env = launch_args(model, state)
    if dump is not None:
        env["STRATA_DUMP_FIRST_LOGITS"] = str(dump)
    p = None
    try:
        with log.open("w") as f:
            p = subprocess.Popen(args, env=env, start_new_session=True, stdout=f, stderr=subprocess.STDOUT)
        for _ in range(600):
            if p.poll() is not None:
                raise EngineFailure(f"{model} failed to start. See {log}")
            if re.search(r"^ready:", log.read_text(errors="replace"), re.M):
                break
            time.sleep(1)
        else:
            raise EngineFailure(f"Model load timeout. See {log}")
        cfg = json.loads((state / "cfg.json").read_text())
        for flag, key in [("--pack", "PACK"), ("--native", "TRUNK"), ("--native-dense-gguf", "TRUNK")]:
            if cfg["args"][cfg["args"].index(flag) + 1] != env[key]:
                raise RuntimeError(f"Wrong {flag} for {model}")
        if cfg["port"] != PORT or cfg["exe"] != env["EXE"]:
            raise RuntimeError("Launcher configuration mismatch")
        yield
    finally:
        if p is not None:
            # A second interrupt during teardown must not leave the engine running.
            signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
            old = signal.pthread_sigmask(signal.SIG_BLOCK, signals)
            try:
                shutdown(p)
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, old)


def shutdown(p):
    with contextlib.suppress(ProcessLookupError):
        os.killpg(p.pid, signal.SIGTERM)
    try:
        p.wait(timeout=65)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGKILL)
        p.wait()
    for _ in range(50):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", PORT)) != 0:
                break
        time.sleep(0.2)
    else:
        raise RuntimeError(f"Port {PORT} still in use after shutdown")


@contextlib.contextmanager
def session(model, folder, dump=None, view=None):
    # Keep one server per model. Recreate the whole case (including BFCL state)
    # on failure, before any score is written. Never retry graders or interrupts.
    with contextlib.ExitStack() as stack:
        loaded = False

        def attempt(label, operation, *args):
            nonlocal loaded
            for retry in range(3):
                try:
                    if not loaded:
                        if view:
                            view.stage = "loading model"
                        stack.enter_context(server(model, dump=dump, folder=folder))
                        loaded = True
                    if view:
                        view.since = clock()
                    return operation(*args)
                except EngineFailure as exc:
                    stack.close()
                    loaded = False
                    if retry == 2:
                        raise RuntimeError(f"{model} {label} failed after 2 retries: {exc}") from exc
                    message = f"{model} {label} · restarting {retry + 1}/2 · {str(exc)[:100]}"
                    if view:
                        view.last = message
                    console.print(Text(message, "yellow"))
                    log = folder / model / "server.log"
                    if log.exists():
                        log.replace(log.with_name(f"retry-{retry + 1}.log"))
                    time.sleep(2 ** (retry + 1))

        yield attempt


def duration(seconds):
    h, r = divmod(int(seconds), 3600)
    m, s = divmod(r, 60)
    if h >= 24:
        return f"{h // 24}d {h % 24:02}h {m:02}m"
    return f"{h:d}h {m:02}m" if h else f"{m:d}m {s:02}s"


class Progress:
    item = staticmethod(item)

    def __init__(self, models, suites, limit, db, folder):
        self.db, self.folder = db, folder
        self.name = "Standard · high"
        self.spec = SUITES
        self.models = models
        self.suites = suites
        self.plan = []
        self.by_suite = {}
        for m in models:
            for s in suites:
                ids = SUITES[s][0]
                passes = AIME_PASSES if s == "AIME" else 1
                # The stride must stay fixed across --limit changes and restarts.
                keys = [(m, s, t * len(ids) + i) for t in range(passes) for i in ids[:limit]]
                self.by_suite[m, s] = keys
                self.plan.extend(keys)
        self.rows = {
            r[:3]: r[3:]
            for r in db.execute("SELECT model,suite,item,pass,think,output,capped,seconds FROM results")
        }
        self.start = self.since = clock()
        self.current = None
        self.stage = "Saved results"
        self.last = ""
        self.loops = {}

    def stats(self, m, s):
        rows = [self.rows[k] for k in self.by_suite[m, s] if k in self.rows]
        n = len(rows)
        ok, think, out, cap, secs = map(sum, zip((0, 0, 0, 0, 0), *rows))
        return n, ok, think, out, cap, secs

    def table(self):
        rows = self.rows.copy()
        done = sum(k in rows for k in self.plan)
        total = len(self.plan)
        table = Table(padding=(0, 1), box=None, collapse_padding=True, header_style="bold cyan")
        table.add_column("High")
        for s in self.suites:
            table.add_column(s.replace("IFEval", "IFE").replace("IFBench", "IFB"), justify="right")
        table.add_column("Done", justify="right")
        table.add_column("Caps", justify="right")
        eta = 0
        for m in self.models:
            cells = []
            count = caps = 0
            for s in self.suites:
                n, ok, _, _, cap, secs = self.stats(m, s)
                target = len(self.by_suite[m, s])
                count += n
                caps += cap
                samples = [v[-1] for k, v in rows.items() if k[1] == s]
                mean = secs / n if n >= 3 else (sum(samples) + 3 * SUITES[s][2]) / (len(samples) + 3)
                eta += (target - n) * mean
                cells.append(
                    Text(
                        f"{ok}/{n}" if n else "·", style="green" if n == target else "yellow" if n else "dim"
                    )
                )
            table.add_row(
                m,
                *cells,
                str(count),
                str(caps),
                style="bold" if self.current and m == self.current[0] else "",
            )
        return table, done, total, eta


def render(view):
    table, done, total, eta = view.table()
    finish = (datetime.now() + timedelta(seconds=eta)).strftime("%d %b %H:%M")
    width = min(40, max(12, console.width - 42))
    filled = width * done // total
    lines = [
        Text(
            f"Qwen4 quality   {done}/{total}   {100 * done / total:.1f}%   "
            + "━" * filled
            + "·" * (width - filled),
            "bold cyan",
        ),
        Text(f"Session {duration(clock() - view.start)}   Est. left {duration(eta)}   Finish ~{finish}"),
    ]
    lines.append(table)
    lines.append(Text("Correct / scored · Caps = token limit · AIME 3 passes, others 1", "dim"))
    if view.current:
        m, s, i = view.current
        n, ok, think, out, cap, _ = view.stats(m, s)
        lines.append(
            Text(
                f"{view.name}   {m}   {s} {label(s, i)}   {view.stage}   {duration(clock() - view.since)}",
                "bold",
            )
        )
        if n:
            lines.append(
                Text(
                    f"{ok}/{n} correct ({100 * ok / n:.1f}%)   Avg {think / n:,.0f} thinking / "
                    f"{(out - think) / n:,.0f} answer   {cap} capped"
                )
            )
        if view.last:
            lines.append(Text(view.last))
    elif done < total:
        m, s, i = next(k for k in view.plan if k not in view.rows)
        lines.append(Text(f"Next pending   {view.name}   {m}   {s} {label(s, i)}", "bold"))
    if done < total:
        lines.append(Text("Ctrl+C to pause · Repeat command to resume · qwen4-quality --status", "dim"))
    else:
        lines.append(Text("Selected cases complete", "bold green"))
    suites = [view.current[1]] if view.current else view.suites
    compared = [s for s in suites if s in reference.BASE]
    if compared:
        lines.append(
            Text("Published scores for context only · different samples and settings · Δ in pp", "dim")
        )
        lines.extend(reference.dashboard(view, s) for s in compared)
    return Group(*lines)


def export(view):
    db = view.db
    groups = {}
    for key, row in view.rows.items():
        if key not in view.loops:
            reply = db.execute(
                "SELECT reply FROM results WHERE model=? AND suite=? AND item=?", key
            ).fetchone()[0]
            view.loops[key] = report.loop_flag(json.loads(reply))
        groups.setdefault(key[:2], []).append((row[1], row[2] - row[1], view.loops[key]))
    tmp = view.folder / "summary.tmp"
    with tmp.open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model",
                "suite",
                "correct",
                "scored",
                "accuracy_pct",
                "capped",
                "mean_reasoning_tokens",
                "total_reasoning_tokens_per_success",
                "mean_completion_tokens",
                "seconds",
                "median_reasoning_tokens",
                "mean_answer_tokens",
                "median_answer_tokens",
                "possible_loops",
                "bf16_pct",
                "delta_bf16_pp",
                "published_quant_pct",
                "delta_quant_pp",
                "questions",
                "target_draws",
                "status",
            ]
        )
        for row in db.execute("""SELECT model,suite,sum(pass),count(*),round(100.0*avg(pass),2),
            sum(capped),round(avg(think),1),round(1.0*sum(think)/nullif(sum(pass),0),1),
            round(avg(output),1),round(sum(seconds),1) FROM results GROUP BY model,suite"""):
            row += report.token_stats(groups[row[:2]])
            m, s, ok, n = row[:4]
            target = len(SUITES[s][0]) * (AIME_PASSES if s == "AIME" else 1)
            questions = len({item(s, i)[0] for model, suite, i in view.rows if (model, suite) == (m, s)})
            row += (
                *reference.comparison(m, s, 100 * ok / n),
                questions,
                target,
                "complete" if n == target else "partial",
            )
            writer.writerow(row)
    tmp.replace(view.folder / "summary.csv")


def preflight(view):
    paths = [
        ENGINE,
        HERE.parent / "run-qwen4-strata.sh",
        HERE.parent / "serve.sh",
        CTRL / "serve/server.py",
        CTRL / "python/bin/python3",
        MODEL / "Qwen4-35B-A3B-ngram-BF16.gguf",
        MODEL / "expert-profile-trace.bin",
        MODEL / "mtp-rt-gsq-native-20261207/dense.bin",
        HERE.parents[1] / "terminal/data/draft_vocab_en.bin",
    ]
    for m in view.models:
        pack, trunk = weights(m)
        paths.extend(
            [
                trunk,
                pack / "dense.bin",
                pack / "index.txt",
                pack / "native_experts.txt",
                pack / "tokenizer/vocab.json",
            ]
        )
    if "LCB" in view.suites:
        paths.extend([DATA / "testing_util.py", HERE / "grade.py", Path("/usr/bin/bwrap")])
    if "BFCL" in view.suites:
        paths.extend([DATA / "lib/bfcl_eval/__init__.py", HERE / "bf.py", Path("/usr/bin/bwrap")])
    paths.extend({case_path(s, i) for _, s, i in view.plan})
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise RuntimeError("Missing files: " + ", ".join(missing[:5]))
    if any(s in view.suites for s in ["IFEval", "IFBench", "LCB"]):
        from evalscope.benchmarks.ifeval import utils  # noqa: F401
        from evalscope.benchmarks.ifbench import evaluation_lib  # noqa: F401
    if "LCB" in view.suites:
        from evalscope.benchmarks.live_code_bench import extract_utils  # noqa: F401
    # Never silently combine different model files or case sets after a restart.
    files = paths + [HERE / "run.py"]
    return {str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in files}


def combined_summary(view):
    tmp = OUT / "combined.tmp"
    with tmp.open("w") as f, (view.folder / "summary.csv").open() as src:
        writer = csv.writer(f)
        rows = csv.reader(src)
        writer.writerow(["profile", *next(rows)])
        for row in rows:
            writer.writerow([view.name, *row])
    tmp.replace(OUT / "combined.csv")


def check_files(view):
    db = view.db
    versions = preflight(view)
    with db:
        for path, version in versions.items():
            # These prior versions have compatible scoring and case IDs.
            if path == str(HERE / "run.py"):
                db.execute(
                    "UPDATE files SET version=? WHERE path=? AND version IN (?,?,?,?)",
                    (
                        json.dumps(version),
                        path,
                        "[22969, 1797214327808600553]",
                        "[27449, 1797215672587664631]",
                        "[31069, 1797215874019230209]",
                        "[34283, 1797216623811675824]",
                    ),
                )
            db.execute("INSERT OR IGNORE INTO files VALUES(?,?)", (path, json.dumps(version)))
            if db.execute("SELECT version FROM files WHERE path=?", (path,)).fetchone()[0] != json.dumps(
                version
            ):
                raise RuntimeError(f"{path} changed. Choose a fresh --run NAME to keep scores comparable.")


def run(view):
    console.print("Checking weights, datasets and graders…")
    pending = [k for k in view.plan if k not in view.rows]
    if pending:
        check_files(view)
    export(view)
    combined_summary(view)
    db = view.db
    live = (
        Live(
            get_renderable=lambda: render(view),
            console=console,
            refresh_per_second=1,
            vertical_overflow="ellipsis",
            transient=True,
        )
        if console.is_terminal
        else contextlib.nullcontext()
    )
    with live:
        for m in view.models:
            todo = [k for k in pending if k[0] == m]
            if not todo:
                continue
            view.current = todo[0]
            view.since = clock()
            view.stage = "loading model"
            if not console.is_terminal:
                print("Loading", m, flush=True)
            with session(m, view.folder, view=view) as attempt:
                for key in todo:
                    _, s, i = key
                    view.current = key
                    view.since = clock()
                    case = f"{s} {label(s, i)}"
                    ok, think, out, cap, reply = attempt(case, evaluate, s, i, view)
                    row = (int(ok), think, out, int(cap), clock() - view.since)
                    with db:
                        db.execute("INSERT INTO results VALUES(?,?,?,?,?,?,?,?,?)", (*key, *row, reply))
                    view.rows[key] = row
                    export(view)
                    combined_summary(view)
                    flags = (" · capped" if cap else "") + (" · possible loop" if view.loops[key] else "")
                    view.last = f"Last  {case}  {'PASS' if ok else 'FAIL'}{flags}  {think:,} thinking / {out - think:,} answer  {duration(row[-1])}"
                    if not console.is_terminal:
                        print(m, view.last, flush=True)
                view.stage = "stopping server"
        view.current = None
    console.print(render(view))


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--suites", nargs="+", choices=SUITES, help="restrict to named suites")
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="at most N distinct questions per suite, AIME runs three passes",
    )
    parser.add_argument("--run", default="main", help="separate result set, default main")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--status", action="store_true", help="display saved scores only")
    mode.add_argument(
        "--report", action="store_true", help="build offline HTML from saved results, even during a run"
    )
    mode.add_argument(
        "--kl-prompts", action="store_true", help="export 10,000 requests for BF16 references, no inference"
    )
    mode.add_argument(
        "--kl",
        type=Path,
        metavar="DIR",
        help="optional KL and top-1 using matching reference logits (see fidelity.py)",
    )
    args = parser.parse_args()
    readonly = args.status or args.report
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run) or args.limit < 1:
        parser.error("Invalid run name or limit")
    if args.run == "reference":
        parser.error("Reserved run name")
    OUT = OUT / args.run
    if not readonly:
        OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock = (DATA / "run.lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another qwen4-quality run is active.")
    if args.kl_prompts:
        from fidelity import prompts

        prompts(OUT)
        return
    models = list(dict.fromkeys(args.models))
    suites = list(dict.fromkeys(args.suites or SUITES))
    path = OUT / "results.sqlite"
    preview = readonly and not path.exists()
    source = ":memory:" if preview else (f"file:{path}?mode=ro" if readonly else path)
    with contextlib.closing(sqlite3.connect(source, uri=readonly)) as db:
        if preview or not readonly:
            db.executescript("""CREATE TABLE IF NOT EXISTS results(model TEXT,suite TEXT,item INTEGER,
            pass INTEGER,think INTEGER,output INTEGER,capped INTEGER,seconds REAL,reply TEXT,
            PRIMARY KEY(model,suite,item));
            CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY,version TEXT);""")
        view = Progress(models, suites, args.limit, db, OUT)
        if args.kl:
            from fidelity import compare

            compare(OUT, db, models, session, request_completion, args.kl)
        elif args.status:
            console.print(render(view))
        else:
            if not args.report:
                run(view)
            print("Offline report", report.write(view, OUT, case_path))
        print(view.name, view.folder)


def stop(*_):
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)
    raise KeyboardInterrupt


if __name__ == "__main__":
    os.umask(0o077)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    try:
        main()
    except KeyboardInterrupt:
        print("\nPaused. Completed cases saved. Repeat your command to resume.")
        sys.exit(130)
    except Exception as e:
        print(
            f"\nStopped: {e}\nCompleted cases saved in {OUT}. Repeat your command to resume.", file=sys.stderr
        )
        sys.exit(1)
