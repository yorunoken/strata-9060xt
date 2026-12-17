"""Start the bundled Qwen4 engine and local chat on Windows."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

CONTROL = Path(__file__).resolve().parent
ENGINE = CONTROL.parent / "engine"
MODEL = CONTROL.parent / "models" / "swift-iq3-xxs"
sys.path.insert(0, str(CONTROL))

from serve.server_parts.engines import parse_hip_devices
from strata_control import acquisition, transfer

SHARD = "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
TABLE = "Qwen4-35B-A3B-ngram-BF16.gguf"
FILES = (
    (SHARD, "ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/e7d39139c8de44ba535ae9b10c56bfa34870f160/",
     15_537_914_080, "f16bc2bd2fec98d1b9157920e7d02cd7aa7aa5f6d7fa950d97e5a02ca3ec1a8c"),
    (TABLE, "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/57c1c9fe6aeb68330d48cbe970f17e514896ba88/ngram/",
     40_960_917_696, "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49"),
)


def prepare():
    required = ["trunk.gguf", "pack/native_experts.txt", "pack/tokenizer/vocab.json", "pack/index.txt",
                "pack/dense.bin", "mtp/experts.bin", "mtp/experts.txt", "mtp/dense.bin", "mtp/dense.txt", TABLE]
    ready = MODEL / "prepared"
    if ready.exists() and all((MODEL / name).is_file() for name in required):
        return
    acquisition.require("Qwen4 model files")
    if os.environ.get("STRATA_OFFLINE") == "1":
        raise RuntimeError("Turn off offline mode to download Qwen4 for the first time.")
    missing = []
    remaining = 20_000_000_000
    for name, repo, size, digest in FILES:
        target = MODEL / name
        if target.is_file() and target.stat().st_size == size:
            continue
        part = MODEL / (name + ".part")
        missing.append((target, part, repo, size, digest))
        partial_size = part.stat().st_size if part.exists() else 0
        remaining += size - (partial_size if partial_size <= size else 0)
    if shutil.disk_usage(MODEL).free < remaining:
        raise RuntimeError(f"Qwen4 needs {remaining / 1e9:.1f} GB of free space on {MODEL.drive} to finish setup.")
    print(f"Qwen4 needs about 80 GB on this drive, including a 56.5 GB download from Hugging Face.\n{MODEL}")
    if input("Download and prepare Qwen4 here? [y/N] ").strip().lower() not in ("y", "yes"):
        sys.exit(0)
    ready.unlink(missing_ok=True)
    for target, part, repo, size, digest in missing:
        name = target.name
        print(f"Downloading {name}")
        transfer.download("https://huggingface.co/" + repo + name, part, size=size, sha256=digest,
                          what=name, say=print, progress=lambda n, total: print(
                              f"\r{n / 1e9:.2f} / {total / 1e9:.2f} GB" if n < total else "\rChecking SHA-256...   ",
                              end="", flush=True))
        part.replace(target)
        print(" OK")
    for tool, source, output, extra in (
        ("qwen4_split_gguf", SHARD, "trunk.gguf", []),
        ("iq_pack", "trunk.gguf", "pack", ["--compat-bf16"]),
        ("qwen4_mtp_rt", SHARD, "mtp", ["--experts", "native"]),
    ):
        print(f"Preparing {output}...", flush=True)
        subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", CONTROL / "tools" / (tool + ".py"),
                        "--gguf", MODEL / source, "--out", MODEL / output, *extra], check=True)
    if not all((MODEL / name).is_file() for name in required):
        raise RuntimeError("Model preparation did not finish. Reopen Strata to retry.")
    ready.touch()


def config(arch):
    env = {"STRATA_Q4_ARCH": "1", "STRATA_SPEC_PROB": "1", "STRATA_SPEC_PROB_GATE": "top",
           "STRATA_CACHE_ROOT_SYSTEM": "1", "STRATA_CACHE_MESSAGE_BOUNDARY": "1"}
    if arch == "gfx1200":
        env.update(STRATA_MMVQ_FLAT="1", STRATA_EXPERTS_FLAT="1", STRATA_HEAD_SCREEN="2",
                   STRATA_PF_W11_V2="1", STRATA_VERIFY_ASYNC_LAUNCH="1")
    args = ["--pack", MODEL / "pack", "--native", MODEL / "trunk.gguf", "--native-dense-gguf", MODEL / "trunk.gguf",
            "--ple-gguf", MODEL / TABLE, "--expert-profile", CONTROL / "data/expert-profile-trace.bin",
            "--expert-cache", "auto", "--kv", "int8", "--max-context", "65536", "--kv-resident", "32768",
            "--prefill", "4096", "--mtp", MODEL / "mtp", "--mtp-window", "8192", "--spec", "3",
            "--spec-min-p", "0.25", "--mtp-q4", "all", "--mtp-draft-vocab", CONTROL / "data/draft_vocab_en.bin",
            "--conversation-spill-mib", "0"]
    return {"exe": str(ENGINE / "strata.exe"), "cwd": str(CONTROL), "backend": "hip", "env": env,
            "lib_dirs": [str(ENGINE / "rocm/bin")], "arch": "qwen4exp_q4_lite", "args": list(map(str, args)),
            "tokenizer": str(MODEL / "pack/tokenizer"), "log": str(MODEL / "engine.log"),
            "thinking": "on", "effort": "high"}


def main():
    import msvcrt
    from serve import server

    arch, = json.loads((ENGINE / "BUILD.json").read_text(encoding="utf-8"))["archs"]
    cfg = config(arch)
    MODEL.mkdir(parents=True, exist_ok=True)
    with (MODEL / "session.lock").open("w") as lock:
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise RuntimeError("Strata is already open. Check the other Strata window.") from None
        print("Checking your Radeon...", flush=True)
        probe = subprocess.run([ENGINE / "strata-device.exe", "--list-devices"], cwd=ENGINE, capture_output=True,
                               env={**os.environ, "PATH": cfg["lib_dirs"][0] + os.pathsep + os.environ["PATH"]},
                               text=True, errors="replace", timeout=60)
        cards = parse_hip_devices(probe.stdout)
        card = next((d for d in cards if d["arch"] == arch and not d["cannot_run"] and d["vram_gb"] >= 15), None)
        if probe.returncode or not card:
            print(probe.stdout, probe.stderr)
            raise RuntimeError("No compatible 16 GB Radeon found. Check the installer name and your AMD driver.")
        cfg["hip_ordinal"] = card["index"]
        prepare()
        path = MODEL / "config.json"
        path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return server.main(["--engine", "strata", "--config", str(path), "--host", "127.0.0.1", "--port", "8080", "--open"])


if __name__ == "__main__":
    try:
        result = main()
    except KeyboardInterrupt:
        sys.exit(0)
    except (Exception, SystemExit) as error:
        if isinstance(error, SystemExit) and not error.code:
            sys.exit(0)
        print(f"Strata could not start. {error}")
        result = 1
    if result:
        input("Press Enter to close this window.")
    sys.exit(result)
