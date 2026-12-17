"""Exercise the installed launcher from the install directory on a GPU-less Windows runner."""
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path.cwd() / "control"))
import launch
from serve import server

arch, = json.loads((launch.ENGINE / "BUILD.json").read_text())["archs"]
for tool in ("qwen4_split_gguf", "iq_pack", "qwen4_mtp_rt"):
    subprocess.run([sys.executable, "-I", "-B", launch.CONTROL / "tools" / (tool + ".py"), "--help"],
                   check=True, stdout=subprocess.DEVNULL)

probe = subprocess.CompletedProcess([], 0, f"device 1: Radeon\n  arch {arch}, 15.9 GiB, wave32\n", "")
with patch.object(launch.subprocess, "run", return_value=probe), patch.object(launch, "prepare"), \
     patch.object(server, "main", return_value=0) as start:
    assert launch.main() == 0
    argv, = start.call_args.args
    assert argv[argv.index("--host") + 1] == "127.0.0.1" and "--open" in argv
    cfg = json.loads(Path(argv[argv.index("--config") + 1]).read_text())
    assert cfg["hip_ordinal"] == 1
    assert Path(cfg["exe"]) == Path.cwd() / "engine/strata.exe"
    assert Path(cfg["lib_dirs"][0]).is_dir()
    assert ("STRATA_MMVQ_FLAT" in cfg["env"]) == (arch == "gfx1200")
args = server.engine_args(cfg, announce=False)
assert "--mtp" in args and "--native" in args
for flag in ("--expert-profile", "--mtp-draft-vocab"):
    assert Path(args[args.index(flag) + 1]).is_file()
print("Windows launcher OK", arch)
