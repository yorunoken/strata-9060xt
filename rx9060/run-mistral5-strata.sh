#!/usr/bin/env bash
set -euo pipefail
root=$(dirname "$(dirname "$(readlink -f "$0")")")
model=${MODEL:-$HOME/Models/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/NemoChonk-Nano-95B-A7B-Compact.strata}
out=${XDG_STATE_HOME:-$HOME/.local/state}/strata-rx9060/mistral5
python=${PYTHON:-$root/build-nano/venv/bin/python}
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}
export NCX_KV_Q8=${NCX_KV_Q8:-1}
export NCX_FIXED_HOT=${NCX_FIXED_HOT:-1}
export NCX_PIN_CACHE=${NCX_PIN_CACHE:-1}
export NCX_FIT_PINNED=1
export NCX_DIRECT_EXPERTS=${NCX_DIRECT_EXPERTS:-1}
export NCX_REUSE_SCRATCH=${NCX_REUSE_SCRATCH:-1}
export NCX_IO_THREADS=${NCX_IO_THREADS:-8}
export NCX_PP_CHUNK=${NCX_PP_CHUNK:-4096}
export MTP=${MTP:-0}
if [[ $MTP == 1 ]]; then
    export NCX_PP_FRAC=${NCX_PP_FRAC:-0.95}
    export NCX_PP_STAGE=${NCX_PP_STAGE:-0}
fi
mkdir -p "$out"
"$python" -I - "$root" "$model" "$out" <<'PY'
import json, os, sys
from pathlib import Path
root, model, out = map(Path, sys.argv[1:])
available = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                 if line.startswith("MemAvailable:")) / 2**20
cap = float(os.environ.get("PIN_GIB", "16"))
if not 10 <= cap <= 16:
    sys.exit("PIN_GIB must be between 10 and 16.")
reserve = 8.25
if available < 10 + reserve:
    sys.exit(f"Mistral 5 needs {10 + reserve:g} GiB available to start safely ({available:.1f} GiB available).")
ram = min(cap, int((available - reserve) * 4) / 4)
print(f"Mistral 5: up to {ram:g} GiB for pinned experts, {available:.1f} GiB available before launch.")
cfg = {
    "exe": str(root / "build-nano/strata-nemochonk"), "cwd": str(root / "terminal"),
    "arch": "nemochonk", "backend": "hip", "gpu": 0, "model_name": "nemochonk-compact",
    "args": ["--model", str(model.resolve()), "--ctx", "262144"],
    "user_args": ["--vram-gib", "12.75", "--ram-gib", str(ram)],
    "tokenizer": str(model.resolve().parent / "tokenizer-serve"), "log": str(out / "engine.log"),
}
if os.environ["MTP"] == "1":
    cfg["nemochonk_dmtp5"] = str(model.resolve().with_name("NemoChonk-Nano-95B-A7B-DMTP5.strata"))
    cfg["user_args"][1] = "12.25"
(out / "cfg.json").write_text(json.dumps(cfg, indent=2))
PY
exec systemd-run --user --scope --quiet --collect -p MemorySwapMax=0 -- \
    "$python" "$root/terminal/serve/server.py" --engine strata --config "$out/cfg.json" --host 127.0.0.1 --port "${PORT:-8099}"
