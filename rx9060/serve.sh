#!/usr/bin/env bash
# Start Strata's server (the installed control component) on an engine binary with the GSQ-RCO IQ3_XXS Qwen4 files.
# usage: serve.sh OUT [engine args...]   env: EXE (default: this fork's gfx1200 build), PORT (8099), CTRL (control dir),
# PROFILE (expert profile, default the model folder's expert-profile-40x256.bin), TRUNK + PACK (another quant's trunk40 view and pack), VISION=1 (pictures through the installed engine's CPU strata-vision), FOREGROUND=1 (server output to the terminal).
# The arch supplies the public ID qwen4-35b-a3b. Setting model_name to that ID would select the Compact engine.
# Engine env vars (STRATA_*) pass through. Logs: OUT/server.log (unless FOREGROUND), OUT/engine.log; config: OUT/cfg.json.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "$1"); shift
cache_args=(--conversation-spill-mib 0)
engine_args=()
while (( $# )); do
    case "$1" in
        --chat-cache-dir)
            if [[ -z ${2:-} || $2 == -* ]]; then
                echo 'qwen4: --chat-cache-dir requires a directory' >&2
                exit 2
            fi
            mkdir -p -m 700 -- "$2"
            cache_dir=$(realpath -e -- "$2")
            if [[ ! -w $cache_dir || ! -x $cache_dir ]]; then
                printf 'qwen4: cannot write to chat cache directory: %s\n' "$cache_dir" >&2
                exit 1
            fi
            cache_args=(--conversation-spill-dir "$cache_dir" --conversation-spill-persist)
            export STRATA_PARK_OVERSIZE_SPILL=${STRATA_PARK_OVERSIZE_SPILL:-1}
            shift 2 ;;
        *) engine_args+=("$1"); shift ;;
    esac
done
set -- "${cache_args[@]}" "${engine_args[@]}"
mkdir -p "$out"
# CTRL: a private copy of the installed control 0.1.75.0 with this fork's serve/frontend.py and serve/responses.py
# (STRATA_HOIST_CHAT_DIR); the installed component stays as shipped.
CTRL=${CTRL:-$HOME/.local/share/strata-rx9060/control-0.1.75.0}
EXE=${EXE:-$here/../build-gfx1200/strata}
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
PACK=${PACK:-$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs}
TRUNK=${TRUNK:-$M/trunk40-GSQ-IQ3_XXS.gguf}
VIS=$HOME/.local/share/strata/components/shapes/q4_lite/engine/0.1.75.1-linux-x86_64-hip-rx9070/strata-vision
"$CTRL/python/bin/python3" -I - "$out" "$EXE" "$M" "$TRUNK" "$PACK" "${PORT:-8099}" "$CTRL" "${VISION:-0}" "$VIS" "${PROFILE:-$M/expert-profile-40x256.bin}" "$@" <<'PY'
import json, sys
out, exe, m, trunk, pack, port, ctrl, vision, vis, prof, *extra = sys.argv[1:]
args = ["--pack", pack, "--native", trunk, "--native-dense-gguf", trunk,
        "--ple-gguf", f"{m}/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
        "--expert-profile", prof, "--expert-cache", "auto", *extra]
cfg = {"exe": exe, "args": args, "cwd": ctrl, "tokenizer": f"{pack}/tokenizer",
       "arch": "qwen4exp_q4_lite", "log": f"{out}/engine.log", "port": int(port), "thinking": "on", "effort": "high",
       "backend": "hip", "gpu": 0}
if vision == "1":
    cfg["vision"] = {"exe": vis, "mmproj": f"{m}/mmproj-BF16.gguf", "model": trunk, "gpu": False,
                     "max_tokens": 300, "threads": 6}
    args.append("--vision")   # the server adds it anyway, with a warning each time it builds the engine's arguments
import os
if os.environ.get("DF2_CONFIG") == "1":   # run-qwen4-strata.sh DRAFTER=dflash2: the server's own route for a pack it does not pin (strata_control/drafting.py
    # custom_pack: it adds --draft dflash2 --draft-model --draft-fallback none --draft-tap; hand-set --spec / --draft-conf go in user_args, over its defaults)
    cfg["drafting"] = "dflash2"
    cfg["dflash2"] = {"pack": os.environ["DF2_PACK"], "family": "qwen4", "tap": "block-input"}
    cfg["user_args"] = os.environ.get("DF2_USER_ARGS", "").split()
if os.environ.get("REASONING_LOOP_RECOVERY"):   # the server's #728 loop guard: stop | recover | wrap (the launcher sets wrap)
    cfg["reasoning_loop_recovery"] = os.environ["REASONING_LOOP_RECOVERY"]
json.dump(cfg, open(f"{out}/cfg.json", "w"), indent=1)
PY
echo "$EXE $*" > "$out/cmd.txt"
[ -n "${FOREGROUND:-}" ] && exec "$CTRL/python/bin/python3" "$CTRL/serve/server.py" --engine strata --config "$out/cfg.json" --port "${PORT:-8099}"
exec "$CTRL/python/bin/python3" "$CTRL/serve/server.py" --engine strata --config "$out/cfg.json" --port "${PORT:-8099}" > "$out/server.log" 2>&1
