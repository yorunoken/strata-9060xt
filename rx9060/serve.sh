#!/usr/bin/env bash
# Start Strata's server (the installed control component) on an engine binary with the GSQ-RCO IQ3_XXS Qwen4 files.
# usage: serve.sh OUT [engine args...]   env: EXE (default: this fork's gfx1200 build), PORT (8099), CTRL (control dir),
# PROFILE (expert profile, default the model folder's expert-profile-40x256.bin), TRUNK + PACK (another quant's trunk40 view and pack), PLE (the n-gram table, default the model folder's ISTA Q8_0 one; Qwen4-35B-A3B-ngram-BF16.gguf beside it is the exact one; Unsloth's IQ4_NL one was the default before 2026-12-11), VISION=1 (pictures through the installed engine's CPU strata-vision), FOREGROUND=1 (server output to the terminal).
# The arch supplies the public ID qwen4-35b-a3b. Setting model_name to that ID would select the Compact engine.
# Engine env vars (STRATA_*) pass through. Logs: OUT/server.log (unless FOREGROUND), OUT/engine.log; config: OUT/cfg.json.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "$1"); shift
cache_args=(--conversation-spill-mib 0)
cache_dir=${CHAT_CACHE_DIR:-}
engine_args=()
while (( $# )); do
    case "$1" in
        --chat-cache-dir)
            if [[ -z ${2:-} || $2 == -* ]]; then
                echo 'qwen4: --chat-cache-dir requires a directory' >&2
                exit 2
            fi
            cache_dir=$2
            shift 2 ;;
        *) engine_args+=("$1"); shift ;;
    esac
done
if [[ -n $cache_dir ]]; then
    if [[ ${CHAT_CACHE_VARIANT:-gsq-iq3_xxs} != gsq-iq3_xxs ]]; then
        cache_dir+=/$CHAT_CACHE_VARIANT
    fi
    mkdir -p -m 700 -- "$cache_dir"
    cache_dir=$(realpath -e -- "$cache_dir")
    if [[ ! -w $cache_dir || ! -x $cache_dir ]]; then
        printf 'qwen4: cannot write to chat cache directory: %s\n' "$cache_dir" >&2
        exit 1
    fi
    cache_args=(--conversation-spill-dir "$cache_dir" --conversation-spill-persist)
    export STRATA_PARK_OVERSIZE_SPILL=${STRATA_PARK_OVERSIZE_SPILL:-1}
fi
set -- "${cache_args[@]}" "${engine_args[@]}"
mkdir -p "$out"
# CTRL: a private copy of the installed control 0.1.75.0 with this fork's serve/frontend.py and serve/responses.py
# (STRATA_HOIST_CHAT_DIR); the installed component stays as shipped.
CTRL=${CTRL:-$HOME/.local/share/strata-rx9060/control-0.1.75.0}
EXE=${EXE:-$here/../build-gfx1200/strata}
M=$HOME/Documents/Strata/models/qwen4-35b-a3b
PACK=${PACK:-$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs}
TRUNK=${TRUNK:-$M/trunk40-GSQ-IQ3_XXS.gguf}
PLE=${PLE:-$M/Qwen4-35B-A3B-ngram-Q8_0.gguf}
VIS=$HOME/.local/share/strata/components/shapes/q4_lite/engine/0.1.75.1-linux-x86_64-hip-rx9070/strata-vision
"$CTRL/python/bin/python3" -I - "$out" "$EXE" "$M" "$TRUNK" "$PACK" "$PLE" "${PORT:-8099}" "$CTRL" "${VISION:-0}" "$VIS" "${PROFILE:-$M/expert-profile-40x256.bin}" "$@" <<'PY'
import json, os, sys
out, exe, m, trunk, pack, ple, port, ctrl, vision, vis, prof, *extra = sys.argv[1:]
args = ["--pack", pack, "--native", trunk, "--native-dense-gguf", trunk,
        "--ple-gguf", ple,
        "--expert-profile", prof, "--expert-cache", "auto", *extra]
cfg = {"exe": exe, "args": args, "cwd": ctrl, "tokenizer": f"{pack}/tokenizer",
       "arch": "qwen4exp_q4_lite", "log": f"{out}/engine.log", "port": int(port), "thinking": "on", "effort": "high",
       "backend": "hip", "gpu": 0}
if vision == "1":
    vis = os.environ.get("VISION_CPU_EXE") or vis
    cfg["vision"] = {"exe": vis, "mmproj": f"{m}/mmproj-BF16.gguf", "model": trunk, "gpu": False,
                     "max_tokens": 2048, "threads": 6}
    if os.environ.get("VISION_GPU") == "1":   # big pictures: the GPU reader, in VRAM the expert cache lends for the encode only (needs --vram-elastic)
        cfg["vision"].update(exe=os.environ.get("VISION_GPU_EXE") or vis + "-hip", cpu_exe=vis, gpu=True, elastic=True, elastic_release=True,
                             elastic_mib=int(args[args.index("--vram-reserve-mib") + 1]) + 1664,   # the engine counts from 0, and the start's reserve covers the desktop ROCm does not see
                             gpu_min_tokens=int(os.environ.get("VISION_GPU_MIN") or 500))
    if os.environ.get("VIDEO") == "1":   # videos too: needs readers that say VIDEO_PAIR1 (build-q4opt/vision-video), an engine from revision 31 on, and ffmpeg
        cfg["vision"]["video"] = True
    args.append("--vision")   # the server adds it anyway, with a warning each time it builds the engine's arguments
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
