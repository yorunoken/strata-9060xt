#!/usr/bin/env bash
# Start Strata from this checkout or a packaged Control directory.
# Usage: serve.sh OUT [engine args...]. See rx9060/README.md.
# The arch supplies the public ID qwen4-35b-a3b. Setting model_name to that ID would select the Compact engine.
# Engine env vars (STRATA_*) pass through. Logs: OUT/server.log (unless FOREGROUND), OUT/engine.log; config: OUT/cfg.json.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath -m "$1"); shift
cache_args=(--conversation-spill-mib 0)
cache_dir=${CHAT_CACHE_DIR:-}
clean_cache=0
engine_args=()
while (( $# )); do
    case "$1" in
        --clean-cache) clean_cache=1; shift ;;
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
if [[ -n $cache_dir && ${CHAT_CACHE_VARIANT:-gsq-iq3_xxs} != gsq-iq3_xxs ]]; then
    cache_dir+=/$CHAT_CACHE_VARIANT
fi
if (( clean_cache )); then
    if (( ${#engine_args[@]} )); then
        echo 'qwen4: use --clean-cache with only model, quant and --chat-cache-dir options' >&2
        exit 2
    fi
    if [[ -z $cache_dir ]]; then
        echo 'qwen4: RAM-only cache. Use --chat-cache-dir DIR to clear saved conversations.'
        exit 0
    fi
    exec python3 -I - "$cache_dir" <<'PY'
import fcntl, os, re, sys
from pathlib import Path

root = Path(sys.argv[1])
if root.is_symlink():
    sys.exit(f"qwen4: pass the real cache directory instead of a symlink: {root}")
files = []
size = 0
try:
    # Hold every engine lock until exit, before removing any snapshots.
    for base in (root, *sorted(p for p in root.glob("rx*") if re.fullmatch(r"rx[0-9]+", p.name))):
        if not base.exists() or base.is_symlink():
            continue
        for folder in base.iterdir():
            if not re.fullmatch(r"(?:fp|[0-9]+)-[0-9a-f]{16}", folder.name) or folder.is_symlink() or not folder.is_dir():
                continue
            directory = os.open(folder, os.O_DIRECTORY | os.O_NOFOLLOW)
            fd = os.open(".lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600, dir_fd=directory)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                sys.exit(f"qwen4: cache in use at {folder}. Stop that server first. Nothing cleared.")
            for entry in os.scandir(directory):
                if entry.is_file(follow_symlinks=False) and re.fullmatch(
                    r"conv-[0-9]+\.(?:session|meta(?:\.tmp)?)|\.conv-[0-9]+\.session\.[0-9a-f]{16}\.tmp", entry.name
                ):
                    files.append((directory, entry.name))
                    size += entry.stat(follow_symlinks=False).st_size
    for directory, name in files:
        os.unlink(name, dir_fd=directory)
except OSError as error:
    sys.exit(f"qwen4: could not finish cleaning the cache: {error}")
print(f"qwen4: cleared {len(files)} cache files ({size / 2**30:.2f} GiB) in {root}")
PY
fi
if [[ -n $cache_dir ]]; then
    # Each engine prunes other fingerprints on startup. Keep rx32 snapshots usable for rollback.
    # The revision comes out of the engine file (kForkRev). A source build's build-q4opt/strata keeps the folder itself.
    rev=$(grep -saoEm1 'rx9060\.[0-9]+' "${EXE:-/dev/null}" || true); rev=${rev#rx9060.}
    if [[ ${EXE:-} != */build-q4opt/strata ]] && (( rev >= 38 )); then cache_dir+=/rx$rev; fi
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
M=${MODEL_DIR:-$HOME/Documents/Strata/models/qwen4-35b-a3b}
if [[ -x $here/../build-q4opt/strata.rx32 && ! -x $here/../.venv/bin/python ]]; then
    CTRL=${CTRL:-$HOME/.local/share/strata-rx9060/control-0.1.75.0}
    EXE=${EXE:-$here/../build-gfx1200/strata}
    PROFILE=${PROFILE:-$M/expert-profile-40x256.bin}
fi
CTRL=${CTRL:-$here/../terminal}
if [[ -x $CTRL/python/bin/python3 ]]; then
    PYTHON=${PYTHON:-$CTRL/python/bin/python3}
    VIS=${VIS:-$HOME/.local/share/strata/components/shapes/q4_lite/engine/0.1.75.1-linux-x86_64-hip-rx9070/strata-vision}
fi
PYTHON=${PYTHON:-$here/../.venv/bin/python}
EXE=${EXE:-$here/../build-q4opt/strata}
PACK=${PACK:-$HOME/Documents/Strata/packs/qwen4-35b-a3b-swift-iq3_xxs}
TRUNK=${TRUNK:-$M/trunk40-SWIFT-IQ3_XXS.gguf}
VIS=${VIS:-$here/../build-vision/bin/strata-vision}
if [ -z "${PLE:-}" ]; then
    for name in Qwen4-35B-A3B-ngram-BF16.gguf ngram/Qwen4-35B-A3B-ngram-BF16.gguf \
                Qwen4-35B-A3B-ngram-Q8_0.gguf ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
                Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf; do
        if [ -f "$M/$name" ]; then PLE="$M/$name"; break; fi
    done
fi
if [ ! -f "${PLE:-}" ]; then
    printf 'Missing PLE n-gram table: %s. See rx9060/README.md or set PLE to the file path.\n' "${PLE:-$M}" >&2
    exit 1
fi
"$PYTHON" -I - "$out" "$EXE" "$M" "$TRUNK" "$PACK" "$PLE" "${PORT:-8099}" "$CTRL" "${VISION:-0}" "$VIS" "${PROFILE:-$here/expert-profile-trace.bin}" "$@" <<'PY'
import json, os, sys
out, exe, m, trunk, pack, ple, port, ctrl, vision, vis, prof, *extra = sys.argv[1:]
args = ["--pack", pack, "--native", trunk, "--native-dense-gguf", trunk,
        "--ple-gguf", ple,
        "--expert-profile", prof, "--expert-cache", "auto", *extra]
cfg = {"exe": exe, "args": args, "cwd": ctrl, "tokenizer": f"{pack}/tokenizer",
       "arch": "qwen4exp_q4_lite", "log": f"{out}/engine.log", "port": int(port), "thinking": "on",
       "effort": os.environ.get("QWEN4_EFFORT", "high"),
       "backend": "hip", "gpu": 0}
if vision == "1":
    vis = os.environ.get("VISION_CPU_EXE") or vis
    # VISION_MAX_TOKENS: the most picture tokens a picture may take (one token is 32x32 pixels; the reader scales a bigger
    # picture down, keeping its proportions). Default 16384, the most the reader takes (about 16.7 megapixels): a picture is
    # read at its own size, only rounded to whole 32-pixel tokens. min_tokens 1: a small picture is not scaled up either.
    # Fewer tokens read faster and keep less detail (2048, about 1080p, was the limit before).
    try:
        max_tokens = int(os.environ.get("VISION_MAX_TOKENS") or 16384)
    except ValueError:
        max_tokens = 0
    if not 64 <= max_tokens <= 16384:
        sys.exit(f"qwen4: VISION_MAX_TOKENS={os.environ.get('VISION_MAX_TOKENS')!r} is not a number of picture tokens (64 to 16384; default 16384)")
    cfg["vision"] = {"exe": vis, "mmproj": f"{m}/mmproj-BF16.gguf", "model": trunk, "gpu": False,
                     "max_tokens": max_tokens, "min_tokens": 1, "threads": 6}
    if os.environ.get("VISION_GPU") == "1":   # big pictures: the GPU reader, in VRAM the expert cache lends for the encode only (needs --vram-elastic)
        cfg["vision"].update(exe=os.environ.get("VISION_GPU_EXE") or vis + "-hip", cpu_exe=vis, gpu=True, elastic=True, elastic_release=True,
                             # the engine counts from 0, and the start's reserve covers the desktop ROCm does not see. 1664 MiB is the reader at 2048
                             # tokens; above that its buffers grow, by about 2138 MiB from 1024 to 16384 tokens (strata_control/reader_room.py, an estimate)
                             elastic_mib=int(args[args.index("--vram-reserve-mib") + 1]) + 1664 + max(0, (max_tokens - 2048) * 2138 // 15360),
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
[ -n "${FOREGROUND:-}" ] && exec "$PYTHON" "$CTRL/serve/server.py" --engine strata --config "$out/cfg.json" --port "${PORT:-8099}"
exec "$PYTHON" "$CTRL/serve/server.py" --engine strata --config "$out/cfg.json" --port "${PORT:-8099}" > "$out/server.log" 2>&1
