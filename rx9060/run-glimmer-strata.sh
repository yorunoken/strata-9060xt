#!/usr/bin/env bash
# Muse Glimmer 1.5 30B (ISTA-DASLab GSQ-RCO IQ2_S) on the RX 9060 XT: all in VRAM, DFlash-2 drafter, int8 KV, 128k.
# 2026-12-25: chat 56-62 t/s, a 24k prompt reads at ~900 t/s and is answered at ~45-60, 120k tokens in 163 s. ~14.4 GiB with the desktop.
# `muse --abliterated` serves Kujirachan's CHiPS copy (13 of 731 tensors changed, same size). No pictures. DRAFT=0 leaves the drafter out; MODEL, CTX, PORT and EXE override the defaults.
# Build the engine:
#   cmake -G Ninja -S engine/src/glimmer -B build-glimmer-rx77 -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON \
#     -DSTRATA_ENABLE_CUDA=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1200 -DCMAKE_PREFIX_PATH=/opt/rocm \
#     -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++
#   cmake --build build-glimmer-rx77 --target strata-glimmer -j 6
set -euo pipefail

# Keep Linux from swapping the server out.
if [[ -z ${GLIMMER_SCOPED:-} ]] && systemd-run --user --scope --quiet --collect -p MemorySwapMax=0 true 2>/dev/null; then
    GLIMMER_SCOPED=1 exec systemd-run --user --scope --quiet --collect -p MemorySwapMax=0 -- "$(readlink -f "$0")" "$@"
fi

root=$(dirname "$(dirname "$(readlink -f "$0")")")
weights=Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_S.gguf
if [[ ${1:-} == --abliterated ]]; then
    weights=Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-IQ2_S.gguf
    shift
fi
model=${MODEL:-$HOME/Documents/Strata/models/muse-glimmer-1.5-30b/$weights}
engine=${EXE:-$root/build-glimmer-rx77/strata-glimmer}
out=${XDG_STATE_HOME:-$HOME/.local/state}/strata-rx9060/glimmer
for f in "$model" "$engine"; do
    [[ -f $f ]] || { echo "muse: missing $f" >&2; exit 1; }
done
model=$(realpath "$model")
folder=$(dirname "$model")

draft=
if [[ ${DRAFT:-1} == 1 ]]; then
    dflash=$folder/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf
    [[ -f $dflash ]] || { echo "muse: missing $dflash (DRAFT=0 starts without it)" >&2; exit 1; }
    draft=", \"--draft\", \"$dflash\""
fi
[[ -f $folder/tokenizer-serve/tokenizer.json ]] || "$engine" --export-tokenizer "$model" "$folder/tokenizer-serve"

export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}
# Pads GPU launches off multiples of 1,024 waves: ~5% faster drafter rounds, same replies (NOTES.md). 0 goes back.
export STRATA_GRID_PAD=${STRATA_GRID_PAD-1}
# The sliding-window layers keep 8,192 tokens instead of 4,096 (+156 MiB), so a chat that a web search or an edit changed resumes
# from up to ~6,100 tokens back instead of reading everything again. GLIMMER_SWA_RING=4096 goes back.
export GLIMMER_SWA_RING=${GLIMMER_SWA_RING-8192}
# Keeps chats in up to 4 GiB of RAM: a new chat with a known start (system prompt, tools) or a chat you go back to is not read
# again. Takes RAM as chats come in and stops at 3 GiB free. 0 turns it off.
export GLIMMER_PREFIX_CACHE_MIB=${GLIMMER_PREFIX_CACHE_MIB-4096}
mkdir -p "$out"
cat > "$out/cfg.json" <<EOF
{
  "exe": "$(realpath "$engine")",
  "cwd": "$root/terminal",
  "arch": "muse-glimmer",
  "backend": "hip",
  "gpu": 0,
  "model_name": "muse-glimmer-1.5-30b",
  "args": ["--model", "$model", "--ctx", "${CTX:-131072}", "--kv", "q8_0"$draft],
  "tokenizer": "$folder/tokenizer-serve",
  "log": "$out/engine.log"
}
EOF
exec python3 "$root/terminal/serve/server.py" --engine strata --config "$out/cfg.json" --host 127.0.0.1 --port "${PORT:-8080}" "$@"
