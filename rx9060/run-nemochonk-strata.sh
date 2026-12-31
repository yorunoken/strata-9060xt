#!/usr/bin/env bash
# NemoChonk Nano 95B A7B (ISTA-DASLab GSQ-RCO IQ2_S) on the RX 9060 XT: upstream's ncx engine, int8 KV, 256k.
# No pictures. MTP=1 adds the drafter; MODEL, CTX, PORT, PIN_GIB and EXE override the defaults.
# Build the engine (upstream v0.2.42; 2026-12-25 it writes 42-49% faster than the v0.2.41 build, NOTES.md):
#   cmake -G Ninja -S engine/src/nemochonk/hip -B build-nemochonk-v0242 -DNC_HIP_ARCH=gfx1200 -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-nemochonk-v0242 --target ncx -j 6
# The way back: EXE=.../build-nemochonk-gfx1200/strata-nemochonk mistral5
set -euo pipefail

# Keep Linux from swapping the server out.
if [[ -z ${NEMO_SCOPED:-} ]] && systemd-run --user --scope --quiet --collect -p MemorySwapMax=0 true 2>/dev/null; then
    NEMO_SCOPED=1 exec systemd-run --user --scope --quiet --collect -p MemorySwapMax=0 -- "$(readlink -f "$0")" "$@"
fi

root=$(dirname "$(dirname "$(readlink -f "$0")")")
model=${MODEL:-$HOME/Documents/Strata/models/nemochonk-nano-95b/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf}
engine=${EXE:-$root/build-nemochonk-v0242/strata-nemochonk}
out=${XDG_STATE_HOME:-$HOME/.local/state}/strata-rx9060/nemochonk
for f in "$model" "$engine"; do
    [[ -f $f ]] || { echo "nemochonk: missing $f" >&2; exit 1; }
done

# Page-locked RAM for experts. The server's own --ram-gib skips the engine's amdgpu cap (85% of the TTM limit),
# so set it here; the engine fills the rest of the free RAM with ordinary memory and reads what is left from the SSD.
available=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
limit=$(awk '{print int(0.85 * $1 * 4096 / 1073741824)}' /sys/module/ttm/parameters/pages_limit)
pin=$(( available - 6 < limit ? available - 6 : limit ))
pin=${PIN_GIB:-$(( pin > 1 ? pin : 1 ))}
echo "nemochonk: $available GiB of RAM available, page-locking up to $pin GiB (all experts fit from about 24 GiB available)"

export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}
# Prompts are read without the engine's 4,096-token chunks: a chunk borrows ~2.2 GiB of the card from the experts, and with other apps open those
# then come from the SSD. 2026-12-25, an 18k prompt with apps open: 626 t/s against 288-296, both planted codes right. NCX_PP_CHUNK=4096 goes back.
export NCX_PP_CHUNK=${NCX_PP_CHUNK-0}
# MTP=1: Strata's DMTP5 drafter beside the model. NCX_SPEC_SAMPLED drafts at temperature above 0 too (each drafted
# token is checked with the same sampler, so the replies keep their distribution). --spec 1 because the engine turns
# drafting off below 40% of the experts in VRAM, and the drafter's own memory takes this card to 39%.
drafter= spec=
if [[ ${MTP:-0} == 1 ]]; then
    dmtp=$(dirname "$(realpath "$model")")/NemoChonk-Nano-95B-A7B-DMTP5.strata
    [[ -f $dmtp ]] || { echo "nemochonk: missing $dmtp" >&2; exit 1; }
    drafter="\"nemochonk_dmtp5\": \"$dmtp\","
    spec=', "--spec", "1"'
    export NCX_SPEC_SAMPLED=${NCX_SPEC_SAMPLED:-1}
fi
mkdir -p "$out"
cat > "$out/cfg.json" <<EOF
{
  "exe": "$(realpath "$engine")",
  "cwd": "$root/terminal",
  "arch": "nemochonk",
  "backend": "hip",
  "gpu": 0,
  "model_name": "nemochonk-nano",
  $drafter
  "args": ["--model", "$(realpath "$model")", "--ctx", "${CTX:-262144}"],
  "user_args": ["--kv", "q8_0", "--ram-gib", "$pin"$spec],
  "tokenizer": "$(dirname "$(realpath "$model")")/tokenizer-serve",
  "log": "$out/engine.log"
}
EOF
exec python3 "$root/terminal/serve/server.py" --engine strata --config "$out/cfg.json" --host 127.0.0.1 --port "${PORT:-8080}" "$@"
