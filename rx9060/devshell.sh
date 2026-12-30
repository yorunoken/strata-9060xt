# Commands for the RX 9060 XT in `nix develop` (flake.nix sources this file; edit it freely).
# Each command wraps a step of rx9060/README.md. The tuned launch flags live in rx9060/run-qwen4-strata.sh;
# qwen4 below runs that launcher, so its measured defaults stay in one place.
# shellcheck shell=bash

STRATA_ROOT=${STRATA_ROOT:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}
export STRATA_ROOT
: "${STRATA_MODELS:=$STRATA_ROOT/models}"   # models/ is in .git/info/exclude
: "${MODEL_DIR:=$STRATA_MODELS/qwen4-35b-a3b}"
: "${STRATA_PACK_DIR:=$STRATA_MODELS/packs/qwen4-35b-a3b-swift-iq3_xxs}"
: "${STRATA_STATE:=$HOME/.local/state/strata-rx9060}"
export STRATA_MODELS MODEL_DIR

_strata_swift=https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/e7d39139c8de44ba535ae9b10c56bfa34870f160
_strata_ista=https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/57c1c9fe6aeb68330d48cbe970f17e514896ba88
_strata_first=Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf

# ---- build -------------------------------------------------------------------------------------------------
# strata-build [cmake --build args]: the engine (README step 2) into build-q4opt/strata. JOBS=N (default 6).
strata-build() {
  ( cd "$STRATA_ROOT" || exit 1
    cmake -S engine -B build-q4opt -G Ninja \
      -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_BUILD_TESTS=OFF \
      -DSTRATA_GEOMETRY=q4_lite -DCMAKE_HIP_ARCHITECTURES="$STRATA_HIP_ARCH" \
      -DCMAKE_PREFIX_PATH="$ROCM_PATH" -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++" \
      -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" \
      -DCMAKE_CXX_FLAGS=-DSTRATA_Q4_OPT=1 -DCMAKE_HIP_FLAGS=-DSTRATA_Q4_OPT=1 &&
    cmake --build build-q4opt --target strata -j "${JOBS:-6}" "$@" )
}

# strata-build-vision: the CPU picture reader (needed for images and video).
strata-build-vision() {
  ( cd "$STRATA_ROOT" || exit 1
    cmake -S terminal/tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release &&
    cmake --build build-vision --target strata-vision -j "${JOBS:-2}" )
}

# strata-build-vision-hip: the optional GPU picture reader. qwen4 uses it only with VISION_GPU=1 (see qwen4 below).
strata-build-vision-hip() {
  ( cd "$STRATA_ROOT" || exit 1
    cmake -S terminal/tools/vision -B build-vision-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DSTRATA_VISION_HIP=ON -DSTRATA_VISION_HIP_ARCHS="$STRATA_HIP_ARCH" \
      -DCMAKE_PREFIX_PATH="$ROCM_PATH" -DCMAKE_HIP_COMPILER="$ROCM_PATH/llvm/bin/clang++" \
      -DCMAKE_HIP_COMPILER_ROCM_ROOT="$ROCM_PATH" &&
    cmake --build build-vision-hip --target strata-vision -j "${JOBS:-2}" )
}

# ---- model -------------------------------------------------------------------------------------------------
# strata-model-get [BF16|Q8_0]: download Swift IQ3_XXS and the n-gram table, then check both (README step 3).
# BF16 (40.96 GB, ISTA's recommendation) or Q8_0 (21.76 GB). Run it again to resume a stopped download.
strata-model-get() {
  local format=${1:-BF16} table table_sha
  case $format in
    BF16) table_sha=7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49 ;;
    Q8_0) table_sha=537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e ;;
    *) echo "usage: strata-model-get [BF16|Q8_0]" >&2; return 2 ;;
  esac
  table=Qwen4-35B-A3B-ngram-$format.gguf
  mkdir -p "$MODEL_DIR" || return 1
  curl -fL --retry 3 -C - "$_strata_swift/$_strata_first" -o "$MODEL_DIR/$_strata_first" &&
  curl -fL --retry 3 -C - "$_strata_ista/ngram/$table" -o "$MODEL_DIR/$table" &&
  printf '%s  %s\n' \
    f16bc2bd2fec98d1b9157920e7d02cd7aa7aa5f6d7fa950d97e5a02ca3ec1a8c "$MODEL_DIR/$_strata_first" \
    "$table_sha" "$MODEL_DIR/$table" | sha256sum -c -
}

# strata-model-prep: turn the download into the files the engine reads (README step 3, second block).
strata-model-prep() {
  local first=$MODEL_DIR/$_strata_first trunk=$MODEL_DIR/trunk40-SWIFT-IQ3_XXS.gguf py=$STRATA_ROOT/.venv/bin/python
  [ -s "$first" ] || { echo "strata: $first is missing; run strata-model-get first" >&2; return 1; }
  mkdir -p "$STRATA_PACK_DIR" || return 1
  "$py" "$STRATA_ROOT/terminal/tools/qwen4_split_gguf.py" --gguf "$first" --out "$trunk" &&
  "$py" "$STRATA_ROOT/terminal/tools/iq_pack.py" --gguf "$trunk" --out "$STRATA_PACK_DIR" --compat-bf16 &&
  "$py" "$STRATA_ROOT/terminal/tools/qwen4_mtp_rt.py" --gguf "$first" --out "$MODEL_DIR/mtp-rt-gsq-native-20261207" --experts native
}

# strata-mmproj-get: ISTA's BF16 vision projector, for pictures and video.
strata-mmproj-get() {
  mkdir -p "$MODEL_DIR" || return 1
  curl -fL --retry 3 -C - "$_strata_ista/mmproj-Qwen4-35B-A3B-BF16.gguf" -o "$MODEL_DIR/mmproj-BF16.gguf" &&
  printf '%s  %s\n' 93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a "$MODEL_DIR/mmproj-BF16.gguf" | sha256sum -c -
}

# ---- run ---------------------------------------------------------------------------------------------------
# qwen4 [launcher options]: start the chat server through rx9060/run-qwen4-strata.sh with its tuned flags.
# Model files: $MODEL_DIR (default models/ in this checkout). Uses Swift IQ3_XXS (the README's download) unless you pass a quant (--q4ks, --iq3s, --iq3xxs, --ista) or set QUANT.
# Starts text-only when the picture reader or the projector is missing. Ctrl+C stops it.
qwen4() {
  local a quant='' q=swift qq=${QUANT:-iq3_xxs}
  for a in "$@"; do
    case $a in
      --q4ks) quant=1 qq=q4_k_s ;;
      --iq3s) quant=1 qq=iq3_s ;;
      --iq3xxs) quant=1 qq=iq3_xxs ;;
      --ista) quant=1 q=gsq ;;
      --swift) q=swift ;;
      --uncensored|--abliterated) q=huihui ;;
    esac
  done
  [ -n "$quant" ] || [ -n "${QUANT:-}" ] || set -- --iq3xxs "$@"
  # The launcher looks for packs in ~/Documents; this shell keeps them in $STRATA_MODELS/packs.
  local PACK=${PACK:-$STRATA_MODELS/packs/qwen4-35b-a3b-$q-$qq}
  export PACK
  # VISION_GPU=0 by default: the GPU picture reader makes the launcher pass --vram-elastic, whose segmented expert
  # cache (HIP virtual memory) could not be allocated with nixpkgs' ROCm 7.2.4 on this card (2026-12-30: every
  # start with it failed in ExpertCache, the same start without it served). Pictures then use the CPU reader.
  # VISION_GPU=1 qwen4 tries the GPU reader again.
  local vgpu=${VISION_GPU:-0}
  if [ -z "${VISION:-}" ] && { [ ! -x "$STRATA_ROOT/build-vision/bin/strata-vision" ] || [ ! -s "$MODEL_DIR/mmproj-BF16.gguf" ]; }; then
    echo "qwen4: text only (no picture reader or projector; see strata-build-vision and strata-mmproj-get)" >&2
    VISION=0 VISION_GPU=$vgpu "$STRATA_ROOT/rx9060/run-qwen4-strata.sh" "$@"
  else
    VISION_GPU=$vgpu "$STRATA_ROOT/rx9060/run-qwen4-strata.sh" "$@"
  fi
}

alias qwen4-text='VISION=0 qwen4'                 # text only
alias qwen4-q4ks='qwen4 --q4ks'                   # Swift Q4_K_S (needs its own trunk and pack)
alias qwen4-iq3s='qwen4 --iq3s'                   # Swift IQ3_S (needs its own trunk and pack)
alias qwen4-uncensored='qwen4 --uncensored'       # Huihui Swift IQ3_XXS (needs its own trunk and pack)
alias qwen4-long='qwen4 --prefill 16384'          # one-off very long prompts: larger prompt chunks
alias qwen4-warm='WARM=1 qwen4'                   # read the model into RAM while the engine loads
alias qwen4-256k='CTX=262144 qwen4'               # 256K context instead of 512K: a little faster on short chats
alias qwen4-clean='qwen4 --clean-cache'           # delete saved chats (pass --chat-cache-dir DIR if you use one)

# ---- use and watch -----------------------------------------------------------------------------------------
# strata-ping: is the server up? Lists the model.
strata-ping() { curl -fsS --max-time 3 "http://127.0.0.1:${PORT:-8080}/v1/models" && echo; }

# strata-ask "question": one reply through the OpenAI API, thinking off.
strata-ask() {
  local body
  body=$("$STRATA_ROOT/.venv/bin/python" -c 'import json, sys; print(json.dumps({"model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": " ".join(sys.argv[1:])}], "max_tokens": 512,
    "chat_template_kwargs": {"enable_thinking": False}}))' "$@") || return 1
  curl -fsS "http://127.0.0.1:${PORT:-8080}/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" |
    "$STRATA_ROOT/.venv/bin/python" -c 'import json, sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])'
}

# strata-logs: follow the engine's log.
strata-logs() { tail -F "$STRATA_STATE/engine.log"; }

# strata-gpu: the card, its VRAM and its load.
strata-gpu() {
  rocminfo 2>/dev/null | grep -m1 -E '^\s+Name:\s+gfx'
  rocm-smi --showmeminfo vram --showuse 2>/dev/null | grep -E 'GPU|VRAM|use'
}

# strata-check [tools/check args]: the repository's checks (python tools/check --list names the steps).
strata-check() { ( cd "$STRATA_ROOT" && python tools/check "$@" ); }

# ---- overview ----------------------------------------------------------------------------------------------
# shellcheck disable=SC2016  # the checks are evaluated later, on purpose
_strata_mark() { if eval "$1"; then printf '  [x] %s\n' "$2"; else printf '  [ ] %s  ->  %s\n' "$2" "$3"; fi; }

# strata-status: what is ready, and what to run next.
# shellcheck disable=SC2016  # each check is a string _strata_mark evaluates
strata-status() {
  local trunk=$MODEL_DIR/trunk40-SWIFT-IQ3_XXS.gguf
  _strata_mark '[ -x "$STRATA_ROOT/build-q4opt/strata" ]' "engine (build-q4opt/strata)" "strata-build"
  _strata_mark '[ -s "$MODEL_DIR/$_strata_first" ] && ls "$MODEL_DIR"/Qwen4-35B-A3B-ngram-*.gguf >/dev/null 2>&1' \
    "model download ($MODEL_DIR)" "strata-model-get"
  _strata_mark '[ -s "$trunk" ] && [ -s "$STRATA_PACK_DIR/native_experts.txt" ] && [ -e "$MODEL_DIR/mtp-rt-gsq-native-20261207" ]' \
    "prepared model and pack" "strata-model-prep"
  _strata_mark '[ -x "$STRATA_ROOT/build-vision/bin/strata-vision" ] && [ -s "$MODEL_DIR/mmproj-BF16.gguf" ]' \
    "pictures and video (optional)" "strata-build-vision && strata-mmproj-get"
  _strata_mark 'curl -fsS --max-time 1 "http://127.0.0.1:${PORT:-8080}/v1/models" >/dev/null 2>&1' \
    "server on http://127.0.0.1:${PORT:-8080}" "qwen4"
}

# strata-help: this list.
strata-help() {
  cat <<EOF
Strata RX 9060 XT ($STRATA_HIP_ARCH, ROCm in \$ROCM_PATH). rx9060/devshell.sh defines these:
  Build      strata-build              engine -> build-q4opt/strata (JOBS=N, default 6)
             strata-build-vision       CPU picture reader (strata-build-vision-hip: GPU one, VISION_GPU=1)
  Model      strata-model-get [BF16|Q8_0]   download and check Swift IQ3_XXS and the n-gram table
             strata-model-prep         make the trunk, the expert pack and the MTP head
             strata-mmproj-get         vision projector (pictures and video)
  Run        qwen4                     start with the tuned launcher flags, chat at http://127.0.0.1:8080
             qwen4-text | qwen4-256k | qwen4-long | qwen4-warm
             qwen4-q4ks | qwen4-iq3s | qwen4-uncensored   other weights (need their files)
             qwen4-clean               delete saved chats
             VISION_MAX_TOKENS=2048 qwen4   scale pictures down to ~1080p (default 16384: own size)
             PORT=8081 qwen4, CTX=..., --chat-cache-dir DIR: see rx9060/README.md
  Use        strata-ping | strata-ask "question" | strata-logs | strata-gpu
  Check      strata-check [--only STEP] | strata-status | strata-help
EOF
}
