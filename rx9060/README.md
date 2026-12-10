# Run Qwen4 on an RX 9060 XT

This launcher pairs the fork's HIP engine with ISTA-DASLab's GSQ-RCO IQ3_XXS weights for Qwen4-35B-A3B. The measured machine had a 16 GB RX 9060 XT (gfx1200), a Ryzen 5 9600X, 32 GB RAM and ROCm 7.14.1 on CachyOS. Allow about 45 GB of disk space for the downloaded and converted model files, plus room for builds and saved chats.

Run these commands from the repository root. You need Bash, a C++ compiler, CMake, Ninja, Python with venv and pip, and ROCm development libraries including HIP, hipBLAS and hipBLASLt. The examples assume ROCm lives in `/opt/rocm`.

## Build

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r terminal/requirements.txt

cmake -S engine -B build-q4opt -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_GEOMETRY=q4_lite -DCMAKE_HIP_ARCHITECTURES=gfx1200 \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm \
  -DCMAKE_CXX_FLAGS=-DSTRATA_Q4_OPT=1 -DCMAKE_HIP_FLAGS=-DSTRATA_Q4_OPT=1
cmake --build build-q4opt --target strata -j 4
```

The default launcher also accepts pictures. Build its CPU image encoder below, or use `VISION=0` at launch for text only.

```sh
cmake -S terminal/tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-vision --target strata-vision -j 2
```

## Prepare the model once

Download the IQ3_XXS first shard from ISTA and the shared n-gram table from Unsloth. The first shard below includes Qwen's December 7 MTP update. The second shard contains the table used by the measured launcher. The checksums identify the exact files. [ISTA weights](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/57c1c9fe6aeb68330d48cbe970f17e514896ba88) · [Unsloth weights and image projector](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c)

```sh
export MODEL_DIR="$HOME/Documents/Strata/models/qwen4-35b-a3b"
export PACK="$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs"
mkdir -p "$MODEL_DIR" "$PACK"
first="$MODEL_DIR/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
second="$MODEL_DIR/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
ista=https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/57c1c9fe6aeb68330d48cbe970f17e514896ba88
unsloth=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c

curl -fL --retry 3 -C - "$ista/${first##*/}" -o "$first"
curl -fL --retry 3 -C - "$unsloth/UD-Q4_K_XL/${second##*/}" -o "$second"
printf '%s  %s\n' \
  6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033 "$first" \
  419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 "$second" | sha256sum -c -
```

After both checksums pass, convert the trunk, the expert pack and the MTP head. The expert routing profile used in the benchmarks ships in this repository.

```sh
.venv/bin/python terminal/tools/qwen4_split_gguf.py --gguf "$first" --out "$MODEL_DIR/trunk40-GSQ-IQ3_XXS.gguf"
.venv/bin/python terminal/tools/iq_pack.py --gguf "$MODEL_DIR/trunk40-GSQ-IQ3_XXS.gguf" --out "$PACK" --compat-bf16
.venv/bin/python terminal/tools/qwen4_mtp_rt.py --gguf "$first" --out "$MODEL_DIR/mtp-rt-gsq-native-20261207" --experts native
```

For pictures, also fetch the matching projector.

```sh
curl -fL --retry 3 -C - "$unsloth/mmproj-BF16.gguf" -o "$MODEL_DIR/mmproj-BF16.gguf"
printf '%s  %s\n' db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e "$MODEL_DIR/mmproj-BF16.gguf" | sha256sum -c -
```

## Start and verify

```sh
rx9060/run-qwen4-strata.sh
```

Open the chat at `http://127.0.0.1:8080` after the server prints `ready:`. From another terminal, check the model and send a short request.

```sh
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"What is 6 times 7?"}],"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
```

The source build (rx9060.17) served both text and an image through this API on the tested machine. The speed figures were recorded on rx9060.16.

Press Ctrl+C in the launcher terminal to stop. Set `PORT=8081` if 8080 is occupied. Use `VISION=0` for text only or `CTX=262144` for a smaller context than the default 524,288 tokens. Set `PLE` if your n-gram table has a different path. The launcher uses a systemd user scope to avoid swap when available. `NOSWAP=0` skips that step.

The engine can save conversation caches to disk. Changing weights, context, vision settings or the engine revision can invalidate saved caches. For a trial alongside another Strata install, launch with `SPILL_PERSIST= PORT=8081 rx9060/run-qwen4-strata.sh` to use a temporary cache.
