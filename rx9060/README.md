# Run Qwen4 on an RX 9060 XT

This launcher pairs the fork's HIP engine with ISTA-DASLab's GSQ-RCO IQ3_XXS weights for Qwen4-35B-A3B. The measured machine had a 16 GB RX 9060 XT (gfx1200), a Ryzen 5 9600X, 32 GB RAM and ROCm 7.14.1 on CachyOS. Allow about 80 GB of disk space with the default BF16 table (about 60 GB with Q8_0) for the downloaded and converted model files, plus room for builds.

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

The launcher also accepts pictures and videos. Install FFmpeg (including `ffprobe`) for video, or set `VIDEO=0` to disable it. Build the CPU reader below, or use `VISION=0` at launch for text only.

```sh
cmake -S terminal/tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-vision --target strata-vision -j 2
```

For GPU acceleration on larger images and videos, also build the HIP reader. The launcher detects it automatically. Set `VISION_GPU=0` to keep all image processing on the CPU.

```sh
cmake -S terminal/tools/vision -B build-vision-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_VISION_HIP=ON -DSTRATA_VISION_HIP_ARCHS=gfx1200 \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm
cmake --build build-vision-hip --target strata-vision -j 2
```

## Prepare the model once

Download the IQ3_XXS model and its n-gram (PLE) table from the same pinned ISTA revision. BF16 is ISTA’s recommended table and takes 40.96 GB. For the smaller 21.76 GB table, set `format=Q8_0` in the commands below. Both work with the same model file. [ISTA model files](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/57c1c9fe6aeb68330d48cbe970f17e514896ba88)

```sh
export MODEL_DIR="$HOME/Documents/Strata/models/qwen4-35b-a3b"
export PACK="$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsq-iq3_xxs"
mkdir -p "$MODEL_DIR" "$PACK"
first="$MODEL_DIR/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
format=BF16
table="Qwen4-35B-A3B-ngram-$format.gguf"
ista=https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/57c1c9fe6aeb68330d48cbe970f17e514896ba88

curl -fL --retry 3 -C - "$ista/${first##*/}" -o "$first"
curl -fL --retry 3 -C - "$ista/ngram/$table" -o "$MODEL_DIR/$table"
case "$format" in
  BF16) table_sha=7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49 ;;
  Q8_0) table_sha=537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e ;;
esac
printf '%s  %s\n' \
  6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033 "$first" \
  "$table_sha" "$MODEL_DIR/$table" | sha256sum -c -
```

After both checksums pass, convert the trunk, the expert pack and the MTP head. The expert routing profile used in the benchmarks ships in this repository.

```sh
.venv/bin/python terminal/tools/qwen4_split_gguf.py --gguf "$first" --out "$MODEL_DIR/trunk40-GSQ-IQ3_XXS.gguf"
.venv/bin/python terminal/tools/iq_pack.py --gguf "$MODEL_DIR/trunk40-GSQ-IQ3_XXS.gguf" --out "$PACK" --compat-bf16
.venv/bin/python terminal/tools/qwen4_mtp_rt.py --gguf "$first" --out "$MODEL_DIR/mtp-rt-gsq-native-20261207" --experts native
```

For pictures and videos, also download ISTA’s BF16 vision projector.

```sh
curl -fL --retry 3 -C - "$ista/mmproj-Qwen4-35B-A3B-BF16.gguf" -o "$MODEL_DIR/mmproj-BF16.gguf"
printf '%s  %s\n' 93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a "$MODEL_DIR/mmproj-BF16.gguf" | sha256sum -c -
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

An earlier source build (rx9060.17) served both text and an image through this API on the tested machine. The speed runs used rx9060.16 with 512K context headroom and the earlier Unsloth PLE table.

Press Ctrl+C in the launcher terminal to stop. Set `PORT=8081` if 8080 is occupied. Use `VISION=0` for text only or `CTX=262144` for a smaller context than the default 524,288 tokens. The launcher finds ISTA’s table in `MODEL_DIR` or its `ngram/` subfolder, preferring BF16 when both formats are present. It also recognizes the standard IQ3_XXS second-shard filename and the previous Unsloth filename. Set `PLE=/path/to/table.gguf` to select a particular file. The launcher uses a systemd user scope to avoid swap when available. `NOSWAP=0` skips that step.

By default, the conversation cache stays in RAM. To reuse a chat after a restart, pass a dedicated directory on the drive where you want Strata to write snapshots. This example uses an HDD mounted at `/mnt/data`.

```sh
rx9060/run-qwen4-strata.sh --chat-cache-dir /mnt/data/strata-chat-cache
```

Use the same directory on the next launch. With this option, switching chats and stopping the server can both write snapshots. Omit it on any launch to use RAM only.
