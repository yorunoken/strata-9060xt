# Run this fork on Linux

Using Windows? Follow the [Windows installer instructions](../README.md#windows) instead.

This guide gets text chat working first. You can add images and video later. The fork was tested on a 16 GB RX 9060 XT with a Ryzen 5 9600X, 32 GB RAM and ROCm 7.14.1 on CachyOS. The RX 7800 XT build is **experimental**.

## Before you start

- Allow about **80 GB** for the model files, plus space to build the program. The smaller download option below brings that down to about 60 GB.
- Install Git, curl, a C++ compiler, CMake, Ninja, Python 3.10 or newer with venv and pip, and the ROCm development libraries (HIP, hipBLAS and hipBLASLt) under `/opt/rocm`.
- Open a Bash terminal. Paste one block at a time, wait for it to finish and stop if it prints an error. Keep the same terminal open through step 3.

## 1. Get the code

If you already have this repository, open a terminal in the folder containing `engine` and `rx9060` and skip to step 2.

```sh
git clone --branch rx9060xt https://github.com/yorunoken/strata-9060xt.git
cd strata-9060xt
```

## 2. Build for your graphics card

Run **one** of these commands to select your card.

**RX 7800 XT** (experimental)

```sh
gpu_arch=gfx1101
```

**RX 9060 XT**

```sh
gpu_arch=gfx1200
```

Now run this block for either card. The last command builds the program and can take a while.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r terminal/requirements.txt

cmake -S engine -B build-q4opt -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_GEOMETRY=q4_lite -DCMAKE_HIP_ARCHITECTURES="${gpu_arch:?Select your card above first}" \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm \
  -DCMAKE_CXX_FLAGS=-DSTRATA_Q4_OPT=1 -DCMAKE_HIP_FLAGS=-DSTRATA_Q4_OPT=1
cmake --build build-q4opt --target strata -j 4
```

## 3. Download and prepare the model

Download the IQ3_XXS model and its n-gram (PLE) table from the same pinned ISTA revision. BF16 is ISTA’s recommended table and takes 40.96 GB. For the smaller 21.76 GB table, change `format=BF16` to `format=Q8_0` before running the block. Both work with the same model file. [ISTA model files](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/57c1c9fe6aeb68330d48cbe970f17e514896ba88)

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

Wait for both files to show **OK**. If a download stops early, run the same block again to resume it. Once both files pass, run this block to prepare the model for Strata.

```sh
.venv/bin/python terminal/tools/qwen4_split_gguf.py --gguf "$first" --out "$MODEL_DIR/trunk40-GSQ-IQ3_XXS.gguf"
.venv/bin/python terminal/tools/iq_pack.py --gguf "$MODEL_DIR/trunk40-GSQ-IQ3_XXS.gguf" --out "$PACK" --compat-bf16
.venv/bin/python terminal/tools/qwen4_mtp_rt.py --gguf "$first" --out "$MODEL_DIR/mtp-rt-gsq-native-20261207" --experts native
```

## 4. Start chatting

Run the command for your card from the `strata-9060xt` folder. This is the only step you need to repeat next time.

**RX 7800 XT** (experimental). This starts with a 64K context and skips the tuning file made for the RX 9060 XT.

```sh
STRATA_HIPBLASLT_TUNING="" VISION=0 CTX=65536 rx9060/run-qwen4-strata.sh
```

**RX 9060 XT**

```sh
VISION=0 rx9060/run-qwen4-strata.sh
```

When the terminal prints `ready:`, open [the chat](http://127.0.0.1:8080) in your browser and send a message. Keep the terminal open while you chat. Press **Ctrl+C** in that terminal to stop Strata.

## Optional extras

<details>
<summary>Add images and video</summary>

Build the CPU reader first. For video, install FFmpeg (including `ffprobe`). To use images only, add `VIDEO=0` to your launch command.

```sh
cmake -S terminal/tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-vision --target strata-vision -j 2
```

For optional GPU acceleration on larger images and videos, run the card selection command from step 2 again, then build the HIP reader. The launcher detects it automatically. Set `VISION_GPU=0` to keep all image processing on the CPU.

```sh
cmake -S terminal/tools/vision -B build-vision-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_VISION_HIP=ON -DSTRATA_VISION_HIP_ARCHS="${gpu_arch:?Select your card in step 2 first}" \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm
cmake --build build-vision-hip --target strata-vision -j 2
```

Download ISTA’s BF16 vision projector.

```sh
MODEL_DIR="$HOME/Documents/Strata/models/qwen4-35b-a3b"
ista=https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/57c1c9fe6aeb68330d48cbe970f17e514896ba88
curl -fL --retry 3 -C - "$ista/mmproj-Qwen4-35B-A3B-BF16.gguf" -o "$MODEL_DIR/mmproj-BF16.gguf"
printf '%s  %s\n' 93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a "$MODEL_DIR/mmproj-BF16.gguf" | sha256sum -c -
```

Repeat step 4 with `VISION=0` removed from your command.

</details>

<details>
<summary>Test the local API</summary>

With Strata running, open a second terminal and send a short request.

```sh
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"What is 6 times 7?"}],"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
```

An earlier source build (rx9060.17) served both text and an image through this API on the tested machine. The [rx9060.39 speed tests](../README.md#rx-9060-xt-performance-on-linux) used Swift IQ3_XXS, the BF16 table and a 512K context limit.

</details>

<details>
<summary>Change the port, context size or chat cache</summary>

Set `PORT=8081` if 8080 is occupied. Set `CTX=262144` for a smaller context than the default 524,288 tokens. The launcher finds ISTA’s table in `MODEL_DIR` or its `ngram/` subfolder, preferring BF16 when both formats are present. It also recognizes the standard IQ3_XXS second-shard filename and the previous Unsloth filename. Set `PLE=/path/to/table.gguf` to select a particular file. The launcher uses a systemd user scope to avoid swap when available. `NOSWAP=0` skips that step.

Source builds keep the conversation cache in RAM by default. To reuse a chat after a restart, add `--chat-cache-dir /mnt/data/strata-chat-cache` to the end of your command from step 4. Replace the example path with a dedicated folder on the drive where you want Strata to write snapshots.

Use the same directory on the next launch. With this option, switching chats and stopping the server can both write snapshots. Omit it on any launch to use RAM only.

</details>
