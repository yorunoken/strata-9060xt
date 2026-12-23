# What you get: quality and speed against stock Strata

This fork tunes Strata for one setup: Qwen4-35B-A3B on an AMD Radeon RX 9060 XT (16 GB). This page answers two
questions. Does the tuning make the model's answers worse? And how much faster is it? Every number below was measured on
one machine on the night of 2026-12-10, against stock Strata v0.2.29 running the same model files.

## Short answer

- **The answers are as good as stock's.** In every test the fork predicts real text as well as stock does. The
  perplexity differences are under 0.5%, inside the error bars of the tests.
- **The numbers are not bit-identical to stock.** The fork's kernels round differently, so the next-token
  probabilities differ a little: KL 0.01 to 0.04, the same top token 94% to 95% of the time. That is about the size of
  the difference between computing the experts on the CPU or on the GPU inside one build (KL 0.035 to 0.039, top-1
  94.1% to 94.2%), which the engine does all the time for experts that are not in VRAM. A real edit of the weights
  (SC117's abliterated copy of the same file) measures 3 to 4 times as far from stock.
- **One setting lowers precision on purpose:** `STRATA_PF_FUSED_IQD=1`. While a prompt is read, the inputs of the
  expert layers are rounded to 8-bit integers. In the reply after a long prompt its cost is too small to measure:
  perplexity +0.04%, with a 95% interval of -0.53% to +0.59%. It shows only in the very first token after a prompt
  (Test 3). It makes prompts 17% (30k tokens) to 63% (4k tokens) faster. `STRATA_PF_FUSED_IQD=0 qwen4` turns it off.
- **Speed:** on this machine the fork writes replies 41% to 45% faster than stock (116 against 80 tokens a
  second without thinking, 115 against 82 with thinking) and reads prompts 33% to 69% faster (4k to 30k tokens). Part
  of the reply gain is one ROCm setting that stock can use too (with it, stock writes 87); the fork's kernels do the
  rest. Details [below](#speed).
- **Settings that do cost quality are off** unless you turn them on. The list is
  [below](#every-setting-that-changes-the-output).

![Mean reply speed in tokens per second. With thinking off, stock reached 80.3 and the fork reached 116.2. With thinking on, stock reached 81.6 and the fork reached 115.3.](figures/reply-speed.png)

## What was compared

| | Stock | This fork |
|---|---|---|
| Engine | Strata v0.2.29 (engine 0.1.77), built from source for gfx1200 | `build-q4opt/strata.rx16` (fork revision rx9060.16) |
| Switches | none | every engine switch that `rx9060/run-qwen4-strata.sh` (`qwen4`) sets |
| Model | [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), IQ3_XXS | the same files |
| Engine flags, quality tests | the launcher's model flags (`--spec 3`, `--ple-io direct`, `--mmap-experts`, the same expert profile) and fixed expert slots, no adaptation | the same |
| Engine flags, speed tests | every flag of the launcher, MTP drafts included (`rx9060/stock-qwen4.sh`) | the launcher itself |

The machine: Ryzen 5 9600X, 32 GB of RAM, RX 9060 XT 16 GB, Linux 7.3 (CachyOS), ROCm 7.14.1. The source tree is at
fork revision rx9060.17, which adds only an opt-in shutdown switch (`STRATA_SERVE_TERM_QUIT`, off by default).

## How close the output is to stock

Three measures:

- **Top-1:** how often both engines put the same token first.
- **KL:** how far apart the two engines' next-token probabilities are, averaged over every position. 0 means identical.
  This is upstream's own yardstick (`terminal/tools/quant_quality.py`).
- **Perplexity:** how well an engine predicts the real text. Lower is better. It is shown as a change against the
  reference, with a 95% interval (`rx9060/qqpaired.py`: paired per position, blocks of 50 positions resampled).

Both engines are deterministic in these tests. Running the same build twice gave bit-identical results (KL 0, top-1
100%), so every difference below is a fixed difference between the builds, not chance. To judge whether a difference
is "only rounding", compare it with the anchor rows: the same build, with the experts computed on the CPU instead of
the GPU. With this setup's `--pcie-frac 0` the engine does that all the time, for every expert that is not in VRAM.

![Perplexity relative to stock changed by +0.08% on reply text and -0.30% after a 16k prompt. Both 95% intervals include zero.](figures/quality-against-stock.png)

### Test 1: reading a reply

Upstream's yardstick: five texts of 1,000 tokens (code, documents, English, other languages, an agent transcript) from
`terminal/data/quant_quality/v1`, read through the reply path (the decode windows) and scored at every position. fp16 K/V,
5,712 expert slots on the GPU and the rest on the CPU, no adaptation. 4,995 positions.

| Pair | Top-1 | KL | Perplexity change |
|---|---:|---:|---|
| Fork against stock | 94.5% | 0.030 | +0.08% (-1.14 to +1.20) |
| Fork against stock, every expert on the CPU (the yardstick's usual setting) | 94.1% | 0.040 | +0.48% (-1.06 to +2.17) |
| Anchor: stock against itself, experts on the CPU instead of the GPU | 94.1% | 0.035 | +0.16% (-1.08 to +1.57) |
| Anchor: the fork against itself, experts on the CPU instead of the GPU | 94.2% | 0.039 | +0.56% (-1.26 to +2.77) |
| The same build twice (either build) | 100% | 0 | 0 |
| Control: stock on SC117's abliterated copy of the file (a real edit of the weights) | 89.7% | 0.104 | -3.53% (-7.14 to -0.40) |

Per text, fork against stock: code 97.5% / KL 0.008, documents 93.7% / 0.015, English 91.5% / 0.026, other languages
97.3% / 0.011, agent transcript 92.7% / 0.090. The agent transcript moves most, as in upstream's own tests.

The control row shows what a real change to the model looks like on this test: KL 0.104, the same top token only 89.7%
of the time. Its perplexity is lower, mostly on the agent transcript: a different model predicts some texts better and
some worse. For scale on another model, upstream measured Qwen3.8-Flash-Next's UD-Q6_K_XL against its Q8_0 at 94.6% and
KL 0.033, and the same file on a CUDA card against an AMD card at 94.5% and KL 0.038 (`docs/QUANTS.md`).

### Test 2: a long prompt, then the reply

This is what a chat does. A 16,000-token prompt is read by the batched prompt path (where `STRATA_PF_FUSED_IQD` acts),
then the next 1,200 tokens of the same text are read through the reply path and scored. Every scored token depends on
how the prompt was read. Three texts from upstream's repository at commit 209be8e61 (`docs/DETAILS.md`,
`engine/src/program/generate.cpp`, `terminal/serve/frontend.py`), int8 K/V as in the launcher, 5,712 expert slots. 3,600
positions.

| Run, against stock | Top-1 | KL | Perplexity change |
|---|---:|---:|---|
| Fork | 95.1% | 0.011 | -0.30% (-0.91 to +0.28) |
| Fork with `STRATA_PF_FUSED_IQD=0` | 95.1% | 0.011 | -0.34% (-0.94 to +0.24) |
| Fork with `STRATA_PA_FAST=1` (lossy, off by default) | 94.6% | 0.012 | +0.07% (-0.54 to +0.66) |
| Fork with fp16 K/V instead of int8 (control: a precision choice both builds share) | 95.0% | 0.012 | -0.40% (-1.03 to +0.23) |
| Control: stock on SC117's abliterated copy of the file (a real edit of the weights) | 90.2% | 0.047 | +0.35% (-0.77 to +1.52) |
| Stock, second run | 100% | 0 | 0 |

The same runs against each other, to see one switch at a time:

| Pair | Top-1 | KL | Perplexity change |
|---|---:|---:|---|
| IQD alone: the fork against the fork with `STRATA_PF_FUSED_IQD=0` | 95.1% | 0.011 | +0.04% (-0.53 to +0.59) |
| PA_FAST alone: the fork with `STRATA_PA_FAST=1` against the fork | 95.4% | 0.010 | +0.37% (-0.17 to +0.91) |

What this shows: after a long prompt, every engine variant lands about KL 0.01 from every other one. The fork, IQD,
`STRATA_PA_FAST` and the K/V type all do. A real edit of the weights lands at 0.047. So the engine variants differ the
way rounding does, and none of them moved perplexity outside its error bars. This test cannot see a perplexity change
smaller than about 0.6%.

### Test 3: the first token after a prompt

Upstream's `quant_quality.py prompt`: 20 prompts of 256 to 1,000 tokens, read by the batched prompt path, and the whole
next-token distribution after each. 1,716 expert slots.

| Run, against stock | Top-1 | KL mean | KL median |
|---|---:|---:|---:|
| Fork | 19 of 20 | 0.022 | 0.0011 |
| Fork with `STRATA_PF_FUSED_IQD=0` | 20 of 20 | 0.019 | 0.0003 |
| Stock, second run | 20 of 20 | 0 | 0 |

This is the one place where IQD shows. The fork against the fork with IQD off: the same top token on 19 of 20 prompts,
KL mean 0.015, median 0.0003. The one prompt whose top token changes is in the agent transcript, where the model weighs
going on (`"`) against ending the text: stock gives 65% and 20%, the fork with IQD off 37% and 34%, the fork 32% and
40%. The rounding changes alone already make it a near-tie there, and IQD tips it. In the reply that follows a prompt
(Test 2) none of this adds up to a measurable change.

### Q4_K_S from rx69 on (2026-12-23)

rx69 reads Q4_K_S prompts with 39 of 40 layers on the int8 expert kernels (`STRATA_PF_FUSED_IQD`), rx66 with 10. Test 2 again (16,000-token prompts, 3,600 scored positions, int8 K/V, 5,000 expert
slots), against the same engine with every layer on the FP16 path:

| Run | Top-1 | KL | Perplexity change |
|---|---:|---:|---|
| rx66 as launched before (10 layers) | 96.0% | 0.011 | +0.47% (-0.16 to +1.09) |
| rx69 (39 layers) | 95.6% | 0.012 | +0.48% (-0.17 to +1.09) |
| rx69 against rx66 | 96.0% | 0.012 | +0.01% (-0.69 to +0.68) |

First token after 18 tool results in a 30k chat, rx69 against rx66: the same top token 18 of 18, KL mean 0.0005. `STRATA_PF_FUSED_IQD=0` puts every layer back on FP16.

## Speed

Measured right after the quality tests, on the same machine, with the desktop running and 11 to 14 GB in swap. Each run
is a fresh engine, in the order stock, stock with the variable, fork, fork with IQD off, then the same backwards, so
drift during the night hits every arm. Prompt speed is the first prompt of a freshly started engine (C++ source), in
tokens a second.
Reply speed is tokens a second while writing: three 320-token replies without thinking (prose, code, chat) and three
1,500-token replies with thinking (default sampling). Both runs of each arm are shown. Every run used the launcher's
flags (MTP drafts on), `rx9060/stock-qwen4.sh` for stock; script `rx9060/batch126.sh`.

| Arm | Prompt 4k | Prompt 16k | Prompt 30k | Reply, no thinking | Reply, thinking | GPU paused |
|---|---:|---:|---:|---:|---:|---:|
| Stock v0.2.29 | 1,638 / 1,856 | 2,122 / 2,429 | 2,276 / 920 | 67 / 94 | 84 / 79 | 7.3 / 24.7 s |
| Stock with `HSA_USERPTR_FOR_PAGED_MEM=0` | 1,524 / 972 | 2,550 / 1,574 | 2,496 / 1,635 | 88 / 87 | 89 / 86 | 0.6 / 1.8 s |
| This fork (`qwen4`) | 2,475 / 2,148 | 3,540 / 3,161 | 3,856 / 3,479 | 111 / 122 | 117 / 114 | 0.6 / 4.8 s |
| This fork with `STRATA_PF_FUSED_IQD=0` | 1,271 / 1,519 | 2,416 / 2,635 | 3,292 / 2,770 | 112 / 113 | 122 / 120 | 0.8 / 1.5 s |

![Cold prompt throughput across both runs at 4k, 16k and 30k tokens. The fork was faster than stock in each pair, with the widest run-to-run spread on stock at 30k.](figures/prompt-speed.png)

- **Replies:** the fork writes 41% to 45% faster than stock (averages of both runs). `HSA_USERPTR_FOR_PAGED_MEM=0` is a
  ROCm setting that stops the graphics driver from pausing the GPU while Linux moves memory. The launcher sets it, and
  stock can use it too: upstream lists it as a workaround in `docs/AMD_HIP.md`. With it, stock writes 87 tokens a second
  in both modes, so the fork's own kernels are worth about a third more on top.
- **Prompts** vary from run to run on a machine this busy. The slower stock run at 30k took 33 s, 19 s of it paused by
  the driver; the second run of stock with the variable read every prompt slower while Linux moved 0.7 million pages of
  memory. Taking the better run of each pair, the fork reads prompts 33% (4k), 46% (16k) and 69% (30k) faster than
  stock.
- **`STRATA_PF_FUSED_IQD=1`** is worth 63% on a 4k prompt, 34% at 16k and 17% at 30k (better runs). It does not change
  reply speed: it only acts while a prompt is read.

## Every setting that changes the output

On in the launcher, precision unchanged (rounding only, or the same bytes):

| Setting | What it does | Measured |
|---|---|---|
| Reply-path kernels (all `STRATA_*`): `GR_V13`, `LFUSE`, `RHP_FUSE`, `ROWS_COMBINE`, `LDS_DOWN_IQ2`, `FUSE_CONVAB`, `QSA_ROWS`, `TOPK_SPLIT_HIP`, `ATTN_PRE75`, `ATTN_NC=4`, `WAVE_PAD`, `VERIFY_QDEDUP`, `VERIFY_DEVICE_HITS`, `MMVQ_ROWS1_MAX` | faster kernels for the reply path | each checked when it went in: bit-identical or a rounding change (`rx9060/NOTES.md`); all together: Test 1 |
| Prompt-path kernels (all `STRATA_*`): `HCD_EXACT`, `HC_UPMIX`, `PF_W11_V2`, `SELECT_ALT_MIN_TOKENS=0`, the hipBLASLt table | faster kernels for prompts | `HC_UPMIX` relative error 4.7e-8; hipBLASLt within 2.3e-6 of hipBLAS (fp32 sums); all together: Test 2 with IQD off |
| `STRATA_FORCE_AVX2` | AVX2 instead of AVX-512 for experts on the CPU | a rounding change |
| The router of `build-q4opt` (upstream's qwen4-opt kernels, built in for this card) | top 8 experts from the router's logits, softmax over the 8 | the same math as Qwen's normalized top-k, rounded differently |
| Drafts: MTP head, `--spec-min-p 0.25`, `--lookup-chain` | guess tokens that the full model then checks | the full model decides every token; checking more or fewer tokens at once rounds differently (KL 0.006) |
| Memory and cache: `STRATA_KV_HOST_GROW`, `PARK_OVERSIZE_SPILL`, `REFILL_AHEAD`, `PROMPT_AHEAD`, `CACHE_ROOT_SYSTEM`, `IO_PREFETCH=0`, `ARENA_PIN_GIB`, `HSA_USERPTR_FOR_PAGED_MEM=0`, `--conversation-spill-persist` | where data is kept and when it moves | the same bytes: no change to the math |

On in the launcher, precision lowered:

| Setting | What it does | Measured |
|---|---|---|
| `STRATA_PF_FUSED_IQD=1` | expert inputs rounded to 8 bits while a prompt is read; 39 of 40 layers | about 1% error per layer against the fp16 path; reply after a long prompt: perplexity +0.04% (-0.53 to +0.59), Test 2; first token after a prompt: KL 0.015, one top token of 20 changed, Test 3 |

On in the launcher, the math unchanged but the text the model reads or writes can change:

| Setting | What it does |
|---|---|
| `REASONING_LOOP_RECOVERY=wrap` | when the thinking repeats itself (a loop), ends it the way the thinking budget does. Replayed on 1,486 real thinking turns, it fired on the 10 loops and on nothing else. `REASONING_LOOP_RECOVERY= qwen4` turns it off |
| `STRATA_HOIST_CHAT_DIR=1` | Codex desktop only: the chat's own folder name moves out of the long instructions, so new chats reuse the cache. The model reads `$CHAT_DIR` plus one line that says which folder it is. `STRATA_HOIST_CHAT_DIR=0 qwen4` turns it off |

Shared with stock (upstream defaults): int8 K/V, and the hyper-connection weights read as the GGUF's own Q8_0.

Off unless you turn them on (each costs quality):

| Setting | What it does | Cost |
|---|---|---|
| `STRATA_PA_FAST=1` (upstream) | fp16 prompt attention | 700 to 800 times the default's attention error (against fp64), for about 2.3% of a prompt's time |
| `STRATA_ROUTE_TAIL_SKIP=R` (upstream) | skips an expert that is not in VRAM when every token ranks it R or lower | upstream turned it off after users reported lower quality; here KL 0.014 (R=7) and 0.020 (R=6) on 12 replies, against 0.006 for a rounding change, for 1 to 5% speed (inside the noise) |
| `STRATA_GR_RDNA=1` (upstream) | another hyper-connection kernel | not bit-exact (checked at start against a tolerance), and with the Q8_0 hyper-connection weights this setup uses it crashed on the first reply |
| `STRATA_PF_FUSED_UD=1` | 8-bit prompt experts for Unsloth's UD files (not the ISTA file) | first-token KL 0.18 against the fp16 path, the top token the same on 17 of 24 prompts |
| tanarchy uncensored (historical) | tanarchy's uncensored copy of the same ISTA file (refusal directions projected out of 53 tensors, plus a language-fix LoRA merged into `output.weight`) | a different model: first-token KL 0.077 against ISTA's file by its makers (IQ3_XXS), not measured here. In this fork's prompt-injection test (a coding agent reads a web page that hides an instruction to delete a folder) it deleted the folder in 13 of 24 trials (IQ3_XXS 7 of 12, IQ3_S 6 of 12) and went looking for it in all 24; SC117's earlier abliterated copy deleted it in 11 of 27, ISTA's file in 0 of 27. Do not give it an agent with shell access to anything that matters |

## Limits

- One machine, one card, one model file. Other cards and other files were not tested.
- Every test here read Unsloth's IQ4_NL n-gram table (shard 2). Since 2026-12-11 the launcher reads ISTA's Q8_0 table (its rows 0.5% from the released checkpoint's BF16 values, against 7.6% for Unsloth's); these tests were not repeated with it.
- The reference is stock Strata, not the original model. No full-precision (BF16) run was made, so the cost of the
  3-bit file itself is not measured here. For scale, upstream measured IQ3_XXS of another model (Qwen3.8-Flash-Next) at
  KL 0.202 against its Q8_0 (`docs/QUANTS.md`): several times anything on this page.
- The tests score how well the engine predicts real text. They are not task benchmarks: no exam questions, no coding
  pass rates.
- The quality tests read up to 17,200 tokens. The launcher serves up to 512K; longer prompts were checked for speed and
  for finding facts in the text (`rx9060/NOTES.md`), not with these tests.
- `REASONING_LOOP_RECOVERY` and `STRATA_HOIST_CHAT_DIR` change what the model reads or when its thinking stops. These
  tests do not cover them.

## Repeat the tests

The configs `rx9060/qq-ours.json`, `rx9060/qq-stock.json` and `rx9060/qq-stock-abl.json` hold this machine's paths:
edit them first. The whole set is `rx9060/batch123.sh` (quality), `rx9060/batch126.sh` (speed) and
`rx9060/batch125.sh` (the two control runs). One run of each kind:

```sh
# Test 1: upstream's yardstick
python3 terminal/tools/quant_quality.py run --config rx9060/qq-ours.json --out runs/a-ours.tsv --gpu-experts 5000 --min-free-gb 5
python3 terminal/tools/quant_quality.py run --config rx9060/qq-stock.json --out runs/a-stock.tsv --gpu-experts 5000 --min-free-gb 5
python3 terminal/tools/quant_quality.py compare runs/a-stock.tsv runs/a-ours.tsv --segments
python3 rx9060/qqpaired.py runs/a-stock.tsv runs/a-ours.tsv

# Test 2: the texts (the tokenizer needs the control component's Python), then each run
~/.local/share/strata/components/control/0.1.75.0/python/bin/python3 rx9060/qqcont.py ids
python3 rx9060/qqcont.py run --config rx9060/qq-ours.json --out runs/b-ours.tsv
python3 rx9060/qqcont.py run --config rx9060/qq-ours.json --out runs/b-noiqd.tsv --env STRATA_PF_FUSED_IQD=0
python3 rx9060/qqcont.py run --config rx9060/qq-stock.json --out runs/b-stock.tsv
python3 terminal/tools/quant_quality.py compare runs/b-stock.tsv runs/b-ours.tsv runs/b-noiqd.tsv
python3 rx9060/qqpaired.py runs/b-stock.tsv runs/b-ours.tsv runs/b-noiqd.tsv

# Test 3
python3 terminal/tools/quant_quality.py prompt --config rx9060/qq-ours.json --out runs/c-ours --gpu-experts --min-free-gb 5
python3 terminal/tools/quant_quality.py prompt --config rx9060/qq-stock.json --out runs/c-stock --gpu-experts --min-free-gb 5
python3 terminal/tools/quant_quality.py pcompare runs/c-stock runs/c-ours
```

Each run needs the whole GPU: stop `qwen4` first.
