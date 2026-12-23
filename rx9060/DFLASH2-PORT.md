# DFlash2 for Qwen4-35B-A3B on the RX 9060 XT: port scope (2026-12-10, no GPU, nothing downloaded)

**Reopened on 2026-12-23** (NOTES.md "DFlash2 with sampled drafts"): every comparison up to then judged DFlash2's drafts by exact match, while the MTP's went through
rejection sampling. `DRAFTER=dflash2` is an opt-in again from strata.rx72 on. The text below is the plan of 2026-12-10, kept as a record.

User asked: "dflash2 not worth it? thought it was better than mtp", then "Yes, scope it".

## The drafter

RadixArk/Qwen4-35B-A3B-Dflash2 (Apache-2.0, 790 MB BF16 safetensors, 395,158,784 params, 81 tensors; config.json read 2026-12-10):
hidden 2048, 5 layers, 16 query heads over 2 K/V heads (GQA 8), head_dim 128, inter 6144, sliding window 2048, rope theta 1e7,
eps 1e-6, block 8, conv kernel 2 / group 16, selector rank 256 / top-k 16, mask token 248077, taps = the block INPUT of layers
19, 23, 27, 31, 35 (`--draft-tap block-input`). Flash-Next's pack (what the engine was written for): hidden 2560, 32 / 8 heads (GQA
4), taps = layer outputs. Same block-diffusion design (anchor + 7 masks in one pass, dynamic 2-tap conv, bilinear selector).

Acceptance length on the model card (tokens a verify step, block 8, GB300, NVFP4 target, 40,960-token context, temperature 1.0 /
top_p 0.95 / top_k 20, thinking on): HumanEval 4.52, MBPP 4.52, SPEED-Bench coding 3.91 (3.88-3.94 over 5 runs), MT-Bench 2.79,
MATH-500 5.02, GSM8K 5.54, AIME 3.98; greedy +0.2-0.4. Not measured there: depth past 40k, a 3-bit target, prose.

## Why it is not obviously a win here

Today (real use 12-09/10): MTP, --spec 3, 2.09 tokens a window at ~17.5 ms (draft ~1.9 ms of it). On this card every extra token
in a window costs ~2.4-3 ms (decode fit 2.99; lookup-chain batches 59-60: edits 4.0 -> 5.7 tokens a window, 21.5 -> 28.8 ms),
because each token routes to ~8 more experts and 36% of experts are not in VRAM. DFlash2's draft round is ~340 MB of reads
(~260M Q8_0 params + the draft head's rows): ~1.4 ms estimated, vs the MTP's ~1.9. Estimated window W(8) ~31 ms, W(5) ~22.5.
Break-even acceptance length ~3.8 at T = 8, ~2.7 at T = 5. So at the card's numbers: code ~+5..+25%, chat-like text ~-20% at
T = 8. `--draft-conf P` (exists: the window ends where the product of the selector's probabilities drops below P) shortens the
windows where the drafter is unsure, which is what this card needs on prose. `--draft auto` (both drafters, a rule per request)
costs ~0.6 GB more VRAM (~550 fewer cache slots).

## What the port is (code read 2026-12-10)

Already there: the drafter (engine/src/core/dflash2.cpp, kernels/cuda/dflash2.cu, compiled into HIP builds), the server keys
(strata_control/drafting.py: "dflash2": {"pack", "family": "qwen4", "tap": "block-input"}), the pack tool (terminal/tools/
dflash2_pack.py reads every shape from config.json), a config-driven torch port (terminal/tools/dflash2/dflash2_ref.py), a GPU
parity test against it (engine/src/core/dflash2_parity.cpp + tools/dflash2/mk_parity_case.py), the verifier's block-input tap
(verify.cpp: `mixed_` after the hc read), and the window path's taps (read_windows -> df2_win_taps). A Qwen4 config reaches
Dflash2Drafter::load and stops at its shape check (docs/QWEN4_35B.md section 13).

1. **Drafter shape (dflash2.cpp / .cu / kernels/dflash2.hpp).** ~10 places:
   - load(): the check `NH_ != 32 || NKV_ != 8 || HD_ != 128 || rank_ != 256 || N_ != 2560` -> accept GQA 4 or 8, HD 128, rank 256,
     N a multiple of 256 (2048, 2560).
   - Attention: kDf2Kv = 8 / kDf2Gqa = 4 are compile-time. A block of attn_part_kernel holds 32 queries = 4 query heads x 8 rows of
     one K/V head. Generalize to "query blocks" of 4 heads: grid.x = NH / 4 (8 on Flash-Next, 4 on Qwen4), kvh = qb * 4 / GQA (= qb
     on Flash-Next: the same kernel, the same reads), Q index qb * 4 + g, K/V and block-key strides by the runtime NKV, part_ laid
     out [chunk][qb][32][130]; attn_merge_kernel the same, output row NH * HD wide (it says "4096-wide"). gfx1200 runs the generic
     FP32 kernel; the gfx11 WMMA and sm80 TC variants stay Flash-Next-only (shape-gated, fall back to the generic one).
   - The dynamic conv's stride `640` and finish offset `320` (= 4 and 2 x N / group): derive from N_ and group_ (Qwen4: 512 / 256).
   - The ring log's `2560` / `80` row sizes (dflash2.cpp ~788-944, 1074): N_ and N_ / 32.
   - parity tooling: mk_parity_case.py and dflash2_parity.cpp hard-code H = 2560: read it from the pack.
   Not shape-bound (read and checked): gemm kernels (rows in groups of 8, any n_in), norm_rope_qk / kv_ring (heads as arguments),
   conv kernels (H <= 3072), top-k, selector, fc (5 x N -> N), ring 2064 slots (window 2048 + 16).
2. **Prompt-path taps (prefill.cpp).** The batched prompt read only captures OUTPUT taps (df2_tap_rows on m.R after a layer, two
   sites: the per-layer walk ~8312 and the sub-chunk walk ~9827). Qwen4's pack needs the block input of layer tap + 1 (the hc read's
   mixed rows before attention). Without it every prompt read leaves the drafter a context of the wrong tensor. Add a block style
   (Prefill::set_taps gets the style; capture after layer tap + 1's attention-half hc read).
3. **Engine wiring (generate.cpp).** --draft dflash2 --draft-model PACK --draft-tap block-input --draft-fallback none, with our
   draft vocabulary (draft_vocab_en.bin). Unknowns past load() show up at the first start (bind on the native Q6_K head, the
   embedding in mapped host memory, kForkRev bump, the fork's lookup chain / suffix drafts / held_prefix with a DFlash2 window).
4. **Launcher (opt-in).** DRAFTER=dflash2 in run-qwen4-strata.sh: drops --mtp / --mtp-q4 / --mtp-window, adds the flags above,
   --spec 8 and --draft-conf. MTP stays the default until measured.
5. **Download and pack** (needs the user's OK): 790 MB from Hugging Face; dflash2_pack.py -> Q8_0 pack (~540 MB, docs say 539.4).

Risks: the window cost (gate 0); the block-input tap was never checked end to end on Qwen4 (a wrong tap shows as acceptance near
1, gate 1); acceptance lower than the card (3-bit target, depth, prose); the CUDA build and the Flash-Next shape cannot be tested
here (no CUDA, no Flash-Next pack): the generalization must leave the Flash-Next path's arithmetic unchanged (qb == kvh); VRAM
~+150 MB over the MTP (~130 cache slots).

## Order, with gates (stop at a failed gate and record it in NOTES.md)

- **Gate 0 (no port, no download, ~8 min GPU): rx9060/batch91.sh.** MTP forced to full windows (--spec 3 / 5 / 8, min-p 0, lookup
  chain off) on stories at 27k and code edits; verify ms a window = ms/window - draft. Gives W(T) on this card. Go if the
  break-even acceptance at T = 8 (W(8) + 1.4 ms over today's window, x 2.09) is <= ~3.5 on code; stop if >= ~4.2.
  **Result (batch 91, 2026-12-10 ~04:00):** verify 17.04 / 21.99 / 30.25 ms at T = 3 / 5 / 8 (stories at 27k, MTP forced
  full); break-even ~3.1 tokens a window on prose and ~3.85 on fresh code at T = 8 (~2.3 on prose at T = 5). Card: code
  3.9-4.5, MT-Bench 2.79. Grey zone: neither go nor stop; Gate 1 decides, at the cost of the download and item 1.
- Step 1: download + pack (CPU). Step 2: items 1 and 3 (one build). dflash2_parity on a synthetic Qwen4-shaped case (GPU, ~1 min):
  rows' cosine ~1, the walk's tokens equal to the torch port.
- **Gate 1 (~20 min GPU).** Acceptance on real shapes before the prompt-tap port: prompts read entirely through 8-wide windows
  (STRATA_PROMPT_WINDOW_T=8, --short-read 100000, 2-4k-token prompts: correct taps from the verifier), suites edit / patch / a
  prose story with thinking, --draft-conf 0.2 / 0.35 / 0.5 vs the MTP launcher. Go if code >= +10% and prose >= -3% at some P.
  **Result (batch 94, 2026-12-10 ~05:30; items 1-3 done, strata.df2b, rx9060.7; parity cos >= 0.998, 7 of 7 tokens):** two
  rounds of think / patch / storyn at 27k. Best is conf 0.35: 2.51 tokens a window (MTP 2.20) at 21.1 ms (MTP 17.6; draft
  3.03 vs 1.89 ms), 119 vs 124 t/s overall; chat +0%, story 0%, patch -7%. conf 0.5 / 0.2: 113-115. **Not a go as default**;
  kept opt-in (launcher DRAFTER=dflash2). Open levers: the draft round (3.0 ms against a ~1.2 ms byte floor; trace batch 97),
  the lookup draft-skip on HIP (STRATA_DF2_LOOKUP_SKIP, batch 96), a narrower cap (--spec 4 / 5, batch 95).
- Step 3: item 2 (prompt-path block taps); check: acceptance after a batched read equals the windows-read case. **Done**: 1.95
  tokens a window read through windows vs 1.99-2.02 batched (story, batch 94 d35w). Step 4: item 4.
- **Gate 2 (~45 min GPU).** Full A/B at depth (storyn at 27k and 105k, edit, patch, turns), kldec at the floor (verification is
  exact by construction), smoke + pictures. Decide the launcher default; `--draft auto` (per-request MTP / DFlash2) only if
  prose and code disagree and the VRAM cost is worth it.

Effort: item 1 ~a session of writing + one build (dflash2.cu is HIP and CUDA: build what this box can, say CUDA was not built);
item 2 ~half a session; items 3-4 small. (Items 1-3 were written directly by Claude on 2026-12-10, no Codex.)

**2026-12-12 (batch 127, NOTES.md "Tried on this card"):** Gate 1 ran with ~800 cache slots too few (DF2_RESERVE_MIB=700). At
100, conf 0.35 about ties the MTP on short prompts; batch 128 (27k and
105k, also incoai's long-context fine-tune): all three drafters within noise, MTP 111.8 / RadixArk 110.0 / incoai 108.4 t/s.
