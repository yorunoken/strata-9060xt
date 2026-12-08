# First prompt after a cold start on the RX 9060 XT

**Launcher recommendation:** add only `export HSA_USERPTR_FOR_PAGED_MEM=0` to the existing `strata.topk` launcher. This is a ROCm environment setting. The A/B used `strata.cold` with the experimental engine switches off. The original launcher and binary were left untouched.

On the RX 9060 XT, the first 43,625-token prompt took **11.72 to 12.98 s (3,362 to 3,721 tok/s)** across four cold starts with that setting, versus **12.43 to 17.77 s (2,456 to 3,509 tok/s)** in the paired controls. Median prefill improved from **13.05 to 12.36 s**. The clearest change was driver eviction, **0.007 to 0.320 s** versus **0.437 to 5.963 s**. Warm prefill had the same 11.44 s median. Counting startup as well, ready time plus first HTTP response was effectively tied at 21.35 versus 21.51 s. The original 22.94 s request had an estimated 9.08 s of driver eviction across prefill and decode.

Reading one layer ahead saved 0.30 and 1.63 s in two pairs. Deferring the parking pools saved 1.12 GiB of anonymous RAM at ready and 0.37 and 0.95 s of prefill. These timing differences sit within the desktop’s run-to-run spread. Trimming pages and locking K/V plus embeddings did not yield a repeatable gain. Priming added 6.8 to 7.8 s to ready time with mixed results. A 512 MiB cache could no longer park the benchmark chat. The combined ROCm and layer-ahead comparison stopped after one completed on arm.

## The original 43,620-token request

The saved engine log matches the reported request exactly. The prompt took 22.937 s at 1,901.7 tokens/s. Generating 71 tokens took another 1.161 s. At the reported warm rate of 3,500 to 3,650 tokens/s, the same token count would take 11.95 to 12.46 s. The implied cold gap is 10.47 to 10.99 s.

The driver reported 18.162 s of eviction during this request. This engine sums counters for the discrete GPU and the iGPU. Earlier measurements on this host found that both usually count the same eviction, giving an estimate of **9.08 s paused during prefill and decode combined**. This log has neither individual device deltas nor per-chunk phases. Subtracting the full pause from prefill would overstate its contribution if some of it landed during decode. [Saved engine log](/home/yorunoken/.local/state/strata-rx9060/engine.log#L5782)

The first storage line in this log covers process start through the end of the first response. It reports 23.515 GB and 38,657 major faults. The engine subtracts a zero-initialized previous sample, which it first updates **after** reporting the request. Startup alone filled 8,458 expert slots (9.32 GiB of VRAM) in 5.1 s. Batch 43's first-request storage line has the same accounting issue. Measuring re-reads during prefill requires a separate sample at POST. [Counter implementation](engine/src/program/generate.cpp) · [Batch 43](rx9060/NOTES.md#L706)

The prompt path already takes experts from VRAM for slots outside its loan. The largest prompt loan on this launch covered 4,831 of 8,458 slots, leaving at least 3,627 resident slots intact. On this model the launcher runs 39 layers with fused int8 prompt experts. The conversation cache received a **3,328 MiB budget**. Its idle segment pool can use a quarter, and ready checkpoints can use up to a twelfth. The engine separately reported 2.58 GiB of pinned host K/V. The budget alone cannot account for 3,328 MiB of pinned RSS at startup. [Expert stream](engine/src/prefill/prefill.cpp) · [Pool sizing](engine/include/strata/core/park_pool_policy.hpp)

The refill estimate also depends on the I/O mode. In the archived batch 44 controls that match today's `STRATA_IO_PREFETCH=0`, engine prompt time exceeded prefill wall time by 677 and 669 ms on 25,489 tokens. That residual includes refill and all other work outside the prefill call. Batch 43's 3.7 s residual used a different configuration. The new harness enables the engine's refill timer. [First off arm](rx9060/runs/io-off1/engine.log) · [Second off arm](rx9060/runs/io-off2/engine.log)

## Experiment

Hardware is a 16 GiB RX 9060 XT (gfx1200), a Ryzen 5 9600X, 30 GiB system RAM and a Samsung 980 PRO 2 TB on ext4. The launcher uses the SC117 Qwen4-35B-A3B GSQ IQ3_XXS trunk, mmap experts, vision, a 262,144-token context, a 32,768-token resident KV window and `STRATA_IO_PREFETCH=0`.

- `STRATA_COLD_TRIM=1` asks Linux to release clean file pages for experts in VRAM below the first slot the prompt may borrow. File-only experts, the entire potential loan and shared boundary pages are kept. The switch runs once during server setup and reuses the engine's existing page-release code. Its byte count describes ranges advised. The kernel decides how many pages it actually frees. [Server setup](engine/src/program/generate.cpp) · [Page release](engine/src/core/expert_source.cpp)
- `STRATA_COLD_CHUNKS=1` with `STRATA_PREFILL_TIMING=1` reports chunk wall time, process storage reads, major faults and the deltas of the existing compute-stream phase counters. The new engine switches require the value `1`. [Chunk trace](engine/src/prefill/prefill.cpp)
- `STRATA_COLD_PRIME=1` runs after GPU graph warmup, just before the server signals ready. For the largest loan it enumerates file-backed misses and borrowed slots. It walks each layer's gate, up and down tensors, calling `MADV_POPULATE_READ` only for runs of consecutive needed expert slices. It issues no GPU copies. The ordinary demand path can still read any page reclaimed later. [Mapped GGUF reader](engine/src/core/expert_source.cpp) · [Reader declaration](engine/include/strata/core/expert_source.hpp)

- `STRATA_COLD_AHEAD=1` uses the existing page-warming worker during the first large streamed chunk on a single GPU. The main thread supplies the next layer’s file-tier expert IDs after accounting for the actual loan. The worker calls the same range-population routine as prime and can skip stale jobs if it falls behind. Memory copies and compute still use the original stream plan. [Prompt stream](engine/src/prefill/prefill.cpp)
- `STRATA_COLD_LOCK=1` asks Linux to lock the CPU mappings for the native host embedding and the main streaming K/V. HIP had already made them accessible to the GPU. The OS lock lasts for the mapping's lifetime and a refused lock leaves the normal allocation usable. [Native embedding](engine/src/core/native_head.cpp) · [K/V setup](engine/src/program/generate.cpp)
- `STRATA_COLD_LAZY_PARK=1` defers the segment and checkpoint pools’ speculative fills until the first eligible conversation park. Checkpoints needed sooner still allocate on demand. This keeps the full configured parking budget for the next chat. [Park pools](engine/src/program/generate.cpp)

- The batch runner uses port 8098, a private state directory, vision on and a fixed 2,600 MiB reserve. Desktop VRAM use can still move the auto-sized slot count. It drops the model and pack files by file descriptor and records trunk residency with `fincore`. The client measures the test engine from immediately before POST through the response. The first prompt is fixed across arms. A different opening forces the warm read. Request wall time includes HTTP and generation. Engine prompt time excludes generation. [Batch runner](rx9060/batch71.sh) · [Bench client](rx9060/sbench.py)

## Measurements

A read of the first 12 GiB of the trunk with `dd iflag=direct bs=16M count=768` took 2.081 s, or 6.19 GB/s. The four trim arms' first chunks read 4.95 to 6.59 GB in 3.99 to 15.60 s, or 0.40 to 1.65 GB/s over the whole chunk. Chunk wall also contains computation and eviction stalls. It cannot measure active-drive transfer speed. The third chunk read at most 10 MB in these arms. [Drive result and batch output](rx9060/runs/cold71/queue.log)


## Reading the measurements

The server logged 43,625 new tokens and zero reused tokens for every first and warm request. The GPU prefilled 43,620 in three equal chunks of 14,540. The engine also consumed the five-token tail. The warm prompt shares its length and source with the cold prompt and has a different first user token. All first responses generated 43 tokens. Both rates use engine prompt time, including loan refill.

The request starts immediately before the client posts to the test server. Process `read_bytes` measures storage I/O charged to that engine during the request, including its workers and any swap I/O charged there. It cannot identify individual files. KFD seconds are the larger of the two per-device `evicted_ms` deltas over the HTTP request, including decode. Subtracting them from engine prefill can only approximate time free of eviction. Host page-ins (`pgpgin` in KiB) and swap counters include all processes. MemAvailable is the value just before the POST. Each run also has two-second memory samples, per-chunk bytes and faults, and all phase timings in `engine.log`.

The slow phase moved between runs. In c71-a1v the first gate/up interval covered 6.66 s, compared with 0.74 s in c71-a2. In c72-a1r, the second chunk spent 37.84 s in the HC write interval. In c73-a1, the third chunk took 35.74 s while reading about 10 MB. Those GPU event intervals include queue suspension. The corresponding control measured 54.15 s of real pauses across the request. A faster SSD read alone cannot recover this time. [Gate/up](rx9060/runs/c71-a1v/engine.log) · [HC write](rx9060/runs/c72-a1r/engine.log) · [Late stall](rx9060/runs/c73-a1/engine.log)

### Individual comparisons

- **Trimming pages for unborrowed slots (71).** The switch advised 3,726 MiB in 185 to 192 ms. Request reads increased from 6.26 / 6.37 GB to 7.79 / 7.73 GB. One pair got faster and one slower. The third chunk read at most 10 MB in all four arms. [B1 trace](rx9060/runs/c71-b1/engine.log) · [Batch 71 log](rx9060/runs/cold71/queue.log)
- **512 MiB conversation cache (72).** Paired prompt times improved from 54.75 to 32.33 s and from 26.86 to 19.95 s. The desktop also settled over those four runs, with real pauses of 40.04, 20.63, 15.25 and 8.06 s in run order. The cap lowered ready-time anonymous RSS from about 2,202 to 1,182 MiB. Shared RSS stayed at 4,575 MiB. The engine skipped parking the 726 and 727 MiB snapshots under the cap. [Control](rx9060/runs/c72-a1r/engine.log) · [Capped](rx9060/runs/c72-b1r/engine.log)
- **Populating before ready (73).** The switch populated 7,783 / 7,798 MiB in 5.04 / 6.33 s. Ready moved from 8.80 / 9.43 to 16.60 / 16.21 s. Reads after POST fell from 11.79 / 6.62 to 2.63 / 4.20 GB. The first pair won 54.05 s of prompt time, the second lost 19.49 s. In that second primed arm the slowest chunk was the second, at 24.54 s for 0.10 GB. [Batch 73 log](rx9060/runs/cold71/primequeue.log)
- **One layer ahead (75).** Controls took 13.16 / 13.91 s. Reading ahead took 12.87 / 12.28 s. The second chunk read about 0.10 GB in both on arms, down from 1.18 / 0.86 GB off. The first chunk itself was slower in pair one (4.83 to 5.16 s) and faster in pair two (5.45 to 4.32 s). Both control requests had about 1.2 s of eviction, well below the original incident. [Batch 75 log](rx9060/runs/cold71/aheadqueue.log)
- **ROCm paged host memory (74 and 77).** With `HSA_USERPTR_FOR_PAGED_MEM=0` the four cold prompts took 12.98 / 12.64 / 11.72 / 12.08 s. Paired controls took 17.77 / 12.45 / 13.65 / 12.43 s. Median cold prefill improved from 13.05 to 12.36 s (5.3%), with real eviction falling from 1.42 to 0.12 s. The on arms ran at 3,362 to 3,721 tok/s. The off range was 2,456 to 3,509. The warm medians were both 11.44 s. With userptr disabled an on arm swapped out 652k host pages yet spent only 0.32 s evicted. Engine shared RSS before the prompt was 0 versus 4,575 MiB. This is a change in how the driver backs and accounts for its buffers. It does not establish a 4,575 MiB physical saving. [Local ROCm workaround](docs/AMD_HIP.md#linux-verify-timeouts-while-the-kernel-reclaims-host-memory) · [First comparison](rx9060/runs/cold71/hsaqueue.log) · [Repeat](rx9060/runs/cold71/repeatqueue.log)
- For those same eight runs, median ready time was 7.95 s off and 8.60 s on. Median ready time plus HTTP response time was 21.35 s off and 21.51 s on. That sum excludes the bench client's fixture preparation. The measured gain is in the first request made to an already-ready server. The first 43 generated tokens ran at a median 85.1 tok/s off and 84.3 on. Short decode samples show no clear change. [Per-arm request and ready logs](rx9060/runs)
- **Start the park pools on first use (78).** Anonymous RSS at ready fell from 2,204 / 2,203 to 1,055 / 1,055 MiB, with the full automatic conversation budget. First prompt times fell from 12.66 / 14.83 to 12.29 / 13.88 s. The first park of the 43,667-token conversation succeeded in every arm. It cost 141 / 265 ms on and 90 / 84 ms off. The two warm requests took 12.70 / 11.57 s on and 11.41 / 11.19 s off. Keeping the automatic budget and deferring pool fills buys memory with a measured cost on the next chat switch. [Default](rx9060/runs/c78-a1/engine.log) · [Deferred](rx9060/runs/c78-b1/engine.log)
- **Locking the K/V and embedding in Linux (76).** Both on arms logged 970 MiB of embedding and 2,640 MiB of K/V successfully locked. The process reported 3,610 MiB in VmLck. First prompts took 13.06 / 21.97 s on versus 13.25 / 21.31 s off. The second pair spent 10.31 / 9.57 s in eviction with the lock on / off. These two mappings accounted for much of the GPU-visible host memory, and locking them did not prevent the long pause. [Batch 76 log](rx9060/runs/cold71/lockqueue.log) · [Lock confirmation](rx9060/runs/c76-b2/engine.log)


## Batch 80 and qualification

Batch 80 tested `HSA_USERPTR_FOR_PAGED_MEM=0 STRATA_COLD_AHEAD=1` against both options off. A1 took 37.84 s (1,153 tok/s, 25.53 s evicted), B1 took 11.76 s (3,709 tok/s, 0.049 s evicted), and A2 took 15.03 s (2,902 tok/s, 2.05 s evicted). **B2 was stopped mid-arm and is void.** Its partial log is excluded from all results and spreads. B1 establishes a fast combined run with matching logits. A single completed on arm cannot establish an advantage over the ROCm setting alone. [Batch 80 log](rx9060/runs/cold71/comboqueue.log)

### Passed

For the 16,391-token parity request the engine prefilled 16,386 tokens in two 8,193-token chunks, then consumed the tail. Each comparison below used `cmp` on the complete 993,280-byte FP32 first-token logit dump. The common SHA-256 was `c39882fd81b95fb09ffad1e4b4d12426e02f1c158c27d935a62820cdd2b7bcd9`. Every completed 43,625-token first request also matched the same reference request byte for byte. For layer-ahead, that first request exercised the one-time worker. The later 16k request ran after the worker had finished.

| Option | 16k first logits | Cold 43.6k first logits | Deep needles |
|---|---|---|---|
| `STRATA_COLD_TRIM=1` | Passed | Passed | 3/3 |
| `--conversation-cache-mib 512` | Passed | Passed | 3/3 |
| `STRATA_COLD_PRIME=1` | Passed | Passed | 3/3 |
| `HSA_USERPTR_FOR_PAGED_MEM=0` | Passed in both batches | Passed | 3/3 twice |
| `STRATA_COLD_AHEAD=1` | Passed after the first request | Passed with worker active | 3/3 |
| `STRATA_COLD_LOCK=1` | Passed | Passed | 3/3 |
| `STRATA_COLD_LAZY_PARK=1` | Passed | Passed | 3/3 |
| ROCm setting plus layer-ahead | Passed in B1 after the first request | Passed in B1 with worker active | Not run |
| `STRATA_COLD_CHUNKS=1` diagnostic | Not run against tracing off | Not run against tracing off | Enabled for every deep run |

Deep fills were 103,637 to 103,641 tokens, with needles at 10%, 50% and 90%. The gfx1200 target built in `build-q4opt` with `-DSTRATA_Q4_OPT=1`. The final `strata.cold` and build output have SHA-256 `2065136120e7b9c7582131d2f673d5c0ef0872f0b89b964c2e4db768637d7861`. The frozen `strata.topk` hash still matches its original report. [Build log](rx9060/runs/cold71/build-lazy.log) · [Original binary hash](rx9060-topk-REPORT.md)

### Failed or void

No completed numerical parity comparison failed. The first harness attempt mistook a bench child for another engine. A retry missed the renamed engine PID, and an early cap arm failed in the shell harness. Those attempts were excluded. The corrected series uses c71-a1v and the c72 restart. Batch 75 B2 logged and finished every request, including 3/3 needles, before its wrapper hit a shell read error during teardown. Port 8098 was released. Batch 80 B2 was interrupted before completing its suites. [Initial attempts](rx9060/runs/cold71/queue.log) · [Cap retry](rx9060/runs/cold71/capqueue.log) · [Batch 75](rx9060/runs/cold71/aheadqueue.log)

### Not run

The separate batch 79 parity check with a single 16,384-token GPU chunk as the first request, including its comparison against `strata.topk`, did not start. The combined configuration’s deep run also did not start. The warm rate and repeated cold runs here apply to this model, desktop and 16 GiB card.

## Per-arm measurements

A is the control in each batch. B enables the option named above. The warm run immediately follows the cold one. The table excludes void arms. Each linked engine log contains phase milliseconds, physical bytes charged to the engine and major faults per chunk. Each directory also contains request-scoped vmstat and process deltas, sampled MemAvailable, and before/after file-residency records. Batch 71 ready times are rounded polling measurements.

| Run | Ready s | Prompt s | Tok/s | HTTP s | Request GB | Major faults | KFD s | Available MiB | Swap out / in (k pages) | Host page-ins GiB | Chunk 1 / 2 / 3 s | Refill s | Warm prompt s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| [c71-a1v](rx9060/runs/c71-a1v) | ~10 | 20.55 | 2,122 | 21.09 | 6.26 | 21,802 | 7.25 | 10,519 | 349 / 54 | 6.27 | 12.63 / 3.48 / 3.85 | 0.56 | 11.08 |
| [c71-b1](rx9060/runs/c71-b1) | ~8 | 13.04 | 3,344 | 13.58 | 7.79 | 21,420 | 1.12 | 11,225 | 140 / 7 | 7.38 | 3.99 / 4.85 / 3.62 | 0.56 | 11.07 |
| [c71-a2](rx9060/runs/c71-a2) | ~8 | 13.04 | 3,344 | 13.57 | 6.37 | 23,596 | 0.41 | 11,460 | 8 / 5 | 6.12 | 4.22 / 4.12 / 4.12 | 0.56 | 12.55 |
| [c71-b2](rx9060/runs/c71-b2) | ~10 | 23.66 | 1,844 | 24.21 | 7.73 | 22,270 | 11.86 | 11,015 | 36 / 195 | 8.21 | 15.60 / 3.84 / 3.58 | 0.61 | 11.32 |
| [c72-a1r](rx9060/runs/c72-a1r) | 8.69 | 54.75 | 797 | 55.59 | 7.55 | 259,018 | 40.04 | 10,828 | 1059 / 903 | 13.48 | 6.76 / 41.77 / 3.96 | 1.97 | 13.04 |
| [c72-b1r](rx9060/runs/c72-b1r) | 9.10 | 32.33 | 1,349 | 32.86 | 5.92 | 27,781 | 20.63 | 11,597 | 760 / 476 | 8.13 | 4.44 / 7.50 / 19.79 | 0.57 | 10.89 |
| [c72-a2](rx9060/runs/c72-a2) | 9.62 | 26.86 | 1,624 | 27.39 | 6.28 | 22,135 | 15.24 | 10,793 | 63 / 57 | 6.48 | 19.04 / 3.46 / 3.78 | 0.55 | 11.18 |
| [c72-b2](rx9060/runs/c72-b2) | 8.89 | 19.95 | 2,187 | 20.69 | 7.77 | 25,172 | 8.06 | 11,618 | 285 / 44 | 8.07 | 10.92 / 3.57 / 3.71 | 1.71 | 11.29 |
| [c73-a1](rx9060/runs/c73-a1) | 8.79 | 67.53 | 646 | 68.37 | 11.79 | 637,456 | 54.15 | 9,111 | 852 / 409 | 13.15 | 25.55 / 5.51 / 35.74 | 0.69 | 12.81 |
| [c73-b1](rx9060/runs/c73-b1) | 16.59 | 13.48 | 3,236 | 14.27 | 2.63 | 38,675 | 0.18 | 10,220 | 216 / 65 | 3.02 | 4.18 / 3.50 / 3.67 | 2.10 | 11.29 |
| [c73-a2](rx9060/runs/c73-a2) | 9.43 | 15.51 | 2,813 | 16.28 | 6.62 | 31,882 | 3.71 | 10,403 | 166 / 163 | 7.53 | 4.93 / 5.93 / 3.73 | 0.59 | 16.26 |
| [c73-b2](rx9060/runs/c73-b2) | 16.21 | 35.00 | 1,246 | 35.61 | 4.20 | 108,044 | 23.19 | 10,560 | 764 / 509 | 9.75 | 5.98 / 24.54 / 3.81 | 0.64 | 11.81 |
| [c74-a1](rx9060/runs/c74-a1) | 8.60 | 17.77 | 2,456 | 18.30 | 5.97 | 21,369 | 5.96 | 11,027 | 70 / 133 | 6.39 | 8.13 / 4.72 / 3.61 | 1.02 | 11.39 |
| [c74-b1](rx9060/runs/c74-b1) | 9.73 | 12.98 | 3,362 | 13.53 | 6.42 | 139,537 | 0.32 | 11,004 | 652 / 158 | 6.82 | 3.85 / 4.42 / 4.02 | 0.66 | 11.55 |
| [c74-a2](rx9060/runs/c74-a2) | 8.22 | 12.45 | 3,504 | 13.05 | 7.26 | 23,005 | 0.44 | 9,122 | 131 / 129 | 7.73 | 4.20 / 3.59 / 4.01 | 0.62 | 11.50 |
| [c74-b2](rx9060/runs/c74-b2) | 8.50 | 12.64 | 3,451 | 13.21 | 5.84 | 23,291 | 0.18 | 10,758 | 242 / 35 | 5.84 | 4.20 / 4.08 / 3.71 | 0.62 | 11.50 |
| [c75-a1](rx9060/runs/c75-a1) | 7.26 | 13.16 | 3,314 | 13.70 | 6.04 | 22,177 | 1.20 | 10,966 | 31 / 32 | 5.98 | 4.83 / 3.71 / 3.98 | 0.61 | 12.77 |
| [c75-b1](rx9060/runs/c75-b1) | 7.37 | 12.87 | 3,390 | 13.51 | 5.50 | 18,951 | 1.09 | 10,666 | 128 / 9 | 5.49 | 5.16 / 3.45 / 3.62 | 0.61 | 11.16 |
| [c75-a2](rx9060/runs/c75-a2) | 8.23 | 13.91 | 3,136 | 14.46 | 6.39 | 22,740 | 1.26 | 10,269 | 142 / 75 | 6.43 | 5.45 / 4.06 / 3.76 | 0.62 | 12.38 |
| [c75-b2](rx9060/runs/c75-b2) | 8.42 | 12.28 | 3,552 | 12.82 | 4.83 | 17,044 | 0.71 | 10,279 | 1 / 22 | 4.85 | 4.32 / 3.63 / 3.73 | 0.57 | 11.12 |
| [c76-a1](rx9060/runs/c76-a1) | 7.67 | 13.25 | 3,294 | 13.78 | 5.91 | 23,098 | 1.46 | 11,278 | 108 / 78 | 6.02 | 4.31 / 4.67 / 3.65 | 0.59 | 12.60 |
| [c76-b1](rx9060/runs/c76-b1) | 7.68 | 13.06 | 3,340 | 13.59 | 5.80 | 21,608 | 1.31 | 10,935 | 12 / 9 | 5.56 | 4.39 / 3.51 / 4.38 | 0.75 | 11.54 |
| [c76-a2](rx9060/runs/c76-a2) | 7.57 | 21.31 | 2,047 | 21.84 | 6.00 | 21,793 | 9.57 | 10,790 | 58 / 28 | 5.97 | 12.82 / 4.09 / 3.78 | 0.58 | 11.26 |
| [c76-b2](rx9060/runs/c76-b2) | 8.18 | 21.97 | 1,985 | 22.52 | 6.17 | 22,043 | 10.31 | 11,010 | 64 / 25 | 6.03 | 13.94 / 3.62 / 3.80 | 0.59 | 11.41 |
| [c77-a1](rx9060/runs/c77-a1) | 7.26 | 13.65 | 3,196 | 14.18 | 5.92 | 23,869 | 2.26 | 10,863 | 436 / 197 | 6.55 | 4.22 / 3.60 / 3.59 | 2.22 | 13.70 |
| [c77-b1](rx9060/runs/c77-b1) | 7.47 | 11.72 | 3,721 | 12.25 | 5.67 | 23,747 | 0.01 | 11,184 | 454 / 26 | 5.63 | 3.93 / 3.52 / 3.63 | 0.61 | 11.31 |
| [c77-a2](rx9060/runs/c77-a2) | 7.68 | 12.43 | 3,509 | 12.97 | 6.28 | 21,583 | 0.57 | 10,575 | 24 / 118 | 6.62 | 4.20 / 3.75 / 3.84 | 0.62 | 11.33 |
| [c77-b2](rx9060/runs/c77-b2) | 8.70 | 12.08 | 3,612 | 12.61 | 5.59 | 22,610 | 0.07 | 10,546 | 270 / 46 | 5.57 | 3.88 / 3.92 / 3.66 | 0.59 | 11.37 |
| [c78-a1](rx9060/runs/c78-a1) | 7.68 | 12.66 | 3,446 | 13.20 | 6.03 | 21,905 | 0.14 | 11,064 | 163 / 21 | 5.83 | 4.83 / 3.51 / 3.71 | 0.58 | 11.41 |
| [c78-b1](rx9060/runs/c78-b1) | 7.05 | 12.29 | 3,549 | 12.82 | 5.65 | 24,286 | 0.62 | 11,983 | 29 / 9 | 5.46 | 4.01 / 4.01 / 3.66 | 0.59 | 12.70 |
| [c78-a2](rx9060/runs/c78-a2) | 7.38 | 14.83 | 2,941 | 15.37 | 6.15 | 21,728 | 3.17 | 10,418 | 28 / 100 | 6.34 | 7.02 / 3.51 / 3.71 | 0.56 | 11.19 |
| [c78-b2](rx9060/runs/c78-b2) | 7.26 | 13.88 | 3,143 | 14.40 | 5.77 | 23,849 | 1.55 | 11,589 | 191 / 18 | 5.76 | 4.35 / 4.58 / 4.33 | 0.60 | 11.57 |
| [c80-a1](rx9060/runs/c80-a1) | 7.58 | 37.84 | 1,153 | 38.38 | 5.96 | 23,317 | 25.53 | 11,070 | 544 / 346 | 7.33 | 5.10 / 27.96 / 4.05 | 0.69 | 12.49 |
| [c80-b1](rx9060/runs/c80-b1) | 8.61 | 11.76 | 3,709 | 12.29 | 3.67 | 12,605 | 0.05 | 11,076 | 13 / 13 | 3.70 | 3.97 / 3.49 / 3.66 | 0.61 | 11.47 |
| [c80-a2](rx9060/runs/c80-a2) | 7.19 | 15.03 | 2,902 | 15.87 | 6.41 | 60,502 | 2.05 | 10,657 | 178 / 61 | 6.63 | 5.54 / 4.25 / 4.20 | 1.01 | 12.52 |
