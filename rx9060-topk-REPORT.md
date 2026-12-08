# HIP QSA top-k for Qwen4 decode windows

On the RX 9060 XT, the opt-in selector returned the same 2,051 IDs in the same order in all 144 comparisons. With four queries, one captured top-k call fell from **73.02 to 33.56 µs at 105k cells** and from **105.21 to 41.84 µs at 239k**. These are selector timings. Full-window latency, generation speed and scorer overlap were not measured.

## What changed

- The verifier sizes scratch before graph capture and shares it across successive QSA layers. Each verifier owns its buffer. It uses 38,208 bytes per query, up to 152,832 bytes. With the switch unset, the size is zero and the verifier uses the existing dispatch. [Arena sizing](engine/src/core/verify.cpp#L1292) · [Allocation](engine/src/core/verify.cpp#L1327) · [Verify window call](engine/src/core/verify.cpp#L2586) · [Scratch member](engine/include/strata/core/verify.hpp#L885)
- The switch is exactly `STRATA_TOPK_SPLIT_HIP=1`. It applies on gfx1200 wave32 for one to four queries, without an active-block count, when capacity exceeds 33,792 blocks. The launcher's 262,144-cell capacity gives a 65,538-block row stride, so the switch also covers short live windows. The existing `STRATA_TOPK_OLD` override takes precedence. [Scratch contract](engine/include/strata/kernels/qsa_select.hpp#L112) · [Eligibility](engine/src/kernels/cuda/qsa_select.cu#L3236) · [Dispatch](engine/src/kernels/cuda/qsa_select.cu#L3258)
- I ported the compute-6.x multi kernels. Their scans already use 32 lanes, and their first pass initializes caller-owned scratch. The Turing split uses device globals, an extra clear, and fixed 2,048-block chunks. The multi kernels divide the **live** blocks among all workgroups on each replay. Four integer histogram passes find the weighted cutoff. A count pass and an emit pass keep the earliest tied cells and write IDs in ascending order. All six launches use the capture stream. [Live partition](engine/src/kernels/cuda/qsa_select.cu#L1769) · [Histogram](engine/src/kernels/cuda/qsa_select.cu#L1822) · [Count](engine/src/kernels/cuda/qsa_select.cu#L1888) · [Emit](engine/src/kernels/cuda/qsa_select.cu#L1932)
- Each workgroup has 256 threads. The chosen grid uses **32 workgroups per query for one to three queries, and 24 per query for four**. That gives 32, 64, 96 or 96 workgroups on 32 CUs. At 239k with four queries, 8, 16 and 24 workgroups per query took 67.37, 47.31 and 41.69 µs in the grid sweep. At 32 per query, two runs took 92.35 and 91.77 µs. The cause of that jump was not profiled. [Grid and launches](engine/src/kernels/cuda/qsa_select.cu#L3208)

## Parity and time per call

The HIP target already existed in `build-q4test`. I extended it with `--split-hip` and registered the test with CTest. The program captures a one-node wide graph and a six-node split graph once per query count. It checks the node counts and replays the same graphs at changing depths. Buffers have different initial ID values so missing writes fail the comparison. [Score fixtures](engine/src/kernels/qsa_topk_parity.cpp#L34) · [Capture and comparison](engine/src/kernels/qsa_topk_parity.cpp#L116) · [CTest](engine/cmake/strata_gpu_engine.cmake#L1232)

At each depth, both the exact depth and depth + 3 were tested with consecutive queries. The second window gives a partial tail even for a single query. Each window used random FP32 scores, rounded random scores with many ties, and all-equal scores. All **738,360 ID positions** matched bitwise across 360 query rows. The existing `--selftest` also passed all 18 cases with the switch unset.

Each entry below is **wide / split** in µs per top-k call. The times use the exact depth and random scores. Each is the median of seven HIP-event samples of 48 graph replays. The arm order alternated between samples. Both arms used the same scores and row stride on the RX 9060 XT, ROCm 7.14.1, gfx1200 wave32.

| Live cells | 1 query | 2 queries | 3 queries | 4 queries |
|---:|---:|---:|---:|---:|
| 8,000 | 44.49 / 25.73 | 39.87 / 24.89 | 43.17 / 25.96 | 43.06 / 25.81 |
| 27,000 | 45.17 / 24.68 | 41.39 / 25.38 | 45.43 / 26.73 | 47.76 / 27.36 |
| 64,000 | 48.29 / 26.04 | 53.12 / 26.85 | 56.52 / 28.45 | 56.55 / 29.38 |
| 105,000 | 72.05 / 28.85 | 73.68 / 29.86 | 77.39 / 32.08 | 73.02 / 33.56 |
| 160,000 | 83.10 / 31.06 | 87.91 / 32.37 | 90.85 / 34.82 | 90.89 / 37.00 |
| 239,000 | 100.34 / 34.87 | 107.48 / 36.06 | 107.25 / 39.43 | 105.21 / 41.84 |

## Default-path code bytes

I saved the original optimized executable and selector object before editing. I extracted the gfx1200 ELF from the selector's HIP bundle in each executable and checked it against the corresponding build object. Across **all 26 original kernels**, all 228,284 instruction bytes and every kernel metadata record matched. This covers the wide, register and reference selectors and the score kernels. Each kernel descriptor matched apart from its relocated entry offset. The final image contains six additional kernels.

The SHA-256 of the wide kernel's 5,124 instruction bytes is `f8f862931834b5da96c43501610f0b3eb4563cb072078cddf17265b54a46e85a` in both builds. The SHA-256 over the 26 original bodies in mangled-name order is `1af193d86d652959e4cad0cd6f9f7b81ce8351fd127f0b4cb06160e449e19f94` in both.

Both requested builds passed. The compiler reported existing warnings and none on the changed lines. The full repository suite and other backends were not run. The parity runs used the GPU under the benchmark lock. No server was started.

## Commands

Run from the worktree root. The frozen executable is `build-q4opt/strata.topk`, SHA-256 `d4db756650b58d2ceb2072e9bf670fe96f8db48ce4d188f703b1f6b0a7a2ef53`. The absolute executable path also works from the control component's working directory.

```sh
EXE="$PWD/build-q4opt/strata.topk" STRATA_TOPK_SPLIT_HIP=1 rx9060/run-qwen4-strata.sh
```

To reproduce the build and parity run, use the shared benchmark lock around each build or GPU invocation. In Bash, from this checkout:

```bash
bench_slot() (
    lock="$PWD/rx9060/runs/BENCH.lock"
    busy() { pgrep -f '[l]aunch-check.sh|[r]un-qwen4-strata|[s]trata.*--serve' >/dev/null; }
    while true; do
        if [[ ! -e $lock ]] && ! busy && (set -C; echo "$BASHPID" > "$lock") 2>/dev/null; then
            trap 'rm -f -- "$lock"' EXIT
            trap 'exit 130' INT
            trap 'exit 143' TERM
            if ! busy; then break; fi
            rm -f -- "$lock"
            trap - EXIT
        fi
        sleep 30
    done
    "$@"
)
bench_slot cmake --build build-q4test --target qsa_topk_parity &&
    bench_slot env STRATA_TOPK_SPLIT_HIP=1 build-q4test/qsa_topk_parity --split-hip
bench_slot cmake --build build-q4opt --target strata &&
    cp build-q4opt/strata build-q4opt/strata.topk
```

## Scorer follow-up

The rows scorer already writes a contiguous FP32 score row per query. Its final score, including the tail bonus, could also feed the first radix histogram. That would save one score read per live block and query, plus one launch. The later passes still need the scores. Extra histogram traffic inside the scorer could offset the saving. This idea is unmeasured. [Score store](engine/src/kernels/cuda/qsa_select.cu#L1129)
