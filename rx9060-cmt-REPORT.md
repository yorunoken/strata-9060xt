# RX 9060 XT draft and GDN commit

Both switches default to off. The gfx1200 engine is at `build-q4opt/strata.cmt`. GPU parity and overlap still need a run.

## Switches

- `STRATA_GDN_COMMIT_BLOCKS=N` selects exactly N blocks of 32 × 4 threads for the batched state commit. Each block starts at its own index and advances by N. Items are ordered by layer, then head, then 32-column block. Both kernels use the same state update and the same order of operations. The first barrier of each item protects the shared key and reduction arrays before reuse. The launcher reads N once. The existing split and debug settings still select the per-layer fallback. See `engine/src/kernels/cuda/verify_kernels.cu:272`, `:309`, `:327`, and `:1281`. The explicit block-count overload is declared at `engine/include/strata/kernels/verify_kernels.hpp:78`.
- `STRATA_MTP_NORM256=1` selects the existing 256-thread weighted or grouped RMS kernel for HIP drafter rows at least 1024 floats wide. On q4_lite this covers the 2048-wide embedding, the 2048-wide grouped hidden input, and the 8192-wide flat hidden input. The single-slot and batched-slot paths use the same switch. Only the draft can round differently. See `engine/src/core/mtp.cpp:99`, `:1233`, and `:2401`, plus `engine/src/kernels/cuda/native_qsa.cu:160` and `engine/include/strata/kernels/native_qsa.hpp:30`.

## Default path

With both switches unset, the verifier launches the original convolution commit, then the original state commit with grid `(h_v, 4, n_layers)` and block `(32, 4)`. The drafter uses the original weighted and grouped launchers. Wide rows use 1024 threads. The main model keeps its original launchers with either switch setting.

I compared the gfx1200 instruction bytes against the kernel objects saved before the build. The batched state and convolution commits, the normal per-layer state commit, and all four weighted/grouped RMS variants matched byte for byte. The optional debug per-layer kernel compiled to different bytes. The default path uses the normal kernel. Output parity still needs the GPU check below.

## Parity

Run from the worktree root. The environment options clear existing settings that can skip the batched commit test.

```sh
env -u STRATA_GDN_SPLIT -u STRATA_GDN_COMMIT_SPLIT -u STRATA_DBG_GDN ./build-q4test/gdn_parity --selftest
```

The test passes the grid size directly. For each kept-row count from 1 through 16, it compares the whole state and convolution history against the per-layer commit. It exercises the regular grid and persistent grids of 8, 32, 64, 128, 3840, and 3841 blocks. The five-layer fixture has 960 work items, so it covers repeated work per block and surplus blocks with no work. See `engine/src/kernels/gdn_parity.cpp:588` and `:600`.

Look for `gdn_commit_layers == per-layer commit` reporting `bitwise (112 cases, 5 layers)`, then `gdn_parity OK`.

## Build checks

Both requested CMake targets built. `cmp` confirmed the engine and `strata.cmt` are identical. The build emitted warnings in existing code. None pointed to the added code. `git diff --check` passed.

I ran no GPU workload. The achieved overlap, the best N, and the effect on draft acceptance are unmeasured.
