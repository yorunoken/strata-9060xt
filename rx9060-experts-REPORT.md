# RX 9060 XT grouped experts

Enable with `STRATA_EXPERTS_FLAT=1` before starting the engine. It is off by default.
The HIP dispatch checks the current device for gfx1200 or gfx1201. I tested gfx1200 only.
The fork revision is `rx9060.20`. I left `STRATA_VERSION` unchanged.

On the RX 9060 XT, the IQ3_S pair at T=3 took **114.54 to 103.04 µs cold** and
**95.23 to 57.77 µs hot** (10.0% and 39.3% less time). Down contributed most of the
cold gain. All six measured T=3 pairs improved overall. IQ2_S gate/up alone went
from 50.50 to 51.25 µs cold. These are synthetic graph times. I did not run the server.

## Method and correctness

I built the q4_lite HIP Release target with `STRATA_Q4_OPT=1`, gfx1200 and ROCm clang 23,
using `nice -n 19 ninja -C build-q4opt -j4 strata`. The bench links the two static
libraries from that build. The reference is `native_expert_grouped` in mode 8 with
`STRATA_GU_NT512=0`. The bench enables the new switch internally, forces mode 8
for the reference, and uses the regular dispatch for the candidate in `--check`.
It also requires the flat launcher to accept the case. Timings capture the new
launcher directly, with the same stream, pointer tables and scratch layout.

**`expbench --check` on the selected build returned `151 cases, 0 of 33739264 bytes differ`.**
The comparison covers every byte of the q8_1 image (including the half scale and sum)
and every output float. The two runs start with different fill bytes. The cases are
six gate/up types by five down types at T=1, 2, 3, 4, 6, plus Q4_K/Q4_K at T=1.
The final rebuild after comment and spacing edits matched the tested gfx1200 expert
code object byte for byte. The stripped benchmark executables also matched.

Each token takes eight experts. Consecutive rows share two, including one expert
common to the whole window. T=1, 2, 3, 4, 6 give 8, 14, 20, 26, 38 distinct
blobs. The grid reserves 8T groups and reads the actual count on the device.
The benchmark fills raw GGUF blocks with seeded random codes and finite half
scales, including the four scattered IQ1_M scale nibbles. Destination slots are in
token order while inputs to down are in expert order.

Cold graphs cycle disjoint pointer tables with more than 36 MiB of other down
weights between uses. Hot graphs repeatedly use one table. Hot means reuse,
with no guarantee of residency. rocminfo reported 4 MiB L2 and 32 MiB L3.
I used GPU events, 3 warmup replays and 10 timed replays per sample, at least
12 calls per graph, alternating old and new samples with an old sample at each
end. Times are medians of 8 old and 7 new samples in µs per call. The pair
is measured in its own graph. It need not equal the sum of the isolated times.

## Selected build, T=3

The floor column divides unique weight bytes by the requested 300 GB/s reference.
It is a calculation, not a measurement of hardware bandwidth. GU includes gate,
up, SwiGLU and q8_1. DN includes the output scatter. A pair lists GU/DN types.

| Type | T | Phase | Cold old | Cold new | Hot old | Hot new | Floor µs |
|---|---:|---|---:|---:|---:|---:|---:|
| 21 | 3 | GU | 70.72 | 66.44 | 57.37 | 38.99 | 60.07 |
| 21 | 3 | DN | 43.70 | 35.28 | 38.65 | 19.48 | 30.04 |
| 21/21 | 3 | Pair | 114.54 | 103.04 | 95.23 | 57.77 | 90.11 |
| 16 | 3 | GU | 45.69 | 42.89 | 38.37 | 29.97 | 36.04 |
| 16 | 3 | DN | 37.95 | 23.16 | 32.74 | 15.31 | 18.02 |
| 16/16 | 3 | Pair | 83.46 | 68.09 | 70.75 | 44.68 | 54.07 |
| 17 | 3 | GU | 50.16 | 48.02 | 42.02 | 31.81 | 40.41 |
| 17 | 3 | DN | 38.51 | 24.31 | 32.85 | 16.63 | 20.21 |
| 17/17 | 3 | Pair | 88.76 | 75.01 | 73.58 | 47.26 | 60.62 |
| 18 | 3 | GU | 65.16 | 57.98 | 50.80 | 35.24 | 53.52 |
| 18 | 3 | DN | 38.66 | 27.87 | 34.95 | 17.68 | 26.76 |
| 18/18 | 3 | Pair | 104.99 | 92.49 | 84.81 | 51.73 | 80.28 |
| 22 | 3 | GU | 50.50 | 51.25 | 41.16 | 30.27 | 44.78 |
| 22 | 3 | DN | 35.68 | 27.97 | 32.18 | 16.19 | 22.39 |
| 22/22 | 3 | Pair | 87.44 | 79.76 | 72.68 | 46.29 | 67.17 |
| 29 | 3 | GU | 37.91 | 34.40 | 32.92 | 26.49 | 30.58 |
| 29/21 | 3 | Pair | 81.18 | 71.65 | 69.68 | 44.85 | 60.62 |

## What limited the kernels

At T=3 the 20 IQ3_S blobs contain 18,022,400 gate/up bytes and 9,011,200
down bytes. The 300 GB/s reference alone costs 60.07 and 30.04 µs. The
brief's roughly 37 µs gate/up time cannot describe an entirely cold read of
these 20 blobs at that rate. This bench cannot establish the cache state or
expert mix of the original trace.

The old down kernel still took 38.65 µs with immediate reuse. It staged
activations, grids and signs, ran several passes per block and reduced each
output separately. The new hot time of 19.48 µs shows the cost that can be
removed without reducing the weight bytes. The new cold time of 35.28 µs
puts it within 5.24 µs of the reference. Gate/up has less cold headroom.
The new pair took 45.27 µs longer cold than hot. The cold pair read 27.03 MB
of unique weights in 103.04 µs, about 262 GB/s of useful weight traffic.
Neither the event timings nor the disassembly isolate a single stall counter.

I extracted the HIP bundles with ROCm llvm-objdump, disassembled them with
`--mcpu=gfx1200 -d -C` and read metadata with llvm-readobj. The following
counts are static over the whole IQ3_S function, including all entry-count
branches. They are useful for checking code generation, not dynamic counts.

| Kernel | VGPRs | v_add_co_u32 | flat_load instructions | Private bytes |
|---|---:|---:|---:|---:|
| Old GU | 137 | 105 | 120 | 0 |
| New GU | 136 | 5 | 0 | 0 |
| Old DN | 130 | 119 | 80 | 0 |
| New DN | 113 | 5 | 0 | 0 |

The pointer table holds integer addresses. Recovering the global address
space and putting the wave's row index in a scalar register let clang use
`global_load` with an SGPR base, a 32-bit lane offset and immediate row
displacements. The paired GU path issues four 64-bit code loads plus high
bits and wide activation loads before its first data wait at
`s_wait_loadcnt 0x9`. Some sign and scale loads follow that wait. The
indirect codebook reads still depend on the codes. The new IQ3_S groups use
2,560 bytes of LDS for GU and 2,048 for DN.

## Layout and trials

The fast path handles native 2048 by 512 layouts, up to 48 entries and groups,
with full group grids. IQ types are 16, 17, 18, 21, 22 and gate/up-only 29.
Type 12 requires Q4_K on both sides and eight entries. Strided small grids,
nibble slots, Hadamard layouts, tails, other types and other shapes fall through.
The bench's explicit mode override and grouped v1 also keep the old path.

- One 256-thread GU group owns 32 gate and 32 up rows. Each wave takes two
  rows per pass. A transposed xor reduction writes results to LDS. One wave
  per entry runs the original SwiGLU, sum, maximum and q8_1 conversion.
- IQ down takes four rows per 16 lanes, eight per wave, 64 per 256-thread
  group. The xor tree starts at 8. Q4_K down takes four rows in one
  32-thread group with the dense kernel's Q4_K decoder and full xor tree.
- Both stages reuse a decoded weight across two entries, then handle a
  singleton. The device loop also handles the common expert at T=4 and 6.
  Read-only codebooks stay in device memory. Only sign masks are staged.
  An odd IQ3_S magnitude is negated by XOR with 0xfe. Other formats keep
  their integer division order. The IQ3_S integer scale product fits exactly
  in float. No inter-kernel flag or extra launch is needed.
- At T=3 the first 512-thread GU with staged grids and four rows per wave
  lost on IQ3_S (75.10 vs 68.97 µs cold). Scalar addressing alone did not
  fix it (78.05 vs 70.44). Two rows per pass with 256 threads brought that
  to 67.00 vs 70.40. A smaller tile reduced the live load set.
- With that two-row single-entry layout, moving IQ3_S grid reads out of
  LDS took hot GU from 50.99 to 42.15 µs in separate trials. With direct
  grids, pairing entries took hot GU/DN from 42.15/21.99 to 38.99/19.48.
  The 512-thread paired GU trial took 42.46 µs hot. Its 128-thread,
  two-row-per-half-wave DN took 20.92 µs hot. I kept the simpler common
  256-thread IQ group size. Staging activations as well as the codebook
  with a looped two-row GU cost 68.82 µs hot.
- The two launches share the same stream. At T=3, isolated IQ3_S cold
  times sum to 101.72 µs vs 103.04 µs measured together. Hot times sum to
  58.47 vs 57.77 µs. That difference includes cache and timing effects.
  I found no large separate launch gap to target.

## Earlier builds and pending measurements

The GPU wrapper reported a hold before I could run the selected build's full
timing sweep. I stopped GPU work. **Only the T=3 table above times the selected
build.** The other widths passed bitwise checks. Timings for IQ T=1, 2, 4, 6
and Q4_K T=1 remain open on that build, as does the alternative computed-mask
trial. The Q4_K single-entry predecessor measured the following at T=1.
The paired build uses the same Q4_K arithmetic but its generated ISA differs.

| Type | T | Phase | Cold old | Cold trial | Hot old | Hot trial |
|---|---:|---|---:|---:|---:|---:|
| 12 | 1 | GU | 37.07 | 33.56 | 19.75 | 13.87 |
| 12 | 1 | DN | 19.35 | 17.94 | 22.29 | 8.13 |
| 12/12 | 1 | Pair | 57.73 | 52.60 | 42.18 | 22.09 |

The following width sweep is the **rejected first layout** with staged
codebooks, 512-thread GU and one entry at a time. It used 5 warmup and
20 timed replays per sample and the upper middle old sample. These are
combined graph times. The largest repeatedly used pools can exceed L3.

| Type pair | T | Cold old | Cold trial | Hot old | Hot trial |
|---|---:|---:|---:|---:|---:|
| 21/21 | 1 | 54.73 | 53.34 | 41.68 | 36.01 |
| 21/21 | 2 | 83.06 | 84.55 | 65.11 | 59.16 |
| 21/21 | 3 | 109.66 | 114.79 | 88.24 | 82.26 |
| 21/21 | 4 | 137.85 | 144.47 | 118.13 | 110.72 |
| 21/21 | 6 | 198.64 | 207.59 | 182.53 | 179.04 |
| 12/12 | 1 | 58.09 | 56.86 | 41.12 | 22.94 |
| 16/16 | 1 | 38.53 | 39.40 | 31.05 | 37.33 |
| 16/16 | 2 | 59.77 | 60.66 | 49.68 | 53.57 |
| 16/16 | 3 | 80.37 | 85.80 | 68.40 | 77.58 |
| 16/16 | 4 | 102.96 | 111.18 | 87.12 | 101.69 |
| 16/16 | 6 | 147.15 | 159.06 | 126.87 | 148.15 |
| 17/17 | 1 | 41.20 | 49.57 | 32.76 | 42.08 |
| 17/17 | 2 | 64.24 | 67.48 | 52.62 | 57.00 |
| 17/17 | 3 | 86.14 | 93.04 | 72.02 | 81.66 |
| 17/17 | 4 | 109.57 | 119.44 | 91.60 | 105.29 |
| 17/17 | 6 | 160.41 | 173.81 | 140.55 | 157.45 |
| 18/18 | 1 | 49.06 | 45.36 | 36.54 | 38.58 |
| 18/18 | 2 | 74.91 | 72.98 | 58.93 | 51.27 |
| 18/18 | 3 | 102.43 | 98.48 | 81.86 | 73.28 |
| 18/18 | 4 | 128.40 | 125.03 | 104.35 | 95.27 |
| 18/18 | 6 | 185.11 | 179.23 | 172.42 | 157.76 |
| 22/22 | 1 | 41.05 | 49.48 | 32.48 | 42.83 |
| 22/22 | 2 | 64.79 | 68.61 | 52.80 | 59.29 |
| 22/22 | 3 | 86.54 | 95.94 | 72.17 | 86.31 |
| 22/22 | 4 | 109.46 | 123.67 | 92.12 | 111.20 |
| 22/22 | 6 | 158.54 | 180.00 | 150.39 | 173.83 |
| 29/21 | 1 | 39.76 | 39.51 | 31.56 | 25.37 |
| 29/21 | 2 | 59.88 | 60.72 | 49.98 | 41.89 |
| 29/21 | 3 | 80.27 | 80.94 | 69.23 | 59.42 |
| 29/21 | 4 | 101.51 | 101.38 | 88.10 | 76.49 |
| 29/21 | 6 | 146.03 | 144.85 | 134.92 | 114.70 |

## Reproduction

From this worktree with the configured build, the following commands build
the bench. Run the GPU commands only when the shared card is available again.
The last command takes optional numeric filters for gate/up type and T.

```sh
nice -n 19 ninja -C build-q4opt -j4 strata
W=$PWD/build-q4opt
nice -n 19 /opt/rocm/llvm/bin/clang++ -x hip --offload-arch=gfx1200 --hip-link -std=c++20 \
  -O3 -DSTRATA_Q4_OPT=1 -I"$W/strata_geometry" -Iengine/include -Iengine/include/strata/hip_compat \
  -include cuda_runtime.h engine/bench/rx9060/expbench.cpp -x none \
  "$W/libstrata_kernels.a" "$W/libstrata_core.a" -L/opt/rocm/lib -lhipblas -o "$W/expbench"
GPU=/home/yorunoken/Applications/AI/strata-rx9060/rx9060/gpu.sh
"$GPU" -t 110 "$W/expbench" --check
"$GPU" -t 110 "$W/expbench"
```
