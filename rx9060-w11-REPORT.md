# Fused int8 prompt experts on the RX 9060 XT

On a 16,384-token Qwen4-35B-A3B GSQ-RCO prefill, `STRATA_PF_W11_V2=1` cut the time in the routed int8 kernels from **1,114.7 to 759.3 ms (31.9%)**. Both runs launched 193 gate/up and 193 down kernels. Gate/up fell from 684.0 to 509.9 ms. Down fell from 430.7 to 249.3 ms. All 248,320 FP32 logits for the first generated token matched byte for byte.

The final executable is `build-q4opt/strata.w11`. V2 is off by default. It covers the five IQ2 and IQ3 formats below on gfx1200 at the compiled q4_lite shape. The GGUF type numbers matter when reading the trace. IQ3_XXS is **18**, IQ3_S is **21**, and IQ2_S is **22**. Type 21 is the most frequent down in this pack. [Type table](engine/include/strata/quant/types.hpp#L15)

## What limited the original kernel

**Low occupancy costs down throughput.** The old IQ3_S down ran 32 persistent workgroups across 16 WGPs. In a grid-only experiment with the original kernel, 2, 3, 4 and 6 groups per WGP took 11.42, 10.25, 9.78 and 10.07 ms per synthetic layer. Four groups saved 14.4% with the same arithmetic and weights. Gate/up already used four. Moving it to three slowed it from 16.93 to 17.49 ms.

**Weight staging and waits cost both projections.** The rocprofv3 advanced thread trace below is for the first IQ3_S batch, on shader engine 0. Instruction figures come from one SIMD on WGP 1. Occupancy integrates wave start and end events over the 32 SIMD IDs in the traced shader engine, from first wave in to last wave out.

| Measurement | Gate/up old | Gate/up V2 | Down old | Down V2 |
|---|---:|---:|---:|---:|
| Mean resident waves per SIMD | 6.72 | 9.74 | 3.85 | 8.97 |
| Peak resident waves per SIMD | 8 | 10 | 4 | 10 |
| VGPRs per lane, dispatch metadata | 176 | 136 | 176 | 144 |
| LDS bytes per workgroup, dispatch metadata | 31,232 | 25,088 | 31,232 | 25,088 |
| Executed LDS instructions per WMMA | 2.27 | 1.28 | 2.23 | 1.26 |
| Barrier waits per 100 WMMAs | 7.27 | 3.89 | 8.06 | 3.93 |
| Barrier wait share of summed instruction latency | 24.2% | 19.7% | 14.8% | 15.8% |
| LDS instructions plus explicit LDS-only waits, same denominator | 28.3% | 15.4% | 18.3% | 9.8% |
| Load-only and combined load/LDS waits, same denominator | 15.9% | 17.6% | 34.8% | 32.2% |

In the original gate/up, the trace counted 7.97 million ordinary VALU instructions, 1.21 million LDS instructions and 535,040 WMMAs. Down issued 3.86 million, 597,332 and 267,904 respectively. Ordinary VALU includes weight decode, addressing and per-block FP32 scaling. Those counts alone cannot attribute time to decode. The latency shares are per sampled wave instruction and can overlap across waves. WMMA issue saturation was a poor explanation for the gap given the grid-only speedup and the reduction in LDS instructions per WMMA.

Uneven routing gave the old tile 94.1% row fill and V2 88.9%, counting all padded slots. V2 improved even with more partial tiles. Load stalls remain substantial on down. The output alone is 1 GiB per complete down projection. The traces do not establish a DRAM bandwidth limit or quantify stalls from LDS bank conflicts.

**Counter limitations on ROCm 7.14.1.** For type 21 the raw `GRBM_GUI_ACTIVE` readings were 25.73/26.84 million cycles for the two gate/up launches and 17.49/17.73 million for down. `SQ_BUSY_CYCLES` returned nonzero values. `SQ_INSTS_VALU`, `SQ_INSTS_LDS`, their wave32 counterparts, the LDS conflict counters, fetch size and derived occupancy returned zero, including an isolated gfx1200 retry. `SQ_WAVES` sometimes exceeded the number of waves in the launch. This installation listed no WMMA instruction counter. The table uses decoded hardware thread traces for instruction hits and occupancy.

## What changed

Each workgroup computes 64 weight rows by up to 128 routed tokens. Its 256 threads decode a whole 256-value GGUF block per row. The old kernel decoded 64 K values per stage for up to 64 tokens. The new LDS layout puts the two words for each wave lane's WMMA fragment next to each other. The grid identifies the expert and output columns directly. Up to eight independent groups walk disjoint 128-token tiles of an expert. The device offsets bound the final tile and skip empty experts. [Work assignment and layout](engine/src/prefill/native_w11_v2.cu#L13) · [Decode and contraction](engine/src/prefill/native_w11_v2.cu#L48) · [Grid](engine/src/prefill/native_w11_v2.cu#L154)

The int32 dot starts at zero and converts exactly to FP32. The old kernel recovered the same integer with a floating-point bias. V2 visits the same 32-weight groups in order. The per-16 formats retain both separate scales and the original FMA order. Gate/up writes the same packed codes, scales and sums. [Accumulation](engine/src/prefill/native_w11_v2.cu#L80) · [Output](engine/src/prefill/native_w11_v2.cu#L101)

The host checks the device, geometry, format and exact switch value. Existing planner eligibility still applies, including the launcher's IQD setting. Gate/up and down are selected independently. [Device](engine/src/prefill/moe_fused_iq.cu#L2696) · [Switch](engine/src/prefill/moe_fused_iq.cu#L3695) · [Gate/up](engine/src/prefill/moe_fused_iq.cu#L3717) · [Down](engine/src/prefill/moe_fused_iq.cu#L3755)

## Standalone timings

These are medians of eight warm, alternating A/B samples. Each number sums two 128-expert launches of the same projection, covering one full layer. The smaller per-call numbers in the supplied trace include other batch sizes and prompt lengths. The bench uses the production grouping, quantizer and dispatch, and verifies the captured kernel names. HIP launch events time just the kernels. Each expert has distinct synthetic weights. Each of the 16,384 tokens selects eight different experts with a seeded, skewed distribution. Expert counts range from 100 to 947, with 512 on average. [Routing](engine/src/prefill/w11_bench.cpp#L46) · [Launch timing](engine/src/prefill/w11_bench.cpp#L94) · [Weights and sampling](engine/src/prefill/w11_bench.cpp#L178)

| Format (GGUF ID) | Projection | Old ms | V2 ms | Old TOPS | V2 TOPS | Speedup |
|---|---|---:|---:|---:|---:|---:|
| IQ3_S (21) | Gate/up | 17.128 | 11.578 | 32.10 | 47.48 | 1.48× |
| IQ3_S (21) | Down | 11.476 | 6.328 | 23.95 | 43.44 | 1.81× |
| IQ2_S (22) | Gate/up | 18.741 | 14.704 | 29.33 | 37.39 | 1.27× |
| IQ2_S (22) | Down | 11.984 | 8.041 | 22.94 | 34.19 | 1.49× |
| IQ3_XXS (18) | Gate/up | 16.604 | 11.014 | 33.11 | 49.91 | 1.51× |
| IQ3_XXS (18) | Down | 11.028 | 6.219 | 24.93 | 44.20 | 1.77× |
| IQ2_XS (17) | Gate/up | 19.015 | 13.727 | 28.91 | 40.05 | 1.39× |
| IQ2_XS (17) | Down | 11.622 | 7.185 | 23.65 | 38.26 | 1.62× |
| IQ2_XXS (16) | Gate/up | 16.101 | 11.018 | 34.14 | 49.90 | 1.46× |
| IQ2_XXS (16) | Down | 10.525 | 6.033 | 26.12 | 45.57 | 1.74× |

TOPS counts two operations per useful int8 multiply-add. Gate/up has 549.76 billion operations and down has 274.88 billion. The brief's 97 dense int8 TOPS would imply ideal floors of 5.67 and 2.83 ms before decode, scaling, memory traffic and tails.

## Model run

I used the launcher's GSQABL trunk, native expert manifest and profile with the one-shot engine. The input was 16,385 IDs from the repeated local `rx9060/runs/eval4096.tok` fixture. The engine consumed 16,384 in one prefill chunk, then ran the last token to predict the next. Both traced runs used 9,187 cache slots, 2,600 MiB reserve and zero CPU expert rows.

| Unprofiled one-shot run | Old 1 | V2 1 | V2 2 | Old 2 |
|---|---:|---:|---:|---:|
| Batched prefill, ms | 5,798.7 | 5,585.6 | 5,769.5 | 6,047.3 |
| Host staging within that run, ms | 4,618.9 | 4,227.8 | 4,486.7 | 4,730.2 |
| Time to first token, ms | 6,818.4 | 6,304.8 | 7,080.8 | 6,995.2 |
| First generated ID | 198 | 198 | 198 | 198 |

Batched prefill averaged 4.1% less time across these two pairs. Host staging varied by half a second and overlapped GPU work. First-token latency crossed the control range. The 31.9% figure at the top uses only the named kernel intervals in the additional rocprofv3 pair. I did not measure the 105k serving workload.

## Parity and build verification

For every synthetic format, all **83,886,080 H bytes** and **268,435,456 down floats** matched. Maximum absolute differences were zero for dequantized H and FP32 down, with zero nonfinite values. Each output started with a different byte pattern to expose missed writes. [Comparison](engine/src/prefill/w11_bench.cpp#L145)

The one-shot engine ran the existing `STRATA_PF_UD_PARITY=1` checks with V2 enabled on a separate 512-token prefill. Every row below spans all 2,048 output columns. A compares down to a scalar double reference on the same int8 H. B uses the FP16 gate/up reference. The bench separately covers long tiles. [Parity implementation](engine/src/prefill/prefill.cpp#L4334)

| Layer | Gate/down IDs | Sampled rows | A relative RMS | B relative RMS | Bad sums |
|---:|---|---:|---:|---:|---:|
| 0 | 16 / 21 | 4 | 7.63e-8 | 1.143% | 0 |
| 2 | 16 / 17 | 4 | 8.36e-8 | 1.114% | 0 |
| 3 | 22 / 22 | 4 | 8.46e-8 | 1.080% | 0 |
| 7 | 21 / 21 | 2 | 8.35e-8 | 1.103% | 0 |
| 8 | 22 / 18 | 1 | 8.86e-8 | 1.025% | 0 |
| 12 | 17 / 22 | 1 | 8.74e-8 | 1.093% | 0 |
| 13 | 18 / 21 | 4 | 8.12e-8 | 0.958% | 0 |
| 37 | 18 / 18 | 4 | 8.39e-8 | 1.221% | 0 |

The 16k model run also passed `cmp` on the complete 993,280-byte first-logit dumps, with SHA-256 `4e54d6dd3af810aa516f6b1e3dfcd54e0b61c8a50db23e712bb19a8bf8da0047`.

I saved both original objects before editing, extracted their gfx1200 ELF images from `.hip_fatbin`, and compared them with the final rebuild. Both **entire device images** matched byte for byte, covering all 43 W11 instances in the main image and all 36 in the Qwen3.6 image. V2 lives in a separate device image. The host executable includes its new dispatcher. [HIP build](engine/cmake/backends/hip.cmake#L36)

| Original device image | SHA-256 before and after |
|---|---|
| Main fused IQ | `9b328ec27fd770320732502fcfc713ae5297e54c5df0f9e7538de73e69e61f7a` |
| Qwen3.6 fused IQ | `dd16c144bfbb4fd7fe26f7de85b5d9cc4e85e1f3bdfc78bbde0a9d66d28c095d` |

Both requested targets built with the existing gfx1200 q4_lite configuration on ROCm 7.14.1, worktree HEAD `209be8e61` plus local changes. The compiler reported the four existing ignored HIP return values in `dev_info()`. No new warnings appeared. The copy passed `cmp` against `build-q4opt/strata`. Executable SHA-256 is `dd4836dbd2ab3efa1d3091932042c9629fe587999ffdcfd60b341e06580af27c`.

## Commands

Run from the worktree root. To serve with the existing launcher when the GPU is yours.

```bash
EXE="$PWD/build-q4opt/strata.w11" STRATA_PF_W11_V2=1 rx9060/run-qwen4-strata.sh
```

For a rebuild or standalone run, this Bash function uses the shared lock and 30-second poll. It removes only the lock it acquired.

```bash
w11_locked() (
    lock="$PWD/rx9060/runs/BENCH.lock"
    busy() { pgrep -f '[l]aunch-check.sh|[r]un-qwen4-strata|[s]trata.*--serve' >/dev/null; }
    until [[ ! -e "$lock" ]] && ! busy && (set -C; echo "W11 $$" > "$lock") 2>/dev/null; do
        sleep 30
    done
    trap 'rm -f -- "$lock"' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM HUP
    if busy; then exit 1; fi
    "$@"
)
w11_locked cmake --build build-q4opt --target strata w11_bench
cp build-q4opt/strata build-q4opt/strata.w11
w11_locked build-q4opt/w11_bench
```

The profiler mode runs the selected version once. The following commands reproduce the type 21 thread traces.

```bash
for v in 0 1; do
    w11_locked env ROCR_VISIBLE_DEVICES=0 STRATA_PF_W11_V2="$v" rocprofv3 \
        --att --att-library-path /opt/rocm/lib --att-simd-select 0 \
        --kernel-include-regex native_w11 --kernel-iteration-range 1 \
        -d "/tmp/w11-trace-$v" -- build-q4opt/w11_bench --profile 21
done
```

The one-shot engine reproduces the eight model parity lines.

```bash
m="$HOME/Documents/Strata/models/qwen4-35b-a3b"
pack="$HOME/Documents/Strata/packs/qwen4-35b-a3b-gsqabl-iq3_xxs"
trunk="$m/trunk40-GSQABL-IQ3_XXS.gguf"
ids=$(python -c 'print(",".join(str(1000 + 37*i % 4096) for i in range(513)))')
w11_locked env STRATA_PF_FUSED_IQD=1 STRATA_PF_W11_V2=1 STRATA_PF_UD_PARITY=1 \
    STRATA_IO_PREFETCH=0 build-q4opt/strata.w11 --pack "$pack" --native "$trunk" \
    --native-dense-gguf "$trunk" --ple-gguf "$m/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" \
    --expert-profile "$m/expert-profile-trace.bin" --expert-cache auto --mmap-experts \
    --vram-reserve-mib 2600 --kv int8 --ple-io direct --pcie-frac 0 --prefill 512 \
    --max-context 8192 --spec 2 --max-new 1 --greedy --tokens "$ids"
```
