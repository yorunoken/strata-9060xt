# Fused IQ down projections on the RX 9060 XT

`STRATA_PF_FUSED_IQD=1` makes 39 of the 40 GSQ-RCO IQ3_XXS layers eligible for fused int8 prefill. I checked the type pairs in the launcher's native expert manifest. Layer 1 has an IQ1_M gate/up and stays on FP16. It is also the only layer with an IQ2_XXS down, so this model cannot exercise that down kernel.

## Run parity

Start a fresh server in the worktree with the command below. `EXE` selects the new binary. The launcher normally selects `strata.root`. `--short-read 0` sends a short prompt through batched prefill at position zero. [Launcher](rx9060/run-qwen4-strata.sh#L64) · [Serve option](engine/src/program/generate.cpp#L1375)

```bash
cd /home/yorunoken/Applications/AI/strata-rx9060
EXE="$PWD/build-q4opt/strata.iqd" PORT=8094 \
STATE="$HOME/.local/state/strata-rx9060-iqd-parity" FOREGROUND=1 \
STRATA_PF_FUSED_IQD=1 STRATA_PF_UD_PARITY=1 \
STRATA_PF_UD_PARITY_LAYERS=0,2,3,7,8,12,13,37 \
  rx9060/run-qwen4-strata.sh --short-read 0
```

After `ready:` appears, run this in a second terminal. Stop the parity server with Ctrl+C when finished.

```bash
curl --fail-with-body -sS http://127.0.0.1:8094/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"What is two plus two?"}],"max_tokens":1,"temperature":0}'
rg -a 'prompt kernels:|UD_PARITY' "$HOME/.local/state/strata-rx9060-iqd-parity/engine.log"
```

Expect a `UD_PARITY` line for each of the eight listed layers. They are also the default if the list is unset. Each line compares up to four routed rows from one expert across all 2,048 output columns. `a_rel_rms` compares the fused down with a scalar double dot on the same live int8 activations. Expect roughly `1e-7` and `bad_sums=0`. `b_rel_rms` uses activations from FP16 gate/up and SwiGLU. Around 1% is a guide from the earlier run and can vary by sample. Both references use scalar-decoded down weights. Run speed measurements with `STRATA_PF_UD_PARITY` unset. [Parity calculation](engine/src/prefill/prefill.cpp#L4313)

## What changed

The switch accepts the six existing IQ gate/up formats with any of IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S down. It also covers IQ3_S to IQ4_XS and IQ4_XS to Q4_K. The pair rule checks the compiled geometry. The planner and launch guard require a working gfx12 HIP kernel. [Pair rule](engine/src/prefill/moe_fused_iq.cu#L3454) · [Planner](engine/src/prefill/moe_fused_iq.cu#L3653) · [Down coverage](engine/src/prefill/moe_fused_iq.cu#L3276) · [Launch guard](engine/src/prefill/moe_fused_iq.cu#L3825)

A down row starts at `blob + geo.down_off + row * geo.d_row`. Each 512-weight row has two packed blocks. Stages 0 through 3 read the first block, and stages 4 through 7 read the second. Within each block the two threads per row decode consecutive pairs of 32-weight groups, numbered 0 through 7. [Native row layout](engine/src/kernels/cpu/native_expert.cpp#L395) · [Down walk](engine/src/prefill/moe_fused_iq.cu#L1923)

| New down | Bytes per block / row | Scale interval | Fields checked against the scalar decoder |
| --- | ---: | ---: | --- |
| IQ2_XXS | 66 / 132 | 32 weights | Four grid indices, four 7-bit signs and the high scale nibble |
| IQ2_XS | 74 / 148 | 16 weights | Four 9-bit indices with 7-bit signs, plus two scale nibbles |
| IQ2_S | 82 / 164 | 16 weights | Low index bytes, two high bits per index, explicit signs and two scale nibbles |
| IQ3_XXS | 98 / 196 | 32 weights | Eight grid indices, four 7-bit signs and the high scale nibble |

All four use the same byte loads, table lookups and scale application as their gate/up instances. The scalar down decoder and FP16 gate/up dispatcher already cover every type needed by parity. [Packed loads](engine/src/prefill/moe_fused_iq.cu#L524) · [IQ conversion](engine/src/prefill/moe_fused_iq.cu#L760) · [Scalar reference](engine/src/quant/dequant.cpp#L663) · [FP16 dispatcher](engine/src/kernels/cuda/iq_kernels.cu#L3581)

The seven IQD downs use the plain HIP launch. Its grid uses `wgp_blocks(d.occ)`. Each block advances by the grid size until all tiles are done. The four new instances declare wave32, zero private-segment bytes and 27,904 to 37,120 bytes of shared memory per block in the gfx1200 code object. The fastest grid size is still unmeasured. [Grid loop](engine/src/prefill/moe_fused_iq.cu#L1917) · [Grid sizing](engine/src/prefill/moe_fused_iq.cu#L3901) · [Down dispatch](engine/src/prefill/moe_fused_iq.cu#L3989)

The original patch checked the streamed and staged paths in `run_impl`. The separate layer-major walk previously disabled fused launches on HIP. It now admits the requested IQD pairs when that walk is explicitly enabled. All three launch sites can sample a fresh first chunk before the expert blob is released. [Layer selection](engine/src/prefill/prefill.cpp#L4290) · [Streamed](engine/src/prefill/prefill.cpp#L6253) · [Staged](engine/src/prefill/prefill.cpp#L7651) · [Layer-major selection](engine/src/prefill/prefill.cpp#L8662) · [Layer-major sample](engine/src/prefill/prefill.cpp#L9478)

## Default and verification

With IQD unset or set to 0, this model uses its original FP16 expert path on all 40 layers. The FP16 dequantization, GEMMs and SwiGLU keep their arithmetic and buffer layout, so the expert outputs are expected to be byte-identical for identical inputs and execution order. This comparison is against the original all-FP16 path. The earlier patch's three default-on pairs now require IQD. The production launcher still points to its existing binary.

`cmake --build build-q4opt --target strata` passed after the benchmark process check cleared. The compiler emitted warnings in existing code. None pointed to an edited line. I ran `cp build-q4opt/strata build-q4opt/strata.iqd` and verified the copy with `cmp`. Its SHA-256 is `2a17aadf38607a456862f973c8e212d159a5bd6da65fd3c4b6fa33e89227276e`.

I compared the gfx1200 machine code in the old and rebuilt fused-kernel objects. All 36 existing `native_w11_kernel` instances had byte-identical instruction streams. The rebuilt object contains seven additional plain down instances, including the three from the earlier source patch. GPU parity, end-to-end output identity and speed remain unmeasured.
