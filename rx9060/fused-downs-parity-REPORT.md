# RX 9060 XT fused down parity

I found no indexing or decode error in the three new down instances. I kept the existing kernel arithmetic and dispatch. The cause of the reported 0.178 first-token KL is still open.

## What the down kernel reads

In `engine/src/prefill/moe_fused_iq.cu:1924`, stage `s = 0..7` reads block `s / 4` and sub-blocks `b = 2*(s % 4) + {0,1}`. Stage 4 advances both weights and activations to K = 256. Gate/up repeats the same walk for 32 stages at K = 2048. The existing Q5_K/Q6_K downs and CUDA's `GU256` walk at line 1028 use the same block and sub-block indices.

Offsets below are bytes from the start of one superblock. The loads and conversion are at `moe_fused_iq.cu:524` and `:668`.

| Down format | Block / row bytes | Raw 32-bit words | Decode of 32 weights |
|---|---:|---:|---|
| IQ3_S | 110 / 220 | 5 allocated, 4 used | Eight grid indices at `2+8*b`, their ninth bits at `66+b`, four sign bytes at `74+4*b`. The low/high nibble at `106+b/2` gives scale `d*(1+2*nibble)`. |
| IQ4_XS | 136 / 272 | 5 | Sixteen bytes at `8+16*b`, low nibbles for the first 16 weights, high for the next 16. The nibble at `4+b/2` and two bits at shift `2*b` of the halfword at byte 2 give `ls`. Each table value is scaled by `d*(ls-32)`. |
| Q4_K | 144 / 288 | 10 | Sub-block pair reads 32 bytes at `16+32*(b/2)`, even/odd selecting low/high nibbles. Bytes 4..15 supply the six-bit scale and minimum, including the split high bits for b = 4..7. Weight is `d*scale*code - dmin*min`. |

The HIP gate/up epilogue at `moe_fused_iq.cu:2094` writes eight 80-byte stages per routed row. The down load at line 1968 reads the same 64 codes, FP32 scales at bytes 64/68, and Q4_K code sums at 72/76. The Q4_K minimum uses the matching half's scale and sum at line 2027. The down reads the grouped row directly. Gate/up alone follows `src[row]` to the input token.

The grid at `moe_fused_iq.cu:3905` covers 16 work items per 64 routed rows, 128 output features per item and 256 threads per block. Partial tiles mask the stores. All three plain HIP launches at line 3986 use the same grid-stride loop as Q5_K/Q6_K. Its occupancy cap limits concurrent work and leaves all items reachable. CUDA's `launch<>` and its format-specific occupancy fields do not run here. The compiled gfx1200 metadata reports wave32, zero private-segment bytes, and respectively 30,976 / 24,832 / 24,832 bytes of LDS for the three downs.

## Running the check

After linking the engine, set these variables in the environment of your usual **worktree engine** invocation and run a fresh 4K prompt from position zero.

```sh
export STRATA_PF_UD_PARITY=1 STRATA_PF_FUSED=1 STRATA_PF_FUSED_UD=1 STRATA_PF_FUSED_UD_MASK=7
```

Expect one `UD_PARITY` line on stderr for each of layers 0, 8 and 16. A masked or unfused pair prints no line. The check samples up to four routed rows from one active expert per layer and compares all 2,048 outputs per row before router weighting. It samples across the 64-row tile boundary when the expert has enough rows. Both the streamed and staged HIP paths take the snapshot before releasing the expert blob. The switch adds no GPU work or copies when unset.

- **Reference A** uses the live int8 H bytes and their scales, with the host scalar GGUF decoder and double dot-product accumulation. Expect `a_rel_rms` around **1e-5 or smaller** and `bad_sums=0`. A larger error implicates the sampled down product or its data layout. A nonzero sum count matters directly for Q4_K.
- **Reference B** reruns the FP16 path's gate/up weight dequantization, GEMM and SwiGLU for the same expert, tokens and batch shape. It uses those FP16 H values with the same FP32 down weights as A. If A is small and B is large, the discrepancy is already present in H. B includes both the int8 layer input and H quantization, and would also expose a gate/up error. Its expected magnitude depends on the activations. Both relative errors are L2 error divided by reference L2. The maxima are absolute errors in output units.

The check lives in `engine/src/prefill/prefill.cpp:4291`. The batch bounds come from `engine/src/prefill/moe_fused_iq.cu:3459`. The requested HIP object built with existing ignored-return-value warnings. The host integration passed a syntax-only check with its configured compiler flags. A CPU cross-check of the packed-byte formulas covered 163,840 weights per format at K = 512 and 2048 with zero mismatches. GPU parity and post-change KL remain unmeasured.
