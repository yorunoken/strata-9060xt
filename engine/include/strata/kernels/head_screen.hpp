// rx9060: the LM head for a sampler that only looks at the best K logits (STRATA_HEAD_SCREEN, gfx12, off by default).
//
// Every row of a Q6_K head is read to find K = 20 logits: 417 MB a window, the memory's time.  Here a 2-4 bit copy of the
// rows (rotated, 127-254 MB) scores the vocabulary first; the rows that can still be among the best K are then computed
// with native_mmvq's own arithmetic and order, so their logits have the same bits.  All other rows get kScreenOut.
//
// What "can still be" means: a coarse score is off by about sigma = |residual of the row| * |x| / sqrt(n_in), and the rotation
// makes that error behave like noise.  A row is left out only when it would have to be off by more than 6 sigma to belong to
// the best K, and that is checked against the exact logits afterwards: a column that does not pass says so (ok = 0), and the
// caller computes the whole head for it.
#pragma once
#include <cstddef>
#include <cstdint>

namespace strata::kernels {

constexpr float kScreenOut = -1.0e30f;   // finite: logits_nonfinite_rows must not flag it
struct HeadScreenCol { int32_t ok, rows; float cut, reserved; };   // rows: exact logits computed (all columns together)
struct HeadScreen;

/// STRATA_HEAD_SCREEN=2, 3 or 4 (bits a weight); 0: off or not this card.
int head_screen_bits();
/// d_weights: a device Q6_K matrix of n_in = 2048 (kept by the caller: the exact rows are read from it).  nullptr: not possible.
HeadScreen* head_screen_create(const void* d_weights, int n_in, int n_out, int bits, int top_k);
void head_screen_destroy(HeadScreen* h);
size_t head_screen_bytes(int n_in, int n_out, int bits);
int head_screen_top_k(const HeadScreen* h);
/// x_q8_1: T rows as native_quantize_q8_1 writes them; logits: T x n_out; cols: T entries in mapped memory, valid after a sync.
void head_screen_logits(HeadScreen* h, const void* x_q8_1, int T, float* logits, HeadScreenCol* cols, void* stream);

}  // namespace strata::kernels
