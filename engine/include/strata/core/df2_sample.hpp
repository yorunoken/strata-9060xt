// include/strata/core/df2_sample.hpp - DFlash2's drafts for a SAMPLED request (STRATA_SPEC_PROB=1).
//
// DFlash2's selector scores 16 candidates a row given the token before them.  Greedy requests walk the best chain; a sampled
// request DRAWS the chain here, on the host, from the scores the select_pair kernel already made for every predecessor:
// draft j ~ q_j(. | draft j-1), and the verifier judges it with min(1, p/q) and the residual (spec_prob.hpp), so the output is
// distributed as p whatever q is.
//
// The gate (`gate[j]`, --draft-conf) reads q_j's LARGEST probability, never the drawn token's: whether row j is in the window
// may depend on the drafts before it, not on draft j.  The same holds for "lookup or DFlash2" (generate.cpp).
#pragma once

#include "strata/core/spec_prob.hpp"
#include "strata/kernels/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace strata::core {

inline constexpr int kDf2Cand = 16;   ///< candidates a row (kernels::kDf2TopK)
/// Rows of the pair table: row 0 follows the anchor; row 1 + (i - 1) * 16 + b holds position i after candidate b of position i - 1.
inline constexpr int df2_pair_rows(int drafts) { return 1 + (drafts - 1) * kDf2Cand; }

/// sampler.cu's philox_uniform, on the host.
inline float philox_uniform_host(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32), c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (uint32_t i = 0; i < 10; ++i) {
        const uint64_t a = (uint64_t) 0x9E3779B9u * c0, b = (uint64_t) 0xBB67AE85u * c2;
        const uint32_t n0 = (uint32_t) (b >> 32) ^ c1 ^ i, n2 = (uint32_t) (a >> 32) ^ c3;
        c0 = n0; c1 = (uint32_t) b; c2 = n2; c3 = (uint32_t) a;
    }
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

/// Draws `rows` drafts.  `pair`: df2_pair_rows(rows) x 16 scores; `tok`: rows x 16 token ids; `pos`: the anchor's position (draft j is
/// judged by the window's row j, counter pos + j).  Writes the drafts, their gates and one q list a row (kSpecQStride int32s each).
inline void df2_sample_walk(const float* pair, const int32_t* tok, int rows, const kernels::SamplerParams& sp, int64_t pos,
                            int32_t* drafts, float* gate, int32_t* q) {
    const double inv_t = 1.0 / ((double) sp.temperature * (double) spec_draft_temp_scale());
    int b = 0;
    for (int i = 0; i < rows; ++i, q += kSpecQStride) {
        const float* sc = pair + (size_t) b * kDf2Cand;
        const int32_t* ids = tok + (size_t) i * kDf2Cand;
        int ord[kDf2Cand];
        double ex[kDf2Cand];
        for (int j = 0; j < kDf2Cand; ++j) ord[j] = j;
        std::stable_sort(ord, ord + kDf2Cand, [&](int x, int y) { return sc[x] > sc[y]; });
        // the request's own chain over the candidates: top_k, top_p, min_p, temperature (sampler.cu sampled_probs_warp)
        int n = sp.top_k >= 1 ? std::min(sp.top_k, kDf2Cand) : kDf2Cand;
        const double best = sc[ord[0]];
        if (sp.top_p < 1.0f) {
            double sum = 0.0, cum = 0.0;
            for (int j = 0; j < n; ++j) sum += std::exp(sc[ord[j]] - best);
            int cut = n;
            for (int j = 0; j < n; ++j)
                if ((cum += std::exp(sc[ord[j]] - best) / sum) >= (double) sp.top_p) { cut = j + 1; break; }
            n = std::min(n, std::max(cut, sp.min_keep));
        }
        if (sp.min_p > 0.0f)
            for (int j = 1; j < n; ++j)
                if (sc[ord[j]] < best + std::log((double) sp.min_p)) { n = j; break; }
        double sum = 0.0;
        for (int j = 0; j < n; ++j) sum += ex[j] = std::exp((sc[ord[j]] - best) * inv_t);
        int pick = 0;
        float* qp = reinterpret_cast<float*>(q + kSpecQEntries);
        if (std::isfinite(sum) && sum > 0.0) {
            const double u = philox_uniform_host(sp.seed, (uint64_t) (pos + i) | kSpecCtrDraft);
            double cum = 0.0;
            pick = n - 1;
            for (int j = 0; j < n; ++j)
                if (u < (cum += ex[j] / sum)) { pick = j; break; }
            for (int j = 0; j < n; ++j) { q[j] = ids[ord[j]]; qp[j] = (float) (ex[j] / sum); }
            gate[i] = (float) (ex[0] / sum);
        } else {   // no usable scores: one certain guess (an empty list is a point mass)
            n = 0;
            gate[i] = 0.0f;
        }
        if (n < kSpecQEntries) q[n] = -1;
        drafts[i] = ids[ord[pick]];
        b = 1 + i * kDf2Cand + ord[pick];
    }
}

}  // namespace strata::core
