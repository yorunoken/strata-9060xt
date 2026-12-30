#pragma once
// engine/src/glimmer/glimmer_spec_sample.hpp
// Drafts for requests with a temperature, on the host. The drafter's tokens are drawn from its own distribution instead of
// always being its best guess, and all tokens of a round are judged together (block verification, algorithm 2 of
// arXiv:2403.10444). The reply keeps exactly the distribution of the model alone; a round keeps more tokens.
// Copied text goes through the same judge: there the proposal is certain of its token.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::glimmer {

// What the request allows: the filters of k_verify_leviathan, for lists of up to 64 tokens.
struct SampleFilter {
    double temperature = 1.0;
    int top_k = 64;
    double top_p = 1.0;
    double min_p = 0.0;
};

template <int N>
struct TokenDist {
    int n = 0;
    int32_t id[N];
    double p[N];

    double prob(int32_t tok) const noexcept {
        for (int i = 0; i < n; ++i) if (id[i] == tok) return p[i];
        return 0.0;
    }
};
using DraftDist = TokenDist<16>;   // the drafter's candidates for one position
using TargetDist = TokenDist<64>;  // the model's candidates after one more draft

template <class Rng>
inline double unit_draw(Rng& rng) { return static_cast<double>(rng() >> 11) * 0x1p-53; }

// Softmax over `count` candidates sorted best first, cut by top_k, min_p and top_p. An id below 0 or a NaN ends the list.
template <int N, class CandT>
inline void filter_candidates(const CandT* cand, int count, const SampleFilter& f, TokenDist<N>& out) noexcept {
    out.n = 0;
    const int limit = std::min({count, N, std::max(1, f.top_k)});
    const double inv_t = 1.0 / std::max(1e-5, f.temperature);
    double total = 0.0;
    for (int i = 0; i < limit; ++i) {
        const double score = cand[i].score;
        if (cand[i].id < 0 || std::isnan(score) || std::isinf(score)) break;
        const double w = std::exp((score - static_cast<double>(cand[0].score)) * inv_t);
        if (i > 0 && w < f.min_p) break;
        out.id[i] = cand[i].id;
        out.p[i] = w;
        total += w;
        ++out.n;
    }
    if (f.top_p < 1.0) {
        double cum = 0.0;
        int keep = 0;
        while (keep < out.n) {
            cum += out.p[keep++];
            if (cum >= f.top_p * total) break;
        }
        out.n = keep;
        total = cum;
    }
    for (int i = 0; i < out.n; ++i) out.p[i] /= total;
}

template <int N, class Rng>
inline int32_t draw_token(const TokenDist<N>& d, Rng& rng) {
    const double u = unit_draw(rng);
    double cum = 0.0;
    for (int i = 0; i < d.n; ++i) {
        cum += d.p[i];
        if (u < cum) return d.id[i];
    }
    return d.n > 0 ? d.id[d.n - 1] : 0;
}

// The DFlash-2 selector chain (glimmer_cpu_selector.hpp) with each token drawn from the scores instead of taking the best.
// out_ids[0] is the anchor; out_q[r] is the distribution out_ids[r + 1] was drawn from.
template <class CandT, class Rng>
inline void sample_draft_chain(const uint16_t* sel_pred, const uint16_t* sel_succ, const CandT* cand,
                               const uint8_t* cand_cnt, const float* gate, int32_t anchor, int rank, int vocab,
                               int steps, const SampleFilter& f, Rng& rng, int32_t* out_ids, DraftDist* out_q) {
    struct Scored { float score; int32_t id; };
    auto bf16 = [](uint16_t raw) {
        const uint32_t bits = static_cast<uint32_t>(raw) << 16;
        float v;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    };
    int32_t prev = (anchor >= 0 && anchor < vocab) ? anchor : 0;
    out_ids[0] = prev;
    for (int r = 0; r < steps; ++r) {
        const uint16_t* pred = sel_pred + static_cast<size_t>(prev) * static_cast<size_t>(rank);
        const float* g = gate + static_cast<size_t>(r) * static_cast<size_t>(rank);
        Scored s[16];
        int n = 0;
        for (int c = 0; c < std::min<int>(cand_cnt[r], 16); ++c) {
            const CandT& k = cand[r * 16 + c];
            if (k.id < 0 || k.id >= vocab) continue;
            const uint16_t* succ = sel_succ + static_cast<size_t>(k.id) * static_cast<size_t>(rank);
            float dot = 0.0f;
            for (int i = 0; i < rank; ++i) dot += bf16(pred[i]) * g[i] * bf16(succ[i]);
            const float score = k.score + dot;
            if (std::isfinite(score)) s[n++] = {score, k.id};
        }
        std::sort(s, s + n, [](const Scored& a, const Scored& b) {
            return a.score != b.score ? a.score > b.score : a.id < b.id;
        });
        filter_candidates(s, n, f, out_q[r]);
        prev = draw_token(out_q[r], rng);
        out_ids[r + 1] = prev;
    }
}

// Judges the width - 1 drafts of a round together. cand holds 64 candidates per row, best first: row i is what the model
// says after i drafts. q[i] is what draft[i + 1] was drawn from; no q means the drafts were certain (copied text).
// Returns how many drafts stay; `next` is the token after them.
template <class CandT, class Rng>
inline int verify_block(const CandT* cand, int width, const int32_t* draft, const DraftDist* q,
                        const SampleFilter& f, Rng& rng, int32_t& next) {
    // Left over at a row once the drafts so far were kept with probability `keep`: keep * p - q, where positive.
    auto rest = [&](const TargetDist& p, int row, double keep, TargetDist& out) {
        double sum = 0.0;
        out.n = p.n;
        for (int i = 0; i < p.n; ++i) {
            const double qi = q ? q[row].prob(p.id[i]) : (p.id[i] == draft[row + 1] ? 1.0 : 0.0);
            out.id[i] = p.id[i];
            out.p[i] = std::max(0.0, keep * p.p[i] - qi);
            sum += out.p[i];
        }
        return sum;
    };
    TargetDist p, left, best;
    filter_candidates(cand, 64, f, p);
    if (width <= 1) {
        next = draw_token(p, rng);
        return 0;
    }
    int kept = 0;
    double keep = 1.0;
    double best_sum = rest(p, 0, 1.0, best);
    TargetDist fallback = p;
    for (int i = 1; i < width; ++i) {
        const double qx = q ? q[i - 1].prob(draft[i]) : 1.0;
        keep = qx > 0.0 ? std::min(1.0, keep * p.prob(draft[i]) / qx) : 0.0;
        if (keep <= 0.0) break;
        filter_candidates(cand + static_cast<size_t>(i) * 64, 64, f, p);
        if (i == width - 1) {
            if (unit_draw(rng) < keep) {
                next = draw_token(p, rng);
                return i;
            }
            break;
        }
        const double sum = rest(p, i, keep, left);
        const double off = sum + 1.0 - keep;
        if (off <= 0.0 || unit_draw(rng) * off < sum) {
            kept = i;
            best = left;
            best_sum = sum;
            fallback = p;
        }
    }
    if (best_sum > 1e-12) {
        for (int i = 0; i < best.n; ++i) best.p[i] /= best_sum;
        next = draw_token(best, rng);
    } else {
        next = draw_token(fallback, rng);
    }
    return kept;
}

} // namespace strata::glimmer
