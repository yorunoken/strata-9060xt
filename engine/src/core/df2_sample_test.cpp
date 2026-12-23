// src/core/df2_sample_test.cpp - DFlash2's sampled drafts (include/strata/core/df2_sample.hpp), no GPU.
//
// A Markov target over 17 tokens emits three tokens through the serve loop's rounds: draw a block with df2_sample_walk (the same
// (seed, position) draws again when a later round reaches a position twice), cut it where the product of the gates falls below
// the threshold, judge each row with spec_verify_row, start the next round after the first miss.  The joint histogram of the
// three tokens must be the target's (chi-square, 99.9%).  The control cuts on the DRAWN token's probability and must fail.
#include "strata/core/df2_sample.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace strata::core;

namespace {

constexpr int V = 17, N = 3, ROWS = 4;

struct Table {   // the block drawn after one prefix token at one depth
    std::vector<float> pair;
    std::vector<int32_t> tok;
};

double run(double temp, int top_k, float top_p, float min_p, double conf, bool gate_on_pick, uint64_t seed0, double* crit) {
    std::mt19937_64 g(seed0);
    std::normal_distribution<float> nd(0.0f, 1.6f);
    std::vector<std::array<double, V>> P(V);   // the target: p(next | last)
    std::vector<std::array<float, V>> lg(V);
    for (int a = 0; a < V; ++a) {
        double s = 0.0;
        for (int b = 0; b < V; ++b) { lg[a][b] = nd(g); s += P[a][b] = std::exp((double) lg[a][b]); }
        for (int b = 0; b < V; ++b) P[a][b] /= s;
    }
    std::vector<Table> tab(V);   // the drafter: noisy copies of the target's logits over 16 of the 17 tokens
    for (int a = 0; a < V; ++a) {
        Table& t = tab[a];
        t.tok.resize(ROWS * kDf2Cand);
        for (int i = 0; i < ROWS; ++i)
            for (int j = 0, skip = (int) (g() % V), k = 0; k < V; ++k)
                if (k != skip) t.tok[i * kDf2Cand + j++] = k;
        t.pair.resize(df2_pair_rows(ROWS) * kDf2Cand);
        for (int b = 0; b < df2_pair_rows(ROWS); ++b) {
            const int row = b == 0 ? 0 : 1 + (b - 1) / kDf2Cand;
            const int prev = b == 0 ? a : t.tok[(row - 1) * kDf2Cand + (b - 1) % kDf2Cand];
            for (int j = 0; j < kDf2Cand; ++j) t.pair[b * kDf2Cand + j] = lg[prev][t.tok[row * kDf2Cand + j]] + 0.5f * nd(g);
        }
    }
    std::array<int32_t, V> ids;
    for (int i = 0; i < V; ++i) ids[i] = i;
    strata::kernels::SamplerParams sp{};
    sp.greedy = false;
    sp.temperature = (float) temp; sp.top_k = top_k; sp.top_p = top_p; sp.min_p = min_p; sp.min_keep = 1;
    const int trials = 1000000;
    std::vector<double> count(V * V * V, 0.0);
    auto uni = [&] { return (float) (g() >> 40) * (1.0f / 16777216.0f); };
    long rows = 0, hits = 0;
    for (int n = 0; n < trials; ++n) {
        sp.seed = g();
        int32_t out[N + ROWS + 1] = {0};
        int made = 0, last = 0;
        while (made < N) {
            int32_t d[ROWS], q[ROWS * kSpecQStride];
            float gate[ROWS];
            df2_sample_walk(tab[last].pair.data(), tab[last].tok.data(), ROWS, sp, made, d, gate, q);
            if (gate_on_pick)
                for (int i = 0; i < ROWS; ++i)
                    for (int j = 0; j < kSpecQEntries && q[i * kSpecQStride + j] >= 0; ++j)
                        if (q[i * kSpecQStride + j] == d[i]) gate[i] = reinterpret_cast<const float*>(q + i * kSpecQStride + kSpecQEntries)[j];
            int T = 1;
            double chain = 1.0;
            while (T <= ROWS && (chain *= gate[T - 1]) >= conf) ++T;
            bool miss = false;
            for (int t = 0; t < T && !miss; ++t) {   // row t follows `last`; the last row is a plain sample
                const SpecP p{ids.data(), P[last].data(), V};
                if (t == T - 1) { last = spec_sample(p, uni()); miss = true; }
                else {
                    const int32_t* ql = q + t * kSpecQStride;
                    int nq = 0;
                    while (nq < kSpecQEntries && ql[nq] >= 0) ++nq;
                    const SpecResult r = spec_verify_row(p, d[t], SpecQ{ql, reinterpret_cast<const float*>(ql + kSpecQEntries), nq}, uni(), uni());
                    ++rows; hits += r.accepted;
                    miss = !r.accepted;
                    last = r.token;
                }
                out[made++] = last;
            }
        }
        ++count[(out[0] * V + out[1]) * V + out[2]];
    }
    double stat = 0.0, po = 0.0, pe = 0.0;
    int cells = 0;
    for (int a = 0; a < V; ++a) for (int b = 0; b < V; ++b) for (int c = 0; c < V; ++c) {
        const double e = P[0][a] * P[a][b] * P[b][c] * trials, o = count[(a * V + b) * V + c];
        if (e < 5.0) { po += o; pe += e; continue; }
        stat += (o - e) * (o - e) / e; ++cells;
    }
    if (pe >= 5.0) { stat += (po - pe) * (po - pe) / pe; ++cells; }
    const double df = cells - 1, k = 2.0 / (9.0 * df);
    *crit = df * std::pow(1.0 - k + 3.0902 * std::sqrt(k), 3.0);
    std::printf("  T %.1f top_k %2d top_p %.2f min_p %.2f conf %.2f%s: chi2 %8.1f, bound %7.1f, accepted %.3f of the drafts\n",
                temp, top_k, top_p, min_p, conf, gate_on_pick ? " (control: gate on the drawn token)" : "", stat, *crit, rows ? (double) hits / rows : 0.0);
    return stat;
}

}  // namespace

int main() {
    int fail = 0;
    double c = 0.0;
    fail += run(1.0, 20, 0.95f, 0.0f, 0.35, false, 1, &c) > c;
    fail += run(1.0, 20, 0.95f, 0.0f, 0.05, false, 2, &c) > c;
    fail += run(0.6, 5, 1.0f, 0.1f, 0.35, false, 3, &c) > c;
    fail += run(1.5, 0, 1.0f, 0.0f, 0.0, false, 4, &c) > c;
    fail += run(1.0, 20, 0.95f, 0.0f, 0.35, true, 1, &c) <= c;
    double mean = 0.0;   // the host Philox is uniform
    for (int i = 0; i < 1000000; ++i) mean += philox_uniform_host(7, (uint64_t) i | kSpecCtrDraft) / 1000000.0;
    fail += std::fabs(mean - 0.5) > 0.002;
    std::printf("df2_sample_test: %s\n", fail ? "FAILED" : "passed");
    return fail != 0;
}
