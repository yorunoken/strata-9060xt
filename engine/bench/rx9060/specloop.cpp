// The whole loop as the launcher would run it: T=3 windows, the top gate, a prompt-lookup window picked without seeing the draw,
// a lookup tail after the drafts, uniforms keyed by position (so a position judged twice sees the SAME draws), residual samples.
// A random Markov model is the target, a perturbed one the drafter.  The joint of 4 emitted tokens is compared with the target's.
#include "strata/core/spec_prob.hpp"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include <map>
using namespace strata::core;
constexpr int V = 5, L = 4;
struct Row { int32_t id[V]; double p[V]; float q[V]; int n; };
static uint64_t mix(uint64_t x) { x += 0x9e3779b97f4a7c15ull; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull; x = (x ^ (x >> 27)) * 0x94d049bb133111ebull; return x ^ (x >> 31); }
static float uni(uint64_t seed, uint64_t ctr) { return (float) ((mix(mix(seed) ^ mix(ctr * 0x9fb21c651e98df25ull + 1)) >> 40) * (1.0 / (1ull << 24))); }
static Row make(std::mt19937_64& g, const Row* near, double noise, double topp) {
    std::normal_distribution<double> N; double lg[V];
    for (int i = 0; i < V; ++i) { double base = 0; if (near) { base = -4; for (int j = 0; j < near->n; ++j) if (near->id[j] == i) base = std::log(near->p[j] + 1e-9); } lg[i] = base + (near ? noise : 1.3) * N(g); }
    int o[V]; for (int i = 0; i < V; ++i) o[i] = i;
    std::sort(o, o + V, [&](int a, int b) { return lg[a] > lg[b]; });
    double s = 0, c = 0; for (int i = 0; i < V; ++i) s += std::exp(lg[i]);
    Row r{}; for (int i = 0; i < V; ++i) { r.id[r.n] = o[i]; r.p[r.n] = std::exp(lg[o[i]]) / s; c += r.p[r.n++]; if (c >= topp) break; }
    for (int i = 0; i < r.n; ++i) { r.p[i] /= c; r.q[i] = (float) r.p[i]; }
    return r;
}
int main(int argc, char** argv) {
    const bool broken = argc > 1;   // the control: the lookup is taken only when the drawn token agrees (the rule the engine avoids)
    const long N = 6000000; int bad = 0;
    for (int model = 0; model < 6; ++model) {
        std::mt19937_64 g(100 + model);
        std::vector<Row> P, Q; for (int i = 0; i < V * V; ++i) { P.push_back(make(g, nullptr, 0, 0.95)); Q.push_back(make(g, &P.back(), 0.9, 0.95)); }
        auto row = [&](std::vector<Row>& M, int a, int b) -> Row& { return M[(size_t) (a * V + b)]; };
        const float gate = 0.25f + 0.1f * model; std::vector<long> cnt(V * V * V * V); long win = 0, emitted = 0;
        for (long n = 0; n < N; ++n) {
            std::vector<int> t{0, 1}; const uint64_t seed = (uint64_t) n * 7919 + model;
            while ((int) t.size() < L + 2) {
                const int m = (int) t.size(); int d[4], nq = 0, T; int a = t[m - 2], b = t[m - 1];
                for (int j = 0; j < 2; ++j) {      // the drafter: gate on q's top before the draw is used
                    Row& q = row(Q, a, b); const float u = uni(seed, (uint64_t) (m + j) | kSpecCtrDraft); double c = 0; int pi = q.n - 1;
                    for (int i = 0; i < q.n; ++i) { c += q.p[i]; if (u < c) { pi = i; break; } }
                    if (q.q[0] < gate) break;
                    d[nq++] = q.id[pi]; a = b; b = q.id[pi];
                }
                const int look = (t[m - 1] * 3 + t[m - 2]) % V; bool sfx = look == 1 || look == 3;   // "the context was seen before"
                if (broken) sfx = sfx && nq > 0 && d[0] == look;
                if (sfx) { d[0] = look; d[1] = (look + 1) % V; nq = 0; T = 3; } else { T = nq + 1; if (nq == 2 && d[1] == 2) { d[2] = 4; ++T; } }
                int aa = t[m - 2], bb = t[m - 1]; ++win;
                for (int r = 0; r < T; ++r) {
                    Row& p = row(P, aa, bb); SpecP sp{p.id, p.p, p.n}; const uint64_t pos = (uint64_t) (m + r); int out;
                    if (r == T - 1) out = spec_sample(sp, uni(seed, pos));
                    else { Row& q = row(Q, aa, bb); SpecQ sq{q.id, q.q, r < nq ? q.n : -1}; out = spec_verify_row(sp, d[r], sq, uni(seed, pos | kSpecCtrAccept), uni(seed, pos | kSpecCtrResid)).token; }
                    t.push_back(out); ++emitted; if (r == T - 1 || out != d[r]) break; aa = bb; bb = out;
                }
            }
            ++cnt[(size_t) (((t[2] * V + t[3]) * V + t[4]) * V + t[5])];
        }
        double chi = 0; int df = -1;
        for (int c = 0; c < V * V * V * V; ++c) {
            int x[4] = {c / (V * V * V), c / (V * V) % V, c / V % V, c % V}; double pr = 1; int a = 0, b = 1;
            for (int i = 0; i < 4; ++i) { Row& r = row(P, a, b); double pi = 0; for (int j = 0; j < r.n; ++j) if (r.id[j] == x[i]) pi = r.p[j]; pr *= pi; a = b; b = x[i]; }
            if (pr * N < 5) { if (pr == 0 && cnt[(size_t) c]) chi += 1e9; continue; }
            chi += (cnt[(size_t) c] - pr * N) * (cnt[(size_t) c] - pr * N) / (pr * N); ++df;
        }
        const double lim = df + 3.1 * std::sqrt(2.0 * df) + 7; const bool ok = chi < lim; bad += !ok;
        std::printf("model %d gate %.2f: %.2f tokens a window, chi2 %.1f, df %d, 99.9%% limit %.1f %s\n", model, gate, (double) emitted / win, chi, df, lim, ok ? "ok" : "OFF");
    }
    std::printf("%s: %d of 6 off\n", broken ? "control (lookup only when the draw agrees)" : "the engine's rule", bad);
}
