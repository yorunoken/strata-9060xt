// The screened LM head (head_screen.hpp) against native_mmvq's whole one: the best-K logits bit for bit, the rows it computes, the time.
// headbench HEAD.q6k [X.f32]: the head's raw Q6_K blocks (2048 columns) and, if there, columns as STRATA_HEAD_SCREEN_DUMP writes
// them.  Every vouched window is also sampled from both sets of logits (T 1.0, top_p 0.95, top_k 20), plain and against a drafter's
// distribution (sample_tokens_spec): the draws must agree.  Without the second file the columns are mixtures of a few head rows, which is kinder than real ones.
#include "strata/kernels/head_screen.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/core/spec_prob.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>
namespace K = strata::kernels;
static void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(1); } }
static std::vector<uint8_t> slurp(const char* p) {
    std::FILE* f = std::fopen(p, "rb"); if (!f) { std::perror(p); std::exit(1); }
    std::fseek(f, 0, SEEK_END); std::vector<uint8_t> v((size_t) std::ftell(f)); std::rewind(f);
    if (std::fread(v.data(), 1, v.size(), f) != v.size()) std::exit(1);
    std::fclose(f); return v;
}
int main(int argc, char** argv) {
    if (argc < 2) return 2;
    constexpr int N = 2048, kRow = N / 256 * 210, k = 20;
    std::vector<uint8_t> head = slurp(argv[1]);
    const int V = (int) (head.size() / kRow);
    uint8_t* w; ck(cudaMalloc((void**) &w, head.size()), "w"); ck(cudaMemcpy(w, head.data(), head.size(), cudaMemcpyHostToDevice), "up");
    std::vector<float> xs;
    if (argc > 2) { auto b = slurp(argv[2]); xs.resize(b.size() / 4); std::memcpy(xs.data(), b.data(), xs.size() * 4); }
    else {
        std::mt19937 r(7); std::normal_distribution<float> n;
        xs.assign((size_t) 240 * N, 0.0f);
        for (int c = 0; c < 240; ++c) for (int i = 0; i < N; ++i) xs[(size_t) c * N + i] = n(r);
    }
    const int cols = (int) (xs.size() / N);
    cudaStream_t s; ck(cudaStreamCreate(&s), "stream");
    float *x, *a, *b; uint8_t* q; K::HeadScreenCol *hc, *dc;
    ck(cudaMalloc((void**) &x, 8 * N * 4), "x"); ck(cudaMalloc((void**) &a, (size_t) 8 * V * 4), "a"); ck(cudaMalloc((void**) &b, (size_t) 8 * V * 4), "b");
    ck(cudaMalloc((void**) &q, K::native_q8_1_bytes(N, 8)), "q");
    ck(cudaHostAlloc((void**) &hc, 8 * sizeof *hc, cudaHostAllocMapped), "hc"); ck(cudaHostGetDevicePointer((void**) &dc, hc, 0), "dc");
    std::vector<float> ha((size_t) 8 * V), hb((size_t) 8 * V), best;
    long long bad = 0, draws = 0, differ = 0, spec_draws = 0, spec_differ = 0, taken = 0, offered = 0;
    constexpr int Q = strata::core::kSpecQStride;
    int *pick, *dq, *dt; ck(cudaMalloc((void**) &pick, 16 * 4), "pick"); ck(cudaMalloc((void**) &dq, 8 * Q * 4), "dq"); ck(cudaMalloc((void**) &dt, 8 * 4), "dt");
    std::mt19937 rq(11); uint64_t counter = 0;
    for (int bits : {2, 3, 4}) {
        K::HeadScreen* h = K::head_screen_create(w, N, V, bits, k);
        if (!h) { std::printf("%d bits: not created\n", bits); return 1; }
        for (int T : {1, 2, 3, 4, 8}) {
            long long n = 0, ok = 0, rows = 0, wrong = 0, missed = 0; std::vector<int> per;
            for (int c = 0; c + T <= cols && n < 2400; c += T) {
                ck(cudaMemcpy(x, xs.data() + (size_t) c * N, (size_t) T * N * 4, cudaMemcpyHostToDevice), "x up");
                K::native_quantize_q8_1(x, q, N, T, s);
                K::native_mmvq(14, w, q, a, N, V, T, s);
                K::head_screen_logits(h, q, T, b, dc, s);
                ck(cudaStreamSynchronize(s), "sync");
                ck(cudaMemcpy(ha.data(), a, (size_t) T * V * 4, cudaMemcpyDeviceToHost), "a"); ck(cudaMemcpy(hb.data(), b, (size_t) T * V * 4, cudaMemcpyDeviceToHost), "b");
                rows += hc[0].rows; per.push_back(hc[0].rows);
                for (int t = 0; t < T; ++t) {
                    ++n; if (hc[t].ok != 1) continue; ++ok;
                    const float *fa = ha.data() + (size_t) t * V, *fb = hb.data() + (size_t) t * V;
                    best.assign(fa, fa + V); std::nth_element(best.begin(), best.begin() + k - 1, best.end(), std::greater<float>());
                    for (int v = 0; v < V; ++v) { if (fb[v] == K::kScreenOut) missed += fa[v] >= best[k - 1]; else wrong += std::memcmp(fa + v, fb + v, 4) != 0; }
                }
                bool all = true; for (int t = 0; t < T; ++t) all &= hc[t].ok == 1;
                if (!all) continue;
                K::SamplerParams sp; sp.seed = 1234; sp.counter = counter; counter += T; int got[16];
                K::sample_tokens(a, T, V, nullptr, 0, sp, pick, s); K::sample_tokens(b, T, V, nullptr, 0, sp, pick + 8, s);
                ck(cudaStreamSynchronize(s), "draw"); ck(cudaMemcpy(got, pick, 64, cudaMemcpyDeviceToHost), "got");
                for (int t = 0; t < T; ++t) { ++draws; differ += got[t] != got[8 + t]; }
                if (T < 2) continue;
                // the drafter: the best 30 tokens with the target's weights bent at random, its draft drawn from them
                std::vector<int> ql((size_t) 8 * Q, -1); int dtok[8] = {};
                for (int t = 0; t + 1 < T; ++t) {
                    const float* fa = ha.data() + (size_t) t * V; std::vector<int> id(V); for (int v = 0; v < V; ++v) id[v] = v;
                    std::partial_sort(id.begin(), id.begin() + 30, id.end(), [&](int x, int y) { return fa[x] > fa[y]; });
                    std::vector<double> pr(30); double sum = 0; std::normal_distribution<double> nd(0, 1.5);
                    for (int i = 0; i < 30; ++i) sum += pr[i] = std::exp((double) fa[id[i]] - fa[id[0]] + nd(rq));
                    for (int i = 0; i < 30; ++i) { const float f = (float) (pr[i] / sum); ql[t * Q + i] = id[i]; std::memcpy(&ql[t * Q + strata::core::kSpecQEntries + i], &f, 4); }
                    dtok[t] = id[std::discrete_distribution<int>(pr.begin(), pr.end())(rq)];
                }
                ck(cudaMemcpy(dq, ql.data(), ql.size() * 4, cudaMemcpyHostToDevice), "dq"); ck(cudaMemcpy(dt, dtok, 32, cudaMemcpyHostToDevice), "dt");
                if (!K::sample_tokens_spec(a, T, V, nullptr, 0, sp, dt, dq, T - 1, pick, s) || !K::sample_tokens_spec(b, T, V, nullptr, 0, sp, dt, dq, T - 1, pick + 8, s)) { std::printf("sample_tokens_spec refused\n"); return 1; }
                ck(cudaStreamSynchronize(s), "draw"); ck(cudaMemcpy(got, pick, 64, cudaMemcpyDeviceToHost), "got");
                for (int t = 0; t < T; ++t) { ++spec_draws; spec_differ += got[t] != got[8 + t]; taken += t + 1 < T && got[t] == dtok[t]; offered += t + 1 < T; }
            }
            std::sort(per.begin(), per.end());
            auto time = [&](auto&& f) {
                cudaEvent_t e0, e1; ck(cudaEventCreate(&e0), "e"); ck(cudaEventCreate(&e1), "e");
                for (int i = 0; i < 20; ++i) f();
                ck(cudaEventRecord(e0, s), "e"); for (int i = 0; i < 100; ++i) f(); ck(cudaEventRecord(e1, s), "e"); ck(cudaEventSynchronize(e1), "e");
                float ms; ck(cudaEventElapsedTime(&ms, e0, e1), "e"); cudaEventDestroy(e0); cudaEventDestroy(e1); return ms * 10.0f;
            };
            const float t0 = time([&] { K::native_mmvq(14, w, q, a, N, V, T, s); }), t1 = time([&] { K::head_screen_logits(h, q, T, b, dc, s); });
            std::printf("%d bits T %d: %lld columns, %lld vouched for, exact rows a window median %d max %d, wrong bits %lld, missed %lld | whole %.0f us, screened %.0f us\n",
                        bits, T, n, ok, per[per.size() / 2], per.back(), wrong, missed, t0, t1);
            bad += wrong + missed;
        }
        K::head_screen_destroy(h);
    }
    std::printf("draws from the screened logits: %lld of %lld plain and %lld of %lld speculative ones differ (%lld of %lld drafts taken)\n", differ, draws, spec_differ, spec_draws, taken, offered);
    bad += differ + spec_differ;
    std::printf("%s\n", bad ? "FAILED" : "every vouched column has its best 20 logits bit for bit");
    return bad != 0;
}
