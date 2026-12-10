// src/kernels/verify_fuse_parity.cpp - the verify layer's opt-in launch fusions against the launches they replace, memcmp.
// GPU, synthetic, no model. Pass --mlp for the HIP q4_lite router/pair and down fusion, including graph replay.
//  - STRATA_RHP_FUSE (Q4_OPT builds): route_hits_publish_256x8 against native_router_topk_logits (256 x 8) +
//    resident_hits_plan + doorbell_publish_res.  1..8 tokens, logits with ties, NaNs and -inf, residency 0% / 35% / 75% /
//    100%, with and without a slot table: the ids and weights, every word of the plan, the published ids and rows
//    (mapped host memory, as the engine uses) and the ring.
//  - STRATA_ROWS_COMBINE: native_moe_combine_multi_hits_mapped against copy_rows_from_mapped_after +
//    native_moe_combine_multi_hits_added(_gated).  1..8 tokens, 0 / some / all rows hits, gated and not.
#include "strata/core/geometry.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/verify_kernels.hpp"

#if defined(STRATA_USE_HIP) && defined(STRATA_Q4_OPT)
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/mlp_fuse.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <utility>
#endif
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <class T>
T* mapped(size_t n, T** dev) {
    T* host = nullptr;
    ck(cudaHostAlloc((void**) &host, n * sizeof(T), cudaHostAllocMapped), "hostalloc");
    ck(cudaHostGetDevicePointer((void**) dev, host, 0), "devptr");
    return host;
}
}  // namespace

int rhp_cases(int& cases) {
#ifndef STRATA_Q4_OPT
    std::printf("rhp: needs a STRATA_Q4_OPT build, skipped\n");
    return 0;
#else
    constexpr int NE = 256, K = 8, N = 2048, MAXT = 8;
    const long long capx = 16LL * K;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    const size_t plan_words = (size_t) (ptr_off + 4 * capx + capx + 16);
    const long long blob = 1337;
    uint8_t* const cache_base = reinterpret_cast<uint8_t*>(uintptr_t(0x40000000));   // never dereferenced
    std::mt19937 rng(9060);
    std::normal_distribution<float> nd(0.f, 1.f);

    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    float *d_logits, *d_x;
    int32_t* d_res;
    unsigned long long* d_off;
    ck(cudaMalloc(&d_logits, MAXT * NE * 4), "logits");
    ck(cudaMalloc(&d_x, MAXT * N * 4), "x");
    ck(cudaMalloc(&d_res, NE * 4), "res");
    ck(cudaMalloc(&d_off, 1024 * 8), "off");
    std::vector<unsigned long long> off(1024);
    for (int i = 0; i < 1024; ++i) off[i] = (unsigned long long) i * 4096 + (i % 7) * 64;
    ck(cudaMemcpy(d_off, off.data(), off.size() * 8, cudaMemcpyHostToDevice), "off");
    std::vector<float> x(MAXT * N);
    for (auto& v : x) v = nd(rng);
    ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");

    struct Out {
        int32_t* ids;
        float* w;
        int32_t* plan;
        float *x_out, *dx_out;
        int32_t *ids_out, *dids_out;
        uint32_t *seq, *dseq;
    } o[2];
    for (auto& b : o) {
        ck(cudaMalloc(&b.ids, MAXT * K * 4), "ids");
        ck(cudaMalloc(&b.w, MAXT * K * 4), "w");
        ck(cudaMalloc(&b.plan, plan_words * 4), "plan");
        b.x_out = mapped<float>(MAXT * N, &b.dx_out);
        b.ids_out = mapped<int32_t>(MAXT * K, &b.dids_out);
        b.seq = mapped<uint32_t>(1, &b.dseq);
    }

    int bad = 0;
    const int first = cases;
    for (int pct : {0, 35, 75, 100}) {
        std::vector<int32_t> res(NE, -1);
        for (int e = 0; e < NE; ++e)
            if (pct == 100 || (pct > 0 && (int) (rng() % 100) < pct)) res[e] = (e * 37 + 11) % 1000;
        ck(cudaMemcpy(d_res, res.data(), NE * 4, cudaMemcpyHostToDevice), "res");
        for (int n = 1; n <= MAXT; ++n) {
            for (int variant = 0; variant < 3; ++variant) {
                std::vector<float> lg((size_t) n * NE);
                for (auto& v : lg) v = nd(rng);
                if (variant >= 1)   // ties: a few logits share one value
                    for (int t = 0; t < n; ++t)
                        for (int j = 0; j < 6; ++j) lg[(size_t) t * NE + (rng() % NE)] = 2.5f;
                if (variant == 2)   // NaN and -inf entries
                    for (int t = 0; t < n; ++t) {
                        lg[(size_t) t * NE + (rng() % NE)] = std::numeric_limits<float>::quiet_NaN();
                        lg[(size_t) t * NE + (rng() % NE)] = -std::numeric_limits<float>::infinity();
                    }
                ck(cudaMemcpy(d_logits, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice), "lg");
                for (int use_off = 0; use_off < 2; ++use_off) {
                    const unsigned long long* so = use_off ? d_off : nullptr;
                    for (auto& b : o) {
                        ck(cudaMemset(b.ids, 0xCD, MAXT * K * 4), "m1");
                        ck(cudaMemset(b.w, 0xCD, MAXT * K * 4), "m2");
                        ck(cudaMemset(b.plan, 0xAB, plan_words * 4), "m3");
                        std::memset(b.x_out, 0xEF, MAXT * N * 4);
                        std::memset(b.ids_out, 0xEF, MAXT * K * 4);
                        *b.seq = 41;
                    }
                    k::native_router_topk_logits(d_logits, o[0].ids, o[0].w, n, s);
                    k::resident_hits_plan(o[0].ids, n * K, K, d_res, NE, cache_base, so, blob, o[0].plan, capx, s);
                    k::doorbell_publish_res(d_x, o[0].ids, d_res, NE, (int64_t) n * N, (int64_t) n * K, o[0].dx_out,
                                            o[0].dids_out, o[0].dseq, s);
                    k::route_hits_publish_256x8(d_logits, o[1].ids, o[1].w, n, d_res, NE, cache_base, so, blob, o[1].plan,
                                                capx, d_x, (int64_t) n * N, o[1].dx_out, o[1].dids_out, o[1].dseq, s);
                    ck(cudaStreamSynchronize(s), "sync");
                    std::vector<int32_t> ids[2], plan[2];
                    std::vector<float> w[2];
                    for (int i = 0; i < 2; ++i) {
                        ids[i].resize(MAXT * K);
                        w[i].resize(MAXT * K);
                        plan[i].resize(plan_words);
                        ck(cudaMemcpy(ids[i].data(), o[i].ids, MAXT * K * 4, cudaMemcpyDeviceToHost), "g1");
                        ck(cudaMemcpy(w[i].data(), o[i].w, MAXT * K * 4, cudaMemcpyDeviceToHost), "g2");
                        ck(cudaMemcpy(plan[i].data(), o[i].plan, plan_words * 4, cudaMemcpyDeviceToHost), "g3");
                    }
                    const bool ok_ids = ids[0] == ids[1];
                    const bool ok_w = std::memcmp(w[0].data(), w[1].data(), w[0].size() * 4) == 0;
                    const bool ok_plan = plan[0] == plan[1];
                    const bool ok_pub = std::memcmp(o[0].x_out, o[1].x_out, (size_t) MAXT * N * 4) == 0 &&
                                        std::memcmp(o[0].ids_out, o[1].ids_out, (size_t) MAXT * K * 4) == 0 &&
                                        *o[0].seq == 42 && *o[1].seq == 42;
                    ++cases;
                    if (!(ok_ids && ok_w && ok_plan && ok_pub)) {
                        ++bad;
                        std::printf("    *** pct=%d n=%d variant=%d off=%d: ids %d weights %d plan %d publish %d ***\n", pct, n,
                                    variant, use_off, ok_ids, ok_w, ok_plan, ok_pub);
                    }
                }
            }
        }
    }
    std::printf("rhp: %d of %d cases identical\n", cases - first - bad, cases - first);
    return bad;
#endif
}

int rows_combine_cases(int& cases) {
    constexpr int KU = (int) strata::core::kCompiledGeometry.n_expert_used, N = 2048, MAXT = 8;
    std::mt19937 rng(3436);
    std::normal_distribution<float> nd(0.f, 1.f);
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    const size_t rows_n = (size_t) MAXT * KU * N;
    float* d_rows_m = nullptr;
    float* rows_m = mapped<float>(rows_n, &d_rows_m);
    uint32_t* d_flag = nullptr;
    uint32_t* flag = mapped<uint32_t>(1, &d_flag);
    float *d_parts, *d_hits, *d_w, *d_sh, *d_g, *d_out0, *d_out1;
    int32_t *d_dst, *d_count;
    ck(cudaMalloc(&d_parts, rows_n * 4), "parts");
    ck(cudaMalloc(&d_hits, rows_n * 4), "hits");
    ck(cudaMalloc(&d_w, MAXT * KU * 4), "w");
    ck(cudaMalloc(&d_sh, MAXT * N * 4), "sh");
    ck(cudaMalloc(&d_g, MAXT * 4), "g");
    ck(cudaMalloc(&d_out0, MAXT * N * 4), "o0");
    ck(cudaMalloc(&d_out1, MAXT * N * 4), "o1");
    ck(cudaMalloc(&d_dst, MAXT * KU * 4), "dst");
    ck(cudaMalloc(&d_count, 4), "count");
    auto fill = [&](float* d, size_t n) {
        std::vector<float> h(n);
        for (auto& v : h) v = nd(rng);
        ck(cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice), "fill");
    };
    int bad = 0;
    const int first = cases;
    for (int n = 1; n <= MAXT; ++n)
        for (int hit_pct : {0, 60, 100})
            for (int gated = 0; gated < 2; ++gated) {
                for (size_t i = 0; i < (size_t) n * KU * N; ++i) rows_m[i] = nd(rng);
                fill(d_hits, (size_t) n * KU * N);
                fill(d_w, (size_t) n * KU);
                fill(d_sh, (size_t) n * N);
                fill(d_g, (size_t) n);
                std::vector<int32_t> dst;
                for (int r = 0; r < n * KU; ++r)
                    if ((int) (rng() % 100) < hit_pct) dst.push_back(r);
                std::shuffle(dst.begin(), dst.end(), rng);
                const int32_t cnt = (int32_t) dst.size();
                if (cnt) ck(cudaMemcpy(d_dst, dst.data(), cnt * 4, cudaMemcpyHostToDevice), "dst");
                ck(cudaMemcpy(d_count, &cnt, 4, cudaMemcpyHostToDevice), "count");
                *flag = 7;
                ck(cudaMemset(d_parts, 0xAB, rows_n * 4), "m");
                ck(cudaMemset(d_out0, 0xCD, MAXT * N * 4), "m0");
                ck(cudaMemset(d_out1, 0xEF, MAXT * N * 4), "m1");
                k::copy_rows_from_mapped_after(d_flag, 7, d_parts, d_rows_m, (int64_t) n * KU, N, d_dst, d_count, s);
                if (gated)
                    k::native_moe_combine_multi_hits_added_gated(d_parts, d_hits, d_dst, d_count, d_w, d_sh, d_g, d_out0, N,
                                                                 KU, n, s);
                else
                    k::native_moe_combine_multi_hits_added(d_parts, d_hits, d_dst, d_count, d_w, d_sh, d_out0, N, KU, n, s);
                k::native_moe_combine_multi_hits_mapped(d_rows_m, d_hits, d_dst, d_count, d_w, d_sh, gated ? d_g : nullptr,
                                                        d_out1, N, KU, n, d_flag, 7, s);
                ck(cudaStreamSynchronize(s), "sync");
                std::vector<float> o0((size_t) n * N), o1((size_t) n * N);
                ck(cudaMemcpy(o0.data(), d_out0, o0.size() * 4, cudaMemcpyDeviceToHost), "g0");
                ck(cudaMemcpy(o1.data(), d_out1, o1.size() * 4, cudaMemcpyDeviceToHost), "g1");
                ++cases;
                if (std::memcmp(o0.data(), o1.data(), o0.size() * 4) != 0) {
                    ++bad;
                    std::printf("    *** rows combine n=%d hits=%d%% gated=%d differs ***\n", n, hit_pct, gated);
                }
            }
    std::printf("rows combine: %d of %d cases identical\n", cases - first - bad, cases - first);
    return bad;
}

#if defined(STRATA_USE_HIP) && defined(STRATA_Q4_OPT)
namespace {
template<class T>
T* device(size_t n) {
    T* p;
    ck(cudaMalloc(&p, n * sizeof(T)), "mlp allocation");
    return p;
}

int mlp_cases(int& cases) {
    constexpr int N = 2048, FF = 512, NE = 256, K = 8, max_t = 4, cap = max_t * K;
    constexpr int ptr_word = (4 + cap + 1 + 2 * cap + 1) & ~1;
    constexpr int plan_words = ptr_word + 4 * cap + cap + 16;
    constexpr int slots = 3, repeats = 64;
    const size_t scratch_bytes = k::native_expert_scratch_bytes(cap, FF);
    cudaStream_t s;
    ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "mlp stream");
    std::mt19937 rng(9061);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    auto upload = [](auto* dst, const auto& src) {
        ck(cudaMemcpy(dst, src.data(), src.size() * sizeof(src[0]), cudaMemcpyHostToDevice), "mlp upload");
    };
    auto* x = device<float>(max_t * N);
    auto* xq = device<uint8_t>(max_t * N / 32 * 36);
    auto* bf = device<uint16_t>((NE + 1) * N);
    std::vector<uint16_t> router((NE + 1) * N);
    for (auto& v : router) v = k::bf16_from_f32(dist(rng));
    upload(bf, router);

    // All six formats here start each block with a half scale. Randomize every code and keep scales finite.
    auto random_blocks = [&](uint8_t* dst, size_t bytes, size_t block) {
        for (size_t i = 0; i < bytes; i += block) {
            const uint16_t scale = uint16_t(0x1800 + rng() % 0x400);
            std::memcpy(dst + i, &scale, 2);
            for (size_t j = 2; j < block; ++j) dst[i + j] = uint8_t(rng());
        }
    };
    const size_t wb = size_t(N) * FF / 32 * 34;
    std::vector<uint8_t> shared_weights(3 * wb);
    random_blocks(shared_weights.data(), shared_weights.size(), 34);
    auto* sw = device<uint8_t>(shared_weights.size());
    upload(sw, shared_weights);
    const auto largest = k::native_expert_layout(21, 21, N, FF);
    auto* blobs = device<uint8_t>(slots * largest.bytes);
    auto* slot_off = device<unsigned long long>(slots);
    auto* res = device<int32_t>(NE);
    auto* counter = device<uint32_t>(1);
    ck(cudaMemset(counter, 0, sizeof(uint32_t)), "mlp initial counter");
    auto* hidden_q = device<uint8_t>(max_t * FF / 32 * 36);

    struct Path {
        k::MlpShared sh;
        k::MlpPublish p;
        float *logits, *g, *experts, *host_x;
        int32_t* host_ids;
        uint32_t* ring;
        uint8_t* scratch;
    } path[2]{};
    for (auto& a : path) {
        a.sh = {sw, sw + wb, sw + 2 * wb, device<float>(max_t * FF), device<float>(max_t * FF), device<float>(max_t * N)};
        a.logits = device<float>(max_t * NE);
        a.g = device<float>(max_t);
        a.scratch = device<uint8_t>(scratch_bytes);
        a.experts = device<float>(cap * N);
        a.p.ids = device<int32_t>(cap);
        a.p.weights = device<float>(cap);
        a.p.plan = device<int32_t>(plan_words);
        a.p.capx = cap;
        a.p.cache_base = blobs;
        a.p.res = res;
        a.host_x = mapped<float>(max_t * N, &a.p.x_out);
        a.host_ids = mapped<int32_t>(cap, &a.p.ids_out);
        a.ring = mapped<uint32_t>(1, &a.p.seq);
    }
    int bad = 0;
    std::vector<float> input(max_t * N);
    std::vector<int32_t> residency(NE);
    const int first = cases;
    for (int gu : {16, 17, 22, 18, 21}) for (int down : {16, 17, 22, 18, 21}) {
        const auto L = k::native_expert_layout(gu, down, N, FF);
        if (!k::mlp_experts_supported(gu, down)) {
            std::fprintf(stderr, "mlp: set STRATA_EXP_MODE=8 and STRATA_LDS_DOWN_IQ2=1 for this test\n");
            return 1;
        }
        std::vector<uint8_t> blob(slots * L.bytes);
        for (int i = 0; i < slots; ++i) {
            auto* b = blob.data() + i * L.bytes;
            random_blocks(b, L.down_off, k::iq_row_bytes(gu, 256));
            random_blocks(b + L.down_off, L.bytes - L.down_off, k::iq_row_bytes(down, 256));
        }
        upload(blobs, blob);
        std::vector<unsigned long long> offsets(slots);
        for (int i = 0; i < slots; ++i) offsets[i] = (slots - 1 - i) * L.bytes;
        upload(slot_off, offsets);
        for (int n = 1; n <= max_t; ++n) for (int mode : {1, 3}) {
            auto& ref = path[0];
            auto& fused = path[1];
            if (!k::mlp_shared_supported(fused.sh, n)) {
                std::fprintf(stderr, "mlp: the shared projection declined %d rows\n", n);
                return 1;
            }
            for (auto& a : path) {
                a.p.blob = L.bytes;
                a.p.slot_off = n % 2 == 0 ? slot_off : nullptr;
                *a.ring = 17;
                std::memset(a.host_ids, 0xad, cap * sizeof(int32_t));
                std::memset(a.host_x, 0xeb, max_t * N * sizeof(float));
            }
            fused.p.counter = mode == 3 ? counter : nullptr;
            auto launch = [&](Path& a, bool fuse) {
                auto& p = a.p;
                // Poison active outputs independently; holes in the plan, scratch and hit rows keep common sentinels.
                for (const auto& pair : {std::pair{a.logits, n * NE}, {a.g, n}, {a.sh.gate, n * FF},
                                         {a.sh.up, n * FF}, {a.sh.out, n * N}, {p.weights, n * K}})
                    ck(cudaMemsetAsync(pair.first, fuse ? 0xfe : 0xed, pair.second * sizeof(float), s), "poison");
                ck(cudaMemsetAsync(p.ids, fuse ? 0xfe : 0xed, n * K * sizeof(int32_t), s), "ids");
                ck(cudaMemsetAsync(p.plan, 0xcc, plan_words * sizeof(int32_t), s), "plan");
                ck(cudaMemsetAsync(a.scratch, 0xcd, scratch_bytes, s), "scratch");
                ck(cudaMemsetAsync(a.experts, 0xce, cap * N * sizeof(float), s), "expert rows");
                if (fuse) k::mlp_router_pair(x, xq, bf, bf + NE * N, a.logits, a.g, a.sh, n, p, s);
                else if (!k::bf16_gemv_fp32_mmvf_multi_aux(x, N, bf, a.logits, NE, N, NE, n, bf + NE * N, a.g, 1, s)) {
                    std::fprintf(stderr, "mlp: reference router declined %d rows\n", n);
                    std::exit(2);
                }
                if (!fuse || mode == 1)
                    k::route_hits_publish_256x8(a.logits, p.ids, p.weights, n, res, NE, blobs, p.slot_off, L.bytes, p.plan,
                                                cap, x, n * N, p.x_out, p.ids_out, p.seq, s);
                auto* start = p.plan + 4;
                auto* dst = start + cap + 1;
                auto* tok = dst + cap;
                const auto* ptr = reinterpret_cast<const unsigned long long*>(p.plan + ptr_word);
                if (fuse) {
                    k::mlp_grouped(L, ptr, start, p.plan, dst, tok, xq, a.scratch, a.experts, a.sh, n, s);
                } else {
                    if (n == 1) {
                        k::native_mmvq(8, sw, xq, a.sh.gate, N, FF, n, s);
                        k::native_mmvq(8, sw + wb, xq, a.sh.up, N, FF, n, s);
                    } else if (!k::native_mmvq_pair(8, sw, sw + wb, xq, a.sh.gate, a.sh.up, N, FF, n, s)) {
                        std::fprintf(stderr, "mlp: reference pair declined %d rows\n", n);
                        std::exit(2);
                    }
                    k::native_swiglu_quantize_q8_1(a.sh.gate, a.sh.up, hidden_q, FF, n, s);
                    k::native_mmvq(8, sw + 2 * wb, hidden_q, a.sh.out, FF, N, n, s);
                    k::native_expert_grouped(L, ptr, start, p.plan, dst, tok, n * K, n * K, xq, a.scratch, a.experts, s);
                }
            };
            const bool stress = mode == 3 && gu == 16 && down == 16;
            const int runs = stress ? repeats : 1;
            cudaGraph_t graph{};
            cudaGraphExec_t exec{};
            if (stress) {
                ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "mlp capture");
                launch(fused, true);
                ck(cudaStreamEndCapture(s, &graph), "mlp end capture");
                ck(cudaGraphInstantiate(&exec, graph, 0), "mlp instantiate");
            }
            for (int r = 0; r < runs; ++r) {
                for (auto& v : input) v = dist(rng);
                // Repeated picks for the same expert fill 2-, 3- and 4-entry groups in the routed down.
                if (stress && r % 3 == 1)
                    for (int j = 1; j < n; ++j) std::copy_n(input.begin(), N, input.begin() + j * N);
                for (int i = 0; i < NE; ++i) {
                    bool hit = i % 4 != 0;
                    if (stress && r % 3 != 2) hit = r % 3 == 1;
                    residency[i] = hit ? i % slots : -1;
                }
                upload(x, input);
                upload(res, residency);
                k::quantize_q8_1_rows(x, n, N, xq, s);
                launch(ref, false);
                if (stress) ck(cudaGraphLaunch(exec, s), "mlp replay");
                else launch(fused, true);
                ck(cudaStreamSynchronize(s), "mlp sync");
                ++cases;
                auto compare = [&](const char* name, const void* a, const void* b, size_t bytes) {
                    std::vector<uint8_t> left(bytes), right(bytes);
                    ck(cudaMemcpy(left.data(), a, bytes, cudaMemcpyDeviceToHost), name);
                    ck(cudaMemcpy(right.data(), b, bytes, cudaMemcpyDeviceToHost), name);
                    if (std::memcmp(left.data(), right.data(), bytes)) {
                        std::fprintf(stderr, "mlp: %s differs (T=%d gu=%d down=%d mode=%d replay=%d)\n",
                                     name, n, gu, down, mode, r);
                        ++bad;
                    }
                };
                compare("logits", ref.logits, fused.logits, n * NE * 4);
                compare("shared scalar", ref.g, fused.g, n * 4);
                compare("ids", ref.p.ids, fused.p.ids, n * K * 4);
                compare("weights", ref.p.weights, fused.p.weights, n * K * 4);
                compare("plan", ref.p.plan, fused.p.plan, plan_words * 4);
                compare("shared gate", ref.sh.gate, fused.sh.gate, n * FF * 4);
                compare("shared up", ref.sh.up, fused.sh.up, n * FF * 4);
                compare("shared down", ref.sh.out, fused.sh.out, n * N * 4);
                compare("routed hidden", ref.scratch, fused.scratch, scratch_bytes);
                compare("routed down", ref.experts, fused.experts, cap * N * 4);
                uint32_t remaining;
                ck(cudaMemcpy(&remaining, counter, sizeof remaining, cudaMemcpyDeviceToHost), "counter");
                if (std::memcmp(ref.host_ids, fused.host_ids, cap * 4) ||
                    std::memcmp(ref.host_x, fused.host_x, max_t * N * 4) ||
                    std::memcmp(ref.ring, fused.ring, 4) || *fused.ring != unsigned(18 + r) || remaining != 0) {
                    std::fprintf(stderr, "mlp: doorbell or counter differs (T=%d gu=%d down=%d mode=%d replay=%d)\n",
                                 n, gu, down, mode, r);
                    ++bad;
                }
                if (bad) return bad;
            }
            if (stress) {
                ck(cudaGraphExecDestroy(exec), "mlp destroy executable");
                ck(cudaGraphDestroy(graph), "mlp destroy graph");
            }
        }
    }
    std::printf("mlp: %d bitwise cases, %d graph replays per window size\n", cases - first, repeats);
    for (auto& a : path) {
        for (void* p : std::initializer_list<void*>{a.logits, a.g, a.sh.gate, a.sh.up, a.sh.out, a.scratch, a.experts,
                                                    a.p.ids, a.p.weights, a.p.plan}) ck(cudaFree(p), "free outputs");
        for (void* p : std::initializer_list<void*>{a.host_x, a.host_ids, a.ring}) ck(cudaFreeHost(p), "free doorbell");
    }
    for (void* p : std::initializer_list<void*>{x, xq, bf, sw, blobs, slot_off, res, counter, hidden_q}) ck(cudaFree(p), "free inputs");
    ck(cudaStreamDestroy(s), "mlp destroy stream");
    return bad;
}
}  // namespace
#endif

int main(int argc, char** argv) {
#if defined(STRATA_USE_HIP) && defined(STRATA_Q4_OPT)
    if (argc == 2 && std::strcmp(argv[1], "--mlp") == 0) {
        int cases = 0;
        return mlp_cases(cases) == 0 ? 0 : 1;
    }
#endif
    if (argc != 1) { std::fprintf(stderr, "unsupported parity option: %s\n", argv[1]); return 2; }
    int cases = 0;
    const int bad = rhp_cases(cases) + rows_combine_cases(cases);
    std::printf("verify_fuse_parity: %d of %d cases identical\n", cases - bad, cases);
    return bad == 0 ? 0 : 1;
}
