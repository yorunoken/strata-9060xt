// Time the two production launches separately. All 256 experts have their own GGUF blocks.
#include "strata/kernels/gfx_arch.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/quant/types.hpp"

#include <hip/hip_ext.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace F = strata::prefill::fused;
constexpr int tokens = 16384, experts = 256, top = 8, rows = tokens * top;
constexpr int embd = 2048, ff = 512;
using strata::quant::Type;

void fail(const char* why) { std::fprintf(stderr, "%s\n", why); std::exit(1); }
void check(hipError_t rc, const char* what) {
    if (rc != hipSuccess) { std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(rc)); std::exit(1); }
}
struct Buffer {
    void* p{};
    explicit Buffer(size_t n) { check(hipMalloc(&p, n), "allocation"); }
    ~Buffer() { (void) hipFree(p); }
    Buffer(const Buffer&) = delete;
    template<class T> T* as() const { return static_cast<T*>(p); }
};
void upload(void* dst, const void* src, size_t n) { check(hipMemcpy(dst, src, n, hipMemcpyHostToDevice), "upload"); }
void env(const char* key, const char* val) {
#ifdef _WIN32
    if (_putenv_s(key, val)) fail(key);
#else
    if (setenv(key, val, 1)) fail(key);
#endif
}

struct Inputs {
    Buffer scratch{F::group_bytes(rows, experts)}, src{rows * sizeof(int)}, xa{F::act_bytes(tokens, embd)};
    hipStream_t stream{};
    Inputs() {
        check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "stream");
        std::mt19937 rng(1200);
        std::array<int, experts> counts{};
        std::array<double, experts> weights{};
        for (int e = 0; e < experts; ++e) weights[e] = 1 + (e * 71 % 256) / 32.;
        std::discrete_distribution<int> pick(weights.begin(), weights.end());
        std::vector<int> ids(rows);
        for (int t = 0; t < tokens; ++t) {
            auto first = ids.begin() + t * top;
            for (int k = 0; k < top; ++k) {
                int e;
                do { e = pick(rng); } while (std::find(first, first + k, e) != first + k);
                first[k] = e;
                ++counts[e];
            }
        }
        int tiles = 0, pairs = 0;
        for (int count : counts) {
            tiles += (count + 63) / 64;
            pairs += (count + 127) / 128;
        }
        std::printf("%d tokens, %d unique routes/token, %d experts, rows/expert %d..%d, %d tiles of 64, %d tiles of 128\n",
                    tokens, top, experts, *std::min_element(counts.begin(), counts.end()),
                    *std::max_element(counts.begin(), counts.end()), tiles, pairs);
        Buffer route(rows * sizeof(int)), slot(rows * sizeof(int));
        upload(route.p, ids.data(), ids.size() * sizeof(int));
        F::group(route.as<int>(), rows, top, experts, scratch.p, slot.as<int>(), src.as<int>(), stream);
        std::vector<float> x(size_t(tokens) * embd);
        for (auto& v : x) v = (int(rng() % 65536) - 32768) / 32768.f;
        Buffer fp(x.size() * sizeof(float));
        upload(fp.p, x.data(), x.size() * sizeof(float));
        F::quantize_act_native(fp.as<float>(), tokens, embd, xa.p, stream);
        check(hipStreamSynchronize(stream), "prepare inputs");
    }
    ~Inputs() { (void) hipStreamDestroy(stream); }
};

struct Outputs {
    Buffer h{F::act_bytes(rows, ff)}, d{size_t(rows) * embd * sizeof(float)};
};

// The graph owns the parameter storage returned by hipGraphKernelNodeGetParams.
struct Launches {
    hipGraph_t graph{};
    hipFunction_t fn[4]{};
    hipKernelNodeParams param[4]{};
    hipEvent_t begin{}, end{};
    void capture(hipStream_t st, bool v2) {
        check(hipStreamEndCapture(st, &graph), "end capture");
        size_t count = 0;
        check(hipGraphGetNodes(graph, nullptr, &count), "node count");
        if (count != 4) fail("expected two batches of gate/up and down");
        hipGraphNode_t node{};
        count = 1;
        check(hipGraphGetRootNodes(graph, &node, &count), "root");
        for (int i = 0; i < 4; ++i) {
            if (count != 1) fail("expected a linear kernel chain");
            check(hipGraphKernelNodeGetParams(node, &param[i]), "kernel arguments");
            if (hipGetFuncBySymbol(&fn[i], param[i].func) != hipSuccess) {
                (void) hipGetLastError();
                fn[i] = reinterpret_cast<hipFunction_t>(param[i].func);
            }
            const char* name = hipKernelNameRef(fn[i]);
            if (!name || !std::strstr(name, v2 ? "native_w11_v2_kernel" : "native_w11_kernel"))
                fail("captured a different kernel than requested");
            if (i < 3) {
                hipGraphNode_t next{};
                count = 1;
                check(hipGraphNodeGetDependentNodes(node, &next, &count), "next node");
                node = next;
            }
        }
        check(hipEventCreate(&begin), "start event");
        check(hipEventCreate(&end), "end event");
    }
    std::array<double, 2> run(hipStream_t st) const {
        std::array<double, 2> times{};
        for (int i = 0; i < 4; ++i) {
            const auto& p = param[i];
            check(hipExtModuleLaunchKernel(fn[i], p.gridDim.x * p.blockDim.x, p.gridDim.y * p.blockDim.y,
                                           p.gridDim.z * p.blockDim.z, p.blockDim.x, p.blockDim.y, p.blockDim.z,
                                           p.sharedMemBytes, st, p.kernelParams, p.extra, begin, end, 0), "launch");
            check(hipEventSynchronize(end), "kernel completion");
            float ms;
            check(hipEventElapsedTime(&ms, begin, end), "kernel time");
            times[i % 2] += ms;
        }
        return times;
    }
    ~Launches() {
        if (graph) (void) hipGraphDestroy(graph);
        if (begin) (void) hipEventDestroy(begin);
        if (end) (void) hipEventDestroy(end);
    }
};

struct HBlock { int8_t q[64]; float scale[2], sum[2]; };
static_assert(sizeof(HBlock) == 80);
bool compare(const Outputs& a, const Outputs& b) {
    size_t bad_h = 0, bad_d = 0, nonfinite = 0;
    double max_h = 0, max_d = 0;
    constexpr int batch = 128;
    std::vector<HBlock> ha(batch * ff / 64), hb(ha.size());
    std::vector<float> da(batch * embd), db(da.size());
    auto read = [](auto& v, auto ptr) {
        check(hipMemcpy(v.data(), ptr, v.size() * sizeof(v[0]), hipMemcpyDeviceToHost), "compare outputs");
    };
    for (int r = 0; r < rows; r += batch) {
        read(ha, a.h.as<HBlock>() + r * (ff / 64)); read(hb, b.h.as<HBlock>() + r * (ff / 64));
        for (size_t j = 0; j < ha.size(); ++j) {
            auto pa = reinterpret_cast<const uint8_t*>(&ha[j]), pb = reinterpret_cast<const uint8_t*>(&hb[j]);
            for (size_t i = 0; i < sizeof(HBlock); ++i) bad_h += pa[i] != pb[i];
            for (int k = 0; k < 64; ++k) {
                const double diff = double(ha[j].scale[k / 32]) * ha[j].q[k] - double(hb[j].scale[k / 32]) * hb[j].q[k];
                if (!std::isfinite(diff)) ++nonfinite;
                else max_h = std::max(max_h, std::abs(diff));
            }
        }
        read(da, a.d.as<float>() + size_t(r) * embd); read(db, b.d.as<float>() + size_t(r) * embd);
        for (size_t j = 0; j < da.size(); ++j) {
            bad_d += std::memcmp(&da[j], &db[j], sizeof(float)) != 0;
            const double diff = double(da[j]) - db[j];
            if (!std::isfinite(diff)) ++nonfinite;
            else max_d = std::max(max_d, std::abs(diff));
        }
    }
    std::printf("parity H differing_bytes=%zu max_abs_dequant=%g down differing_floats=%zu max_abs=%g nonfinite=%zu\n",
                bad_h, max_h, bad_d, max_d, nonfinite);
    return bad_h == 0 && bad_d == 0 && nonfinite == 0;
}

bool bench(Type type, Inputs& in, bool profile) {
    int id = int(type);
    F::NativeGeom g{id, id, strata::quant::row_bytes(id, embd), strata::quant::row_bytes(id, ff)};
    g.up_off = ff * g.gu_row;
    g.down_off = 2 * g.up_off;
    const size_t bytes = g.down_off + embd * g.d_row;
    Buffer weights(experts * bytes);
    std::vector<uint8_t> blob(bytes);
    std::mt19937 rng(777 + id);
    const auto& info = *strata::quant::type_info(type);
    for (int e = 0; e < experts; ++e) {
        for (size_t j = 0; j < bytes; j += sizeof(uint32_t)) {
            const uint32_t word = rng();
            std::memcpy(&blob[j], &word, sizeof(word));
        }
        for (size_t j = 0; j < bytes; j += info.bytes) {
            // Small finite binary16 scales, all signs and all codebook indices remain possible.
            const uint16_t scale = 0x1000 + (rng() & 0x7ff);
            std::memcpy(&blob[j], &scale, sizeof(scale));
        }
        upload(weights.as<uint8_t>() + e * bytes, blob.data(), bytes);
    }
    Outputs out[2];
    Launches launch[2];
    auto submit = [&](int v) {
        for (int e = 0; e < experts; e += F::kMaxBatch) {
            F::Batch b;
            b.e0 = e; b.e1 = e + F::kMaxBatch;
            for (int j = 0; j < F::kMaxBatch; ++j) b.blob[j] = weights.as<uint8_t>() + (e + j) * bytes;
            F::experts_native(b, g, experts, rows, in.scratch.p, in.xa.p, in.src.as<int>(), out[v].h.p,
                              out[v].d.as<float>(), in.stream);
        }
    };
    if (!F::native_supported(id, id)) fail("format pair unavailable");
    if (profile) {
        submit(0);
        check(hipStreamSynchronize(in.stream), "profile run");
        return true;
    }
    for (int v = 0; v < 2; ++v) {
        env("STRATA_PF_W11_V2", v ? "1" : "0");
        check(hipMemsetAsync(out[v].h.p, v ? 0x55 : 0xaa, F::act_bytes(rows, ff), in.stream), "poison H");
        check(hipMemsetAsync(out[v].d.p, v ? 0x55 : 0xaa, size_t(rows) * embd * sizeof(float), in.stream), "poison down");
        check(hipStreamSynchronize(in.stream), "finish fills");
        check(hipStreamBeginCapture(in.stream, hipStreamCaptureModeThreadLocal), "begin capture");
        submit(v);
        launch[v].capture(in.stream, v == 1);
    }
    std::vector<double> ms[2][2];
    for (int rep = 0; rep <= 8; ++rep) {
        for (int turn = 0; turn < 2; ++turn) {
            const int v = (rep + turn) % 2;
            const auto t = launch[v].run(in.stream);
            if (rep) for (int k = 0; k < 2; ++k) ms[v][k].push_back(t[k]);
        }
    }
    for (int k = 0; k < 2; ++k) {
        for (int v = 0; v < 2; ++v) {
            auto& samples = ms[v][k];
            std::sort(samples.begin(), samples.end());
            const double median = (samples[3] + samples[4]) / 2.;
            const double ops = 2. * rows * embd * ff * (k ? 1 : 2);
            std::printf("%s(%d) %s v%d %.4f ms %.2f TOPS [%.3f..%.3f ms]\n", info.name, id, k ? "down" : "gate/up",
                        v + 1, median, ops / (1.e9 * median), samples.front(), samples.back());
        }
    }
    return compare(out[0], out[1]);
}
} // namespace

int main(int argc, char** argv) {
    const bool profile = argc > 1 && std::strcmp(argv[1], "--profile") == 0;
    if (argc > 1 && !profile && std::strcmp(argv[1], "--type") != 0) fail("usage: w11_bench [--type ID | --profile [ID]]");
    if (argc > 3 || (argc == 2 && !profile)) fail("bad arguments");
    const int only = argc == 3 ? std::atoi(argv[2]) : -1;
    hipDeviceProp_t p{};
    check(hipGetDeviceProperties(&p, 0), "device");
    if (!strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1200") || F::kMoeEmbd != embd || F::kMoeFF != ff)
        fail("requires gfx1200 and q4_lite geometry");
    env("STRATA_PF_FUSED_IQD", "1");
    Inputs in;
    bool ok = true, ran = false;
    for (auto t : {Type::IQ3_S, Type::IQ2_S, Type::IQ3_XXS, Type::IQ2_XS, Type::IQ2_XXS}) {
        if (only != -1 && int(t) != only) continue;
        ok &= bench(t, in, profile);
        ran = true;
    }
    return ok && ran ? 0 : 1;
}
