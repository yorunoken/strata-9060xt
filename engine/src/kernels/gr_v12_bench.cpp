// Cold Q8_0 HC reads on gfx1200. Capture the normal dispatch before and after its per-device bitwise check.
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_ext.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;
namespace {
constexpr int N = 2048, HC = 4, LR = 256, D = HC * N, TM = 5, copies = 8;
constexpr int matrix = D * LR / 32 * 34, inject = HC * D / 32 * 34, image = N / 32 * 36;
constexpr int words = D + 2 * HC + N + image / 4;   // per token: R, rs, injection, mixed, Q8_1

void fail(const char* msg) { std::fprintf(stderr, "%s\n", msg); std::exit(1); }
void check(hipError_t e, const char* what) {
    if (e != hipSuccess) { std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e)); std::exit(1); }
}
template<class T> T* alloc(size_t n) {
    T* p = nullptr;
    check(hipMalloc((void**) &p, n * sizeof(T)), "allocate");
    return p;
}
void upload(void* dst, const void* src, size_t bytes) {
    check(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice), "upload");
}

struct ReadGraph {
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    hipKernelNodeParams nodes[copies * 2]{};
    hipFunction_t functions[copies * 2]{};
    ~ReadGraph() {
        if (exec) (void) hipGraphExecDestroy(exec);
        if (graph) (void) hipGraphDestroy(graph);
    }
    void capture(K::FusedGrArgs sets[copies][TM], int T, bool candidate, float* scratch, hipStream_t st) {
        check(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal), "begin capture");
        for (int i = 0; i < copies; ++i)
            if (!K::fused_gr_read_multi(sets[i], T, scratch, st)) fail("read did not produce Q8_1");
        check(hipStreamEndCapture(st, &graph), "end capture");
        check(hipGraphInstantiateWithFlags(&exec, graph, 0), "instantiate");
        size_t count = 0;
        check(hipGraphGetNodes(graph, nullptr, &count), "node count");
        if (count != copies * 2) fail("expected two kernels per read");
        hipGraphNode_t node{};
        count = 1;
        check(hipGraphGetRootNodes(graph, &node, &count), "root");
        if (count != 1) fail("expected one capture stream");
        for (int j = 0; j < copies * 2; ++j) {
            auto& p = nodes[j];
            check(hipGraphKernelNodeGetParams(node, &p), "kernel arguments");
            // HIP graphs can return the host stub or the resolved module function.
            if (hipGetFuncBySymbol(&functions[j], p.func) != hipSuccess) {
                (void) hipGetLastError();
                functions[j] = reinterpret_cast<hipFunction_t>(p.func);
            }
            const char* name = hipKernelNameRef(functions[j]);
            const char* expected = j % 2 == 0 ? "gr_down_q8_fast_kernel" :
                                   (candidate ? "gr_up_q8_v12_kernel" : "gr_up_q8_q32_kernel");
            if (!name || !std::strstr(name, expected)) {
                std::fprintf(stderr, "expected %s, captured %s\n", expected, name ? name : "(unknown)");
                std::exit(1);
            }
            if (j + 1 < copies * 2) {
                hipGraphNode_t next{};
                count = 1;
                check(hipGraphNodeGetDependentNodes(node, &next, &count), "next kernel");
                if (count != 1) fail("expected a linear down/up chain");
                node = next;
            }
        }
    }
};

// Use launch-associated start/stop events for the individual kernels. Time the intact graph separately.
struct Timers {
    hipEvent_t start[copies * 2], stop[copies * 2], begin, end;
    Timers() {
        for (int j = 0; j < copies * 2; ++j) {
            check(hipEventCreate(&start[j]), "start event");
            check(hipEventCreate(&stop[j]), "stop event");
        }
        check(hipEventCreate(&begin), "graph start"); check(hipEventCreate(&end), "graph stop");
    }
    ~Timers() {
        for (int j = 0; j < copies * 2; ++j) {
            (void) hipEventDestroy(start[j]); (void) hipEventDestroy(stop[j]);
        }
        (void) hipEventDestroy(begin); (void) hipEventDestroy(end);
    }
    std::array<float, 3> measure(const ReadGraph& g, hipStream_t st) {
        constexpr int replays = 16;
        check(hipGraphLaunch(g.exec, st), "warm up");
        check(hipEventRecord(begin, st), "record graph start");
        for (int r = 0; r < replays; ++r) check(hipGraphLaunch(g.exec, st), "graph replay");
        check(hipEventRecord(end, st), "record graph end");
        check(hipEventSynchronize(end), "wait for graph");
        std::array<float, 3> us{};
        check(hipEventElapsedTime(&us[2], begin, end), "graph time");
        us[2] *= 1000.f / (copies * replays);
        for (int j = 0; j < copies * 2; ++j) {
            const auto& p = g.nodes[j];
            if (!p.kernelParams && !p.extra) fail("HIP returned no captured kernel parameters");
            check(hipExtModuleLaunchKernel(g.functions[j], p.gridDim.x * p.blockDim.x, p.gridDim.y * p.blockDim.y,
                                          p.gridDim.z * p.blockDim.z, p.blockDim.x, p.blockDim.y, p.blockDim.z,
                                          p.sharedMemBytes, st, p.kernelParams, p.extra, start[j], stop[j], 0),
                  "timed kernel");
        }
        check(hipStreamSynchronize(st), "wait for timed kernels");
        for (int j = 0; j < copies * 2; ++j) {
            float ms;
            check(hipEventElapsedTime(&ms, start[j], stop[j]), "kernel time");
            us[j % 2] += ms * (1000.f / copies);
        }
        return us;
    }
};

void set_env(const char* key, const char* value) {
#ifdef _WIN32
    if (_putenv_s(key, value)) fail("setting benchmark environment");
#else
    if (setenv(key, value, 1)) fail("setting benchmark environment");
#endif
}
} // namespace

int main() {
    int dev;
    hipDeviceProp_t prop{};
    check(hipGetDevice(&dev), "get device");
    check(hipGetDeviceProperties(&prop, dev), "get architecture");
    if (!K::gfx_arch_is(prop.gcnArchName, "gfx1200") || !K::fused_gr_supported(N, HC, LR))
        fail("requires gfx1200 and the q4_lite shape");
    set_env("STRATA_GR_V12", "1");
    set_env("STRATA_TSUM", "1"); set_env("STRATA_GR_Q8_PFS", "1");
    set_env("STRATA_GR_Q32_G", "2"); set_env("STRATA_QFUSE_HC_LOCAL", "1");
    std::printf("%s, eight rotating Q8_0 down/up pairs (34 MiB), STRATA_GR_DOWN_RPW=%s\n", prop.name,
                std::getenv("STRATA_GR_DOWN_RPW") ? std::getenv("STRATA_GR_DOWN_RPW") : "default");
    hipStream_t st;
    check(hipStreamCreateWithFlags(&st, hipStreamNonBlocking), "stream");
    std::mt19937 rng(1200);
    const int weight_bytes = matrix * 2 + inject;
    uint8_t* weights = alloc<uint8_t>(copies * weight_bytes);
    std::vector<uint8_t> packed(weight_bytes);
    for (int i = 0; i < copies; ++i) {
        for (int b = 0; b < weight_bytes; b += 34) {
            const uint16_t scale = 0x0c00 + rng() % 0x1000;
            std::memcpy(packed.data() + b, &scale, 2);
            for (int j = 2; j < 34; ++j) packed[b + j] = (uint8_t) rng();
        }
        upload(weights + i * weight_bytes, packed.data(), weight_bytes);
    }
    std::vector<float> in(copies * (D + TM * (N + HC))), initial(TM * D);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (float& x : in) x = dist(rng);
    for (float& x : initial) x = dist(rng);
    float* input = alloc<float>(in.size()); upload(input, in.data(), in.size() * 4);
    float* result = alloc<float>(copies * TM * words);
    float* scratch = alloc<float>(TM * D);
    float* lo = alloc<float>(TM * LR);
    auto reset = [&](int T, int v) {
        check(hipMemsetAsync(result, v ? 0xaa : 0x55, copies * T * words * 4, st), "reset outputs");
        for (int i = 0; i < copies; ++i)
            check(hipMemcpyAsync(result + i * T * words, initial.data(), T * D * 4, hipMemcpyHostToDevice, st), "reset R");
    };

    ReadGraph graphs[2][TM][2];
    for (int v = 0; v < 2; ++v) {
        if (v) K::fused_gr_check();  // before this, dispatch must use the original up
        for (int T = 1; T <= TM; ++T) for (int apply = 0; apply < 2; ++apply) {
            K::FusedGrArgs sets[copies][TM];
            for (int i = 0; i < copies; ++i) for (int k = 0; k < T; ++k) {
                auto& a = sets[i][k];
                float* out = result + i * T * words;
                const float* norm = input + i * (D + TM * (N + HC));
                a.R = a.R_out = out + k * D;
                a.rs = out + T * D + k * HC;
                a.inject_out = a.rs + T * HC;
                a.mixed = out + T * (D + 2 * HC) + k * N;
                a.q8_mixed = (uint8_t*) (out + T * (D + 2 * HC + N)) + k * image;
                a.apply = apply; a.w_norm = norm; a.bo_prev = norm + D + k * N;
                a.inj_prev = norm + D + TM * N + k * HC; a.lo = lo + k * LR;
                a.q8_down = weights + i * weight_bytes;
                a.q8_up = a.q8_down + matrix; a.q8_inject = a.q8_up + matrix;
                a.w_inject = (const uint16_t*) a.q8_inject;   // presence flag for up; down reads q8_inject
            }
            graphs[v][T - 1][apply].capture(sets, T, v != 0, scratch, st);
        }
    }
    Timers timers;
    std::puts(" T   down us old/new     up us old/new     graph us/read old/new    speedup");
    for (int T = 1; T <= TM; ++T) {
        for (int apply = 0; apply < 2; ++apply) {
            std::vector<uint8_t> ref, out(copies * T * words * 4);
            for (int v = 0; v < 2; ++v) {
                reset(T, v);
                check(hipGraphLaunch(graphs[v][T - 1][apply].exec, st), "parity replay");
                check(hipMemcpyAsync(out.data(), result, out.size(), hipMemcpyDeviceToHost, st), "read outputs");
                check(hipStreamSynchronize(st), "parity sync");
                if (!v) ref = out;
                else if (ref != out) {
                    const auto byte = std::mismatch(ref.begin(), ref.end(), out.begin()).first - ref.begin();
                    std::fprintf(stderr, "T=%d apply=%d output byte %td differs (%02x vs %02x)\n",
                                 T, apply, byte, ref[byte], out[byte]);
                    return 1;
                }
            }
        }
        float times[2][3][9];
        for (int round = 0; round < 9; ++round) for (int arm = 0; arm < 2; ++arm) {
            const int v = arm ^ (round & 1);
            reset(T, v);
            auto us = timers.measure(graphs[v][T - 1][1], st);
            for (int j = 0; j < 3; ++j) times[v][j][round] = us[j];
        }
        for (auto& arm : times) for (auto& samples : arm) std::sort(samples, samples + 9);
        std::printf("%2d   %6.2f/%6.2f     %6.2f/%6.2f      %6.2f/%6.2f          %.3fx   bitwise equal\n",
                    T, times[0][0][4], times[1][0][4], times[0][1][4], times[1][1][4],
                    times[0][2][4], times[1][2][4], times[0][2][4] / times[1][2][4]);
    }
    check(hipStreamDestroy(st), "destroy stream");
    for (void* p : std::initializer_list<void*>{weights, input, result, scratch, lo}) check(hipFree(p), "free");
}
