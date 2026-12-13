// gfx1200 q4_lite HC read. Keep the phase probes out of the engine binary.
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_ext.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = strata::kernels;
namespace {
constexpr int N = 2048, HC = 4, LR = 256, D = HC * N, TM = 8, chunks = 8, pr = LR + HC;
constexpr int matrix = D * LR / 32 * 34, inject = HC * D / 32 * 34, image = N / 32 * 36;
constexpr int weights = matrix * 2 + inject, words = D + 2 * HC + N + image / 4;
constexpr int partials = chunks * (pr + 1), copies = 8, rounds = 9;
using Args = std::array<K::FusedGrArgs, TM>;
bool hot = false;   // HC_HOT=1: every copy reads the same weights (warm in L2 / MALL), for the hot-cache ceiling

void check(hipError_t e, const char* what) {
    if (e != hipSuccess) { std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e)); std::exit(1); }
}
void fail(const char* what) { std::fprintf(stderr, "%s\n", what); std::exit(1); }
template<class T> T* alloc(size_t n) {
    T* p;
    check(hipMalloc(&p, n * sizeof(T)), "allocate");
    return p;
}

// PFS/Q32 halfword addresses. XOR the loaded fields and consume the checksum
// once per lane, so the sink does not put a wait after each weight fetch.
__device__ __forceinline__ uint32_t load_block(const uint8_t* b, int lane) {
    const auto* h = reinterpret_cast<const uint16_t*>(b);
    const int i = 1 + 2 * (lane & 7);
    return (uint32_t(h[i]) | uint32_t(h[i+1]) << 16) ^ uint32_t(h[0]);
}
template<int RPW>
__global__ __launch_bounds__(256) void down_load(const uint8_t* down, const uint8_t* inj) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const bool last = blockIdx.x == LR / (8 * RPW);
    const int row = last ? wave : (blockIdx.x * 8 + wave) * RPW;
    if (last && wave >= HC) return;
    uint32_t bits = 0;
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (last && r) break;
        const uint8_t* base = (last ? inj : down) + ((row + r) * (D / 32) + blockIdx.y * 32) * 34;
#pragma unroll
        for (int s = 0; s < 8; ++s) bits ^= load_block(base + (s * 4 + lane / 8) * 34, lane);
    }
    asm volatile("" :: "v"(bits));
}
__global__ __launch_bounds__(512) void up_load(const uint8_t* up) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    uint32_t bits = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = wave + j * 16, i = (r / 32) * N + blockIdx.x * 32 + r % 32;
#pragma unroll
        for (int s = 0; s < 2; ++s) bits ^= load_block(up + (i * 8 + 4 * s + lane / 8) * 34, lane);
    }
    asm volatile("" :: "v"(bits));
}
// Same 128 output rows per Q32 block, read as four contiguous 32-row slabs.
__global__ __launch_bounds__(512) void up_wide(const uint4* up) {
    uint4 bits{};
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const uint4* base = up + (c*N + blockIdx.x*32)*17;
        for (int i = threadIdx.x; i < 32*17; i += 512) {
            uint4 v = base[i];
            bits.x ^= v.x; bits.y ^= v.y; bits.z ^= v.z; bits.w ^= v.w;
        }
    }
    asm volatile("" :: "v"(bits.x), "v"(bits.y), "v"(bits.z), "v"(bits.w));
}
__global__ __launch_bounds__(512) void up_empty() {}

// Q32 up through SiLU, optionally followed by its dequantization and dot tree.
// Consume the intermediate values instead of timing an artificial output matrix.
template<int T, bool Dot>
__global__ __launch_bounds__(512) void up_prefix(const float* part, float eps, const uint8_t* up) {
    __shared__ float rs[T][HC];
    __shared__ __align__(16) float lo[T][LR];
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
    if (t < T * HC) {
        const int k = t / HC, c = t % HC;
        const float* ss = part + T * chunks * pr + k * chunks + c * 2;
        rs[k][c] = rsqrtf(((0.f + ss[0]) + ss[1]) / N + eps);
    }
    __syncthreads();
    for (int i = t; i < T * pr; i += 512) {
        const int k = i / pr, r = i % pr;
        if (r >= LR && blockIdx.x) continue;
        float sum = 0.f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const float* p = part + (k * chunks + 2 * c) * pr + r;
            sum = fmaf(rs[k][c], (0.f + p[0]) + p[pr], sum);
        }
        if (r < LR) {
            const float x = sum / HC, v = x / (1.f + __expf(-x));
            if constexpr (Dot) lo[k][r] = v;
            else asm volatile("" :: "v"(v));
        } else asm volatile("" :: "v"(sum));
    }
    if constexpr (Dot) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = wave + 16 * j, i = (r / 32) * N + blockIdx.x * 32 + r % 32;
            float acc[T] = {};
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const uint8_t* b = up + (i * 8 + 4*s + lane/8) * 34;
                const float scale = __half2float(*reinterpret_cast<const __half*>(b));
                const uint16_t* h = reinterpret_cast<const uint16_t*>(b + 2 + 4*(lane&7));
                const uint32_t q = uint32_t(h[0]) | uint32_t(h[1]) << 16;
#pragma unroll
                for (int k = 0; k < T; ++k)
#pragma unroll
                    for (int n = 0; n < 4; ++n)
                        acc[k] = fmaf(scale * float(int8_t(q >> (8*n))), lo[k][128*s + 4*lane + n], acc[k]);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                float a = acc[k];
#pragma unroll
                for (int o = 16; o; o /= 2) a += __shfl_xor(a,o);
                if (lane == k) asm volatile("" :: "v"(a));
            }
        }
    }
}

enum class Mode { stock, loads, fold, dot, wide, empty, candidate };
struct Graph {
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    std::array<hipKernelNodeParams, 2*copies> nodes{};
    std::array<hipFunction_t, 2*copies> fn{};
    ~Graph() {
        if (exec) (void)hipGraphExecDestroy(exec);
        if (graph) (void)hipGraphDestroy(graph);
    }
    void capture(Mode mode, const std::array<Args,copies>& args, int T, float* scratch, hipStream_t st) {
        check(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal), "begin capture");
        for (int i = 0; i < copies; ++i) {
            const auto& a = args[i][0];
            float* part = scratch + i * TM * partials;
            if (!K::fused_gr_read_multi(args[i].data(), T, part, st)) fail("no Q8_1 image");
            // Capture a probe node with its actual arguments. Substitute it in the
            // original two-node topology after capture, keeping the opposite weight stream.
            if (mode == Mode::loads) {
                if (T == 1) down_load<1><<<dim3(33,8),256,0,st>>>(a.q8_down,a.q8_inject);
                else down_load<4><<<dim3(9,8),256,0,st>>>(a.q8_down,a.q8_inject);
                up_load<<<N/32,512,0,st>>>(a.q8_up);
            }
            if (mode == Mode::wide) up_wide<<<N/32,512,0,st>>>(reinterpret_cast<const uint4*>(a.q8_up));
            if (mode == Mode::empty) up_empty<<<N/32,512,0,st>>>();
            if (mode == Mode::fold || mode == Mode::dot) {
#define PREFIX(n) case n: if (mode == Mode::fold) up_prefix<n,false><<<N/32,512,0,st>>>(part,a.eps,a.q8_up); \
                          else up_prefix<n,true><<<N/32,512,0,st>>>(part,a.eps,a.q8_up); break;
                switch (T) { PREFIX(1) PREFIX(2) PREFIX(3) PREFIX(4) default: fail("probe width"); }
#undef PREFIX
            }
        }
        check(hipStreamEndCapture(st,&graph), "end capture");
        hipGraphNode_t node{};
        size_t n = 1;
        check(hipGraphGetRootNodes(graph,&node,&n), "root");
        const int stride = mode == Mode::loads ? 4 : mode == Mode::stock || mode == Mode::candidate ? 2 : 3;
        for (int i = 0; i < copies; ++i) for (int j = 0; j < stride; ++j) {
            if (j == 0 || j == 1) {
                hipKernelNodeParams p{};
                check(hipGraphKernelNodeGetParams(node,&p), "get original");
                hipFunction_t f = resolve(p);
                const char* name = hipKernelNameRef(f);
                const char* expected = j == 0 ? "gr_down_q8" : "gr_up_q8";   // the fast / v13 downs, the q32 / v12 / v13 ups
                if (!name || !std::strstr(name,expected)) fail("unexpected production kernel");
            }
            const bool use = mode == Mode::loads ? j >= 2 : (j == 0 || j == stride-1);
            if (use) {
                const int idx = 2*i + (j == stride-1);
                check(hipGraphKernelNodeGetParams(node,&nodes[idx]), "get kernel");
                fn[idx] = resolve(nodes[idx]);
            }
            if (i+1 < copies || j+1 < stride) {
                hipGraphNode_t next{};
                n = 1;
                check(hipGraphNodeGetDependentNodes(node,&next,&n), "next node");
                if (n != 1) fail("expected linear graph");
                node = next;
            }
        }
        // Keep the original graph alive: HIP owns the captured kernel arguments.
        hipGraph_t selected;
        check(hipGraphCreate(&selected,0), "make timed graph");
        hipGraphNode_t prev{};
        for (const auto& p : nodes) {
            hipGraphNode_t next{};
            check(hipGraphAddKernelNode(&next,selected,prev ? &prev : nullptr,prev ? 1 : 0,&p), "append node");
            prev = next;
        }
        check(hipGraphInstantiateWithFlags(&exec,selected,0), "instantiate");
        check(hipGraphDestroy(selected), "destroy graph template");
    }
    static hipFunction_t resolve(const hipKernelNodeParams& p) {
        hipFunction_t f;
        if (hipGetFuncBySymbol(&f,p.func) == hipSuccess) return f;
        (void)hipGetLastError();
        return reinterpret_cast<hipFunction_t>(p.func);
    }
    void resources(const char* tag,int T) const {
        for (int j = 0; j < 2; ++j) {
            int vgpr, lds, blocks;
            check(hipFuncGetAttribute(&vgpr,HIP_FUNC_ATTRIBUTE_NUM_REGS,fn[j]), "VGPRs");
            check(hipFuncGetAttribute(&lds,HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,fn[j]), "LDS");
            check(hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,fn[j],nodes[j].blockDim.x,0), "occupancy");
            std::printf("RESOURCE %s T%d %s VGPR=%d LDS=%d blocks/WGP=%d threads/block=%u\n",tag,T,
                        j ? "up" : "down",vgpr,lds,blocks,nodes[j].blockDim.x);
        }
    }
};

struct Timers {
    hipEvent_t a[2*copies], b[2*copies];
    Timers() {
        for (int i = 0; i < 2*copies; ++i) {
            check(hipEventCreate(&a[i]),"start event"); check(hipEventCreate(&b[i]),"end event");
        }
    }
    ~Timers() { for (int i = 0; i < 2*copies; ++i) { (void)hipEventDestroy(a[i]); (void)hipEventDestroy(b[i]); } }
    std::array<float,3> measure(const Graph& g,hipStream_t st) {
        constexpr int replays = 64;
        for (int w = 0; w < 16; ++w) check(hipGraphLaunch(g.exec,st),"warmup");
        check(hipEventRecord(a[0],st),"graph begin");
        for (int r = 0; r < replays; ++r) check(hipGraphLaunch(g.exec,st),"replay");
        check(hipEventRecord(b[0],st),"graph end"); check(hipEventSynchronize(b[0]),"sync");
        std::array<float,3> us{};
        check(hipEventElapsedTime(&us[2],a[0],b[0]),"graph time");
        us[2] *= 1000.f / (copies * replays);
        for (int i = 0; i < 2*copies; ++i) {
            const auto& p = g.nodes[i]; const auto d = p.blockDim, n = p.gridDim;
            check(hipExtModuleLaunchKernel(g.fn[i],n.x*d.x,n.y*d.y,n.z*d.z,d.x,d.y,d.z,p.sharedMemBytes,st,
                                           p.kernelParams,p.extra,a[i],b[i],0), "timed kernel");
        }
        check(hipStreamSynchronize(st),"wait for timed kernels");
        for (int i = 0; i < 2*copies; ++i) {
            float ms;
            check(hipEventElapsedTime(&ms,a[i],b[i]),"kernel time");
            us[i%2] += ms * (1000.f/copies);
        }
        return us;
    }
};

struct Data {
    uint8_t* w = alloc<uint8_t>(copies*weights);
    float* input = alloc<float>(copies*(D+TM*(N+HC)));
    float* out = alloc<float>(copies*TM*words);
    float* scratch = alloc<float>(copies*TM*partials);
    float* lo = alloc<float>(TM*LR);
    std::vector<float> initial = std::vector<float>(copies*TM*D);
    ~Data() { for (void* p : std::initializer_list<void*>{w,input,out,scratch,lo}) (void)hipFree(p); }
    void fill(unsigned seed) {
        std::mt19937 rng(seed);
        std::vector<uint8_t> packed(weights);
        for (int i = 0; i < copies; ++i) {
            for (int b = 0; b < weights; b += 34) {
                const uint16_t scale = 0x0c00 + rng()%0x1000;
                std::memcpy(&packed[b],&scale,2);
                for (int j=2;j<34;++j) packed[b+j]=uint8_t(rng());
            }
            check(hipMemcpy(w+i*weights,packed.data(),weights,hipMemcpyHostToDevice),"upload weights");
        }
        std::vector<float> in(copies*(D+TM*(N+HC)));
        std::uniform_real_distribution<float> dist(-1.f,1.f);
        for (float& x : in) x=dist(rng);
        for (float& x : initial) x=dist(rng);
        check(hipMemcpy(input,in.data(),in.size()*4,hipMemcpyHostToDevice),"upload input");
    }
    void reset(int T, int sentinel, hipStream_t st) {
        check(hipMemsetAsync(out,sentinel,copies*T*words*4,st),"reset outputs");
        check(hipMemsetAsync(scratch,sentinel,copies*TM*partials*4,st),"reset partials");
        for (int i=0;i<copies;++i)
            check(hipMemcpyAsync(out+i*T*words,initial.data()+i*TM*D,T*D*4,hipMemcpyHostToDevice,st),"reset R");
    }
    std::array<Args,copies> args(int T,bool apply) {
        std::array<Args,copies> sets{};
        for (int i=0;i<copies;++i) for (int k=0;k<T;++k) {
            auto& a=sets[i][k];
            float* base=out+i*T*words;
            a.R=a.R_out=base+k*D; a.rs=base+T*D+k*HC; a.inject_out=a.rs+T*HC;
            a.mixed=base+T*(D+2*HC)+k*N;
            a.q8_mixed=reinterpret_cast<uint8_t*>(base+T*(D+2*HC+N))+k*image;
            a.apply=apply; a.w_norm=input+i*(D+TM*(N+HC)); a.bo_prev=a.w_norm+D+k*N;
            a.inj_prev=a.w_norm+D+TM*N+k*HC; a.lo=lo+k*LR;
            a.q8_down=w+(hot ? 0 : i)*weights; a.q8_up=a.q8_down+matrix; a.q8_inject=a.q8_up+matrix;
            a.w_inject=reinterpret_cast<const uint16_t*>(a.q8_inject);
        }
        return sets;
    }
};
void profile(Data& d,hipStream_t st,Timers& timers,bool trace) {
    const char* name[]={"stock","loads","fold","dot","wide","empty"};
    for (int T=1;T<=4;++T) {
        Graph g[6];
        const auto args=d.args(T,true);
        for (int i=0;i<6;++i) {
            g[i].capture(static_cast<Mode>(i),args,T,d.scratch,st);
            g[i].resources(name[i],T);
        }
        if (trace) {
            for (int i=0;i<6;++i) {
                d.reset(T,0,st);
                for (int r=0;r<12;++r) check(hipGraphLaunch(g[i].exec,st),"trace replay");
                check(hipStreamSynchronize(st),"trace sync");
            }
            continue;
        }
        {   // ~0.3 s of replays first: the memory clock idles at 772 MHz and a short run times its ramp, not the kernels
            const auto t0 = std::chrono::steady_clock::now();
            while (std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(300)) {
                for (int r=0;r<32;++r) check(hipGraphLaunch(g[0].exec,st),"clock warmup");
                check(hipStreamSynchronize(st),"clock warmup sync");
            }
        }
        float samples[6][3][rounds];
        for (int r=0;r<rounds;++r) for (int j=0;j<6;++j) {
            const int i=(j+r)%6;
            d.reset(T,0,st);
            const auto us=timers.measure(g[i],st);
            for (int k=0;k<3;++k) samples[i][k][r]=us[k];
        }
        for (int i=0;i<6;++i) {
            for (auto& v:samples[i]) std::sort(v,v+rounds);
            std::printf("PHASE T%d %-6s down %.3f up %.3f pair %.3f\n",T,name[i],
                        samples[i][0][rounds/2],samples[i][1][rounds/2],samples[i][2][rounds/2]);
        }
    }
}
// --dump FILE: one replay of the stock graph a T (1-4) on the fixed inputs, all output words written to FILE, for a byte
// compare across switches (STRATA_WAVE_PAD).
void dump(Data& d, hipStream_t st, const char* path) {
    FILE* f = std::fopen(path, "wb");
    if (!f) fail("open dump file");
    std::vector<float> host(copies*TM*words + copies*TM*partials);
    for (int T=1;T<=4;++T) {
        Graph g;
        g.capture(Mode::stock, d.args(T,true), T, d.scratch, st);
        d.reset(T,0,st);
        check(hipGraphLaunch(g.exec,st),"dump replay"); check(hipStreamSynchronize(st),"dump sync");
        check(hipMemcpy(host.data(),d.out,copies*T*words*4,hipMemcpyDeviceToHost),"dump copy");
        std::fwrite(host.data(),4,copies*T*words,f);
    }
    std::fclose(f);
}
} // namespace
int main(int argc, char** argv) {
    int dev;
    hipDeviceProp_t p{};
    check(hipGetDevice(&dev),"get device"); check(hipGetDeviceProperties(&p,dev),"device properties");
    if (!K::gfx_arch_is(p.gcnArchName,"gfx1200") || !K::fused_gr_supported(N,HC,LR)) fail("requires gfx1200 q4_lite");
    setenv("STRATA_TSUM","1",1); setenv("STRATA_GR_Q8_PFS","1",1); setenv("STRATA_GR_Q32_G","2",1);
    setenv("STRATA_QFUSE_HC_LOCAL","1",1); unsetenv("STRATA_GR_DOWN_RPW");
    K::fused_gr_check();   // STRATA_GR_V12=1 from the caller: its start-up check (else the q32 up)
    std::printf("%s %s, %d WGPs, HIP max threads/WGP %d, %d weight pairs\n",
                p.name,p.gcnArchName,p.multiProcessorCount,p.maxThreadsPerMultiProcessor,copies);
    hipStream_t st;
    check(hipStreamCreateWithFlags(&st,hipStreamNonBlocking),"stream");
    hot = std::getenv("HC_HOT") != nullptr;
    std::printf("weights %s\n", hot ? "hot (one copy)" : "cold (8 copies rotated)");
    Data d;
    d.fill(1200);
    Timers timers;
    if (argc > 2 && std::strcmp(argv[1],"--dump")==0) dump(d,st,argv[2]);
    else profile(d,st,timers,argc > 1 && std::strcmp(argv[1],"--trace")==0);
    check(hipStreamDestroy(st),"destroy stream");
}
