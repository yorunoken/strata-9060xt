// rx9060: launches of the flat-in-columns projection kernels (mmvq_flat.cuh), STRATA_MMVQ_FLAT=1, gfx12 only.
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
#include "mmvq_flat.cuh"
#endif

namespace strata::kernels {

bool mmvq_flat_on() {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MMVQ_FLAT");
        if (v == nullptr || v[0] != '1') return false;
        cudaDeviceProp p; int dev = 0;
        return cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess && gfx_arch_is_gfx12(p.gcnArchName);
    }();
    return on;
#else
    return false;
#endif
}

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
namespace {
struct Args { const uint8_t *w, *x; float* y; int n_in, n_out; const uint8_t* w2; float* y2; int n2; cudaStream_t s; };

template <class F, int NC>
void go(const Args& a) {
    // rows a wave, flatbench (RX 9060 XT, cold weights): 6 rows are the best or within 1 us of it up to 3 columns, 4 above
    constexpr int R = NC == 1 ? 8 : NC <= 3 ? 6 : 4;
    const unsigned waves = unsigned((a.n_out + a.n2 + R - 1) / R);
    // one wave more (it returns at once): grids of exactly 1,024 or 2,048 waves stall on gfx1200 (STRATA_WAVE_PAD)
    flat::mmvq_flat_kernel<F, NC, R><<<waves + 1, 32, 0, a.s>>>(a.w, a.x, a.y, a.n_in, a.n_out, a.w2, a.y2, a.n2);
}
template <class F>
bool fmt(const Args& a, int ncols) {
    if (!flat::flat_ok<F>(a.n_in)) return false;
    switch (ncols) {
    case 1: go<F, 1>(a); return true;
    case 2: go<F, 2>(a); return true;
    case 3: go<F, 3>(a); return true;
    case 4: go<F, 4>(a); return true;
    case 5: go<F, 5>(a); return true;
    case 6: go<F, 6>(a); return true;
    case 7: go<F, 7>(a); return true;
    case 8: go<F, 8>(a); return true;
    }
    return false;
}
}  // namespace
#endif

bool mmvq_flat2(int type, const void* w, float* y, int n_out, const void* w2, float* y2, int n2, const void* x, int n_in, int ncols,
                void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (!mmvq_flat_on() || ncols < 1 || ncols > 8 || n_in <= 0 || n_out <= 0 || n2 < 0) return false;
    const Args a{(const uint8_t*) w, (const uint8_t*) x, y, n_in, n_out, (const uint8_t*) w2, y2, n2, (cudaStream_t) stream};
    bool ok = false;
    switch (type) {
    case 8: ok = fmt<flat::Q80>(a, ncols); break;
    case 12: ok = fmt<flat::Q45K<false>>(a, ncols); break;
    case 13: ok = fmt<flat::Q45K<true>>(a, ncols); break;
    case 14: ok = fmt<flat::Q6K>(a, ncols); break;
    case 23: ok = fmt<flat::IQ4XS>(a, ncols); break;
    }
    if (ok && cudaGetLastError() != cudaSuccess) throw std::runtime_error("mmvq_flat: launch failed");
    return ok;
#else
    (void) type; (void) w; (void) y; (void) n_out; (void) w2; (void) y2; (void) n2; (void) x; (void) n_in; (void) ncols; (void) stream;
    return false;
#endif
}

}  // namespace strata::kernels
