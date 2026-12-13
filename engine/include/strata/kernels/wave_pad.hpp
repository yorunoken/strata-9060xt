#pragma once
// STRATA_WAVE_PAD=1 (opt-in, HIP): some kernels are launched with one idle block more.  On gfx1200 (RX 9060 XT, 32 CUs) some
// grid shapes read memory far below the card's rate: a grid of exactly 1,024 waves read a cold 2.2 MB in 13.1 us, with one
// block more in 8.8 us (2026-12-10, rx9060/NOTES.md "Decode levers").  A padded kernel's extra block loads and writes nothing
// (or, in a grid-stride loop, only changes which warp takes which item), so every output is the same, bit for bit.
#include <cstdlib>

namespace strata::kernels {

inline bool wave_pad() {
#if defined(__HIPCC__)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_WAVE_PAD");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
#else
    return false;
#endif
}

// 1 when STRATA_WAVE_PAD=1 and `blocks` blocks of `threads` make exactly 1,024 or 2,048 waves: the shapes that stall
// (batch 113, 2 MiB cold: 13.1 / 17.4 us in 4-, 8-, 16- and 32-wave blocks alike; 3,072, 4,096 and 6,144 waves 7.1-7.8).
inline unsigned wave_pad_more(long long blocks, int threads) {
    const long long waves = blocks * ((threads + 31) / 32);
    return wave_pad() && (waves == 1024 || waves == 2048) ? 1u : 0u;
}

}  // namespace strata::kernels
