// plelat TABLE.gguf: CPU and SSD only (STRATA_IO_THREADS sets the read threads)
// decode's reads: T tokens = 16 T random rows at a time; p50 / p90 of 400 gathers with a pause between them. Then a chunk twice: the second is all row-cache hits (hash, copy, decode).
#include "strata/kernels/ngram.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
using namespace strata::kernels; using C = std::chrono::steady_clock;
static double ms(C::time_point a) { return std::chrono::duration<double, std::milli>(C::now() - a).count(); }
int main(int, char** argv) {
    PleTable t; std::string e; PleIoOptions o;
    if (!t.open(argv[1], e, o)) { std::puts(e.c_str()); return 1; }
    std::mt19937_64 rng(std::random_device{}());
    for (int T : {1, 2, 3, 8}) {
        std::vector<double> v; std::vector<uint32_t> r(T * 16); std::vector<float> out(T * 2560);
        for (int i = 0; i < 400; ++i) {
            for (auto& x : r) x = (uint32_t) (rng() % t.rows());
            std::this_thread::sleep_for(std::chrono::milliseconds(3));
            const auto a = C::now(); if (!t.gather_batch(r.data(), T, out.data(), e)) return 1; v.push_back(ms(a));
        }
        std::sort(v.begin(), v.end()); std::printf("  T=%d p50 %.3f p90 %.3f ms", T, v[200], v[360]);
    }
    const int n = 8192; std::vector<uint32_t> r(n * 16); std::vector<float> out(n * 2560); std::memset(out.data(), 1, out.size() * 4);
    for (auto& x : r) x = (uint32_t) (rng() % t.rows());
    for (int i = 0; i < 2; ++i) { const auto a = C::now(); t.gather_batch(r.data(), n, out.data(), e); std::printf("  %s %.1f ms", i ? "again" : "8192 tok", ms(a)); }
    std::puts("");
}
