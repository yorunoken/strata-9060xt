// plebench TABLE.gguf: a prompt chunk's n-gram rows, read by K readers side by side (each its own file handle, queue and thread),
// then decoded by K threads. Rows are uniform random (no page shared): the SSD's worst case. CPU and SSD only.
#include "strata/kernels/ngram.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <thread>
#include <vector>
using namespace strata::kernels;
int main(int argc, char** argv) {
    const std::vector<int> toks{512, 2048, 12730};
    std::mt19937_64 rng(argc > 2 ? std::atoi(argv[2]) : 1);
    for (int rep = 0; rep < 1; ++rep)
        for (const auto& [k, qd] : std::vector<std::pair<int, int>>{{1, 256}, {2, 256}}) {
            std::vector<std::unique_ptr<PleTable>> t;
            for (int i = 0; i < k; ++i) {
                t.push_back(std::make_unique<PleTable>());
                PleIoOptions o; o.max_inflight = qd; o.cache_rows = (1u << 20) / k;
                std::string e;
                if (!t.back()->open(argv[1], e, o)) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
            }
            std::printf("%d reader(s), queue %4d:", k, qd);
            for (int n : toks) {
                std::vector<uint32_t> rows((size_t) n * 16);
                for (auto& r : rows) r = (uint32_t) (rng() % t[0]->rows());
                std::vector<float> out((size_t) n * 2560);
                std::memset(out.data(), 1, out.size() * 4);   // the engine's buffer is pinned: no first-touch faults
                const auto t0 = std::chrono::steady_clock::now();
                std::vector<std::thread> th; bool ok = true;
                for (int i = 0; i < k; ++i) th.emplace_back([&, i] {
                    const size_t a = (size_t) n * i / k, b = (size_t) n * (i + 1) / k;
                    std::string e;
                    if (b > a && !t[i]->gather_batch(rows.data() + a * 16, b - a, out.data() + a * 2560, e)) { std::fprintf(stderr, "%s\n", e.c_str()); ok = false; }
                });
                for (auto& x : th) x.join();
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::printf("  %5d tok %7.1f ms (%3.0fK rows/s)%s", n, ms, n * 16 / ms, ok ? "" : " FAILED");
            }
            std::printf("\n"); std::fflush(stdout);
        }
}
