// HostKeep (program/host_keep.hpp) over a real file: pages dropped from the page cache come back, the experts VRAM holds are
// left alone, and nothing is asked for when the RAM left could not hold the list.
#include "strata/program/host_keep.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); return 1; } } while (0)

int main(int argc, char** argv) {
#if defined(__linux__)
    constexpr int kLayers = 4, kExperts = 32;
    constexpr size_t kBlob = 256 * 1024, kTotal = kBlob * kLayers * kExperts;
    std::string path = std::string(argc > 1 ? argv[1] : ".") + "/host_keep_test.XXXXXX";   // a disk folder: tmpfs pages cannot be dropped
    const int fd = ::mkstemp(path.data());
    CHECK(fd >= 0);
    ::unlink(path.c_str());
    const std::vector<char> data(kTotal, 'x');
    CHECK(::pwrite(fd, data.data(), kTotal, 0) == (ssize_t) kTotal && ::fsync(fd) == 0);
    auto* map = (uint8_t*) ::mmap(nullptr, kTotal, PROT_READ, MAP_SHARED, fd, 0);
    CHECK(map != MAP_FAILED);
    (void) ::madvise(map, kTotal, MADV_RANDOM);   // no read-around: an expert nobody asked for stays out
    auto at = [&](int l, int e) { return map + ((size_t) l * kExperts + (size_t) e) * kBlob; };
    auto cached = [&](int32_t l, int32_t e) {
        unsigned char v[kBlob / 4096];
        if (::mincore(at(l, e), kBlob, v) != 0) return false;
        for (unsigned char c : v) if ((c & 1) == 0) return false;
        return true;
    };
    auto count = [&] { int n = 0; for (int l = 0; l < kLayers; ++l) for (int e = 0; e < kExperts; ++e) n += cached(l, e); return n; };
    auto drop = [&] { return ::posix_fadvise(fd, 0, (off_t) kTotal, POSIX_FADV_DONTNEED) == 0; };
    CHECK(drop());
    if (count() != 0) { std::printf("host_keep_test: skipped, this folder's pages cannot be dropped\n"); return 0; }

    uint64_t ram = ~uint64_t{0};
    strata::program::HostKeep::Hooks h;
    h.blob_bytes = [](int32_t) { return (uint64_t) kBlob; };
    h.cached = cached;
    h.ask = [&](const strata::program::HostKeep::Pair* p, int64_t n) {
        for (int64_t i = 0; i < n; ++i) (void) ::madvise(at(p[i].first, p[i].second), kBlob, MADV_WILLNEED);
    };
    h.available = [&] { return ram; };
    strata::program::HostKeep keep(kExperts, h);
    auto settle = [&](int want) { for (int i = 0; i < 400 && count() < want; ++i) ::usleep(5000); return count(); };   // the reads are the drive's

    std::vector<int32_t> res((size_t) (kLayers * kExperts), 7);
    int host_only = 0;
    for (size_t i = 0; i < res.size(); i += 3) { res[i] = -1; ++host_only; }
    keep.post(res);
    keep.drain();
    CHECK(settle(host_only) == host_only);
    for (size_t i = 0; i < res.size(); ++i) CHECK(cached((int32_t) (i / kExperts), (int32_t) (i % kExperts)) == (res[i] < 0));
    CHECK(keep.counters().asked == (uint64_t) host_only && keep.counters().asked_bytes == (uint64_t) host_only * kBlob);

    keep.post(res);   // all there: nothing to ask for
    keep.drain();
    CHECK(keep.counters().asked == (uint64_t) host_only && keep.counters().passes == 2);

    CHECK(drop() && count() == 0);
    ram = strata::program::HostKeep::kSlack;   // no room for the list
    keep.post(res);
    keep.drain();
    CHECK(count() == 0 && keep.counters().held_back == 1);

    ram = ~uint64_t{0};
    for (int i = 0; i < 50; ++i) keep.post(res);   // posts faster than passes: the last one is what counts
    keep.drain();
    CHECK(settle(host_only) == host_only);
    std::printf("host_keep_test: ok (%d of %d experts kept)\n", host_only, kLayers * kExperts);
#else
    (void) argc; (void) argv;
#endif
    return 0;
}
