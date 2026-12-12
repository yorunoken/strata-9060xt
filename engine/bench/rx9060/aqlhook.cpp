// LD_PRELOAD probe: looks at (and with AQLH_ACQ=none, rewrites) the packets HIP writes, at each doorbell.  Measurement tool only.
#define _GNU_SOURCE 1
#include <hsa/hsa.h>
#include <dlfcn.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <unistd.h>
#include <string>
#include <hsa/hsa_ext_amd.h>
static std::mutex mu; static std::map<uint64_t, std::string> symname, objname;   // symbol handle / kernel object -> name
static std::map<uint64_t, int> keep;                                               // kernel object -> keeps its acquire
static const bool inv = getenv("AQLH_RELAX") != nullptr;   // the list names the kernels that lose the acquire, not the ones that keep it
static const char* keeps() { static const char* v = getenv(inv ? "AQLH_RELAX" : "AQLH_KEEP"); return v; }
struct Q { hsa_queue_t* q; uint64_t seen; };
static Q qs[64]; static std::atomic<int> nq{0};
static int mode() { static int m = [] { const char* v = getenv("AQLH_ACQ"); return v && !strcmp(v, "none") ? 1 : 0; }(); return m; }
static FILE* lg() { static FILE* f = [] { const char* v = getenv("AQLH_LOG"); return v ? fopen((std::string(v) + "." + std::to_string(getpid())).c_str(), "w") : nullptr; }(); return f; }
extern "C" hsa_status_t hsa_queue_create(hsa_agent_t a, uint32_t size, hsa_queue_type32_t type, void (*cb)(hsa_status_t, hsa_queue_t*, void*), void* d, uint32_t p, uint32_t g, hsa_queue_t** out) {
    static auto real = (decltype(&hsa_queue_create)) dlsym(RTLD_NEXT, "hsa_queue_create");
    hsa_status_t s = real(a, size, type, cb, d, p, g, out);
    if (s == HSA_STATUS_SUCCESS) { int i = nq.load(); if (i < 64) { qs[i] = {*out, 0}; nq = i + 1; } }
    return s;
}
extern "C" hsa_status_t hsa_executable_get_symbol_by_name(hsa_executable_t e, const char* n, const hsa_agent_t* a, hsa_executable_symbol_t* o) {
    static auto real = (decltype(&hsa_executable_get_symbol_by_name)) dlsym(RTLD_NEXT, "hsa_executable_get_symbol_by_name");
    hsa_status_t s = real(e, n, a, o); if (s == HSA_STATUS_SUCCESS) { std::lock_guard<std::mutex> l(mu); symname[o->handle] = n; } return s;
}
extern "C" hsa_status_t hsa_executable_symbol_get_info(hsa_executable_symbol_t y, hsa_executable_symbol_info_t w, void* v) {
    static auto real = (decltype(&hsa_executable_symbol_get_info)) dlsym(RTLD_NEXT, "hsa_executable_symbol_get_info");
    hsa_status_t s = real(y, w, v);
    if (s == HSA_STATUS_SUCCESS && w == HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT) { std::lock_guard<std::mutex> l(mu); objname[*(uint64_t*) v] = symname[y.handle]; if (lg()) fprintf(lg(), "K %lx %s\n", *(uint64_t*) v, symname[y.handle].c_str()); }
    return s;
}
static int keep_of(uint64_t obj) {
    std::lock_guard<std::mutex> l(mu); auto it = keep.find(obj); if (it != keep.end()) return it->second;
    int k = 0; auto n = objname.find(obj); if (!keeps() || n == objname.end()) k = keeps() ? 1 : 0;
    else { std::string t = keeps(); for (size_t a = 0; a < t.size();) { size_t b = t.find(',', a); if (b == std::string::npos) b = t.size(); if (b > a && n->second.find(t.substr(a, b - a)) != std::string::npos) k = 1; a = b + 1; } }
    if (inv) k = !(k && n != objname.end());
    return keep[obj] = k;
}
static std::string name_of(uint64_t obj) { std::lock_guard<std::mutex> l(mu); auto n = objname.find(obj); return n == objname.end() ? std::string() : n->second; }
static bool nobar(uint64_t obj) {   // AQLH_NOBAR: kernels that do not wait for the packets before them
    static const char* v = getenv("AQLH_NOBAR"); static std::map<uint64_t, bool> memo;
    if (!v) return false;
    std::lock_guard<std::mutex> l(mu); auto it = memo.find(obj); if (it != memo.end()) return it->second;
    auto n = objname.find(obj); if (n == objname.end()) return false;
    bool k = false; std::string t = v;
    for (size_t a = 0; a < t.size();) { size_t b = t.find(',', a); if (b == std::string::npos) b = t.size(); if (b > a && n->second.find(t.substr(a, b - a)) != std::string::npos) k = true; a = b + 1; }
    return memo[obj] = k;
}
static void bell(hsa_signal_t sig, uint64_t v) {
    for (int i = 0, n = nq.load(); i < n; ++i) {
        Q& q = qs[i]; if (q.q->doorbell_signal.handle != sig.handle) continue;
        uint64_t from = q.seen, to = v + 1; if (to - from > q.q->size) from = to - 1; q.seen = to;
        if (lg()) fprintf(lg(), "B %d %lu %lu\n", i, from, to);
        for (uint64_t k = from; k < to; ++k) {
            auto* p = (hsa_kernel_dispatch_packet_t*) q.q->base_address + (k & (q.q->size - 1));
            uint16_t h = __atomic_load_n(&p->header, __ATOMIC_RELAXED);
            static int told = 0; if (lg() && told < 3 && to - from > 200 && k == from + 5) { ++told; hsa_amd_pointer_info_t pi{}; pi.size = sizeof pi; hsa_amd_pointer_info(p->kernarg_address, &pi, nullptr, nullptr, nullptr);
                hsa_device_type_t dt{}; hsa_agent_get_info(pi.agentOwner, HSA_AGENT_INFO_DEVICE, &dt); fprintf(lg(), "A kernarg owner %s type %d flags %u bytes %zu\n", dt == HSA_DEVICE_TYPE_GPU ? "GPU" : "CPU", pi.type, pi.global_flags, pi.sizeInBytes); }
            if (lg()) { fprintf(lg(), "P %d %d %d %d %d %lx %p %u %u %lx\n", i, h & 255, (h >> 8) & 1, (h >> 9) & 3, (h >> 11) & 3, p->kernel_object, p->kernarg_address, p->grid_size_x, p->workgroup_size_x, p->completion_signal.handle); }
            if ((h & 255) == HSA_PACKET_TYPE_KERNEL_DISPATCH && k > from && nobar(p->kernel_object)) { h = (uint16_t) (h & ~(1u << 8)); if (name_of(p->kernel_object).find("side_") != std::string::npos) h = (uint16_t) (h & ~(3u << 9));   // a prefetch reads nothing that changes
                __atomic_store_n(&p->header, h, __ATOMIC_RELEASE); }
            if (mode() && (h & 255) == HSA_PACKET_TYPE_KERNEL_DISPATCH && k > from && to - from > 8 && !keep_of(p->kernel_object)) __atomic_store_n(&p->header, (uint16_t) (h & ~(3u << 9)), __ATOMIC_RELEASE);
        }
        if (lg()) fflush(lg());
        return;
    }
}
#define HOOK(N, V) extern "C" void N(hsa_signal_t s, V v) { static auto real = (void (*)(hsa_signal_t, V)) dlsym(RTLD_NEXT, #N); bell(s, (uint64_t) v); real(s, v); }
HOOK(hsa_signal_store_relaxed, hsa_signal_value_t)
HOOK(hsa_signal_store_screlease, hsa_signal_value_t)
HOOK(hsa_signal_silent_store_screlease, hsa_signal_value_t)
