#include "llama-model.h"
#include "llama-ext.h"
#include "llama-impl.h"
#include "fixed_rows.hpp"
#include "shard_guard.hpp"
#include "mtp_names.hpp"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

// A b13171-only loader check and streaming inference with raw, explicitly formatted turns.
// Validate both hashes separately, before running this probe (see verify.sh).
constexpr auto ple_name = "per_layer_token_embd.weight";
constexpr uint64_t table_bytes = 11520258048ull;
std::atomic<unsigned> lazy{0}, prefetch{0}, skipped{0}, warnings{0};
std::atomic<uint64_t> skipped_bytes{0};

void check(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}
void logger(ggml_log_level level, const char *s, void *) {
    if (!s) return;
    if (std::strstr(s, "tensor per_layer_token_embd.weight (size = 10986 MiB) lazy read enabled")) ++lazy;
    if (std::strstr(s, "enabling prefetch for 'per_layer_token_embd.weight'")) ++prefetch;
    if (std::strstr(s, "model has unused tensor blk.40.")) {
        const char *n = std::strstr(s, "(size = ");
        size_t bytes = 0;
        if (n && std::sscanf(n, "(size = %zu bytes)", &bytes) == 1) {
            ++skipped;
            skipped_bytes += bytes;
        }
    }
    if (std::strstr(s, "madvise") && std::strstr(s, "failed")) ++warnings;
    if (std::strstr(s, "is loaded into RAM in full")) {
        std::fprintf(stderr, "FAIL unbounded table load\n");
        std::_Exit(4);
    }
    if (level >= GGML_LOG_LEVEL_ERROR) std::fputs(s, stderr);
}
uint64_t counter(const char *file, const char *key) {
    auto f = std::unique_ptr<FILE, decltype(&fclose)>(fopen(file, "r"), fclose);
    check(bool(f), "Required process counter not accessible");
    char line[512];
    unsigned long long value = 0;
    while (std::fgets(line, sizeof line, f.get())) {
        if (!std::strncmp(line, key, std::strlen(key)) &&
            std::sscanf(line + std::strlen(key), "%llu", &value) == 1) return value;
    }
    throw std::runtime_error("Missing process counter");
}
uint64_t mapping(const void *data, const struct stat &part) {
    auto f = std::unique_ptr<FILE, decltype(&fclose)>(fopen("/proc/self/smaps", "r"), fclose);
    check(bool(f), "Cannot validate mapping through smaps");
    const uintptr_t start = reinterpret_cast<uintptr_t>(data);
    const uintptr_t end = start + table_bytes;
    uintptr_t cursor = start;
    bool matching = false;
    size_t rss = 0, sections = 0, rss_lines = 0;
    char line[1536];
    while (std::fgets(line, sizeof line, f.get())) {
        unsigned long low, high, offset, ino;
        unsigned maj, min;
        char perm[5]{};
        if (std::sscanf(line, "%lx-%lx %4s %lx %x:%x %lu", &low, &high, perm, &offset, &maj, &min, &ino) == 7) {
            matching = low < end && high > start;
            if (!matching) continue;
            check(low <= cursor && high > cursor && !std::strcmp(perm, "r--s") &&
                  maj == major(part.st_dev) && min == minor(part.st_dev) && ino == part.st_ino &&
                  offset + (cursor - low) == 192 + (cursor - start), "Wrong mapping, inode or file offset");
            cursor = std::min(high, end);
            ++sections;
        } else if (matching) {
            size_t size = 0;
            if (std::sscanf(line, "Rss: %zu kB", &size) == 1) {
                rss += size;
                ++rss_lines;
            }
        }
    }
    check(cursor == end && sections > 0 && sections == rss_lines, "Incomplete mapping or RSS record");
    return rss;
}
#include "stream.hpp"

void inspect(int argc, char **argv) {
    check((argc == 4 && (!std::strcmp(argv[2], "load-only") || !std::strcmp(argv[2], "test-rows"))) || argc==9,
          "Usage: flashprobe DIR load-only|test-rows RSS_KiB or DIR stream-verify|stream-time RSS_KiB CPU|HTP0 LAYERS THREADS BATCH UBATCH");
    Request req;
    if (argc==9) req.parse(argv);
#ifndef FIXED_RUNTIME
    check(!dlsym(RTLD_DEFAULT,"q4_ple_snapshot"),"Stock probe linked to modified library");
#endif
    char *end = nullptr;
    unsigned long limit = std::strtoul(argv[3], &end, 10);
    check(argv[3][0] && !*end && limit > 0 && limit < table_bytes / 1024, "Invalid explicit table RSS cap");
    check(sizeof(void*) == 8 && llama_supports_mmap(), "Requires 64-bit mmap");
    const std::string base = std::string(argv[1]) + "/";
    const std::string names[] = {base + shard_name[0],base + shard_name[1]};
    const char *paths[] = {names[0].c_str(), names[1].c_str()};
    ShardGuard guard;
    check(!guard.acquire(argv[1],false),"Bad split, size, or file lock");
    auto &files = guard.files;
    std::unique_ptr<FixedRows> rows;
    if (!std::strcmp(argv[2],"test-rows")) rows = std::make_unique<FixedRows>();
    const auto start = stamp();
    const auto before = counter("/proc/self/io", "read_bytes:");
    const auto available = counter("/proc/meminfo", "MemAvailable:");
    std::fprintf(stderr, "begin mem_available_kib=%llu page_size=%ld\n",
                 (unsigned long long)available, sysconf(_SC_PAGESIZE));
    for (const char *name : {"CB_JOINT","CB_SPARSE","CB_SPARSE_DECODE_KEEP","GGML_HEXAGON_HOSTBUF"})
        check(setenv(name,"0",1)==0, "Cannot enforce single-device full attention");
    llama_log_set(logger,nullptr);
    ggml_log_set(logger,nullptr);
    llama_backend_init();
    ggml_backend_dev_t devices[] = {nullptr,nullptr};
    if (!req.cpu) check((devices[0]=ggml_backend_dev_by_name("HTP0"))!=nullptr,"HTP0 unavailable");
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = int(req.layers);
    mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    mp.no_host = true;
    mp.use_extra_bufts = false;
    mp.check_tensors = false;
    mp.load_mtp = false;
    mp.no_alloc = false;
    mp.vocab_only = false;
    auto model = std::unique_ptr<llama_model, decltype(&llama_model_free)>(
        llama_model_load_from_splits(paths, 2, mp), llama_model_free);
    check(bool(model), "Loader failed");
    if (!req.cpu) check(llama_model_n_devices(model.get())==1 && llama_model_get_device(model.get(),0)==devices[0],"Unexpected offload device");
    check(lazy == 1 && prefetch == 1 && !warnings, "Lazy mode or prefetch unavailable");
    check(llama_model_n_layer(model.get()) == 40 && llama_model_n_layer_nextn(model.get()) == 1 &&
          llama_model_ftype(model.get()) == LLAMA_FTYPE_MOSTLY_IQ1_S, "Unexpected model or quantization");
    check(skipped == 30 && skipped_bytes == 486792192, "Unexpected skipped NextN tensors");
    for (const auto *name : mtp_names)
        check(!model->get_tensor(name), "NextN tensor still allocated");
    const auto *ple = model->get_tensor(ple_name);
    check(ple && ple->data && ple->buffer && ggml_backend_buffer_is_host(ple->buffer) &&
          ple->type == GGML_TYPE_IQ4_NL && ggml_is_matrix(ple) && ple->ne[0] == FixedRows::width &&
          ple->ne[1] == FixedRows::file_rows && ple->nb[1] == FixedRows::row_bytes &&
          ggml_nbytes(ple) == table_bytes, "Wrong host tensor");
    const auto rss = mapping(ple->data, files[1]);
    check(rss <= limit, "Table RSS exceeds the specified limit");
    const auto loaded = counter("/proc/self/io", "read_bytes:");
    std::fprintf(req.stream?stderr:wire,"PASS mapped_bytes=%llu file_offset=192 table_rss_kib=%llu skipped_tensors=%u skipped_bytes=%llu load_read_bytes=%llu hwm_kib=%llu\n",
                (unsigned long long)table_bytes, (unsigned long long)rss, skipped.load(),
                (unsigned long long)skipped_bytes.load(), (unsigned long long)(loaded - before),
                (unsigned long long)counter("/proc/self/status","VmHWM:"));
    if (!std::strcmp(argv[2], "test-rows")) {
        for (int h=0; h<16; ++h) rows->ids[h] = h*10000000;
        for (int i=0; i<2; ++i) rows->gather(ple->data, FixedRows::file_rows, 16,
            [ple](const int32_t *ids, size_t n){ llama_prefetch_rows(ple,ids,n); });
        check(!warnings && rows->stats.hits == 16 && rows->stats.misses == 16, "Probe row check failed");
        const auto after = mapping(ple->data, files[1]);
        check(after <= limit, "Table RSS too high after synthetic gather");
        std::fprintf(wire,"PASS probe_only=1 hits=16 misses=16 table_rss_kib=%llu gather_read_bytes=%llu\n",
                    (unsigned long long)after, (unsigned long long)(counter("/proc/self/io","read_bytes:")-loaded));
    }
    if (req.stream) infer(model.get(),req,paths[0],paths[1],limit,rss,start,before);
    model.reset();
    llama_backend_free();
}
int main(int argc, char **argv) {
    signal(SIGPIPE,SIG_IGN);
    int fd = dup(STDOUT_FILENO);
    if (fd<0 || dup2(STDERR_FILENO,STDOUT_FILENO)<0 || !(wire=fdopen(fd,"w"))) return 2;
    try { inspect(argc, argv); return fclose(wire)?2:0; }
    catch (const std::exception &ex) { std::fprintf(stderr, "FAIL %s\n", ex.what()); return 2; }
}
