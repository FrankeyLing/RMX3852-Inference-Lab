#pragma once
#include "fixed_rows.hpp"
#include "row_api.h"
#include <mutex>
#include <vector>
#include <cstdio>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#ifdef CB_SHARED_IDENTITY
#include "mapped_file.hpp"
#endif

struct Q4Rows : FixedRows {
    std::mutex mutex;
    std::vector<int32_t> prev_tokens;
    q4_row_stats totals{};
    const long page = sysconf(_SC_PAGESIZE);

    Q4Rows() : prev_tokens(2 * max_tokens) {
        if (page <= 0 || (page & (page - 1))) throw std::runtime_error("Invalid system page size");
        totals.capacity = capacity;
        totals.row_size = row_bytes;
        totals.workspace_bytes = sizeof *this + prev_tokens.capacity() * sizeof(int32_t);
    }
    void advise(const void *base, const int32_t *missing, size_t n) {
        // Missing ids are sorted and unique. Include partial final pages and rows that straddle a page.
        uintptr_t from = 0, until = 0;
        const uintptr_t mask = uintptr_t(page) - 1;
        auto flush = [&](){
            if (!until) return;
            ++totals.advice_ranges;
            totals.advice_bytes += until - from;
            if (madvise(reinterpret_cast<void *>(from), until - from, MADV_WILLNEED)) ++totals.advice_errors;
        };
        for (size_t i=0; i<n; ++i) {
            const uintptr_t p = reinterpret_cast<uintptr_t>(base) + row_bytes * size_t(missing[i]);
            const uintptr_t start = p & ~mask;
            const uintptr_t end = (p + row_bytes + mask) & ~mask;
            if (start > until) { flush(); from = start; }
            until = end;
        }
        flush();
        totals.prefetched_rows += n;
    }

    bool mapped(const void *data, const char *path, uint64_t limit) const {
        constexpr uintptr_t bytes = row_bytes * size_t(file_rows);
        struct stat info{};
        if (!data || !path || !limit || limit >= bytes/1024 ||
            stat(path,&info) != 0 || !S_ISREG(info.st_mode) || info.st_size != int64_t(192+bytes)) return false;
#ifdef CB_SHARED_IDENTITY
        cb_mapping::Key key{};
        if (!cb_mapping::identify(path,info,key)) return false;
#endif
        FILE *f = fopen("/proc/self/smaps","r");
        if (!f) return false;
        const uintptr_t start = reinterpret_cast<uintptr_t>(data);
        const uintptr_t end = start + bytes;
        uintptr_t cursor = start;
        bool active = false, valid = true;
        size_t rss = 0, sections = 0, observed = 0;
        char line[1536];
        while (std::fgets(line,sizeof line,f)) {
            unsigned long lo, hi, offset, inode;
            unsigned maj, min;
            char perm[5]{};
            if (std::sscanf(line,"%lx-%lx %4s %lx %x:%x %lu",&lo,&hi,perm,&offset,&maj,&min,&inode) == 7) {
                active = lo < end && hi > start;
                if (!active) continue;
                if (lo > cursor || hi <= cursor || std::strcmp(perm,"r--s") ||
#ifdef CB_SHARED_IDENTITY
                    !key.matches(maj,min,inode) ||
#else
                    maj != major(info.st_dev) || min != minor(info.st_dev) || inode != info.st_ino ||
#endif
                    offset + cursor - lo != 192 + cursor - start) {
                    valid = false;
                    break;
                }
                ++sections;
                cursor = std::min(uintptr_t(hi),end);
            } else if (active) {
                size_t k = 0;
                if (std::sscanf(line, "Rss: %zu kB", &k) == 1) { ++observed; rss += k; }
            }
        }
        if (ferror(f)) valid = false;
        std::fclose(f);
        return valid && cursor == end && sections > 0 && observed == sections && rss <= limit;
    }
};
