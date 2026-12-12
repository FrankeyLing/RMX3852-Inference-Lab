#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace first_shard {
using u64 = uint64_t;
inline constexpr u64 data_start=11006560, expert_start=359859296, expert_end=7758611552,
    mtp_start=8693154912, mtp_end=9179947104, embedding_start=9466011744, file_end=9752076384;
struct Failure : std::runtime_error { using std::runtime_error::runtime_error; };
inline void ensure(bool value,const char *reason) {
    if (!value) throw Failure(reason);
}
struct Region {
    u64 low,high,offset;
    bool flags=false,random=false;
    bool operator==(const Region &b) const {
        return low==b.low && high==b.high && offset==b.offset;
    }
};
using Regions=std::vector<Region>;
struct Target {
    std::string path;
    u64 inode,dev_major,dev_minor,page;
    u64 down(u64 x) const {return x&~(page-1);}
    u64 up(u64 x) const {return down(x+page-1);}
};
inline void cover(const Regions &ranges,u64 lo,u64 hi) {
    u64 cursor=lo;
    for (const Region &a:ranges) {
        if (a.offset>cursor) break;
        const auto end=a.offset+(a.high-a.low);
        if (end>cursor) cursor=end;
    }
    ensure(cursor>=hi,"Mapping hole in live first-shard weights");
}
inline Regions read_regions(std::istream &input,const Target &t,bool smaps) {
    ensure(t.page>=4096 && t.page<=65536 && (t.page&(t.page-1))==0 && t.inode &&
           !t.path.empty() && t.path.front()=='/',"Invalid shard identity or page size");
    Regions found;
    std::string line;
    bool matching=false;
    while (std::getline(input,line)) {
        unsigned long long lo=0,hi=0,off=0,inode=0;
        unsigned maj=0,min=0;
        char perm[5]{};
        int consumed=0;
        if (std::sscanf(line.c_str(),"%llx-%llx %4s %llx %x:%x %llu %n",
                &lo,&hi,perm,&off,&maj,&min,&inode,&consumed)==7) {
            const bool same_path=line.substr(consumed)==t.path;
            const bool same_file=(maj==t.dev_major && min==t.dev_minor && inode==t.inode);
            ensure(same_file==same_path,"Wrong first-shard path or file identity");
            matching=same_file;
            if (!matching) continue;
            ensure(!std::strcmp(perm,"r--s") && lo>off && hi>lo && t.down(lo)==lo &&
                   t.down(hi)==hi && t.down(off)==off && off<file_end &&
                   hi-lo<=t.up(file_end)-off,"Unexpected first-shard permissions, alignment or size");
            if (!found.empty()) {
                const Region &last=found.back();
                ensure(lo>=last.high && lo-off==last.low-last.offset,
                       "Overlapping or inconsistent first-shard mappings");
            }
            found.push_back({lo,hi,off});
        } else if (matching && smaps && line.rfind("VmFlags:",0)==0) {
            auto &r=found.back();
            ensure(!r.flags,"Duplicate first-shard VmFlags");
            r.flags=true;
            std::istringstream flags(line.substr(8));
            std::string item;
            while (flags>>item) if(item=="rr") r.random=true;
        }
    }
    ensure(input.eof() && !input.bad() && !found.empty(),"Cannot enumerate first-shard mappings");
    for (const auto &a:found) ensure(!smaps || a.flags,"No VmFlags for first-shard mapping");
    cover(found,data_start,mtp_start);
    cover(found,mtp_end,file_end);
    return found;
}
inline Regions select(const Regions &all,const Target &t) {
    Regions result;
    for (const auto &a:all) {
        const u64 from=std::max(t.down(expert_start),a.offset);
        const u64 until=std::min(t.up(expert_end),a.offset+(a.high-a.low));
        if (until>from) result.push_back({a.low+(from-a.offset),a.low+(until-a.offset),from});
    }
    ensure(!result.empty(),"No first-shard ranges selected");
    return result;
}
inline u64 span(const Regions &all) {
    u64 count=0;
    for(const auto &r:all) count+=r.high-r.low;
    return count;
}
inline void confirm(const Regions &all,const Regions &requested,const Target &t) {
    ensure(!requested.empty() && !all.empty() && all.front().low-all.front().offset==requested.front().low-requested.front().offset,
           "First-shard mapping moved");
    u64 random_bytes=0;
    for (const auto &a:all) {
        if (a.random) random_bytes+=a.high-a.low;
        for (const auto &r:requested) if (a.low<r.high && r.low<a.high)
            ensure(a.flags && a.random,"Kernel did not report rr for a requested range");
    }
    ensure(random_bytes==t.up(expert_end)-t.down(expert_start) &&
           random_bytes==span(requested) && span(select(all,t))==random_bytes,
           "Unexpected random-read range");
}

enum class Mode { Off=0, Before=1, AfterPrefill=2 };

// One mapping per process. Clearing the chat does not remap the shards.
struct Schedule {
    const Mode mode;
    bool loaded=false, active=false, prefill_active=false, prefilled=false;
    explicit Schedule(Mode m):mode(m) {
        ensure(mode==Mode::Off || mode==Mode::Before || mode==Mode::AfterPrefill,"Invalid advice mode");
    }
    const char *name() const {
        return mode==Mode::Off?"off":mode==Mode::Before?"before":"after-prefill";
    }
    template<class F> void load(F apply) {
        ensure(!loaded,"Duplicate expert preparation");
        if (mode==Mode::Before) { apply(); active=true; }
        loaded=true;
    }
    void start() {
        ensure(loaded,"Expert ranges not prepared");
        prefill_active=active;
    }
    template<class F> void finish_prefill(F apply) {
        ensure(loaded,"Expert ranges not prepared");
        if (mode==Mode::AfterPrefill && !prefilled) { apply(); active=true; }
        prefilled=true;
    }
};
} // namespace first_shard
