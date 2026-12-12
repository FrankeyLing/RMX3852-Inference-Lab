#include "shard_guard.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sys/mman.h>
#include <time.h>

static int fail(const char *stage,int err) {
    std::printf("D cold=0 stage=%s error=%d\n",stage,err);
    return 2;
}
static unsigned long long stamp() {
    struct timespec ts{};
    if (clock_gettime(CLOCK_MONOTONIC,&ts)) return 0;
    return 1000000ull*ts.tv_sec+ts.tv_nsec/1000;
}
// No file pages are touched. Unmap each sample before submitting the advice.
static int resident(int fd,size_t size,size_t page,long long &pages) {
    void *map=mmap(nullptr,size,PROT_NONE,MAP_SHARED,fd,0);
    if (map==MAP_FAILED) return errno;
    unsigned char state[8192];
    long long n=0;
    int err=0;
    for (size_t pos=0; pos<size; pos+=sizeof state*page) {
        size_t length=std::min(sizeof state*page,size-pos);
        if (mincore(static_cast<unsigned char *>(map)+pos,length,state)) { err=errno; break; }
        for (size_t k=0; k<(length+page-1)/page; ++k) n+=state[k]&1;
    }
    if (munmap(map,size) && !err) err=errno;
    if (!err) pages=n;
    return err;
}
int main(int argc,char **argv) {
    if (argc!=3 || std::strcmp(argv[2],"--idle")) return fail("usage",EINVAL);
    if (!geteuid() || getuid()!=geteuid()) return fail("uid",EPERM);
    long p=sysconf(_SC_PAGESIZE);
    if (p<4096 || (p&(p-1))) return fail("page_size",EINVAL);
    size_t page=size_t(p);
    ShardGuard guard;
    int rc=guard.acquire(argv[1],true);
    if (rc) return fail("locks_or_files",rc);
    long long before[2]={-1,-1},after[2]={-1,-1};
    int hint[2]={-1,-1};
    unsigned long long start=stamp();
    if (!start) return fail("clock",EINVAL);
    for (int i=0;i<2;++i) {
        rc=resident(guard.fd[i],part_size[i],page,before[i]);
        if (rc) return fail("before",rc);
    }
    for (int i=0;i<2;++i)
        hint[i]=posix_fadvise(guard.fd[i],0,0,POSIX_FADV_DONTNEED);
    bool cold=true;
    for (int i=0;i<2;++i) {
        int err=resident(guard.fd[i],part_size[i],page,after[i]);
        cold &= !err && !hint[i] && !after[i];
        std::printf("C shard=%d page_size=%zu total_pages=%zu before_pages=%lld advice=%d after_pages=%lld error=%d\n",
            i+1,page,(size_t(part_size[i])+page-1)/page,before[i],hint[i],after[i],err);
    }
    unsigned long long end=stamp();
    if (end<start) return fail("timestamp",EINVAL);
    std::printf("D cold=%d stage=measured us=%llu elapsed_us=%llu\n",int(cold),end,end-start);
    return cold?0:3;
}
