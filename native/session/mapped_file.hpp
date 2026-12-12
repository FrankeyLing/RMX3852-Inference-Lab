#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#ifdef __ANDROID__
#include <cstdlib>
#include <fcntl.h>
#include <limits.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace cb_mapping {
struct Key {
    unsigned device_major{},device_minor{};
    uint64_t number{};
    bool matches(unsigned a,unsigned b,uint64_t inode) const {
        return number && number==inode && device_major==a && device_minor==b;
    }
};

// A self mapping may name the backing device of an emulated storage mount.
// Establish its identity on a separate read-only page at a known virtual address.
inline bool reference(const char *line,uint64_t address,uint64_t page,uint64_t inode,
                      const char *canonical,Key &out) {
    unsigned long long lo=0,hi=0,offset=0,number=0;
    unsigned a=0,b=0;
    char perm[5]{};
    int consumed=0;
    if(!line || !canonical || *canonical!='/' || !address || !page || !inode ||
       std::sscanf(line,"%llx-%llx %4s %llx %x:%x %llu %n",
                   &lo,&hi,perm,&offset,&a,&b,&number,&consumed)!=7 ||
       lo!=address || hi<=lo || hi-lo!=page || offset!=0 || number!=inode ||
       std::strcmp(perm,"r--s") || consumed<=0) return false;
    const char *path=line+consumed;
    const size_t size=std::strcspn(path,"\r\n");
    if(std::strlen(canonical)!=size || std::memcmp(path,canonical,size)) return false;
    out={a,b,number};
    return true;
}
#ifdef __ANDROID__
inline bool identify(const char *file,const struct stat &expected,Key &out) {
    const long page=sysconf(_SC_PAGESIZE);
    char resolved[PATH_MAX]{};
    if(page<=0 || expected.st_size<page || !file || !realpath(file,resolved)) return false;
    const int fd=open(file,O_RDONLY|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK);
    if(fd<0) return false;
    struct stat held{};
    const bool same=!fstat(fd,&held) && S_ISREG(held.st_mode) &&
        held.st_dev==expected.st_dev && held.st_ino==expected.st_ino && held.st_size==expected.st_size;
    void *p=same?mmap(nullptr,size_t(page),PROT_READ,MAP_SHARED,fd,0):MAP_FAILED;
    close(fd);
    if(p==MAP_FAILED) return false;
    FILE *fp=std::fopen("/proc/self/maps","r");
    bool found=false;
    if(fp){
        char line[PATH_MAX+256];
        while(std::fgets(line,sizeof line,fp)){
            if(reference(line,reinterpret_cast<uintptr_t>(p),page,held.st_ino,resolved,out)){
                found=true;
                break;
            }
        }
        std::fclose(fp);
    }
    return munmap(p,size_t(page))==0 && found;
}
#endif
} // namespace cb_mapping
