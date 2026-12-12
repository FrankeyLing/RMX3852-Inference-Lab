#pragma once
#include <cerrno>
#include <cstdint>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

constexpr const char *shard_name[] = {
    "Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
    "Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
};
constexpr uint64_t part_size[] = {9752076384ull,11520258240ull};

// The probe holds shared locks until the model and its mappings are destroyed.
// Only the two original shards in the named directory are eligible.
struct ShardGuard {
    int dir = -1;
    int fd[2] = {-1,-1};
    struct stat files[2]{};
    ShardGuard() = default;
    ShardGuard(const ShardGuard &) = delete;
    ShardGuard &operator=(const ShardGuard &) = delete;
    ~ShardGuard() {
        for (int n:fd) if (n>=0) close(n);
        if (dir>=0) close(dir);
    }
    int acquire(const char *path,bool exclusive) {
        dir = open(path,O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);
        if (dir<0) return errno;
        for (int i=0;i<2;++i) {
            fd[i]=openat(dir,shard_name[i],O_RDONLY|O_NONBLOCK|O_CLOEXEC|O_NOFOLLOW);
            if (fd[i]<0 || fstat(fd[i],&files[i])) return errno;
            if (!S_ISREG(files[i].st_mode) || uint64_t(files[i].st_size)!=part_size[i]) return EINVAL;
            if (flock(fd[i],(exclusive?LOCK_EX:LOCK_SH)|LOCK_NB)) return errno;
            if (exclusive && files[i].st_uid!=geteuid() && faccessat(dir,shard_name[i],W_OK,0)) return EACCES;
        }
        return 0;
    }
};
