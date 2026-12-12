#pragma once
// Compiled only into the dedicated text process. The row API is supplied by
// the separately linked, pinned b13171 flash runtime.
namespace flash {
static std::atomic<unsigned> lazy{0}, prefetch{0}, skipped{0}, advice_failures{0};
static std::atomic<uint64_t> skipped_bytes{0};

inline void log(const char *s) {
    if (!s) return;
    if (std::strstr(s,"is loaded into RAM in full")) {
        // Leave before the loader can touch the entire table. Do not unwind a C callback.
        try {frame('E',"运行库无法按行加载词组嵌入表。");} catch (...) {}
        std::_Exit(4);
    }
    if (std::strstr(s,"tensor per_layer_token_embd.weight (size = 10986 MiB) lazy read enabled")) ++lazy;
    if (std::strstr(s,"enabling prefetch for 'per_layer_token_embd.weight'")) ++prefetch;
    if (std::strstr(s,"model has unused tensor blk.40.")) {
        const char *n=std::strstr(s,"(size = ");
        size_t bytes=0;
        if (n && std::sscanf(n,"(size = %zu bytes)",&bytes)==1) {
            ++skipped;
            skipped_bytes+=bytes;
        }
    }
    if (std::strstr(s,"madvise") && std::strstr(s,"failed")) ++advice_failures;
}

struct Pair {
    int descriptors[2]{-1,-1};
    Text files[2];
    struct stat original[2]{};
    q4_row_stats begin{};
    Pair()=default;
    Pair(const Pair &)=delete;
    Pair &operator=(const Pair &)=delete;
    ~Pair(){for(int fd:descriptors)if(fd>=0)close(fd);}

    void check() const {
        for(int i=0;i<2;++i){
            struct stat now{};
            const auto &s=original[i];
            if (lstat(files[i].c_str(),&now) || !S_ISREG(now.st_mode) ||
                now.st_dev!=s.st_dev || now.st_ino!=s.st_ino || now.st_size!=s.st_size ||
                now.st_mtim.tv_sec!=s.st_mtim.tv_sec || now.st_mtim.tv_nsec!=s.st_mtim.tv_nsec ||
                now.st_ctim.tv_sec!=s.st_ctim.tv_sec || now.st_ctim.tv_nsec!=s.st_ctim.tv_nsec)
                throw Error{"分片已变化，请重新校验。"};
        }
    }

    llama_model *load(const char *first,const Text &second,llama_model_params mp){
        if (!llama_supports_mmap() || sizeof(void*)!=8 || mp.n_gpu_layers!=0 || !mp.devices || mp.devices[0])
            throw Error{"原版需要中央处理器和 64 位文件映射。"};
        files[0]=first; files[1]=second;
        const char *paths[]={files[0].c_str(),files[1].c_str()};
        for (int i=0;i<2;++i){
            int fd=descriptors[i]=open(paths[i],O_RDONLY|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK);
            struct stat &s=original[i];
            if(fd<0 || fstat(fd,&s) || !S_ISREG(s.st_mode) || flock(fd,LOCK_SH|LOCK_NB) ||
               s.st_size!=(i ? cb_policy::table_file_bytes : cb_policy::models[cb_policy::flash_id].size))
                throw Error{"原版分片缺失、被占用或长度异常。"};
        }
        check();
        mp.lazy_mode=LLAMA_LAZY_MODE_ON;
        mp.load_mode=LLAMA_LOAD_MODE_MMAP;
        mp.load_mtp=false;
        mp.no_host=true;
        mp.use_extra_bufts=false;
        mp.no_alloc=false;
        mp.vocab_only=false;
        mp.check_tensors=false;
        return llama_model_load_from_splits(paths,2,mp);
    }

    q4_row_stats counters(const llama_model *model) const {
        q4_row_stats s{};
        if(!q4_ple_snapshot(model,&s) || !s.configured || s.capacity!=4096 || s.row_size!=72 ||
                s.advice_errors || advice_failures || s.verify || s.verified_rows || s.hits+s.misses!=16*s.tokens)
            throw Error{"原版行缓存统计异常，推理已停止。"};
        return s;
    }

    void configure(const llama_model *model){
        check();
        // This API checks the real tensor mapping in smaps (file identity, permissions,
        // offset, complete coverage and resident size) before allowing graph creation.
        if(llama_model_n_devices(model)!=0)
            throw Error{"原版检测到额外的计算设备。"};
        if(lazy!=1 || prefetch!=1)
            throw Error{"词组表按行读取或预取配置异常。"};
        if(skipped!=30 || skipped_bytes!=486792192)
            throw Error{"额外预测层的权重未按预期跳过。"};
        if(llama_model_n_layer(model)!=40 || llama_model_n_layer_nextn(model)!=1 ||
                llama_model_ftype(model)!=LLAMA_FTYPE_MOSTLY_IQ1_S)
            throw Error{"原版的层数或量化格式与清单不符。"};
        if(!q4_ple_configure(model,files[1].c_str(),0,65536))
            throw Error{"第二分片的只读映射或行缓存校验未通过。"};
        begin=counters(model);
        if(begin.batches || begin.tokens)throw Error{"行缓存初始状态有误。"};
    }
    void start(const llama_model *model){
        check();
        begin=counters(model);
    }
    Text report(const llama_model *model,size_t expected)const{
        check();
        const auto s=counters(model);
        if (s.tokens!=begin.tokens+expected || s.hits<begin.hits || s.misses<begin.misses)
            throw Error{"原版未按预期读取词组表。"};
        return ",\"row_hits\":"+to_string(s.hits-begin.hits)+",\"row_misses\":"+to_string(s.misses-begin.misses)+
               ",\"row_tokens\":"+to_string(s.tokens-begin.tokens);
    }
};
}  // namespace flash
