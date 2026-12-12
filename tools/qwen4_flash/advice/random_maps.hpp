#pragma once
#include "regions.hpp"
#include <fstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

namespace first_shard {
static_assert(part_size[0]==file_end && sizeof(void*)==8,"Unexpected first split or address width");
inline Target identify(const ShardGuard &guard,const char *first) {
    struct stat current{},held{};
    const auto &st=guard.files[0];
    char resolved[PATH_MAX];
    ensure(realpath(first,resolved) && !lstat(first,&current) && !fstat(guard.fd[0],&held),
           "Cannot resolve first-shard name");
    for(const auto *s:{&current,&held}) {
        ensure(S_ISREG(s->st_mode) && s->st_size==st.st_size && u64(s->st_size)==file_end &&
               s->st_ino==st.st_ino && s->st_dev==st.st_dev,"First-shard file changed after lock");
    }
    ensure(st.st_ino!=guard.files[1].st_ino || st.st_dev!=guard.files[1].st_dev,"Shards alias each other");
    std::string name(resolved);
    ensure(name.substr(name.find_last_of('/')+1)==shard_name[0],"Unexpected first-shard basename");
    return {name,u64(st.st_ino),u64(major(st.st_dev)),u64(minor(st.st_dev)),u64(sysconf(_SC_PAGESIZE))};
}
inline Regions read_proc(const Target &t,bool smaps) {
    std::ifstream f(smaps?"/proc/self/smaps":"/proc/self/maps");
    ensure(f.good(),"Cannot read process mappings");
    return read_regions(f,t,smaps);
}
inline void anchors(const llama_model *model,const Regions &map) {
    const auto base=map.front().low-map.front().offset;
    auto find=[&](const char *name) {
        const auto *w=model->get_tensor(name);
        ensure(w && w->data && w->buffer && ggml_backend_buffer_is_host(w->buffer) &&
               ggml_is_contiguous(w),"Expected CPU tensor missing");
        return w;
    };
    auto relative=[&](const ggml_tensor *w) {
        const auto ptr=reinterpret_cast<uintptr_t>(w->data);
        ensure(ptr>=base && ptr-base<file_end && ggml_nbytes(w)<=file_end-(ptr-base),"Tensor outside first shard");
        return ptr-base;
    };
    ensure(relative(find("blk.0.ffn_gate_inp.weight"))==data_start &&
           relative(find("output.weight"))==mtp_end && relative(find("token_embd.weight"))==embedding_start,
           "First-shard anchor offsets differ");
    std::vector<std::pair<u64,u64>> ranges;
    for (int l=0;l<40;++l) {
        for (const char *kind:{"up","gate","down"}) {
            char key[96];
            std::snprintf(key,sizeof key,"blk.%d.ffn_%s_exps.weight",l,kind);
            const auto *w=find(key);
            const auto first=relative(w);
            ensure(w->ne[2]==256 && w->nb[2]*256==ggml_nbytes(w),"Invalid expert layout");
            ranges.emplace_back(first,first+ggml_nbytes(w));
        }
    }
    std::sort(ranges.begin(),ranges.end());
    u64 end=expert_start;
    for(const auto &r:ranges) {
        ensure(r.first==end && r.second>r.first,"Non-contiguous expert data");
        end=r.second;
    }
    ensure(ranges.size()==120 && end==expert_end,"Unexpected expert coverage");
}
struct Advice {
    const Target identity;
    const bool experts;
    const Regions original,requested;
    Advice(const ShardGuard &guard,const char *first,const llama_model *model,bool only_experts):
        identity(identify(guard,first)),experts(only_experts),original(read_proc(identity,false)),
        requested(select(original,identity,experts)) {
        anchors(model,original);
        auto before=read_proc(identity,true);
        ensure(before==original,"Maps and smaps disagree before advice");
        for (const auto &area:before) ensure(!area.random,"First shard already has rr before experiment");
        // Keep the original eager constructor for the prefill baseline.
        // The delayed build checks the same ranges once more at the switch.
#ifdef EXPERT_AFTER_PREFILL
    }
    __attribute__((always_inline)) void apply() const {
        ensure(read_proc(identity,false)==original,"First-shard maps changed during prefill");
        auto before=read_proc(identity,true);
        ensure(before==original,"Maps and smaps disagree after prefill");
        for (const auto &a:before) ensure(!a.random,"Expert rr already active before switch");
#endif
        for (const auto &a:requested) {
            ensure(!madvise(reinterpret_cast<void *>(uintptr_t(a.low)),size_t(a.high-a.low),MADV_RANDOM),
                   "First-shard MADV_RANDOM failed");
        }
        verify();
        std::fprintf(stderr,"PASS first_read_advice=random scope=%s vmas_before=%zu calls=%zu mapped_bytes=%llu advised_bytes=%llu vmflags_rr=verified expert_tensors=120\n",
            experts?"experts":"first-shard",original.size(),requested.size(),
            (unsigned long long)span(original),(unsigned long long)span(requested));
    }
    void verify() const {
        auto after=read_proc(identity,true);
        ensure(read_proc(identity,false)==after && span(after)==span(original),"First-shard maps changed");
        confirm(after,requested,identity,experts);
    }
};
} // namespace first_shard
