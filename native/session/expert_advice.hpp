#pragma once
#include "expert_regions.hpp"
#include "mapped_file.hpp"
#include "llama-model.h"
#include <chrono>
#include <limits.h>
#include <fstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

namespace first_shard {
static_assert(cb_policy::models[cb_policy::flash_id].size==file_end && sizeof(void*)==8,"Unexpected first split or address width");
inline Target identify(const struct stat (&files)[2],int descriptor,const char *first) {
    struct stat current{},held{};
    const auto &st=files[0];
    char resolved[PATH_MAX];
    ensure(realpath(first,resolved) && !lstat(first,&current) && !fstat(descriptor,&held),
           "Cannot resolve first-shard name");
    for(const auto *s:{&current,&held}) {
        ensure(S_ISREG(s->st_mode) && s->st_size==st.st_size && u64(s->st_size)==file_end &&
               s->st_ino==st.st_ino && s->st_dev==st.st_dev,"First-shard file changed after lock");
    }
    ensure(st.st_ino!=files[1].st_ino || st.st_dev!=files[1].st_dev,"Shards alias each other");
    std::string name(resolved);
    ensure(name.substr(name.find_last_of('/')+1)==cb_policy::models[cb_policy::flash_id].file,"Unexpected first-shard basename");
    cb_mapping::Key key{};
    ensure(cb_mapping::identify(first,st,key),"Cannot validate the file mapping identity");
    return {name,u64(st.st_ino),key.device_major,key.device_minor,u64(sysconf(_SC_PAGESIZE))};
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

// Advice is a property of the mapping, not of a chat or a context window.
struct Advice {
    using Clock=std::chrono::steady_clock;
    static_assert(CB_EXPERT_ADVICE>=0 && CB_EXPERT_ADVICE<=2,"Invalid expert advice setting");
    Schedule state{static_cast<Mode>(CB_EXPERT_ADVICE)};
    Target identity{};
    Regions original,requested;
    u64 setup_us=0,load_switch_us=0,turn_switch_us=0;

    static u64 elapsed(Clock::time_point t) {
        return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-t).count();
    }
    void verify(bool enabled) const {
        const auto actual=read_proc(identity,true);
        ensure(read_proc(identity,false)==actual && span(actual)==span(original),
               "First-shard maps changed");
        if (enabled) {
            confirm(actual,requested,identity);
        } else {
            ensure(actual==original,"First-shard mapping differs before advice");
            for (const auto &r:actual) ensure(!r.random,"Unexpected random-read flag before advice");
        }
    }
    // Called only after the pre-switch map and every target interval are checked.
    u64 enable() const {
        if constexpr (CB_EXPERT_ADVICE==0) throw Failure("Advice is disabled in this build");
        const auto start=Clock::now();
        for (const auto &a:requested)
            ensure(!madvise(reinterpret_cast<void *>(uintptr_t(a.low)),size_t(a.high-a.low),MADV_RANDOM),
                   "First-shard expert MADV_RANDOM failed");
        verify(true);
        return elapsed(start);
    }
    void prepare(const struct stat (&files)[2],int descriptor,const char *first,const llama_model *model) {
        const auto start=Clock::now();
        identity=identify(files,descriptor,first);
        original=read_proc(identity,false);
        requested=select(original,identity);
        ensure(span(requested)==identity.up(expert_end)-identity.down(expert_start),
               "Unexpected target length");
        anchors(model,original);
        verify(false);
        state.load([this]{load_switch_us=enable();});
        setup_us=elapsed(start);
    }
    void start() {
        state.start();
        turn_switch_us=0;
    }
    void finish_prefill() {
        state.finish_prefill([this]{
            const auto start=Clock::now();
            verify(false);
            enable();
            turn_switch_us=elapsed(start);
        });
    }
    std::string mode() const {
        return std::string(",\"expert_advice\":\"")+state.name()+"\"";
    }
    std::string ready() const {
        using std::to_string;
        return mode()+",\"expert_tensors\":120,\"expert_page\":"+to_string(identity.page)+
            ",\"expert_offset\":"+to_string(requested.front().offset)+
            ",\"expert_target_bytes\":"+to_string(span(requested))+
            ",\"expert_load_rr_bytes\":"+to_string(state.mode==Mode::Before?span(requested):0)+
            ",\"expert_load_switch_us\":"+to_string(load_switch_us)+
            ",\"expert_setup_us\":"+to_string(setup_us);
    }
    std::string report() const {
        using std::to_string;
        const auto start=Clock::now();
        verify(state.active);
        const auto us=elapsed(start);
        return mode()+",\"expert_prefill_random\":"+to_string(int(state.prefill_active))+
            ",\"expert_decode_random\":"+to_string(int(state.active))+
            ",\"expert_rr_bytes\":"+to_string(state.active?span(requested):0)+
            ",\"expert_switch_us\":"+to_string(turn_switch_us)+
            ",\"expert_verify_us\":"+to_string(us);
    }
};
} // namespace first_shard
