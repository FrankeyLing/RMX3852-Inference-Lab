#pragma once
#include "row_api.h"
#include <array>
#include <cmath>
#include <ctime>
#include <dlfcn.h>
#include <signal.h>
#include <sys/resource.h>
#ifdef EXPERT_TRACE
#include "expert_watch.hpp"
#endif

static FILE *wire = nullptr;
static unsigned long long stamp() {
    timespec ts{};
    check(clock_gettime(CLOCK_MONOTONIC, &ts) == 0, "Monotonic clock unavailable");
    return 1000000ull * ts.tv_sec + ts.tv_nsec/1000;
}
static unsigned decimal(const char *s, unsigned lo, unsigned hi) {
    check(*s && strspn(s,"0123456789")==strlen(s),"Expected unsigned decimal");
    unsigned long v = strtoul(s,nullptr,10);
    check(v>=lo && v<=hi,"Argument outside range");
    return unsigned(v);
}
struct Request {
    bool stream = false, verify = false, cpu = true;
    unsigned layers = 0, threads = 0, batch = 0, micro = 0;
    void parse(char **a) {
        stream = true;
        verify = !strcmp(a[2],"stream-verify");
        check(verify || !strcmp(a[2],"stream-time"),"Expected stream-verify or stream-time");
        cpu = !strcmp(a[4],"CPU");
        check(cpu || !strcmp(a[4],"HTP0"),"Expected CPU or HTP0");
        layers = decimal(a[5],cpu?0:1,cpu?0:40);
        threads = decimal(a[6],1,8);
        batch = decimal(a[7],32,256);
        micro = decimal(a[8],1,batch);
    }
};
struct Frames {
    static constexpr unsigned window = 4096;
    unsigned turn=0, pos=0, steps=0, n=0;
    q4_row_stats rows{};
    char data[65536]{};
    llama_token ids[window]{};
    bool next(const llama_vocab *vocab) {
        char line[96]{}, length[8]{}, maxgen[8]{};
        if (!fgets(line,sizeof line,stdin)) {
            check(feof(stdin),"Input error");
            return false;
        }
        if (!strcmp(line,"Q\n")) return false;
        int used=0;
        check(sscanf(line,"S %7[0-9] %7[0-9]%n",length,maxgen,&used)==2 &&
              !strcmp(line+used,"\n") && used==int(strlen(length)+strlen(maxgen)+3) &&
              line[1]==' ' && line[2+strlen(length)]==' ',"Bad frame header: S BYTES LIMIT followed by LF");
        unsigned bytes = decimal(length,1,sizeof data);
        steps = decimal(maxgen,0,window-1);
        check(fread(data,1,bytes,stdin)==bytes && !memchr(data,0,bytes),"Bad or truncated input");
        int count = llama_tokenize(vocab,data,bytes,ids,window,false,true);
        check(count>0 && count<=int(window) && pos+unsigned(count)+steps<=window,"Turn exceeds 4096 tokens");
        n = unsigned(count);
        ++turn;
        return true;
    }
    void sample(const llama_model *model, const Request &req) {
        check(!warnings,"Prefetch error");
#ifdef FIXED_RUNTIME
        check(q4_ple_snapshot(model,&rows) && rows.configured && rows.capacity==4096 && rows.row_size==72 &&
              rows.tokens==pos && rows.hits+rows.misses==pos*16 && rows.verify==req.verify &&
              !rows.advice_errors && rows.verified_rows==(req.verify?pos*16:0),"Inconsistent row counters");
#endif
        struct rusage usage{};
        check(!getrusage(RUSAGE_SELF,&usage),"Process counters unavailable");
        fprintf(wire," turn=%u pos=%u read_bytes=%llu hwm_kib=%llu majflt=%ld minflt=%ld",turn,pos,
            (unsigned long long)counter("/proc/self/io","read_bytes:"),
            (unsigned long long)counter("/proc/self/status","VmHWM:"),usage.ru_majflt,usage.ru_minflt);
#ifdef FIXED_RUNTIME
        fprintf(wire," batches=%llu tokens=%llu hits=%llu misses=%llu evictions=%llu verified_rows=%llu prefetched_rows=%llu advice_ranges=%llu advice_bytes=%llu",
            (unsigned long long)rows.batches,(unsigned long long)rows.tokens,(unsigned long long)rows.hits,
            (unsigned long long)rows.misses,(unsigned long long)rows.evictions,(unsigned long long)rows.verified_rows,
            (unsigned long long)rows.prefetched_rows,(unsigned long long)rows.advice_ranges,(unsigned long long)rows.advice_bytes);
#else
        fputs(" batches=-1 tokens=-1 hits=-1 misses=-1 evictions=-1 verified_rows=-1 prefetched_rows=-1 advice_ranges=-1 advice_bytes=-1",wire);
#endif
        check(fputc('\n',wire)!=EOF && !fflush(wire) && !ferror(wire),"Protocol write failed");
    }
};

static void infer(llama_model *model, const Request &req, const char *first, const char *second,
                  uint64_t limit, uint64_t rss, uint64_t start, uint64_t io0) {
    auto state = std::make_unique<Frames>();
    Frames &s = *state;
    const auto *vocab = llama_model_get_vocab(model);
    check(vocab && llama_vocab_eos(vocab)==248046 && llama_vocab_is_eog(vocab,248046) &&
          !strcmp(llama_vocab_get_text(vocab,248046),"<|im_end|>"),"Unexpected EOS token");
    int count = llama_vocab_n_tokens(vocab);
    check(count>248069,"Unsupported vocabulary");
#ifdef FIXED_RUNTIME
    check(q4_ple_configure(model,second,req.verify,limit)==1,"Cannot configure cache");
    check(q4_ple_snapshot(model,&s.rows)==1 && s.rows.capacity==4096 && !s.rows.batches && !s.rows.tokens,
          "Bad initial row cache");
#endif
    auto cp = llama_context_default_params();
    cp.ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT;
    cp.n_ctx = Frames::window;
    cp.n_batch = req.batch;
    cp.n_ubatch = req.micro;
    cp.n_threads = cp.n_threads_batch = int(req.threads);
    cp.n_seq_max = 1;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = 1;
    cp.swa_full = false;
    cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.no_perf = false;
    cp.offload_kqv = !req.cpu;
    cp.op_offload = false;
    cp.moe_cache_size = 0;
    cp.moe_cache_cpu_share = 0;
    cp.cb_eval = nullptr;
    cp.cb_eval_user_data = nullptr;
    int diagnostic = 0, observe_pages = 0;
#ifdef EXPERT_TRACE
    ExpertWatch observer;
    diagnostic = 1;
    observe_pages = req.cpu && observer.attach(model,first);
    observer.pages = observe_pages;
    observer.out = wire;
    cp.cb_eval = ExpertWatch::observe;
    cp.cb_eval_user_data = &observer;
#endif
    auto ctx = std::unique_ptr<llama_context,decltype(&llama_free)>(llama_init_from_model(model,cp),llama_free);
    check(ctx && llama_n_ctx_seq(ctx.get())==Frames::window && llama_n_batch(ctx.get())==req.batch &&
          llama_n_ubatch(ctx.get())==req.micro,"Context, batch, or microbatch mismatch");
    auto mem = llama_get_memory(ctx.get());
    auto batch = std::unique_ptr<llama_batch_ext,decltype(&llama_batch_ext_free)>(
        llama_batch_ext_init(ctx.get()),llama_batch_ext_free);
    check(mem && batch && llama_memory_seq_pos_max(mem,0)<0,"Invalid initial memory");
    auto decode = [&](const llama_token *ids, unsigned n, bool output) {
        llama_batch_ext_clear(batch.get());
        for (unsigned i=0; i<n; ++i) {
            const llama_pos p = llama_pos(s.pos+i);
            int k = llama_batch_ext_add_token(batch.get(), 0, ids[i]);
            check(k==int(i) && llama_batch_ext_set_pos(batch.get(),k,&p) &&
                  llama_batch_ext_set_output_logits(batch.get(),k,output && i==n-1),"Batch initialization failed");
        }
#ifdef EXPERT_TRACE
        observer.begin(s.turn,s.pos,n,output);
#endif
        check(!llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch.get()),"Decoder failed");
        s.pos += n;
#ifdef EXPERT_TRACE
        check(observer.finish(),"Incomplete expert trace");
#endif
    };
    auto sync = [&](){
        llama_synchronize(ctx.get());
        check(llama_memory_seq_pos_max(mem,0)==int(s.pos)-1,"Sequence did not retain committed tokens");
    };
    auto ready=stamp();
    fprintf(wire,"R us=%llu load_us=%llu load_read_bytes=%llu table_rss_kib=%llu skip_tensors=%u skip_bytes=%llu ctx=%u device=%s layers=%u threads=%u batch=%u ubatch=%u fixed=%d verify=%d capacity=%llu workspace_bytes=%llu diag=%d pages=%d page_size=%ld",
        ready,(unsigned long long)(ready-start),(unsigned long long)(counter("/proc/self/io","read_bytes:")-io0),
        (unsigned long long)rss,skipped.load(),(unsigned long long)skipped_bytes.load(),Frames::window,req.cpu?"CPU":"HTP0",
        req.layers,req.threads,req.batch,req.micro,int(s.rows.capacity!=0),int(req.verify),
        (unsigned long long)s.rows.capacity,(unsigned long long)s.rows.workspace_bytes,diagnostic,observe_pages,sysconf(_SC_PAGESIZE));
    s.sample(model,req);
    char piece[8192]{}, hex[2*sizeof piece+1]{};
    constexpr char digits[] = "0123456789abcdef";
    while (s.next(vocab)) {
        auto t0 = stamp();
        fprintf(wire,"B us=%llu input=%u limit=%u",t0,s.n,s.steps);
        s.sample(model,req);
        for (unsigned done=0; done<s.n;) {
            unsigned n = std::min(req.batch,s.n-done);
            decode(s.ids+done,n,done+n==s.n && s.steps>0);
            sync();
            done+=n;
            auto now = stamp();
            fprintf(wire,"P us=%llu prefill_us=%llu input=%u done=%u n=%u",now,now-t0,s.n,done,n);
            s.sample(model,req);
        }
        unsigned generated=0;
        bool eog=false;
        int last_id=-1;
        unsigned long long first_us=0,last_us=0;
        while (generated<s.steps && !eog) {
            const float *scores=llama_get_logits_ith(ctx.get(),-1);
            check(scores,"Missing logits");
            llama_token best=0;
            for (int i=0; i<count; ++i) {
                check(!std::isnan(scores[i]),"NaN in logits");
                if (scores[i]>scores[best]) best=i;
            }
            check(std::isfinite(scores[best]),"Missing valid prediction");
            auto now=stamp();
            if (!generated) first_us=now-t0;
            ++generated;
            last_us=now-t0;
            last_id=best;
            eog=llama_vocab_is_eog(vocab,best);
            int len=llama_token_to_piece(vocab,best,piece,sizeof piece,0,true);
            check(len>=0 && len<=int(sizeof piece),"Token piece is too long");
            for (int i=0; i<len; ++i) {
                unsigned b=static_cast<unsigned char>(piece[i]);
                hex[2*i]=digits[b>>4];
                hex[2*i+1]=digits[b&15];
            }
            hex[2*len]=0;
            uint64_t hash=0;
            if (req.verify) {
                hash=UINT64_C(14695981039346656037);
                auto data=reinterpret_cast<const uint8_t *>(scores);
                for (size_t i=0;i<sizeof(float)*size_t(count);++i) hash=(hash^data[i])*UINT64_C(1099511628211);
            }
            fprintf(wire,"T us=%llu elapsed_us=%llu index=%u id=%d hex=%s eog=%d logits_fnv64=%016llx",
                    now,last_us,generated,best,len?hex:"-",int(eog),(unsigned long long)hash);
            s.sample(model,req);
            // Persist the terminal token as well, even when no further prediction is requested.
            decode(&best,1,generated<s.steps && !eog);
        }
        sync();
        auto now=stamp();
        fprintf(wire,"D us=%llu total_us=%llu first_us=%llu last_us=%llu generated=%u last_id=%d input=%u reason=%s committed=1",
            now,now-t0,first_us,last_us,generated,last_id,s.n,eog?"eog":generated?"limit":"prefill");
        s.sample(model,req);
    }
}
