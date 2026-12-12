#pragma once
#include "llama-model.h"
#include <array>
#include <cstdio>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

// Observe the eight selected indices before expert compute. Page residency
// is per token in a CPU pass, not a measurement of bytes read from storage.
struct ExpertWatch {
    struct Layer {
        const ggml_tensor *w[3]{};
    };
    Layer layers[40]{};
    const long page = sysconf(_SC_PAGESIZE);
    bool valid = true;

    bool attach(const llama_model *model, const char *path) {
        struct stat st{};
        if (page < 4096 || (page & (page-1)) || stat(path,&st) ||
                (st.st_uid != geteuid() && access(path,W_OK) != 0)) return false;
        for (int il=0; il<40; ++il) {
            int i = 0;
            for (auto kind : {"gate","up","down"}) {
                char name[128];
                std::snprintf(name,sizeof name,"blk.%d.ffn_%s_exps.weight",il,kind);
                const auto *w = model->get_tensor(name);
                if (!w || !w->data || !w->buffer || !ggml_backend_buffer_is_host(w->buffer) ||
                        w->ne[2] != 256 || !ggml_is_contiguous(w) || !w->nb[2]) return false;
                layers[il].w[i++] = w;
            }
        }
        FILE *f = std::fopen("/proc/self/maps","r");
        if (!f) return false;
        int covered = 0;
        char line[1536];
        while (std::fgets(line, sizeof line,f)) {
            unsigned long lo,hi,off,inode;
            unsigned maj,min;
            char perm[5]{};
            if (std::sscanf(line,"%lx-%lx %4s %lx %x:%x %lu",&lo,&hi,perm,&off,&maj,&min,&inode) != 7 ||
                maj != major(st.st_dev) || min != minor(st.st_dev) || inode != st.st_ino ||
                std::strcmp(perm,"r--s")) continue;
            for (auto &l : layers) for (const auto *w : l.w) {
                const uintptr_t p = reinterpret_cast<uintptr_t>(w->data);
                if (p>=lo && p+ggml_nbytes(w)<=hi) ++covered;
            }
        }
        std::fclose(f);
        return covered == 120;
    }
    bool pages=false, need_output=false;
    FILE *out=nullptr;
    unsigned turn=0, base=0, n=0, seen[40]{};
    void begin(unsigned t, unsigned p, unsigned nt, bool output) {
        turn=t;
        base=p;
        n=nt;
        need_output=output;
        std::fill_n(seen,40,0u);
    }
    bool resident(const Layer &layer, const int32_t *ids, int &requested, int &absent) {
        // Avoid counting boundary pages twice for two adjacent experts.
        std::pair<uintptr_t,uintptr_t> ranges[24];
        size_t used=0;
        const uintptr_t mask=uintptr_t(page)-1;
        for (const auto *w:layer.w) {
            for (int k=0;k<8;++k) {
                uintptr_t lo=reinterpret_cast<uintptr_t>(w->data)+size_t(ids[k])*w->nb[2];
                ranges[used++]={lo & ~mask,(lo+w->nb[2]+mask) & ~mask};
            }
        }
        std::sort(ranges,ranges+used);
        uintptr_t last=0;
        for (auto r:ranges) {
            uintptr_t lo=std::max(last,r.first),end=r.second;
            if (end<=lo) continue;
            unsigned char state[256];
            size_t n_pages=(end-lo)/page;
            if (n_pages>sizeof state || mincore(reinterpret_cast<void *>(lo),end-lo,state)) return false;
            requested+=int(n_pages);
            for (size_t j=0;j<n_pages;++j) absent+=!(state[j]&1);
            last=end;
        }
        return true;
    }
    bool inspect(int il, ggml_tensor *t) {
        if (t->type!=GGML_TYPE_I32 || t->op!=GGML_OP_ARGSORT || t->ne[0]!=256 || t->ne[1]<0 ||
            t->ne[1]>256 || t->ne[2]!=1 || t->ne[3]!=1 || t->nb[0]!=4) return false;
        if (seen[il]+t->ne[1]>(il==39?unsigned(need_output):n)) return false;
        for (int64_t i=0;i<t->ne[1];++i) {
            int32_t ids[8]{};
            ggml_backend_tensor_get(t,ids,size_t(i)*t->nb[1],sizeof ids);
            bool unique[256]{};
            for (int id:ids) {
                if (id<0 || id>=256 || unique[id]) return false;
                unique[id]=true;
            }
            int requested=0, absent=0;
            if (pages && !resident(layers[il],ids,requested,absent)) pages=false;
            ++seen[il];
            unsigned pos=base+(il==39?n:seen[il])-1;
            if (std::fprintf(out,"X turn=%u pos=%u layer=%d ids=%d,%d,%d,%d,%d,%d,%d,%d pages=%d absent_pages=%d\n",
                             turn,pos,il,ids[0],ids[1],ids[2],ids[3],ids[4],ids[5],ids[6],ids[7],
                             pages?requested:-1,pages?absent:-1)<0) return false;
        }
        return true;
    }
    static bool observe(ggml_tensor *t, bool ask, void *opaque) {
        auto &self=*static_cast<ExpertWatch *>(opaque);
        const char *name=ggml_get_name(t);
        constexpr char tag[]="ffn_moe_argsort-";
        if (std::strncmp(name,tag,sizeof tag-1)) return !ask;
        name+=sizeof tag-1;
        if (!*name || std::strspn(name,"0123456789")!=std::strlen(name)) return !ask;
        int il=std::atoi(name);
        if (il<0 || il>=40) return !ask;
        if (ask) return true;
        self.valid &= self.inspect(il,t);
        return true;
    }
    bool finish() const {
        if (!valid || !n || !turn || !out || std::ferror(out)) return false;
        for (int il=0;il<39;++il) if (seen[il]!=n) return false;
        // The final FFN is cropped to output rows by qwen4exp before routing.
        return seen[39]==unsigned(need_output);
    }
};
