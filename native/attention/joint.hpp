#pragma once
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#ifndef CB_CONTROL_ONLY
#include "stream_attn.hpp"
#endif

namespace cb_joint {
using Clock=std::chrono::steady_clock;
using Point=Clock::time_point;
inline double dt(Point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
class Engine {
    // Only single-sequence one-token decode is supported. All physical rows
    // must form a contiguous prefix with zero mask and -infinity padding.
    static constexpr int layers=6,cap=65536,stride=544;
#ifndef CB_CONTROL_ONLY
    cb::StreamAttention a;
#endif
    int mode,expected=0,il=0,steps=0,resets=0,updates=0,previous=0,minimum=4096,step_rows=0;
    const ggml_tensor *current_mask=nullptr;
    struct Tail { uint8_t k[stride],v[stride]; };
    std::array<Tail,layers> tails{};
    bool reported=false;
    bool verify=false,started=false,failed=false;
    std::array<const void*,layers> keys{},values{};
    std::array<uint16_t,cap> mask{};
    std::array<float,2048> query{},out{},gold{};
    std::vector<uint8_t> kbuf,vbuf;
    void invalidate() {
        // No library load, GPU allocations or queue operations on this path.
        // The next eligible graph must reload all six layers, even if the
        // physical buffers were recycled at the exact same addresses.
        previous=0;
        keys.fill(nullptr);values.fill(nullptr);
    }
    double sync_ms=0,cache_ms=0,run_ms=0,submit_ms=0,check_ms=0,max_rel=0;
    bool fail(const char *what){
        fprintf(stderr,"joint error=%s layer=%d step=%d\n",what,il,steps);
        failed=true;
        return false;
    }
#ifdef CB_JOINT_GOLD
    bool compare_real(ggml_tensor *k,ggml_tensor *v,int n,float scale) {
        if(steps>=2)return true;
        const auto len=size_t(n)*stride;
        kbuf.resize(len);vbuf.resize(len);
        // Fetch the real physical bytes directly, independently of the
        // resident GPU shadow (including on the incremental-update step).
        ggml_backend_tensor_get(k,kbuf.data(),0,len);
        ggml_backend_tensor_get(v,vbuf.data(),0,len);
        std::vector<double> scores(n);
        auto unpack=[](const uint8_t *p,double *dst) {
            for(int blk=0;blk<4;++blk){
                _Float16 d;
                memcpy(&d,p+blk*34,2);
                for(int j=0;j<32;++j)
                    dst[blk*32+j]=double(d)*int8_t(p[blk*34+j+2]);
            }
        };
        double gpu_sum=0,htp_sum=0,norm=0,peak=0;
        for(int head=8;head<16;++head){
            const int off=(head/4)*136;
            double x[128],numerator[128]={},maximum=-INFINITY,den=0;
            for(int row=0;row<n;++row){
                unpack(kbuf.data()+size_t(row)*stride+off,x);
                double dot=0;
                for(int d=0;d<128;++d)dot+=x[d]*query[head*128+d];
                scores[row]=dot*scale;
                maximum=std::max(maximum,scores[row]);
            }
            for(int row=0;row<n;++row){
                unpack(vbuf.data()+size_t(row)*stride+off,x);
                const double w=std::exp(scores[row]-maximum);
                den+=w;
                for(int d=0;d<128;++d)numerator[d]+=w*x[d];
            }
            if(!std::isfinite(den)||den<1)return fail("invalid double reference");
            for(int d=0;d<128;++d){
                const double ref=numerator[d]/den;
                const double dg=double(out[head*128+d])-ref;
                const double dh=double(gold[head*128+d])-ref;
                gpu_sum+=dg*dg;htp_sum+=dh*dh;norm+=ref*ref;
                peak=std::max(peak,std::abs(dg));
            }
        }
        if(!(norm>0))return fail("empty double reference");
        const double gpu_rel=std::sqrt(gpu_sum/norm),htp_rel=std::sqrt(htp_sum/norm);
        fprintf(stderr,"joint double step=%d layer=%d valid=%d samples=1024 gpu_rel_l2=%.9g htp_rel_l2=%.9g gpu_abs=%.9g\n",
                steps+1,il,n,gpu_rel,htp_rel,peak);
        return gpu_rel<.001||fail("GPU disagrees with double reference");
    }
#endif
#ifndef CB_CONTROL_ONLY
    bool gpu(bool ok){return ok||fail(a.error());}
#endif
    bool match(const ggml_tensor *t) const {
        if(t->op!=GGML_OP_FLASH_ATTN_EXT)return false;
        auto *q=t->src[0],*k=t->src[1];
        return q&&k&&q->ne[0]==128&&q->ne[1]==1&&q->ne[2]==16&&q->ne[3]==1&&
               k->ne[0]==128&&k->ne[1]>=minimum&&k->ne[2]==4&&k->ne[3]==1;
    }
    static bool run(ggml_backend_t b,ggml_cgraph *g,int start,int end,bool sync) {
        if(start==end) {if(sync)ggml_backend_synchronize(b);return true;}
        auto view=ggml_graph_view(g,start,end);
        // A nonzero UID may reuse cached Hexagon nodes with the wrong
        // extents, pointers or preceding subgraph. Always lower each slice.
        view.uid=0;
        auto result=ggml_backend_graph_compute_async(b,&view);
        if(sync||result!=GGML_STATUS_SUCCESS)ggml_backend_synchronize(b);
        return result==GGML_STATUS_SUCCESS;
    }
    bool attend(ggml_backend_t b,ggml_cgraph *g,int index){
        if(il>=layers)return fail("too many full attention nodes");
        auto *y=g->nodes[index],*q=y->src[0],*k=y->src[1],*v=y->src[2],*m=y->src[3];
        const int64_t n=k->ne[1];
        const auto pre=Clock::now();
        if(!v||!m||n>cap||n%256||q->type!=GGML_TYPE_F32||y->type!=GGML_TYPE_F32||
           m->type!=GGML_TYPE_F16||m->ne[0]!=n||m->ne[1]!=1||m->ne[2]!=1||m->ne[3]!=1||
           m->nb[0]!=2||q->nb[0]!=4||q->nb[2]!=512||y->ne[0]!=128||y->ne[1]!=16||
           y->ne[2]!=1||y->ne[3]!=1||!ggml_is_contiguous(y)||y->src[4]||y->src[5]||y->src[6]) {
            fprintf(stderr,"joint shape n=%lld q.type=%d q.nb2=%zu y.type=%d m.type=%d m.ne=%lld,%lld,%lld,%lld\n",
               (long long)n,q->type,q->nb[2],y->type,m?int(m->type):-1,m?(long long)m->ne[0]:0,
               m?(long long)m->ne[1]:0,m?(long long)m->ne[2]:0,m?(long long)m->ne[3]:0);
            return fail("unsupported input shape");
        }
        for(auto *t:{k,v})if(t->type!=GGML_TYPE_Q8_0||t->ne[0]!=128||t->ne[1]!=n||
             t->ne[2]!=4||t->ne[3]!=1||t->nb[0]!=34||t->nb[1]!=stride||t->nb[2]!=136||
             ggml_nbytes(t)<size_t(n)*stride) {
            fprintf(stderr,"joint kv.type=%d nb=%zu,%zu,%zu bytes=%zu\n",t->type,t->nb[0],t->nb[1],t->nb[2],ggml_nbytes(t));
            return fail("unsupported KV stride");
        }
        float op[3];memcpy(op,y->op_params,sizeof(op));
        if(!std::isfinite(op[0])||op[0]<=0||op[1]!=0||op[2]!=0)return fail("unsupported scale or bias");
        // k->ne[1] includes padding. Inspect the evaluated mask before touching
        // the OpenCL runtime. Share a mask read only for the same tensor node
        // during this one graph invocation, never across graph executions.
        int real=step_rows;
        if(m!=current_mask) {
            ggml_backend_tensor_get(m,mask.data(),0,n*2);
            real=int(n);
            while(real>0&&mask[real-1]==0xfc00)--real;
            bool contiguous=real>0;
            for(int i=0;i<real;++i)if((mask[i]&0x7fff)!=0){contiguous=false;break;}
            if(real<minimum||!contiguous) {
                if(il)return fail("inconsistent layer masks");
                invalidate();expected=0;
                // The prefix has already completed. Run all remaining nodes
                // untouched, including this full attention operation.
                return run(b,g,index,g->n_nodes,false)||fail("HTP-only tail");
            }
            if(step_rows&&step_rows!=real)return fail("different visible KV lengths");
            step_rows=real;
            current_mask=m;
        }
        if(mode==2) {
            if(!run(b,g,index,index+1,true))return fail("full HTP control");
            run_ms+=dt(pre);++il;return true;
        }
#ifdef CB_CONTROL_ONLY
        return fail("control binary only supports CB_JOINT=0 or 2");
#else
        if(!started) {
            if(!gpu(a.init(cap,32,2)))return false;
            started=true;
        }
        ggml_backend_tensor_get(q,query.data(),0,8192);
        bool append=previous==real-1 && keys[il]==k->data && values[il]==v->data &&
                          a.has(il) && a.rows(il)==real-1;
        // One read per operand covers the preceding row and the newly added
        // row. Never treat a changed boundary, rewind or length jump as append.
        if(append){
            const size_t pos=size_t(real-2)*stride;
            ggml_backend_tensor_get(k,kbuf.data(),pos,2*stride);
            ggml_backend_tensor_get(v,vbuf.data(),pos,2*stride);
            append=!memcmp(tails[il].k,kbuf.data(),stride)&&!memcmp(tails[il].v,vbuf.data(),stride);
        }
        if(append){
            if(!gpu(a.update(il,real-1,kbuf.data()+stride,vbuf.data()+stride)))return false;
            ++updates;
        }else{
            const size_t len=size_t(real)*stride;
            if(kbuf.size()<len){kbuf.resize(len);vbuf.resize(len);}
            ggml_backend_tensor_get(k,kbuf.data(),0,len);
            ggml_backend_tensor_get(v,vbuf.data(),0,len);
            if(!gpu(a.reset(il,kbuf.data(),vbuf.data(),real,stride)))return false;
            keys[il]=k->data;values[il]=v->data;++resets;
        }
        const size_t tail=append?stride:size_t(real-1)*stride;
        memcpy(tails[il].k,kbuf.data()+tail,stride);memcpy(tails[il].v,vbuf.data()+tail,stride);
        if(il==layers-1)previous=real;
        cache_ms+=dt(pre);
        auto start=Clock::now();
        if(!gpu(a.begin(il,query.data(),mask.data(),int(n),op[0])))return false;
        submit_ms+=dt(start);
        // Preserve strides. The contiguous 8-head output occupies the first
        // 4096 bytes only. Keep metadata in force through the device fence.
        q->ne[2]=8;k->ne[2]=2;v->ne[2]=2;y->ne[1]=8;
        const bool ok=run(b,g,index,index+1,true);
        q->ne[2]=16;k->ne[2]=4;v->ne[2]=4;y->ne[1]=16;
        if(!gpu(a.finish(out.data())))return false;
        if(!ok)return fail("partial HTP dispatch");
        for(int j=1024;j<2048;j++)if(!std::isfinite(out[j]))return fail("nonfinite GPU output");
        if(verify){
            auto when=Clock::now();
            ggml_backend_tensor_get(y,out.data(),0,4096);
            if(!run(b,g,index,index+1,true))return fail("comparison dispatch");
            ggml_backend_tensor_get(y,gold.data(),0,8192);
            for(int half=0;half<2;++half) {
                double err=0,ref=0;
                for(int j=half*1024;j<half*1024+1024;++j){
                    if(!std::isfinite(out[j])||!std::isfinite(gold[j]))return fail("nonfinite comparison");
                    const double delta=double(out[j])-gold[j];
                    err+=delta*delta;ref+=double(gold[j])*gold[j];
                }
                const double rel=std::sqrt(err/(ref+1e-30));
                if(!half&&rel>.001)return fail("changed first half");
                if(half)max_rel=std::max(max_rel,rel);
            }
#ifdef CB_JOINT_GOLD
            if(!compare_real(k,v,real,op[0]))return false;
#endif
            ggml_backend_tensor_set(y,out.data(),0,4096);
            check_ms+=dt(when);
        }
        ggml_backend_tensor_set(y,out.data()+1024,4096,4096);
        run_ms+=dt(start);++il;
        return true;
#endif
    }
public:
    explicit Engine(int m):mode(m){
        if(const char *s=getenv("CB_JOINT_MIN")){
            if(!*s||strlen(s)>5||strspn(s,"0123456789")!=strlen(s)){
                fail("CB_JOINT_MIN must be an integer from 4096 to 65536");return;
            }
            minimum=atoi(s);
            if(minimum<4096||minimum>cap){
                fail("CB_JOINT_MIN out of range 4096..65536");return;
            }
        }
        const char *env=getenv("CB_JOINT_VERIFY");
        verify=env&&strcmp(env,"1")==0;
#ifdef CB_JOINT_GOLD
        verify=true;
#endif
        std::fprintf(stderr,"joint scheduled mode=%d min=%d verify=%d\n",mode,minimum,int(verify));
    }
    bool contains(ggml_cgraph *g) const {
        if(!expected)return false;
        for(int j=0;j<g->n_nodes;j++)if(match(g->nodes[j]))return true;
        return false;
    }
    template<class Scheduler,class Split> bool prepare(Scheduler sched,Split *splits) {
        if(failed)return false;
        il=expected=resets=updates=step_rows=0;
        current_mask=nullptr;
        sync_ms=cache_ms=run_ms=submit_ms=check_ms=max_rel=0;
        for(int i=0;i<sched->n_splits;++i){
            auto &g=splits[i].graph;
            for(int j=0;j<g.n_nodes;++j)if(match(g.nodes[j]))++expected;
        }
        // Every multi-token prefill, including a follow-up after prefix
        // reuse, invalidates resident rows before the next one-token graph.
        if(!expected){invalidate();return true;}
        if(expected!=layers||sched->callback_eval){
            fprintf(stderr,"joint matched=%d eval_callback=%d\n",expected,!!sched->callback_eval);
            return fail("unexpected scheduler layout");
        }
        return true;
    }
    bool compute(ggml_backend_t b,ggml_cgraph *g) {
        if(strncmp(ggml_backend_name(b),"HTP",3))return fail("attention not resident on HTP");
        int first=0;
        for(int j=0;j<g->n_nodes;j++)if(match(g->nodes[j])){
            const auto t=Clock::now();
            if(!run(b,g,first,j,true))return fail("prefix dispatch");
            sync_ms+=dt(t);
            if(!attend(b,g,j))return false;
            if(!expected)return true;
            first=j+1;
        }
        return run(b,g,first,g->n_nodes,false)||fail("tail dispatch");
    }
    bool finish(){
        if(!expected)return true;
        if(expected!=il)return fail("missing layer");
        ++steps;
        if(!reported) {
            std::fprintf(stderr,"joint active mode=%d layers=%d real=%d min=%d resets=%d\n",
                         mode,il,step_rows,minimum,resets);
            reported=true;
        }
        if(verify)
            fprintf(stderr,"joint mode=%d step=%d layers=%d real=%d resets=%d updates=%d prefix_ms=%.4f kv_ms=%.4f attention_ms=%.4f submit_ms=%.4f verify_ms=%.4f gpu_vs_htp_max_relative_l2=%.7g\n",
                mode,steps,il,previous,resets,updates,sync_ms,cache_ms,run_ms,submit_ms,check_ms,max_rel);
        return true;
    }
};
} // namespace cb_joint
