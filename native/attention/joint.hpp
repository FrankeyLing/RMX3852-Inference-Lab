#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "stream_attn.hpp"

namespace cb_joint {
using Clock=std::chrono::steady_clock;
inline double dt(Clock::time_point start){
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

class Engine {
    static constexpr int cap=65536, max_layers=64, max_packed=544, max_values=4096;
    struct Geometry { int dim,heads,kv; };
    // Full attention only. The narrower Gemma window layers have width 256.
    static constexpr Geometry shapes[]={
        {128,16,2}, {128,16,4}, {256,8,2}, {256,16,4},
        {256,16,4}, {512,8,2}, {128,32,8}
    };
    struct Cache {
        const void *k=nullptr,*v=nullptr;
        const ggml_tensor *k_root=nullptr,*v_root=nullptr;
        size_t ks[2]{},vs[2]{};
        uint8_t last_k[max_packed]{},last_v[max_packed]{};
        bool matches(const ggml_tensor *key,const ggml_tensor *value)const{
            return k==key->data && v==value->data && ks[0]==key->nb[1] && ks[1]==key->nb[2] &&
                   vs[0]==value->nb[1] && vs[1]==value->nb[2];
        }
        void remember(const ggml_tensor *key,const ggml_tensor *value) {
            k=key->data;v=value->data;
            k_root=key->view_src;v_root=value->view_src;
            ks[0]=key->nb[1];ks[1]=key->nb[2];vs[0]=value->nb[1];vs[1]=value->nb[2];
        }
    };
    cb::StreamAttention gpu;
    int mode,model=-1,capacity=0,minimum=0;
    int expected=0,il=0,steps=0,used=0,previous=0,step_rows=0;
    int resets=0,updates=0,slots=0,shared=0,skipped_cpu=0,skipped_window=0;
    int dim=0,heads=0,kv=0,half=0;
    size_t packed=0,head_bytes=0;
    bool verify=false,failed=false,reported=false,seen_cpu_only=false;
    const ggml_tensor *current_mask=nullptr;
    std::array<ggml_tensor*,max_layers> selected{};
    std::array<Cache,max_layers> history{};
    std::array<uint16_t,cap> mask{};
    std::array<float,max_values> query{},out{},gold{};
    std::vector<uint8_t> kbuf,vbuf;
    double sync_ms=0,cache_ms=0,run_ms=0,submit_ms=0,check_ms=0,max_rel=0,max_first=0;
    bool fail(const char *what){
        std::fprintf(stderr,"joint error=%s model=%d layer=%d step=%d\n",what,model,il,steps);
        failed=true;used=0;return false;
    }
    bool parameter(const char *name,int low,int high,int &dest){
        const char *s=std::getenv(name);
        if(!s)return fail(name);
        if(!*s||std::strlen(s)>5||std::strspn(s,"0123456789")!=std::strlen(s))return fail(name);
        const int value=std::atoi(s);
        if(value<low||value>high)return fail(name);
        dest=value;
        return true;
    }
    void invalidate(){
        previous=0;
        for(auto &entry:history)entry.k=entry.v=nullptr;
    }
    static bool run(ggml_backend_t b,ggml_cgraph *g,int start,int end,bool sync){
        if(start==end){if(sync)ggml_backend_synchronize(b);return true;}
        auto view=ggml_graph_view(g,start,end);
        // Never reuse a cached Hexagon descriptor after changing extents.
        view.uid=0;
        auto result=ggml_backend_graph_compute_async(b,&view);
        if(sync||result!=GGML_STATUS_SUCCESS)ggml_backend_synchronize(b);
        return result==GGML_STATUS_SUCCESS;
    }
    bool window(const ggml_tensor *k,int ordinal,int total)const{
        if(model==5)return k->ne[0]==256;
        if(model!=1)return false;
        // LFM3 has eleven attention operators, alternating six full and
        // five local layers. This stays unambiguous at a 256-row threshold.
        if(total==11)return (ordinal&1)!=0;
        const char *name=k->view_src?k->view_src->name:k->name;
        const char *suffix=std::strstr(name,"k_l");
        if(suffix&&suffix[3]>='0'&&suffix[3]<='9'){
            const int index=std::atoi(suffix+3);
            return index>0&&index%4==0;
        }
        return false;
    }
    // Read only the trailing KV channels. Interleaved rows and head-major
    // layouts use different strides. Source bytes never include row padding.
    void gather(ggml_tensor *t,int first,int count,uint8_t *dest)const{
        const int groups=kv==1?1:kv/2;
        const size_t base=size_t(first)*t->nb[1]+size_t(kv-groups)*t->nb[2];
        if(t->nb[2]==head_bytes||groups==1){
            ggml_backend_tensor_get_2d(t,dest,base,packed,count,t->nb[1],packed);
        }else{
            for(int h=0;h<groups;++h)
                ggml_backend_tensor_get_2d(t,dest+h*head_bytes,base+h*t->nb[2],head_bytes,
                                           count,t->nb[1],packed);
        }
    }
    int lookup(ggml_tensor *k,ggml_tensor *v,int real) {
        // Gemma reuses the same persistent keys across several layers.
        // Do not merge unrelated temporary tensors merely sharing addresses.
        if(model==5&&k->view_src&&v->view_src){
            for(int i=0;i<slots;++i){
                const auto &c=history[i];
                if(c.k_root==k->view_src&&c.v_root==v->view_src&&c.matches(k,v)&&gpu.rows(i)==real){
                    ++shared;return i;
                }
            }
        }
        const int id=slots++;
        auto &c=history[id];
        bool append=real>1&&previous==real-1&&c.matches(k,v)&&gpu.rows(id)==real-1;
        if(append){
            gather(k,real-2,2,kbuf.data());gather(v,real-2,2,vbuf.data());
            append=!std::memcmp(c.last_k,kbuf.data(),packed)&&!std::memcmp(c.last_v,vbuf.data(),packed);
        }
        if(append){
            if(!gpu.update(id,real-1,kbuf.data()+packed,vbuf.data()+packed))return -1;
            ++updates;
        }else{
            const size_t len=size_t(real)*packed;
            if(kbuf.size()<len){kbuf.resize(len);vbuf.resize(len);}
            gather(k,0,real,kbuf.data());gather(v,0,real,vbuf.data());
            if(!gpu.reset(id,kbuf.data(),vbuf.data(),real))return -1;
            ++resets;
        }
        c.remember(k,v);
        const size_t tail=append?packed:size_t(real-1)*packed;
        std::memcpy(c.last_k,kbuf.data()+tail,packed);
        std::memcpy(c.last_v,vbuf.data()+tail,packed);
        return id;
    }
    // Independent check of the first GPU query against the original rows,
    // in double precision. This does not assume bitwise agreement with the
    // quantized Hexagon kernel or rely on the GPU's persistent shadow.
    bool check_reference(ggml_tensor *k,ggml_tensor *v,int n,float scale){
        const int head=kv==1?0:kv/2;
        auto read=[&](ggml_tensor *t,int row,double *x) {
            uint8_t bytes[544];
            ggml_backend_tensor_get(t,bytes,size_t(row)*t->nb[1]+head*t->nb[2],head_bytes);
            for(int b=0;b<dim/32;++b){
                ggml_fp16_t bits;
                std::memcpy(&bits,bytes+b*34,2);
                const double f=ggml_fp16_to_fp32(bits);
                for(int j=0;j<32;++j)x[b*32+j]=f*int8_t(bytes[b*34+2+j]);
            }
        };
        std::vector<double> scores(n);
        double maximum=-INFINITY,den=0,err=0,norm=0,peak=0,x[512],sum[512]{};
        for(int i=0;i<n;++i){
            read(k,i,x);
            double dot=0;
            for(int j=0;j<dim;++j)dot+=x[j]*query[half+j];
            maximum=std::max(maximum,scores[i]=dot*scale);
        }
        for(int i=0;i<n;++i){
            read(v,i,x);
            const double w=std::exp(scores[i]-maximum);den+=w;
            for(int j=0;j<dim;++j)sum[j]+=w*x[j];
        }
        for(int j=0;j<dim;++j){
            const double ref=sum[j]/den,delta=out[half+j]-ref;
            norm+=ref*ref;err+=delta*delta;peak=std::max(peak,std::abs(delta));
        }
        const double rel=std::sqrt(err/(norm+1e-30));
        std::fprintf(stderr,"joint reference model=%d step=%d rows=%d head=%d dim=%d relative_l2=%.8g max_abs=%.8g\n",
                     model,steps+1,n,heads/2,dim,rel,peak);
        return (std::isfinite(rel)&&(rel<.001||peak<.00001))||fail("GPU disagrees with double reference");
    }
    bool attend(ggml_backend_t b,ggml_cgraph *g,int index){
        auto *y=g->nodes[index],*q=y->src[0],*k=y->src[1],*v=y->src[2],*m=y->src[3];
        const auto pre=Clock::now();
        const int n=int(k->ne[1]);
        if(!v||!m||n<1||n>cap||q->type!=GGML_TYPE_F32||y->type!=GGML_TYPE_F32||
           m->type!=GGML_TYPE_F16||m->ne[0]!=n||m->ne[1]!=1||m->ne[2]!=1||m->ne[3]!=1||
           m->nb[0]!=2||q->nb[0]!=4||q->nb[2]<size_t(dim)*4||y->ne[0]!=dim||y->ne[1]!=heads||
           y->ne[2]!=1||y->ne[3]!=1||!ggml_is_contiguous(y)||y->src[4]||y->src[5]||y->src[6]){
            std::fprintf(stderr,"joint shape n=%d qtype=%d qstride=%zu ytype=%d mtype=%d\n",
                         n,int(q->type),q->nb[2],int(y->type),m?int(m->type):-1);
            return fail("unexpected attention operands");
        }
        for(auto *t:{k,v})if(t->type!=GGML_TYPE_Q8_0||t->ne[0]!=dim||t->ne[1]!=n||
             t->ne[2]!=kv||t->ne[3]!=1||t->nb[0]!=34||t->nb[1]<head_bytes||
             (kv>1&&t->nb[2]<head_bytes)||!t->data||
             ggml_nbytes(t)<size_t(n-1)*t->nb[1]+size_t(kv-1)*t->nb[2]+head_bytes){
            std::fprintf(stderr,"joint unsupported kvtype=%d nb=%zu,%zu,%zu\n",
                         int(t->type),t->nb[0],t->nb[1],t->nb[2]);
            return fail("invalid quantized KV layout");
        }
        float op[3];std::memcpy(op,y->op_params,sizeof(op));
        if(!std::isfinite(op[0])||op[0]<=0||op[1]!=0||op[2]!=0)return fail("unsupported scale or bias");
        int real=step_rows;
        if(m!=current_mask){
            ggml_backend_tensor_get(m,mask.data(),0,size_t(n)*2);
            real=n;
            while(real>0&&mask[real-1]==0xfc00)--real;
            for(int i=0;i<real;++i)if(mask[i]&0x7fff)return fail("non-contiguous global mask");
            if(real<minimum){
                if(il)return fail("inconsistent global masks");
                invalidate();expected=0;
                return run(b,g,index,g->n_nodes,false)||fail("unmodified graph tail");
            }
            if(real>capacity)return fail("CB_CONTEXT smaller than active context");
            if(step_rows&&step_rows!=real)return fail("different visible lengths");
            step_rows=real;current_mask=m;
        }
        if(mode==2){
            if(!run(b,g,index,index+1,true))return fail("HTP control");
            run_ms+=dt(pre);++il;return true;
        }
        if(!reported&&!il)
            std::fprintf(stderr,"joint layout model=%d q_stride=%zu kv_stride=%zu head_stride=%zu\n",
                         model,q->nb[2],k->nb[1],k->nb[2]);
        if(q->nb[2]==size_t(dim)*4)
            ggml_backend_tensor_get(q,query.data(),0,size_t(half)*8);
        else
            ggml_backend_tensor_get_2d(q,query.data(),0,size_t(dim)*4,heads,q->nb[2],size_t(dim)*4);
        const int slot=lookup(k,v,real);
        if(slot<0)return fail(gpu.error());
        cache_ms+=dt(pre);
        const auto start=Clock::now();
        if(!gpu.begin(slot,query.data(),mask.data(),n,op[0]))return fail(gpu.error());
        submit_ms+=dt(start);
        // Keep all original strides and memory addresses. The leading result
        // stays in its final location until the Hexagon fence completes.
        q->ne[2]=heads/2;k->ne[2]=v->ne[2]=kv==1?1:kv/2;y->ne[1]=heads/2;
        const bool supported=ggml_backend_supports_op(b,y);
        const bool ok=supported&&run(b,g,index,index+1,true);
        q->ne[2]=heads;k->ne[2]=v->ne[2]=kv;y->ne[1]=heads;
        if(!gpu.finish(out.data()))return fail(gpu.error());
        if(!ok)return fail(supported?"partial HTP dispatch":"unsupported partial HTP attention");
        const size_t bytes=size_t(half)*4;
        if(verify){
            const auto when=Clock::now();
            ggml_backend_tensor_get(y,out.data(),0,bytes);
            if(!run(b,g,index,index+1,true))return fail("comparison dispatch");
            ggml_backend_tensor_get(y,gold.data(),0,2*bytes);
            for(int h=0;h<2;++h){
                double err=0,ref=0,peak=0;
                for(int j=h*half;j<(h+1)*half;++j){
                    if(!std::isfinite(out[j])||!std::isfinite(gold[j]))return fail("nonfinite comparison");
                    const double delta=double(out[j])-gold[j];
                    peak=std::max(peak,std::abs(delta));
                    err+=delta*delta;ref+=double(gold[j])*gold[j];
                }
                const double rel=std::sqrt(err/(ref+1e-30));
                if(!std::isfinite(rel))return fail("nonfinite comparison norm");
                // Compare like-for-like Hexagon heads. A smaller launch may
                // change its reduction path (observed relative norm 0.0214).
                // For near-zero references use the absolute error ceiling.
                if(!h&&rel>.05&&peak>.00001){
                    std::fprintf(stderr,"joint leading mismatch relative_l2=%.8g max_abs=%.8g\n",rel,peak);
                    return fail("partial HTP result differs from full HTP");
                }
                if(!h)max_first=std::max(max_first,rel);
                else max_rel=std::max(max_rel,rel);
            }
            if(il==0&&steps<2&&!check_reference(k,v,real,op[0]))return false;
            ggml_backend_tensor_set(y,out.data(),0,bytes);
            check_ms+=dt(when);
        }
        ggml_backend_tensor_set(y,out.data()+half,bytes,bytes);
        run_ms+=dt(start);++il;
        return true;
    }
public:
    explicit Engine(int m
#ifdef CB_JOINT_HOST_TEST
                    ,bool single_kv
#endif
                   ):mode(m){
        int flag=0;
        if(mode!=1&&mode!=2){fail("invalid joint mode");return;}
        if(!parameter("CB_MODEL_ID",0,6,model)||!parameter("CB_CONTEXT",256,cap,capacity)||
           !parameter("CB_JOINT_MIN",256,capacity,minimum))return;
        if(std::getenv("CB_JOINT_VERIFY")&&!parameter("CB_JOINT_VERIFY",0,1,flag))return;
        verify=flag!=0;
#ifdef CB_JOINT_GOLD
        verify=true;
#endif
        const auto geometry=shapes[model];
        dim=geometry.dim;heads=geometry.heads;kv=geometry.kv;
#ifdef CB_JOINT_HOST_TEST
        if(single_kv){
            if(model!=2){fail("unexpected single KV test");return;}
            kv=1;
        }
#endif
        half=heads*dim/2;head_bytes=size_t(dim/32)*34;
        packed=head_bytes*size_t(kv==1?1:kv/2);
        if(2*half>max_values||packed>max_packed){fail("layout exceeds storage");return;}
        if(mode==1){
            constexpr int tile=32,sync_mode=2;
            bool adreno=false;
#ifdef CB_QWEN9_ADRENO
            adreno=model==4;
#endif
            if(!gpu.init(capacity,dim,heads,kv,tile,sync_mode,adreno)){fail(gpu.error());return;}
            std::fprintf(stderr,"joint kernel=%s\n",adreno?"qwen9_adreno":"portable");
            std::fprintf(stderr,"joint accelerator=%s model=%d dim=%d heads=%d kv=%d tile=%d sync_mode=%d cache_bytes=%zu\n",
                         gpu.device(),model,dim,heads,kv,tile,sync_mode,gpu.cache_bytes());
        }
        std::fprintf(stderr,"joint scheduled mode=%d min=%d verify=%d model=%d context=%d\n",
                     mode,minimum,int(verify),model,capacity);
    }
    bool ready()const{return !failed&&(mode==2||gpu.ready());}
    int used_layers()const{return used;}
    bool contains(ggml_cgraph *g)const{
        if(il>=expected)return false;
        for(int j=0;j<g->n_nodes;++j)if(g->nodes[j]==selected[il])return true;
        return false;
    }
    template<class Scheduler,class Split> bool prepare(Scheduler sched,Split *splits){
        used=0;
        if(!ready())return false;
        il=expected=resets=updates=step_rows=slots=shared=skipped_cpu=skipped_window=0;
        current_mask=nullptr;
        sync_ms=cache_ms=run_ms=submit_ms=check_ms=max_rel=max_first=0;
        int total=0,ordinal=0;
        // An image or text prefill can narrow to a single final query in
        // Gemma's shared layers. It still rewrites the cache for this graph.
        for(int i=0;i<sched->n_splits;++i){
            auto &g=splits[i].graph;
            for(int j=0;j<g.n_nodes;++j){
                const auto *y=g.nodes[j];
                if(y->op!=GGML_OP_FLASH_ATTN_EXT||!y->src[0])continue;
                if(y->src[0]->ne[1]>1){invalidate();return true;}
                if(y->src[0]->ne[1]==1)++total;
            }
        }
        for(int i=0;i<sched->n_splits;++i){
            auto &g=splits[i].graph;
            const auto backend=sched->backends[splits[i].backend_id];
            const bool htp=!std::strncmp(ggml_backend_name(backend),"HTP",3);
            for(int j=0;j<g.n_nodes;++j){
                auto *y=g.nodes[j];
                if(y->op!=GGML_OP_FLASH_ATTN_EXT)continue;
                auto *q=y->src[0],*k=y->src[1];
                if(!q||!k||q->ne[1]!=1)continue;
                if(window(k,ordinal++,total)){++skipped_window;continue;}
                if(k->ne[1]<minimum)continue;
                if(!htp){++skipped_cpu;continue;}
                if(q->ne[0]!=dim||q->ne[2]!=heads||q->ne[3]!=1||
                   k->ne[0]!=dim||k->ne[2]!=kv||k->ne[3]!=1){
                    std::fprintf(stderr,"joint unexpected dim=%lld heads=%lld kv=%lld\n",
                                 (long long)q->ne[0],(long long)q->ne[2],(long long)k->ne[2]);
                    return fail("CB_MODEL_ID disagrees with graph");
                }
                if(expected>=max_layers)return fail("too many global layers");
                selected[expected++]=y;
            }
        }
        if(!expected){
            if(skipped_cpu&&!seen_cpu_only){
                std::fprintf(stderr,"joint inactive model=%d skipped_cpu=%d skipped_window=%d\n",
                             model,skipped_cpu,skipped_window);
                seen_cpu_only=true;
            }
            invalidate();return true;
        }
        if(sched->callback_eval)return fail("cannot combine joint attention and evaluation callback");
        return true;
    }
    bool compute(ggml_backend_t b,ggml_cgraph *g){
        if(std::strncmp(ggml_backend_name(b),"HTP",3))return fail("wrong selected backend");
        int first=0;
        for(int j=0;j<g->n_nodes&&il<expected;++j)if(g->nodes[j]==selected[il]){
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
        previous=step_rows;
        used=mode==1?il:0;
        ++steps;
        if(!reported||resets){
            std::fprintf(stderr,"joint active mode=%d layers=%d real=%d min=%d resets=%d model=%d used=%d skipped_cpu=%d skipped_window=%d shared=%d cache_bytes=%zu\n",
                         mode,il,step_rows,minimum,resets,model,used,skipped_cpu,skipped_window,shared,gpu.cache_bytes());
            reported=true;
        }
        if(verify||steps<=2||steps%32==0)
            std::fprintf(stderr,"joint mode=%d step=%d layers=%d real=%d resets=%d updates=%d prefix_ms=%.4f kv_ms=%.4f attention_ms=%.4f submit_ms=%.4f verify_ms=%.4f gpu_vs_htp_max_relative_l2=%.7g htp_max_relative_l2=%.7g shared=%d cache_bytes=%zu\n",
                mode,steps,il,step_rows,resets,updates,sync_ms,cache_ms,run_ms,submit_ms,check_ms,max_rel,max_first,shared,gpu.cache_bytes());
        return true;
    }
};
} // namespace cb_joint
