#pragma once
#include "select.hpp"
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <memory>

namespace cb_sparse {
using Clock=std::chrono::steady_clock;
using Time=Clock::time_point;
inline double ms(Time t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
inline bool parse(const char *value,int low,int high,int &out){
    if(!value||!*value||strlen(value)>5||strspn(value,"0123456789")!=strlen(value))return false;
    int x=atoi(value);if(x<low||x>high)return false;
    out=x;return true;
}
static bool run(ggml_backend_t b,ggml_cgraph *g,int first,int end,bool sync){
    if(first==end){if(sync)ggml_backend_synchronize(b);return true;}
    auto slice=ggml_graph_view(g,first,end);
    slice.uid=0;
    const auto code=ggml_backend_graph_compute_async(b,&slice);
    if(sync||code!=GGML_STATUS_SUCCESS)ggml_backend_synchronize(b);
    return code==GGML_STATUS_SUCCESS;
}

// Resident scratch is separate from the model's original KV and mask.
// All input positions are written to the original cache before this hook.
struct Scratch {
    ggml_backend_buffer_t buf=nullptr;
    ggml_backend_t backend=nullptr;
    ggml_tensor *kr=nullptr,*vr=nullptr,*kv=nullptr,*vv=nullptr,*mask=nullptr;
    int capacity=0,query_rows=0,stride=S,head_bytes=136;
    std::vector<int> ids;
    std::vector<uint8_t> samples;
    std::array<float,D*H> query;
    void define(ggml_context *ctx,ggml_backend_t b,int keep,int m,
                PrefillShape shape={D,H,KV},int context=65536){
        backend=b;capacity=keep;query_rows=m;
        stride=shape.stride();head_bytes=shape.head_bytes();
        kr=ggml_new_tensor_4d(ctx,GGML_TYPE_Q8_0,shape.width,shape.keys,keep,1);
        vr=ggml_new_tensor_4d(ctx,GGML_TYPE_Q8_0,shape.width,shape.keys,keep,1);
        kv=ggml_permute(ctx,kr,0,2,1,3);
        vv=ggml_permute(ctx,vr,0,2,1,3);
        mask=ggml_new_tensor_4d(ctx,GGML_TYPE_F16,keep,m,1,1);
        ggml_set_name(kr,"sparse_input_k");ggml_set_name(vr,"sparse_input_v");
        ggml_set_name(mask,"sparse_input_mask");
        samples.reserve(size_t(context/B)*SAMPLES*stride);
        ids.reserve(keep/B);
    }
    bool bind(ggml_backend_buffer_t pool){
        buf=pool;
        return kr->data&&vr->data&&mask->data&&kv->data==kr->data&&vv->data==vr->data&&
          ggml_nbytes(kr)==size_t(capacity)*stride&&ggml_nbytes(vr)==size_t(capacity)*stride&&
          kv->nb[1]==size_t(stride)&&kv->nb[2]==size_t(head_bytes)&&
          vv->nb[1]==size_t(stride)&&vv->nb[2]==size_t(head_bytes);
    }
    bool rank(ggml_tensor *q,ggml_tensor *k,int n,Anchors *anchors=nullptr) {
        if(n==capacity)return choose(n,capacity,nullptr,nullptr,ids);
        ggml_backend_tensor_get_2d(q,query.data(),0,D*sizeof(float),H,q->nb[2],D*sizeof(float));
        const int blocks=n/B-2-(capacity/B)/2;
        if(blocks<=0)return false;
        const int sample_step=B/SAMPLES;
        samples.resize(size_t(blocks)*SAMPLES*S);
        ggml_backend_tensor_get_2d(k,samples.data(),size_t(2*B+sample_step/2)*S,S,
                blocks*SAMPLES,sample_step*S,S);
        return choose(n,capacity,query.data(),samples.data(),ids,anchors);
    }
    bool gather(ggml_tensor *k,ggml_tensor *v,ggml_tensor *src_mask,int m) {
        const int n=int(k->ne[1]);
        if(m>query_rows||int(ids.size())*B!=capacity)return false;
        // Both CPU and Hexagon shared buffers have mapped host addresses.
        // Each write follows the fence of the previous compact attention.
        auto *kd=static_cast<uint8_t*>(kr->data),*vd=static_cast<uint8_t*>(vr->data);
        auto *md=static_cast<uint16_t*>(mask->data);
        for(int i=0;i<int(ids.size());){
            int j=i+1;
            while(j<int(ids.size())&&ids[j]==ids[j-1]+1)++j;
            if(ids[i]<0||ids[j-1]>=n/B||(i&&ids[i]<=ids[i-1]))return false;
            const size_t original=size_t(ids[i])*B,dest=size_t(i)*B,length=size_t(j-i)*B;
            ggml_backend_tensor_get(k,kd+dest*stride,original*stride,length*stride);
            ggml_backend_tensor_get(v,vd+dest*stride,original*stride,length*stride);
            ggml_backend_tensor_get_2d(src_mask,md+dest,2*original,2*length,m,src_mask->nb[1],2*capacity);
            i=j;
        }
        mask->ne[1]=m;mask->nb[2]=mask->nb[3]=size_t(capacity)*2*m;
        return true;
    }
    bool dispatch(ggml_backend_t b,ggml_cgraph *g,int index,int stop){
        auto *y=g->nodes[index];
        auto *k=y->src[1],*v=y->src[2],*m=y->src[3];
        y->src[1]=kv;y->src[2]=vv;y->src[3]=mask;
        const bool ok=ggml_backend_supports_op(b,y)&&run(b,g,index,stop,true);
        y->src[1]=k;y->src[2]=v;y->src[3]=m;
        return ok;
    }
};

// Each participating backend gets one pool, allocated during graph preparation.
// Global attention has one head layout per model. Sliding windows never enter.
struct PrefillPool {
    PrefillShape shape;
    Scratch compact;
    ggml_context *ctx=nullptr;
    ggml_backend_buffer_t buf=nullptr;
    std::vector<float> first_query;
    PrefillPool()=default;
    PrefillPool(const PrefillPool&)=delete;
    PrefillPool& operator=(const PrefillPool&)=delete;
    ~PrefillPool(){
        if(buf)ggml_backend_buffer_free(buf);
        if(ctx)ggml_free(ctx);
    }
    bool allocate(ggml_backend_t b,PrefillShape layout,int context){
        if(!layout.valid()||ctx)return false;
        shape=layout;
        first_query.resize(size_t(shape.width)*shape.heads);
        ctx=ggml_init({ggml_tensor_overhead()*6,nullptr,true});
        if(!ctx)return false;
        compact.define(ctx,b,shape.keep,512,shape,context);
        buf=ggml_backend_alloc_ctx_tensors(ctx,b);
        if(!buf||!ggml_backend_buffer_get_base(buf))return false;
        const char *name=ggml_backend_buffer_name(buf);
        if(strncmp(name,"CPU",3)&&strncmp(name,"HTP",3))return false;
        return compact.bind(buf);
    }
    bool rank(ggml_tensor *q,ggml_tensor *k,int n){
        const size_t bytes=shape.width*sizeof(float);
        ggml_backend_tensor_get_2d(q,first_query.data(),0,bytes,shape.heads,q->nb[2],bytes);
        const int blocks=n/B-shape.first-shape.recent;
        if(blocks<=0)return false;
        const int step=B/SAMPLES;
        const size_t stride=shape.stride();
        compact.samples.resize(size_t(blocks)*SAMPLES*stride);
        ggml_backend_tensor_get_2d(k,compact.samples.data(),(shape.first*B+step/2)*stride,
                                    stride,blocks*SAMPLES,step*stride,stride);
        return choose_prefill(shape,n,first_query.data(),compact.samples.data(),compact.ids);
    }
};

struct Resident {
    Scratch compact;
    const void* key=nullptr;
    const void* value=nullptr;
    int n=0,valid=0,age=0;
    void reset(){key=value=nullptr;age=valid=n=0;}
    bool append(ggml_tensor *k,ggml_tensor *v,int padded,int real,int interval) {
        if(key!=k->data||value!=v->data||padded!=n||real!=valid+1||age>=interval||!compact.buf)return false;
        const size_t offset=size_t(real-2)*S;
        const size_t dest=size_t(compact.capacity-padded+real-2)*S;
        auto kd=static_cast<uint8_t*>(compact.kr->data),vd=static_cast<uint8_t*>(compact.vr->data);
        std::array<uint8_t,2*S> ka,va;
        // A single read contains the previous boundary and the only new row.
        ggml_backend_tensor_get(k,ka.data(),offset,2*S);
        ggml_backend_tensor_get(v,va.data(),offset,2*S);
        if(memcmp(kd+dest,ka.data(),S)||memcmp(vd+dest,va.data(),S))return false;
        memcpy(kd+dest+S,ka.data()+S,S);memcpy(vd+dest+S,va.data()+S,S);
        auto *md=static_cast<uint16_t*>(compact.mask->data);
        md[compact.capacity-padded+real-1]=0;
        ++valid;++age;return true;
    }
};
struct Engine {
    int mode=0,keep=8192,expected=0,il=0,steps=0,dense=0,last_n=0,last_q=0,visible=0;
    int model=1,context=65536;
    PrefillPool prefill[2];
    bool general()const{return model!=1||context<8192;}
    int used_layers()const{return !failed&&il==expected?il-dense:0;}
    int64_t total_q=0;
    bool failed=false;
    Scratch temp;
    Resident slots[6];
    Anchors anchors;
    int anchored_layers=0,extra_blocks=0;
    int decode_keep=0,interval=32,rebuilds=0,appends=0,single_steps=0,fuse=1,fences=0;
    bool decoding=false;
    double rank_ms=0,copy_ms=0,fa_ms=0,other_ms=0,fused_ms=0;
    ggml_context *pool_ctx=nullptr;
    ggml_backend_buffer_t pool_buf=nullptr;
    std::array<uint16_t,65536> mask_row;
    bool fail(const char *msg) {
        fprintf(stderr,"sparse error=%s layer=%d step=%d\n",msg,il,steps);
        failed=true;return false;
    }
    ~Engine(){
        if(pool_buf)ggml_backend_buffer_free(pool_buf);
        if(pool_ctx)ggml_free(pool_ctx);
    }
    Engine(const Engine&)=delete;
    Engine& operator=(const Engine&)=delete;
    // Allocate all descriptors in one context so HTP can map the entire
    // prefill scratch and the six persistent decode caches in one operation.
    bool reserve(ggml_backend_t b,bool single){
        if(strncmp(ggml_backend_name(b),"HTP",3))return fail("expected HTP allocator");
        const auto t=Clock::now();
        pool_ctx=ggml_init({ggml_tensor_overhead()*48,nullptr,true});
        if(!pool_ctx)return fail("scratch metadata allocation");
        const bool pre=mode==1||mode==3;
        if(pre)temp.define(pool_ctx,b,keep,512);
        if(decode_keep)for(auto &slot:slots)slot.compact.define(pool_ctx,b,decode_keep,1);
        pool_buf=ggml_backend_alloc_ctx_tensors(pool_ctx,b);
        if(!pool_buf||!ggml_backend_buffer_get_base(pool_buf)||strncmp(ggml_backend_buffer_name(pool_buf),"HTP",3))
            return fail("expected mapped HTP scratch pool");
        if(pre&&!temp.bind(pool_buf))return fail("prefill scratch layout");
        if(decode_keep)for(auto &slot:slots)if(!slot.compact.bind(pool_buf))return fail("decode scratch layout");
        fprintf(stderr,"sparse reserve phase=%s prefill=%d decode_layers=%d bytes=%zu reserve_ms=%.3f\n",
                single?"decode":"prefill",pre,decode_keep?6:0,ggml_backend_buffer_get_size(pool_buf),ms(t));
        return true;
    }
    explicit Engine(const char *s) {
        if(!parse(s,0,3,mode)){fail("CB_SPARSE must be 0 through 3");return;}
        if(const char *e=getenv("CB_MODEL_ID")){
            if(!parse(e,0,6,model)){fail("CB_MODEL_ID must be 0 through 6");return;}
        }
        if(model!=1||getenv("CB_CONTEXT")){
            if(!parse(getenv("CB_CONTEXT"),4096,65536,context)||context%B){
                fail("CB_CONTEXT requires 4096..65536 in steps of 256");return;
            }
        }
        if(general()){
            const char *decode=getenv("CB_SPARSE_DECODE_KEEP");
            if(mode!=1||!parse(getenv("CB_SPARSE_KEEP"),PrefillShape::keep,PrefillShape::keep,keep)||
               !decode||strcmp(decode,"0")){
                fail("global prefill requires mode 1, keep 1536 and decode_keep 0");return;
            }
            fprintf(stderr,"sparse configured mode=1 approximate=1 keep=%d block=%d prefix=%d recent=%d dynamic=%d min_query=64\n",
                    keep,B,PrefillShape::first*B,PrefillShape::recent*B,keep-(PrefillShape::first+PrefillShape::recent)*B);
            return;
        }
        if(const char *e=getenv("CB_SPARSE_DECODE_KEEP")){
            if(strcmp(e,"0")&&(!parse(e,3072,32768,decode_keep)||decode_keep%B)){
                fail("CB_SPARSE_DECODE_KEEP requires 0 or 3072..32768 in steps of 256");return;
            }
        }
        if(const char *e=getenv("CB_SPARSE_FUSE")){
            if(!parse(e,0,1,fuse)){fail("CB_SPARSE_FUSE must be 0 or 1");return;}
        }
        if(const char *e=getenv("CB_SPARSE_DECODE_REFRESH")){
            if(!parse(e,1,128,interval)){fail("CB_SPARSE_DECODE_REFRESH must be 1..128");return;}
        }
        const char *joint=getenv("CB_JOINT");
        if(decode_keep&&joint&&strcmp(joint,"0")){
            fail("disable CB_JOINT when using sparse decode");return;
        }
        if(const char *e=getenv("CB_SPARSE_KEEP")){
            if(!parse(e,3072,32768,keep)||keep%B){fail("CB_SPARSE_KEEP requires 3072..32768 in steps of 256");return;}
        }
        fprintf(stderr,"sparse configured mode=%d approximate=%d keep=%d block=%d prefix=512 recent=%d dynamic=%d min_query=256\n",
            mode,mode==1,keep,B,keep/B/2*B,keep-512-keep/B/2*B);
        fprintf(stderr,"sparse decode configured approximate=%d keep=%d refresh=%d fuse=%d\n",decode_keep!=0,decode_keep,interval,fuse);
    }
    bool match(const ggml_tensor *y)const {
        if(y->op!=GGML_OP_FLASH_ATTN_EXT)return false;
        auto *q=y->src[0],*k=y->src[1];
        if(general()){
            // Gemma's 256-wide sliding heads must remain dense even if the
            // application requests a full-sized sliding cache.
            return q&&k&&q->ne[1]>=64&&q->ne[1]<=512&&k->ne[1]>keep&&
                   (model!=5||q->ne[0]==512);
        }
        if(!q||!k||q->ne[0]!=D||q->ne[2]!=H||q->ne[3]!=1||k->ne[0]!=D||
           k->ne[2]!=KV||k->ne[3]!=1||q->ne[1]>512)return false;
        if(q->ne[1]==1)return decode_keep&&k->ne[1]>=decode_keep+1024;
        return mode==3?(q->ne[1]>1&&k->ne[1]==keep):(mode!=0&&q->ne[1]>=256&&k->ne[1]>=keep+1024);
    }
    bool contains(ggml_cgraph *g)const{
        if(!expected)return false;
        for(int j=0;j<g->n_nodes;j++)if(match(g->nodes[j]))return true;
        return false;
    }
    bool prefill_layout(ggml_tensor *y,PrefillShape &shape)const{
        auto *q=y->src[0],*k=y->src[1],*v=y->src[2],*m=y->src[3];
        if(!q||!k||!v||!m||q->ne[0]<64||q->ne[0]>512||q->ne[2]<1||q->ne[2]>64||
           k->ne[2]<1||k->ne[2]>16||q->ne[1]<64||q->ne[1]>512||
           k->ne[1]<=0||k->ne[1]>context||k->ne[1]%B)return false;
        shape={int(q->ne[0]),int(q->ne[2]),int(k->ne[2])};
        if(!shape.valid())return false;
        const int n=int(k->ne[1]),rows=int(q->ne[1]);
        const size_t bytes=shape.width*sizeof(float);
        // Fused projections may leave a second, interleaved gate vector
        // after each query. Accept bounded padding but never overlapping rows.
        if(q->nb[1]<bytes||q->nb[2]<bytes||q->nb[1]%4||q->nb[2]%4||
           q->nb[1]>bytes*128||q->nb[2]>bytes*1024)return false;
        const bool head_major=q->nb[2]>=q->nb[1]*(rows-1)+bytes;
        const bool row_major=q->nb[1]>=q->nb[2]*(shape.heads-1)+bytes;
        if(q->ne[3]!=1||q->type!=GGML_TYPE_F32||q->nb[0]!=4||(!head_major&&!row_major)||
           ggml_nbytes(q)<(shape.heads-1)*q->nb[2]+(rows-1)*q->nb[1]+bytes||
           y->type!=GGML_TYPE_F32||y->src[4]||y->src[5]||y->src[6]||
           m->type!=GGML_TYPE_F16||m->ne[0]!=n||m->ne[1]!=rows||m->ne[2]!=1||m->ne[3]!=1||
           m->nb[0]!=2||m->nb[1]!=size_t(n)*2||ggml_nbytes(m)<size_t(n)*rows*2)return false;
        for(auto *t:{k,v})if(t->type!=GGML_TYPE_Q8_0||t->ne[0]!=shape.width||t->ne[1]!=n||
                t->ne[2]!=shape.keys||t->ne[3]!=1||t->nb[0]!=34||
                t->nb[1]!=size_t(shape.stride())||t->nb[2]!=size_t(shape.head_bytes())||
                ggml_nbytes(t)<size_t(n)*shape.stride())return false;
        return true;
    }
    PrefillPool *pool(ggml_backend_t b) {
        const char *name=ggml_backend_name(b);
        if(!strncmp(name,"CPU",3))return &prefill[0];
        if(!strncmp(name,"HTP",3))return &prefill[1];
        return nullptr;
    }
    template<class Scheduler,class Split> bool prepare(Scheduler sched,Split *splits){
        if(failed)return false;
        expected=il=dense=visible=appends=rebuilds=fences=0;rank_ms=copy_ms=fa_ms=other_ms=fused_ms=0;decoding=false;
        ggml_backend_t allocator=nullptr;
        for(int i=0;i<sched->n_splits;++i){
            auto &g=splits[i].graph;
            for(int j=0;j<g.n_nodes;++j){
                auto *y=g.nodes[j];
                if(y->op!=GGML_OP_FLASH_ATTN_EXT)continue;
                const bool selected=match(y);
                auto *q=y->src[0],*k=y->src[1];
                if(general()){
                    if(!selected)continue;
                    auto *b=sched->backends[splits[i].backend_id];
                    auto *p=pool(b);
                    PrefillShape shape;
                    if(!p||sched->callback_eval)return fail("unsupported prefill backend or callback");
                    if(!prefill_layout(y,shape)){
                        fprintf(stderr,"sparse layout model=%d backend=%s q=%lld,%lld,%lld strides=%zu,%zu k=%lld,%lld,%lld strides=%zu,%zu\n",
                                model,ggml_backend_name(b),(long long)q->ne[0],(long long)q->ne[1],(long long)q->ne[2],
                                q->nb[1],q->nb[2],(long long)k->ne[0],(long long)k->ne[1],(long long)k->ne[2],k->nb[1],k->nb[2]);
                        return fail("invalid global attention layout");
                    }
                    if(!p->buf&&!p->allocate(b,shape,context))return fail("global prefill pool allocation");
                    if(p->compact.backend!=b||!(p->shape==shape))return fail("global attention backend or shape changed");
                    ++expected;
                    continue;
                }
                if(!pool_buf&&q&&k&&q->ne[0]==D&&q->ne[2]==H&&q->ne[3]==1&&
                       k->ne[0]==D&&k->ne[2]==KV&&k->ne[3]==1&&
                       ((selected&&(mode!=2||q->ne[1]==1))||
                        (decode_keep&&q->ne[1]>1&&k->ne[1]>=decode_keep+1024))){
                    allocator=sched->backends[splits[i].backend_id];
                }
                if(!selected)continue;
                bool single=q->ne[1]==1;
                if(expected&&single!=decoding)return fail("mixed decode and prefill graph");
                decoding=single;++expected;
            }
        }
        if(general())return true;
        anchored_layers=extra_blocks=0;
        if(!decoding)for(auto &slot:slots)slot.reset();
        if(decoding) {
            const char *raw=std::getenv("CB_DECODE_ANCHORS");
            const char *csv=raw?raw:"";
            if(anchors.original!=csv){
                for(auto &slot:slots)slot.reset();
                if(!anchors.set(csv))return fail("invalid CB_DECODE_ANCHORS");
            }
        }
        if(expected&&(expected!=6||sched->callback_eval))return fail("expected six LFM3 full attention layers without callback");
        if(allocator&&!reserve(allocator,decoding))return false;
        return true;
    }
    bool attend(ggml_backend_t b,ggml_cgraph *g,int index,int stop){
        auto *y=g->nodes[index],*q=y->src[0],*k=y->src[1],*v=y->src[2],*m=y->src[3];
        const int n=int(k->ne[1]),rows=int(q->ne[1]);
        last_n=n;last_q=rows;
        double &duration=stop==index+1?fa_ms:fused_ms;
        ++fences;
        auto original=[&](){
            auto t=Clock::now();++dense;
            if(decoding)slots[il].reset();
            bool ok=run(b,g,index,stop,true);
            duration+=ms(t);return ok||fail("dense dispatch");
        };
        if(mode==2&&!decoding)return original();
        if(general()){
            auto *p=pool(b);
            if(!p||!p->buf||p->compact.backend!=b||!q->data||!k->data||!v->data||!m->data)
                return fail("global prefill buffers");
            auto t=Clock::now();
            auto prefix=[&](int row){
                ggml_backend_tensor_get(m,mask_row.data(),size_t(row)*m->nb[1],size_t(n)*2);
                int len=n;
                while(len&&mask_row[len-1]==0xfc00)--len;
                for(int i=0;i<len;++i)if(mask_row[i]&0x7fff)return -1;
                return len;
            };
            const int end=prefix(rows-1);
            if(end<=keep||n-end>=B||prefix(0)!=end-rows+1||
               end-rows<n-PrefillShape::recent*B)return original();
            if(visible&&visible!=end)return fail("inconsistent global prefix lengths");
            visible=end;
            if(!p->rank(q,k,n))return fail("global query/key ranking");
            rank_ms+=ms(t);t=Clock::now();
            if(!p->compact.gather(k,v,m,rows))return fail("global KV gather");
            copy_ms+=ms(t);t=Clock::now();
            if(!p->compact.dispatch(b,g,index,stop))return fail("compact global attention dispatch");
            fa_ms+=ms(t);
            return true;
        }
        if(!m||!v||n>65536||n%B||m->type!=GGML_TYPE_F16||m->ne[0]!=n||m->ne[1]!=rows||
           m->ne[2]!=1||m->ne[3]!=1||m->nb[0]!=2||m->nb[1]!=size_t(n)*2||
           q->type!=GGML_TYPE_F32||q->nb[0]!=4||q->nb[2]<D*4||y->type!=GGML_TYPE_F32||
           y->src[4]||y->src[5]||y->src[6]){
            fprintf(stderr,"sparse layout n=%d q=%d type=%d stride=%zu mask=%d,%lld,%lld\n",
                n,rows,int(q->type),q->nb[2],m?int(m->type):-1,m?(long long)m->ne[0]:0,m?(long long)m->ne[1]:0);
            return fail("unexpected query or mask shape");
        }
        for(auto *t:{k,v})if(t->ne[0]!=D||t->ne[1]!=n||t->ne[2]!=KV||t->ne[3]!=1||
                  t->type!=GGML_TYPE_Q8_0||t->nb[0]!=34||t->nb[1]!=S||t->nb[2]!=136||
                  ggml_nbytes(t)<size_t(n)*S)return fail("expected interleaved Q8_0 KV");
        auto t=Clock::now();
        auto valid=[&](int row){
            ggml_backend_tensor_get(m,mask_row.data(),size_t(row)*m->nb[1],size_t(n)*2);
            int len=n;while(len&&mask_row[len-1]==0xfc00)--len;
            for(int i=0;i<len;++i)if(mask_row[i]&0x7fff)return -1;
            return len;
        };
        const int end=valid(rows-1);
        if(decoding) {
            if(end<decode_keep+1024||n-end>=B)return original();
            if(visible&&visible!=end)return fail("inconsistent visible lengths");
            visible=end;
            auto &r=slots[il];
            auto &c=r.compact;
            if(!c.buf||c.backend!=b)return fail("resident pool backend");
            if(r.append(k,v,n,end,interval)){
                ++appends;
                copy_ms+=ms(t);
            }else{
                if(!c.rank(q,k,n,anchors.priority.empty()?nullptr:&anchors))return fail("decode query ranking");
                if(anchors.used)++anchored_layers;
                extra_blocks+=anchors.replaced;
                rank_ms+=ms(t);t=Clock::now();
                if(!c.gather(k,v,m,1))return fail("decode KV gather");
                copy_ms+=ms(t);
                r.key=k->data;r.value=v->data;r.n=n;r.valid=end;r.age=1;
                ++rebuilds;
                if(!il){
                    fprintf(stderr,"sparse anchors provided=%zu used=%d replaced=%d max=%d\n",
                            anchors.priority.size(),anchors.used,anchors.replaced,(decode_keep/B-2-(decode_keep/B)/2)/2);
                    fprintf(stderr,"sparse decode_routing valid=%d blocks=",end);
                    for(int block:c.ids)fprintf(stderr,"%d,",block);
                    fprintf(stderr,"\n");
                }
            }
            t=Clock::now();
            if(!c.dispatch(b,g,index,stop))return fail("compact decode dispatch");
            duration+=ms(t);
            return true;
        }
        // A compact gather is allowed only when every query's own row is
        // retained, all candidate keys precede the first query, and the
        // first and last masks describe a monotonically growing context.
        if(end<=0||valid(0)!=end-rows+1||end-rows<n-(keep/B/2)*B)return original();
        visible=end;
        if(!temp.buf||temp.backend!=b)return fail("prefill pool backend");
        if(!temp.rank(q,k,n))return fail("query/key ranking");
        rank_ms+=ms(t);
        t=Clock::now();
        if(!temp.gather(k,v,m,rows))return fail("KV gather");
        copy_ms+=ms(t);
        t=Clock::now();
        if(!temp.dispatch(b,g,index,stop))return fail("compact attention dispatch");
        fa_ms+=ms(t);
        if(il==0&&(steps<2||steps%32==0)){
            fprintf(stderr,"sparse routing valid=%d blocks=",end);
            for(int block:temp.ids)fprintf(stderr,"%d,",block);
            fprintf(stderr,"\n");
        }
        return true;
    }
    bool compute(ggml_backend_t b,ggml_cgraph *g){
        if(!general()&&strncmp(ggml_backend_name(b),"HTP",3))return fail("expected HTP backend");
        int start=0;
        for(int j=0;j<g->n_nodes;j++)if(match(g->nodes[j])){
            if(start<j||j==0){
                const auto t=Clock::now();
                if(!run(b,g,start,j,true))return fail("prefix dispatch");
                ++fences;
                other_ms+=ms(t);
            }
            // There is no host data dependency until the next attention
            // node. Fence once after the combined slice, before restoring
            // source bindings and reading the next query and cache rows.
            int stop=j+1;
            if(decoding&&fuse)while(stop<g->n_nodes&&!match(g->nodes[stop]))++stop;
            if(!attend(b,g,j,stop))return false;
            ++il;start=stop;j=stop-1;
        }
        return run(b,g,start,g->n_nodes,false)||fail("tail dispatch");
    }
    bool finish(){
        if(!expected)return true;
        if(il!=expected)return fail("missing attention layer");
        if(decoding){
            ++single_steps;
            if(rebuilds&&!anchors.priority.empty())fprintf(stderr,
                "sparse anchor_summary step=%d layers=%d used_per_layer=%d extra_blocks_total=%d\n",
                single_steps,anchored_layers,anchors.used,extra_blocks);
            if(single_steps<=3||rebuilds||dense||single_steps%16==0)
                fprintf(stderr,"sparse decode step=%d valid=%d padded=%d keep=%d layers=%d dense=%d rebuilds=%d appends=%d rank_ms=%.3f copy_ms=%.3f fa_ms=%.3f prefix_ms=%.3f fused_ms=%.3f fences=%d\n",
                   single_steps,visible,last_n,decode_keep,il,dense,rebuilds,appends,rank_ms,copy_ms,fa_ms,other_ms,fused_ms,fences);
            return true;
        }
        ++steps;
        if(il>dense)total_q+=last_q;
        fprintf(stderr,"sparse prefill step=%d queries=%d selected_queries_total=%lld valid=%d padded=%d keep=%d layers=%d dense=%d rank_ms=%.3f copy_ms=%.3f fa_ms=%.3f prefix_ms=%.3f\n",
              steps,last_q,(long long)total_q,visible,last_n,keep,il-dense,dense,rank_ms,copy_ms,fa_ms,other_ms);
        return true;
    }
};
} // namespace cb_sparse
