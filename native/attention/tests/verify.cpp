// CPU test doubles exercise compact routing and incremental cache boundaries.
#include <immintrin.h>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <cassert>
#include <cstdint>
#include <memory>
#include <numeric>
struct Half {
    uint16_t x;
    operator float()const{return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(x)));}
};
#define _Float16 Half
struct Tensor {
    int type=0,op=0;
    int64_t ne[4]{};
    size_t nb[4]{};
    void *data=nullptr;
    Tensor *src[8]{};
    std::vector<char> bytes;
};
struct Graph {int n_nodes; Tensor **nodes; uint64_t uid;};
struct Context {std::vector<std::unique_ptr<Tensor>> tensors;};
using ggml_tensor=Tensor;
using ggml_context=Context;
using ggml_cgraph=Graph;
using ggml_backend_t=int*;
using ggml_backend_buffer_t=int*;
enum {GGML_TYPE_Q8_0,GGML_TYPE_F32,GGML_TYPE_F16,GGML_OP_FLASH_ATTN_EXT,GGML_STATUS_SUCCESS};
struct Params {int size;void *p;bool skip;};
int ggml_tensor_overhead(){return 128;}
Context *ggml_init(Params){return new Context;}
void ggml_free(Context*c){delete c;}
void ggml_set_name(Tensor*,const char*){}
void ggml_backend_buffer_free(int*){}
const char *ggml_backend_name(int*){return "HTP0";}
const char *ggml_backend_buffer_name(int*){return "HTP0";}
int *ggml_backend_buffer_get_base(int*b){return b;}
int allocation_count=0,backend=1,fence_count=0;
size_t ggml_backend_buffer_get_size(int*){return 0;}
int *ggml_backend_alloc_ctx_tensors(Context*,int*b){++allocation_count;return b;}
Tensor *ggml_new_tensor_4d(Context*c,int type,int a,int b,int d,int e){
    c->tensors.emplace_back(new Tensor);auto *t=c->tensors.back().get();
    t->type=type;t->ne[0]=a;t->ne[1]=b;t->ne[2]=d;t->ne[3]=e;
    t->nb[0]=type==GGML_TYPE_Q8_0?34:type==GGML_TYPE_F32?4:2;
    t->nb[1]=t->nb[0]*a/(type==GGML_TYPE_Q8_0?32:1);
    t->nb[2]=b*t->nb[1];t->nb[3]=d*t->nb[2];
    t->bytes.resize(t->nb[3]*e);t->data=t->bytes.data();
    return t;
}
Tensor *ggml_permute(Context *c,Tensor *src,int,int,int,int){
    c->tensors.emplace_back(new Tensor);auto *t=c->tensors.back().get();
    t->type=src->type;t->data=src->data;
    memcpy(t->ne,src->ne,sizeof(t->ne));memcpy(t->nb,src->nb,sizeof(t->nb));
    std::swap(t->ne[1],t->ne[2]);std::swap(t->nb[1],t->nb[2]);return t;
}
size_t ggml_nbytes(Tensor*t){return t->ne[3]*t->nb[3];}
void ggml_backend_tensor_get(Tensor*t,void*dest,size_t off,size_t n){
    assert(off+n<=ggml_nbytes(t));memcpy(dest,(char*)t->data+off,n);
}
void ggml_backend_tensor_get_2d(Tensor*t,void*dest,size_t off,size_t n,size_t count,size_t a,size_t b){
    for(size_t i=0;i<count;i++)ggml_backend_tensor_get(t,(char*)dest+i*b,off+i*a,n);
}
bool ggml_backend_supports_op(int*,Tensor*){return true;}
void ggml_backend_synchronize(int*){++fence_count;}
Graph ggml_graph_view(Graph*g,int a,int b){return {b-a,g->nodes+a,99};}
static int real,seen,visited;
static int ggml_backend_graph_compute_async(int*,Graph*g){
    assert(g->uid==0);
    for(int i=0;i<g->n_nodes;++i){
        ++visited;
        auto *y=g->nodes[i],*q=y->src[0],*v=y->src[2],*m=y->src[3];
        if(y->op!=GGML_OP_FLASH_ATTN_EXT)continue;
        assert(v->ne[1]==m->ne[0]&&q->ne[1]==m->ne[1]);
        int prev=-1;
        for(int row=0;row<v->ne[1];++row){
            int pos=-1;memcpy(&pos,(char*)v->data+row*544,4);
            assert(pos>prev);
            assert(pos==row||row>=512);
            prev=pos;
            for(int j=0;j<q->ne[1];++j){
                auto f=((uint16_t*)m->data)[j*m->ne[0]+row];
                assert(f==(pos<real-q->ne[1]+j+1?0:0xfc00));
            }
        }
        assert(prev==8191);++seen;
    }
    return GGML_STATUS_SUCCESS;
}
#include "../sparse.hpp"
struct Split {Graph graph;int backend_id=0;};
struct Scheduler {int n_splits=1;bool callback_eval=false;int *backends[1]={&backend};};
int main(){
    using namespace cb_sparse;
    Anchors a;
    assert(a.set("0, 1,10,36,62,36,36,52,53,54,55,56,57,58,255,9000"));
    std::vector<float> zero(2048,0);
    std::vector<uint8_t> samples(256*8*544);
    std::vector<int> ids,old;
    assert(choose(65536,8192,zero.data(),samples.data(),old));
    assert(choose(65536,8192,zero.data(),samples.data(),ids,&a));
    assert(a.used==7&&a.replaced==6&&ids.size()==32);
    for(int b:{0,1,10,36,62,52,53,54,55,240,255})assert(std::binary_search(ids.begin(),ids.end(),b));
    assert(!std::binary_search(ids.begin(),ids.end(),56));
    assert(!a.set("12,foo"));
    Context c;
    const int n=8192;
    auto *kr=ggml_new_tensor_4d(&c,GGML_TYPE_Q8_0,128,4,n,1);
    auto *vr=ggml_new_tensor_4d(&c,GGML_TYPE_Q8_0,128,4,n,1);
    auto *k=ggml_permute(&c,kr,0,2,1,3),*v=ggml_permute(&c,vr,0,2,1,3);
    auto *q=ggml_new_tensor_4d(&c,GGML_TYPE_F32,128,16,256,1);
    q=ggml_permute(&c,q,0,2,1,3);
    auto *m=ggml_new_tensor_4d(&c,GGML_TYPE_F16,n,256,1,1);
    for(int i=0;i<n;i++)memcpy((char*)v->data+544*i,&i,4);
    // A nonzero key in block 15 must be selected over zero-valued blocks.
    const uint16_t one=0x3c00;
    memcpy((char*)k->data+(15*256+16)*544,&one,2);
    ((char*)k->data)[(15*256+16)*544+2]=32;
    ((float*)q->data)[0]=1;
    Tensor out{};out.type=GGML_TYPE_F32;out.op=GGML_OP_FLASH_ATTN_EXT;
    out.src[0]=q;out.src[1]=k;out.src[2]=v;out.src[3]=m;
    Tensor extra{};
    Tensor *nodes[13]={&extra,&out,&extra,&out,&extra,&out,&extra,&out,&extra,&out,&extra,&out,&extra};
    Split split{{13,nodes,123}};
    Scheduler scheduler;
    _putenv_s("CB_DECODE_ANCHORS","9,13,14,16");_putenv_s("CB_JOINT","0");
    _putenv_s("CB_SPARSE_KEEP","3072");_putenv_s("CB_SPARSE_DECODE_KEEP","3584");
    _putenv_s("CB_SPARSE_DECODE_REFRESH","4");
    Engine engine("1");
    assert(!allocation_count);
    auto go=[&](int len,int rows,int rebuilds,int appends){
        real=len;seen=visited=fence_count=0;
        m->ne[1]=rows;q->ne[1]=rows;
        for(int j=0;j<rows;++j)
            for(int i=0;i<n;i++)((uint16_t*)m->data)[j*n+i]=i<len-rows+1+j?0:0xfc00;
        assert(engine.prepare(&scheduler,&split));
        assert(allocation_count==1);
        for(auto &slot:engine.slots)assert(engine.pool_buf&&slot.compact.buf==engine.pool_buf);
        if(engine.contains(&split.graph))assert(engine.compute(&backend,&split.graph));
        assert(engine.finish());
        assert(engine.rebuilds==rebuilds&&engine.appends==appends);
        assert(out.src[1]==k&&out.src[2]==v&&out.src[3]==m);
        assert(seen==(rows==1||rows==256?6:0));
        assert(visited==(seen?13:0));
        assert(fence_count==(seen?(rows==1&&engine.fuse?7:12):0));
    };
    const auto keys_before=kr->bytes,values_before=vr->bytes;
    go(8032,256,0,0);
    assert(std::binary_search(engine.temp.ids.begin(),engine.temp.ids.end(),15));
    go(8033,1,6,0);
    auto &mapped=engine.slots[0].compact.ids;
    for(int id:{9,13,15})assert(std::binary_search(mapped.begin(),mapped.end(),id));
    go(8034,1,0,6);go(8035,1,0,6);go(8036,1,0,6);go(8037,1,6,0);
    _putenv_s("CB_DECODE_ANCHORS","");go(8038,1,6,0);
    go(8039,1,0,6);go(8039,1,6,0);go(8031,1,6,0);
    go(8055,24,0,0);go(8056,1,6,0);
    assert(kr->bytes==keys_before&&vr->bytes==values_before);
    _putenv_s("CB_JOINT","1");
    auto conflicting=std::make_unique<Engine>("1");
    assert(conflicting->failed);
    _putenv_s("CB_JOINT","0");
    _putenv_s("CB_SPARSE_KEEP","2816");
    auto invalid=std::make_unique<Engine>("1");
    assert(invalid->failed);
    puts("PASS one pool, complete graph, fences, routing, causal masks, anchors, refresh, session boundaries, original KV preservation, and invalid configuration rejection");
}
