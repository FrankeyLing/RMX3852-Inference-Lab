// Hardware test for the real OpenCL kernels and scheduler hook. A synchronous
// CPU test double supplies the leading Hexagon result and a double-precision
// reference. This exercises dispatch and numerical accuracy, not phone speed.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <string>
#include <vector>

using ggml_fp16_t=uint16_t;
static float ggml_fp16_to_fp32(uint16_t x){
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(x)));
}
static uint16_t half(float x){
    return uint16_t(_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(x),0)));
}
enum {GGML_STATUS_SUCCESS,GGML_TYPE_F32,GGML_TYPE_F16,GGML_TYPE_Q8_0,GGML_OP_FLASH_ATTN_EXT};
struct ggml_tensor {
    int type=0,op=0;
    int64_t ne[4]{1,1,1,1};
    size_t nb[4]{};
    ggml_tensor *src[8]{},*view_src=nullptr;
    void *data=nullptr;
    size_t bytes=0;
    char name[48]{};
    float op_params[3]{};
    bool skip=false;
};
struct ggml_cgraph {int n_nodes;ggml_tensor **nodes;unsigned uid;};
using ggml_backend_t=int;
struct Split {ggml_cgraph graph;int backend_id;};
struct Scheduler {int n_splits=2;int backends[2]{0,1};bool callback_eval=false;};
static const char *ggml_backend_name(int i){return i==1?"HTP0":"CPU";}
static bool ggml_is_contiguous(ggml_tensor *){return true;}
static size_t ggml_nbytes(ggml_tensor *t){return t->bytes;}
static void ggml_backend_tensor_get(ggml_tensor *t,void *dest,size_t pos,size_t len){
    assert(pos+len<=t->bytes);std::memcpy(dest,(char*)t->data+pos,len);
}
static void ggml_backend_tensor_get_2d(ggml_tensor *t,void *dest,size_t pos,size_t len,size_t count,size_t a,size_t b){
    for(size_t i=0;i<count;++i)ggml_backend_tensor_get(t,(char*)dest+i*b,pos+i*a,len);
}
static void ggml_backend_tensor_set(ggml_tensor *t,const void *data,size_t pos,size_t len){
    assert(pos+len<=t->bytes);std::memcpy((char*)t->data+pos,data,len);
}
static ggml_cgraph ggml_graph_view(ggml_cgraph *g,int i,int j){return {j-i,g->nodes+i,91};}

static int heads,kv,dim,rows;
static std::vector<float> reference;
static bool ggml_backend_supports_op(int b,const ggml_tensor *y){
    return b==1&&y->ne[1]==heads/2&&y->src[0]->ne[2]==heads/2&&
           y->src[1]->ne[2]==std::max(kv/2,1)&&y->src[2]->ne[2]==std::max(kv/2,1);
}
static ggml_tensor *pending=nullptr;
static float leading_gain=1.f;
static int ggml_backend_graph_compute_async(int b,ggml_cgraph *g){
    assert(g->uid==0&&b==1);
    for(int j=0;j<g->n_nodes;++j){
        auto *y=g->nodes[j];
        if(y->skip){assert(y->ne[1]==heads);continue;}
        if(y->ne[1]!=heads){
            assert(ggml_backend_supports_op(b,y));pending=y;
        }
        std::copy_n(reference.data(),y->ne[1]*dim,(float*)y->data);
        if(y->ne[1]!=heads&&leading_gain!=1.f)
            for(int i=0;i<y->ne[1]*dim;++i)((float*)y->data)[i]*=leading_gain;
    }
    return GGML_STATUS_SUCCESS;
}
static void ggml_backend_synchronize(int b){
    if(pending){assert(ggml_backend_supports_op(b,pending));pending=nullptr;}
}
#include "../joint.hpp"
#include "../usage.hpp"

static uint32_t seed=0x73513171;
static uint32_t rnd(){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;}
static float random_float(){return (int(rnd()%65535)-32767)*(1.0f/32768.0f);}
static void randomize(ggml_tensor &t,int row){
    for(int h=0;h<kv;++h)for(int j=0;j<dim/32;++j){
        auto *p=(uint8_t*)t.data+t.nb[1]*row+t.nb[2]*h+j*34;
        const auto bits=half(.004f+random_float()*.002f);
        std::memcpy(p,&bits,2);
        for(int i=0;i<32;++i)p[2+i]=uint8_t(int(rnd()%255)-127);
    }
}
static void unpack(ggml_tensor *t,int row,int head,double *vals){
    const auto *p=(const uint8_t*)t->data+t->nb[1]*row+t->nb[2]*head;
    for(int i=0;i<dim/32;++i,p+=34){
        uint16_t bits=0;std::memcpy(&bits,p,2);
        const double d=ggml_fp16_to_fp32(bits);
        for(int j=0;j<32;++j)vals[i*32+j]=d*int8_t(p[2+j]);
    }
}
static void calculate(ggml_tensor &y){
    auto *q=y.src[0],*k=y.src[1],*v=y.src[2];
    reference.resize(dim*heads);
    for(int h=0;h<heads;++h){
        const float *fq=(const float*)((char*)q->data+q->nb[2]*h);
        std::vector<double> scores(rows),acc(dim),vec(dim);
        double mx=-INFINITY,den=0;
        for(int r=0;r<rows;++r){
            unpack(k,r,h/(heads/kv),vec.data());
            double dot=0;
            for(int d=0;d<dim;++d)dot+=fq[d]*vec[d];
            scores[r]=dot*y.op_params[0];mx=std::max(mx,scores[r]);
        }
        for(int r=0;r<rows;++r){
            const double weight=std::exp(scores[r]-mx);den+=weight;
            unpack(v,r,h/(heads/kv),vec.data());
            for(int d=0;d<dim;++d)acc[d]+=vec[d]*weight;
        }
        for(int d=0;d<dim;++d)reference[h*dim+d]=float(acc[d]/den);
    }
}
static void exercise(int id,int width,int qheads,int kheads,bool head_major,bool grow=false){
    heads=qheads;kv=kheads;dim=width;
    const int n=grow?2304:512;
    _putenv_s("CB_MODEL_ID",std::to_string(id).c_str());
    _putenv_s("CB_CONTEXT",std::to_string(n).c_str());
    _putenv_s("CB_JOINT_MIN","256");_putenv_s("CB_JOINT_VERIFY","1");
    ggml_tensor q,k,v,y,m,rk,rv;
    const int hb=dim/32*34;
    std::vector<float> queries((dim+8)*heads),out(dim*heads);
    std::vector<uint8_t> keys(n*kv*(hb+12)),values(keys.size());
    std::vector<uint16_t> mask(n);
    for(auto &x:queries)x=random_float();
    q.type=y.type=GGML_TYPE_F32;k.type=v.type=GGML_TYPE_Q8_0;m.type=GGML_TYPE_F16;
    q.ne[0]=y.ne[0]=k.ne[0]=v.ne[0]=dim;q.ne[2]=y.ne[1]=heads;
    q.nb[0]=4;q.nb[2]=(dim+8)*4;
    q.data=queries.data();q.bytes=queries.size()*4;
    k.ne[1]=v.ne[1]=m.ne[0]=n;k.ne[2]=v.ne[2]=kv;
    k.nb[0]=v.nb[0]=34;m.nb[0]=2;
    k.nb[1]=v.nb[1]=head_major?hb+12:hb*kv+8;
    k.nb[2]=v.nb[2]=head_major?n*(hb+12):hb;
    k.data=keys.data();v.data=values.data();k.bytes=v.bytes=keys.size();
    k.view_src=&rk;v.view_src=&rv;
    std::strcpy(rk.name,"cache_k_l2");std::strcpy(rv.name,"cache_v_l2");
    for(int r=0;r<n;++r){randomize(k,r);randomize(v,r);}
    m.data=mask.data();m.bytes=mask.size()*2;
    y.op=GGML_OP_FLASH_ATTN_EXT;y.op_params[0]=1.f/std::sqrt(float(dim));
    y.src[0]=&q;y.src[1]=&k;y.src[2]=&v;y.src[3]=&m;
    y.data=out.data();y.bytes=out.size()*4;
    auto cpu=y,duplicate=y,swa=y,sk=k,root=rk;
    if(id==5)sk.ne[0]=256;
    std::strcpy(root.name,"cache_k_l4");sk.view_src=&root;
    swa.src[1]=&sk;swa.skip=true;
    ggml_tensor *host[1]={&cpu},*device[3]={&y,&swa,&duplicate};
    Split splits[2]={{{1,host,1},0},{{id==5?3:id==1?2:1,device,1},1}};
    Scheduler sched;
    cb_joint::Engine engine(1,kheads==1);
    cb_attention::Usage usage;
    assert(engine.ready()&&!engine.used_layers());
    double peak=0;
    auto run=[&](int actual,bool must_fail=false){
        rows=actual;
        std::fill(mask.begin(),mask.end(),0xfc00);
        std::fill_n(mask.begin(),rows,0);
        calculate(y);
        std::fill(out.begin(),out.end(),INFINITY);
        assert(engine.prepare(&sched,splits));assert(engine.used_layers()==0);
        assert(!engine.contains(&splits[0].graph));assert(engine.contains(&splits[1].graph));
        const bool computed=engine.compute(1,&splits[1].graph);
        if(must_fail){
            assert(!computed&&!engine.ready()&&!engine.used_layers()&&!pending);
            assert(q.ne[2]==heads&&k.ne[2]==kv&&v.ne[2]==kv&&y.ne[1]==heads);
            return;
        }
        assert(computed&&engine.finish());
        assert(engine.used_layers()==(rows>=256?(id==5?2:1):0));
        usage.record(true,engine.used_layers());
        assert(q.ne[2]==heads&&k.ne[2]==kv&&v.ne[2]==kv&&y.ne[1]==heads&&!pending);
        for(size_t i=0;i<out.size();++i){
            assert(std::isfinite(out[i]));
            peak=std::max(peak,std::abs(double(out[i])-reference[i]));
        }
        assert(peak<.00005);
    };
    run(255);
    assert(!usage.joint_steps()&&!usage.peak(true));
    const int first=grow?2048:257;
    run(first);run(first+1);
    randomize(k,2);randomize(v,2);randomize(k,first);
    run(first+2);
    // The host segment is still processing multiple input tokens, but
    // Gemma's final shared layers may already have a single query.
    auto prefill=q;prefill.ne[1]=3;cpu.src[0]=&prefill;
    assert(engine.prepare(&sched,splits)&&engine.finish()&&!engine.used_layers());
    usage.record(true,engine.used_layers());
    assert(usage.joint_steps()==3);
    cpu.src[0]=&q;randomize(v,4);run(first+3);
    if(id==0||id==1){
        leading_gain=id==0?1.06f:INFINITY;
        run(first+4,true);
        leading_gain=1.f;
    }
    assert(usage.joint_steps()==4&&usage.peak(true)==(id==5?2:1));
    std::printf("PASS id=%d dim=%d heads=%d kv=%d head_major=%d peak=%.9g\n",id,dim,heads,kv,head_major,peak);
}
int main(){
    _putenv_s("CB_MODEL_ID","7");
    assert(!cb_joint::Engine(1,false).ready());
    _putenv_s("CB_MODEL_ID","0");_putenv_s("CB_CONTEXT","512");
    _putenv_s("CB_JOINT_MIN","513");
    assert(!cb_joint::Engine(1,false).ready());
    _putenv_s("CB_JOINT_MIN","");
    assert(!cb_joint::Engine(1,false).ready());
    exercise(0,128,16,2,false);
    exercise(1,128,16,4,false,true);
    exercise(2,256,8,2,true);
    exercise(3,256,16,4,false);
    exercise(4,256,16,4,true);
    exercise(5,512,8,2,false);
    exercise(6,128,32,8,true);
    exercise(2,256,8,1,false);
}
