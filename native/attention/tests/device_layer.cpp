// Device-only, single-query reproduction of Qwen3.5-9B's full attention.
// Synthetic rows on Hexagon and OpenCL. Timings cover one attention operator.
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-impl.h"
#include <random>
#include <string>
#include <vector>
#include <memory>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include "joint.hpp"

static void require(bool ok, const char *what) {
    if (!ok) { std::fprintf(stderr, "FAILED %s\n", what); std::exit(2); }
}

// ggml's internal graph slice has hidden visibility in the shared library.
ggml_cgraph ggml_graph_view(ggml_cgraph *g, int first, int end) {
    require(first >= 0 && first < end && end <= g->n_nodes, "graph extent");
    ggml_cgraph v{};
    v.nodes=g->nodes+first; v.n_nodes=end-first;
    v.use_counts=g->use_counts; v.visited_hash_set=g->visited_hash_set; v.order=g->order;
    return v;
}
struct Split { ggml_cgraph graph; int backend_id; };
struct Scheduler { int n_splits; ggml_backend_t backends[1]; bool callback_eval; };

// Evaluate the same pre-quantized rows in double precision outside the timed loop.
static void reference(const std::vector<unsigned char> &keys,const std::vector<unsigned char> &values,
                      const std::vector<float> &query, int real,const std::vector<float> &a,
                      const std::vector<float> &c) {
    double err[2]{},norm=0;
    std::vector<double> scores(real);
    std::vector<double> scales(65536);
    for(int i=0;i<65536;++i) if((i&0x7c00)!=0x7c00) scales[i]=ggml_fp16_to_fp32(i);
    for(int h=8;h<16;++h) {
        auto unpack=[&](const auto &src,int i,double *dest){
            for(int j=0;j<8;++j) {
                const auto *p=src.data()+i*1088+(h/4)*272+34*j;
                const double scale=scales[p[0]+256*p[1]];
                for(int k=0;k<32;++k) dest[j*32+k]=scale*int8_t(p[2+k]);
            }
        };
        double maxval=-INFINITY,den=0,row[256],sum[256]{};
        for(int i=0;i<real;++i) {
            unpack(keys,i,row);
            double dot=0;
            for(int j=0;j<256;++j) dot+=row[j]*query[h*256+j];
            maxval=std::max(maxval,scores[i]=dot/16);
        }
        for(int i=0;i<real;++i) {
            unpack(values,i,row);
            double w=std::exp(scores[i]-maxval); den+=w;
            for(int j=0;j<256;++j) sum[j]+=w*row[j];
        }
        for(int j=0;j<256;++j) {
            const double ref=sum[j]/den;
            norm+=ref*ref;
            double x=a[h*256+j]-ref,y=c[h*256+j]-ref;
            err[0]+=x*x;err[1]+=y*y;
        }
    }
    require(std::isfinite(norm) && norm>0,"reference norm");
    const double hex=std::sqrt(err[0]/norm), gpu=std::sqrt(err[1]/norm);
    std::printf("reference rows=%d hex=%.8g gpu=%.8g\n",real,hex,gpu);
    if(!std::isfinite(hex) || hex>=.05)
        std::fprintf(stderr,"anomaly rows=%d backend=hex relative=%.8g limit=0.05\n",real,hex);
    if(!std::isfinite(gpu) || gpu>=.001)
        std::fprintf(stderr,"anomaly rows=%d backend=gpu relative=%.8g limit=0.001\n",real,gpu);
    require(std::isfinite(hex),"non-finite Hexagon reference error");
    require(std::isfinite(gpu) && gpu<.001,"graphics reference");
}

static void test(ggml_backend_t b, cb_joint::Engine &joint, int padded) {
    constexpr int warm=8, pairs=32, dim=256, heads=16, groups=4;
    const int start=padded-pairs-warm+1;
    require(padded%256==0 && start>=2048 && padded<=16384, "row range");
    auto *ctx=ggml_init({2*1024*1024,nullptr,true});
    require(ctx!=nullptr,"context");
    auto *q=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,dim,1,heads);
    auto *k=ggml_new_tensor_3d(ctx,GGML_TYPE_Q8_0,dim,groups,padded);
    auto *v=ggml_new_tensor_3d(ctx,GGML_TYPE_Q8_0,dim,groups,padded);
    for (auto *t : {k,v}) {
        std::swap(t->ne[1],t->ne[2]); std::swap(t->nb[1],t->nb[2]);
        require(t->nb[1]==1088 && t->nb[2]==272, "cache strides");
    }
    auto *m=ggml_new_tensor_2d(ctx,GGML_TYPE_F16,padded,1);
    auto *y=ggml_flash_attn_ext(ctx,q,k,v,m,0.0625f,0.0f,0.0f);
    auto *g=ggml_new_graph_custom(ctx,16,false);
    ggml_build_forward_expand(g,y);
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,b);
    require(buf && g->n_nodes==1 && ggml_backend_supports_op(b,y),"Hexagon full attention");
    std::mt19937 rng(7373);
    std::vector<unsigned char> data(ggml_nbytes(k)),keys;
    for(auto *t : {k,v}) {
        for(size_t j=0;j<data.size();j+=34) {
            const uint16_t scale=ggml_fp32_to_fp16((8+(rng()%17))/2048.f);
            std::memcpy(data.data()+j,&scale,2);
            for(int i=0;i<32;++i) data[j+2+i]=uint8_t(int(rng()%255)-127);
        }
        ggml_backend_tensor_set(t,data.data(),0,data.size());
        if(t==k) keys=data;
    }
    std::vector<uint16_t> mask(padded,0xfc00);
    std::fill_n(mask.begin(),start-1,0);
    std::vector<float> query(dim*heads),a(dim*heads),c(dim*heads);
    Scheduler sched{1,{b},false};
    Split split{*g,0};
    split.graph.uid=0;
    double worst=0, worstLeading=0;
    std::vector<float> worstQ,worstA,worstC;
    int worstRows=0,beyond=0;
    for(int i=0;i<warm+pairs;++i) {
        const int real=start+i;
        mask[real-1]=0;
        ggml_backend_tensor_set(m,mask.data(),0,mask.size()*2);
        for(auto &x:query) x=(int(rng()%255)-127)/128.f;
        ggml_backend_tensor_set(q,query.data(),0,query.size()*4);
        double single=0,dual=0;
        for(int j=0;j<2;++j) {
            bool both=((i+j)&1)!=0;
            const auto t=cb_joint::Clock::now();
            if(both) {
                require(joint.prepare(&sched,&split) && joint.contains(&split.graph) &&
                        joint.compute(b,&split.graph) && joint.finish() && joint.used_layers()==1,"joint");
                dual=cb_joint::dt(t);
            } else {
                require(ggml_backend_graph_compute(b,&split.graph)==GGML_STATUS_SUCCESS,"full");
                single=cb_joint::dt(t);
            }
            ggml_backend_tensor_get(y,both?c.data():a.data(),0,a.size()*4);
        }
        for(int h=0;h<2;++h) {
            double sq=0,norm=0;
            for(int d=h*2048;d<(h+1)*2048;++d) {
                double diff=c[d]-a[d]; sq+=diff*diff; norm+=double(a[d])*a[d];
            }
            const double rel=norm>0 ? std::sqrt(sq/norm) : INFINITY;
            if(!std::isfinite(norm) || !std::isfinite(rel) || (!h && rel>=.05)) {
                std::fprintf(stderr,"anomaly rows=%d comparison=%s relative=%.8g norm=%.8g\n",
                             real,h?"gpu_vs_hex":"partial_hex_vs_full_hex",rel,norm);
                require(false,"invalid or inconsistent attention result");
            }
            if(!h) {
                worstLeading=std::max(worstLeading,rel);
                continue;
            }
            if(rel>worst || !worstRows) {
                worstRows=real; worstQ=query; worstA=a; worstC=c;
            }
            if(rel>=.05) ++beyond;
            worst=std::max(worst,rel);
        }
        if(i>=warm) std::printf("row %d %d %d %.6f %.6f\n",padded,real,i%2,single,dual);
    }
    // Accuracy checks include warmup. Compare the largest trailing-head
    // discrepancy to the original quantized inputs outside all timed sections.
    reference(keys,data,worstQ,worstRows,worstA,worstC);
    std::printf("summary rows=%d pairs=%d worst_relative=%.8g beyond_5pct=%d "
                "checked=%d worst_rows=%d partial_hex_worst=%.8g\n",
                padded,pairs,worst,beyond,warm+pairs,worstRows,worstLeading);
    std::fflush(stdout);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main(int argc,char **argv) {
    require(argc>=2, "supply padded lengths");
    std::vector<int> lengths;
    for(int i=1;i<argc;++i) {
        char *end=nullptr;
        long rows=std::strtol(argv[i],&end,10);
        require(*argv[i] && !*end && rows>=2304 && rows<=16384 && rows%256==0,
                "length must be a multiple of 256 from 2304 through 16384");
        lengths.push_back(int(rows));
    }
    std::printf("variant=%s source_sha256=%s seed=7373\n",DEVICE_VARIANT,SOURCE_DIGEST);
    for(auto s: {"CB_MODEL_ID=4","CB_CONTEXT=16384","CB_JOINT_MIN=2048","CB_JOINT_VERIFY=0",
                 "GGML_HEXAGON_FA_SELECT=4","GGML_HEXAGON_HOSTBUF=0","GGML_HEXAGON_OPLOWER=0",
                 "GGML_HEXAGON_OPPOLL=1","GGML_HEXAGON_MM_SELECT=3",
                 "GGML_HEXAGON_GDN_SELECT=1","GGML_HEXAGON_SSM_SELECT=1"}) {
        const char *eq=std::strchr(s,'=');
        require(setenv(std::string(s,eq-s).c_str(),eq+1,1)==0,"environment");
    }
    auto *b=ggml_backend_init_by_name("HTP0",nullptr);
    require(b && std::strcmp(ggml_backend_name(b),"HTP0")==0,"HTP0");
    auto joint=std::make_unique<cb_joint::Engine>(1);
    require(joint->ready(),"joint setup");
    for(int rows:lengths) test(b,*joint,rows);
    ggml_backend_free(b);
}
