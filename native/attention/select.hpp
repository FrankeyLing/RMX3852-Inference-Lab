#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <limits>
#include <vector>

namespace cb_sparse {
constexpr int B=256,S=544,H=16,D=128,KV=4,SAMPLES=8;
struct Ranking {
    std::array<float,H> values{};
    int id=0;
    bool picked=false;
};
struct Anchors {
    std::string original;
    std::vector<int> priority;
    int used=0,replaced=0;
    bool set(const char *csv){
        original=csv?csv:"";priority.clear();used=replaced=0;
        if(original.size()>4096)return false;
        std::array<bool,256> seen{};
        size_t i=0;
        while(i<original.size()){
            const char ch=original[i];
            if(ch==','||ch==' '||ch=='\t'||ch=='\n'||ch=='\r'){++i;continue;}
            if(ch<'0'||ch>'9')return false;
            int n=0;
            while(i<original.size()&&original[i]>='0'&&original[i]<='9'){
                n=std::min(256,n*10+int(original[i]-'0'));++i;
            }
            if(n<256&&!seen[n]){seen[n]=true;priority.push_back(n);}
        }
        return true;
    }
    void apply(std::vector<Ranking> &ranks,const std::vector<int>& order,int first){
        used=replaced=0;
        // Keep the most important eligible anchor IDs. An anchor already
        // chosen by attention consumes one slot but replaces no block.
        std::array<bool,256> reserve{};
        for(int id:priority){
            if(used>=int(order.size())/2)break;
            if(id<first||id>=first+int(ranks.size()))continue;
            reserve[id]=true;++used;
            if(!ranks[id-first].picked){
                ranks[id-first].picked=true;
                ++replaced;
            }
        }
        int remove=replaced;
        for(auto i=order.rbegin();i!=order.rend()&&remove;++i){
            auto &candidate=ranks[*i];
            if(reserve[candidate.id])continue;
            candidate.picked=false;--remove;
        }
    }
};

// Only the first query in the current microbatch may determine routing.
// Looking at later queries would let future content affect earlier states.
// Eight evenly spaced key rows per candidate block are scored for all 16
// query heads, with each group of four sharing one quantized key head.
inline bool choose(int n,int keep,const float *query,const uint8_t *samples,std::vector<int> &out,Anchors *anchors=nullptr) {
    if(n%B||keep%B||n<keep||keep<2048||n>65536)return false;
    out.clear();
    const int first=2,count=n/B,target=keep/B,recent=target/2;
    const int budget=target-first-recent;
    const int pool=count-first-recent;
    if(n==keep){
        for(int b=0;b<count;++b)out.push_back(b);
        return true;
    }
    std::vector<Ranking> ranks(pool);
    for(int i=0;i<pool;++i) {
        auto &r=ranks[i];
        r.id=first+i;
        r.values.fill(-std::numeric_limits<float>::infinity());
        for(int s=0;s<SAMPLES;++s) {
            const uint8_t *row=samples+size_t(i*SAMPLES+s)*S;
            for(int h=0;h<KV;++h) {
                float dots[4]={};
                for(int chunk=0;chunk<4;++chunk) {
                    const uint8_t *p=row+136*h+34*chunk;
                    _Float16 d;
                    memcpy(&d,p,2);
                    const float scale=float(d);
                    for(int j=0;j<4;++j) {
                        const float *q=query+D*(4*h+j)+32*chunk;
                        float sum=0;
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                        for(int a=0;a<32;++a)sum+=float(int8_t(p[2+a]))*q[a];
                        dots[j]+=sum*scale;
                    }
                }
                for(int j=0;j<4;++j) {
                    if(!std::isfinite(dots[j]))return false;
                    float &best=r.values[4*h+j];
                    best=std::max(best,dots[j]);
                }
            }
        }
    }
    // Cycle over all four key groups before revisiting a group. Break ties
    // in favor of earlier positions. Every selected block is unique.
    std::vector<int> order;
    for(int t=0;t<budget;++t) {
        const int h=4*(t%4)+(t/4)%4;
        int winner=-1;
        for(int i=0;i<pool;++i)if(!ranks[i].picked&&
              (winner<0||ranks[i].values[h]>ranks[winner].values[h]))winner=i;
        if(winner<0)return false;
        ranks[winner].picked=true;
        if(anchors)order.push_back(winner);
    }
    if(anchors)anchors->apply(ranks,order,first);
    for(int b=0;b<first;++b)out.push_back(b);
    for(const auto &r:ranks)if(r.picked)out.push_back(r.id);
    for(int b=count-recent;b<count;++b)out.push_back(b);
    return int(out.size())==target&&out.front()==0&&out.back()==count-1;
}
} // namespace cb_sparse
