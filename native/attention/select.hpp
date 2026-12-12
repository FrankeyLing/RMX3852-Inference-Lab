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

// One leading block, two content-selected blocks and three trailing blocks.
// The latter cover a 512-token microbatch even with 255 padding positions.
struct PrefillShape {
    int width=0,heads=0,keys=0;
    static constexpr int first=1,recent=3,keep=6*B;
    bool valid()const{
        return width>=64&&width<=512&&width%32==0&&heads>0&&heads<=64&&
               keys>0&&keys<=16&&heads%keys==0;
    }
    int head_bytes()const{return (width/32)*34;}
    int stride()const{return keys*head_bytes();}
    bool operator==(const PrefillShape &s)const{
        return width==s.width&&heads==s.heads&&keys==s.keys;
    }
};

// Only query zero participates. At every sample, score all query heads
// sharing a key. The strongest match over heads and samples wins the block.
// A strict comparison preserves the older block in case of an exact tie.
inline bool choose_prefill(const PrefillShape &shape,int n,const float *q,
                           const uint8_t *samples,std::vector<int> &out) {
    if(!shape.valid()||!q||!samples||n<=shape.keep||n>65536||n%B)return false;
    const int blocks=n/B,group=shape.heads/shape.keys;
    const int candidates=blocks-shape.first-shape.recent;
    std::array<float,65536/B> best;
    best.fill(-std::numeric_limits<float>::infinity());
    for(int i=0;i<candidates;++i){
        for(int s=0;s<SAMPLES;++s){
            const auto *row=samples+size_t(i*SAMPLES+s)*shape.stride();
            for(int h=0;h<shape.keys;++h){
                const auto *key=row+h*shape.head_bytes();
                for(int a=0;a<group;++a){
                    const float *query=q+(h*group+a)*shape.width;
                    float dot=0;
                    for(int c=0;c<shape.width/32;++c){
                        const auto *p=key+c*34;
                        _Float16 d;
                        memcpy(&d,p,2);
                        float sum=0;
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
                        for(int j=0;j<32;++j)sum+=float(int8_t(p[j+2]))*query[c*32+j];
                        dot+=float(d)*sum;
                    }
                    if(!std::isfinite(dot))return false;
                    best[i]=std::max(best[i],dot);
                }
            }
        }
    }
    out.clear();
    for(int i=0;i<shape.first;++i)out.push_back(i);
    for(int i=0;i<shape.keep/B-shape.first-shape.recent;++i){
        const auto it=std::max_element(best.begin(),best.begin()+candidates);
        if(!std::isfinite(*it))return false;
        out.push_back(int(it-best.begin())+shape.first);
        *it=-std::numeric_limits<float>::infinity();
    }
    std::sort(out.begin(),out.end());
    for(int i=blocks-shape.recent;i<blocks;++i)out.push_back(i);
    return int(out.size())==shape.keep/B;
}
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
