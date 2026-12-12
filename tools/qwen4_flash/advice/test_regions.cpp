#include "regions.hpp"
#include <cassert>
using namespace first_shard;
static int tests=0,failed=0;
template<class F> void reject(F f) {
    ++tests;
    try { f(); ++failed; }
    catch (const std::runtime_error &) {}
}
int main() {
    for (const u64 page:{4096,16384}) {
        const Target t{"/data/example test/test1.gguf",2345,253,9,page};
        const u64 base=0x60001000000,from=t.down(data_start),to=t.up(file_end);
        auto line=[&](u64 beg,u64 end,const char *advice="rd sh",const char *perm="r--s",
                int ino=2345,const char *path="/data/example test/test1.gguf",u64 delta=0) {
            std::ostringstream out;
            out<<std::hex<<base+beg+delta<<"-"<<base+end+delta<<" "<<perm<<" "<<beg<<" fd:09 "<<std::dec<<ino
               <<"        "<<path<<"\n";
            if(advice)out<<"Size: 12345 kB\nVmFlags: "<<advice<<"\n";
            return out.str();
        };
        const std::string second="a00000-b00000 r--s 00000000 fd:09 2346   /data/example test/test2.gguf\nVmFlags: rd rr sh\n";
        auto parse=[&](const std::string &s,bool smaps=true) {
            std::istringstream stream(second+s);
            return read_regions(stream,t,smaps);
        };
        auto orig=parse(line(from,to,nullptr),false);
        assert(span(orig)==to-from);
        auto whole=parse(line(from,to,"rd sh rr"));
        confirm(whole,select(orig,t,false),t,false);
        auto chunks=parse(line(from,t.up(mtp_start),"rd rr")+line(t.down(mtp_end),to,"rr"));
        confirm(chunks,select(chunks,t,false),t,false);
        const u64 left=t.down(expert_start),right=t.up(expert_end);
        auto partial=parse(line(from,left)+line(left,right,"rd rr sh")+line(right,to));
        auto experts=select(orig,t,true);
        assert(experts.size()==1 && experts[0].low==base+left && span(experts)==right-left);
        confirm(partial,experts,t,true);
        reject([&]{parse("");});
        reject([&]{parse(line(from,to,"rr","rw-s"));});
        reject([&]{parse(line(from,to,"rr","r--p"));});
        reject([&]{parse(line(from,to,"rr","r--s",2345,"/data/example test/test1.gguf (deleted)"));});
        reject([&]{parse(line(from,to,"rr","r--s",2346));});
        reject([&]{parse(line(from,to,nullptr));});
        reject([&]{parse(line(from,to)+"VmFlags: rd rr\n");});
        reject([&]{parse(line(from,to+page));});
        reject([&]{parse(line(from+1,to));});
        reject([&]{parse(line(from,left)+line(left+page,to));});
        reject([&]{parse(line(from,right)+line(left,to));});
        reject([&]{parse(line(from,left)+line(left,to,"rr","r--s",2345,t.path.c_str(),page));});
        reject([&]{confirm(parse(line(from,to,"rd rrr")),select(orig,t,false),t,false);});
        reject([&]{confirm(whole,experts,t,true);});
        reject([&]{confirm(partial,select(orig,t,false),t,false);});
        reject([&]{confirm(parse(line(from,to,"rr","r--s",2345,t.path.c_str(),page)),select(orig,t,false),t,false);});
        std::printf("PASS page=%llu expert_bytes=%llu all_bytes=%llu\n",
            (unsigned long long)page,(unsigned long long)span(experts),(unsigned long long)span(orig));
    }
    std::printf("invalid cases=%d unexpectedly accepted=%d\n",tests,failed);
    return failed?1:0;
}
