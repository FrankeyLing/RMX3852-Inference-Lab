#pragma once
#include "expert_regions.hpp"
#include "mapped_file.hpp"
#include <cassert>

inline void verify_expert_advice() {
    cb_mapping::Key id{};
    const auto ref=[&](const char *s) {
        return cb_mapping::reference(s,0x2000,4096,123,"/sample file",id);
    };
    assert(ref("2000-3000 r--s 00000000 fd:03 123    /sample file\n"));
    assert(id.matches(253,3,123) && !id.matches(0,3,123) &&
           !id.matches(253,2,123) && !id.matches(253,3,321));
    assert(!ref("1000-3000 r--s 00000000 fd:03 123 /sample file"));
    assert(!ref("2000-4000 r--s 00000000 fd:03 123 /sample file"));
    assert(!ref("2000-3000 r--p 00000000 fd:03 123 /sample file"));
    assert(!ref("2000-3000 rw-s 00000000 fd:03 123 /sample file"));
    assert(!ref("2000-3000 r--s 00001000 fd:03 123 /sample file"));
    assert(!ref("2000-3000 r--s 00000000 fd:03 321 /sample file"));
    assert(!ref("2000-3000 r--s 00000000 fd:03 123 /sample file (deleted)"));
    assert(!ref("2000-3000 r--s 00000000 fd:03 123 /another file"));
    using namespace first_shard;
    auto rejects=[](auto run) {
        try { run(); } catch (const Failure &) { return; }
        assert(false);
    };
    for (auto m:{Mode::Off,Mode::Before,Mode::AfterPrefill}) {
        Schedule plan(m);
        int calls=0;
        auto activate=[&]{++calls;};
        rejects([&]{plan.start();});
        plan.load(activate);
        rejects([&]{plan.load(activate);});
        assert(plan.active==(m==Mode::Before));
        plan.start(); // A rejected input never completes prefill.
        assert(calls==int(m==Mode::Before));
        for (int turn=0;turn<3;++turn) {
            plan.start();
            assert(plan.prefill_active==(m==Mode::Before || (turn>0 && m==Mode::AfterPrefill)));
            plan.finish_prefill(activate);
            assert(plan.active==(m!=Mode::Off) && calls==int(m!=Mode::Off));
        }
    }
    Schedule delayed(Mode::AfterPrefill);
    delayed.load([]{assert(false);});
    delayed.start();
    rejects([&]{delayed.finish_prefill([]{throw Failure("madvise");});});
    assert(!delayed.active && !delayed.prefilled);
    rejects([]{Schedule invalid(static_cast<Mode>(3));});

    for (const u64 page:{4096,16384,65536}) {
        const Target t{"/test/first split",314,0,5,page};
        const u64 start=t.down(expert_start),end=t.up(expert_end),size=t.up(file_end);
        const u64 expected=page==4096 ? 7398756352ULL : page==16384 ? 7398768640ULL : 7398817792ULL;
        const u64 base=1ULL<<40;
        auto mapping=[&](u64 a,u64 b,const char *flags) {
            std::ostringstream out;
            out<<std::hex<<base+a<<'-'<<base+b<<" r--s "<<a<<" 00:05 314 "<<t.path<<"\n";
            if (flags) out<<"Size: 100 kB\nVmFlags: rd sh "<<flags<<"\n";
            return out.str();
        };
        auto parse=[&](const std::string &s,bool smaps=true) {
            std::istringstream input(s);
            return read_regions(input,t,smaps);
        };
        const auto before=parse(mapping(0,size,nullptr),false);
        const auto targets=select(before,t);
        assert(targets.size()==1 && targets.front().offset==359858176 && span(targets)==expected);
        assert(targets.front().low==base+start && targets.front().high==base+end);
        const auto head=mapping(0,start,"");
        const auto body=mapping(start,end,"rr");
        const auto tail=mapping(end,t.up(mtp_start),"")+mapping(t.down(mtp_end),size,"");
        const auto valid=head+body+tail;
        confirm(parse(valid),targets,t);
        // The kernel can split a contiguous range into several entries.
        const auto fragmented=parse(head+mapping(start,start+page,"rr")+mapping(start+page,end,"rr")+tail);
        assert(select(fragmented,t).size()==2);
        confirm(fragmented,targets,t);
        rejects([&]{confirm(parse(mapping(0,size,"rr")),targets,t);});
        rejects([&]{confirm(parse(head+mapping(start,end,"")+tail),targets,t);});
        rejects([&]{confirm(parse(head+mapping(start,end-page,"rr")+mapping(end-page,end,"")+tail),targets,t);});
        rejects([&]{parse(head+mapping(start+page,end,"rr")+tail);});
        rejects([&]{parse(head+body+body+tail);});
        rejects([&]{parse(head+mapping(start,end,nullptr)+tail);});
        rejects([&]{parse(head+body+"VmFlags: rd rr\n"+tail);});
        rejects([&]{parse(mapping(0,size-page,""));});
        rejects([&]{parse(mapping(0,size+page,""));});
        rejects([&]{parse(mapping(0,size-1,""));});
        for (auto s:{"r--s","00:05","314 ","/test/"}) {
            std::string wrong=valid;
            wrong.at(wrong.find(s))='X';
            rejects([&]{parse(wrong);});
        }
    }
    std::puts("PASS expert map boundaries, identity, rr coverage and three activation schedules");
}
