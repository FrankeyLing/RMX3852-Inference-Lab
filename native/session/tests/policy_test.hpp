#pragma once
#include "policy.hpp"

static void verify_policy() {
    using namespace cb_policy;
    int accepted=0, rejected=0;
    for (int i=0; i<7; ++i) for (int ctx : {4096,8192,16384,32768,65536}) {
        if (i>=3 && ctx>16384) continue;
        for (const string mode : {"FULL","FULL_JOINT","QUICK","QUICK_JOINT"}) {
            const bool quick = mode.find("QUICK")==0, joint=mode.find("JOINT")!=string::npos;
            const bool decode=i==1 && ctx>=8192 && mode=="QUICK";
            const Model &m=models[i];
            const string length=to_string(ctx), batch=to_string(m.batch),
                    chunk=to_string(i==1 && quick ? 512 : m.batch/2);
            const char *args[]={"session",m.file,"HTP0",length.c_str(),batch.c_str(),chunk.c_str(),"5","q8_0"};
            Options base={{"CB_MODEL_ID",to_string(i)},{"CB_CONTEXT",length},{"CB_MODE",mode},
                {"CB_SPARSE",quick?"1":"0"},{"CB_JOINT",joint?"1":"0"},
                {"CB_SPARSE_DECODE_KEEP",decode?"4096":"0"},{"CB_SPARSE_FUSE",decode?"1":"0"},
                {"CB_CODE_ANCHORS",decode?"1":"0"},{"CB_EFFORT","off"},
                {"CB_NO_THINK","1"},{"CB_THINK_BUDGET","0"}};
            if (quick) base["CB_SPARSE_KEEP"]=i==1 && ctx>=8192?"3584":"1536";
            if (decode) base["CB_SPARSE_DECODE_REFRESH"]="32";
            if (joint) base["CB_JOINT_VERIFY"]="0";
            if (joint) base["CB_JOINT_MIN"]=to_string(i==1 ? std::min(31488,ctx/2) : 2048);
            if (m.layers) {
                base["CB_ACCEL_LAYERS"]=to_string(m.layers);
                base["CB_SAFE_HOST"]="1";
            }
            const auto direct=parse(args,base);
            assert(direct.mode==mode && direct.model==i && !direct.budget);
            ++accepted;
            auto invalid=[&](const Options &opt){
                try { parse(args,opt); assert(false); } catch(const Invalid &){ ++rejected; }
            };
            for (const auto &pair : base) {
                auto changed=base;
                changed.erase(pair.first); invalid(changed);
                changed[pair.first]=pair.second+"x"; invalid(changed);
            }
            for (const auto &pair : Options{{"CB_SPARSE",quick?"0":"1"},{"CB_JOINT",joint?"0":"1"},
                         {"CB_SPLIT","1,1"},{"CB_DECODE_ANCHORS","1"},{"CB_SPARSE_DECODE_KEEP",decode?"0":"4096"},
                         {"CB_NO_THINK","0"},{"CB_EFFORT","on"},{"CB_MODEL_ID",to_string((i+1)%7)}}) {
                Options bad=base; bad[pair.first]=pair.second; invalid(bad);
            }
            for (string effort : {"on","low","medium","high"}) {
                auto on=base; on["CB_EFFORT"]=effort;
                on["CB_NO_THINK"]="0"; on["CB_THINK_BUDGET"]="2048";
                if ((i==6)==(effort=="on")) { invalid(on); continue; }
                const auto config=parse(args,on);
                ++accepted;
                string prompt;
                if (i==5) prompt="<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nX<turn|>\n<|turn>model\n";
                else if (i==6) prompt="<|ifm|im_start|>assistant\n<ifm|think"+
                        string(effort=="low"?"_faster":effort=="medium"?"_fast":"")+">\n";
                else prompt=string("<|im_start|>assistant\n<think>")+(i==1?"":"\n");
                assert(config.accepts(prompt,2560) && !config.accepts(prompt,2559));
                assert(!config.accepts(prompt,2048) && !config.accepts(prompt,2049));
                if (i==5) assert(config.transition()=="\n<channel|>");
                else if (i==6) assert(config.transition()=="\n</"+config.tag()+">\n");
                else assert(config.transition()==(i==1 ? "</think>" : "\n</think>\n\n"));
                for (int budget : {256,512,1024,4096,8192,16384}) {
                    auto other=on;
                    other["CB_THINK_BUDGET"]=to_string(budget);
                    if (budget<2048 || budget>8192 || budget>=ctx) invalid(other);
                    else {
                        const auto larger=parse(args,other);
                        ++accepted;
                        for (int answer : {512,1024,2048,4096}) {
                            assert(larger.accepts(prompt,budget+answer)==(budget+answer<ctx));
                        }
                    }
                }
                assert(!config.accepts(prompt,0) && !config.accepts(prompt,4097));
                assert(!config.accepts(prompt+"x",2560) && !direct.accepts(prompt,512));
            }
            args[2]="CPU"; invalid(base);
            if (i>=3 && mode=="FULL") {
                auto cpu=base;
                cpu.erase("CB_ACCEL_LAYERS");cpu.erase("CB_SAFE_HOST");
                args[4]="128";args[5]="64";args[6]="4";
                assert(parse(args,cpu).model==i);++accepted;
                args[3]="32768"; cpu["CB_CONTEXT"]="32768";invalid(cpu);
            }
        }
    }
    char entry[]="CB_MODE=FULL";
    char *env[]={entry,entry,nullptr};
    try { collect(env); assert(false); } catch(const Invalid &) { ++rejected; }
    std::printf("policy: %d valid and %d rejected configurations\n",accepted,rejected);
}
