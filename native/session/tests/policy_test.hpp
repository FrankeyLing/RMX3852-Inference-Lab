#pragma once
#include "policy.hpp"

static void verify_policy_limits(const std::string &flag) {
    using namespace cb_policy;
    const bool debug=flag=="1";
    int accepted=0, rejected=0, outputs=0;
    auto check_outputs=[&](const Config &config,const string &prompt) {
        assert(config.debug_limits==debug);
        for (uint32_t answer : {0,1,32,256,511,512,513,1024,2048,4096,8192,16384,24576,32768,32769,65536}) {
            const bool ordinary=answer==512 || answer==1024 || answer==2048 || answer==4096;
            const bool extra=answer==8192 || answer==16384 || answer==32768;
            const uint32_t total=config.budget+answer;
            const bool fits=total<uint32_t(config.ctx); // At least one token for the prompt.
            assert(config.accepts(prompt,total)==(fits && (ordinary || (debug && extra))));
            ++outputs;
        }
        assert(!config.accepts(prompt,UINT32_MAX));
        assert(!config.accepts("",config.budget+512));
        assert(!config.accepts(string(1,'\0')+prompt,config.budget+512));
    };
    for (int i=0; i<int(sizeof(models)/sizeof(models[0])); ++i) for (int ctx : {4096,8192,16384,32768,65536}) {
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
            if (!flag.empty()) base["CB_DEBUG_LIMITS"]=flag;
            if (quick) base["CB_SPARSE_KEEP"]=i==1 && ctx>=8192?"3584":"1536";
            if (decode) base["CB_SPARSE_DECODE_REFRESH"]="32";
            if (joint) base["CB_JOINT_VERIFY"]="0";
            if (joint) base["CB_JOINT_MIN"]=to_string(i==1 ? std::min(31488,ctx/2) : 2048);
            if (m.layers) {
                base["CB_ACCEL_LAYERS"]=to_string(m.layers);
                base["CB_SAFE_HOST"]="1";
            }
            if(i==flash_id){
                args[2]="CPU";args[6]="4";
                base["CB_SAFE_HOST"]="1";
                base["CB_SPLIT_TABLE"]=string("/files/")+table_name;
            }
            const int max_ctx=debug || i<3 ? 65536 : i<8 ? 16384 : 4096;
            if ((i>=7 && mode!="FULL") || ctx>max_ctx) {
                try { parse(args,base); assert(false); } catch(const Invalid &) { ++rejected; }
                continue;
            }
            const auto direct=parse(args,base);
            assert(direct.mode==mode && direct.model==i && !direct.budget);
            string off;
            if (i==9 || i==10 || i==flash_id) {
                const string prefix="<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n";
                const string question="<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think></think>";
                off=prefix+question;
                assert(!direct.accepts(question,512));
                assert(!direct.accepts(prefix+question+"\n",512));
            } else if (i==5) off="<bos><|turn>user\nX<turn|>\n<|turn>model\n";
            else if (i==6) off="<|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>\n";
            else if (i==1) off="<|im_start|>assistant\n<think></think>";
            else off="<|im_start|>assistant\n<think>\n\n</think>\n\n";
            check_outputs(direct,off);
            ++accepted;
            auto invalid=[&](const Options &opt){
                try { parse(args,opt); assert(false); } catch(const Invalid &){ ++rejected; }
            };
            auto image_cases=[&](const Options &text) {
                const bool enabled=i==3 || i==4 || i==5 || i==7;
                const char *file=i==5 ? "mmproj-gemma-4-E4B-it-F16.gguf" :
                    i==3 ? "mmproj-Qwen3.5-4B-F16.gguf" : "mmproj-Qwen3.5-9B-F16.gguf";
                Options img=text;
                if (string(args[2])!="CPU") img["CB_SAFE_HOST"]="1";
                img["CB_IMAGES"]="/cache/image.png";
                img["CB_VISION_DEVICE"]="CPU";
                img["CB_IMAGE_MIN_TOKENS"]=i==5?"70":"8";
                img["CB_IMAGE_TOKENS"]=i==5?"280":"512";
                img["CB_MMPROJ"]=string("/files/")+file;
                if (!enabled) { invalid(img); return; }
                const auto spec=vision_spec(i);
                assert(spec.bytes==(i==5?990372672:i==3?672423616:918166080));
                assert(spec.gemma==(i==5) && spec.embedding==((i==4||i==7)?4096:2560));
                auto camera=parse(args,img);
                assert(camera.images && !camera.budget && camera.accepts("show <|image|>",512));
                assert(!camera.accepts("",512) && !camera.accepts("q",ctx));
                ++accepted;
                auto on=img;
                on["CB_THINK_BUDGET"]="2048"; on["CB_EFFORT"]="on"; on["CB_NO_THINK"]="0";
                assert(parse(args,on).accepts("raw question",2560));
                ++accepted;
                for (auto wrong : {"mmproj-Qwen3.5-4B-F16.gguf","mmproj-Qwen3.5-9B-F16.gguf",
                                   "mmproj-gemma-4-E4B-it-F16.gguf","mmproj-F16.gguf"}) {
                    if (string(wrong)==file) continue;
                    auto bad=img; bad["CB_MMPROJ"]=string("/files/")+wrong; invalid(bad);
                }
                for (auto bad_pair : Options{{"CB_MMPROJ",file},{"CB_VISION_DEVICE","HTP0"},
                      {"CB_IMAGE_MIN_TOKENS",i==5?"8":"70"},{"CB_IMAGE_TOKENS",i==5?"512":"280"},
                      {"CB_IMAGES",""}}) {
                    auto bad=img; bad[bad_pair.first]=bad_pair.second; invalid(bad);
                    bad.erase(bad_pair.first); invalid(bad);
                }
            };
            image_cases(base);
            for (const auto &pair : base) {
                if (pair.first=="CB_DEBUG_LIMITS") continue; // Optional flag.
                auto changed=base;
                changed.erase(pair.first); invalid(changed);
                changed[pair.first]=pair.second+"x"; invalid(changed);
            }
            for (const char *value : {"","2","-1","01","true"," 1","1 "}) {
                Options bad=base; bad["CB_DEBUG_LIMITS"]=value; invalid(bad);
            }
            if (i>=8) {
                for (auto n : {4096,8192,16384,32768}) {
                    auto on=base;
                    on["CB_EFFORT"]="on"; on["CB_NO_THINK"]="0"; on["CB_THINK_BUDGET"]=to_string(n);
                    invalid(on);
                }
            }
            for (const auto &pair : Options{{"CB_SPARSE",quick?"0":"1"},{"CB_JOINT",joint?"0":"1"},
                         {"CB_SPLIT","1,1"},{"CB_DECODE_ANCHORS","1"},{"CB_SPARSE_DECODE_KEEP",decode?"0":"4096"},
                         {"CB_NO_THINK","0"},{"CB_EFFORT","on"},{"CB_MODEL_ID",to_string((i+1)%7)}}) {
                Options bad=base; bad[pair.first]=pair.second; invalid(bad);
            }
            for (string effort : {"on","low","medium","high"}) {
                auto on=base; on["CB_EFFORT"]=effort;
                on["CB_NO_THINK"]="0"; on["CB_THINK_BUDGET"]="2048";
                if (i>=8 || (i==6)==(effort=="on")) { invalid(on); continue; }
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
                for (int budget : {256,512,1024,2048,4096,8192,16384,24576,32768,32769,65536}) {
                    auto other=on;
                    other["CB_THINK_BUDGET"]=to_string(budget);
                    const bool allowed=budget==2048 || budget==4096 || budget==8192 ||
                                       (debug && (budget==16384 || budget==32768));
                    if (!allowed || budget+512>=ctx) invalid(other);
                    else {
                        const auto larger=parse(args,other);
                        assert(larger.budget==uint32_t(budget));
                        ++accepted;
                        check_outputs(larger,prompt);
                    }
                }
                assert(!config.accepts(prompt,0) && !config.accepts(prompt,4097));
                assert(!config.accepts(prompt+"x",2560) && !direct.accepts(prompt,512));
            }
            if (i==flash_id) {
                assert(direct.table==base.at("CB_SPLIT_TABLE") && direct.ctx==ctx);
                assert(direct.accepts(off,32768)==(debug && ctx==65536));
                if (debug && ctx>4096) {
                    auto locked=base;
                    locked.erase("CB_DEBUG_LIMITS");invalid(locked);
                }
                args[2]="HTP0";invalid(base);
                args[2]="CPU";args[4]="128";invalid(base);
                args[4]="256";args[5]="64";invalid(base);
                args[5]="128";args[6]="5";invalid(base);
                args[6]="4";
                auto changed=base;
                changed["CB_SPLIT_TABLE"]=table_name;invalid(changed);
                changed["CB_SPLIT_TABLE"]=string("/other/")+m.file;invalid(changed);
                continue;
            }
            args[2]="CPU"; invalid(base);
            if (i>=3 && mode=="FULL") {
                auto cpu=base;
                cpu.erase("CB_ACCEL_LAYERS");cpu.erase("CB_SAFE_HOST");
                args[4]="128";args[5]="64";args[6]="4";
                if (i>=7) { invalid(cpu); continue; }
                assert(parse(args,cpu).model==i);++accepted;
                image_cases(cpu);
                args[3]="49152"; cpu["CB_CONTEXT"]="49152";invalid(cpu);
            }
        }
    }
    std::printf("policy CB_DEBUG_LIMITS=%s: %d valid, %d rejected configurations, %d output checks\n",
                flag.empty()?"unset":flag.c_str(),accepted,rejected,outputs);
}

static void verify_policy() {
    using namespace cb_policy;
    for (const char *flag : {"","0","1"}) verify_policy_limits(flag);
    char entry[]="CB_DEBUG_LIMITS=1";
    char *env[]={entry,entry,nullptr};
    try { collect(env); assert(false); } catch(const Invalid &) {}
    char missing[]="CB_DEBUG_LIMITS=";
    char *bad[]={missing,nullptr};
    try { collect(bad); assert(false); } catch(const Invalid &) {}
}
