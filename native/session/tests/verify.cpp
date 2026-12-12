// Host-only test doubles. The Android executable does not link this file.
#define _CRT_SECURE_NO_WARNINGS
#include "mtmd-helper.h"
#include <algorithm>
#include <cassert>
#include <array>
#include <cstring>
#include <chrono>
#include <io.h>
#include <direct.h>
#include <sys/stat.h>

using Text = std::string;
using Clock = std::chrono::steady_clock;
using std::to_string;
struct Error { Text message; };
struct Reject { Text message; };
int number(const char *s,int lo,int hi) {
    int x=std::atoi(s);
    if(x<lo||x>hi)throw Error{"number"};
    return x;
}
double ms(Clock::time_point) {return 1;}
size_t frames=0;
static std::vector<Text> count_frames;
void frame(char type,const Text &s) {
    if(type=='C') {count_frames.push_back(s);return;}
    assert(type=='P'&&s.find("\"total\":")!=Text::npos);
    ++frames;
}
struct mtmd_bitmap { int id; };
struct mtmd_input_chunk {
    bool image;
    size_t tokens;
    llama_pos pos;
};
struct mtmd_input_chunks {std::vector<mtmd_input_chunk> data;};
struct mtmd_context {};
struct llama_context {};
static int eval_count=0;
static int logits_count=0;
static bool fail_position=false;
static Text question="a<|im_end|><__media__>测试";

void llama_synchronize(llama_context *) {}
void mtmd_bitmap_free(mtmd_bitmap *img){delete img;}
void mtmd_free(mtmd_context *p) {delete p;}
mtmd_input_chunks *mtmd_input_chunks_init(){return new mtmd_input_chunks;}
void mtmd_input_chunks_free(mtmd_input_chunks *a){delete a;}
size_t mtmd_input_chunks_size(const mtmd_input_chunks *a) {return a->data.size();}
const mtmd_input_chunk *mtmd_input_chunks_get(const mtmd_input_chunks *a,size_t i){return &a->data.at(i);}
int32_t mtmd_tokenize_from_parts(const mtmd_context *,mtmd_input_chunks *a,
                                  const mtmd_input_part *const *pieces,size_t count,bool add_special) {
    assert(count>=4&&count<=6&&!add_special);
    assert(pieces[0]->text->parse_special&&Text(pieces[0]->text->text)=="<|im_start|>user\n");
    assert(!pieces[count-2]->text->parse_special&&Text(pieces[count-2]->text->text)==question);
    assert(pieces[count-1]->text->parse_special);
    assert(Text(pieces[count-1]->text->text)=="<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    a->data.push_back({false,4,4});
    for(size_t i=1;i<count-2;++i){
        assert(!pieces[i]->text&&pieces[i]->bitmap->id==int(i));
        if(i>1)a->data.push_back({false,2,2});
        a->data.push_back({true,64,8});
    }
    a->data.push_back({false,12,12});
    return 0;
}
mtmd_input_chunk_type mtmd_input_chunk_get_type(const mtmd_input_chunk*c){
    return c->image?MTMD_INPUT_CHUNK_TYPE_IMAGE:MTMD_INPUT_CHUNK_TYPE_TEXT;
}
size_t mtmd_input_chunk_get_n_tokens(const mtmd_input_chunk*c){return c->tokens;}
llama_pos mtmd_input_chunk_get_n_pos(const mtmd_input_chunk*c){return c->pos;}
size_t mtmd_helper_get_n_tokens(const mtmd_input_chunks *a){
    size_t n=0;for(auto &c:a->data)n+=c.tokens;return n;
}
llama_pos mtmd_helper_get_n_pos(const mtmd_input_chunks*a){
    llama_pos n=0;for(auto &c:a->data)n+=c.pos;return n;
}
int32_t mtmd_helper_eval_chunk_single(mtmd_context *,llama_context *,const mtmd_input_chunk*c,
    llama_pos start,llama_seq_id seq,int32_t batch,bool logits,llama_pos *next){
    assert(*next==start&&seq==0&&batch==256);
    ++eval_count;
    if(logits){assert(c->tokens==12);++logits_count;}
    if(c->image)*next=start+c->pos+int(fail_position);
    else *next+=c->pos;
    return 0;
}

constexpr int RTLD_NOW=0,RTLD_LOCAL=0;
void *dlopen(const char *,int){return (void*)&frames;}
void dlclose(void*){}
void unused(){}
void *dlsym(void *, const char*name){
#define FN(f) if(!std::strcmp(name,#f))return reinterpret_cast<void*>(&f)
    FN(mtmd_bitmap_free);FN(mtmd_free);FN(mtmd_input_chunks_init);FN(mtmd_input_chunks_free);
    FN(mtmd_input_chunks_size);FN(mtmd_input_chunks_get);FN(mtmd_tokenize_from_parts);
    FN(mtmd_input_chunk_get_type);FN(mtmd_input_chunk_get_n_tokens);FN(mtmd_input_chunk_get_n_pos);
    FN(mtmd_helper_get_n_tokens);FN(mtmd_helper_get_n_pos);FN(mtmd_helper_eval_chunk_single);
    return reinterpret_cast<void*>(&unused);
}
#define S_ISREG(m) ((m)&_S_IFREG)
#define R_OK 4
#define access _access
#define stat _stat64
#include "vision.hpp"

#include "policy_test.hpp"
#include "token_counts_test.hpp"
#include "expert_test.hpp"

int main(){
    verify_policy();
    verify_expert_advice();
    verify_token_counts();
    char here[2048]{};
    assert(_getcwd(here,sizeof(here))&&here[1]==':');
    Text path=Text(here+2)+"/verify.cpp";
    std::replace(path.begin(),path.end(),'\\','/');
    _putenv_s("CB_MMPROJ",path.c_str());
    _putenv_s("CB_NO_THINK","1");
    _putenv_s("CB_IMAGE_TOKENS","512");
    _putenv_s("CB_IMAGE_MIN_TOKENS","8");
    _putenv_s("CB_VISION_DEVICE","CPU");
    Text list;
    for(int n=1;n<=3;++n) {
        if(n>1)list+=":";
        list+=path;
        Vision v(list);
        for(int i=1;i<=n;++i)v.pictures.emplace_back(new mtmd_bitmap{i},mtmd_bitmap_free);
        const int total=16+64*n+2*(n-1);
        const int positions=16+8*n+2*(n-1);
        eval_count=logits_count=0;
        frames=0;
        try {v.prefill(nullptr,256,total+127,question,128); assert(false);}
        catch(const Reject &e){assert(e.message.find(to_string(total))!=Text::npos);}
        assert(!eval_count&&!frames);
        for(int rep=1;rep<=2;++rep) {
            assert(v.prefill(nullptr,256,total+128,question,128)==size_t(total));
            assert(v.positions==positions&&v.image_tokens==64*n);
            assert(eval_count==rep*(2*n+1)&&logits_count==rep);
            assert(frames==size_t(rep*(1+n)));
        }
        fail_position=true;
        try{v.prefill(nullptr,256,1024,question,128);assert(false);}
        catch(const Error &e){assert(e.message.find("位置")!=Text::npos);}
        fail_position=false;
    }
    for(const Text &bad:{list+":"+path,list+":",Text("relative.jpg")}){
        try{Vision v(bad);assert(false);}catch(const Error&){}
    }
    puts("PASS 1/2/3 ordered images, literal question, context limit, exact positions, repeat, invalid paths, and extra image rejection");
}
