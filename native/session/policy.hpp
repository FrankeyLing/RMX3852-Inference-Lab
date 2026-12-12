#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <string>

namespace cb_policy {
using std::string;
using std::to_string;
using Options = std::map<string, string>;
struct Invalid { const char *message; };
struct Model { const char *file; int64_t size; int batch, layers; };
constexpr Model models[] = {
    {"MiniCPM5-2B-Q4_K_M.gguf",1561318368,256,0},
    {"LFM3-1.7B-Q4_K_M.gguf",1099627808,512,0},
    {"Qwen3.5-0.8B-Q4_0.gguf",563036064,1024,0},
    {"Qwen3.5-4B-Q4_K_M.gguf",2740937888,512,0},
    {"Qwen3.5-9B-Q4_K_M.gguf",5680522464,256,14},
    {"gemma-4-E4B-it-Q4_K_M.gguf",4977171584,256,21},
    {"K2-Horizon-7B-Q4_K_M.gguf",5592217984,256,14}
};
inline string basename_of(const string &path) {
    return path.substr(path.find_last_of('/') + 1);
}
struct Config {
    int model, ctx;
    string mode, effort;
    uint32_t budget;
    bool images;
    string tag() const {
        if (model != 6) return "think";
        if (effort == "medium") return "ifm|think_fast";
        if (effort == "low") return "ifm|think_faster";
        return "ifm|think";
    }
    // Reserve the entire template delimiter inside the thought budget.
    string transition() const {
        if (model==5) return "\n<channel|>";
        if (model==6) return "\n</"+tag()+">\n";
        if (model==1) return "</think>";
        return "\n</think>\n\n";
    }
    bool accepts(const string &prompt, uint32_t limit) const {
        if (prompt.empty() || prompt.find('\0') != string::npos || limit<=budget || limit>=uint32_t(ctx))
            return false;
        const uint32_t answer = limit-budget;
        if (answer!=512 && answer!=1024 && answer!=2048 && answer!=4096) return false;
        if (images) return true; // Vision generates its own role delimiters.
        string suffix;
        if (model == 5) {
            const bool enabled = prompt.rfind("<bos><|turn>system\n<|think|>\n<turn|>\n",0) == 0;
            if (enabled != bool(budget)) return false;
            suffix = "<|turn>model\n";
        } else if (model == 6) {
            suffix = "<|ifm|im_start|>assistant\n<" + tag() + ">\n";
            if (!budget) suffix += "</ifm|think>\n";
        } else {
            suffix = "<|im_start|>assistant\n<think>";
            if (model != 1) suffix += "\n";
            if (!budget) suffix += model == 1 ? "</think>" : "\n</think>\n\n";
        }
        return prompt.size() >= suffix.size() &&
               prompt.compare(prompt.size()-suffix.size(), suffix.size(), suffix) == 0;
    }
};

inline Options collect(char *const *env) {
    Options result;
    for (; *env; ++env) {
        if ((*env)[0] != 'C' || (*env)[1] != 'B' || (*env)[2] != '_') continue;
        const string entry(*env);
        const auto pos = entry.find('=');
        if (pos == string::npos || pos == entry.size()-1 ||
            !result.emplace(entry.substr(0,pos), entry.substr(pos+1)).second)
            throw Invalid{"启动选项重复或缺少取值。"};
    }
    return result;
}

// Consume every option exactly once. Reject stale switches before allocating weights.
inline Config parse(const char *const *args, Options options) {
    auto take = [&](const char *key) {
        const auto it = options.find(key);
        if (it == options.end() || it->second.empty()) throw Invalid{"缺少模型启动选项。"};
        string value = it->second;
        options.erase(it);
        return value;
    };
    auto require = [&](const char *key, const string &expected) {
        if (take(key) != expected) throw Invalid{"计算模式与模型参数不一致。"};
    };
    const string id = take("CB_MODEL_ID");
    if (id.size()!=1 || id[0]<'0' || id[0]>'6') throw Invalid{"模型编号无效。"};
    const int i = id[0]-'0';
    const Model &m = models[i];
    if (basename_of(args[1]) != m.file) throw Invalid{"模型文件与选择的模型不符。"};
    const string mode = take("CB_MODE");
    const bool quick = mode=="QUICK" || mode=="QUICK_JOINT";
    const bool joint = mode=="QUICK_JOINT" || mode=="FULL_JOINT";
    if (!quick && !joint && mode!="FULL") throw Invalid{"计算模式无效。"};
    const bool cpu = string(args[2])=="CPU";
    if ((cpu && (i<3 || mode!="FULL")) || (!cpu && string(args[2])!="HTP0"))
        throw Invalid{"设备不支持所选的计算模式。"};
    int ctx = 0;
    for (int window : {4096,8192,16384,32768,65536})
        if (to_string(window)==args[3] && (i<3 || window<=16384)) ctx=window;
    if (!ctx) throw Invalid{"此模型不支持所选的上下文窗口。"};
    require("CB_CONTEXT",to_string(ctx));
    const int batch = cpu ? 128 : m.batch;
    if (to_string(batch)!=args[4] || to_string(i==1 && quick ? batch : batch/2)!=args[5] ||
        string(args[6])!=(cpu ? "4" : "5") || string(args[7])!="q8_0")
        throw Invalid{"计算批次、线程数或缓存格式无效。"};
    require("CB_SPARSE",quick?"1":"0");
    require("CB_JOINT",joint?"1":"0");
    const bool long_lfm = i==1 && ctx>=8192;
    const bool decode = long_lfm && quick && !joint;
    if (quick) require("CB_SPARSE_KEEP",long_lfm?"3584":"1536");
    require("CB_SPARSE_DECODE_KEEP",decode?"4096":"0");
    require("CB_SPARSE_FUSE",decode?"1":"0");
    require("CB_CODE_ANCHORS",decode?"1":"0");
    if (decode) require("CB_SPARSE_DECODE_REFRESH","32");
    if (joint) {
        require("CB_JOINT_MIN",to_string(i==1 ? std::min(31488,ctx/2) : 2048));
        const string verify = take("CB_JOINT_VERIFY");
        if (verify!="0" && verify!="1") throw Invalid{"双设备校验选项无效。"};
    }
    const bool images = options.count("CB_IMAGES") != 0;
    if (images) {
        if (i!=3 || basename_of(take("CB_MMPROJ"))!="mmproj-Qwen3.5-4B-F16.gguf")
            throw Invalid{"图片识别组件与模型不匹配。"};
        take("CB_IMAGES");
        require("CB_VISION_DEVICE","CPU");
        require("CB_IMAGE_MIN_TOKENS","8");
        require("CB_IMAGE_TOKENS","512");
    }
    if (!cpu && m.layers) require("CB_ACCEL_LAYERS",to_string(m.layers));
    if (!cpu && (m.layers || images)) require("CB_SAFE_HOST","1");
    const string raw = take("CB_THINK_BUDGET"), effort = take("CB_EFFORT");
    uint32_t budget = 0;
    for (int n : {2048,4096,8192}) if (raw==to_string(n)) budget=n;
    if (budget+512>=uint32_t(ctx) || raw!=to_string(budget) || (!budget && effort!="off") ||
        (budget && (i==6 ? effort!="low" && effort!="medium" && effort!="high" : effort!="on")))
        throw Invalid{"思考档位或长度与模型不匹配。"};
    require("CB_NO_THINK",budget?"0":"1");
    if (!options.empty()) throw Invalid{"存在冲突或未知的模型选项。"};
    return {i,ctx,mode,effort,budget,images};
}
} // namespace cb_policy
