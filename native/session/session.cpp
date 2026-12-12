#include "llama.h"
#include "policy.hpp"
#include <cstdint>

extern "C" bool cb_setup_ok();
extern "C" void cb_reset_usage();
extern "C" int cb_usage(int joint);
extern "C" uint64_t cb_joint_steps();
#include "codeanchors.hpp"
#include "ggml-backend.h"
#include "mtmd-helper.h"
#include "llama-ext.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <signal.h>
#include <sys/stat.h>
#include <dlfcn.h>
#include <unistd.h>
#ifdef CB_FLASH_ONLY
#include <fcntl.h>
#include <sys/file.h>
#include "row_api.h"
#ifdef CB_EXPERT_ADVICE
#include "expert_advice.hpp"
#endif
#endif

namespace {
using Clock = std::chrono::steady_clock;
using Text = std::string;
using Tokens = std::vector<llama_token>;
using std::to_string;
using Time = Clock::time_point;
double ms(Time from, Time to = Clock::now()) {
    return std::chrono::duration<double, std::milli>(to - from).count();
}

struct Closed {};
struct Error { Text message; };
struct Reject { Text message; };
#ifdef CB_DEVICE_BENCH
// Used only by the standalone benchmark. Never include token IDs in the application log.
static unsigned long long metric(const char *path, const char *key) {
    FILE *f = std::fopen(path,"r");
    if (!f) throw Error{"无法打开进程统计。"};
    char line[512];
    unsigned long long v=0;
    bool found=false;
    while (std::fgets(line,sizeof(line),f)) {
        if (!std::strncmp(line,key,std::strlen(key)) &&
            std::sscanf(line+std::strlen(key),"%llu",&v)==1) { found=true; break; }
    }
    std::fclose(f);
    if (!found) throw Error{"进程统计缺少必需字段。"};
    return v;
}
static void observe(const char *stage, int pos=-1, int token=-1) {
    const auto t=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now().time_since_epoch()).count();
    const auto rb=metric("/proc/self/io","read_bytes:");
    const auto hwm=metric("/proc/self/status","VmHWM:");
    std::fprintf(stderr,"bench %s %d %d %lld %llu %llu\n",stage,pos,token,(long long)t,rb,hwm);
}
#else
static inline void observe(const char *,int=-1,int=-1) {}
#endif
int wire = -1;

// File descriptor 1 is redirected to stderr before initializing vendor libraries.
// Only the saved descriptor may carry protocol bytes.
void send_all(const char * p, size_t left) {
    while (left) {
        const ssize_t n = write(wire, p, left);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw Closed{};
        p += n;
        left -= n;
    }
}
void frame(char type, const Text & body) {
    const uint32_t n = static_cast<uint32_t>(body.size());
    const char header[] = {type, char(n >> 24), char(n >> 16), char(n >> 8), char(n)};
    send_all(header, sizeof(header));
    send_all(body.data(), body.size());
}
#include "token_counts.hpp"
#ifdef CB_FLASH_ONLY
#include "flash.hpp"
#endif

void receive(void * ptr, size_t left) {
    char * p = static_cast<char *>(ptr);
    while (left) {
        const ssize_t n = read(STDIN_FILENO, p, left);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw Closed{};
        p += n;
        left -= n;
    }
}
uint32_t read_number() {
    unsigned char b[4];
    receive(b, sizeof(b));
    return (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) | (uint32_t(b[2]) << 8) | b[3];
}
int number(const char * arg, int lo, int hi) {
    char * end = nullptr;
    long n = std::strtol(arg, &end, 10);
    if (*arg == 0 || *end != 0 || n < lo || n > hi) throw Error{"启动参数超出允许范围。"};
    return static_cast<int>(n);
}
#include "vision.hpp"

bool safe_host() {
    const char *flag = std::getenv("CB_SAFE_HOST");
    if (!flag || !std::strcmp(flag, "0")) return false;
    if (!std::strcmp(flag, "1")) return true;
    throw Error{"主机兼容模式参数无效。"};
}
void logger(ggml_log_level level, const char * text, void *) {
#ifdef CB_FLASH_ONLY
    flash::log(text);
#endif
#ifdef CB_DEVICE_BENCH
    if (level == GGML_LOG_LEVEL_DEBUG && std::strstr(text, " profile-op ")) std::fputs(text, stderr);
#endif
    if (level == GGML_LOG_LEVEL_DEBUG && std::strstr(text, "assigned to device ")) {
        std::fputs(text, stderr);
    }
    if (level == GGML_LOG_LEVEL_DEBUG && std::strstr(text, "## SPLIT #")) {
        std::fprintf(stderr, "%s\n", text);
    }
    if (level >= GGML_LOG_LEVEL_INFO) std::fputs(text, stderr);
}

static ggml_backend_dev_t get_device(const Text &name) {
    auto dev = ggml_backend_dev_by_name(name.c_str());
    if (!dev) throw Error{"未找到计算设备 " + name + "。"};
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(dev, &props);
    std::fprintf(stderr, "session device name=%s description=%s async=%d events=%d\n",
                 ggml_backend_dev_name(dev), ggml_backend_dev_description(dev),
                 int(props.caps.async), int(props.caps.events));
    return dev;
}
static void allocation_report(const llama_context * ctx, const llama_model * model,
                              ggml_backend_dev_t requested) {
    const int ndev = llama_model_n_devices(model);
    if (requested && ndev != 1) throw Error{"实际加速设备数量异常。"};
    for (int i = 0; i < ndev; ++i) {
        const auto dev = llama_model_get_device(model, i);
        if (requested && dev != requested) throw Error{"模型使用的设备顺序与配置不符。"};
        std::fprintf(stderr, "session model device[%d]=%s\n", i, ggml_backend_dev_name(dev));
    }
    // Buffer names distinguish e.g. HTP0-HOST from actual HTP model allocations.
    // Context includes cached keys/values, rotation tables and recurrent state.
    for (const auto & item : llama_get_memory_breakdown(ctx)) {
        const auto buft = item.first;
        const auto dev = ggml_backend_buft_get_device(buft);
        const auto & value = item.second;
        std::fprintf(stderr, "session memory device=%s buffer=%s weight_bytes=%zu context_bytes=%zu compute_bytes=%zu\n",
                     dev ? ggml_backend_dev_name(dev) : "host", ggml_backend_buft_name(buft),
                     value.model, value.context, value.compute);
    }
}

// A single Unicode character can be split between several byte-level tokens.
// Keep an incomplete suffix until a future token supplies the remaining bytes.
Text extract_text(Text & pending, bool final) {
    Text result;
    size_t i = 0;
    while (i < pending.size()) {
        const unsigned char lead = pending[i];
        size_t count = lead < 128 ? 1 : lead >= 194 && lead <= 223 ? 2 :
            lead >= 224 && lead <= 239 ? 3 : lead >= 240 && lead <= 244 ? 4 : 0;
        for (size_t j = 1; j < count && i + j < pending.size(); ++j) {
            const unsigned char trail = pending[i + j];
            if ((trail & 192) != 128 || (j == 1 && (
                (lead == 224 && trail < 160) || (lead == 237 && trail >= 160) ||
                (lead == 240 && trail < 144) || (lead == 244 && trail >= 144)))) {
                count = 0;
                break;
            }
        }
        if (count == 0) {
            result += "\xef\xbf\xbd";
            ++i;
        } else if (i + count > pending.size()) {
            if (final) i = pending.size();
            break;
        } else {
            result.append(pending, i, count);
            i += count;
        }
    }
    pending.erase(0, i);
    return result;
}

struct Session {
#ifdef CB_FLASH_ONLY
    flash::Pair shards;
#ifdef CB_EXPERT_ADVICE
    first_shard::Advice expert;
#endif
#endif
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch{nullptr, llama_batch_ext_free};
    std::unique_ptr<Vision> vision;
    const llama_vocab * vocab = nullptr;
    llama_memory_t mem = nullptr;
    ggml_backend_dev_t devices[3]{};
    Tokens cache;
    int capacity = 0;
    int step = 0;
    int vocab_size = 0;
    Text ready;
    bool logits_valid = false;
    const cb_policy::Config &config;
    llama_token opening = LLAMA_TOKEN_NULL, closing = LLAMA_TOKEN_NULL;
    std::vector<bool> reserved;
    Tokens transition;

    explicit Session(char **argv, const cb_policy::Config &options) : config(options) {
        const auto start = Clock::now();
        const Text device(argv[2]);
        const bool cpu = device == "CPU" || device == "none";
        capacity = number(argv[3], 16, 1048576);
        step = number(argv[4], 1, 65536);
        const int ubatch = number(argv[5], 1, step);
        const int threads = number(argv[6], 1, 128);
        const Text type(argv[7]);
        if (type != "q8_0" && type != "f16") throw Error{"缓存格式无效。"};
        if (config.images) {
            vision = std::make_unique<Vision>(std::getenv("CB_IMAGES"),cb_policy::vision_spec(config.model),!config.budget);
        }
        if (!cpu) devices[0] = get_device(device);
        std::fprintf(stderr, "session device=%s threads=%d ctx=%d batch=%d ubatch=%d cache=%s\n",
                     device.c_str(), threads, capacity, step, ubatch, type.c_str());
        std::fprintf(stderr, "hardware %s\n", llama_print_system_info());
        auto mp = llama_model_default_params();
        mp.devices = devices;
        mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
        mp.tensor_split = nullptr;
        mp.n_gpu_layers = cpu ? 0 : 99;
        if (const char *layers = std::getenv("CB_ACCEL_LAYERS"); !cpu && layers) {
            if (!*layers || std::strspn(layers, "0123456789") != std::strlen(layers))
                throw Error{"加速层数必须是 1 到 99 之间的整数。"};
            mp.n_gpu_layers = number(layers, 1, 99);
        }
        if (safe_host()) {
            mp.no_host = true;
            mp.use_extra_bufts = false;
            mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        }
        std::fprintf(stderr, "session allocation accel_layers=%d safe_host=%d\n", mp.n_gpu_layers, int(safe_host()));
        mp.load_mtp = false;
#ifdef CB_FLASH_ONLY
        model.reset(shards.load(argv[1],config.table,mp));
#else
        mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
        model.reset(llama_model_load_from_file(argv[1], mp));
#endif
        if (!model) throw Error{"无法载入模型，请检查模型文件和可用内存。"};
#ifdef CB_FLASH_ONLY
        shards.configure(model.get());
#ifdef CB_EXPERT_ADVICE
        expert.prepare(shards.original,shards.descriptors[0],shards.files[0].c_str(),model.get());
#endif
#endif
        vocab = llama_model_get_vocab(model.get());
        if (!vocab || (vocab_size = llama_vocab_n_tokens(vocab)) <= 0) throw Error{"模型词表不可用。"};
        // Match atomic vocabulary controls only, never substrings of ordinary text or code.
        const Text open = config.model == 5 ? "<|channel>" : "<" + config.tag() + ">";
        const Text close = config.model == 5 ? "<channel|>" : "</" + config.tag() + ">";
        reserved.resize(vocab_size);
        for (int id = 0; id < vocab_size; ++id) {
            const char *token = llama_vocab_get_text(vocab,id);
            if (!token || *token != '<') continue;
            const Text value(token);
            if (value == open) opening = id;
            if (value == close) closing = id;
            reserved[id] = value == open || value == close ||
                    (config.model == 5 && value == "<|think|>") ||
                    (config.model == 6 && (value == "<ifm|think>" || value == "</ifm|think>" ||
                    value == "<ifm|think_fast>" || value == "</ifm|think_fast>" ||
                    value == "<ifm|think_faster>" || value == "</ifm|think_faster>"));
        }
        if (opening == LLAMA_TOKEN_NULL || closing == LLAMA_TOKEN_NULL)
            throw Error{"词表缺少所选模式的思考标记。"};
        if (config.budget) {
            const Text delimiter = config.transition();
            transition.resize(delimiter.size()+2);
            const int n=llama_tokenize(vocab,delimiter.data(),int(delimiter.size()),transition.data(),
                                       int(transition.size()),false,true);
            if (n<=0 || n>int(config.budget)) throw Error{"无法编码思考结束标记。"};
            transition.resize(n);
            if (std::count(transition.begin(),transition.end(),closing)!=1)
                throw Error{"思考结束标记与模型词表不符。"};
        }
        const int trained = llama_model_n_ctx_train(model.get());
        if (trained > 0 && capacity > trained) throw Error{"设置的上下文窗口超出了模型支持的长度。"};

        auto cp = llama_context_default_params();
#ifdef CB_FLASH_ONLY
        cp.ctx_type=LLAMA_CONTEXT_TYPE_DEFAULT;
        cp.moe_cache_size=0;
        cp.moe_cache_cpu_share=0;
#endif
        cp.n_ctx = capacity;
        cp.n_batch = step;
        cp.n_ubatch = ubatch;
        cp.n_threads = cp.n_threads_batch = threads;
        cp.n_seq_max = 1;
        cp.n_outputs_max = cp.n_outputs_max_per_seq = 1;
        cp.swa_full = false;
        cp.type_k = cp.type_v = type == "q8_0" ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.no_perf = false;
        cp.offload_kqv = cp.op_offload = !cpu;
        if (safe_host()) cp.op_offload = false;
        ctx.reset(llama_init_from_model(model.get(), cp));
        if (!ctx) throw Error{"无法分配模型上下文，请调小窗口后重试。"};
        allocation_report(ctx.get(), model.get(), devices[0]);
        mem = llama_get_memory(ctx.get());
        batch.reset(llama_batch_ext_init(ctx.get()));
        if (!mem || !batch) throw Error{"无法创建推理缓存。"};
        capacity = std::min(capacity, int(llama_n_ctx_seq(ctx.get())));
#ifdef CB_FLASH_ONLY
        if (capacity != config.ctx) throw Error{"原版实际窗口为 " + to_string(capacity) +
            " 个词元，未能按所选窗口加载。"};
#endif
        step = std::min(step, int(llama_n_batch(ctx.get())));
        if (capacity <= 0 || step <= 0) throw Error{"模型上下文参数无效。"};
        cache.reserve(capacity);
        if (vision) vision->initialize(model.get(), threads);
        if (!cb_setup_ok()) throw Error{"无法初始化所选注意力模式，请检查图形驱动或使用单设备。"};
        ready = "{\"ctx\":" + to_string(capacity) + ",\"batch\":" + to_string(step) +
                ",\"ubatch\":" + to_string(llama_n_ubatch(ctx.get())) + ",\"device\":\"" + device +
                "\",\"cache\":\"" + type + "\",\"load_ms\":" + to_string(ms(start));
        ready += ",\"model\":" + to_string(config.model) + ",\"mode\":\"" + config.mode +
                 "\",\"thinking_budget\":" + to_string(config.budget) + ",\"effort\":\"" + config.effort + "\"";
        const uint64_t bytes = llama_model_size(model.get()), params = llama_model_n_params(model.get());
        const auto format = llama_model_ftype(model.get());
        auto expected = LLAMA_FTYPE_MOSTLY_Q4_K_M;
        const char *quant = "Q4_K_M";
        uint64_t expected_bytes = 0, expected_params = 0;
        switch (config.model) {
            case 2: expected = LLAMA_FTYPE_MOSTLY_Q4_0; quant = "Q4_0"; break;
            case 7: expected = LLAMA_FTYPE_MOSTLY_Q3_K_M; quant = "Q3_K_M";
                    expected_bytes = 4662675456ULL; expected_params = 8953803264ULL; break;
            case 8: expected = LLAMA_FTYPE_MOSTLY_IQ2_XXS; quant = "UD-IQ2_XXS";
                    expected_bytes = 7195047936ULL; expected_params = 26895998464ULL; break;
            case 9: expected = LLAMA_FTYPE_MOSTLY_Q3_K_M; quant = "Q3_K_M";
                    expected_bytes = 4543681024ULL; expected_params = 8999892096ULL; break;
            case 10: expected = LLAMA_FTYPE_MOSTLY_Q3_K_M; quant = "Q3_K_M";
                     expected_bytes = 4543648912ULL; expected_params = 8999835008ULL; break;
#ifdef CB_FLASH_ONLY
            case cb_policy::flash_id:
                expected=LLAMA_FTYPE_MOSTLY_IQ1_S; quant="UD-IQ1_S";
                expected_bytes=21261327872ULL; expected_params=56376690560ULL;
                ready+=",\"mapped\":1,\"row_capacity\":4096,\"row_bytes\":72,\"skipped\":30";
                ready+=",\"debug_limits\":"+to_string(int(config.debug_limits));
#ifdef CB_EXPERT_ADVICE
                ready+=expert.ready();
#endif
                break;
#endif
        }
        if (!bytes || !params || format != expected ||
            (expected_bytes && (params!=expected_params || bytes!=expected_bytes)))
            throw Error{"权重大小或量化类型与模型清单不符。"};
        ready += ",\"weight_bytes\":" + to_string(bytes) + ",\"parameters\":" + to_string(params) +
                 ",\"quantization\":\"" + quant + "\"";
        if (vision) ready += ",\"images\":" + to_string(vision->pictures.size()) +
                              ",\"vision_load_ms\":" + to_string(vision->load_ms);
        ready += "}";
    }

    void clear() {
        llama_synchronize(ctx.get());
        llama_memory_clear(mem, true);
        cache.clear();
        logits_valid = false;
    }

    Tokens tokenize(const Text & text, uint32_t limit) const {
        if (text.empty() || limit == 0) throw Reject{"请输入问题并设置回答长度。"};
        bool add_special = true;
        const llama_token bos = llama_vocab_bos(vocab);
        if (bos != LLAMA_TOKEN_NULL && llama_vocab_get_add_bos(vocab)) {
            const char * marker = llama_vocab_get_text(vocab, bos);
            if (marker && *marker && text.compare(0, std::strlen(marker), marker) == 0) add_special = false;
        }
        Tokens input(std::min(text.size() + 8, size_t(capacity) + 8));
        const int n = llama_tokenize(vocab, text.data(), int(text.size()), input.data(), int(input.size()),
                                     add_special, true);
        if (n == 0 || n == INT32_MIN) throw Reject{"输入内容无法分词。"};
        const int count = n < 0 ? -n : n;
        if (uint64_t(count) + limit > uint64_t(capacity)) {
            throw Reject{"上下文不足：输入 " + to_string(count) + " 个词元，预留输出 " +
                         to_string(limit) + " 个词元，窗口 " + to_string(capacity) + " 个词元。"};
        }
        input.resize(count);
        if (n < 0 && llama_tokenize(vocab, text.data(), int(text.size()), input.data(), count,
                                     add_special, true) != count) throw Reject{"无法读取完整输入。"};
        return input;
    }

    size_t reuse(const Tokens & input) {
        size_t keep = 0;
        while (keep < cache.size() && keep < input.size() && input[keep] == cache[keep]) ++keep;
        if (cache.empty()) return 0;
        if (llama_memory_seq_pos_max(mem, 0) != int(cache.size()) - 1) {
            clear();
            return 0;
        }
        if (keep == cache.size() && (keep < input.size() || logits_valid)) return keep;
        // Backing up to an earlier prompt invalidates the most recent logits.
        if (keep == input.size()) --keep;
        const bool has_window = llama_model_n_swa(model.get()) > 0;
        if (!keep || (has_window && llama_memory_seq_pos_min(mem, 0) > 0) ||
            !llama_memory_seq_rm(mem, 0, llama_pos(keep), -1) ||
            llama_memory_seq_pos_max(mem, 0) != int(keep) - 1) {
            // Hybrid recurrent models can have only their latest state available.
            clear();
            return 0;
        }
        cache.resize(keep);
        logits_valid = false;
        return keep;
    }

    void decode(const llama_token * p, int size, bool output) {
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < size; ++i) {
            const llama_pos pos = (vision ? vision->positions : 0) + llama_pos(cache.size() + i);
            const int idx = llama_batch_ext_add_token(batch.get(), 0, p[i]);
            if (idx != i || !llama_batch_ext_set_pos(batch.get(), idx, &pos) ||
                !llama_batch_ext_set_output_logits(batch.get(), idx, output && i + 1 == size)) {
                throw Error{"无法建立输入批次。"};
            }
        }
        const int rc = llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) throw Error{"推理中断，错误代码为 " + to_string(rc) + "。"};
        cache.insert(cache.end(), p, p + size);
        logits_valid = output;
    }

    llama_token next(bool thinking, bool allow_open) {
        // get_logits_ith synchronizes the asynchronous device work.
        const float * scores = llama_get_logits_ith(ctx.get(), -1);
        if (!scores) throw Error{"推理未返回候选词。"};
        int best = -1;
        for (int i = 0; i < vocab_size; ++i) {
            if (reserved[i] && !(allow_open && i == opening) && !(thinking && i == closing)) continue;
            if (std::isnan(scores[i])) throw Error{"计算设备返回了无效的数值。"};
            if (best < 0 || scores[i] > scores[best]) best = i;
        }
        if (best < 0 || !std::isfinite(scores[best])) throw Error{"计算设备返回了无效的数值。"};
        return best;
    }

    Text piece(llama_token id, bool special = false) const {
        char buf[512];
        int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, special);
        if (n >= 0) return Text(buf, n);
        if (n < -65536) throw Error{"模型返回的单个词元过长。"};
        Text s(-n, '\0');
        if (llama_token_to_piece(vocab, id, s.data(), -n, 0, special) != -n)
            throw Error{"无法解析模型返回的文本。"};
        return s;
    }

    void answer(const Text & prompt, uint32_t limit) {
        if (!config.accepts(prompt,limit)) throw Reject{"消息模板或输出上限与思考设置不匹配。"};
        observe("begin");
#ifdef CB_FLASH_ONLY
        shards.start(model.get());
#ifdef CB_EXPERT_ADVICE
        expert.start();
#endif
#endif
        cb_reset_usage();
        const auto start = Clock::now();
        if (vision) {
            if (!cache.empty() || vision->positions) {
                clear();
                vision->positions = 0;
            }
            const size_t n = vision->prefill(ctx.get(), step, capacity, prompt, limit);
            generate(start, start, Clock::now(), n, 0, limit);
            return;
        }
        const Tokens input = tokenize(prompt, limit);
        if (const char *mode=std::getenv("CB_CODE_ANCHORS"); mode && !std::strcmp(mode,"1")) {
            std::vector<uint32_t> ends; ends.reserve(input.size());
            Text decoded; decoded.reserve(prompt.size());
            for (llama_token t:input){
                decoded+=piece(t,true);
                ends.push_back(uint32_t(decoded.size()));
            }
            const auto anchors=rapidcode::select(decoded,ends);
            if(setenv("CB_DECODE_ANCHORS",anchors.c_str(),1))throw Error{"无法设置本地代码检索参数。"};
            std::fprintf(stderr,"code anchor count=%zu ms=%.2f\n",
                anchors.empty()?size_t(0):size_t(1)+std::count(anchors.begin(),anchors.end(),','),ms(start));
        }
        const size_t reused = reuse(input);
        auto progress = start;
        const auto pre_start = Clock::now();
        while (cache.size() < input.size()) {
            const int count = std::min(size_t(step), input.size() - cache.size());
            const bool last = cache.size() + count == input.size();
            decode(input.data() + cache.size(), count, last);
            llama_synchronize(ctx.get());
            observe("prefill",int(cache.size()));
            if (!last && ms(progress) >= 1000.0) {
                frame('P', "{\"done\":" + to_string(cache.size()) + ",\"total\":" + to_string(input.size()) + "}");
                progress = Clock::now();
            }
        }
        const auto pre_end = Clock::now();
#ifdef CB_EXPERT_ADVICE
        expert.finish_prefill();
#endif
        generate(start, pre_start, pre_end, input.size(), reused, limit);
    }

    void generate(Time start, Time pre_start, Time pre_end, size_t count, size_t reused, uint32_t limit) {
        Text pending;
        Time first_text{};
        Time first_token{};
        Time last_token{};
        TokenCounts counts;
        size_t output_size = 0;
        // Gemma generates the thought channel itself and may answer directly.
        bool allow_open = config.model == 5 && config.budget;
        bool thinking = config.budget && !allow_open;
        bool forced = false;
        Text header;
        const uint32_t answer_limit=limit-config.budget;
        while (counts.answer_tokens() < answer_limit) {
            llama_token id = next(thinking, allow_open);
            if (allow_open) {
                allow_open = false;
                if (id == opening) {
                    thinking = true;
                    header = "thought\n";
                }
            }
            const char *marker = llama_vocab_get_text(vocab, id);
            const bool stop = llama_vocab_is_eog(vocab,id) || (marker &&
                    (!std::strcmp(marker, "<turn|>") || !std::strcmp(marker,"<|ifm|im_end|>") ||
                     !std::strcmp(marker, "<|ifm|endoftext|>") || !std::strcmp(marker,"<|im_end|>") ||
                     !std::strcmp(marker, "<|im_start|>") || !std::strcmp(marker,"</s>")));
            if (!thinking && stop) break;
            last_token = Clock::now();
            observe("sample",int(counts.total()+1),id);
            if (!counts.total()) first_token = last_token;
            if (thinking && (id==closing || stop || counts.thinking_tokens()+transition.size()>=config.budget)) {
                forced = id!=closing;
                thinking = false;
                pending.clear();
                header.clear();
                // A forced close must include the surrounding newlines used by this model.
                // Only count tokens that are actually written to the model cache.
                const uint32_t n=forced ? uint32_t(transition.size()) : 1;
                decode(forced ? transition.data() : &closing, int(n), true);
                counts.close_thinking(n, Clock::now());
                continue;
            }
            if (id != opening) pending += piece(id);
            if (!header.empty()) {
                const size_t n = std::min(header.size(),pending.size());
                if (pending.compare(0,n,header,0,n) == 0) {
                    pending.erase(0,n);
                    header.erase(0,n);
                } else {
                    header.clear();
                }
            }
            const bool final_answer = !thinking && counts.answer_tokens() + 1 == answer_limit;
            Text text = extract_text(pending, final_answer);
            if (!text.empty()) {
                output_size += text.size();
                if (output_size > 16 * 1024 * 1024) throw Error{"输出过长，已停止生成。"};
                frame(thinking ? 'H' : 'T', text);
                if (!thinking && first_text == Time{} && text.find_first_not_of(" \r\n\t") != Text::npos)
                    first_text = Clock::now();
            }
            counts.token(thinking, last_token);
            if (!final_answer) decode(&id, 1, true);
        }
        if (first_text == Time{}) throw Error{"模型没有返回可显示的文本。"};
        counts.finish(Clock::now());
        const uint32_t generated = counts.total();
        const double duration = ms(first_token, last_token);
        const double rate = generated > 1 && duration > 0.0 ? 1000.0 * (generated - 1) / duration : 0.0;
        const auto end = Clock::now();
        char summary[512];
        std::snprintf(summary, sizeof(summary),
            "{\"prompt\":%zu,\"reused\":%zu,\"decoded\":%zu,\"generated\":%u,"
            "\"first_ms\":%.3f,\"first_token_ms\":%.3f,\"prefill_ms\":%.3f,"
            "\"total_ms\":%.3f,\"tps\":%.3f,\"limit\":%u",
            count, reused, count - reused, generated,
            ms(start, first_text), ms(start, first_token), ms(pre_start, pre_end), ms(start, end),
            rate, unsigned(counts.answer_tokens() == answer_limit));
        Text report(summary);
#ifdef CB_FLASH_ONLY
        report+=shards.report(model.get(),count-reused+generated-unsigned(counts.answer_tokens()==answer_limit));
#ifdef CB_EXPERT_ADVICE
        report+=expert.report();
#endif
#endif
        report += ",\"thinking_tokens\":" + to_string(counts.thinking_tokens()) + ",\"thinking_truncated\":" + to_string(forced) +
                  ",\"answer_tokens\":" + to_string(counts.answer_tokens()) + ",\"sparse_layers\":" + to_string(cb_usage(0)) +
                  ",\"joint_layers\":" + to_string(cb_usage(1)) + ",\"joint_steps\":" + to_string(cb_joint_steps());
        if (vision) report += ",\"images\":" + to_string(vision->pictures.size()) +
                ",\"image_tokens\":" + to_string(vision->image_tokens) +
                ",\"positions\":" + to_string(vision->positions) +
                ",\"vision_eval_ms\":" + to_string(vision->eval_ms);
        observe("end",int(counts.total()));
        frame('D', report + "}");
    }

    void loop() {
        frame('R', ready);
        for (;;) {
            const uint32_t n = read_number();
            const uint32_t limit = read_number();
            if (!n && !limit) {
                clear();
                frame('R', ready);
                continue;
            }
            if (n > 16 * 1024 * 1024) throw Error{"输入超过单次传输上限。"};
            Text prompt(n, '\0');
            receive(prompt.data(), n);
            try {
                answer(prompt, limit);
            } catch (const Reject & e) {
                frame('E', e.message);
            } catch (const Error & e) {
                clear();
                frame('E', e.message);
            }
        }
    }
};
} // namespace

int main(int argc, char ** argv) {
    signal(SIGPIPE, SIG_IGN);
    wire = dup(STDOUT_FILENO);
    if (wire < 0 || dup2(STDERR_FILENO, STDOUT_FILENO) < 0) return 2;
    try {
        if (argc != 8) throw Error{"启动参数不完整。"};
        const auto config = cb_policy::parse(argv,cb_policy::collect(environ));
#ifdef CB_FLASH_ONLY
        if (config.model!=cb_policy::flash_id)throw Error{"此进程只支持原版分片模型。"};
#else
        if (config.model==cb_policy::flash_id)throw Error{"原版模型必须使用独立的按行读取进程。"};
#endif
        observe("start");
        struct stat info{};
        if (stat(argv[1], &info) || !S_ISREG(info.st_mode) || info.st_size != cb_policy::models[config.model].size)
            throw Error{"模型大小与选择的模型不符。"};
        if (config.images) {
            if (stat(std::getenv("CB_MMPROJ"),&info) || !S_ISREG(info.st_mode) ||
                info.st_size!=cb_policy::vision_spec(config.model).bytes)
                throw Error{"视觉投影文件大小无效。"};
            if (Text(argv[2])=="HTP0") {
                for (const char *name : {"GGML_HEXAGON_NHMX","GGML_HEXAGON_FA_SELECT","GGML_HEXAGON_MM_SELECT"}) {
                    const char *value=std::getenv(name);
                    if (!value || std::strcmp(value,!std::strcmp(name,"GGML_HEXAGON_NHMX") ? "0" : "1"))
                        throw Error{"图片推理的计算参数不匹配。"};
                }
            }
        }
        if (safe_host() && setenv("GGML_HEXAGON_HOSTBUF", "0", 1))
            throw Error{"无法设置主机兼容模式。"};
        llama_log_set(logger, nullptr);
        ggml_log_set(logger, nullptr);
        llama_backend_init();
        try {
            Session session(argv,config);
            observe("ready");
            session.loop();
        } catch (const Closed &) {}
        llama_backend_free();
        return 0;
#ifdef CB_EXPERT_ADVICE
    } catch (const first_shard::Failure &e) {
        std::fprintf(stderr,"Expert mapping check failed: %s\n",e.what());
        try {frame('E',"原版模型的专家权重映射或随机读取范围校验失败，推理已停止。");} catch (...) {}
#endif
    } catch (const cb_policy::Invalid & e) {
        try { frame('E', e.message); } catch (...) {}
    } catch (const Error & e) {
        try { frame('E', e.message); } catch (...) {}
    } catch (...) {
        try { frame('E', "离线推理进程异常退出。"); } catch (...) {}
    }
    return 1;
}
