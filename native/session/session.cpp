#include "llama.h"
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
    if (level == GGML_LOG_LEVEL_DEBUG && std::strstr(text, "assigned to device ")) {
        std::fputs(text, stderr);
    }
    if (level == GGML_LOG_LEVEL_DEBUG && std::strstr(text, "## SPLIT #")) {
        std::fprintf(stderr, "%s\n", text);
    }
    if (level >= GGML_LOG_LEVEL_INFO) std::fputs(text, stderr);
}

static bool accelerator(const Text & name) {
    return name == "Vulkan0" || name == "GPUOpenCL";
}
static float positive_share(const Text & s) {
    if (s.empty() || s.size() > 16 || s.find_first_not_of("0123456789.") != Text::npos)
        throw Error{"请填写两个用英文逗号隔开的正数作为分层比例。"};
    char * last = nullptr;
    const float x = std::strtof(s.c_str(), &last);
    if (!std::isfinite(x) || x <= 0 || *last)
        throw Error{"分层比例必须是两个正数。"};
    return x;
}
static ggml_backend_dev_t get_device(const Text & name) {
    if (!accelerator(name) && name != "HTP0") throw Error{"不支持指定的计算设备。"};
    auto dev = ggml_backend_dev_by_name(name.c_str());
    if (!dev && name == "Vulkan0") {
        ggml_backend_load("libggml-vulkan.so");
        dev = ggml_backend_dev_by_name(name.c_str());
    }
    if (!dev) throw Error{"未找到计算设备 " + name + "。"};
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(dev, &props);
    std::fprintf(stderr, "session device name=%s description=%s async=%d events=%d\n",
                 ggml_backend_dev_name(dev), ggml_backend_dev_description(dev),
                 int(props.caps.async), int(props.caps.events));
    return dev;
}
static void set_devices(const Text & names, ggml_backend_dev_t * devices, std::vector<float> & split) {
    const auto sep = names.find('+');
    if (sep == Text::npos) {
        devices[0] = get_device(names);
        return;
    }
    const auto a = names.substr(0, sep);
    const auto b = names.substr(sep + 1);
    if (!((a == "HTP0" && accelerator(b)) || (b == "HTP0" && accelerator(a))))
        throw Error{"请指定一个图形处理器和一个神经网络处理器。"};
    const char * ratio = std::getenv("CB_SPLIT");
    if (!ratio || !*ratio) throw Error{"双设备推理需要设置分层比例。"};
    const Text s(ratio);
    const auto comma = s.find(',');
    if (comma == Text::npos || llama_max_devices() < 2) throw Error{"双设备分层参数无效。"};
    // The b13171 loader copies llama_max_devices() entries even for a two-device split.
    split.assign(llama_max_devices(), 0.0f);
    split[0] = positive_share(s.substr(0, comma));
    split[1] = positive_share(s.substr(comma + 1));
    devices[0] = get_device(a);
    devices[1] = get_device(b);
    if (devices[0] == devices[1]) throw Error{"两个设备指向同一后端。"};
    std::fprintf(stderr, "session layer split %s=%.7g %s=%.7g\n",
                 a.c_str(), split[0], b.c_str(), split[1]);
}
static void allocation_report(const llama_context * ctx, const llama_model * model,
                              ggml_backend_dev_t * devices, bool dual) {
    const int ndev = llama_model_n_devices(model);
    if (dual && ndev != 2) throw Error{"模型没有同时使用指定的两个设备。"};
    for (int i = 0; i < ndev; ++i) {
        const auto dev = llama_model_get_device(model, i);
        if (dual && dev != devices[i]) throw Error{"模型使用的设备顺序与配置不符。"};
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
    llama_token skip_open = LLAMA_TOKEN_NULL;
    llama_token skip_close = LLAMA_TOKEN_NULL;

    explicit Session(char ** argv) {
        const auto start = Clock::now();
        const Text device(argv[2]);
        const bool cpu = device == "CPU" || device == "none";
        capacity = number(argv[3], 16, 1048576);
        step = number(argv[4], 1, 65536);
        const int ubatch = number(argv[5], 1, step);
        const int threads = number(argv[6], 1, 128);
        const Text type(argv[7]);
        if (type != "q8_0" && type != "f16") throw Error{"缓存格式无效。"};
        if (const char *images = std::getenv("CB_IMAGES"); images && *images) {
            vision = std::make_unique<Vision>(images);
        }
        std::vector<float> split;
        if (!cpu) set_devices(device, devices, split);
        std::fprintf(stderr, "session device=%s threads=%d ctx=%d batch=%d ubatch=%d cache=%s\n",
                     device.c_str(), threads, capacity, step, ubatch, type.c_str());
        std::fprintf(stderr, "hardware %s\n", llama_print_system_info());
        auto mp = llama_model_default_params();
        mp.devices = devices;
        mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
        mp.tensor_split = split.empty() ? nullptr : split.data();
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
        mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
        model.reset(llama_model_load_from_file(argv[1], mp));
        if (!model) throw Error{"无法载入模型，请检查模型文件和可用内存。"};
        vocab = llama_model_get_vocab(model.get());
        if (!vocab || (vocab_size = llama_vocab_n_tokens(vocab)) <= 0) throw Error{"模型词表不可用。"};
        const char * direct = std::getenv("CB_NO_THINK");
        if (direct && std::strcmp(direct, "1") == 0) {
            // Suppress only exact vocabulary entries. No template edits, string replacement,
            // or filtering of ordinary words such as "think" in source code.
            for (int id = 0; id < vocab_size; ++id) {
                const char * s = llama_vocab_get_text(vocab, id);
                if (!s || *s != '<') continue;
                if (std::strcmp(s, "<think>") == 0) skip_open = id;
                if (std::strcmp(s, "</think>") == 0) skip_close = id;
            }
            std::fprintf(stderr, "session CB_NO_THINK=1 excluded token ids %d %d\n", skip_open, skip_close);
        }
        const int trained = llama_model_n_ctx_train(model.get());
        if (trained > 0 && capacity > trained) throw Error{"设置的上下文窗口超出了模型支持的长度。"};

        auto cp = llama_context_default_params();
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
        allocation_report(ctx.get(), model.get(), devices, !split.empty());
        mem = llama_get_memory(ctx.get());
        batch.reset(llama_batch_ext_init(ctx.get()));
        if (!mem || !batch) throw Error{"无法创建推理缓存。"};
        capacity = std::min(capacity, int(llama_n_ctx_seq(ctx.get())));
        step = std::min(step, int(llama_n_batch(ctx.get())));
        if (capacity <= 0 || step <= 0) throw Error{"模型上下文参数无效。"};
        cache.reserve(capacity);
        if (vision) vision->initialize(model.get(), threads);
        ready = "{\"ctx\":" + to_string(capacity) + ",\"batch\":" + to_string(step) +
                ",\"ubatch\":" + to_string(llama_n_ubatch(ctx.get())) + ",\"device\":\"" + device +
                "\",\"cache\":\"" + type + "\",\"load_ms\":" + to_string(ms(start));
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

    llama_token next() {
        // get_logits_ith synchronizes the asynchronous device work.
        const float * scores = llama_get_logits_ith(ctx.get(), -1);
        if (!scores) throw Error{"推理未返回候选词。"};
        int best = -1;
        for (int i = 0; i < vocab_size; ++i) {
            if (i == skip_open || i == skip_close) continue;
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
            if (!last && ms(progress) >= 1000.0) {
                frame('P', "{\"done\":" + to_string(cache.size()) + ",\"total\":" + to_string(input.size()) + "}");
                progress = Clock::now();
            }
        }
        const auto pre_end = Clock::now();
        generate(start, pre_start, pre_end, input.size(), reused, limit);
    }

    void generate(Time start, Time pre_start, Time pre_end, size_t count, size_t reused, uint32_t limit) {
        Text pending;
        Time first_text{};
        Time first_token{};
        Time last_token{};
        uint32_t generated = 0;
        size_t output_size = 0;
        while (generated < limit) {
            const llama_token id = next();
            if (llama_vocab_is_eog(vocab, id)) break;
            const char *marker = llama_vocab_get_text(vocab, id);
            if (marker && (!std::strcmp(marker, "<turn|>") || !std::strcmp(marker, "<|ifm|im_end|>") ||
                           !std::strcmp(marker, "<|ifm|endoftext|>"))) break;
            const Text part = piece(id);
            if (part.empty()) {
                const Text control = piece(id, true);
                if (control == "<|im_end|>" || control == "<|im_start|>" || control == "</s>") break;
            }
            last_token = Clock::now();
            if (!generated) first_token = last_token;
            ++generated;
            pending += part;
            Text text = extract_text(pending, generated == limit);
            if (!text.empty()) {
                output_size += text.size();
                if (output_size > 16 * 1024 * 1024) throw Error{"输出过长，已停止生成。"};
                frame('T', text);
                if (first_text == Time{}) first_text = Clock::now();
            }
            // Only materialize tokens for which we need another prediction.
            // The next prompt will supply its own end-of-turn marker.
            if (generated < limit) decode(&id, 1, true);
        }
        if (first_text == Time{}) throw Error{"模型没有返回可显示的文本。"};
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
            rate, unsigned(generated == limit));
        Text report(summary);
        if (vision) report += ",\"images\":" + to_string(vision->pictures.size()) +
                ",\"image_tokens\":" + to_string(vision->image_tokens) +
                ",\"positions\":" + to_string(vision->positions) +
                ",\"vision_eval_ms\":" + to_string(vision->eval_ms);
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
        if (safe_host() && setenv("GGML_HEXAGON_HOSTBUF", "0", 1))
            throw Error{"无法设置主机兼容模式。"};
        llama_log_set(logger, nullptr);
        ggml_log_set(logger, nullptr);
        llama_backend_init();
        try {
            Session session(argv);
            session.loop();
        } catch (const Closed &) {}
        llama_backend_free();
        return 0;
    } catch (const Error & e) {
        try { frame('E', e.message); } catch (...) {}
    } catch (...) {
        try { frame('E', "离线推理进程异常退出。"); } catch (...) {}
    }
    return 1;
}
