// Included in session.cpp's anonymous namespace, after the wire helpers.
// Resolve only the b13171 C ABI and only for an image process.
struct VisionLibrary {
    void *handle;
    VisionLibrary() : handle(dlopen("libmtmd.so", RTLD_NOW | RTLD_LOCAL)) {
        if (!handle) throw Error{"无法载入图像处理库，请检查应用中的视觉组件。"};
    }
    VisionLibrary(const VisionLibrary &) = delete;
    ~VisionLibrary() { dlclose(handle); }
    template<class F> F require(const char *name) const {
        auto fn = reinterpret_cast<F>(dlsym(handle, name));
        if (!fn) throw Error{"图像处理库版本不匹配。"};
        return fn;
    }
};

struct Vision {
    VisionLibrary lib;
#define VISION_API(fn) decltype(&::fn) fn = lib.require<decltype(&::fn)>(#fn)
    VISION_API(mtmd_context_params_default);
    VISION_API(mtmd_init_from_file);
    VISION_API(mtmd_free);
    VISION_API(mtmd_decode_use_mrope);
    VISION_API(mtmd_support_vision);
    VISION_API(mtmd_helper_log_set);
    VISION_API(mtmd_helper_init_opt_default);
    VISION_API(mtmd_helper_get_media_meta);
    VISION_API(mtmd_helper_bitmap_init_from_buf);
    VISION_API(mtmd_helper_video_free);
    VISION_API(mtmd_bitmap_free);
    VISION_API(mtmd_input_chunks_init);
    VISION_API(mtmd_input_chunks_free);
    VISION_API(mtmd_input_chunks_size);
    VISION_API(mtmd_input_chunks_get);
    VISION_API(mtmd_tokenize_from_parts);
    VISION_API(mtmd_input_chunk_get_type);
    VISION_API(mtmd_input_chunk_get_n_tokens);
    VISION_API(mtmd_input_chunk_get_n_pos);
    VISION_API(mtmd_helper_get_n_tokens);
    VISION_API(mtmd_helper_get_n_pos);
    VISION_API(mtmd_helper_eval_chunk_single);
#undef VISION_API
    using Bitmap = std::unique_ptr<mtmd_bitmap, decltype(&::mtmd_bitmap_free)>;
    using Chunks = std::unique_ptr<mtmd_input_chunks, decltype(&::mtmd_input_chunks_free)>;
    std::unique_ptr<mtmd_context, decltype(&::mtmd_free)> projector{nullptr, mtmd_free};
    std::vector<Bitmap> pictures;
    std::vector<Text> paths;
    Text model_path, device = "CPU";
    int max_tokens = 512;
    int min_tokens = 8;
    bool direct = false;
    double load_ms = 0, eval_ms = 0;
    size_t image_tokens = 0;
    llama_pos positions = 0;

    static size_t size_of(const Text &path, const char *message) {
        struct stat info{};
        if (path.empty() || path[0] != '/' || stat(path.c_str(), &info) != 0 ||
            !S_ISREG(info.st_mode) || info.st_size <= 0 || access(path.c_str(), R_OK) != 0)
            throw Error{message};
        return static_cast<size_t>(info.st_size);
    }
    static constexpr size_t max_bytes = 16 * 1024 * 1024;
    static constexpr const char *bad_file = "图片路径无效或文件无法读取，请重新选择图片。";

    explicit Vision(const Text &list) {
        const char *path = std::getenv("CB_MMPROJ");
        if (!path || !*path) throw Error{"图片问答需要对应的视觉投影模型。"};
        model_path = path;
        size_of(model_path, "找不到视觉投影模型，请检查模型文件。");
        for (size_t p = 0;;) {
            const size_t end = list.find(':', p);
            if (paths.size() == 3) throw Error{"一次最多选择三张图片。"};
            paths.push_back(list.substr(p, end - p));
            if (size_of(paths.back(), bad_file) > max_bytes)
                throw Error{"单张图片不能超过 16 兆字节。"};
            if (end == Text::npos) break;
            p = end + 1;
        }
        if (const char *value = std::getenv("CB_VISION_DEVICE")) device = value;
        if (device != "CPU" && device != "HTP0" && device != "GPUOpenCL")
            throw Error{"视觉编码设备无效。"};
        if (const char *value = std::getenv("CB_IMAGE_TOKENS")) max_tokens = number(value, 64, 2048);
        if (const char *value = std::getenv("CB_IMAGE_MIN_TOKENS")) min_tokens = number(value, 8, max_tokens);
        if (const char *value = std::getenv("CB_NO_THINK")) direct = !std::strcmp(value, "1");
    }

    Bitmap read_image(const Text &path, size_t serial) {
        const size_t n = size_of(path, bad_file);
        if (n < 8 || n > max_bytes) throw Error{bad_file};
        std::unique_ptr<FILE, decltype(&fclose)> file(fopen(path.c_str(), "rb"), fclose);
        std::vector<unsigned char> bytes(n);
        if (!file || fread(bytes.data(), 1, n, file.get()) != n || fgetc(file.get()) != EOF)
            throw Error{bad_file};
        if (memcmp(bytes.data(), "\x89PNG\r\n\x1a\n", 8) && memcmp(bytes.data(), "\xff\xd8\xff", 3))
            throw Error{"图片格式不支持，请选择照片或截图。"};
        const auto opt = mtmd_helper_init_opt_default();
        mtmd_helper_media_meta meta{};
        if (mtmd_helper_get_media_meta(bytes.data(), n, opt, &meta) != 0 ||
            meta.type != MTMD_HELPER_MEDIA_TYPE_IMAGE || !meta.width || !meta.height)
            throw Error{"图片内容无法识别，请重新选择。"};
        if (meta.width > 4096 || meta.height > 4096 ||
            std::max(meta.width, meta.height) > 100u * std::min(meta.width, meta.height))
            throw Error{"图片过大或过长，请缩小或裁剪后重试。"};
        auto wrap = mtmd_helper_bitmap_init_from_buf(projector.get(), bytes.data(), n, false, opt);
        Bitmap bitmap(wrap.bitmap, mtmd_bitmap_free);
        if (wrap.video_ctx) mtmd_helper_video_free(wrap.video_ctx);
        if (!bitmap || wrap.video_ctx) throw Error{"图片解析失败，请重新选择。"};
        std::fprintf(stderr, "vision image=%zu width=%u height=%u\n", serial, meta.width, meta.height);
        return bitmap;
    }

    void initialize(llama_model *model, int threads) {
        const auto start = Clock::now();
        char arch[96]{};
        if (llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) <= 0 ||
            std::strcmp(arch, "qwen35") != 0)
            throw Error{"请为图片问答选择千问 3.5 视觉模型。"};
        mtmd_helper_log_set([](ggml_log_level level, const char *, void *) {
            if (level == GGML_LOG_LEVEL_ERROR) std::fputs("vision library error\n", stderr);
        }, nullptr);
        auto params = mtmd_context_params_default();
        params.use_gpu = device != "CPU";
        params.device = params.use_gpu ? ggml_backend_dev_by_name(device.c_str()) : nullptr;
        if (params.use_gpu && !params.device) throw Error{"未找到指定的视觉编码设备。"};
        params.n_threads = threads;
        params.warmup = false;
        params.print_timings = false;
        params.image_max_tokens = max_tokens;
        params.image_min_tokens = min_tokens;
        params.batch_max_tokens = max_tokens;
        std::fprintf(stderr, "vision loading device=%s threads=%d min_tokens=%d max_tokens=%d images=%zu\n",
                device.c_str(), threads, min_tokens, max_tokens, paths.size());
        projector.reset(mtmd_init_from_file(model_path.c_str(), model, params));
        if (!projector || !mtmd_support_vision(projector.get()) || !mtmd_decode_use_mrope(projector.get()))
            throw Error{"无法载入视觉模型，请确认语言模型和视觉投影文件配套，并检查可用内存。"};
        for (const auto &path : paths) pictures.push_back(read_image(path, pictures.size() + 1));
        load_ms = ms(start);
        std::fprintf(stderr, "vision ready images=%zu load_ms=%.3f\n", pictures.size(), load_ms);
    }

    size_t prefill(llama_context *ctx, int batch, int capacity, const Text &question, uint32_t limit) {
        if (question.empty() || !limit || question.find('\0') != Text::npos)
            throw Reject{"请输入图片问题并设置回答长度。"};
        // The projector inserts its own vision delimiters. Parse only the
        // template as special tokens. The user question remains literal.
        const Text before = "<|im_start|>user\n";
        const Text after = Text("<|im_end|>\n<|im_start|>assistant\n") +
                           (direct ? "<think>\n\n</think>\n\n" : "<think>\n");
        const mtmd_input_text head{before.data(), before.size(), false, true};
        const mtmd_input_text body{question.data(), question.size(), false, false};
        const mtmd_input_text tail{after.data(), after.size(), false, true};
        std::vector<mtmd_input_part> parts{{&head, nullptr}};
        for (const auto &p : pictures) parts.push_back({nullptr, p.get()});
        parts.push_back({&body, nullptr});
        parts.push_back({&tail, nullptr});
        std::vector<const mtmd_input_part *> refs;
        for (const auto &part : parts) refs.push_back(&part);
        Chunks chunks(mtmd_input_chunks_init(), mtmd_input_chunks_free);
        if (!chunks || mtmd_tokenize_from_parts(projector.get(), chunks.get(), refs.data(), refs.size(), false))
            throw Reject{"图片和问题无法组合，请检查图片内容。"};
        const size_t total = mtmd_helper_get_n_tokens(chunks.get());
        const llama_pos span = mtmd_helper_get_n_pos(chunks.get());
        const size_t count = mtmd_input_chunks_size(chunks.get());
        if (!count || !total || span <= 0 || size_t(span) > total)
            throw Error{"图像位置计算异常。"};
        if (total + uint64_t(limit) > uint64_t(capacity))
            throw Reject{"上下文不足：图文输入 " + to_string(total) + " 个词元，预留输出 " +
                         to_string(limit) + " 个词元，窗口 " + to_string(capacity) + " 个词元。"};
        size_t seen = 0;
        image_tokens = 0;
        for (size_t i = 0; i < count; ++i) {
            auto *chunk = mtmd_input_chunks_get(chunks.get(), i);
            if (!chunk || !mtmd_input_chunk_get_n_tokens(chunk) || mtmd_input_chunk_get_n_pos(chunk) <= 0)
                throw Error{"图文输入中出现空白片段。"};
            const auto type = mtmd_input_chunk_get_type(chunk);
            if (type == MTMD_INPUT_CHUNK_TYPE_IMAGE && i && i + 1 < count) {
                ++seen;
                image_tokens += mtmd_input_chunk_get_n_tokens(chunk);
            } else if (type != MTMD_INPUT_CHUNK_TYPE_TEXT) {
                throw Error{"图文输入顺序异常。"};
            }
        }
        if (seen != pictures.size()) throw Error{"视觉模型读取的图片数量不符。"};
        std::fprintf(stderr, "vision prompt images=%zu image_tokens=%zu tokens=%zu positions=%d chunks=%zu\n",
                     seen, image_tokens, total, span, count);
        size_t done = 0;
        auto progress = [&]() {
            frame('P', "{\"done\":" + to_string(done) + ",\"total\":" + to_string(total) + "}");
        };
        progress();
        eval_ms = 0;
        positions = 0;
        for (size_t i = 0; i < count; ++i) {
            const auto *chunk = mtmd_input_chunks_get(chunks.get(), i);
            const bool image = mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE;
            const auto now = Clock::now();
            // In b13171 the helper increments *new_n_past for a text chunk
            // but assigns it outright for an image. Initialize it to n_past.
            llama_pos next = positions;
            const int rc = mtmd_helper_eval_chunk_single(projector.get(), ctx, chunk, positions,
                                                          0, batch, i + 1 == count, &next);
            if (rc) throw Error{"图文推理中断，错误代码为 " + to_string(rc) + "。"};
            llama_synchronize(ctx);
            if (next != positions + mtmd_input_chunk_get_n_pos(chunk))
                throw Error{"模型返回的图文位置与预期不符。"};
            positions = next;
            done += mtmd_input_chunk_get_n_tokens(chunk);
            if (image) {
                const double elapsed = ms(now);
                eval_ms += elapsed;
                std::fprintf(stderr,"vision evaluated tokens=%zu elapsed_ms=%.3f\n",
                        mtmd_input_chunk_get_n_tokens(chunk), elapsed);
                progress();
            }
        }
        if (done != total || positions != span) throw Error{"图片或文字未完整读入。"};
        return total;
    }
};
