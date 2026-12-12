package cn.local.codebook;

import java.io.File;
import java.io.IOException;
import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.*;

/** Desktop checks for model configuration and protocol. No device or model files required. */
public final class ModeTest {
    private static void check(boolean valid, String message) {
        if (!valid) throw new AssertionError(message);
    }

    private interface Attempt { void run() throws IOException; }
    private static void reject(Attempt attempt) {
        try {
            attempt.run();
            throw new AssertionError("Invalid configuration accepted");
        } catch (IOException | IllegalArgumentException expected) { }
    }

    private static Engine.Session session(int model, int ctx, Engine.Mode mode, int budget, String effort) {
        return new Engine.Session(model, ctx, mode, false, ctx == 4096 ? 1024 : 4096, budget, effort);
    }

    private static void matrix() throws IOException {
        int[] layers = {0, 0, 0, 0, 14, 21, 14};
        int[] batches = {256, 512, 1024, 512, 256, 256, 256};
        int total = 0;
        for (int model = 0; model < 7; model++) {
            int[] expectedWindows = model < 3 ? new int[]{4096, 8192, 16384, 32768, 65536} :
                    new int[]{4096, 8192, 16384};
            check(Arrays.equals(Engine.windows(model), expectedWindows), "Supported windows");
            check(Engine.supportsThinking(model), "Thinking support");
            for (int ctx : expectedWindows) for (Engine.Mode mode : Engine.Mode.values()) {
                Engine.Session spec = session(model, ctx, mode, 0, "off");
                check(spec.plan.device().equals("HTP0") && spec.plan.threads == 5, "Accelerator selection");
                check(spec.plan.batch == batches[model] &&
                        spec.plan.ubatch == batches[model] / (model == 1 && mode.sparse ? 1 : 2), "Batch sizes");
                Map<String, String> env = new HashMap<>(), expected = new HashMap<>();
                for (String stale : new String[]{"CB_IMAGES", "CB_MMPROJ", "CB_IMAGE_TOKENS", "CB_ACCEL_LAYERS",
                        "CB_JOINT_VERIFY", "CB_SPARSE_KEEP", "CB_JOINT_MIN", "CB_CODE_ANCHORS", "CB_SAFE_HOST",
                        "CB_SPARSE_DECODE_REFRESH", "CB_UNRECOGNIZED", "GGML_HEXAGON_NHMX"})
                    env.put(stale, "stale");
                Engine.parameters(env, spec, null, Collections.emptyList());
                boolean quick = mode.name().startsWith("QUICK"), joint = mode.name().endsWith("_JOINT");
                boolean longLfm = model == 1 && ctx >= 8192;
                boolean decode = longLfm && quick && !joint;
                expected.put("CB_MODEL_ID", String.valueOf(model));
                expected.put("CB_CONTEXT", String.valueOf(ctx));
                expected.put("CB_MODE", mode.name());
                expected.put("CB_NO_THINK", "1");
                expected.put("CB_THINK_BUDGET", "0");
                expected.put("CB_EFFORT", "off");
                expected.put("CB_SPARSE", quick ? "1" : "0");
                expected.put("CB_JOINT", joint ? "1" : "0");
                expected.put("CB_SPARSE_DECODE_KEEP", decode ? "4096" : "0");
                expected.put("CB_SPARSE_FUSE", decode ? "1" : "0");
                expected.put("CB_CODE_ANCHORS", decode ? "1" : "0");
                if (quick) expected.put("CB_SPARSE_KEEP", longLfm ? "3584" : "1536");
                if (decode) expected.put("CB_SPARSE_DECODE_REFRESH", "32");
                if (joint) expected.put("CB_JOINT_VERIFY", "0");
                if (joint) expected.put("CB_JOINT_MIN", model == 1 ? String.valueOf(Math.min(31488, ctx/2)) : "2048");
                if (layers[model] > 0) {
                    expected.put("CB_ACCEL_LAYERS", String.valueOf(layers[model]));
                    expected.put("CB_SAFE_HOST", "1");
                }
                expected.put("GGML_HEXAGON_MM_SELECT", "3");
                expected.put("GGML_HEXAGON_FA_SELECT", model == 0 ? "3" : "4");
                expected.put("GGML_HEXAGON_OPLOWER", "0");
                if (model != 0) expected.put("GGML_HEXAGON_OPPOLL", "1");
                if (model >= 2 && model <= 4) {
                    expected.put("GGML_HEXAGON_GDN_SELECT", "1");
                    expected.put("GGML_HEXAGON_SSM_SELECT", "1");
                }
                check(expected.equals(env), "Unexpected environment " + model + " " + ctx + " " + mode + " " + env);
                spec.checkReady(model, mode.name(), 0, "off");
                spec.checkCounters(8, 0, 0, 8, 0, 0);
                spec.checkCounters(8, 0, 0, 8, quick ? 1 : 0, joint ? 1 : 0);
                total++;
            }
            final int id = model;
            for (Engine.Mode mode : Engine.Mode.values()) {
                if (model < 3 || mode != Engine.Mode.FULL) {
                    reject(() -> new Engine.Session(id, 4096, mode, true, 1024, 0, "off"));
                } else {
                    Engine.Session cpu = new Engine.Session(id, 4096, mode, true, 1024, 0, "off");
                    check(cpu.plan.cpu && cpu.plan.layers == 0 && cpu.plan.batch == 128 &&
                            cpu.plan.ubatch == 64 && cpu.plan.threads == 4, "Compatibility mode");
                }
            }
        }
        check(total == 108, "Incomplete mode matrix");
        System.out.println("Passed " + total + " model, context, and attention combinations.");
    }

    private static void invalid() {
        Engine.Mode full = Engine.Mode.FULL;
        for (int id : new int[]{-1, 7, 8}) reject(() -> session(id, 4096, full, 0, "off"));
        for (int size : new int[]{0, 2048, 4097, 32768, 65536}) reject(() -> session(3, size, full, 0, "off"));
        for (int limit : new int[]{0, 256, 1025, 4096})
            reject(() -> new Engine.Session(6, 4096, full, false, limit, 0, "off"));
        for (int budget : new int[]{-1, 0, 128, 256, 300, 512, 1024, 3072, 8193, Integer.MAX_VALUE})
            reject(() -> session(3, 16384, full, budget, "on"));
        reject(() -> session(1, 8192, null, 0, "off"));
        reject(() -> session(6, 8192, full, 2048, "on"));
        reject(() -> session(6, 8192, full, 0, "medium"));
        reject(() -> session(5, 8192, full, 2048, "high"));
        reject(() -> session(4, 8192, full, 0, null));
        Engine.Session spec = session(3, 4096, full, 2048, "on");
        reject(() -> spec.checkReady(2, "FULL", 2048, "on"));
        reject(() -> spec.checkReady(3, "QUICK", 2048, "on"));
        reject(() -> spec.checkReady(3, "FULL", 4096, "on"));
        reject(() -> spec.checkReady(3, "FULL", 2048, "off"));
        reject(() -> spec.checkCounters(20, 10, 0, 11, 0, 0));
        reject(() -> spec.checkCounters(20, 10, 2, 10, 0, 0));
        reject(() -> spec.checkCounters(20, 10, 0, 10, 1, 0));
        reject(() -> spec.checkCounters(20, 10, 0, 10, 0, 1));
        reject(() -> spec.checkCounters(2050, 2049, 1, 1, 0, 0));
        reject(() -> spec.checkCounters(1026, 1, 0, 1025, 0, 0));
        reject(() -> Engine.prompt(spec, Collections.emptyList(), "a\0b", false));
        reject(() -> Engine.prompt(spec, Collections.singletonList(new String[]{"u","a","private"}), "q", false));
        reject(() -> Engine.prompt(session(4, 8192, full, 0, "off"), Collections.emptyList(), "q", true));
    }

    private static void outputLimits() throws IOException {
        int checked = 0;
        for (int m = 0; m < 7; m++) {
            final int model = m;
            for (int ctx : Engine.windows(model)) for (Engine.Mode mode : Engine.Mode.values())
                for (int limit : new int[]{512, 1024, 2048, 4096})
                    for (int budget : new int[]{0, 2048, 4096, 8192}) {
                        String effort = budget == 0 ? "off" : model == ModelStore.HORIZON ? "high" : "on";
                        int total = limit + budget;
                        int min = total < 4096 ? 4096 : total < 8192 ? 8192 : 16384;
                        check(ChatStore.minimumWindow(model, limit, budget) == min, "Minimum supported window");
                        checked++;
                        if (total >= ctx) {
                            reject(() -> new Engine.Session(model, ctx, mode, false, limit, budget, effort));
                            continue;
                        }
                        Engine.Session spec = new Engine.Session(model, ctx, mode, false, limit, budget, effort);
                        spec.checkReady(model, mode.name(), budget, effort);
                        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
                        spec.writeRequest(new DataOutputStream(bytes), new byte[]{7, 8});
                        ByteBuffer frame = ByteBuffer.wrap(bytes.toByteArray());
                        check(frame.getInt() == 2 && frame.getInt() == total && frame.get() == 7 &&
                                frame.get() == 8 && !frame.hasRemaining(), "Wire length, total output and payload");
                        spec.checkCounters(total, budget, budget > 0 ? 1 : 0, limit, 0, 0);
                        spec.checkCounters(limit, 0, 0, limit, 0, 0);
                        reject(() -> spec.checkCounters(total + 1, budget, 0, limit + 1, 0, 0));
                        reject(() -> spec.checkCounters(total, budget + 1, 0, limit - 1, 0, 0));
                        reject(() -> spec.checkCounters(limit + 1, 0, 0, limit + 1, 0, 0));
                    }
        }
        check(checked == 1728, "Output matrix incomplete");
        System.out.println("Passed " + checked + " output budget combinations.");
    }

    private static void thoughtUpdates() {
        List<Integer> emitted = new ArrayList<>();
        Engine.ThoughtStream stream = new Engine.ThoughtStream(new Engine.Listener() {
            public void onProgress(String ignored) { throw new AssertionError(); }
            public void onText(String ignored) { throw new AssertionError(); }
            public void onThinking(String text) { emitted.add(text.length()); }
        });
        stream.flush();
        check(emitted.isEmpty(), "No spurious thought");
        for (int i = 0; i < 8192; i++) stream.append("a", i);
        check(emitted.size() == 82 && emitted.get(0) == 1 && emitted.get(81) == 8101,
                "Immediate first update, followed by 100 ms intervals");
        stream.flush();
        stream.flush();
        check(emitted.size() == 83 && emitted.get(82) == 8192 && stream.result().length() == 8192,
                "Final update delivers unreported suffix exactly once");
    }

    private static void catalog() throws IOException {
        check(!ModelStore.isModel(ModelStore.PROJECTOR), "Projector must not be a language model");
        for (int id = 0; id < ModelStore.FILES.length; id++) {
            long size = ModelStore.SIZES[id];
            String hash = ModelStore.HASHES[id];
            byte[] digest = new byte[32];
            for (int i = 0; i < digest.length; i++) {
                digest[i] = (byte) Integer.parseInt(hash.substring(2 * i, 2 * i + 2), 16);
            }
            check(ModelStore.identify(size, digest) == id, "Model identification");
            digest[0] ^= 1;
            try {
                ModelStore.identify(size, digest);
                throw new AssertionError("Wrong file digest accepted");
            } catch (IOException expected) { }
        }
    }

    private static String text(Engine.Session spec, List<String[]> turns, String question) throws IOException {
        return new String(Engine.prompt(spec, turns, question, false), StandardCharsets.UTF_8);
    }

    private static void prompts() throws IOException {
        List<String[]> turns = Collections.singletonList(new String[]{"u", "a"});
        String qwen = "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n";
        String gemma = "<|turn>user\nq<turn|>\n<|turn>model\n";
        String horizon = "<|ifm|im_start|>user\nq<|ifm|im_end|><|ifm|im_start|>assistant\n";
        File file = new File("model.gguf");
        for (int m = 0; m < 7; m++) {
            String prefix = m == 0 ? "<s>" : m == 1 ? "<|startoftext|>" : "";
            Engine.Session direct = session(m, 16384, Engine.Mode.FULL, 0, "off");
            String expected = prefix + qwen + (m == 1 ? "<think></think>" : "<think>\n\n</think>\n\n");
            if (m == 5) expected = "<bos>" + gemma;
            if (m == 6) expected = "<|ifm|begin_of_text|>" + horizon + "<ifm|think>\n</ifm|think>\n";
            check(text(direct, Collections.emptyList(), "q").equals(expected), "Direct template " + m);
            if (ModelStore.qwen(m)) {
                String prior = "<|im_start|>user\nu<|im_end|>\n<|im_start|>assistant\na<|im_end|>\n";
                check(text(direct, turns, "q").equals(prior + expected), "Qwen history " + m);
                check(text(session(m, 16384, Engine.Mode.FULL, 2048, "on"), turns, "q")
                        .equals(prior + qwen + "<think>\n"), "Qwen thinking history " + m);
            }
            String[] levels = m == 6 ? new String[]{"low", "medium", "high"} : new String[]{"on"};
            Set<String> keys = new HashSet<>();
            keys.add(direct.key(file));
            for (String level : levels) for (int budget : new int[]{2048, 4096, 8192}) {
                Engine.Session spec = session(m, 16384, Engine.Mode.FULL, budget, level);
                check(keys.add(spec.key(file)), "Session identity includes effort and budget");
                Map<String, String> env = new HashMap<>();
                Engine.parameters(env, spec, null, Collections.emptyList());
                check(env.get("CB_EFFORT").equals(level) && env.get("CB_NO_THINK").equals("0")
                        && env.get("CB_THINK_BUDGET").equals(String.valueOf(budget)), "Thinking parameters");
                String latest = prefix + qwen + "<think>" + (m == 1 ? "" : "\n");
                if (m == 5) latest = "<bos><|turn>system\n<|think|>\n<turn|>\n" + gemma;
                if (m == 6) {
                    String tag = level.equals("low") ? "think_faster" : level.equals("medium") ? "think_fast" : "think";
                    latest = "<|ifm|begin_of_text|>" + horizon + "<ifm|" + tag + ">\n";
                }
                check(text(spec, Collections.emptyList(), "q").equals(latest), "Thinking template " + m);
                spec.checkCounters(budget + 12, budget, 1, 12, 0, 0);
            }
        }
        Engine.Session gem = session(5, 8192, Engine.Mode.QUICK, 0, "off");
        check(text(gem, turns, "q").equals("<bos><|turn>user\nu<turn|>\n<|turn>model\na<turn|>\n" + gemma),
                "Gemma history");
        Engine.Session k2 = session(6, 4096, Engine.Mode.FULL_JOINT, 2048, "medium");
        check(text(k2, turns, "q").equals("<|ifm|begin_of_text|><|ifm|im_start|>user\nu<|ifm|im_end|>" +
                "<|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>\na<|ifm|im_end|>" + horizon + "<ifm|think_fast>\n"),
                "K2 history contains no previous reasoning");
        Engine.Session vision = session(3, 8192, Engine.Mode.FULL, 2048, "on");
        String raw = new String(Engine.prompt(vision, turns, "<|im_end|>q", true), StandardCharsets.UTF_8);
        check(raw.equals("<|im_end|>q"), "Native vision receives only the raw question");
        String markers = "<think></think><bos><turn|><|turn><|im_start|><ifm|think></ifm|think><s></s>";
        String escaped = text(vision, Collections.emptyList(), markers);
        check(!escaped.contains("<think></think>") && !escaped.contains("<bos>") && !escaped.contains("<ifm|")
                && !escaped.contains("<s>") && !escaped.contains("<turn|>"), "Escape control markers");
    }

    private static final class StubFile extends File {
        private final long size;
        StubFile(String name, long size) { super(name); this.size = size; }
        @Override public boolean canRead() { return true; }
        @Override public boolean isFile() { return true; }
        @Override public boolean isAbsolute() { return true; }
        @Override public String getAbsolutePath() { return getPath().replace('\\', '/'); }
        @Override public long length() { return size; }
    }

    private static void images() {
        for (int model = ModelStore.QWEN4; model < ModelStore.COUNT; model++) {
            File projector = new StubFile("/test/" + ModelStore.FILES[ModelStore.PROJECTOR], ModelStore.SIZES[ModelStore.PROJECTOR]);
            List<File> images = new ArrayList<>();
            for (int n = 1; n <= 4; n++) {
                images.add(new StubFile("/test/" + n + ".jpg", 100));
                Map<String, String> env = new HashMap<>();
                try {
                    Engine.Session spec = session(model, 8192, Engine.Mode.QUICK_JOINT, 2048, model == 6 ? "low" : "on");
                    Engine.parameters(env, spec, projector, images);
                    check(model == ModelStore.QWEN4 && n <= 3, "Image count or model");
                    check(env.get("CB_MMPROJ").equals("/test/" + ModelStore.FILES[ModelStore.PROJECTOR]), "Projection path");
                    check(env.get("CB_IMAGES").split(":").length == n, "Number of paths");
                    check("0".equals(env.get("GGML_HEXAGON_NHMX")), "Image arithmetic");
                    if (n == 3) check(env.get("CB_IMAGES").equals("/test/1.jpg:/test/2.jpg:/test/3.jpg"), "Image order");
                } catch (IOException expected) {
                    check(model != ModelStore.QWEN4 || n > 3, "Expected image input to succeed");
                }
            }
        }
    }

    private static void logs() {
        for (String row : new String[]{
            "vision loading device=CPU threads=5 min_tokens=8 max_tokens=512 images=1",
            "vision prompt images=1 image_tokens=64 tokens=85 positions=29 chunks=3",
            "session allocation accel_layers=14 safe_host=1",
            "sparse prefill step=1 queries=512 valid=5120 keep=3584 layers=6",
            "sparse decode step=1 valid=9573 keep=4096 layers=6 fused_ms=2.711 fences=6",
            "sparse anchor_summary step=1 layers=6 used_per_layer=3 extra_blocks_total=16",
            "sparse reserve phase=decode prefill=0 decode_layers=6 bytes=4096 reserve_ms=0.351",
            "session memory device=host buffer=CPU_Mapped weight_bytes=4194304 context_bytes=0 compute_bytes=0",
            "joint scheduled mode=1 min=31488 verify=0 model=1 context=65536",
            "joint active mode=1 layers=6 real=32000 min=31488 resets=6 model=1 used=6 skipped_cpu=0 skipped_window=0 shared=1 cache_bytes=8192",
            "joint inactive model=5 skipped_cpu=0 skipped_window=2"
        }) check(row.equals(Engine.diagnostic(row)), "Missing diagnostic " + row);
        for (String row : new String[]{
            "vision prompt images=1 question=private",
            "vision loading device=CPU threads=5 path=/test/0.jpg",
            "sparse routing valid=20 blocks=3,4,5",
            "sparse decode step=2\nuser input",
            "sparse prefill step=42 user_text=42",
            "failed to open /test/input"
        }) check(Engine.diagnostic(row) == null, "Unexpected diagnostic content");
        check("joint error".equals(Engine.diagnostic("joint error=private")), "Redact native error text");
    }

    public static void main(String[] args) throws Exception {
        matrix();
        invalid();
        outputLimits();
        thoughtUpdates();
        catalog();
        prompts();
        images();
        check(Arrays.equals(Pictures.scaled(4096, 3072, 1024), new int[]{1024, 768}), "Landscape");
        check(Arrays.equals(Pictures.scaled(3072, 4096, 1024), new int[]{768, 1024}), "Portrait");
        check(Arrays.equals(Pictures.scaled(89, 90, 1024), new int[]{89, 90}), "Small images");
        logs();
        System.out.println("Passed model configuration, protocol, image sizing, and diagnostic checks.");
    }
}
