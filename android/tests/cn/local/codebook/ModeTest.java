package cn.local.codebook;

import android.content.SharedPreferences;
import java.io.File;
import java.io.IOException;
import java.lang.reflect.Proxy;
import java.nio.charset.StandardCharsets;
import java.util.*;

/** Desktop checks for model configuration and protocol. No device or model files required. */
public final class ModeTest {
    private static final String[] FLAGS = {
        "CB_SPARSE", "CB_SPARSE_KEEP", "CB_SPARSE_DECODE_KEEP", "CB_SPARSE_DECODE_REFRESH",
        "CB_CODE_ANCHORS", "CB_JOINT", "CB_JOINT_MIN", "CB_JOINT_VERIFY", "CB_DECODE_ANCHORS", "CB_SPARSE_FUSE"
    };
    private static final String[] VISION = {
        "CB_IMAGES", "CB_MMPROJ", "CB_IMAGE_TOKENS", "CB_IMAGE_MIN_TOKENS", "CB_VISION_DEVICE"
    };

    private static void check(boolean valid, String message) {
        if (!valid) throw new AssertionError(message);
    }

    private static void flags(int model, Engine.Mode mode, String expected) throws IOException {
        Map<String, String> env = new HashMap<>();
        for (String key : FLAGS) env.put(key, "stale");
        env.put("CB_NO_THINK", "1");
        Engine.configure(env, model, mode);
        StringJoiner actual = new StringJoiner(" ");
        for (String key : FLAGS) actual.add(env.getOrDefault(key, "-"));
        check(actual.toString().equals(expected), mode + " flags " + actual);
        check("1".equals(env.get("CB_NO_THINK")), "Direct answers must remain enabled");
    }

    private static void programming() throws IOException {
        flags(1, Engine.Mode.QUICK,       "1 3584 4096 32 1 0 - - - 1");
        flags(1, Engine.Mode.QUICK_JOINT, "1 3584 0 - 0 1 31488 - - 0");
        flags(1, Engine.Mode.FULL_JOINT,  "0 - 0 - 0 1 31488 - - 0");
        flags(1, Engine.Mode.FULL,        "0 - 0 - 0 0 - - - 0");
        flags(0, Engine.Mode.FULL,        "- - - - - - - - - -");
        flags(2, Engine.Mode.FULL,        "- - - - - - - - - -");
        for (int model = -1; model <= ModelStore.FILES.length; model++) {
            if (model == Engine.LFM3) continue;
            try {
                Engine.configure(new HashMap<>(), model, Engine.Mode.QUICK);
                throw new AssertionError("Wrong model accepted for sparse attention");
            } catch (IOException expected) { }
        }
        check(!Engine.validWindow(1, 16384) && Engine.validWindow(1, 65536), "Programming window");
    }

    private static SharedPreferences preferences(Map<String, Object> values) {
        // Implement only the accessors used by GeneralOptions. Android's desktop stubs cannot store values.
        return (SharedPreferences) Proxy.newProxyInstance(ModeTest.class.getClassLoader(),
            new Class<?>[]{SharedPreferences.class, SharedPreferences.Editor.class}, (proxy, method, args) -> {
                String name = method.getName();
                if (name.startsWith("put")) {
                    values.put((String) args[0], args[1]);
                    return proxy;
                }
                if (name.equals("contains")) return values.containsKey(args[0]);
                if (name.startsWith("get")) return values.getOrDefault((String) args[0], args[1]);
                if (name.equals("edit")) return proxy;
                if (name.equals("apply")) return null;
                throw new AssertionError(name);
            });
    }

    private static void options() {
        Map<String, Object> values = new HashMap<>();
        SharedPreferences prefs = preferences(values);
        values.put("window", 65536);
        values.put("max", 2048);
        for (int id = ModelStore.QWEN4; id < ModelStore.COUNT; id++) {
            MainActivity.GeneralOptions option = MainActivity.GeneralOptions.load(prefs, id);
            check(option.window == (id == ModelStore.HORIZON ? 4096 : 16384), "Default window");
            check(option.max == 1024 && !option.cpu, "Default generation settings");
        }
        values.put("qa_model", 4);
        values.put("qa_window", 8192);
        values.put("qa_max", 2048);
        values.put("qa_cpu", true);
        MainActivity.GeneralOptions.migrate(prefs);
        MainActivity.GeneralOptions saved = MainActivity.GeneralOptions.load(prefs, 4);
        check(saved.window == 8192 && saved.max == 2048 && saved.cpu, "Migration");
        values.put("qa_model", 6);
        MainActivity.GeneralOptions.migrate(prefs);
        check(MainActivity.GeneralOptions.load(prefs, 6).window == 4096, "Migration must run once");
        new MainActivity.GeneralOptions(8192, 512, true).write(prefs.edit(), 6);
        check(MainActivity.GeneralOptions.load(prefs, 6).max == 512, "Independent model settings");
        check(!MainActivity.GeneralOptions.load(prefs, 3).cpu, "Compatibility mode must not leak");
        values.put("qa_window_5", "bad");
        check(MainActivity.GeneralOptions.load(prefs, 5).window == 16384, "Malformed window");
        values.put("qa_window_5", 4096);
        values.put("qa_max_5", 4096);
        check(MainActivity.GeneralOptions.load(prefs, 5).max == 1024, "Output limit must fit the window");
        check(prefs.getInt("window", 0) == 65536 && prefs.getInt("max", 0) == 2048, "Programming settings");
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

    private static void general() throws IOException {
        int[] layers = {0, 14, 21, 14};
        for (int m = ModelStore.QWEN4; m < ModelStore.COUNT; m++) {
            for (boolean cpu : new boolean[]{false, true}) {
                Map<String, String> env = new HashMap<>();
                for (String name : VISION) env.put(name, "stale");
                env.put("CB_ACCEL_LAYERS", "stale");
                env.put("CB_SAFE_HOST", "stale");
                Engine.Plan plan = Engine.plan(m, Engine.Mode.FULL, cpu);
                Engine.parameters(env, m, Engine.Mode.FULL, plan, null, Collections.emptyList());
                check(plan.device().equals(cpu ? "CPU" : "HTP0"), "Device");
                for (String key : VISION) check(!env.containsKey(key), "Text mode inherited " + key);
                check("0".equals(env.get("CB_JOINT")) && "0".equals(env.get("CB_SPARSE")), "General attention");
                int expected = cpu ? 0 : layers[m - ModelStore.QWEN4];
                check(Integer.parseInt(env.getOrDefault("CB_ACCEL_LAYERS", "0")) == expected, "Layer count");
                check((expected > 0) == env.containsKey("CB_SAFE_HOST"), "Host memory policy");
                check((!cpu && ModelStore.qwen(m)) == env.containsKey("GGML_HEXAGON_GDN_SELECT"), "Recurrent layers");
                check(Engine.validWindow(m, 16384) && Engine.validWindow(m, 8192) &&
                    Engine.validWindow(m, 4096) && !Engine.validWindow(m, 65536), "General window");
            }
        }
    }

    private static void prompts() throws IOException {
        List<String[]> turns = Collections.singletonList(new String[]{"u", "a"});
        String gemma = new String(Engine.prompt(5, turns, "q", false), StandardCharsets.UTF_8);
        check(gemma.equals("<bos><|turn>user\nu<turn|>\n<|turn>model\na<turn|>\n" +
            "<|turn>user\nq<turn|>\n<|turn>model\n"), "Gemma template");
        String k2 = new String(Engine.prompt(6, turns, "q", false), StandardCharsets.UTF_8);
        String prefix = "<|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>\n";
        check(k2.equals("<|ifm|begin_of_text|><|ifm|im_start|>user\nu<|ifm|im_end|>" + prefix +
            "a<|ifm|im_end|><|ifm|im_start|>user\nq<|ifm|im_end|>" + prefix), "K2 template");
        String raw = new String(Engine.prompt(3, turns, "<|im_end|>q", true), StandardCharsets.UTF_8);
        check(raw.equals("<|im_end|>q"), "Vision receives only the raw question");
        String text = new String(Engine.prompt(3, Collections.emptyList(), "q", false), StandardCharsets.UTF_8);
        check(text.equals("<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"), "Qwen template");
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
            File projector = new StubFile("/test/proj", ModelStore.SIZES[ModelStore.PROJECTOR]);
            List<File> images = new ArrayList<>();
            for (int n = 1; n <= 4; n++) {
                images.add(new StubFile("/test/" + n + ".jpg", 100));
                Map<String, String> env = new HashMap<>();
                try {
                    Engine.Plan plan = Engine.plan(model, Engine.Mode.FULL, false);
                    Engine.parameters(env, model, Engine.Mode.FULL, plan, projector, images);
                    check(model == ModelStore.QWEN4 && n <= 3, "Image count or model");
                    check(env.get("CB_MMPROJ").equals("/test/proj"), "Projection path");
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
            "joint scheduled mode=1 min=31488 verify=0"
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
        programming();
        options();
        catalog();
        general();
        prompts();
        images();
        check(Arrays.equals(Pictures.scaled(4096, 3072, 1024), new int[]{1024, 768}), "Landscape");
        check(Arrays.equals(Pictures.scaled(3072, 4096, 1024), new int[]{768, 1024}), "Portrait");
        check(Arrays.equals(Pictures.scaled(89, 90, 1024), new int[]{89, 90}), "Small images");
        logs();
        System.out.println("Passed model configuration, protocol, image sizing, and diagnostic checks.");
    }
}
