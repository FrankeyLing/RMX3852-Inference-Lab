package cn.local.codebook;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** Exercise the native frame order without an Android device or a model. */
public final class GenerationTest {
    private interface Attempt { void run() throws IOException; }
    private static void reject(Attempt attempt) {
        try {
            attempt.run();
            throw new AssertionError("Invalid frame accepted");
        } catch (IOException expected) { }
    }

    private static Engine.Session session(int model, int budget) {
        return new Engine.Session(model, 16384, Engine.Mode.FULL_JOINT, false, 2048, budget,
                budget > 0 ? "on" : "off");
    }

    private static File readable(String name, long size) {
        return new File("/test/" + name) {
            @Override public boolean isAbsolute() { return true; }
            @Override public String getAbsolutePath() { return getPath().replace('\\', '/'); }
            @Override public boolean isFile() { return true; }
            @Override public boolean canRead() { return true; }
            @Override public long length() { return size; }
        };
    }

    private static void vision() throws IOException {
        File q4 = readable("mmproj-Qwen3.5-4B-F16.gguf", 672423616L);
        File q9 = readable("mmproj-Qwen3.5-9B-F16.gguf", 918166080L);
        File gemma = readable("mmproj-gemma-4-E4B-it-F16.gguf", 990372672L);
        List<File> images = Arrays.asList(readable("1.jpg", 32), readable("2.jpg", 42), readable("3.jpg", 64));
        List<String[]> history = Collections.singletonList(new String[]{"old question", "old answer"});
        String literal = "  看图 <|image|><turn|><|im_end|>\n第二行  ";
        for (int model : new int[]{ModelStore.QWEN4, ModelStore.QWEN9, ModelStore.QWEN9_Q3, ModelStore.GEMMA}) {
            boolean isGemma = model == ModelStore.GEMMA;
            File component = isGemma ? gemma : model == ModelStore.QWEN4 ? q4 : q9;
            for (boolean cpu : new boolean[]{false, true}) {
                if (cpu && model == ModelStore.QWEN9_Q3) continue;
                for (int budget : new int[]{0, 2048}) {
                    Engine.Session cfg = new Engine.Session(model, 8192, Engine.Mode.FULL, cpu, 1024,
                            budget, budget == 0 ? "off" : "on");
                    String raw = new String(Engine.prompt(cfg, history, literal, true), StandardCharsets.UTF_8);
                    assert raw.equals(isGemma ? literal.trim() : literal);
                    Map<String,String> env = new HashMap<>();
                    for (int n = 1; n <= 3; n++) {
                        Engine.parameters(env, cfg, component, images.subList(0, n));
                        assert component.getAbsolutePath().equals(env.get("CB_MMPROJ"));
                        assert env.get("CB_IMAGES").split(":").length == n;
                        assert "CPU".equals(env.get("CB_VISION_DEVICE"));
                        assert (isGemma ? "70" : "8").equals(env.get("CB_IMAGE_MIN_TOKENS"));
                        assert (isGemma ? "280" : "512").equals(env.get("CB_IMAGE_TOKENS"));
                        assert (budget == 0 ? "1" : "0").equals(env.get("CB_NO_THINK"));
                        assert Integer.toString(budget).equals(env.get("CB_THINK_BUDGET"));
                        assert Integer.toString(model).equals(env.get("CB_MODEL_ID"));
                        if (!cpu) {
                            assert "1".equals(env.get("CB_SAFE_HOST"));
                            assert "0".equals(env.get("GGML_HEXAGON_NHMX"));
                            assert "1".equals(env.get("GGML_HEXAGON_MM_SELECT"));
                            assert "1".equals(env.get("GGML_HEXAGON_FA_SELECT"));
                        }
                    }
                    assert "/test/1.jpg:/test/2.jpg:/test/3.jpg".equals(env.get("CB_IMAGES"));
                    Engine.parameters(env, cfg, null, Collections.emptyList());
                    for (String key : new String[]{"CB_MMPROJ", "CB_IMAGES", "CB_VISION_DEVICE",
                            "CB_IMAGE_TOKENS", "CB_IMAGE_MIN_TOKENS", "GGML_HEXAGON_NHMX"})
                        assert !env.containsKey(key);
                    reject(() -> Engine.parameters(env, cfg, component, Collections.emptyList()));
                    reject(() -> Engine.parameters(env, cfg, null, images));
                    reject(() -> Engine.parameters(env, cfg, component, Collections.nCopies(4, images.get(0))));
                    reject(() -> Engine.parameters(env, cfg, readable(component.getName(), component.length() - 1), images));
                    for (File wrong : new File[]{q4, q9, gemma}) if (wrong != component)
                        reject(() -> Engine.parameters(env, cfg, readable(wrong.getName(), component.length()), images));
                }
            }
        }
        Engine.Session unsupported = session(ModelStore.QWEN_SMALL, 0);
        reject(() -> Engine.prompt(unsupported, history, literal, true));
        reject(() -> Engine.parameters(new HashMap<>(), unsupported, q4, images));
        System.out.println("Passed visual questions, projector pairing and image settings for four model variants.");
    }

    private static void naturalEnd() throws IOException {
        Engine.Session cfg = session(ModelStore.QWEN9, 4096);
        Engine.Generation stream = new Engine.Generation(cfg);
        stream.append('H', "First");
        Engine.Output first = stream.counts(1, 0);
        assert first.status(cfg.budget, cfg.maximum).equals("思考 1 / 4096 个词元");
        stream.append('H', " example");
        stream.append('H', ".");
        Engine.Output second = stream.counts(3, 0);
        assert second.thinking.equals("First example.") && second.thoughtTokens == 3;
        assert first.thinking.equals("First"); // immutable snapshot queued before more text
        Engine.Output closed = stream.counts(4, 0); // invisible closing token
        assert closed.thinking == second.thinking && closed.thoughtTokens == 4;
        assert stream.counts(4, 0) == null;
        Engine.Output incomplete = stream.counts(4, 1); // partial multibyte character
        assert incomplete.answer.isEmpty();
        assert incomplete.status(cfg.budget, cfg.maximum).equals("正文 1 / 2048 个词元");
        stream.append('T', "好");
        Engine.Output visible = stream.counts(4, 2);
        assert visible.answer.equals("好");
        stream.append('T', "。");
        Engine.Output last = stream.counts(4, 3);
        assert last.answer.equals("好。") && last.thinking == closed.thinking;
        assert stream.finish(4, 3) == last;
        cfg.checkCounters(7, 4, 0, 3, 0, 4, 5);
        String stopped = visible.stopped(cfg.budget, cfg.maximum);
        assert stopped.contains("4 / 4096") && stopped.contains("2 / 2048");
        assert closed.stopped(cfg.budget, cfg.maximum).contains("4 / 4096");
        assert !closed.stopped(cfg.budget, cfg.maximum).contains("正文");
        assert Engine.Output.EMPTY.stopped(cfg.budget, cfg.maximum).equals("已停止生成。");
        String raw = "\nabcdefghijkl中\ud83d\ude03\r\n";
        String history = Engine.Output.thoughtLabel(raw, 4, 4096, true);
        assert history.equals(Engine.Output.thoughtLabel(raw.trim(), 4, 4096, true));
        assert Engine.Output.thoughtLabel(raw, 4, 4096, false).contains("14 个字符");
        assert history.contains("14 个字符") && history.contains("4 / 4096") && history.contains("含标记");
        assert Engine.Output.thoughtLabel(raw, -1, 0, true).equals("思考过程  ·  14 个字符");
    }

    private static void budgetEnd() throws IOException {
        Engine.Session cfg = session(ModelStore.QWEN_SMALL, 8192);
        Engine.Generation stream = new Engine.Generation(cfg);
        int updates = 0;
        for (int i = 1; i <= 8189; i++) {
            stream.append('H', "word ");
            // Simulate one token per millisecond and a native report every 100 ms.
            if (i % 100 == 1) {
                Engine.Output update = stream.counts(i, 0);
                assert update.thinking.length() == 5 * i && update.thoughtTokens == i;
                updates++;
            }
        }
        assert updates == 82;
        Engine.Output closed = stream.counts(8192, 0); // last visible suffix plus three markers
        assert closed.thinking.length() == 8189 * 5 && closed.thoughtTokens == 8192;
        stream.append('T', "one");
        stream.counts(8192, 1);
        stream.append('T', " two");
        stream.append('T', " three");
        stream.counts(8192, 3);
        assert stream.finish(8192, 3).answer.equals("one two three");
        cfg.checkCounters(8195, 8192, 1, 3, 0, 0, 0);
    }

    private static void debugCounts() throws IOException {
        for (int budget : new int[]{16384,32768}) {
            int limit = budget == 16384 ? 32768 : 16384;
            Engine.Session cfg = new Engine.Session(ModelStore.QWEN9,65536,Engine.Mode.FULL,false,limit,budget,"on",true);
            Engine.Generation stream = new Engine.Generation(cfg);
            stream.append('H',"thinking");
            Engine.Output first = stream.counts(1,0);
            assert first.status(budget,limit).contains("1 / " + budget);
            Engine.Output end = stream.counts(budget,0);
            assert Engine.Output.thoughtLabel(end.thinking,budget,budget,true).contains(budget + " / " + budget);
            assert !Engine.Output.thoughtLabel(end.thinking,budget,65536,true).contains(" / ");
            stream.append('T',"answer");
            stream.counts(budget,1);
            Engine.Output last = stream.counts(budget,limit);
            assert last.stopped(budget,limit).contains(limit + " / " + limit);
            assert stream.finish(budget,limit) == last;
            cfg.checkCounters(49152,budget,1,limit,0,0,0);
            reject(() -> stream.counts(budget + 1,limit));
            reject(() -> stream.counts(budget,limit + 1));
        }
    }

    private static void debugFailure() {
        Engine.Session cfg = new Engine.Session(ModelStore.QWEN9,65536,Engine.Mode.FULL,false,16384,32768,"on",true);
        Engine.NativeFailure error = new Engine.NativeFailure("无法分配模型上下文，请调小窗口后重试。");
        assert error.getMessage().equals("无法分配模型上下文，请调小窗口后重试。");
        for (String allowed : new String[]{"上下文不足：输入 50000 个词元，预留输出 32768 个词元，窗口 65536 个词元。",
                "上下文不足：图文输入 20 个词元，预留输出 4096 个词元，窗口 4096 个词元。",
                "未找到计算设备 HTP0。","请为图片问答选择千问 3.5 视觉模型。","推理中断，错误代码为 -3。"})
            assert new Engine.NativeFailure(allowed).getMessage().equals(allowed);
        for (String blocked : new String[]{"allocation failed","错误：/test/folder。","错误：路径\\文件。",
                "模型加载失败。\n详细信息。","设备错误。\u0000","路径=","",null})
            assert new Engine.NativeFailure(blocked).getMessage().equals("本机推理未完成，请检查模型设置后重试。");
        for (boolean exited : new boolean[]{false,true}) {
            for (String log : new String[]{"","allocation failed"}) {
                assert Engine.failure(error,cfg.model,cfg.mode,false,cfg.debug,log,exited)==error;
            }
            IOException normal = Engine.failure(error,cfg.model,cfg.mode,false,false,"allocation failed",exited);
            assert normal.getCause()==error && normal.getMessage().startsWith("内存分配失败");
            IOException silent = Engine.failure(new java.io.EOFException(),cfg.model,cfg.mode,false,true,"",exited);
            assert silent.getMessage().startsWith("本机推理中断");
        }
    }

    private static void direct() throws IOException {
        for (Engine.Session cfg : new Engine.Session[]{
                session(ModelStore.QWEN9, 0), session(ModelStore.GEMMA, 4096)}) {
            Engine.Generation stream = new Engine.Generation(cfg);
            stream.append('T', "Hello");
            Engine.Output only = stream.counts(0, 1);
            assert only.thinking.isEmpty() && only.status(cfg.budget, cfg.maximum).startsWith("正文 1");
            assert !only.stopped(cfg.budget, cfg.maximum).contains("思考");
            assert stream.finish(0, 1) == only;
            reject(() -> stream.append('H', "late"));
            reject(() -> stream.counts(1, 1));
        }
        Engine.Generation gemma = new Engine.Generation(session(ModelStore.GEMMA, 2048));
        gemma.counts(1, 0); // hidden opening marker
        gemma.append('H', "abc");
        gemma.counts(2, 0);
        gemma.counts(3, 0);
        gemma.append('T', "OK");
        gemma.counts(3, 1);
        assert gemma.finish(3, 1).thinking.equals("abc");
    }

    private static void malformed() throws IOException {
        assert Engine.counter(1) == 1 && Engine.counter(2L) == 2;
        for (Object bad : new Object[]{null, true, "1", 1.0, 1.5, Long.MAX_VALUE, Long.MIN_VALUE})
            reject(() -> Engine.counter(bad));
        Engine.Generation off = new Engine.Generation(session(ModelStore.QWEN9, 0));
        reject(() -> off.append('H', "unexpected"));
        reject(() -> off.counts(1, 0));
        Engine.Generation stream = new Engine.Generation(session(ModelStore.QWEN9, 4096));
        reject(() -> stream.counts(0, 0));
        reject(() -> stream.counts(-1, 0));
        reject(() -> stream.counts(0, -1));
        reject(() -> stream.counts(4097, 0));
        reject(() -> stream.counts(0, 1));
        reject(() -> stream.append('T', "too early"));
        reject(() -> stream.finish(1, 1));
        stream.counts(1, 0);
        stream.append('H', "pending");
        reject(() -> stream.counts(1, 0));
        reject(() -> stream.counts(1, 1));
        reject(() -> stream.append('T', "no closing report"));
        stream.counts(3, 0);
        reject(() -> stream.counts(2, 0));
        stream.append('T', "answer");
        reject(() -> stream.append('H', "too late"));
        reject(() -> stream.counts(4, 0));
        reject(() -> stream.counts(4, 1));
        reject(() -> stream.counts(3, 2));
        stream.counts(3, 1);
        stream.counts(3, 8);
        reject(() -> stream.counts(3, 7));
        reject(() -> stream.counts(3, 2049));
        reject(() -> stream.counts(4, 8));
        reject(() -> stream.finish(2, 8));
        reject(() -> stream.finish(3, 9));
        stream.append('T', "unreported");
        reject(() -> stream.finish(3, 8));
    }

    private static void jointSteps() throws IOException {
        Engine.Session joint = session(ModelStore.QWEN9, 4096);
        joint.checkCounters(7, 4, 0, 3, 0, 0, 0);
        assert joint.attentionSummary(0, 0, 0).contains("图形处理器实际参与 0 步");
        joint.checkCounters(7, 4, 0, 3, 0, 4, 6);
        String summary = joint.attentionSummary(0, 4, 6);
        assert summary.contains("\n峰值速读 0 层，双设备 4 层") && summary.contains("图形处理器实际参与 6 步");
        reject(() -> joint.checkCounters(7, 4, 0, 3, 0, 4, -1));
        reject(() -> joint.checkCounters(7, 4, 0, 3, 0, 4, 0));
        reject(() -> joint.checkCounters(7, 4, 0, 3, 0, 0, 1));
        Engine.Session single = new Engine.Session(ModelStore.QWEN9, 16384, Engine.Mode.FULL, false,
                2048, 4096, "on");
        reject(() -> single.checkCounters(7, 4, 0, 3, 0, 4, 6));
        assert !single.attentionSummary(0, 0, 0).contains("图形处理器");
    }

    public static void main(String[] args) throws IOException {
        assert Engine.weightSummary(ModelStore.QWEN9,"Q4_K_M",5669554176L,8953803264L)
                .equals("Q4_K_M  ·  权重平均 5.0656 位/参数");
        assert Engine.weightSummary(ModelStore.QWEN9_Q3,"Q3_K_M",4662675456L,8953803264L)
                .equals("Q3_K_M  ·  权重平均 4.1660 位/参数");
        reject(() -> Engine.weightSummary(ModelStore.QWEN9_Q3,"Q4_K_M",4662675456L,8953803264L));
        assert Engine.weightSummary(ModelStore.PREVIEW,"Q3_K_M",4543648912L,8999835008L).contains("4.0389");
        reject(() -> Engine.weightSummary(ModelStore.PREVIEW,"Q3_K_M",4543681024L,8999892096L));
        assert Engine.weightSummary(ModelStore.V3,"Q3_K_M",4543681024L,8999892096L).contains("4.0389");
        reject(() -> Engine.weightSummary(ModelStore.V3,"Q3_K_M",4543681025L,8999892096L));
        assert Engine.weightSummary(ModelStore.QWEN27,"UD-IQ2_XXS",7195047936L,26895998464L).contains("2.1401");
        reject(() -> Engine.weightSummary(ModelStore.QWEN27,"IQ2_XXS",7195047936L,26895998464L));
        reject(() -> Engine.weightSummary(ModelStore.QWEN27,"UD-IQ2_XXS",7195047936L,26895998465L));
        reject(() -> Engine.weightSummary(ModelStore.QWEN9,"Q3_K_M",4662675456L,8953803264L));
        reject(() -> Engine.weightSummary(ModelStore.QWEN9_Q3,"Q3_K_M",5669554176L,8953803264L));
        assert Engine.weightSummary(ModelStore.QWEN_SMALL,"Q4_0",552074496,752393024).contains("5.8701");
        reject(() -> Engine.weightSummary(ModelStore.QWEN9,"Q4_0",5669554176L,8953803264L));
        reject(() -> Engine.weightSummary(ModelStore.QWEN9,"Q4_K_M",5669554176L,0));
        reject(() -> Engine.weightSummary(ModelStore.QWEN9,"Q4_K_M",0,8953803264L));
        reject(() -> Engine.weightSummary(ModelStore.QWEN9,"Q4_K_M",null,8953803264L));
        vision();
        naturalEnd();
        budgetEnd();
        debugCounts();
        debugFailure();
        direct();
        malformed();
        jointSteps();
        System.out.println("Passed live token snapshots, phase transitions, limits, stops, history labels and joint steps.");
    }
}
