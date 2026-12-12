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
        return new Engine.Session(model, ctx, mode, model==ModelStore.FLASH, ctx == 4096 ? 1024 : 4096, budget, effort);
    }

    private static void matrix() throws IOException {
        int[] layers = {0, 0, 0, 0, 14, 21, 14, 14, 1, 19, 19, 0};
        int[] batches = {256, 512, 1024, 512, 256, 256, 256, 256, 256, 256, 256, 256};
        int total = 0;
        for (int model = 0; model < ModelStore.COUNT; model++) {
            final int id = model;
            int[] expectedWindows = model < 3 ? new int[]{4096, 8192, 16384, 32768, 65536} :
                    model >= 8 ? new int[]{4096} : new int[]{4096, 8192, 16384};
            check(Arrays.equals(Engine.windows(model), expectedWindows), "Supported windows");
            check(Engine.supportsThinking(model) == (model < 8), "Thinking support");
            for (int ctx : expectedWindows) for (Engine.Mode mode : Engine.Mode.values()) {
                if (id >= 7 && mode != Engine.Mode.FULL) {
                    reject(() -> session(id, ctx, mode, 0, "off"));
                    continue;
                }
                Engine.Session spec = session(model, ctx, mode, 0, "off");
                boolean flash=model==ModelStore.FLASH;
                check(spec.plan.device().equals(flash?"CPU":"HTP0") && spec.plan.threads == (flash?4:5), "Device selection");
                check(spec.plan.batch == batches[model] &&
                        spec.plan.ubatch == batches[model] / (model == 1 && mode.sparse ? 1 : 2), "Batch sizes");
                Map<String, String> env = new HashMap<>(), expected = new HashMap<>();
                for (String stale : new String[]{"CB_IMAGES", "CB_MMPROJ", "CB_IMAGE_TOKENS", "CB_ACCEL_LAYERS",
                        "CB_JOINT_VERIFY", "CB_SPARSE_KEEP", "CB_JOINT_MIN", "CB_CODE_ANCHORS", "CB_SAFE_HOST",
                        "CB_SPARSE_DECODE_REFRESH", "CB_DEBUG_LIMITS", "CB_UNRECOGNIZED", "GGML_HEXAGON_NHMX"})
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
                if(flash)expected.put("CB_SAFE_HOST","1");
                else {
                    expected.put("GGML_HEXAGON_MM_SELECT", "3");
                    expected.put("GGML_HEXAGON_FA_SELECT", model == 0 ? "3" : "4");
                    expected.put("GGML_HEXAGON_OPLOWER", "0");
                    if (model != 0) expected.put("GGML_HEXAGON_OPPOLL", "1");
                }
                if (!flash && ((model >= 2 && model <= 4) || model >= 7)) {
                    expected.put("GGML_HEXAGON_GDN_SELECT", "1");
                    expected.put("GGML_HEXAGON_SSM_SELECT", "1");
                }
                check(expected.equals(env), "Unexpected environment " + model + " " + ctx + " " + mode + " " + env);
                spec.checkReady(model, mode.name(), 0, "off");
                spec.checkCounters(8, 0, 0, 8, 0, 0, 0);
                spec.checkCounters(8, 0, 0, 8, quick ? 1 : 0, joint ? 1 : 0, joint ? 7 : 0);
                total++;
            }
            for (Engine.Mode mode : Engine.Mode.values()) {
                if (model == ModelStore.FLASH && mode == Engine.Mode.FULL) {
                    reject(() -> new Engine.Session(id,4096,mode,false,1024,0,"off"));
                } else if (model < 3 || model >= 7 || mode != Engine.Mode.FULL) {
                    reject(() -> new Engine.Session(id, 4096, mode, true, 1024, 0, "off"));
                } else {
                    Engine.Session cpu = new Engine.Session(id, 4096, mode, true, 1024, 0, "off");
                    check(cpu.plan.cpu && cpu.plan.layers == 0 && cpu.plan.batch == 128 &&
                            cpu.plan.ubatch == 64 && cpu.plan.threads == 4, "Compatibility mode");
                }
            }
        }
        check(total == 115, "Incomplete mode matrix");
        System.out.println("Passed " + total + " model, context, and attention combinations.");
    }

    private static void invalid() {
        Engine.Mode full = Engine.Mode.FULL;
        for (int id : new int[]{-1, ModelStore.PROJECTOR, ModelStore.FILES.length})
            reject(() -> session(id, 4096, full, 0, "off"));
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
        reject(() -> spec.checkCounters(20, 10, 0, 11, 0, 0, 0));
        reject(() -> spec.checkCounters(20, 10, 2, 10, 0, 0, 0));
        reject(() -> spec.checkCounters(20, 10, 0, 10, 1, 0, 0));
        reject(() -> spec.checkCounters(20, 10, 0, 10, 0, 1, 1));
        reject(() -> spec.checkCounters(2050, 2049, 1, 1, 0, 0, 0));
        reject(() -> spec.checkCounters(1026, 1, 0, 1025, 0, 0, 0));
        reject(() -> Engine.prompt(spec, Collections.emptyList(), "a\0b", false));
        reject(() -> Engine.prompt(spec, Collections.singletonList(new String[]{"u","a","private"}), "q", false));
        reject(() -> Engine.prompt(session(ModelStore.HORIZON, 8192, full, 0, "off"), Collections.emptyList(), "q", true));
    }

    private static void outputLimits() throws IOException {
        int checked = 0;
        for (int m = 0; m < ModelStore.COUNT; m++) {
            final int model = m;
            for (int ctx : Engine.windows(model)) for (Engine.Mode mode : Engine.Mode.values())
                for (int limit : new int[]{512, 1024, 2048, 4096})
                    for (int budget : new int[]{0, 2048, 4096, 8192}) {
                        String effort = budget == 0 ? "off" : model == ModelStore.HORIZON ? "high" : "on";
                        int total = limit + budget;
                        int min = total < 4096 ? 4096 : total < 8192 ? 8192 : 16384;
                        if(model>=8 && min>4096) reject(() -> ChatStore.minimumWindow(model,limit,budget));
                        else check(ChatStore.minimumWindow(model, limit, budget) == min, "Minimum supported window");
                        checked++;
                        if (total >= ctx || (model >= 7 && mode != Engine.Mode.FULL) || (model>=8 && budget>0)) {
                            reject(() -> new Engine.Session(model, ctx, mode, model==ModelStore.FLASH, limit, budget, effort));
                            continue;
                        }
                        Engine.Session spec = new Engine.Session(model, ctx, mode, model==ModelStore.FLASH, limit, budget, effort);
                        spec.checkReady(model, mode.name(), budget, effort);
                        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
                        spec.writeRequest(new DataOutputStream(bytes), new byte[]{7, 8});
                        ByteBuffer frame = ByteBuffer.wrap(bytes.toByteArray());
                        check(frame.getInt() == 2 && frame.getInt() == total && frame.get() == 7 &&
                                frame.get() == 8 && !frame.hasRemaining(), "Wire length, total output and payload");
                        spec.checkCounters(total, budget, budget > 0 ? 1 : 0, limit, 0, 0, 0);
                        spec.checkCounters(limit, 0, 0, limit, 0, 0, 0);
                        reject(() -> spec.checkCounters(total + 1, budget, 0, limit + 1, 0, 0, 0));
                        reject(() -> spec.checkCounters(total, budget + 1, 0, limit - 1, 0, 0, 0));
                        reject(() -> spec.checkCounters(limit + 1, 0, 0, limit + 1, 0, 0, 0));
                    }
        }
        check(checked == 2176, "Output matrix incomplete");
        System.out.println("Passed " + checked + " output budget combinations.");
    }

    private static void debugLimits() throws IOException {
        int[] windows = {4096, 8192, 16384, 32768, 65536};
        int[] limits = {512, 1024, 2048, 4096, 8192, 16384, 32768};
        int[] budgets = {0, 2048, 4096, 8192, 16384, 32768};
        int valid = 0, invalid = 0;
        File file = new File("synthetic.gguf");
        for (int id = 0; id < ModelStore.COUNT; id++) {
            final int model = id;
            boolean flash = model == ModelStore.FLASH;
            if (flash) check(valid == 3120 && invalid == 6120, "Original debug coverage changed");
            check(Arrays.equals(Engine.windows(model, true), windows), "Extended context choices");
            check(Arrays.equals(Engine.windows(model), Engine.windows(model, false)), "Normal context choices");
            Engine.Session base = session(model, 4096, Engine.Mode.FULL, 0, "off");
            Engine.Session debug = new Engine.Session(model, 4096, Engine.Mode.FULL, flash, 1024, 0, "off", true);
            check(!base.debug && debug.debug && !base.key(file).equals(debug.key(file)), "Isolate worker keys");
            Map<String,String> env = new HashMap<>();
            Engine.parameters(env, debug, null, Collections.emptyList());
            check("1".equals(env.get("CB_DEBUG_LIMITS")), "Explicit debug switch");
            Engine.parameters(env, base, null, Collections.emptyList());
            check(!env.containsKey("CB_DEBUG_LIMITS"), "Switch back to normal");
            for (int ctx : windows) for (Engine.Mode mode : Engine.Mode.values()) {
                if ((flash || model >= 3 && model <= 6) && mode == Engine.Mode.FULL) {
                    Engine.Session cpu = new Engine.Session(model,ctx,mode,true,512,0,"off",true);
                    check(cpu.plan.cpu && cpu.plan.layers == 0 && cpu.ctx == ctx, "Preserve CPU settings");
                    if (flash) reject(() -> new Engine.Session(model,ctx,mode,false,512,0,"off",true));
                } else reject(() -> new Engine.Session(model,ctx,mode,true,512,0,"off",true));
                for (int limit : limits) for (int budget : budgets) {
                    String effort = budget == 0 ? "off" : model == ModelStore.HORIZON ? "medium" : "on";
                    int total = limit + budget;
                    check(ChatStore.totalOutput(limit, budget, true) == total, "Combined debug allowance");
                    if (total == 65536) reject(() -> ChatStore.minimumWindow(model,limit,budget,true));
                    else {
                        int minimum = 4096;
                        while (minimum <= total) minimum *= 2;
                        check(ChatStore.minimumWindow(model,limit,budget,true) == minimum, "Reserve input space");
                    }
                    if (total >= ctx || model >= 7 && mode != Engine.Mode.FULL || model >= 8 && budget > 0) {
                        reject(() -> new Engine.Session(model,ctx,mode,flash,limit,budget,effort,true));
                        invalid++;
                        continue;
                    }
                    Engine.Session spec = new Engine.Session(model,ctx,mode,flash,limit,budget,effort,true);
                    check(spec.debug && spec.total == total && spec.ctx == ctx, "Extended session");
                    Engine.parameters(env, spec, null, Collections.emptyList());
                    check("1".equals(env.get("CB_DEBUG_LIMITS")) && Integer.toString(ctx).equals(env.get("CB_CONTEXT"))
                            && Integer.toString(budget).equals(env.get("CB_THINK_BUDGET")), "Extended worker options");
                    spec.checkReady(model,mode.name(),budget,effort);
                    ByteArrayOutputStream bytes = new ByteArrayOutputStream();
                    spec.writeRequest(new DataOutputStream(bytes), new byte[]{1});
                    ByteBuffer frame = ByteBuffer.wrap(bytes.toByteArray());
                    check(frame.getInt() == 1 && frame.getInt() == total && frame.get() == 1 && !frame.hasRemaining(),
                            "Full wire allowance");
                    spec.checkCounters(total, budget, budget > 0 ? 1 : 0, limit, 0, 0, 0);
                    reject(() -> spec.checkCounters(total, budget + 1, 0, limit - 1, 0, 0, 0));
                    reject(() -> spec.checkCounters(limit + 1, 0, 0, limit + 1, 0, 0, 0));
                    valid++;
                }
            }
        }
        for (int bad : new int[]{-1, 0, 2048, 8193, 131072, Integer.MAX_VALUE})
            reject(() -> new Engine.Session(4, bad, Engine.Mode.FULL, false, 512, 0, "off", true));
        reject(() -> new Engine.Session(4,65536,Engine.Mode.FULL,false,8192,0,"off",false));
        reject(() -> new Engine.Session(0,65536,Engine.Mode.FULL,false,8192,0,"off",false));
        reject(() -> new Engine.Session(0,65536,Engine.Mode.FULL,false,512,16384,"on",false));
        reject(() -> new Engine.Session(6,65536,Engine.Mode.FULL,false,512,16384,"on",true));
        check(valid == 3145 && invalid == 6935, "Missing debug combinations");
        System.out.println("Passed debug limits: " + valid + " allowed and " + invalid + " rejected.");
    }

    private static void catalog() throws IOException {
        check(!ModelStore.isModel(ModelStore.PROJECTOR), "Projector must not be a language model");
        check(ModelStore.QWEN9 == 4 && ModelStore.QWEN9_Q3 == 7 && ModelStore.QWEN27==8 && ModelStore.V3==9 && ModelStore.PREVIEW==10 && ModelStore.FLASH==11 && ModelStore.TABLE==12 && ModelStore.PROJECTOR==13,
                "Keep existing model identifiers");
        check(!ModelStore.isModel(ModelStore.TABLE) && !ModelStore.complete(ModelStore.TABLE,true,true),"No standalone table");
        check(ModelStore.PROJECTOR_QWEN9==14 && ModelStore.PROJECTOR_GEMMA==15,"New vision components");
        for(int id=-1;id<=ModelStore.FILES.length;id++){
            int expected=id==3?13:id==4||id==7?14:id==5?15:-1;
            check(ModelStore.projectorFor(id)==expected && ModelStore.supportsImages(id)==(expected>=0),
                    "Model-specific projector: "+id);
        }
        for(int mask=0;mask<4;mask++)check(ModelStore.complete(11,(mask&1)!=0,(mask&2)!=0)==(mask==3),"Both shards required");
        String[] formats={"Q4_K_M","Q4_K_M","Q4_0","Q4_K_M","Q4_K_M","Q4_K_M","Q4_K_M",
                "Q3_K_M","UD-IQ2_XXS","Q3_K_M","Q3_K_M","UD-IQ1_S"};
        check(formats.length==ModelStore.COUNT,"Every selectable model needs a format");
        for(int id=0;id<ModelStore.FILES.length;id++){
            String expected=ModelStore.TITLES[id];
            if(ModelStore.isModel(id)){
                String suffix=id==ModelStore.FLASH?"-00001-of-00002.gguf":".gguf";
                check(ModelStore.FILES[id].endsWith("-"+formats[id]+suffix),"File quantization: "+id);
                expected+=" · "+formats[id];
            }
            check(ModelStore.label(id).equals(expected),"Catalog label: "+expected);
            check(ModelStore.checkOnImport(id,false)==(id!=11&&id!=12),"Manual flash import");
            check(ModelStore.checkOnImport(id,true),"Manual catalog");
            check(Engine.program(id).equals(id==11?"libsession-flash.so":"libsession.so"),"Isolated runtime");
        }
        File first=new StubFile("/test/"+ModelStore.FILES[11],ModelStore.SIZES[11]);
        File second=new StubFile("/other/"+ModelStore.FILES[12],ModelStore.SIZES[12]);
        String initial=new ModelStore.Pair(first,second,"stamp1","stamp2").key;
        check(!initial.equals(new ModelStore.Pair(first,second,"stamp1","changed").key),"Second stamp affects reuse");
        reject(()->new ModelStore.Pair(second,first,"a","b"));
        reject(()->new ModelStore.Pair(first,null,"a","b"));
        reject(()->new ModelStore.Pair(first,second,"a",null));
        reject(()->new ModelStore.Pair(first,new StubFile(second.getPath(),second.length()-1),"a","b"));
        Engine.weightSummary(11,"UD-IQ1_S",21261327872L,56376690560L);
        reject(()->Engine.weightSummary(11,"UD-IQ1_S",9741069824L,35896231808L));
        check(ModelStore.FILES[4].equals("Qwen3.5-9B-Q4_K_M.gguf") &&
                ModelStore.FILES[7].equals("Qwen3.5-9B-Q3_K_M.gguf") && ModelStore.SIZES[7] == 4673643744L &&
                ModelStore.HASHES[7].equals("8fed90306e4f019e2bf35f3766470b7bc59ea1a9dae00f5ceb20b43cb5514393"),
                "Distinct 9B artifacts");
        check(ModelStore.label(4).contains("Q4_K_M") && ModelStore.label(7).contains("Q3_K_M") &&
                ModelStore.qwen(7), "Differentiate quantizations in the model picker");
        check(ModelStore.FILES[ModelStore.PROJECTOR].equals("mmproj-Qwen3.5-4B-F16.gguf") &&
                ModelStore.HASHES[ModelStore.PROJECTOR].equals("cd88edcf8d031894960bb0c9c5b9b7e1fea6ebee02b9f7ce925a00d12891f864"),
                "Existing projector verification key");
        for (int id = 0; id < ModelStore.FILES.length; id++) {
            long size = ModelStore.SIZES[id];
            String hash = ModelStore.HASHES[id];
            byte[] digest = new byte[32];
            for (int i = 0; i < digest.length; i++) {
                digest[i] = (byte) Integer.parseInt(hash.substring(2 * i, 2 * i + 2), 16);
            }
            check(ModelStore.identify(size, digest) == id, "Model identification");
            if (id == 7) reject(() -> ModelStore.identify(ModelStore.SIZES[4], digest));
            if (id == 4) reject(() -> ModelStore.identify(ModelStore.SIZES[7], digest));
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
        for (int m = 0; m < ModelStore.COUNT; m++) {
            String prefix = m == 0 ? "<s>" : m == 1 ? "<|startoftext|>" : "";
            Engine.Session direct = session(m, m>=8?4096:16384, Engine.Mode.FULL, 0, "off");
            String expected = prefix + qwen + (m == 1 ? "<think></think>" : "<think>\n\n</think>\n\n");
            String system="<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n";
            if (m >= 9) expected=system+qwen+"<think></think>";
            if (m == 5) expected = "<bos>" + gemma;
            if (m == 6) expected = "<|ifm|begin_of_text|>" + horizon + "<ifm|think>\n</ifm|think>\n";
            check(text(direct, Collections.emptyList(), "q").equals(expected), "Direct template " + m);
            if (ModelStore.qwen(m)) {
                String block=m==8?"<think>\n\n</think>\n\n":m>=9?"<think></think>":"";
                String prior = "<|im_start|>user\nu<|im_end|>\n<|im_start|>assistant\n"+block+"a<|im_end|>\n";
                String history=m>=9?system+prior+qwen+block:prior+expected;
                check(text(direct, turns, "q").equals(history), "Qwen history " + m);
                if(m>=8) {
                    final int model=m;
                    reject(() -> session(model,4096,Engine.Mode.FULL,2048,"on"));
                    reject(() -> session(model,8192,Engine.Mode.FULL,0,"off"));
                    continue;
                }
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
                spec.checkCounters(budget + 12, budget, 1, 12, 0, 0, 0);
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
        for (int model = 0; model < ModelStore.COUNT; model++) {
          for (int component : new int[]{ModelStore.PROJECTOR, ModelStore.PROJECTOR_QWEN9, ModelStore.PROJECTOR_GEMMA}) {
            File projector = new StubFile("/test/" + ModelStore.FILES[component], ModelStore.SIZES[component]);
            List<File> images = new ArrayList<>();
            for (int n = 1; n <= 4; n++) {
                boolean allowed=component==ModelStore.projectorFor(model) && n<=3;
                images.add(new StubFile("/test/" + n + ".jpg", 100));
                Map<String, String> env = new HashMap<>();
                try {
                    Engine.Mode mode = model >= 7 ? Engine.Mode.FULL : Engine.Mode.QUICK_JOINT;
                    Engine.Session spec = model>=8 ? session(model,4096,mode,0,"off") :
                            session(model, 8192, mode, 2048, model == 6 ? "low" : "on");
                    Engine.parameters(env, spec, projector, images);
                    check(allowed, "Image count, model or projector");
                    check(env.get("CB_MMPROJ").equals("/test/" + ModelStore.FILES[component]), "Projection path");
                    check((model==ModelStore.GEMMA?"70":"8").equals(env.get("CB_IMAGE_MIN_TOKENS")), "Minimum image tokens");
                    check((model==ModelStore.GEMMA?"280":"512").equals(env.get("CB_IMAGE_TOKENS")), "Maximum image tokens");
                    check(env.get("CB_IMAGES").split(":").length == n, "Number of paths");
                    check("0".equals(env.get("GGML_HEXAGON_NHMX")), "Image arithmetic");
                    if (n == 3) check(env.get("CB_IMAGES").equals("/test/1.jpg:/test/2.jpg:/test/3.jpg"), "Image order");
                } catch (IOException expected) {
                    check(!allowed, "Expected image input to succeed");
                }
            }
          }
        }
    }

    private static void flash() throws IOException {
        for(int thermal=-1;thermal<=7;thermal++){
            boolean allowed=thermal>=0&&thermal<3;
            check((Engine.flashStopReason(thermal,false)==null)==allowed,"Thermal guard");
            check(Engine.flashStopReason(thermal,true)!=null,"Low-memory guard");
        }
        Engine.Session base=new Engine.Session(11,4096,Engine.Mode.FULL,true,512,0,"off");
        Engine.Session large=new Engine.Session(11,65536,Engine.Mode.FULL,true,32768,0,"off",true);
        Engine.checkFlash(base,1,4096,72,30,0,4096);
        Engine.checkFlash(large,1,4096,72,30,1,65536);
        reject(()->Engine.checkFlash(large,1,4096,72,30,0,65536));
        reject(()->Engine.checkFlash(large,1,4096,72,30,1,4096));
        reject(()->Engine.checkFlash(base,0,4096,72,30,0,4096));
        reject(()->Engine.checkFlash(base,1,4095,72,30,0,4096));
        reject(()->Engine.checkFlash(base,1,4096,80,30,0,4096));
        reject(()->Engine.checkFlash(base,1,4096,72,29,0,4096));
        Engine.rowSummary(base,16,48,4,2,2,7,5);
        Engine.rowSummary(base,16,0,1,0,1,9,9);
        // A 4,096-row cache can service many batches. Test the full legal input and answer.
        Engine.rowSummary(large,16,1048544,65535,32768,32768,32768,0);
        Engine.rowSummary(large,0,524288,32768,1,32767,32768,32767);
        reject(()->Engine.rowSummary(large,0,1048576,65536,32768,32768,32768,0));
        reject(()->Engine.rowSummary(large,0,1048576,65536,32769,32768,32769,0));
        reject(()->Engine.rowSummary(base,0,1048560,65535,32768,32768,32768,0));
        reject(()->Engine.rowSummary(base,16,47,4,2,2,7,5));
        reject(()->Engine.rowSummary(base,16,48,4,2,2,7,4));
        reject(()->Engine.rowSummary(base,16,48,4,2,2,1,-1));
        String reason="无法分配模型上下文，请调小窗口后重试。";
        for(boolean debug:new boolean[]{false,true}){
            IOException error = Engine.failure(new Engine.NativeFailure(reason),11,Engine.Mode.FULL,true,
                    debug,"allocation failed",true);
            String shown = Engine.flashFailure(error,65536,32768).getMessage();
            check(shown.contains(reason)&&shown.contains("65,536")&&shown.contains("32,768"),"Explicit window failure");
        }
        check(!Engine.flashFailure(new IOException("log /files/test"),65536,32768).getMessage().contains("/files/"),
                "Do not show worker paths");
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
        debugLimits();
        catalog();
        flash();
        prompts();
        images();
        check(Arrays.equals(Pictures.scaled(4096, 3072, 1024), new int[]{1024, 768}), "Landscape");
        check(Arrays.equals(Pictures.scaled(3072, 4096, 1024), new int[]{768, 1024}), "Portrait");
        check(Arrays.equals(Pictures.scaled(89, 90, 1024), new int[]{89, 90}), "Small images");
        logs();
        System.out.println("Passed model configuration, protocol, image sizing, and diagnostic checks.");
    }
}
