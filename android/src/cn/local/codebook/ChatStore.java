package cn.local.codebook;

import android.content.SharedPreferences;
import java.io.IOException;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;

/** The unified index uses separate keys in the original file so explicit deletion can update both views together. */
final class ChatStore {
    static final String FILE = "book";
    private static final int VERSION = 1;
    private final SharedPreferences prefs;
    private final LegacyReader reader;
    private final ArrayList<Long> order = new ArrayList<>();
    private long lastIssued;

    static final int DEFAULT_BUDGET = 2048;
    private static final int[] ANSWERS = {512, 1024, 2048, 4096};
    private static final int[] DEBUG_ANSWERS = {512, 1024, 2048, 4096, 8192, 16384, 32768};
    private static final int[] BUDGETS = {DEFAULT_BUDGET, 4096, 8192};
    private static final int[] DEBUG_BUDGETS = {DEFAULT_BUDGET, 4096, 8192, 16384, 32768};

    static int[] answers(boolean debug) { return (debug ? DEBUG_ANSWERS : ANSWERS).clone(); }
    static int[] budgets(boolean debug) { return (debug ? DEBUG_BUDGETS : BUDGETS).clone(); }

    static boolean validLimit(int n) { return validLimit(n, false); }
    static boolean validLimit(int n, boolean debug) {
        return java.util.Arrays.binarySearch(debug ? DEBUG_ANSWERS : ANSWERS, n) >= 0;
    }

    static boolean validBudget(int amount) { return validBudget(amount, false); }
    static boolean validBudget(int amount, boolean debug) {
        return java.util.Arrays.binarySearch(debug ? DEBUG_BUDGETS : BUDGETS, amount) >= 0;
    }

    // Only a disabled request sends zero. Saved options retain the last selected tier.
    static int totalOutput(int limit, int activeBudget) {
        return totalOutput(limit, activeBudget, false);
    }

    static int totalOutput(int limit, int activeBudget, boolean debug) {
        if (!validLimit(limit, debug)) throw new IllegalArgumentException("请选择有效的正文上限。");
        if (activeBudget != 0 && !validBudget(activeBudget, debug))
            throw new IllegalArgumentException(debug ? "请选择有效的思考上限。" : "思考上限只能选 2,048、4,096 或 8,192 个词元。");
        return limit + activeBudget;
    }

    static int minimumWindow(int model, int limit, int activeBudget) {
        return minimumWindow(model, limit, activeBudget, false);
    }

    static int minimumWindow(int model, int limit, int activeBudget, boolean debug) {
        int total = totalOutput(limit, activeBudget, debug);
        for (int window : Engine.windows(model, debug)) if (total < window) return window;
        throw new IllegalArgumentException("此模型的上下文窗口不足，请降低输出上限。");
    }

    static boolean supportsCpu(int model) {
        return ModelStore.general(model) && !Engine.fixedPlan(model);
    }

    static boolean validEffort(String value) {
        return "low".equals(value) || "medium".equals(value) || "high".equals(value);
    }

    static Engine.Mode mode(boolean quick, boolean joint) {
        if (quick) return joint ? Engine.Mode.QUICK_JOINT : Engine.Mode.QUICK;
        return joint ? Engine.Mode.FULL_JOINT : Engine.Mode.FULL;
    }

    private static String optionsKey(int model, boolean debug) {
        return (debug ? "unified_debug_model_" : "unified_model_") + model + "_";
    }

    static final class Options {
        final int model, window, limit;
        final Engine.Mode mode;
        final boolean cpu, thinking, debug;
        final int budget;
        final String effort;

        Options(int model, int window, int limit, Engine.Mode mode, boolean cpu, boolean thinking,
                int budget, String effort) {
            this(model, window, limit, mode, cpu, thinking, budget, effort, false);
        }

        Options(int model, int window, int limit, Engine.Mode mode, boolean cpu, boolean thinking,
                int budget, String effort, boolean debug) {
            if (!ModelStore.isModel(model) || !Engine.validWindow(model, window, debug)
                    || !validLimit(limit, debug) || mode == null)
                throw new IllegalArgumentException("请检查所选模型、上下文窗口和正文上限。");
            Engine.checkMode(model, mode, cpu);
            if (!validBudget(budget, debug) || thinking && !Engine.supportsThinking(model))
                throw new IllegalArgumentException("请检查所选模型和思考上限。");
            if (totalOutput(limit, thinking ? budget : 0, debug) >= window)
                throw new IllegalArgumentException("请扩大上下文窗口或降低输出上限，给输入留出空间。");
            if (model == ModelStore.HORIZON ? !validEffort(effort) : !"on".equals(effort))
                throw new IllegalArgumentException("当前模型的思考强度无效。");
            this.debug = debug;
            this.effort = effort;
            this.thinking = thinking;
            this.budget = budget;
            this.model = model;
            this.window = window;
            this.limit = limit;
            this.mode = mode;
            this.cpu = cpu;
        }

        String nativeEffort() { return thinking ? effort : "off"; }

        private void write(SharedPreferences.Editor editor) {
            String prefix = optionsKey(model, debug);
            editor.putString(prefix + "effort", effort);
            editor.putBoolean(prefix + "thinking", thinking).putInt(prefix + "budget", budget);
            editor.putInt(prefix + "window", window).putInt(prefix + "limit", limit)
                    .putBoolean(prefix + "cpu", cpu).putString(prefix + "mode", mode.name());
        }
    }

    private static int number(SharedPreferences p, String key, int fallback) {
        try { return p.getInt(key, fallback); }
        catch (ClassCastException ignored) { return fallback; }
    }

    private static boolean flag(SharedPreferences p, String key) {
        try { return p.getBoolean(key, false); }
        catch (ClassCastException ignored) { return false; }
    }

    private static Engine.Mode selectedMode(SharedPreferences p, String key, Engine.Mode fallback) {
        try { return Engine.Mode.valueOf(p.getString(key, fallback.name())); }
        catch (IllegalArgumentException | ClassCastException ignored) { return fallback; }
    }

    private static Options normalized(int model, int window, int limit, Engine.Mode mode, boolean cpu) {
        return normalized(model, window, limit, mode, cpu, false);
    }

    private static Options normalized(int model, int window, int limit, Engine.Mode mode, boolean cpu, boolean debug) {
        if (!Engine.validWindow(model, window, debug)) {
            // Invalid records always recover to the original window, even for a debug profile.
            int[] windows = Engine.windows(model);
            window = model == ModelStore.HORIZON ? 4096 : windows[windows.length-1];
        }
        if (!validLimit(limit, debug) || limit >= window) limit = 1024;
        boolean compatible = model == ModelStore.FLASH || cpu && supportsCpu(model);
        return new Options(model, window, limit, compatible || Engine.fixedPlan(model) ? Engine.Mode.FULL : mode, compatible, false,
                DEFAULT_BUDGET, model == ModelStore.HORIZON ? "high" : "on", debug);
    }

    private static Engine.Mode defaultMode(int model) {
        return model == Engine.LFM3 ? Engine.Mode.QUICK : Engine.Mode.FULL;
    }

    Options options(int model) { return options(model, false); }

    Options options(int model, boolean debug) {
        if (!ModelStore.isModel(model)) throw new IllegalArgumentException("模型编号无效。");
        String key = optionsKey(model, debug);
        if (debug && !prefs.contains(key + "window")) {
            Options base = options(model, false);
            return new Options(model, base.window, base.limit, base.mode, base.cpu, base.thinking,
                    base.budget, base.effort, true);
        }
        Options base = normalized(model, number(prefs, key + "window", 0), number(prefs, key + "limit", 1024),
                selectedMode(prefs, key + "mode", defaultMode(model)), flag(prefs, key + "cpu"), debug);
        int budget = number(prefs, key + "budget", DEFAULT_BUDGET);
        if (!validBudget(budget, debug)) budget = DEFAULT_BUDGET;
        String effort = base.effort;
        if (model == ModelStore.HORIZON) {
            try {
                String saved = prefs.getString(key + "effort", "high");
                if (validEffort(saved)) effort = saved;
            } catch (ClassCastException ignored) { }
        }
        boolean enabled = Engine.supportsThinking(model) && flag(prefs, key + "thinking")
                && totalOutput(base.limit, budget, debug) < base.window;
        return new Options(model, base.window, base.limit, base.mode, base.cpu, enabled, budget, effort, debug);
    }

    void saveOptions(Options selected, Options[] edited) {
        for (Options item : edited) if (item != null && item.debug != selected.debug)
            throw new IllegalArgumentException("设置档位已切换，请重新打开模型设置。");
        SharedPreferences.Editor editor = prefs.edit();
        for (Options item : edited) if (item != null) item.write(editor);
        selected.write(editor);
        editor.putInt("unified_selected", selected.model).apply();
    }

    private static Options legacyOptions(SharedPreferences old, int model, int previousGeneral) {
        if (ModelStore.supports(model, true)) {
            boolean global = !flag(old, "qa_per_model") && previousGeneral == model &&
                    !old.contains("qa_window_" + model);
            String suffix = global ? "" : "_" + model;
            return normalized(model, number(old, "qa_window" + suffix, 0),
                    number(old, "qa_max" + suffix, 1024), Engine.Mode.FULL, flag(old, "qa_cpu" + suffix));
        }
        Engine.Mode mode = Engine.Mode.FULL;
        if (model == Engine.LFM3) {
            mode = old.contains("lfm3_mode") ? selectedMode(old, "lfm3_mode", Engine.Mode.QUICK)
                    : flag(old, "joint") ? Engine.Mode.FULL_JOINT : Engine.Mode.QUICK;
        }
        return normalized(model, number(old, "window", 0), number(old, "max", 1024), mode, false);
    }

    interface LegacyReader {
        List<Legacy> read(String history) throws Exception;
    }

    static final class Legacy {
        final long originalId;
        final String turns, original;
        Legacy(long originalId, String turns, String original) {
            if (originalId <= 0 || turns == null || turns.isEmpty())
                throw new IllegalArgumentException("旧对话格式无效。");
            this.originalId = originalId;
            this.turns = turns;
            this.original = original;
        }
    }

    private static String fingerprint(String original) {
        try {
            byte[] bytes = java.security.MessageDigest.getInstance("SHA-256")
                    .digest(original.getBytes(java.nio.charset.StandardCharsets.UTF_8));
            return java.util.Base64.getEncoder().encodeToString(bytes);
        } catch (java.security.NoSuchAlgorithmException e) {
            throw new IllegalStateException("无法核对旧对话。", e);
        }
    }

    // Old identifiers are timestamps. They may collide between lists or even within one list.
    // Assign every record a new monotonic identifier. Never reuse it after deletion.
    private static void migrate(SharedPreferences old, LegacyReader reader) throws Exception {
        int code = number(old, "model", 0);
        int general = number(old, "qa_model", ModelStore.QWEN4);
        if (!ModelStore.supports(code, false)) code = 0;
        if (!ModelStore.supports(general, true)) general = ModelStore.QWEN4;
        boolean active = flag(old, "general");
        SharedPreferences.Editor edit = old.edit().putInt("unified_selected", active ? general : code);
        for (int i = 0; i < ModelStore.COUNT; i++)
            if (ModelStore.isModel(i)) legacyOptions(old, i, general).write(edit);
        ArrayList<Long> ids = new ArrayList<>();
        long last = 0, previous = 0;
        for (boolean isGeneral : new boolean[]{active, !active}) {
            String prefix = isGeneral ? "qa_" : "";
            long selected = old.getLong(prefix + "last", 0);
            long found = 0;
            for (Legacy row : reader.read(old.getString(prefix + "history", "[]"))) {
                long id = ids.size() + 1L;
                ids.add(id);
                edit.putString("unified_from_" + id, prefix).putString("unified_original_" + id, fingerprint(row.original))
                        .putString("unified_turns_" + id, row.turns).putInt("unified_used_" + id, isGeneral ? general : code);
                if (selected == row.originalId && found == 0) found = id;
            }
            if (isGeneral == active) last = found;
            else previous = found;
        }
        if (previous > 0) {
            ids.remove(Long.valueOf(previous));
            ids.add(0, previous);
        }
        if (last > 0) {
            ids.remove(Long.valueOf(last));
            ids.add(0, last);
        }
        // Publish the schema marker and all data together, after both old lists were decoded.
        if (!edit.putString("unified_order", encode(ids)).putLong("unified_issued", ids.size())
                .putLong("unified_legacy", ids.size()).putLong("unified_last", last).putLong("unified_previous", previous)
                .putInt("unified_schema", VERSION).commit())
            throw new IOException("无法保存迁移后的对话，请检查可用空间。");
    }

    static synchronized ChatStore open(SharedPreferences target, LegacyReader reader)
            throws Exception {
        if (!target.contains("unified_schema")) migrate(target, reader);
        return new ChatStore(target, reader);
    }

    private ChatStore(SharedPreferences prefs, LegacyReader reader) throws IOException {
        this.prefs = prefs;
        this.reader = reader;
        if (prefs.getInt("unified_schema", -1) != VERSION)
            throw new IOException("对话格式与当前应用版本不匹配。");
        lastIssued = prefs.getLong("unified_issued", 0);
        if (lastIssued < 0) throw new IOException("对话编号无效。");
        String ids = prefs.getString("unified_order", "");
        HashSet<Long> seen = new HashSet<>();
        if (!ids.isEmpty()) for (String item : ids.split(",", -1)) {
            long id = Long.parseLong(item);
            if (id <= 0 || id > lastIssued || !seen.add(id) || !prefs.contains("unified_turns_" + id))
                throw new IOException("对话目录不完整，请检查应用数据。");
            order.add(id);
        }
    }

    private static String encode(List<Long> ids) {
        StringBuilder list = new StringBuilder();
        for (long id : ids) {
            if (list.length() > 0) list.append(',');
            list.append(id);
        }
        return list.toString();
    }

    int selected() {
        int id = number(prefs, "unified_selected", 0);
        return ModelStore.isModel(id) ? id : 0;
    }

    int modelFor(long id) {
        int model = number(prefs, "unified_used_" + id, selected());
        return ModelStore.isModel(model) ? model : selected();
    }

    List<Long> entries() { return new ArrayList<>(order); }
    long previous() { return prefs.getLong("unified_previous", 0); }
    long last() { return prefs.getLong("unified_last", 0); }
    boolean migrated(long id) { return id > 0 && id <= prefs.getLong("unified_legacy", 0); }

    String turns(long id) {
        if (id == 0) return "[]";
        if (!order.contains(id)) throw new IllegalArgumentException("找不到这段对话。");
        return prefs.getString("unified_turns_" + id, "");
    }

    void select(long id, int model) {
        if (id != 0 && !order.contains(id) || !ModelStore.isModel(model))
            throw new IllegalArgumentException("找不到对话或模型。");
        prefs.edit().putLong("unified_last", id).putInt("unified_selected", model).apply();
    }

    long save(long id, int model, String turns) {
        if (turns == null || turns.isEmpty() || !ModelStore.isModel(model))
            throw new IllegalArgumentException("对话内容或模型无效。");
        if (id == 0) {
            if (lastIssued == Long.MAX_VALUE) throw new IllegalStateException("对话编号已用完。");
            id = ++lastIssued;
        } else if (!order.remove(Long.valueOf(id))) {
            throw new IllegalArgumentException("找不到要更新的对话。");
        }
        order.add(0, id);
        prefs.edit().putString("unified_turns_" + id, turns).putInt("unified_used_" + id, model)
                .putString("unified_order", encode(order)).putLong("unified_issued", lastIssued)
                .putLong("unified_last", id).putInt("unified_selected", model).apply();
        return id;
    }

    private void forgetOriginal(long id, SharedPreferences.Editor editor) throws Exception {
        String prefix = prefs.getString("unified_from_" + id, null);
        String hash = prefs.getString("unified_original_" + id, null);
        if (hash == null || (!"".equals(prefix) && !"qa_".equals(prefix)))
            throw new IOException("旧对话索引无效。");
        List<Legacy> rows = reader.read(prefs.getString(prefix + "history", "[]"));
        // Compare the original object, including metadata. A timestamp alone cannot identify a record.
        int match = -1;
        for (int i = 0; i < rows.size(); i++) {
            if (hash.equals(fingerprint(rows.get(i).original))) {
                match = i;
                break;
            }
        }
        if (match < 0) throw new IOException("旧版对话已变化，无法确认对应的记录。");
        Legacy deleted = rows.remove(match);
        StringBuilder body = new StringBuilder("[");
        for (Legacy row : rows) {
            if (body.length() > 1) body.append(',');
            body.append(row.original);
        }
        editor.putString(prefix + "history", body.append(']').toString());
        if (prefs.getLong(prefix + "last", 0) == deleted.originalId) {
            boolean remaining = false;
            for (Legacy row : rows) if (row.originalId == deleted.originalId) remaining = true;
            if (!remaining) editor.putLong(prefix + "last", 0);
        }
        editor.remove("unified_from_" + id).remove("unified_original_" + id);
    }

    void remove(long id) throws Exception {
        if (!order.contains(id)) throw new IllegalArgumentException("找不到要删除的对话。");
        SharedPreferences.Editor e = prefs.edit();
        if (migrated(id)) forgetOriginal(id, e);
        order.remove(Long.valueOf(id));
        e.remove("unified_turns_" + id).remove("unified_used_" + id).putString("unified_order", encode(order));
        if (last() == id) e.putLong("unified_last", 0);
        if (previous() == id) e.putLong("unified_previous", 0);
        e.apply();
    }
}
