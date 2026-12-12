package cn.local.codebook;

import android.content.SharedPreferences;
import java.io.IOException;
import java.lang.reflect.Proxy;
import java.util.*;

/** All fixture strings are synthetic tokens. These tests need no Android runtime or local model. */
public final class ChatStoreTest {
    private static void require(boolean result, String name) {
        if (!result) throw new AssertionError(name);
    }

    private interface Attempt { void run() throws Exception; }
    private static void reject(Attempt attempt) throws Exception {
        try {
            attempt.run();
            throw new AssertionError("Expected a rejection");
        } catch (IllegalArgumentException | IOException expected) { }
    }

    private static final class Memory {
        final Map<String, Object> values = new HashMap<>();
        boolean writable = true;
        final SharedPreferences prefs = (SharedPreferences) Proxy.newProxyInstance(
                getClass().getClassLoader(), new Class<?>[]{SharedPreferences.class}, (o, method, args) -> {
                    String name = method.getName();
                    if (name.equals("edit")) return editor();
                    if (name.equals("contains")) return values.containsKey(args[0]);
                    if (name.startsWith("get")) return values.getOrDefault(args[0], args[1]);
                    throw new AssertionError(name);
                });

        private SharedPreferences.Editor editor() {
            Map<String, Object> changes = new HashMap<>();
            return (SharedPreferences.Editor) Proxy.newProxyInstance(getClass().getClassLoader(),
                    new Class<?>[]{SharedPreferences.Editor.class}, (o, method, args) -> {
                        String name = method.getName();
                        if (name.startsWith("put") || name.equals("remove")) {
                            changes.put((String) args[0], name.equals("remove") ? null : args[1]);
                            return o;
                        }
                        if (name.equals("apply") || name.equals("commit")) {
                            if (writable) for (Map.Entry<String, Object> item : changes.entrySet()) {
                                if (item.getValue() == null) values.remove(item.getKey());
                                else values.put(item.getKey(), item.getValue());
                            }
                            return name.equals("commit") ? writable : null;
                        }
                        throw new AssertionError(name);
                    });
        }
    }

    // LegacyReader is injected to isolate the migration tests from android.jar's JSON stubs.
    private static List<ChatStore.Legacy> rows(String data) throws IOException {
        List<ChatStore.Legacy> result = new ArrayList<>();
        if (data.equals("[]")) return result;
        if (!data.matches("\\[[0-9]+[A-Z](,[0-9]+[A-Z])*\\]")) throw new IOException("Invalid fixture");
        for (String item : data.substring(1, data.length() - 1).split(",")) {
            int split = item.length() - 1;
            result.add(new ChatStore.Legacy(Long.parseLong(item.substring(0, split)),
                    item.substring(split), item));
        }
        return result;
    }

    private static ChatStore open(Memory db) throws Exception {
        return ChatStore.open(db.prefs, ChatStoreTest::rows);
    }

    private static void migration(boolean general) throws Exception {
        Memory db = new Memory();
        db.values.put("general", general);
        db.values.put("history", "[10A,10B,20C]");
        db.values.put("qa_history", "[10D,30E]");
        db.values.put("last", 10L);
        db.values.put("qa_last", 10L);
        db.values.put("model", 1);
        db.values.put("qa_model", 4);
        db.values.put("window", 32768);
        db.values.put("max", 2048);
        db.values.put("lfm3_mode", "QUICK_JOINT");
        db.values.put("qa_cpu_4", true);
        db.values.put("qa_max_4", 512);
        db.values.put("qa_window_4", 8192);
        Map<String, Object> legacy = new HashMap<>(db.values);
        ChatStore chats = open(db);
        require(db.values.entrySet().containsAll(legacy.entrySet()), "Keep old keys for rollback");
        List<Long> ids = chats.entries();
        require(ids.size() == 5 && new HashSet<>(ids).size() == 5, "Preserve colliding IDs");
        require(chats.last() == ids.get(0) && chats.previous() == ids.get(1), "Restore both selections");
        require(chats.turns(chats.last()).equals(general ? "D" : "A"), "Active chat");
        require(chats.turns(chats.previous()).equals(general ? "A" : "D"), "Other chat");
        require(chats.selected() == (general ? 4 : 1), "Active model");
        require(chats.options(1).mode == Engine.Mode.QUICK_JOINT, "Saved attention mode");
        require(chats.options(0).window == 32768 && chats.options(2).limit == 2048, "Old shared settings");
        ChatStore.Options saved = chats.options(4);
        require(saved.cpu && saved.window == 8192 && saved.limit == 512, "Old model settings");
        long changed = chats.last();
        chats.save(changed, 2, "F");
        require(open(db).turns(changed).equals("F") && open(db).entries().size() == 5, "Idempotent migration");
        long b = 0;
        for (long id : ids) if (chats.turns(id).equals("B")) b = id;
        chats.remove(b);
        require(db.values.get("history").equals("[10A,20C]"), "Delete only the matching duplicate");
        require(db.values.get("qa_history").equals("[10D,30E]"), "Leave the other list alone");
        chats.remove(changed);
        require(chats.last() == 0 && chats.entries().size() == 3, "Delete selected chat");
        require(db.values.get(general ? "qa_history" : "history").equals(general ? "[30E]" : "[20C]"),
                "Delete original even after appending turns");
        require(db.values.get(general ? "qa_last" : "last").equals(0L), "Reset old selection");
        long fresh = chats.save(0, 0, "G");
        chats.remove(fresh);
        long next = open(db).save(0, 0, "H");
        require(next > fresh && !ids.contains(next), "Do not reuse deleted IDs");
    }

    private static void options() throws Exception {
        Memory db = new Memory();
        ChatStore chats = open(db);
        require(chats.entries().isEmpty() && chats.last() == 0, "New installation");
        for (int id = 0; id < ModelStore.COUNT; id++) {
            final int model = id;
            ChatStore.Options option = chats.options(id);
            int expected = id == ModelStore.HORIZON || id >= 8 ? 4096 : id < 3 ? 65536 : 16384;
            require(option.window == expected && option.limit == 1024, "Default window");
            require(option.mode == (id == 1 ? Engine.Mode.QUICK : Engine.Mode.FULL), "Default mode");
            require(option.cpu==(id==ModelStore.FLASH) && !option.thinking && option.budget == 2048, "Default switches");
            String expectedEffort = model == ModelStore.HORIZON ? "high" : "on";
            require(option.effort.equals(expectedEffort) && option.nativeEffort().equals("off"), "Default effort");
            for (Engine.Mode mode : Engine.Mode.values()) {
                require(ChatStore.mode(mode.sparse, mode.joint) == mode, "Checkbox combinations");
                if (model >= 7 && mode != Engine.Mode.FULL) {
                    reject(() -> new ChatStore.Options(model, 4096, 512, mode, false, false, 2048, "on"));
                    reject(() -> new ChatStore.Options(model, 4096, 512, mode, true, false, 2048, "on"));
                    continue;
                }
                ChatStore.Options chosen = new ChatStore.Options(id, 4096, 512, mode, id==ModelStore.FLASH,
                        Engine.supportsThinking(id), 2048, expectedEffort);
                chats.saveOptions(chosen, new ChatStore.Options[0]);
                ChatStore.Options restored = chats.options(id);
                require(restored.nativeEffort().equals(Engine.supportsThinking(id) ? expectedEffort : "off"),
                        "Thought control mode");
                require(restored.mode == mode && restored.thinking == Engine.supportsThinking(id), "Mode round trip");
                if (id==ModelStore.FLASH) {
                    require(restored.cpu && !restored.thinking,"Flash CPU setting");
                    reject(() -> new ChatStore.Options(model,4096,512,mode,false,false,2048,expectedEffort));
                } else if (mode != Engine.Mode.FULL || !ChatStore.supportsCpu(id))
                    reject(() -> new ChatStore.Options(model, 4096, 512, mode, true, false, 2048, expectedEffort));
            }
            if (ChatStore.supportsCpu(id))
                new ChatStore.Options(model, 4096, 512, Engine.Mode.FULL, true, false, 2048, expectedEffort);
            if (!Engine.supportsThinking(id))
                reject(() -> new ChatStore.Options(model, 4096, 512, Engine.Mode.FULL, false, true, 2048, expectedEffort));
            reject(() -> new ChatStore.Options(model, 4096, 512, Engine.Mode.FULL, false, false, 512, expectedEffort));
            reject(() -> new ChatStore.Options(model, 4096, 4096, Engine.Mode.FULL, false, false, 2048, expectedEffort));
            reject(() -> new ChatStore.Options(model, 4096, 2048, Engine.Mode.FULL, false, true, 2048, expectedEffort));
            reject(() -> new ChatStore.Options(model, 8192, 4096, Engine.Mode.FULL, false, true, 4096, expectedEffort));
        }
        for (String level : new String[]{"low", "medium", "high"}) {
            int k = ModelStore.HORIZON;
            ChatStore.Options chosen = new ChatStore.Options(k, 4096, 1024, Engine.Mode.QUICK_JOINT,
                    false, true, 2048, level);
            chats.saveOptions(chosen, new ChatStore.Options[0]);
            require(chats.options(k).nativeEffort().equals(level), "Separate K2 effort");
            chats.saveOptions(new ChatStore.Options(k, 4096, 1024, Engine.Mode.FULL,
                    false, false, 2048, level), new ChatStore.Options[0]);
            require(chats.options(k).nativeEffort().equals("off") && chats.options(k).effort.equals(level),
                    "Retain inactive K2 effort");
        }
        reject(() -> new ChatStore.Options(6, 4096, 1024, Engine.Mode.FULL, false, true, 2048, "on"));
        reject(() -> new ChatStore.Options(3, 4096, 1024, Engine.Mode.FULL, false, true, 2048, "low"));
        db.values.put("unified_model_5_window", "malformed");
        require(chats.options(5).window == 16384, "Restore invalid window");
        require(chats.options(1).window == 4096, "Independent preferences");
        for (int budget : new int[]{2048, 4096, 8192}) {
            ChatStore.Options item = new ChatStore.Options(3, 16384, 512, Engine.Mode.FULL, false, true, budget, "on");
            chats.saveOptions(item, new ChatStore.Options[0]);
            require(chats.options(3).thinking && chats.options(3).budget == budget && chats.options(3).limit == 512,
                    "Thinking and answer limits are independent");
        }
        for (int old : new int[]{-1, 0, 256, 512, 1024, 3072, 8193, Integer.MAX_VALUE}) {
            require(!ChatStore.validBudget(old), "Reject old or invalid budgets");
            db.values.put("unified_model_3_budget", old);
            require(chats.options(3).thinking && chats.options(3).budget == 2048, "Normalize old thinking budget");
        }
        db.values.put("unified_model_3_window", 4096);
        db.values.put("unified_model_3_limit", 2048);
        ChatStore.Options shortWindow = chats.options(3);
        require(!shortWindow.thinking && shortWindow.limit == 2048 && shortWindow.window == 4096 &&
                shortWindow.budget == 2048, "Keep the window and answer length on incompatible upgrades");
        chats.saveOptions(new ChatStore.Options(3, 4096, 2048, Engine.Mode.FULL,
                false, false, 8192, "on"), new ChatStore.Options[0]);
        require(!chats.options(3).thinking && chats.options(3).budget == 8192,
                "A disabled budget is saved but reserves no space");
        Memory legacy = new Memory();
        legacy.values.put("qa_model", 4);
        legacy.values.put("qa_window", 8192);
        legacy.values.put("qa_cpu", true);
        ChatStore old = open(legacy);
        require(old.options(4).window == 8192 && old.options(4).cpu, "Legacy global settings");
        require(!old.options(3).cpu && old.options(3).window == 16384, "Do not spread global settings");
        require(!old.options(7).cpu && old.options(7).window == 16384, "9B variants keep separate preferences");
        legacy.values.put("unified_model_7_mode", "QUICK_JOINT");
        legacy.values.put("unified_model_7_cpu", true);
        require(old.options(7).mode == Engine.Mode.FULL && !old.options(7).cpu, "Reject stale unsupported options");
        require(!ChatStore.supportsCpu(7), "No compatibility mode for the fixed plan");
        long existing = old.save(0, 4, "old model");
        long added = old.save(0, 7, "new model");
        ChatStore restored = open(legacy);
        require(restored.modelFor(existing) == 4 && restored.modelFor(added) == 7 &&
                restored.turns(existing).equals("old model"), "Both 9B variants retain their own conversations");
    }

    private static void sameOptions(ChatStore.Options expected, ChatStore.Options actual, boolean debug) {
        require(actual.debug == debug && actual.model == expected.model && actual.window == expected.window &&
                actual.limit == expected.limit && actual.mode == expected.mode && actual.cpu == expected.cpu &&
                actual.thinking == expected.thinking && actual.budget == expected.budget &&
                actual.effort.equals(expected.effort), "Per-model settings or profile changed");
    }

    private static void debugProfiles() throws Exception {
        require(Arrays.equals(ChatStore.answers(false), new int[]{512,1024,2048,4096}), "Normal answer choices");
        require(Arrays.equals(ChatStore.budgets(false), new int[]{2048,4096,8192}), "Normal thinking choices");
        require(Arrays.equals(ChatStore.answers(true), new int[]{512,1024,2048,4096,8192,16384,32768}), "Extended answers");
        require(Arrays.equals(ChatStore.budgets(true), new int[]{2048,4096,8192,16384,32768}), "Extended thinking");
        for (boolean debug : new boolean[]{false,true}) {
            ChatStore.answers(debug)[0] = 256;
            ChatStore.budgets(debug)[0] = 0;
            require(ChatStore.answers(debug)[0] == 512 && ChatStore.budgets(debug)[0] == 2048, "Independent choices");
            for (int invalid : new int[]{Integer.MIN_VALUE,-1,0,256,1025,4095,8193,32769,65536,Integer.MAX_VALUE}) {
                require(!ChatStore.validBudget(invalid,debug) && !ChatStore.validLimit(invalid,debug), "Invalid tier");
                reject(() -> ChatStore.totalOutput(invalid,0,debug));
                if (invalid != 0) reject(() -> ChatStore.totalOutput(512,invalid,debug));
            }
        }
        Memory db = new Memory();
        ChatStore store = open(db);
        ChatStore.Options[] empty = new ChatStore.Options[0];
        for (int i = 0; i < ModelStore.COUNT; i++) {
            final int id = i;
            ChatStore.Options original = store.options(id);
            sameOptions(original, store.options(id, true), true);
            boolean supports = Engine.supportsThinking(id);
            boolean flash = id == ModelStore.FLASH;
            String effort = id == ModelStore.HORIZON ? "low" : "on";
            ChatStore.Options normal = new ChatStore.Options(id,4096,512,Engine.Mode.FULL,
                    flash || ChatStore.supportsCpu(id),supports,2048,effort);
            store.saveOptions(normal, empty);
            Map<String,Object> before = new HashMap<>(db.values);
            sameOptions(normal, store.options(id,true), true);
            require(before.equals(db.values), "Entering debug cannot write any settings");
            ChatStore.Options extended = new ChatStore.Options(id,65536,16384,Engine.Mode.FULL,flash,supports,
                    32768,effort,true);
            store.saveOptions(extended, empty);
            require(db.values.entrySet().containsAll(before.entrySet()), "No normal settings overwritten");
            sameOptions(extended, open(db).options(id,true), true);
            sameOptions(normal, open(db).options(id), false);
            store.saveOptions(original, empty);
            sameOptions(extended, store.options(id,true), true);
            sameOptions(original, store.options(id,false), false);
            before = new HashMap<>(db.values);
            reject(() -> store.saveOptions(extended,new ChatStore.Options[]{normal}));
            reject(() -> store.saveOptions(normal,new ChatStore.Options[]{extended}));
            require(before.equals(db.values), "Reject mixed saves atomically");
            reject(() -> new ChatStore.Options(id,65536,32768,Engine.Mode.FULL,flash,true,32768,effort,true));
            reject(() -> new ChatStore.Options(id,65536,16384,Engine.Mode.FULL,flash,true,32768,effort,false));
            if (!supports) reject(() -> new ChatStore.Options(id,65536,512,Engine.Mode.FULL,flash,true,2048,effort,true));
            ChatStore.Options off = new ChatStore.Options(id,65536,32768,Engine.Mode.FULL,flash,false,32768,effort,true);
            store.saveOptions(off,empty);
            sameOptions(off, open(db).options(id,true), true);
            require("off".equals(off.nativeEffort()), "Inactive budget uses no space");
        }
        db.values.put("unified_model_4_window",65536);
        db.values.put("unified_model_4_limit",8192);
        db.values.put("unified_model_4_budget",16384);
        ChatStore.Options restored = store.options(4);
        require(restored.window == 16384 && restored.limit == 1024 && restored.budget == 2048,
                "Do not accept debug tiers in normal preferences");
        db.values.put("unified_debug_model_8_window","bad");
        db.values.put("unified_debug_model_8_thinking",true);
        ChatStore.Options invalid = store.options(8,true);
        require(invalid.window == 4096 && invalid.limit == 1024 && !invalid.thinking, "Safe debug recovery");
    }

    private static void failureCases() throws Exception {
        Memory db = new Memory();
        db.values.put("history", "[8A]");
        db.values.put("qa_history", "invalid");
        reject(() -> open(db));
        require(db.values.size() == 2, "Never publish a partial migration");
        db.values.put("qa_history", "[]");
        db.writable = false;
        reject(() -> open(db));
        db.writable = true;
        ChatStore store = open(db);
        long id = store.entries().get(0);
        db.values.put("history", "[8Z]");
        reject(() -> store.remove(id));
        require(store.entries().size() == 1 && db.values.get("history").equals("[8Z]"),
                "Refuse ambiguous rollback deletion");
    }

    public static void main(String[] args) throws Exception {
        migration(true);
        migration(false);
        options();
        debugProfiles();
        failureCases();
        System.out.println("Passed chat migration, deletion, per-model settings and budget checks.");
    }
}
