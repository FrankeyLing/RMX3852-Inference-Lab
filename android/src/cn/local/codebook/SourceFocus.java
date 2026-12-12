package cn.local.codebook;

import java.util.*;
import java.util.regex.*;

/** Explicit selection only. All displayed line numbers are one-based. */
public final class SourceFocus {
    private SourceFocus() {}
    private static final int BUDGET = 4000;
    private static final Pattern RANGE = Pattern.compile(
        "(?i)(?<![a-z0-9_])((?:第|行号|lines?\\b|L(?=\\d))\\s*[:：]?\\s*)?(\\d{1,9})(?!\\d)" +
        "(?:\\s*行?\\s*(?:[-–—~～至到]|\\.\\.|to)\\s*(?:第|L)?\\s*(\\d{1,9})(?!\\d))?(\\s*行)?");
    private static final Pattern WORD = Pattern.compile("[A-Za-z_$][A-Za-z0-9_$]*|[\\u3400-\\u9fff]+");
    private static final Pattern PART = Pattern.compile("[A-Z]+(?=[A-Z][a-z]|[^a-zA-Z]|$)|[A-Z]?[a-z]+|[A-Z]+");
    private static final Pattern DEF = Pattern.compile(
        "(?:^|\\s)(?:class|struct|interface|enum|def|fn|func|function|type|var|let|const|val|fun|sub|module|define)\\s*\\*?\\s*$");
    private static final Set<String> STOP = new HashSet<>(Arrays.asList((
        "the a an these those this that is are it in for with and or of as to from by how why what where " +
        "show explain find please check my does do can which code use used call calls method function class variable " +
        "return void public private static true false if else while def int string var let const import file line lines " +
        "java python javascript cpp typescript args error result output value input get set " +
        "解释 说明 如何 怎么 什么 哪个 这个 这段 代码 函数 方法 变量 调用 定义 参数 文件 位置 逻辑 分析 检查 作用 问题 " +
        "帮我 请问 是否 实现 为什么 返回 内容 找到 查找 哪里 这里 可能 处理 相关 原因 输出 结果 错误").split(" ")));

    private static String lower(String s) { return s.toLowerCase(Locale.ROOT); }
    private static IllegalArgumentException missing() {
        return new IllegalArgumentException("没有找到可靠匹配。请在问题中写出函数名、变量名或行号范围。");
    }
    private static int cost(String[] lines, int n) {
        int length = lines[n].length() + Integer.toString(n + 1).length() + 4;
        if (length > BUDGET) throw new IllegalArgumentException("第 " + (n + 1) + " 行过长，请先将这一行拆成多行。");
        return length;
    }
    private static String render(String[] lines, BitSet selected) {
        StringBuilder out = new StringBuilder();
        for (int n = selected.nextSetBit(0); n >= 0; n = selected.nextSetBit(n + 1)) {
            if (out.length() > 0) out.append('\n');
            out.append(n + 1).append(" | ").append(lines[n]);
        }
        if (out.length() == 0) throw missing();
        return out.toString();
    }
    private static final class Hit {
        final int line;
        int score;
        Hit(int n) { line = n; }
    }

    public static String select(String source, String question) {
        if (source == null || source.isEmpty() || question == null || question.trim().isEmpty()) throw missing();
        String[] lines = source.split("\\r\\n|\\r|\\n", -1);
        int size = lines.length - (lines[lines.length-1].isEmpty() ? 1 : 0);
        BitSet selected = new BitSet(size);
        int left = BUDGET;
        Matcher range = RANGE.matcher(question);
        while (range.find()) {
            if (range.group(1) == null && range.group(4) == null &&
                    !(range.group(3) != null && question.trim().equals(range.group().trim()))) continue;
            if (range.group(1) != null && range.group(1).trim().equals("第") &&
                range.group(4) == null && !range.group().contains("行")) continue;
            int first = Integer.parseInt(range.group(2));
            int last = range.group(3) == null ? first : Integer.parseInt(range.group(3));
            if (first < 1 || last < first || last > size)
                throw new IllegalArgumentException("行号范围无效。文件共有 " + size + " 行。");
            for (int n = first - 1; n < last; n++) if (!selected.get(n)) {
                if ((left -= cost(lines, n)) < 0) throw new IllegalArgumentException("选中的内容超过 4000 个字符，请缩小行号范围。");
                selected.set(n);
            }
        }
        if (!selected.isEmpty()) return render(lines, selected);

        Map<String,String> keys = new LinkedHashMap<>();
        Matcher q = WORD.matcher(question);
        while (q.find() && keys.size() < 64) {
            String word = q.group();
            if (word.charAt(0) >= 0x3400) {
                for (int j=0; j+1<word.length() && keys.size()<64; j++) {
                    String pair = word.substring(j,j+2);
                    if (!STOP.contains(pair)) keys.put(pair,pair);
                }
            } else if ((!STOP.contains(lower(word)) || question.trim().equals(word) ||
                (q.start()>0 && question.charAt(q.start()-1)=='\u0060')) && !word.equals("_") && !word.equals("$")) {
                keys.put(lower(word),word);
            }
        }
        if (keys.isEmpty()) throw missing();
        Map<String,Hit> best = new LinkedHashMap<>();
        Map<String,Integer> peak = new HashMap<>();
        List<Hit> hits = new ArrayList<>();
        Matcher words = WORD.matcher(""), parts = PART.matcher("");
        Map<String,Integer> scores = new HashMap<>();
        for (int n=0; n<size; n++) {
            String line = lines[n];
            words.reset(line);
            scores.clear();
            while (words.find()) {
                String word = words.group();
                if (word.charAt(0) >= 0x3400) {
                    for (int j=0; j+1<word.length(); j++) {
                        String pair = word.substring(j,j+2);
                        if (keys.containsKey(pair)) scores.put(pair, 8);
                    }
                    continue;
                }
                String key = lower(word);
                String term = keys.get(key);
                if (term != null) {
                    String before = line.substring(Math.max(0, words.start()-72),words.start());
                    String after = line.substring(words.end(),Math.min(line.length(),words.end()+160)).trim();
                    boolean call = after.startsWith("(");
                    boolean def = DEF.matcher(before).find() || after.startsWith(":=") ||
                        (after.startsWith("=") && !after.startsWith("==")) ||
                        (call && (after.contains("){") || after.contains(") {") || after.contains("):")));
                    int score = (word.equals(term) ? 60 : 40) + (def ? 45 : call ? 16 : 0);
                    scores.put(key, Math.max(score, scores.getOrDefault(key,0)));
                } else if (word.length() >= 4) {
                    parts.reset(word);
                    while (parts.find()) {
                        String part = lower(parts.group());
                        if (part.length() >= 3 && keys.containsKey(part)) scores.putIfAbsent(part,12);
                    }
                }
            }
            if (scores.isEmpty()) continue;
            Hit hit = new Hit(n);
            for (int value : scores.values()) hit.score += value;
            hits.add(hit);
            for (String key : scores.keySet()) {
                int rank = scores.get(key);
                if (rank > peak.getOrDefault(key,0)) {
                    best.put(key,hit);
                    peak.put(key,rank);
                }
            }
        }
        if (hits.isEmpty()) throw missing();
        for (Hit h : best.values()) h.score += 5000;
        hits.sort((a,b) -> Integer.compare(b.score,a.score));
        List<Integer> anchors = new ArrayList<>();
        for (Hit h : hits) {
            int n = h.line;
            if (anchors.size() >= 12 || (h.score < 5000 && left < BUDGET / 2)) break;
            int near = selected.nextSetBit(Math.max(0,n-3));
            if (h.score < 5000 && near >= 0 && near <= n+3) continue;
            int len = cost(lines,n);
            if (len > left) continue;
            selected.set(n);
            anchors.add(n);
            left -= len;
        }
        for (int distance=1; distance<=30 && left>0; distance++) {
            for (int center : anchors) for (int n : new int[] {center+distance, center-distance}) {
                if (n < 0 || n >= size || selected.get(n) || lines[n].length() > left) continue;
                int len = lines[n].length()+Integer.toString(n+1).length()+4;
                if (len <= left) {
                    selected.set(n);
                    left -= len;
                }
            }
        }
        return render(lines,selected);
    }
}
