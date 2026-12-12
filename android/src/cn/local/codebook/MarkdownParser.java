package cn.local.codebook;

import java.util.ArrayList;
import java.util.List;

/** Bounded, offline Markdown subset. The unformatted tail always remains available. */
final class MarkdownParser {
    private MarkdownParser() {}

    static final int MAX_CHARS = 49152, MAX_BLOCKS = 96, MAX_CELLS = 120;
    private static final int MAX_COLUMNS = 12, MAX_INLINE = 8192, MAX_SPANS = 128;

    enum Kind { TEXT, HEADING, ITEM, QUOTE, RULE, CODE, TABLE, PLAIN }
    enum Style { BOLD, ITALIC, CODE, STRIKE }

    static final class Block {
        final Kind kind;
        final String text, label;
        final int level;
        final List<String[]> rows = new ArrayList<>();
        int[] alignment;

        Block(Kind kind, String text) { this(kind, text, "", 0); }
        Block(Kind kind, String text, String label, int level) {
            this.kind = kind;
            this.text = text;
            this.label = label;
            this.level = level;
        }
    }

    static final class Span {
        final int start, end;
        final Style style;
        Span(int start, int end, Style style) {
            this.start = start;
            this.end = end;
            this.style = style;
        }
    }

    static final class Inline {
        final StringBuilder text = new StringBuilder();
        final List<Span> spans = new ArrayList<>();
        void mark(int start, Style style) {
            if (start < text.length() && spans.size() < MAX_SPANS) {
                spans.add(new Span(start, text.length(), style));
            }
        }
    }

    private static int run(String s, int start, int end, char c) {
        int i = start;
        while (i < end && s.charAt(i) == c) i++;
        return i - start;
    }

    private static boolean rule(String s) {
        if (s.length() < 3 || "-_*".indexOf(s.charAt(0)) < 0) return false;
        int count = 0;
        for (int i = 0; i < s.length(); i++) {
            if (s.charAt(i) == s.charAt(0)) count++;
            else if (!Character.isWhitespace(s.charAt(i))) return false;
        }
        return count >= 3;
    }

    private static int listPrefix(String s) {
        int i = 0;
        if ("-+*".indexOf(s.charAt(0)) < 0) {
            while (i < s.length() && i < 9 && s.charAt(i) >= '0' && s.charAt(i) <= '9') i++;
            if (i == 0 || i == s.length() || ".)".indexOf(s.charAt(i)) < 0) return 0;
        }
        return i + 1 < s.length() && Character.isWhitespace(s.charAt(i + 1)) ? i + 1 : 0;
    }

    // Keep escaped pipes and code literals inside the current cell.
    private static String[] cells(String line) {
        String s = line.trim();
        if (s.indexOf('|') < 0) return null;
        List<String> result = new ArrayList<>();
        int start = s.startsWith("|") ? 1 : 0, ticks = 0;
        for (int i = start; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\\' && ticks == 0) { i++; continue; }
            if (c == '`') {
                int size = run(s, i, s.length(), c);
                if (ticks == 0) ticks = size;
                else if (ticks == size) ticks = 0;
                i += size - 1;
            } else if (c == '|' && ticks == 0) {
                if (result.size() >= MAX_COLUMNS) return null;
                result.add(s.substring(start, i).trim());
                start = i + 1;
            }
        }
        if (start < s.length()) result.add(s.substring(start).trim());
        return result.size() >= 2 && result.size() <= MAX_COLUMNS ? result.toArray(new String[0]) : null;
    }

    private static Block table(String[] lines, int i) {
        if (i + 1 >= lines.length || lines[i + 1].indexOf('-') < 0) return null;
        String[] head = cells(lines[i]), separators = cells(lines[i + 1]);
        if (head == null || separators == null || separators.length != head.length) return null;
        Block b = new Block(Kind.TABLE, "");
        b.alignment = new int[head.length];
        for (int j = 0; j < head.length; j++) {
            String s = separators[j];
            boolean left = s.startsWith(":"), right = s.endsWith(":");
            int start = left ? 1 : 0, end = s.length() - (right ? 1 : 0);
            if (end - start < 3 || run(s, start, end, '-') != end - start) return null;
            b.alignment[j] = right ? (left ? 1 : 2) : 0;
        }
        b.rows.add(head);
        return b;
    }

    private static void flush(List<Block> blocks, StringBuilder paragraph) {
        if (paragraph.length() != 0) {
            blocks.add(new Block(Kind.TEXT, paragraph.toString()));
            paragraph.setLength(0);
        }
    }

    static int[] pageOffsets(String raw) {
        int[] offsets = new int[raw.length() / 2048 + 2];
        int i = 1, start = 0;
        while (start < raw.length()) {
            int end = start + Math.min(raw.length() - start, 4096);
            if (end < raw.length()) {
                int split = end;
                while (split > start + 2048 && raw.charAt(split - 1) != '\n') split--;
                if (split > start + 2048) end = split;
                else if (Character.isHighSurrogate(raw.charAt(end - 1)) || raw.charAt(end - 1) == '\r') end--;
            }
            offsets[i++] = end;
            start = end;
        }
        return java.util.Arrays.copyOf(offsets, i);
    }

    private static Block longText(String source) {
        if (source.startsWith("```") || source.startsWith("~~~")) {
            int first = source.indexOf('\n');
            if (first >= 3 && first <= 48) {
                int width = run(source, 0, first, source.charAt(0));
                String marker = source.substring(0, width);
                int close = source.indexOf("\n" + marker, first);
                if (close < 0 || (source.length() - close <= width + 4 &&
                        source.substring(close + 1).trim().equals(marker))) {
                    return new Block(Kind.CODE, source.substring(first + 1, close < 0 ? source.length() : close + 1),
                            source.substring(width, first).trim(), 0);
                }
            }
        }
        return new Block(Kind.PLAIN, source);
    }

    static List<Block> parse(String source) {
        List<Block> blocks = new ArrayList<>();
        if (source == null || source.isEmpty()) return blocks;
        if (source.length() > MAX_CHARS) {
            blocks.add(longText(source));
            return blocks;
        }
        String[] lines = source.split("\n", -1);
        StringBuilder paragraph = new StringBuilder();
        int cellsLeft = MAX_CELLS, offset = 0;
        for (int i = 0; i < lines.length;) {
            String line = lines[i], s = line.trim();
            if (blocks.size() >= MAX_BLOCKS - 2) {
                flush(blocks, paragraph);
                blocks.add(new Block(Kind.PLAIN, source.substring(offset)));
                return blocks;
            }
            int first = i++;
            if (s.isEmpty()) {
                flush(blocks, paragraph);
            } else if (s.startsWith("```") || s.startsWith("~~~")) {
                flush(blocks, paragraph);
                char marker = s.charAt(0);
                int width = run(s, 0, s.length(), marker);
                String info = s.substring(width).trim();
                int end = 0;
                while (end < info.length() && end < 40 && !Character.isWhitespace(info.charAt(end))) end++;
                StringBuilder code = new StringBuilder();
                while (i < lines.length) {
                    String raw = lines[i++], stripped = raw.trim();
                    if (stripped.length() >= width && run(stripped, 0, stripped.length(), marker) == stripped.length()) break;
                    code.append(raw);
                    if (i < lines.length) code.append('\n');
                }
                blocks.add(new Block(Kind.CODE, code.toString(), info.substring(0, end), 0));
            } else if (rule(s)) {
                flush(blocks, paragraph);
                blocks.add(new Block(Kind.RULE, ""));
            } else if (s.charAt(0) == '>') {
                flush(blocks, paragraph);
                StringBuilder quote = new StringBuilder(s.substring(1).trim());
                while (i < lines.length && lines[i].trim().startsWith(">")) {
                    quote.append('\n').append(lines[i++].trim().substring(1).trim());
                }
                blocks.add(new Block(Kind.QUOTE, quote.toString()));
            } else {
                int heading = run(s, 0, s.length(), '#'), marker = listPrefix(s);
                Block table;
                if (heading > 0 && heading <= 6 && heading < s.length() && Character.isWhitespace(s.charAt(heading))) {
                    flush(blocks, paragraph);
                    String title = s.substring(heading).trim();
                    int end = title.length();
                    while (end > 0 && title.charAt(end - 1) == '#') end--;
                    if (end > 0 && end < title.length() && Character.isWhitespace(title.charAt(end - 1))) {
                        title = title.substring(0, end).trim();
                    }
                    blocks.add(new Block(Kind.HEADING, title, "", heading));
                } else if (marker > 0) {
                    flush(blocks, paragraph);
                    String label = marker == 1 ? "•" : s.substring(0, marker);
                    String item = s.substring(marker).trim();
                    if (item.startsWith("[ ] ") || item.startsWith("[x] ") || item.startsWith("[X] ")) {
                        label = item.charAt(1) == ' ' ? "☐" : "☑";
                        item = item.substring(4);
                    }
                    int indent = Math.min(4, line.indexOf(s.charAt(0)) / 2);
                    blocks.add(new Block(Kind.ITEM, item, label, indent));
                } else if (s.indexOf('|') >= 0 && (table = table(lines, first)) != null) {
                    flush(blocks, paragraph);
                    int columns = table.alignment.length;
                    if (cellsLeft < columns) {
                        blocks.add(new Block(Kind.PLAIN, source.substring(offset)));
                        return blocks;
                    }
                    i++;
                    cellsLeft -= columns;
                    while (i < lines.length && cellsLeft >= columns) {
                        String[] row = cells(lines[i]);
                        if (row == null || row.length != columns) break;
                        table.rows.add(row);
                        cellsLeft -= columns;
                        i++;
                    }
                    blocks.add(table);
                } else {
                    if (paragraph.length() != 0) paragraph.append('\n');
                    paragraph.append(s);
                }
            }
            for (int j = first; j < i; j++) offset += lines[j].length() + 1;
        }
        flush(blocks, paragraph);
        return blocks;
    }

    static Inline inline(String s) {
        Inline result = new Inline();
        if (s.length() > MAX_INLINE) result.text.append(s);
        else inline(s, 0, s.length(), 0, result);
        return result;
    }

    // No regular-expression backtracking. Bound every delimiter search and nesting depth.
    private static int closing(String s, int i, int end, char marker, int width) {
        end = Math.min(end, i + 1024);
        for (int j = i; j < end; j++) {
            char c = s.charAt(j);
            if (c == '\\' && marker != '`') { j++; continue; }
            if (c != marker) continue;
            int count = run(s, j, end, marker);
            if (count == width && j > i && (marker == '`' || !Character.isWhitespace(s.charAt(j - 1)))) return j;
            j += count - 1;
        }
        return -1;
    }

    private static void inline(String s, int start, int end, int depth, Inline out) {
        for (int i = start; i < end;) {
            if (depth > 4 || out.spans.size() >= MAX_SPANS - 2) {
                out.text.append(s, i, end);
                return;
            }
            char c = s.charAt(i);
            if (c == '\\' && i + 1 < end && "\\`*_~[]|!#>".indexOf(s.charAt(i + 1)) >= 0) {
                out.text.append(s.charAt(i + 1));
                i += 2;
                continue;
            }
            if (c == '[' || (c == '!' && i + 1 < end && s.charAt(i + 1) == '[')) {
                int label = i + (c == '!' ? 2 : 1), limit = Math.min(end, i + 1024), j = label;
                while (j + 1 < limit && !(s.charAt(j) == ']' && s.charAt(j + 1) == '(')) j++;
                if (j + 1 < limit) {
                    int p = j + 2, balance = 1;
                    while (p < limit && balance != 0) {
                        char x = s.charAt(p++);
                        if (x == '(') balance++;
                        if (x == ')') balance--;
                    }
                    if (balance == 0) {
                        // Only passive text is emitted. No address is opened or fetched.
                        if (label != j) inline(s, label, j, depth + 1, out);
                        else out.text.append(s, j + 2, p - 1);
                        i = p;
                        continue;
                    }
                }
            }
            if (c != '`' && c != '*' && c != '_' && c != '~') {
                out.text.append(c);
                i++;
                continue;
            }
            int width = run(s, i, end, c), content = i + width;
            boolean eligible = content < end && (c == '`' ||
                    ((c == '~' ? width == 2 : width <= 3) && !Character.isWhitespace(s.charAt(content)) &&
                    !(c == '_' && i > start && Character.isLetterOrDigit(s.charAt(i - 1)))));
            int close = eligible ? closing(s, content, end, c, width) : -1;
            if (close < 0) {
                out.text.append(s, i, content);
                i = content;
                continue;
            }
            int from = out.text.length();
            if (c == '`') {
                out.text.append(s, content, close);
                out.mark(from, Style.CODE);
            } else {
                inline(s, content, close, depth + 1, out);
                if (c == '~') out.mark(from, Style.STRIKE);
                else {
                    if (width >= 2) out.mark(from, Style.BOLD);
                    if (width != 2) out.mark(from, Style.ITALIC);
                }
            }
            i = close + width;
        }
    }
}
