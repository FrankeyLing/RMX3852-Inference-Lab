package cn.local.codebook;

import java.util.Arrays;
import java.util.List;
import static cn.local.codebook.MarkdownParser.*;

/** Runs with javac alone. No Android classes or device are required. */
public final class MarkdownTest {
    private static void check(boolean ok, String description) {
        if (!ok) throw new AssertionError(description);
    }

    private static String repeat(char c, int length) {
        char[] s = new char[length];
        Arrays.fill(s, c);
        return new String(s);
    }

    private static void blocks() {
        List<Block> b = parse("## 数据结构 ##\n正文\n第二行\n\n- 项目\n  + 子项\n3. 结果\n* [x] 通过\n" +
                "> 引用\n> 第二句\n---\n### 结论\n#tag\n");
        check(b.size() == 10, "block boundaries");
        check(b.get(0).kind == Kind.HEADING && b.get(0).level == 2 && b.get(0).text.equals("数据结构"), "heading");
        check(b.get(1).text.equals("正文\n第二行"), "paragraph");
        check(b.get(2).kind == Kind.ITEM && b.get(3).level == 1, "nested list");
        check(b.get(4).label.equals("3.") && b.get(5).text.equals("通过"), "numbering and tasks");
        check(b.get(6).kind == Kind.QUOTE && b.get(6).text.equals("引用\n第二句"), "quote");
        check(b.get(7).kind == Kind.RULE && b.get(9).kind == Kind.TEXT, "rule and plain hash");
        check(parse("  \n\n").isEmpty() && parse(null).isEmpty(), "empty input");
    }

    private static void code() {
        String raw = "  if ready:\r\n\treturn '```'\r\n\r\n";
        List<Block> blocks = parse("前文\n```python title\r\n" + raw + "```\r\n后文");
        check(blocks.size() == 3 && blocks.get(1).kind == Kind.CODE, "fence boundaries");
        check(blocks.get(1).label.equals("python") && blocks.get(1).text.equals(raw), "exact copy and language");
        check(parse("~~~~js\n~~~\nconst x = 1;\n~~~~").get(0).text.equals("~~~\nconst x = 1;\n"), "long fence");
        check(parse("```\n  *x*").get(0).text.equals("  *x*"), "unfinished fence");
        check(parse("```\n```").get(0).text.isEmpty(), "empty fence");
    }

    private static void styles() {
        Inline rich = inline("**粗体** *斜体* `a*b` ~~删除~~ ***强调*** [手册](https://example.org/a_(b))");
        check(rich.text.toString().equals("粗体 斜体 a*b 删除 强调 手册"), "passive link and inline literals");
        check(rich.spans.size() == 6, "style count");
        for (Span span : rich.spans) {
            check(span.start >= 0 && span.end > span.start && span.end <= rich.text.length(), "span boundaries");
        }
        check(rich.spans.get(0).style == Style.BOLD && rich.spans.get(1).style == Style.ITALIC &&
                rich.spans.get(2).style == Style.CODE && rich.spans.get(3).style == Style.STRIKE, "span types");
        check(inline("**粗体 *内嵌* 结尾**").spans.size() == 2, "nested emphasis");
        check(inline("src_key_name \\*字面\\* *未结束").text.toString().equals("src_key_name *字面* *未结束"), "escapes");
        check(inline("![图示](file:///private) <em>文本</em>").text.toString().equals("图示 <em>文本</em>"), "no active content");
        check(inline("``x`y``").text.toString().equals("x`y"), "embedded backtick");
    }

    private static void tables() {
        List<Block> blocks = parse("前文\n| 项 | 表达式 | 值 |\n| :--- | :---: | ---: |\n| a\\|b | `x|y` | 9 |\n后文");
        check(blocks.size() == 3, "table boundaries");
        Block grid = blocks.get(1);
        check(grid.kind == Kind.TABLE && grid.rows.size() == 2, "table rows");
        check(Arrays.equals(grid.alignment, new int[]{0, 1, 2}), "alignment");
        String[] row = grid.rows.get(1);
        check(row.length == 3 && inline(row[0]).text.toString().equals("a|b") &&
                inline(row[1]).text.toString().equals("x|y"), "literal pipes");
        check(parse("a | b\n--- | ---\nx | y").get(0).rows.size() == 2, "open table");
        check(parse("a | b\n--- | ?").get(0).kind == Kind.TEXT, "invalid separator");
    }

    private static void limits() {
        StringBuilder many = new StringBuilder();
        for (int i = 0; i < 2000; i++) many.append("- ").append(i).append('\n');
        List<Block> items = parse(many.toString());
        check(items.size() <= MAX_BLOCKS && items.get(items.size() - 1).text.endsWith("- 1999\n"), "bounded blocks");
        StringBuilder grid = new StringBuilder("a | b\n--- | ---\n");
        for (int i = 0; i < 400; i++) grid.append("x | y\n");
        List<Block> rows = parse(grid.toString());
        check(rows.get(0).rows.size() * 2 <= MAX_CELLS && rows.size() > 1, "bounded table cells");
        String longText = repeat('x', 4095) + "🌈" + repeat('[', 54000);
        check(parse(longText).get(0).kind == Kind.PLAIN, "long plain text");
        check(parse("```java\n" + longText + "\n```").get(0).text.equals(longText + "\n"), "long code copy");
        int[] cuts = pageOffsets(longText);
        check(cuts[0] == 0 && cuts[cuts.length - 1] == longText.length(), "all text reachable");
        for (int i = 1; i < cuts.length; i++) {
            check(cuts[i] > cuts[i - 1] && cuts[i] - cuts[i - 1] <= 4096 &&
                    !Character.isHighSurrogate(longText.charAt(cuts[i] - 1)), "page boundary");
        }
        check(inline(repeat('[', 8000)).text.length() == 8000, "malformed link run");
        check(inline(repeat('*', 8000)).text.length() == 8000, "malformed emphasis run");
    }

    public static void main(String[] args) {
        blocks();
        code();
        styles();
        tables();
        limits();
        System.out.println("PASS Markdown blocks, inline styles, code fidelity, table layout data and bounded long replies");
    }
}
