package cn.local.codebook;

import android.graphics.Typeface;
import android.text.Layout;
import android.text.SpannableString;
import android.text.Spanned;
import android.text.style.BackgroundColorSpan;
import android.text.style.ForegroundColorSpan;
import android.text.style.StrikethroughSpan;
import android.text.style.StyleSpan;
import android.text.style.TypefaceSpan;
import android.view.Gravity;
import android.view.View;
import android.widget.FrameLayout;
import android.widget.HorizontalScrollView;
import android.widget.LinearLayout;
import android.widget.TableLayout;
import android.widget.TableRow;
import android.widget.TextView;

import static cn.local.codebook.MainActivity.*;

/** Native, selectable reply content. No browser, remote resources or link handlers. */
final class Markdown {
    private Markdown() {}

    static void render(MainActivity activity, String content) {
        // The caller may temporarily direct body to a collapsible thought panel.
        final LinearLayout parent = activity.body;
        for (MarkdownParser.Block block : MarkdownParser.parse(content)) {
            if (block.text.length() > 8192) {
                add(activity, parent, pages(activity, block.text, block.kind == MarkdownParser.Kind.CODE,
                        block.label), activity.W, 0, 8);
                continue;
            }
            int gap = 8;
            View view;
            switch (block.kind) {
                case CODE:
                    activity.codeBlock(block.label, block.text);
                    continue;
                case RULE:
                    view = new View(activity);
                    view.setBackgroundColor(LINE);
                    add(activity, parent, view, 1, 6, 12);
                    continue;
                case HEADING:
                    int size = block.level == 1 ? 22 : block.level == 2 ? 20 : block.level == 3 ? 18 : 16;
                    TextView title = styled(activity, block.text, size, INK);
                    title.setTypeface(Typeface.DEFAULT_BOLD);
                    title.setAccessibilityHeading(true);
                    add(activity, parent, title, activity.W, 7, 9);
                    continue;
                case QUOTE:
                    LinearLayout quote = activity.box(true);
                    quote.setBackground(activity.shape(GRAY, 9, 0));
                    View stripe = new View(activity);
                    stripe.setBackground(activity.shape(GREEN, 2, 0));
                    quote.addView(stripe, activity.params(3, activity.F));
                    TextView quoted = styled(activity, block.text, 15, MUTED);
                    activity.pad(quoted, 12, 9, 10, 9);
                    quote.addView(quoted, new LinearLayout.LayoutParams(0, activity.W, 1));
                    view = quote;
                    break;
                case ITEM:
                    LinearLayout item = activity.box(true);
                    item.setGravity(Gravity.TOP | Gravity.START);
                    activity.pad(item, 3 + block.level * 12, 0, 0, 0);
                    TextView bullet = activity.text(block.label, 16, GREEN, true);
                    bullet.setMinWidth(activity.dp(22));
                    activity.pad(bullet, 0, 0, 6, 0);
                    item.addView(bullet, activity.params(activity.W, activity.W));
                    item.addView(styled(activity, block.text, 16, INK),
                            new LinearLayout.LayoutParams(0, activity.W, 1));
                    view = item;
                    gap = 5;
                    break;
                case TABLE:
                    view = table(activity, block);
                    break;
                case PLAIN:
                    view = pages(activity, block.text, false, "");
                    break;
                default:
                    view = styled(activity, block.text, 16, INK);
            }
            add(activity, parent, view, activity.W, 0, gap);
        }
    }

    private static void add(MainActivity a, LinearLayout parent, View view, int height, int top, int bottom) {
        LinearLayout.LayoutParams p = a.params(a.F, height);
        p.setMargins(0, a.dp(top), 0, a.dp(bottom));
        parent.addView(view, p);
    }

    private static TextView styled(MainActivity a, String text, int size, int color) {
        MarkdownParser.Inline rich = MarkdownParser.inline(text);
        SpannableString formatted = new SpannableString(rich.text);
        for (MarkdownParser.Span span : rich.spans) {
            Object style;
            switch (span.style) {
                case BOLD: style = new StyleSpan(Typeface.BOLD); break;
                case ITALIC: style = new StyleSpan(Typeface.ITALIC); break;
                case STRIKE: style = new StrikethroughSpan(); break;
                case CODE:
                    formatted.setSpan(new BackgroundColorSpan(PALE), span.start, span.end, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    formatted.setSpan(new ForegroundColorSpan(GREEN), span.start, span.end, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
                    style = new TypefaceSpan("monospace");
                    break;
                default: throw new IllegalStateException("Unknown inline style");
            }
            formatted.setSpan(style, span.start, span.end, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE);
        }
        TextView view = a.text("", size, color, false);
        view.setBreakStrategy(Layout.BREAK_STRATEGY_SIMPLE);
        view.setLineSpacing(a.dp(4), 1);
        view.setTextIsSelectable(true);
        view.setText(formatted);
        return view;
    }

    private static View table(MainActivity a, MarkdownParser.Block block) {
        HorizontalScrollView scroll = new HorizontalScrollView(a);
        scroll.setScrollbarFadingEnabled(false);
        scroll.setFillViewport(true);
        scroll.setBackground(a.shape(WHITE, 9, LINE));
        a.pad(scroll, 1, 1, 1, 4);
        TableLayout table = new TableLayout(a);
        table.setStretchAllColumns(true);
        for (int r = 0; r < block.rows.size(); r++) {
            TableRow row = new TableRow(a);
            String[] cells = block.rows.get(r);
            row.setBackgroundColor(r == 0 ? PALE : (r % 2 == 1 ? WHITE : BG));
            for (int col = 0; col < cells.length; col++) {
                TextView cell = styled(a, cells[col], 14, r == 0 ? GREEN : INK);
                if (r == 0) {
                    cell.setTypeface(Typeface.DEFAULT_BOLD);
                    cell.setAccessibilityHeading(true);
                }
                cell.setGravity(block.alignment[col] == 2 ? Gravity.END :
                        block.alignment[col] == 1 ? Gravity.CENTER_HORIZONTAL : Gravity.START);
                cell.setMinWidth(a.dp(62));
                cell.setMaxWidth(a.dp(240));
                a.pad(cell, 10, 8, 10, 8);
                row.addView(cell);
            }
            table.addView(row);
        }
        scroll.addView(table, new FrameLayout.LayoutParams(a.W, a.W));
        return scroll;
    }

    // Only one page is laid out at a time. The complete original answer remains
    // available through the activity's copy action, including a long code block.
    private static View pages(MainActivity a, String raw, boolean code, String language) {
        LinearLayout panel = a.box(false);
        if (code) {
            panel.setBackground(a.shape(NIGHT, 14, 0));
            a.pad(panel, 12, 2, 12, 10);
            LinearLayout bar = a.box(true);
            bar.addView(a.text(language.isEmpty() ? "代码" : language, 12, 0xff9acbb7, true),
                    new LinearLayout.LayoutParams(0, a.W, 1));
            TextView copy = a.action("复制代码", "复制完整代码", 13, v -> a.copy(raw));
            copy.setTextColor(0xff86ebbb);
            bar.addView(copy, a.params(86, 42));
            panel.addView(bar, a.params(a.F, a.W));
        }
        TextView text = a.text("", code ? 14 : 16, code ? 0xffedfff8 : INK, false);
        text.setBreakStrategy(Layout.BREAK_STRATEGY_SIMPLE);
        text.setTextIsSelectable(true);
        if (code) {
            text.setTypeface(Typeface.MONOSPACE);
            HorizontalScrollView scroll = new HorizontalScrollView(a);
            scroll.addView(text, new FrameLayout.LayoutParams(a.W, a.W));
            panel.addView(scroll, a.params(a.F, a.W));
        } else {
            panel.addView(text, a.params(a.F, a.W));
        }
        int[] cuts = MarkdownParser.pageOffsets(raw);
        if (cuts.length <= 2) {
            text.setText(raw);
            return panel;
        }
        LinearLayout controls = a.box(true);
        int[] page = {0};
        TextView prev = a.action("上一页", "上一页", 14, null);
        TextView next = a.action("下一页", "下一页", 14, null);
        TextView count = a.text("", 13, code ? 0xff9acbb7 : MUTED, false);
        if (code) { prev.setTextColor(0xff86ebbb); next.setTextColor(0xff86ebbb); }
        count.setGravity(Gravity.CENTER);
        Runnable show = () -> {
            int i = page[0];
            text.setText(raw.substring(cuts[i], cuts[i + 1]));
            count.setText((i + 1) + " / " + (cuts.length - 1));
            prev.setEnabled(i > 0);
            next.setEnabled(i + 2 < cuts.length);
            prev.setAlpha(prev.isEnabled() ? 1f : .4f);
            next.setAlpha(next.isEnabled() ? 1f : .4f);
        };
        prev.setOnClickListener(v -> { if (page[0] > 0) { page[0]--; show.run(); } });
        next.setOnClickListener(v -> { if (page[0] + 2 < cuts.length) { page[0]++; show.run(); } });
        controls.addView(prev, a.params(72, 44));
        controls.addView(count, new LinearLayout.LayoutParams(0, a.W, 1));
        controls.addView(next, a.params(72, 44));
        panel.addView(controls, a.params(a.F, a.W));
        show.run();
        return panel;
    }
}
