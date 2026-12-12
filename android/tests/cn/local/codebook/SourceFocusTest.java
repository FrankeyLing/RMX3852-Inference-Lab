package cn.local.codebook;

import java.util.Arrays;

public final class SourceFocusTest {
    private static String query(String code, String q) {
        String answer = SourceFocus.select(code,q);
        if (answer.isEmpty() || answer.length() > 4000) throw new AssertionError(answer.length());
        String[] lines = code.split("\\r\\n|\\r|\\n",-1);
        int previous = 0;
        for (String line : answer.split("\\n")) {
            int div = line.indexOf(" | ");
            int row = Integer.parseInt(line.substring(0,div));
            if (row <= previous || !line.substring(div+3).equals(lines[row-1])) throw new AssertionError(line);
            previous = row;
        }
        return answer;
    }
    private static void reject(String code, String q, String message) {
        try { query(code,q); throw new AssertionError(q); }
        catch (IllegalArgumentException ex) {
            if (!ex.getMessage().contains(message)) throw new AssertionError(ex);
        }
    }
    private static void includes(String result, String... expected) {
        for (String s : expected) if (!result.contains(s)) throw new AssertionError(s);
    }
    public static void main(String[] args) {
        String[] lines = new String[18000];
        Arrays.fill(lines, "    return helper(value) * coefficient;");
        lines[80] = "    reset_gain(temperature);";
        lines[4455] = "def reset_gain(temp):";
        lines[4456] = "    return (temp - 14) / 3";
        lines[12399] = "float temperature = readADC();";
        lines[15887] = "function updatePalette(chart) {";
        lines[16771] = "// 修正图像亮度";
        String source = String.join("\r\n",lines);
        long start = System.nanoTime();
        includes(query(source,"解释 reset_gain 和 temperature 的关系"),"81 |","4456 | def","4457 |","12400 | float");
        includes(query(source,"palette"),"15888 | function");
        includes(query(source,"亮度"),"16772 | //");
        includes(query(source,"第4456行到第4458行"),"4456 |","4457 |","4458 |");
        includes(query(source,"L8-L11, lines 204 to 208"),"8 |","11 |","204 |","208 |");
        includes(query(source,"第 12300 行"),"12300 |");
        reject(source, "解释 nonexistentSymbol 的作用", "函数名");
        reject(source, "如何分析代码", "函数名");
        reject(source, "第18001行", "范围");
        reject(source, "1-18000行", "4000");
        reject("specialSymbol = "+new String(new char[4200]),"specialSymbol","过长");
        reject("not_myThing = 0;", "myThings", "函数名");
        System.out.println("Pass: 18000 lines, 12 test cases in "+(System.nanoTime()-start)/1000000+" ms");
    }
}
