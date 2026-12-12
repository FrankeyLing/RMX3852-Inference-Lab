package cn.local.codebook;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Read a single complete, recent snapshot written by tools/thermal_feed.py. */
final class DeviceFeed {
    private static final int LIMIT = 16 * 1024;
    private static final Pattern HEADER = Pattern.compile("sample ([0-9]{1,15})(?:\\.([0-9]{1,3}))?");
    private static final Pattern CHIP = Pattern.compile(
        "[ \\t]*Temperature\\{mValue=(-?[0-9]{1,3}(?:\\.[0-9]{1,8})?), mType=([0139]), "
        + "mName=(CPU[0-7]|GPU[0-3]|nsp[0-3]|skin), mStatus=([0-6])\\}");
    private static final Pattern COOL = Pattern.compile(
        "[ \\t]*CoolingDevice\\{mValue=([0-9]{1,3}), mType=([23]), "
        + "mName=(thermal-pause-[1248]0?|cpufreq-cpu[037]|gpu|devfreq-3d00000\\.qcom,kgsl-3d0)\\}");
    private static final Pattern ZONE = Pattern.compile("zone ([a-zA-Z0-9_.-]{1,64}) (-?[0-9]{1,10})");
    private static final Pattern CLOCK = Pattern.compile("clock ([037]) ([0-9]{1,8}) ([0-9]{1,8}) ([0-9]{1,8})");

    private DeviceFeed() {}

    // nowMs and the source's /proc/uptime both include time spent asleep.
    static long merge(File externalDir, Map<String,Double> out, long nowMs) {
        if (externalDir == null || out == null || nowMs < 0) return -1;
        try {
            Path file = new File(externalDir,"thermal-snapshot.txt").toPath();
            if (!Files.isRegularFile(file,LinkOption.NOFOLLOW_LINKS) || Files.size(file) > LIMIT) return -1;
            byte[] data = new byte[LIMIT + 1];
            int used = 0;
            try (InputStream in = Files.newInputStream(file,LinkOption.NOFOLLOW_LINKS)) {
                while (used <= LIMIT) {
                    int n = in.read(data,used,data.length-used);
                    if (n < 0) break;
                    if (n == 0) return -1;
                    used += n;
                }
            }
            if (used > LIMIT || used == 0 || data[used-1] != '\n') return -1;
            String[] lines = new String(data,0,used,StandardCharsets.US_ASCII).split("\n",258);
            if (lines.length < 4 || lines.length > 257 || !"done".equals(lines[lines.length-2])) return -1;
            Matcher header = HEADER.matcher(lines[0]);
            if (!header.matches()) return -1;
            String frac = header.group(2);
            long stamp = Long.parseLong(header.group(1)) * 1000L;
            if (frac != null) stamp += Integer.parseInt((frac + "00").substring(0,3));
            if (stamp > nowMs || nowMs - stamp > 15000) return -1;
            Map<String,Double> parsed = new LinkedHashMap<>();
            Set<String> names = new HashSet<>();
            int phase = 0;
            for (int i=1; i<lines.length-2; ++i) {
                String line = lines[i];
                if (line.length() > 192) return -1;
                Matcher m = CHIP.matcher(line);
                if (m.matches()) {
                    String name = m.group(3);
                    int type = name.startsWith("CPU") ? 0 : name.startsWith("GPU") ? 1 : name.equals("skin") ? 3 : 9;
                    if (phase != 0 || Integer.parseInt(m.group(2)) != type || !names.add("chip."+name)) return -1;
                    double temperature = Double.parseDouble(m.group(1));
                    if (temperature < -50 || temperature > 150) return -1;
                    parsed.put("chip."+name,temperature);
                    parsed.put("severity."+name,Double.valueOf(m.group(4)));
                    continue;
                }
                m = COOL.matcher(line);
                if (m.matches()) {
                    String name = m.group(3);
                    int type = name.equals("gpu") || name.startsWith("devfreq-") ? 3 : 2;
                    if (phase != 0 || Integer.parseInt(m.group(2)) != type || !names.add("cool."+name)) return -1;
                    int level = Integer.parseInt(m.group(1));
                    if (level > (name.startsWith("thermal-pause-") ? 1 : 255)) return -1;
                    parsed.put("cool."+name,(double)level);
                    continue;
                }
                m = ZONE.matcher(line);
                if (m.matches()) {
                    String name = m.group(1);
                    if (phase > 1 || !names.add("zone."+name)) return -1;
                    phase = 1;
                    // The source also reports voltage, current and disabled sensors here.
                    int value = Integer.parseInt(m.group(2));
                    if (!DeviceReadings.knownZone(name)) continue;
                    if (value == -273000) continue;
                    DeviceReadings.zone(parsed,name,m.group(2));
                    if (!parsed.containsKey("zone."+name)) return -1;
                    continue;
                }
                m = CLOCK.matcher(line);
                if (!m.matches() || !names.add("clock."+m.group(1))) return -1;
                phase = 2;
                int id = Integer.parseInt(m.group(1));
                DeviceReadings.frequencies(parsed,id,m.group(2),m.group(3),m.group(4));
                Double freq = parsed.get("freq"+id), cap = parsed.get("cap"+id), max = parsed.get("max"+id);
                if (freq == null || cap == null || max == null || freq > max || cap > max) return -1;
            }
            if (parsed.isEmpty()) return -1;
            for (Map.Entry<String,Double> e : parsed.entrySet())
                if (!out.containsKey(e.getKey())) out.put(e.getKey(),e.getValue());
            return stamp;
        } catch (IOException | SecurityException | NumberFormatException | UnsupportedOperationException ignored) {
            return -1;
        }
    }
}
