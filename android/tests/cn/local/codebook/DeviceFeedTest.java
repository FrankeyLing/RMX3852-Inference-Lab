package cn.local.codebook;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;

public final class DeviceFeedTest {
    private static final String HEADER = "sample 12345.67\n";
    private static final long NOW = 12345670;
    private static final String CHIP = "\tTemperature{mValue=29.4, mType=9, mName=nsp0, mStatus=0}\n";
    private static final String END = "done\n";
    private static final String INPUT = HEADER + CHIP
            + "\tTemperature{mValue=45.6, mType=0, mName=CPU7, mStatus=2}\n"
            + "\tTemperature{mValue=32.9, mType=1, mName=GPU1, mStatus=3}\n"
            + "\tTemperature{mValue=22.922, mType=3, mName=skin, mStatus=0}\n"
            + "\tCoolingDevice{mValue=0, mType=3, mName=devfreq-3d00000.qcom,kgsl-3d0}\n"
            + "\tCoolingDevice{mValue=1, mType=2, mName=thermal-pause-10}\n"
            + "\tCoolingDevice{mValue=2, mType=2, mName=cpufreq-cpu7}\n"
            + "\tCoolingDevice{mValue=2, mType=3, mName=gpu}\n"
            + "zone nsphvx-1 26600\nzone ddr 33300\nzone shell_front 22113\nzone cpu-2-0-2 33900\n"
            + "zone vbat 4219\nzone pmxr2230-bcl-lvl0 0\nzone usb 2850\nzone mmw1 -273000\n"
            + "zone svooc_mos_btb_usr 28340\nclock 7 633600 2707200 3014400\n" + END;

    private static void write(Path file, String data) throws IOException {
        Files.write(file,data.getBytes(StandardCharsets.US_ASCII));
    }
    private static void expect(boolean ok) {
        if (!ok) throw new AssertionError();
    }
    private static void reject(Path file, String bad, long now) throws IOException {
        write(file,bad);
        Map<String,Double> out = new LinkedHashMap<>();
        out.put("thermal",2.0);
        if (DeviceFeed.merge(file.getParent().toFile(),out,now) != -1 || out.size() != 1 || out.get("thermal") != 2.0)
            throw new AssertionError("Invalid or partial feed accepted");
    }
    public static void main(String[] args) throws IOException {
        Path dir = Files.createTempDirectory("device-readings-test");
        Path file = dir.resolve("thermal-snapshot.txt");
        try {
            Map<String,Double> out = new LinkedHashMap<>();
            out.put("freq7",900.0);
            out.put("zone.ddr",27.0);
            expect(DeviceFeed.merge(null,out,NOW) == -1);
            expect(DeviceFeed.merge(dir.toFile(),out,NOW) == -1);
            write(file,INPUT);
            expect(DeviceFeed.merge(dir.toFile(),out,NOW+15000) == NOW);
            expect(out.get("chip.skin") == 22.922 && out.get("chip.CPU7") == 45.6 && out.get("chip.GPU1") == 32.9);
            expect(out.get("chip.nsp0") == 29.4 && out.get("severity.GPU1") == 3 && out.get("severity.nsp0") == 0);
            expect(out.get("cool.gpu") == 2 && out.get("cool.thermal-pause-10") == 1);
            expect(out.get("cool.cpufreq-cpu7") == 2 && out.get("cool.devfreq-3d00000.qcom,kgsl-3d0") == 0);
            expect(out.get("freq7") == 900 && out.get("max7") == 3014.4 && out.get("cap7") == 2707.2);
            expect(out.get("zone.ddr") == 27 && out.get("zone.shell_front") == 22.113);
            expect(out.get("zone.cpu-2-0-2") == 33.9 && out.get("zone.svooc_mos_btb_usr") == 28.34);
            expect(out.size() == 20);
            reject(file,INPUT,NOW+15001);
            reject(file,INPUT,NOW-1);
            for (String bad : new String[]{
                    "",HEADER+END,HEADER+CHIP,INPUT+END,INPUT+"\n",INPUT+"extra\n",INPUT.substring(0,INPUT.length()-1),
                    INPUT.replace("sample 12345.67","sample -1"),INPUT.replace("12345.67","9999999999999999999"),
                    INPUT.replace("12345.67","12345.6701"),INPUT.replace("12345.67","1e4"),
                    INPUT.replace("29.4","NaN"),INPUT.replace("29.4","151"),INPUT.replace("mType=9","mType=1"),
                    INPUT.replace("mStatus=2","mStatus=7"),INPUT.replace("mName=CPU7","mName=CPU8"),
                    INPUT.replace("thermal-pause-10","thermal-pause-12"),INPUT.replace("mValue=1,","mValue=3,"),
                    INPUT.replace("633600","0"),INPUT.replace("3014400","2200000"),INPUT.replace("clock 7","clock 6"),
                    INPUT.replace("28340","2147483648"),INPUT.replace("zone ddr","zone shell_front"),
                    INPUT.replace("zone ddr","zone \0ddr"),HEADER+CHIP+CHIP+END,
                    HEADER+"clock 7 10000 10000 10000\nzone ddr 12000\n"+END,
                    HEADER+CHIP+new String(new char[16384]).replace('\0',' ')+END
            }) reject(file,bad,NOW);
            write(file,"sample 12345.671\n"+CHIP+END);
            expect(DeviceFeed.merge(dir.toFile(),out,NOW+1) == NOW+1);
        } finally {
            Files.deleteIfExists(file);
            Files.deleteIfExists(dir);
        }
        System.out.println("DeviceFeed snapshot, age, field ranges and atomic merge passed.");
    }
}
