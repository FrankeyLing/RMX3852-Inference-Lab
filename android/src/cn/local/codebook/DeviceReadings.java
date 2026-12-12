package cn.local.codebook;

import android.app.ActivityManager;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.os.BatteryManager;
import android.os.Build;
import android.os.PowerManager;
import android.os.StatFs;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.regex.Pattern;

/** One local sample. A missing service or unreadable sensor must not erase other readings. */
final class DeviceReadings {
    private static final int MISSING = Integer.MIN_VALUE;
    private static final int[] POLICIES = {0, 3, 7};
    // Only RMX3852 zones observed in millidegrees. Exclude current, voltage and cooling levels.
    private static final Pattern ZONE = Pattern.compile(
        "shell_(front|frame|back)|nsph(vx|mx)-[01]|gpuss-[0-3]|ddr|video|camera-[01]|battery"
        + "|cpu-(0-[0-2]-0|1-[0-3]-[01]|2-0-[0-2])|cpuss-[01]|aoss-[0-2]|mdmss-[0-3]|svooc_mos_btb_usr"
        + "|sys-therm-([0-57]|10|14)|pm(r735a|8010m|7550ba|xr2230|8550vs_c|8550ve)_tz");
    private DeviceReadings() {}

    static Map<String,Double> sample(Context context) {
        Map<String,Double> values = new LinkedHashMap<>();
        if (Build.VERSION.SDK_INT >= 29) {
            try {
                PowerManager manager = context.getSystemService(PowerManager.class);
                if (manager != null) thermal(values,manager.getCurrentThermalStatus());
            } catch (RuntimeException ignored) {}
        }
        try {
            Intent b = context.registerReceiver(null,new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
            if (b != null && b.getBooleanExtra(BatteryManager.EXTRA_PRESENT,true)) {
                battery(values,b.getIntExtra(BatteryManager.EXTRA_TEMPERATURE,MISSING),
                        b.getIntExtra(BatteryManager.EXTRA_LEVEL,MISSING),b.getIntExtra(BatteryManager.EXTRA_SCALE,MISSING),
                        b.getIntExtra(BatteryManager.EXTRA_STATUS,MISSING),b.getIntExtra(BatteryManager.EXTRA_VOLTAGE,MISSING));
            }
        } catch (RuntimeException ignored) {}
        try {
            BatteryManager manager = context.getSystemService(BatteryManager.class);
            if (manager != null) {
                int raw=manager.getIntProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW);
                if ("RMX3852".equals(Build.MODEL) && Build.VERSION.SDK_INT==35)
                    realmeCurrent(values,raw);
                else current(values,raw);
            }
        } catch (RuntimeException ignored) {}
        try {
            ActivityManager manager = context.getSystemService(ActivityManager.class);
            if (manager != null) {
                ActivityManager.MemoryInfo info = new ActivityManager.MemoryInfo();
                manager.getMemoryInfo(info);
                sizes(values,false,info.availMem,info.totalMem);
            }
        } catch (RuntimeException ignored) {}
        try {
            StatFs stat = new StatFs(context.getFilesDir().getPath());
            sizes(values,true,stat.getAvailableBytes(),stat.getTotalBytes());
        } catch (RuntimeException ignored) {}

        for (int id : POLICIES) {
            File dir = new File("/sys/devices/system/cpu/cpufreq/policy" + id);
            frequencies(values,id,read(dir,"scaling_cur_freq"),read(dir,"scaling_max_freq"),read(dir,"cpuinfo_max_freq"));
        }
        try {
            File[] dirs = new File("/sys/class/thermal").listFiles();
            if (dirs != null) for (File dir : dirs) {
                if (!dir.getName().startsWith("thermal_zone")) continue;
                String type = read(dir,"type");
                if (knownZone(type)) zone(values,type,read(dir,"temp"));
            }
        } catch (SecurityException ignored) {}
        return values;
    }

    static void thermal(Map<String,Double> out, int status) {
        if (status >= 0 && status <= 6) out.put("thermal",(double)status);
    }

    static void battery(Map<String,Double> out, int tenths, int level, int scale, int status, int mv) {
        if (tenths >= -500 && tenths <= 1200) out.put("battery_c",tenths / 10.0);
        if (scale > 0 && level >= 0 && level <= scale) out.put("level",100.0 * level / scale);
        switch (status) {
            case BatteryManager.BATTERY_STATUS_CHARGING: out.put("charging",1.0); break;
            case BatteryManager.BATTERY_STATUS_FULL: out.put("charging",2.0); break;
            case BatteryManager.BATTERY_STATUS_DISCHARGING:
            case BatteryManager.BATTERY_STATUS_NOT_CHARGING: out.put("charging",0.0); break;
            case BatteryManager.BATTERY_STATUS_UNKNOWN: out.put("charging",-1.0); break;
        }
        if (mv >= 1000 && mv <= 10000) out.put("voltage_mv",(double)mv);
    }

    static void current(Map<String,Double> out, int microamps) {
        // The public battery property already signs net charging current as positive.
        if (microamps >= -100000000 && microamps <= 100000000) out.put("current_ma",microamps / 1000.0);
    }
    // On the measured RMX3852 Android 15 build the property matches the vendor
    // battery service in milliamps. Charging gives negative raw values.
    static void realmeCurrent(Map<String,Double> out, int raw) {
        if(raw>=-30000 && raw<=30000)out.put("current_ma",(double)-raw);
    }

    static void sizes(Map<String,Double> out, boolean disk, long available, long total) {
        if (total <= 0) return;
        if (available >= 0 && available <= total)
            out.put(disk ? "free_storage_gb" : "available_memory_gb",available / 1_000_000_000.0);
        out.put(disk ? "total_storage_gb" : "total_memory_gb",total / 1_000_000_000.0);
    }

    static boolean reduced(Map<String,Double> values, String id) {
        Double limit=values.get("cap"+id), max=values.get("max"+id);
        return limit!=null && max!=null && limit>0 && limit<max;
    }

    static boolean anyReduced(Map<String,Double> values) {
        for (int policy : POLICIES)
            if (reduced(values,Integer.toString(policy))) return true;
        return false;
    }

    static void frequencies(Map<String,Double> out, int policy, String now, String cap, String max) {
        if (policy != 0 && policy != 3 && policy != 7) return;
        frequency(out,"freq" + policy,now);
        frequency(out,"cap" + policy,cap);
        frequency(out,"max" + policy,max);
    }

    private static void frequency(Map<String,Double> out, String name, String raw) {
        int khz = number(raw);
        if (khz > 0 && khz <= 10000000) out.put(name,khz / 1000.0);
    }

    static boolean knownZone(String type) {
        return type != null && ZONE.matcher(type).matches();
    }

    static void zone(Map<String,Double> out, String type, String raw) {
        if (!knownZone(type)) return;
        int value = number(raw);
        if (value >= -50000 && value <= 150000) out.put("zone." + type,value / 1000.0);
    }

    private static int number(String raw) {
        if (raw == null) return MISSING;
        try { return Integer.parseInt(raw.trim()); }
        catch (NumberFormatException ignored) { return MISSING; }
    }

    private static String read(File dir, String name) {
        try (FileInputStream in = new FileInputStream(new File(dir,name))) {
            byte[] data = new byte[64];
            int count = in.read(data);
            if (count <= 0 || count == data.length) return null;
            return new String(data,0,count,StandardCharsets.US_ASCII).trim();
        } catch (IOException | SecurityException ignored) { return null; }
    }
}
