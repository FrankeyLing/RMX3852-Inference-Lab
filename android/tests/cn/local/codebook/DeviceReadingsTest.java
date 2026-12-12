package cn.local.codebook;

import android.os.BatteryManager;

import java.util.LinkedHashMap;
import java.util.Map;

public final class DeviceReadingsTest {
    private static void expect(Map<String,Double> values, String key, double expected) {
        Double actual = values.get(key);
        if (actual == null || !Double.isFinite(actual) || Math.abs(actual - expected) > 0.000001)
            throw new AssertionError(key + " expected " + expected + " got " + actual);
    }
    private static void count(Map<String,Double> values, int expected) {
        if (values.size() != expected) throw new AssertionError(values);
    }
    public static void main(String[] args) {
        Map<String,Double> values = new LinkedHashMap<>();
        DeviceReadings.thermal(values,3);
        expect(values,"thermal",3);
        DeviceReadings.battery(values,204,158,200,BatteryManager.BATTERY_STATUS_CHARGING,4510);
        expect(values,"battery_c",20.4);
        expect(values,"level",79);
        expect(values,"charging",1);
        expect(values,"voltage_mv",4510);
        DeviceReadings.current(values,823000);
        expect(values,"current_ma",823);
        DeviceReadings.current(values,-1734500);
        expect(values,"current_ma",-1734.5);
        DeviceReadings.realmeCurrent(values,-430);
        expect(values,"current_ma",430);
        DeviceReadings.realmeCurrent(values,826);
        expect(values,"current_ma",-826);
        DeviceReadings.sizes(values,false,3L << 29,12L << 30);
        DeviceReadings.sizes(values,true,3L << 29,256L << 30);
        expect(values,"available_memory_gb",1.610612736);
        expect(values,"total_memory_gb",12.884901888);
        expect(values,"free_storage_gb",1.610612736);
        expect(values,"total_storage_gb",274.877906944);
        count(values,10);

        int[] statuses = {BatteryManager.BATTERY_STATUS_UNKNOWN,BatteryManager.BATTERY_STATUS_DISCHARGING,
                BatteryManager.BATTERY_STATUS_NOT_CHARGING,BatteryManager.BATTERY_STATUS_FULL};
        double[] results = {-1,0,0,2};
        for (int i=0; i<statuses.length; i++) {
            values.clear();
            DeviceReadings.battery(values,Integer.MIN_VALUE,-1,0,statuses[i],0);
            expect(values,"charging",results[i]);
            count(values,1);
        }
        values.clear();
        DeviceReadings.thermal(values,-1);
        DeviceReadings.thermal(values,7);
        DeviceReadings.battery(values,Integer.MIN_VALUE,101,100,Integer.MIN_VALUE,-1);
        DeviceReadings.current(values,Integer.MIN_VALUE);
        DeviceReadings.realmeCurrent(values,Integer.MIN_VALUE);
        DeviceReadings.realmeCurrent(values,-430000);
        DeviceReadings.current(values,Integer.MAX_VALUE);
        DeviceReadings.sizes(values,false,0,0);
        DeviceReadings.frequencies(values,7,null,"","2147483648");
        DeviceReadings.frequencies(values,0,"0","-20","1.5");
        DeviceReadings.frequencies(values,2,"1200000","1800000","2400000");
        for (String bad : new String[]{null,"","vbat","usb","sub1_modem_cfg","pm7550ba-ibat-lvl0",
                "pmxr2230-bcl-lvl1","CPU7","gpuss-4","cpu-1-0-7","cpu-2-2-1","nsphmx-2","shell_front\n","../battery"})
            DeviceReadings.zone(values,bad,"4300");
        for (String bad : new String[]{null,"-273000","2147483647","1.2","fault","100000000000000"})
            DeviceReadings.zone(values,"shell_back",bad);
        count(values,0);

        DeviceReadings.frequencies(values,0,"787200\n","2016000","2016000");
        DeviceReadings.frequencies(values,3,"2707200","2803200","2803200");
        if(DeviceReadings.anyReduced(values))throw new AssertionError("Current clock must not trigger cap warning");
        DeviceReadings.frequencies(values,7,"633600",null,"3014400");
        if(DeviceReadings.anyReduced(values))throw new AssertionError("Missing cap must not trigger warning");
        DeviceReadings.frequencies(values,7,"633600","2000000","3014400");
        if(!DeviceReadings.anyReduced(values)||!DeviceReadings.reduced(values,"7")||DeviceReadings.reduced(values,"3"))
            throw new AssertionError("Cap warning on wrong cluster");
        expect(values,"freq0",787.2);
        expect(values,"cap3",2803.2);
        expect(values,"freq7",633.6);
        expect(values,"cap7",2000);
        expect(values,"max7",3014.4);
        count(values,9);
        String[] zones = {"shell_front","shell_frame","shell_back","nsphvx-0","nsphmx-1","ddr",
                "gpuss-3","cpu-1-3-1","cpu-0-2-0","cpu-2-0-2","cpuss-1","battery","sys-therm-14","svooc_mos_btb_usr"};
        for (String name : zones) {
            DeviceReadings.zone(values,name,"22368\n");
            expect(values,"zone."+name,22.368);
        }
        count(values,9+zones.length);
        values.clear();
        DeviceReadings.battery(values,0,0,100,BatteryManager.BATTERY_STATUS_DISCHARGING,3750);
        DeviceReadings.thermal(values,0);
        DeviceReadings.current(values,0);
        expect(values,"battery_c",0);
        expect(values,"level",0);
        expect(values,"thermal",0);
        expect(values,"current_ma",0);
        System.out.println("DeviceReadings conversions and unavailable measurements passed.");
    }
}
