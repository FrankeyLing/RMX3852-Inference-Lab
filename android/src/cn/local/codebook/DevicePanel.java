package cn.local.codebook;

import android.app.Dialog;
import android.graphics.*;
import android.graphics.drawable.*;
import android.os.*;
import android.text.TextUtils;
import android.view.*;
import android.widget.*;
import java.io.File;
import java.text.SimpleDateFormat;
import java.util.*;
import java.util.concurrent.*;

import static cn.local.codebook.MainActivity.*;

/** A read-only view. All I/O happens on a separate, bounded-rate worker. */
final class DevicePanel {
    static final int ACCENT=0xff00755d, DIM=0xff516e66, PAPER=0xfff2f6f4, WARN=0xff9b4817;
    static final String[] LEVELS={"温控正常","轻度限频","中度限频","严重限频","温控告急","紧急降温","即将关机"};
    static final String[] TABS={"温度","频率与限频","电池与内存"};
    private final MainActivity a;
    private final ScheduledExecutorService sensor=Executors.newSingleThreadScheduledExecutor(r->{
        Thread t=new Thread(r,"device-readings");t.setPriority(Thread.MIN_PRIORITY);return t;
    });
    private ScheduledFuture<?> active;
    private int generation;
    private final SimpleDateFormat time=new SimpleDateFormat("HH:mm:ss",Locale.CHINA);
    private final LinearLayout shell,handle,detail;
    private final TextView title,summary;
    private final View dot;
    private final Chevron arrow;
    private final Trend trend;
    private final TextView[] numbers=new TextView[3],labels=new TextView[3];
    private final TextView chips,caption,usage;
    private Map<String,Double> data=Collections.emptyMap();
    private long stamp=-1,feed=-1,wall;
    private Dialog more;
    private LinearLayout list;
    private ScrollView scroll;
    private TextView source;
    private final TextView[] tabs=new TextView[3];
    private int page;
    private final Map<String,TextView> fields=new LinkedHashMap<>();
    private String layout="";
    private boolean expanded;
    private static String fmt(String pattern,Object... v){return String.format(Locale.CHINA,pattern,v);}
    private static final int FULL=-1,WRAP=-2;
    private LinearLayout.LayoutParams weight(){return new LinearLayout.LayoutParams(0,WRAP,1);}
    private TextView label(String text,int size,int color,boolean bold){
        TextView v=a.text(text,size,color,bold);v.setGravity(Gravity.CENTER_VERTICAL);
        return v;
    }
    private TextView single(String text,int size,int color,boolean bold){
        TextView v=label(text,size,color,bold);v.setSingleLine(true);v.setEllipsize(TextUtils.TruncateAt.END);return v;
    }
    private final class Chevron extends View {
        final Paint p=new Paint(Paint.ANTI_ALIAS_FLAG);
        final Path path=new Path();
        Chevron(){super(a);p.setStyle(Paint.Style.STROKE);p.setColor(DIM);p.setStrokeCap(Paint.Cap.ROUND);
            p.setStrokeJoin(Paint.Join.ROUND);p.setStrokeWidth(Math.max(2,a.dp(2)));}
        @Override protected void onDraw(Canvas c){
            int x=getWidth()/2,y=getHeight()/2;
            path.reset();path.moveTo(x-a.dp(4),y-a.dp(2));path.lineTo(x,y+a.dp(2));
            path.lineTo(x+a.dp(4),y-a.dp(2));c.drawPath(path,p);
        }
    }
    private final class Trend extends View {
        private final Path line=new Path();
        private final Paint paint=new Paint(Paint.ANTI_ALIAS_FLAG);
        private final double[] values=new double[41];
        private int count;
        private String key="";
        Trend(){super(a);setImportantForAccessibility(IMPORTANT_FOR_ACCESSIBILITY_NO);}
        void push(String name,double value){
            if(!key.equals(name)){count=0;key=name;}
            if(count==values.length){System.arraycopy(values,1,values,0,count-1);count--;}
            values[count++]=value;
            invalidate();
        }
        @Override protected void onDraw(Canvas c){
            if(count<2)return;
            double low=values[0],high=low;
            for(int i=1;i<count;i++){low=Math.min(low,values[i]);high=Math.max(high,values[i]);}
            double span=Math.max(4,high-low);
            float w=getWidth(),h=getHeight();
            line.reset();float first=0,last=0;
            for(int i=0;i<count;i++){
                float x=a.dp(3)+(w-a.dp(6))*i/(count-1);
                last=(float)(h/2-(values[i]-(low+high)/2)/span*(h-a.dp(8)));
                if(i==0){first=x;line.moveTo(x,last);}else line.lineTo(x,last);
            }
            paint.setColor(ACCENT);paint.setStrokeCap(Paint.Cap.ROUND);paint.setStrokeJoin(Paint.Join.ROUND);
            paint.setStyle(Paint.Style.STROKE);paint.setStrokeWidth(Math.max(2,a.dp(2)));c.drawPath(line,paint);
            paint.setStyle(Paint.Style.FILL);c.drawCircle(w-a.dp(3),last,a.dp(3),paint);
            line.lineTo(w-a.dp(3),h);line.lineTo(first,h);line.close();
            paint.setColor(0x1300755d);c.drawPath(line,paint);
        }
    }
    DevicePanel(MainActivity activity){
        a=activity;
        shell=a.box(false);shell.setBackground(a.shape(WHITE,16,LINE));
        LinearLayout.LayoutParams inset=a.params(FULL,WRAP);inset.setMargins(a.dp(12),0,a.dp(12),a.dp(6));
        a.root.addView(shell,inset);
        handle=a.box(true);a.pad(handle,14,1,10,1);handle.setMinimumHeight(a.dp(44));shell.addView(handle,a.params(FULL,WRAP));
        dot=new View(a);handle.addView(dot,a.params(7,7));
        title=single("设备状态",13,INK,true);a.pad(title,8,0,6,0);handle.addView(title);
        summary=single("正在采样",12,DIM,false);summary.setGravity(Gravity.END|Gravity.CENTER_VERTICAL);
        handle.addView(summary,weight());arrow=new Chevron();handle.addView(arrow,a.params(24,24));
        detail=a.box(false);a.pad(detail,14,0,14,5);shell.addView(detail,a.params(FULL,WRAP));
        LinearLayout stats=a.box(true);detail.addView(stats,a.params(FULL,WRAP));
        for(int i=0;i<3;i++){
            LinearLayout tile=a.box(false);stats.addView(tile,weight());
            labels[i]=single("",11,DIM,false);tile.addView(labels[i],a.params(FULL,WRAP));
            numbers[i]=single("—",20,INK,true);numbers[i].setFontFeatureSettings("tnum");
            numbers[i].setAutoSizeTextTypeUniformWithConfiguration(12,20,1,android.util.TypedValue.COMPLEX_UNIT_SP);
            tile.addView(numbers[i],a.params(FULL,31));
        }
        a.space(detail,4);
        LinearLayout band=a.box(true);a.pad(band,10,6,9,6);band.setBackground(a.shape(PAPER,10,0));
        LinearLayout info=a.box(false);band.addView(info,weight());
        caption=single("",11,DIM,false);info.addView(caption,a.params(FULL,WRAP));
        chips=single("",12,INK,true);info.addView(chips,a.params(FULL,WRAP));
        trend=new Trend();band.addView(trend,a.params(80,31));detail.addView(band,a.params(FULL,WRAP));
        LinearLayout foot=a.box(true);
        usage=single("",11,DIM,false);foot.addView(usage,weight());
        TextView advanced=a.action("高级详情  ›","打开高级设备详情",13,v->open());
        advanced.setGravity(Gravity.END|Gravity.CENTER_VERTICAL);
        foot.addView(advanced,a.params(96,44));detail.addView(foot,a.params(FULL,WRAP));
        a.tap(handle,v->expand(!expanded));expand(false);
    }
    private void expand(boolean on){
        expanded=on;
        if(on && a.input!=null&&a.input.hasFocus())a.hideInput();
        detail.setVisibility(on?View.VISIBLE:View.GONE);
        arrow.animate().rotation(on?180:0).setDuration(150).start();
        if(stamp>=0)render();else updateDescription();
    }
    void compact(){if(expanded)expand(false);}
    private void updateDescription(){
        handle.setContentDescription((expanded?"收起":"展开")+"设备状态，"+summary.getText());
    }
    void start(){
        if(active!=null||sensor.isShutdown())return;
        final int run=++generation;
        if(stamp>=0&&SystemClock.elapsedRealtime()-stamp>9000){data=Collections.emptyMap();feed=stamp=-1;trend.count=0;render();}
        active=sensor.scheduleWithFixedDelay(()->{
            try{
                Map<String,Double> sample=DeviceReadings.sample(a.getApplicationContext());
                File ext=a.getExternalFilesDir(null);
                long now=SystemClock.elapsedRealtime();
                long external=DeviceFeed.merge(ext,sample,now);
                long timestamp=System.currentTimeMillis();
                a.post(()->{
                    if(generation!=run)return;
                    stamp=now;wall=timestamp;data=sample;feed=external;
                    String key=peak("chip.CPU")!=null?"核心热点":hot()!=null?"核心温区":"电池温度";
                    Double y=hot()!=null?hot():data.get("battery_c");
                    if(y!=null)trend.push(key,y);else trend.count=0;
                    render();
                });
            }catch(RuntimeException failed){
                a.post(()->{if(generation==run){data=Collections.emptyMap();feed=stamp=-1;trend.count=0;render();}});
            }
        },0,3,TimeUnit.SECONDS);
    }
    void stop(){generation++;if(active!=null)active.cancel(false);active=null;}
    void close(){stop();sensor.shutdownNow();if(more!=null)more.dismiss();}
    private Double peak(String... prefixes){
        Double max=null;
        for(Map.Entry<String,Double> e:data.entrySet())for(String p:prefixes)
            if(e.getKey().startsWith(p)&&(max==null||e.getValue()>max))max=e.getValue();
        return max;
    }
    private Double hot(){Double x=peak("chip.CPU");return x!=null?x:peak("zone.cpu-");}
    private Double skin(){Double x=data.get("chip.skin");return x!=null?x:peak("zone.shell_");}
    private int integer(String key){Double v=data.get(key);return v==null?-1:v.intValue();}
    private String number(String key,String pattern,double unit){
        Double val=data.get(key);return val==null?"—":fmt(pattern,val/unit);
    }
    private String temp(Double val){return val==null?"—":fmt("%.1f°",val);}
    private String thermal(){
        int state=integer("thermal");return state>=0&&state<LEVELS.length?LEVELS[state]:"温控未知";
    }
    private String charge(){
        switch(integer("charging")){case 1:return "充电中";case 2:return "已充满";case 0:return "未充电";default:return "电量";}
    }
    private void render(){
        int state=integer("thermal");
        boolean reduced=DeviceReadings.anyReduced(data);
        int color=state>0||reduced?WARN:state<0?DIM:ACCENT;
        dot.setBackground(a.shape(color,6,0));
        summary.setTextColor(color);
        Double cpu=hot(),shellTemp=skin(),battery=data.get("battery_c");
        String power=number("level","%.0f%%",1);
        String headline=state<=0&&reduced?"频率上限降低":thermal();
        summary.setText(stamp<0?"暂时无法读取":headline+"  ·  "+(expanded?charge()+" "+power:
            cpu!=null?"核心 "+temp(cpu):"电池 "+temp(battery)));
        updateDescription();
        labels[0].setText(cpu==null?"可用内存":"核心最高");
        labels[1].setText(shellTemp==null?"可用存储":data.containsKey("chip.skin")?"机身":"外壳最高");
        labels[2].setText("电池");
        numbers[0].setText(cpu==null?number("available_memory_gb","%.1f 吉字节",1):temp(cpu));
        numbers[1].setText(shellTemp==null?number("free_storage_gb","%.1f 吉字节",1):temp(shellTemp));
        numbers[2].setText(temp(battery));
        caption.setText(trend.count<2?"等待下一次采样":trend.key+"趋势  ·  "+trend.count+" 次采样");
        Double graphics=peak("chip.GPU","zone.gpuss-"),nsp=peak("chip.nsp","zone.nsph");
        chips.setText(graphics!=null||nsp!=null?"图形 "+temp(graphics)+"   神经计算 "+temp(nsp):
            "电量 "+power+"   "+number("voltage_mv","%.2f 伏",1000));
        usage.setText(cpu!=null?"可用内存  "+number("available_memory_gb","%.1f 吉字节",1):"本机采样  ·  "+(stamp<0?"—":time.format(new Date(wall))));
        if(more!=null)refresh();
    }
    private void open(){
        if(more!=null)return;
        a.hideInput();
        more=new Dialog(a,android.R.style.Theme_Material_Light_Dialog_NoActionBar);
        more.requestWindowFeature(Window.FEATURE_NO_TITLE);
        LinearLayout sheet=a.box(false);sheet.setBackground(a.shape(PAPER,24,0));a.pad(sheet,16,9,16,8);
        View grip=new View(a);grip.setBackground(a.shape(0xffcedeD7,4,0));
        LinearLayout.LayoutParams gripParams=a.params(38,4);gripParams.gravity=Gravity.CENTER_HORIZONTAL;
        sheet.addView(grip,gripParams);
        LinearLayout row=a.box(true);row.addView(label("设备详情",21,INK,true),weight());
        TextView close=a.action("完成","返回设备概览",14,v->more.dismiss());
        close.setGravity(Gravity.CENTER_VERTICAL|Gravity.END);
        row.addView(close,a.params(64,48));sheet.addView(row,a.params(FULL,WRAP));
        source=label("",12,DIM,false);sheet.addView(source,a.params(FULL,WRAP));a.space(sheet,12);
        LinearLayout nav=a.box(true);a.pad(nav,3,3,3,3);nav.setBackground(a.shape(0xffe2ebe6,14,0));
        for(int i=0;i<TABS.length;i++){
            final int n=i;
            TextView tab=tabs[i]=a.action(TABS[n],TABS[n],13,v->select(n));
            tab.setSingleLine(true);tab.setAutoSizeTextTypeUniformWithConfiguration(11,14,1,android.util.TypedValue.COMPLEX_UNIT_SP);
            nav.addView(tab,new LinearLayout.LayoutParams(0,a.dp(40),1));
        }
        sheet.addView(nav,a.params(FULL,WRAP));a.space(sheet,4);
        scroll=new ScrollView(a);scroll.setVerticalScrollBarEnabled(false);
        list=a.box(false);a.pad(list,0,0,0,16);scroll.addView(list,new ScrollView.LayoutParams(FULL,WRAP));
        sheet.addView(scroll,new LinearLayout.LayoutParams(FULL,0,1));
        more.setContentView(sheet);
        more.setOnDismissListener(d->{more=null;layout="";fields.clear();source=null;list=null;scroll=null;Arrays.fill(tabs,null);});
        Window w=more.getWindow();w.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));w.setDimAmount(.28f);
        more.show();
        int width=a.root.getWidth(),height=a.root.getHeight();
        if(width<1)width=a.getResources().getDisplayMetrics().widthPixels;
        if(height<1)height=a.getResources().getDisplayMetrics().heightPixels;
        w.setGravity(Gravity.BOTTOM|Gravity.CENTER_HORIZONTAL);w.setLayout(Math.min(width,a.dp(560)),Math.round(height*.92f));
        select(0);
    }
    private void select(int index){
        page=index;layout="";
        for(int i=0;i<tabs.length;i++){
            boolean on=i==page;
            tabs[i].setBackground(on?a.shape(WHITE,11,LINE):null);tabs[i].setSelected(on);
            tabs[i].setTextColor(on?ACCENT:DIM);
        }
        refresh();scroll.scrollTo(0,0);
    }
    private String name(String key){
        String v=key.substring(key.indexOf('.')+1);
        if(key.startsWith("cool.")){
            if(v.startsWith("thermal-pause-"))return "核心暂停组  "+v.substring(14);
            if(v.startsWith("cpufreq-cpu"))return "处理器调频组  "+v.substring(11);
            return v.equals("gpu")?"图形降频":"图形调频";
        }
        if(v.startsWith("CPU"))return "处理器核心  "+v.substring(3);
        if(v.startsWith("GPU"))return "图形单元  "+v.substring(3);
        if(v.startsWith("nsphvx-"))return "向量单元  "+v.substring(7);
        if(v.startsWith("nsphmx-"))return "矩阵单元  "+v.substring(7);
        if(v.startsWith("nsp"))return "神经计算单元  "+v.substring(3);
        switch(v){
            case "ddr":return "内存";
            case "skin":return "机身";
            case "battery":return "电池温区";
            case "shell_front":return "前盖";
            case "shell_back":return "后盖";
            case "shell_frame":return "边框";
            case "svooc_mos_btb_usr":return "快充电路";
            case "video":return "视频单元";
        }
        if(v.startsWith("camera-"))return "相机  "+v.substring(7);
        if(v.startsWith("mdmss-"))return "调制解调器  "+v.substring(6);
        if(v.startsWith("sys-therm-"))return "系统温区  "+v.substring(10);
        if(v.startsWith("gpuss-"))return "图形温区  "+v.substring(6);
        if(v.startsWith("cpuss-"))return "处理器温区  "+v.substring(6);
        if(v.startsWith("cpu-"))return "核心温区  "+v.substring(4);
        return v;
    }
    private static final class Metric {
        final String group,key,label,value;
        Metric(String g,String k,String l,String v){group=g;key=k;label=l;value=v;}
    }
    private void sensors(List<Metric> values,String group,String prefix){
        for(String key:new TreeSet<>(data.keySet()))if(key.startsWith(prefix)){
            Double num=data.get(key);
            String value=key.startsWith("severity.")?LEVELS[num.intValue()]:key.startsWith("cool.")?
                (num.intValue()==0?"未启用":fmt("等级 %d",num.intValue())):fmt("%.1f ℃",num);
            values.add(new Metric(group,key,name(key),value));
        }
    }
    private void refresh(){
        if(more==null)return;
        String when=stamp<0?"暂无读数":time.format(new Date(wall));
        long age=feed<0?-1:Math.max(0,(stamp-feed)/1000);
        source.setText(when+"  ·  "+(feed<0?"本机采样":fmt("本机与调试采样  ·  调试数据 %d 秒前",age)));
        ArrayList<Metric> values=new ArrayList<>();
        if(page==0){
            values.add(new Metric("温控概览","level","系统状态",thermal()));
            values.add(new Metric("温控概览","battery_c","电池",number("battery_c","%.1f ℃",1)));
            sensors(values,"温控概览","chip.skin");
            sensors(values,"机身与充电","zone.shell_");sensors(values,"机身与充电","zone.svooc");
            sensors(values,"芯片与内存","zone.ddr");
            sensors(values,"芯片与内存","chip.CPU");
            sensors(values,"图形与神经计算","chip.GPU");sensors(values,"图形与神经计算","chip.nsp");
            sensors(values,"图形与神经计算","zone.nsph");
            sensors(values,"处理器温区","zone.cpu");
            sensors(values,"图形温区","zone.gpuss");
            sensors(values,"系统温区","zone.sys-therm");
            for(String prefix:new String[]{"pm","camera","video","aoss","mdmss","battery"})
                sensors(values,"其他温区","zone."+prefix);
        }else if(page==1){
            for(int i:new int[]{0,3,7}){
                String group="处理器核心  "+(i==0?"0–2":i==3?"3–6":"7");
                values.add(new Metric(group,"freq"+i,"当前频率",number("freq"+i,"%.0f 兆赫",1)));
                values.add(new Metric(group,"cap"+i,"当前上限",number("cap"+i,"%.0f 兆赫",1)));
                values.add(new Metric(group,"max"+i,"硬件上限",number("max"+i,"%.0f 兆赫",1)));
            }
            sensors(values,"散热控制","cool.");
            sensors(values,"各测点温控等级","severity.");
        }else{
            values.add(new Metric("电池","charge","充电状态",integer("charging")<0?"—":charge()));
            values.add(new Metric("电池","level","剩余电量",number("level","%.0f%%",1)));
            values.add(new Metric("电池","temp","电池温度",number("battery_c","%.1f ℃",1)));
            Double current=data.get("current_ma");
            values.add(new Metric("电池","current","电池电流",current==null?"—":Math.abs(current)<.5?"0 毫安":
                    fmt("%s %.0f 毫安",current>0?"充入":"放出",Math.abs(current))));
            values.add(new Metric("电池","volt","电池电压",number("voltage_mv","%.3f 伏",1000)));
            values.add(new Metric("运行内存","available","可用内存",number("available_memory_gb","%.2f 吉字节",1)));
            values.add(new Metric("运行内存","all","系统可见总量",number("total_memory_gb","%.2f 吉字节",1)));
            values.add(new Metric("本机存储","free","可用空间",number("free_storage_gb","%.2f 吉字节",1)));
            values.add(new Metric("本机存储","disk","分区容量",number("total_storage_gb","%.2f 吉字节",1)));
        }
        StringBuilder signature=new StringBuilder().append(page).append(feed>=0);
        for(Metric m:values)signature.append('/').append(m.key);
        if(!signature.toString().equals(layout)){
            layout=signature.toString();fields.clear();list.removeAllViews();
            String previous=null;LinearLayout block=null;
            for(Metric m:values){
                if(!m.group.equals(previous)){
                    TextView heading=label(m.group,13,DIM,true);a.pad(heading,4,14,0,6);
                    list.addView(heading,a.params(FULL,WRAP));
                    block=a.box(false);a.pad(block,14,2,14,2);block.setBackground(a.shape(WHITE,16,LINE));
                    list.addView(block,a.params(FULL,WRAP));previous=m.group;
                }else{
                    View line=new View(a);line.setBackgroundColor(GRAY);
                    block.addView(line,new LinearLayout.LayoutParams(FULL,Math.max(1,a.dp(1)/2)));
                }
                LinearLayout item=a.box(true);item.setMinimumHeight(a.dp(42));a.pad(item,0,7,0,7);
                TextView key=label(m.label,14,INK,false);
                item.addView(key,weight());TextView value=label("",14,ACCENT,true);value.setFontFeatureSettings("tnum");
                a.pad(value,6,0,0,0);item.addView(value);fields.put(m.key,value);
                block.addView(item,a.params(FULL,WRAP));
            }
            String note=page==2?"电流为电池端的瞬时净值。每吉字节按十亿字节计算。":
                feed<0?"本页显示系统允许应用读取的项目。接入调试采样后会自动补充芯片测点。":
                "调试采样超过 15 秒就会失效。芯片和机身各处的温度分别来自对应的测点。";
            TextView info=label(note,12,DIM,false);a.pad(info,4,15,4,6);list.addView(info,a.params(FULL,WRAP));
        }
        for(Metric m:values){
            TextView v=fields.get(m.key);
            if(!m.value.contentEquals(v.getText()))v.setText(m.value);
            boolean warning=(m.key.startsWith("severity.")||m.key.startsWith("cool."))&&data.get(m.key)>0||
                (m.key.startsWith("cap")&&DeviceReadings.reduced(data,m.key.substring(3)))||
                (page==0&&m.key.equals("level")&&integer("thermal")>0);
            v.setTextColor(warning?WARN:ACCENT);
        }
    }
}
