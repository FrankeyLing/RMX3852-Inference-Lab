package cn.local.codebook;

import android.app.*;
import android.content.*;
import android.graphics.*;
import android.graphics.drawable.*;
import android.net.Uri;
import android.os.*;
import android.text.*;
import android.util.TypedValue;
import android.view.*;
import android.view.inputmethod.InputMethodManager;
import android.widget.*;
import org.json.*;
import java.io.*;
import java.util.*;
import java.util.concurrent.*;
import java.util.regex.*;

public final class MainActivity extends Activity {
    static final int BG=0xfff5f7f6, INK=0xff142b27, MUTED=0xff536c65, GREEN=0xff006b54,
        LINE=0xffdce6e1, PALE=0xffddf3e8, WHITE=0xffffffff, NIGHT=0xff132825, GRAY=0xffe9efec;
    int window=65536;
    int model=0;
    static final String PREF_LFM_MODE="lfm3_mode";
    private static final int MODE_ID=200;
    private Engine.Mode lfmMode=Engine.Mode.QUICK;
    private AlertDialog settingsDialog;
    private boolean general,cpu;
    private final ArrayList<Pictures> pictures=new ArrayList<>();
    private LinearLayout pictureStrip;
    private TextView codeTab,generalTab,focus,photo;
    private String otherDraft="";
    String key(String name){return general?"qa_"+name:name;}
    String title(){return general?"通识问答":"离线编程";}
    Engine.Mode activeMode(){return model==Engine.LFM3?lfmMode:Engine.Mode.FULL;}
    String activeHardware(){return model==Engine.LFM3?lfmMode.title:Engine.plan(model,activeMode(),cpu).description();}
    String modeDescription(Engine.Mode mode){
        String threshold=String.format(Locale.CHINA,"%,d",Engine.JOINT_MIN);
        switch(mode){
            case QUICK:
                return "Hexagon 读取长文和生成回答时只关注部分历史内容，可能漏掉相隔较远的代码依赖。";
            case QUICK_JOINT:
                return "速读长文时只关注部分历史内容，可能漏掉远处的依赖。生成回答时使用完整注意力，达到 "+threshold+" 个词元后由 Hexagon 和 Adreno 735 并行计算。";
            case FULL_JOINT:
                return "读取和生成都使用完整注意力。生成时达到 "+threshold+" 个词元后，Adreno 735 会与 Hexagon 并行计算。首次启用时要等待图形程序加载。";
            case FULL:
                return "Hexagon 独立完成计算，读取和生成都使用完整注意力。核对跨文件的调用关系时，建议选择此模式。";
            default: throw new IllegalArgumentException("未知的长文模式。");
        }
    }

    static final String[] DEMOS={
        "用纯 Python 从头实现函数 runs(row)。输入是一维整数列表。返回每段连续非零像素的 (起点, 终点) 下标元组列表，两个端点都包含，从 0 开始编号。例如 [1,0,2,3] 返回 [(0,0),(2,3)]，空列表返回 []。只输出函数代码。",
        "用纯 Python 写函数 areas(mask, lo, hi)。mask 是只含 0 和 1 的矩形二维列表。找出所有由 1 组成的八连通区域，斜对角也相连。返回面积在闭区间 [lo, hi] 内的各区域面积，按降序排列，保留重复值。空图返回空列表。不能修改输入，不能用递归。只输出函数代码，不用第三方库。用列表作为显式栈，每次把像素压栈时立即标记为已访问。函数体内只写循环，不得调用自身或定义递归函数。要能处理一行连续的 2048 个 1。",
        "请用中文解释下列代码，说明可能出错的边界条件，并给出一组能复现问题的测试输入。\n\n"
    };
    static final String[] GENERAL_DEMOS={
        "请用生活中的例子解释天空为什么是蓝色的，再解释傍晚的天空为什么会变红。",
        "一位朋友第一次来我所在的城市。请先问我三个问题，再根据我的回答规划一天的行程。",
        "请概括下面这段文字的主要观点，并列出作者给出的依据。\n\n"
    };
    final ExecutorService jobs=Executors.newSingleThreadExecutor();
    final Handler main=new Handler(Looper.getMainLooper());
    LinearLayout root,body,composer;
    TextView status,limit,submit,notice,addChat,archive;
    EditText input;
    ScrollView scroll;
    Engine engine;
    ModelStore models;
    final Runnable idle=()->{engine.releaseIdle();if(!this.destroyed)state();};
    SharedPreferences prefs;
    JSONArray records=new JSONArray(),messages=new JSONArray();
    long current=0;
    int max=1024;
    boolean busy=false,importing=false,stopping=false;
    volatile boolean destroyed=false;
    String inFlight="";
    final ArrayList<TextView> quick=new ArrayList<>();
    int dp(int v){return Math.round(getResources().getDisplayMetrics().density*v);}
    int c(int v){return v<0?v:dp(v);}
    int F=-1,W=-2;
    LinearLayout.LayoutParams params(int w,int h){return new LinearLayout.LayoutParams(c(w),c(h));}
    LinearLayout box(boolean horizontal){LinearLayout l=new LinearLayout(this);l.setOrientation(horizontal?0:1);l.setGravity(horizontal?Gravity.CENTER_VERTICAL:Gravity.START);return l;}
    void pad(View v,int l,int t,int r,int b){v.setPadding(dp(l),dp(t),dp(r),dp(b));}
    TextView text(String s,int sp,int color,boolean bold){
        TextView v=new TextView(this);v.setText(s);v.setTextSize(TypedValue.COMPLEX_UNIT_SP,sp);v.setTextColor(color);
        v.setIncludeFontPadding(false);v.setLineSpacing(dp(2),1);if(bold)v.setTypeface(Typeface.create("sans-serif-medium",Typeface.NORMAL));
        return v;
    }
    GradientDrawable shape(int color,int r,int border){
        GradientDrawable b=new GradientDrawable();b.setColor(color);b.setCornerRadius(dp(r));
        if(border!=0)b.setStroke(Math.max(1,dp(1)/2),border);return b;
    }
    void tap(View v,View.OnClickListener a){v.setOnClickListener(a);v.setFocusable(true);
        v.setForeground(new RippleDrawable(android.content.res.ColorStateList.valueOf(0x19006b54),null,shape(WHITE,14,0)));}
    TextView action(String s,String desc,int size,View.OnClickListener fn){
        TextView t=text(s,size,GREEN,true);t.setGravity(Gravity.CENTER); t.setContentDescription(desc);tap(t,fn);return t;
    }
    void space(LinearLayout l,int h){l.addView(new Space(this),params(1,h));}
    void spacer(LinearLayout l){l.addView(new Space(this),new LinearLayout.LayoutParams(0,1,1));}
    void toast(String s){Toast.makeText(this,s,Toast.LENGTH_SHORT).show();}
    void hideInput(){((InputMethodManager)getSystemService(INPUT_METHOD_SERVICE)).hideSoftInputFromWindow(input.getWindowToken(),0);input.clearFocus();}
    void copy(String s){((android.content.ClipboardManager)getSystemService(CLIPBOARD_SERVICE)).setPrimaryClip(ClipData.newPlainText("代码",s)); if(Build.VERSION.SDK_INT<33)toast("已复制");}
    void bottom(){scroll.post(()->scroll.scrollTo(0,body.getHeight()));}
    void post(Runnable r){main.post(()->{if(!destroyed)r.run();});}
    static boolean validLimit(int n){return n==512||n==1024||n==2048||n==4096;}
    static int prefInt(SharedPreferences p,String name,int fallback){
        try{return p.getInt(name,fallback);}catch(ClassCastException e){return fallback;}
    }
    static boolean prefFlag(SharedPreferences p,String name){
        try{return p.getBoolean(name,false);}catch(ClassCastException e){return false;}
    }
    static final class GeneralOptions {
        final int window,max;
        final boolean cpu;
        GeneralOptions(int window,int max,boolean cpu){this.window=window;this.max=max;this.cpu=cpu;}
        static int defaultWindow(int id){return id==ModelStore.HORIZON?4096:Engine.GENERAL_WINDOW;}
        static GeneralOptions read(SharedPreferences p,int id,String suffix){
            if(!ModelStore.supports(id,true))throw new IllegalArgumentException("通识模型无效。");
            int length=prefInt(p,"qa_window"+suffix,defaultWindow(id));
            if(!Engine.validWindow(id,length))length=defaultWindow(id);
            int limit=prefInt(p,"qa_max"+suffix,1024);
            if(!validLimit(limit)||limit>=length)limit=1024;
            return new GeneralOptions(length,limit,prefFlag(p,"qa_cpu"+suffix));
        }
        static GeneralOptions load(SharedPreferences p,int id){return read(p,id,"_"+id);}
        void write(SharedPreferences.Editor e,int id){
            if(!ModelStore.supports(id,true)||!Engine.validWindow(id,window)||!validLimit(max)||max>=window)
                throw new IllegalArgumentException("通识模型设置无效。");
            e.putInt("qa_window_"+id,window).putInt("qa_max_"+id,max).putBoolean("qa_cpu_"+id,cpu);
        }
        // The previous version had one set of options. Only its selected model inherits them.
        static void migrate(SharedPreferences p){
            if(prefFlag(p,"qa_per_model"))return;
            int id=prefInt(p,"qa_model",ModelStore.QWEN4);
            SharedPreferences.Editor e=p.edit();
            if(ModelStore.supports(id,true)&&!p.contains("qa_window_"+id)&&
                    (p.contains("qa_window")||p.contains("qa_max")||p.contains("qa_cpu")))
                read(p,id,"").write(e,id);
            e.putBoolean("qa_per_model",true).apply();
        }
    }
    void availableModel(){
        models=new ModelStore(this,model);
        if(!models.ready()){
            for(int j=0;j<ModelStore.COUNT;j++){
                if(!ModelStore.supports(j,general))continue;
                ModelStore other=new ModelStore(this,j);
                if(other.ready()){models=other;model=j;break;}
            }
        }
        if(general){
            GeneralOptions options=GeneralOptions.load(prefs,model);
            window=options.window;max=options.max;cpu=options.cpu;
        }
    }
    void loadProfile(){
        int first=ModelStore.defaultModel(general);
        model=prefInt(prefs,key("model"),first);
        if(!ModelStore.supports(model,general))model=first;
        if(!general){
            window=prefInt(prefs,"window",65536);
            if(!Engine.validWindow(model,window))window=65536;
            cpu=false;
            max=prefInt(prefs,"max",1024);
            if(!validLimit(max))max=1024;
        }
        availableModel();
        records=new JSONArray();current=0;messages=new JSONArray();
        try{records=new JSONArray(prefs.getString(key("history"),"[]"));}catch(JSONException e){toast("无法读取本机对话。");}
        long last=prefs.getLong(key("last"),0);
        for(int i=0;i<records.length();i++){
            JSONObject obj=records.optJSONObject(i);
            if(obj!=null&&obj.optLong("id")==last&&obj.optJSONArray("turns")!=null){
                messages=obj.optJSONArray("turns");current=last;break;
            }
        }
    }
    void profile(boolean next){
        if(busy||next==general)return;
        hideInput();engine.releaseIdle();
        String old=input.getText().toString();
        input.setText(otherDraft);input.setSelection(input.length());otherDraft=old;
        general=next;prefs.edit().putBoolean("general",next).apply();
        loadProfile();show();
    }
    void newConversation(){
        if(busy)return;
        engine.releaseIdle();current=0;messages=new JSONArray();input.setText("");
        if(general)Pictures.discard(pictures);
        prefs.edit().putLong(key("last"),0).apply();hideInput();show();
    }
    @Override public void onCreate(Bundle b){
        super.onCreate(b);
        prefs=getSharedPreferences("book",MODE_PRIVATE);
        GeneralOptions.migrate(prefs);
        general=prefFlag(prefs,"general");
        engine=new Engine(this);
        // Version 2.5's joint switch remains untouched; the four-way choice
        // starts in quick mode and is remembered even when another model is used.
        try{lfmMode=Engine.Mode.valueOf(prefs.getString(PREF_LFM_MODE,Engine.Mode.QUICK.name()));}
        catch(IllegalArgumentException|ClassCastException ex){
            lfmMode=Engine.Mode.QUICK;
            prefs.edit().putString(PREF_LFM_MODE,lfmMode.name()).apply();
            toast("长文模式无效，已恢复长文速读。");
        }
        loadProfile();build();show();
        jobs.execute(()->Pictures.clearOld(this));importExtras(false);
    }
    void importExtras(boolean manual){
        if(busy)return;
        ArrayList<ModelStore> waiting=new ArrayList<>();
        for(int j=0;j<ModelStore.FILES.length;j++){
            if(!ModelStore.listed(j))continue;
            ModelStore candidate=new ModelStore(this,j);
            if(!candidate.ready()&&candidate.hasStaged())waiting.add(candidate);
        }
        if(waiting.isEmpty()){if(manual)toast("本机目录中没有待校验的完整文件。");return;}
        if(settingsDialog!=null)settingsDialog.dismiss();
        startImport();
        jobs.execute(()->{
            ArrayList<String> errors=new ArrayList<>();
            for(ModelStore entry:waiting){
                if(destroyed)return;
                String name=ModelStore.TITLES[entry.index];
                try{entry.verifyStaged(n->progress(name,n));}
                catch(Exception e){errors.add(name+"　"+errorText(e));}
            }
            post(()->endImport(-1,errors));
        });
    }
    void startImport(){
        engine.releaseIdle();busy=importing=true;state();
        notice.setVisibility(View.VISIBLE);notice.setText("正在校验本机文件…");
    }
    void progress(String name,int percent){
        post(()->notice.setText("正在校验 "+name+(percent<0?"…":"　"+percent+"%")));
    }
    String errorText(Exception e){return e instanceof IOException&&e.getMessage()!=null?e.getMessage():"无法读取文件，请检查文件是否完整。";}
    void endImport(int preferred,List<String> errors){
        busy=importing=false;
        if(ModelStore.isModel(preferred)&&(pictures.isEmpty()||!ModelStore.general(preferred)||preferred==ModelStore.QWEN4)){
            boolean next=ModelStore.general(preferred);
            prefs.edit().putInt(next?"qa_model":"model",preferred).apply();
            if(general!=next)profile(next);else model=preferred;
        }else if(general&&pictures.isEmpty()){
            int saved=prefInt(prefs,"qa_model",model);
            if(ModelStore.supports(saved,true)&&new ModelStore(this,saved).ready())model=saved;
        }
        availableModel();show();
        if(!errors.isEmpty()){
            new AlertDialog.Builder(this).setTitle("部分文件未能导入").setMessage(TextUtils.join("\n\n",errors))
                    .setPositiveButton("关闭",null).show();
        }else toast("文件校验通过，已可在本机使用。");
    }
    void build(){
        root=box(false);root.setBackgroundColor(BG);root.setFocusableInTouchMode(true);
        LinearLayout bar=box(true);pad(bar,16,6,10,6);
        ImageView mark=new ImageView(this);mark.setImageResource(R.drawable.mark);mark.setBackground(shape(0xff093e38,11,0));bar.addView(mark,params(36,36));
        LinearLayout name=box(false);pad(name,11,1,0,1);name.addView(text("本地模型  ▾",16,INK,true));
        status=text("",11,GREEN,true);name.addView(status);bar.addView(name,new LinearLayout.LayoutParams(0,W,1));
        tap(name,v->settings());name.setContentDescription("模型设置");
        archive=action("历史","历史记录",14,v->history());bar.addView(archive,params(48,46));
        addChat=action("＋","新对话",24,v->newConversation());
        addChat.setBackground(shape(GRAY,12,0));bar.addView(addChat,params(40,40));bar.setMinimumHeight(dp(58));root.addView(bar,params(F,W));
        LinearLayout tabs=box(true);tabs.setBackground(shape(GRAY,14,0));pad(tabs,3,3,3,3);
        codeTab=action("离线编程","离线编程",15,v->profile(false));
        generalTab=action("通识问答","通识问答",15,v->profile(true));
        for(TextView tab:new TextView[]{codeTab,generalTab}){
            tab.setMinHeight(dp(39));tabs.addView(tab,new LinearLayout.LayoutParams(0,W,1));
        }
        LinearLayout.LayoutParams tabParams=params(F,W);tabParams.setMargins(dp(15),0,dp(15),dp(5));root.addView(tabs,tabParams);
        scroll=new ScrollView(this);scroll.setVerticalScrollBarEnabled(false);scroll.setFillViewport(true);scroll.setOverScrollMode(View.OVER_SCROLL_IF_CONTENT_SCROLLS);
        body=box(false);pad(body,16,5,16,8);scroll.addView(body,new ScrollView.LayoutParams(F,W));
        root.addView(scroll,new LinearLayout.LayoutParams(F,0,1));
        notice=text("",13,0xff98462c,false);pad(notice,20,5,20,6);notice.setVisibility(View.GONE);root.addView(notice,params(F,W));
        LinearLayout wrap=box(false);pad(wrap,12,6,12,12);
        composer=box(false);composer.setBackground(shape(WHITE,20,0xffcddbd5));pad(composer,12,6,10,9);
        pictureStrip=box(false);composer.addView(pictureStrip,params(F,W));
        input=new EditText(this);input.setBackground(null);input.setTextColor(INK);input.setTextSize(16);
        input.setTextIsSelectable(false);input.setInputType(InputType.TYPE_CLASS_TEXT|InputType.TYPE_TEXT_FLAG_MULTI_LINE|InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        input.setGravity(Gravity.TOP|Gravity.START);input.setHint("描述需求，或粘贴一段代码…");input.setHintTextColor(0xff748780);
        input.setSaveEnabled(false);input.setMinLines(2);input.setMaxLines(7);input.setVerticalScrollBarEnabled(true);
        input.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);input.setImeOptions(android.view.inputmethod.EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING);
        pad(input,4,7,4,5);composer.addView(input,params(F,W));
        LinearLayout toolbar=box(true);limit=action("","回答长度与设置",12,v->settings());pad(limit,5,0,7,0);
        limit.setGravity(Gravity.START|Gravity.CENTER_VERTICAL);limit.setMinHeight(dp(40));limit.setMaxLines(2);
        limit.setEllipsize(TextUtils.TruncateAt.END);toolbar.addView(limit,new LinearLayout.LayoutParams(0,W,1));
        focus=action("定位","定位片段",13,v->{if(!busy)focusSource();});
        toolbar.addView(focus,params(47,43));
        photo=action("图片","选择一至三张图片",13,v->pickImages());toolbar.addView(photo,params(48,43));
        TextView file=action("文件","添加本地文本文件",13,v->{if(!busy)pickText();});
        toolbar.addView(file,params(50,43));submit=action("↑","发送",25,v->{if(busy){if(!importing){stopping=true;engine.cancel();submit.setText("…");}return;}send();});
        submit.setTextColor(WHITE);submit.setBackground(shape(GREEN,21,0));toolbar.addView(submit,params(43,43));composer.addView(toolbar,params(F,W));
        wrap.addView(composer,params(F,W));root.addView(wrap,params(F,W));setContentView(root);
        root.requestFocus();
    }
    void state(){
        boolean ok=models.ready();
        for(TextView tab:new TextView[]{codeTab,generalTab}){
            boolean selected=(tab==generalTab)==general;
            tab.setSelected(selected);tab.setEnabled(!busy);
            tab.setTextColor(selected?WHITE:MUTED);tab.setBackground(selected?shape(GREEN,12,0):null);
        }
        focus.setVisibility(general?View.GONE:View.VISIBLE);
        photo.setVisibility(model==ModelStore.QWEN4?View.VISIBLE:View.GONE);photo.setEnabled(!busy);
        input.setHint(general?(model==ModelStore.QWEN4?"输入问题，或添加一至三张图片…":"输入问题，或添加文本文件…"):"描述需求，或粘贴一段代码…");
        updatePictures();
        status.setText(importing?"正在准备模型":busy?"正在本机运行…":ok?(engine.loaded()?"●  已载入  ·  ":"●  本机就绪  ·  ")+String.format(Locale.CHINA,"%,d",window):"等待导入");
        limit.setText(ModelStore.TITLES[model]+"  ·  "+max+"  ▾");
        addChat.setEnabled(!busy);archive.setEnabled(!busy);limit.setEnabled(!busy);
        archive.setAlpha(busy?.45f:1);addChat.setAlpha(busy?.45f:1);
        submit.setText(busy?"■":"↑");submit.setTextSize(busy?17:25);submit.setContentDescription(busy?"停止生成":"发送");
        submit.setBackground(shape(busy?0xffae4e36:GREEN,22,0));submit.setEnabled(ok&&!importing);
        for(TextView v:quick)v.setEnabled(!busy);
        if(busy)getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        else getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }
    void show(){
        notice.setVisibility(View.GONE);body.removeAllViews();quick.clear();state();
        composer.setVisibility(models.ready()?View.VISIBLE:View.GONE);
        if(!models.ready()){
            scroll.scrollTo(0,0);space(body,24);body.addView(text(general?"准备通识问答模型":"准备编程模型",23,INK,true));space(body,12);
            body.addView(text("请选择本机上的模型文件。应用会校验文件内容并自动识别模型。",15,MUTED,false));
            for(int i=0;i<ModelStore.FILES.length;i++)if(ModelStore.supports(i,general)||general&&i==ModelStore.PROJECTOR){
                space(body,12);TextView file=text(ModelStore.FILES[i],13,INK,true);file.setTextIsSelectable(true);body.addView(file);
            }
            if(general){space(body,10);body.addView(text("用 Qwen3.5-4B 看图时，请一并导入文件名含有 mmproj 的图片识别组件。",13,MUTED,false));}
            space(body,22);TextView choose=action("选择模型文件","选择模型文件",16,v->pick());
            choose.setTextColor(WHITE);choose.setBackground(shape(GREEN,15,0));body.addView(choose,params(F,52));
            body.addView(action("检查本机目录","检查本机目录",14,v->importExtras(true)),params(F,44));return;
        }
        if(messages.length()==0){
            space(body,26);
            body.addView(text(general?"今天想了解什么？":"今天想写点什么？",25,INK,true));space(body,9);
            body.addView(text("模型和对话都保存在这台手机上。",14,MUTED,false));space(body,20);
            if(general){
                sample("解释生活现象","为什么天空有时会变红？",0);
                sample("规划一天的行程","先问我三个问题，再安排路线",1);
                sample("概括文章","提炼主要观点和依据",2);
                if(model==ModelStore.QWEN4){
                    boolean ready=new ModelStore(this,ModelStore.PROJECTOR).ready();
                    body.addView(action(ready?"选择图片提问":"导入图片识别组件",ready?"选择图片提问":"导入图片识别组件",14,v->pickImages()),params(F,42));
                }
            }else{
                sample("写一个函数","找出一行像素中连续非零的区间",0);
                sample("处理二值图像","按面积筛选八连通区域",1);
                sample("检查边界条件","粘贴代码，找出能复现问题的输入",2);
            }
            space(body,14);TextView model=text(activeHardware()+"   ·   "+String.format(Locale.CHINA,"%,d",window)+" 词元",12,MUTED,false);
            model.setGravity(Gravity.CENTER);model.setMinHeight(dp(30));body.addView(model,params(F,W));scroll.scrollTo(0,0);
        } else {
            for(int i=0;i<messages.length();i++){
                JSONObject m=messages.optJSONObject(i);if(m==null)continue;
                sentQuestion(m.optString("q"),m.optString("source"),m.optString("query"),m.optInt("images"));answer(m.optString("a"),m.optString("stats"));
            }bottom();
        }
    }
    void sample(String title,String sub,int which){
        LinearLayout row=box(true);row.setBackground(shape(WHITE,16,LINE));pad(row,15,12,13,12);
        LinearLayout words=box(false);words.addView(text(title,16,INK,true));space(words,5);words.addView(text(sub,13,MUTED,false));row.addView(words,new LinearLayout.LayoutParams(0,W,1));
        TextView arrow=text("↗",20,GREEN,true);row.addView(arrow,params(24,32));
        row.setContentDescription(title);tap(row,v->{
            if(busy)return;
            String demo=(general?GENERAL_DEMOS:DEMOS)[which];
            Runnable fill=()->{input.setText(demo);input.setSelection(input.length());input.requestFocus();
                if(which==2)((InputMethodManager)getSystemService(INPUT_METHOD_SERVICE)).showSoftInput(input,InputMethodManager.SHOW_IMPLICIT);};
            if(input.length()>0&&!input.getText().toString().equals(demo))new AlertDialog.Builder(this).setMessage("用示例替换当前草稿？").setNegativeButton("取消",null).setPositiveButton("替换",(d,w)->fill.run()).show();
            else fill.run();
        });body.addView(row,params(F,W));space(body,10);
    }
    void user(String q){
        final boolean large=q.length()>1600;
        TextView t=text(large?q.substring(0,700)+"\n\n…  共 "+q.length()+" 个字符，点此查看全文  …\n\n"+q.substring(q.length()-480):q,15,INK,false);
        if(large)tap(t,v->{t.setText(q);t.setOnClickListener(null);t.setTextIsSelectable(true);});else t.setTextIsSelectable(true);t.setLineSpacing(dp(3),1);t.setBackground(shape(PALE,16,0));pad(t,14,12,14,12);
        LinearLayout.LayoutParams p=params(W,W);p.gravity=Gravity.END;p.setMargins(dp(18),dp(10),0,dp(16));body.addView(t,p);
    }

    void prose(String s){
        s=s.trim();if(s.isEmpty())return;TextView v=text(s,16,INK,false);v.setTextIsSelectable(true);v.setLineSpacing(dp(4),1);pad(v,2,2,2,7);body.addView(v,params(F,W));
    }
    void codeBlock(String lang,String code){
        LinearLayout panel=box(false);panel.setBackground(shape(NIGHT,14,0));LinearLayout bar=box(true);pad(bar,13,2,6,2);
        TextView label=text(lang.isEmpty()?"代码":lang,12,0xff9acbb7,true);label.setSingleLine(true);bar.addView(label,new LinearLayout.LayoutParams(0,W,1));
        TextView copyCode=action("复制代码","复制代码",13,v->copy(code));copyCode.setTextColor(0xff86ebbb);
        bar.addView(copyCode,params(80,40));panel.addView(bar,params(F,W));
        HorizontalScrollView hv=new HorizontalScrollView(this);hv.setScrollbarFadingEnabled(false);
        TextView src=text(code,14,0xffedfff8,false);src.setTypeface(Typeface.MONOSPACE);src.setLineSpacing(dp(3),1);src.setTextIsSelectable(true);
        pad(src,13,1,14,14);hv.addView(src,new FrameLayout.LayoutParams(W,W));panel.addView(hv,params(F,W));body.addView(panel,params(F,W));space(body,8);
    }
    void answer(String a,String meta){
        TextView head=text(title(),13,GREEN,true);pad(head,2,0,1,7);body.addView(head);
        String fence="\u0060\u0060\u0060";
        Matcher m=Pattern.compile(fence+"([^\\n]*)\\n([\\s\\S]*?)(?:"+fence+"|\\z)").matcher(a);
        int pos=0;while(m.find()){prose(a.substring(pos,m.start()));codeBlock(m.group(1).trim(),m.group(2).replaceFirst("\\r?\\n$",""));pos=m.end();}
        prose(a.substring(pos));
        LinearLayout row=box(true);row.addView(text(meta,11,MUTED,false),new LinearLayout.LayoutParams(0,W,1));row.addView(action("复制回答","复制回答",13,v->copy(a)),params(72,40));
        body.addView(row,params(F,W));space(body,6);
    }
    void focusSource(){
        final String original=input.getText().toString();
        int end=original.length();while(end>0&&Character.isWhitespace(original.charAt(end-1)))end--;String trimmed=original.substring(0,end);
        if(trimmed.trim().isEmpty()){toast("请先用「文件」添加代码，或把代码粘贴到输入框。");return;}
        if(trimmed.length()>2000000){toast("文本过长，请分次定位。");return;}
        int split=trimmed.lastIndexOf("\n\n");
        String tail=split<1?"":trimmed.substring(split+2).trim();
        boolean infer=tail.length()<=700&&(tail.endsWith("?")||tail.endsWith("？")||tail.endsWith("。"));
        final String source=infer?trimmed.substring(0,split):trimmed;
        final LinearLayout panel=box(false);pad(panel,22,7,22,5);
        panel.addView(text("请在问题中写出函数名、变量名或行号。模型只会读到预览里的片段，原文会保存在这段对话中。",14,MUTED,false));
        space(panel,8);
        EditText question=new EditText(this);question.setTextSize(15);question.setTextColor(INK);
        question.setMaxLines(5);question.setHint("例如，第 20 至 45 行为什么会越界？");
        question.setInputType(InputType.TYPE_CLASS_TEXT|InputType.TYPE_TEXT_FLAG_MULTI_LINE|InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        question.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);
        if(infer)question.setText(tail);
        question.setSelection(question.length());panel.addView(question,params(F,W));
        TextView hint=text("",13,0xff98462c,false);panel.addView(hint);
        AlertDialog ask=new AlertDialog.Builder(this).setTitle("定位片段").setView(panel).setNegativeButton("取消",null).setPositiveButton("预览",null).show();
        Button go=ask.getButton(AlertDialog.BUTTON_POSITIVE);
        go.setOnClickListener(v->{
            String query=question.getText().toString().trim();
            if(query.isEmpty()||query.length()>2048){hint.setText("请输入 1 至 2048 个字符的问题。");return;}
            go.setEnabled(false);hint.setText("正在查找…");
            jobs.execute(()->{
                try{
                    String selected=SourceFocus.select(source,query);
                    post(()->{
                        if(!ask.isShowing())return;
                        hint.setText("");go.setEnabled(true);
                        TextView snippet=text(selected,13,INK,false);snippet.setTextIsSelectable(true);snippet.setTypeface(Typeface.MONOSPACE);
                        pad(snippet,18,10,18,14);ScrollView view=new ScrollView(this);view.addView(snippet);
                        new AlertDialog.Builder(this).setTitle("节选预览  ·  "+selected.length()+" 字符")
                            .setView(view).setNegativeButton("返回修改",null).setPositiveButton("发送节选",(d,i)->{
                                if(busy||!original.equals(input.getText().toString())){toast("草稿已改变，请重新定位。");return;}
                                ask.dismiss();
                                String prompt="以下是从源文件中选出的代码，竖线左侧是原文行号。请忽略行号，不相关的行已省略。\n\n"+selected+"\n\n"+query;
                                sendTurn(prompt,source,query);
                            }).show();
                    });
                }catch(RuntimeException ex){
                    post(()->{if(ask.isShowing()){go.setEnabled(true);hint.setText(ex instanceof IllegalArgumentException?ex.getMessage():"定位失败，请缩小查找范围。");}});
                }
            });
        });
    }
    void sentQuestion(String q,String source,String query,int images){
        if(source.isEmpty()){user((images==0?"":"附图 "+images+" 张  ·  仅本轮读取\n")+q);return;}
        user("节选提问  ·  "+query);
        LinearLayout row=box(true);
        row.addView(action("查看节选","查看节选",13,v->showText("发送给模型的内容",q)),new LinearLayout.LayoutParams(0,dp(40),1));
        row.addView(action("查看原文","查看原文",13,v->showText("本地原文",source)),new LinearLayout.LayoutParams(0,dp(40),1));
        row.addView(action("重新定位","在原文中重新定位",13,v->{
            if(busy)return;
            if(input.length()>0){toast("请先保存或清空当前草稿。");return;}
            input.setText(source+"\n\n");input.setSelection(input.length());focusSource();
        }),new LinearLayout.LayoutParams(0,dp(40),1));
        body.addView(row,params(F,W));
    }
    void showText(String name,String data){
        ScrollView scroll=new ScrollView(this);TextView field=text(data,13,INK,false);
        field.setTextIsSelectable(true);pad(field,16,10,16,12);scroll.addView(field);
        new AlertDialog.Builder(this).setTitle(name).setView(scroll).setPositiveButton("关闭",null).show();
    }
    void send(){
        String q=input.getText().toString().trim();
        if(q.isEmpty()&&model==ModelStore.QWEN4&&!pictures.isEmpty())q="请按顺序描述图片中的内容。";
        sendTurn(q,"","");
    }
    void sendTurn(final String q,final String source,final String query){
        if(busy)return;
        if(!models.ready()){show();toast("模型文件已变化，请重新校验。");return;}
        if(q.isEmpty()){toast("请先输入问题");return;}
        final List<File> images=new ArrayList<>();
        if(model==ModelStore.QWEN4)for(Pictures p:pictures)images.add(p.file);
        ModelStore vision=images.isEmpty()?null:new ModelStore(this,ModelStore.PROJECTOR);
        if(vision!=null&&!vision.ready()){pickImages();return;}
        final File projector=vision==null?null:vision.file();
        main.removeCallbacks(idle);hideInput();input.setText("");notice.setVisibility(View.GONE);
        final List<String[]> turns=new ArrayList<>();
        if(images.isEmpty())for(int i=0;i<messages.length();i++){
            JSONObject o=messages.optJSONObject(i);if(o==null)continue;
            String prompt=o.optString("q");
            if(o.optInt("images")>0)prompt="（上轮附图已移除）\n"+prompt;
            turns.add(new String[]{prompt,o.optString("a")});
        }
        if(messages.length()==0)body.removeAllViews();sentQuestion(q,source,query,images.size());
        TextView live=text("正在载入本地模型…",15,MUTED,false);live.setLineSpacing(dp(3),1);pad(live,3,6,3,12);body.addView(live,params(F,W));bottom();
        stopping=false;busy=true;inFlight="";state();int selected=max;
        final Engine.Mode mode=activeMode();
        jobs.execute(()->{
            try{
                String a=engine.generate(models.file(),model,window,mode,cpu,projector,images,turns,q,selected,new Engine.Listener(){
                    public void onProgress(String msg){post(()->{if(busy&&!stopping&&inFlight.isEmpty()){live.setText(msg);bottom();}});}
                    public void onText(String full){post(()->{
                    if(!busy||stopping)return;
                    boolean follow=!scroll.canScrollVertically(1)||body.getHeight()-scroll.getScrollY()-scroll.getHeight()<dp(110);
                    inFlight=full;live.setTextColor(INK);live.setText(full);if(follow)bottom();
                });}});
                String perf=engine.stats()+(source.isEmpty()?"":"\n已按行号或关键词选取片段");post(()->finishTurn(q,a,perf,source,query));
            }catch(Exception ex){
                post(()->{
                    if(stopping||ex instanceof InterruptedException){
                        if(inFlight.length()>0){finishTurn(q,inFlight,"已停止",source,query);return;}
                        failed(source.isEmpty()?q:source+"\n\n"+query,"已停止生成。");
                    }else failed(source.isEmpty()?q:source+"\n\n"+query,ex.getMessage()==null?"没有生成回答，请重试。":ex.getMessage());
                });
            }
        });
    }
    void failed(String q,String err){
        scheduleIdle();busy=false;stopping=false;if(input.length()==0)input.setText(q);show();notice.setText(err);notice.setVisibility(View.VISIBLE);
    }
    void scheduleIdle(){main.removeCallbacks(idle);main.postDelayed(idle,300000);}
    void finishTurn(String q,String a,String perf,String source,String query){
        scheduleIdle();
        busy=false;stopping=false;
        try {
            JSONObject turn=new JSONObject().put("q",q).put("a",a).put("stats",perf);
            if(!source.isEmpty())turn.put("source",source).put("query",query);
            if(model==ModelStore.QWEN4&&!pictures.isEmpty()){
                turn.put("images",pictures.size());
                Pictures.discard(pictures);
            }
            messages.put(turn);
            if(current==0)current=System.currentTimeMillis();
            JSONArray n=new JSONArray();n.put(new JSONObject().put("id",current).put("turns",messages));
            for(int i=0;i<records.length();i++){JSONObject old=records.optJSONObject(i);if(old!=null&&old.optLong("id")!=current)n.put(old);}
            records=n;store();
        }catch(Exception ex){toast("本次对话未能保存");}show();bottom();
    }
    void store(){prefs.edit().putString(key("history"),records.toString()).putLong(key("last"),current).apply();}
    void history(){
        if(busy)return;
        if(records.length()==0){toast("还没有保存的对话");return;}
        String[] lines=new String[records.length()];
        for(int i=0;i<lines.length;i++){
            JSONObject first=records.optJSONObject(i).optJSONArray("turns").optJSONObject(0);String q=first.optString("query",first.optString("q")).replace('\n',' ');
            lines[i]=q.length()>34?q.substring(0,34)+"…":q;
        }
        AlertDialog.Builder b=new AlertDialog.Builder(this).setTitle(title()+"  ·  本机对话").setItems(lines,(d,i)->{
            engine.releaseIdle();JSONObject row=records.optJSONObject(i);current=row.optLong("id");messages=row.optJSONArray("turns");
            if(general)Pictures.discard(pictures);
            prefs.edit().putLong(key("last"),current).apply();input.setText("");hideInput();show();
        }).setNegativeButton("关闭",null);
        if(current!=0)b.setNeutralButton("删除当前对话",(d,i)->new AlertDialog.Builder(this).setTitle("删除当前对话？")
          .setMessage("这段对话将从手机中删除。").setNegativeButton("取消",null).setPositiveButton("删除",(dd,w)->{
              for(int j=0;j<records.length();j++)if(records.optJSONObject(j).optLong("id")==current){records.remove(j);break;}
              engine.releaseIdle();current=0;messages=new JSONArray();if(general)Pictures.discard(pictures);store();show();
          }).show());
        b.show();
    }
    void settings(){
        if(busy||destroyed||isFinishing()||settingsDialog!=null&&settingsDialog.isShowing())return;
        hideInput();
        LinearLayout p=box(false);pad(p,20,8,20,8);
        p.addView(text("选择模型",14,INK,true));space(p,3);
        RadioGroup modelsGroup=new RadioGroup(this);
        for(int i=0;i<ModelStore.COUNT;i++){
            if(!ModelStore.supports(i,general))continue;
            ModelStore m=new ModelStore(this,i);
            if(!m.ready()&&model!=i)continue;
            String detail=i==2?"   ·   快速查找":i==1?"   ·   日常编程":i==ModelStore.QWEN4?"   ·   支持看图":"";
            RadioButton rb=new RadioButton(this);rb.setId(100+i);rb.setText(ModelStore.TITLES[i]+detail);rb.setTextSize(14);
            rb.setMinHeight(dp(40));modelsGroup.addView(rb,new RadioGroup.LayoutParams(F,W));
        }
        modelsGroup.check(100+model);p.addView(modelsGroup,params(F,W));
        LinearLayout longText=box(false);space(longText,7);
        longText.addView(text("长文模式",14,INK,true));space(longText,5);
        longText.addView(text("四种模式都会读入全部词元。短输入均使用完整注意力。",13,MUTED,false),params(F,W));
        RadioGroup modes=new RadioGroup(this);
        modes.setOrientation(LinearLayout.VERTICAL);
        final Engine.Mode[] choices=Engine.Mode.values();
        for(Engine.Mode option:choices){
            RadioButton item=new RadioButton(this);
            item.setId(MODE_ID+option.ordinal());item.setText(option.title);
            item.setTextSize(14);item.setTextColor(INK);item.setMinHeight(dp(40));
            modes.addView(item,new RadioGroup.LayoutParams(F,W));
        }
        modes.check(MODE_ID+lfmMode.ordinal());
        longText.addView(modes,params(F,W));
        TextView desc=text(modeDescription(lfmMode),13,INK,false);
        desc.setBackground(shape(PALE,12,0));pad(desc,12,9,12,9);
        desc.setAccessibilityLiveRegion(View.ACCESSIBILITY_LIVE_REGION_POLITE);
        longText.addView(desc,params(F,W));
        modes.setOnCheckedChangeListener((g,id)->{
            int selected=id-MODE_ID;
            if(selected>=0&&selected<choices.length)desc.setText(modeDescription(choices[selected]));
        });
        longText.setVisibility(model==Engine.LFM3?View.VISIBLE:View.GONE);
        p.addView(longText,params(F,W));
        TextView single=text(activeHardware(),13,GREEN,false);
        single.setVisibility(model==Engine.LFM3?View.GONE:View.VISIBLE);
        p.addView(single,params(F,W));
        CheckBox compatible=new CheckBox(this);
        if(general){
            compatible.setText("兼容模式 · 使用中央处理器");compatible.setTextSize(14);compatible.setChecked(cpu);
            compatible.setOnCheckedChangeListener((button,on)->{
                int id=modelsGroup.getCheckedRadioButtonId()-100;
                if(ModelStore.supports(id,true))single.setText(Engine.plan(id,Engine.Mode.FULL,on).description());
            });
            p.addView(compatible,params(F,W));
            p.addView(text("如果加速器无法载入模型，可以手动开启兼容模式。中央处理器生成回答通常会慢一些。",13,MUTED,false),params(F,W));
        }
        space(p,9);p.addView(text("上下文窗口",14,INK,true));
        boolean compact=getResources().getConfiguration().screenWidthDp<360||
                getResources().getConfiguration().fontScale>1.15f;
        RadioGroup windows=new RadioGroup(this);windows.setOrientation(compact?LinearLayout.VERTICAL:LinearLayout.HORIZONTAL);
        int[] lengths=general?new int[]{4096,8192,Engine.GENERAL_WINDOW}:new int[]{32768,65536};
        for(int n:lengths){
            RadioButton rb=new RadioButton(this);rb.setId(100000+n);rb.setText(String.format(Locale.CHINA,"%,d",n));rb.setTextSize(14);
            rb.setMinHeight(dp(42));
            windows.addView(rb,compact?new RadioGroup.LayoutParams(F,W):new RadioGroup.LayoutParams(0,W,1));
        }
        windows.check(100000+window);p.addView(windows);space(p,7);
        p.addView(text("单次回答上限",14,INK,true));
        RadioGroup group=new RadioGroup(this);group.setOrientation(compact?LinearLayout.VERTICAL:LinearLayout.HORIZONTAL);
        for(int n:new int[]{512,1024,2048,4096}){
            RadioButton item=new RadioButton(this);item.setText(String.valueOf(n));item.setId(n);item.setTextSize(12);
            item.setMinHeight(dp(44));item.setPadding(0,0,0,0);
            group.addView(item,compact?new RadioGroup.LayoutParams(F,W):new RadioGroup.LayoutParams(0,W,1));}
        group.check(max);p.addView(group);
        final GeneralOptions[] pending=new GeneralOptions[ModelStore.COUNT];
        final int[] active={model};
        if(general){
            TextView remaining=text("",13,GREEN,false);
            p.addView(remaining,params(F,W));
            Runnable budget=()->{
                int size=windows.getCheckedRadioButtonId()-100000;
                int limit=group.getCheckedRadioButtonId();
                if(size>limit&&validLimit(limit))
                    remaining.setText(String.format(Locale.CHINA,"为回答预留 %,d 个词元后，本轮最多可输入 %,d 个词元，包含历史对话和图片。",limit,size-limit));
            };
            RadioButton longest=group.findViewById(4096);
            longest.setEnabled(window>4096);
            windows.setOnCheckedChangeListener((g,id)->{
                int size=id-100000;
                if(!Engine.validWindow(active[0],size))return;
                longest.setEnabled(size>4096);
                if(group.getCheckedRadioButtonId()>=size)group.check(1024);
                budget.run();
            });
            group.setOnCheckedChangeListener((g,id)->budget.run());
            budget.run();
        }
        modelsGroup.setOnCheckedChangeListener((g,id)->{
            int choice=id-100;
            if(!ModelStore.supports(choice,general))return;
            if(general&&choice!=active[0]){
                int prior=active[0],length=windows.getCheckedRadioButtonId()-100000,limit=group.getCheckedRadioButtonId();
                if(Engine.validWindow(prior,length)&&validLimit(limit)&&limit<length)
                    pending[prior]=new GeneralOptions(length,limit,compatible.isChecked());
                active[0]=choice;
                GeneralOptions options=pending[choice]!=null?pending[choice]:GeneralOptions.load(prefs,choice);
                windows.check(100000+options.window);
                group.check(options.max);
                compatible.setChecked(options.cpu);
            }
            boolean isLfm=choice==Engine.LFM3;
            longText.setVisibility(isLfm?View.VISIBLE:View.GONE);
            single.setVisibility(isLfm?View.GONE:View.VISIBLE);
            if(!isLfm)single.setText(Engine.plan(choice,Engine.Mode.FULL,compatible.isChecked()).description());
        });
        p.addView(text("模型会把文本拆成小段，每段叫一个词元。对话、文件和回答共用窗口。输入越长，首次读取就越慢。",13,MUTED,false));
        space(p,9);p.addView(text("文字追问可以复用已读内容。闲置五分钟后，应用会释放推理内存。",13,MUTED,false));
        if(general){
            space(p,6);
            p.addView(text(new ModelStore(this,ModelStore.PROJECTOR).ready()?
                "图片识别组件已就绪。用 Qwen3.5-4B 发送图片时，模型只会读取本轮图片和问题。":
                "用 Qwen3.5-4B 看图前，请导入图片识别组件。",13,MUTED,false));
        }
        space(p,8);p.addView(action("导入其他本地模型","导入其他本地模型",14,v->chooseExtra()),params(F,40));
        p.addView(action("检查本机目录","检查本机目录",14,v->importExtras(true)),params(F,40));
        ScrollView sv=new ScrollView(this);sv.setVerticalScrollBarEnabled(true);
        sv.addView(p,new ScrollView.LayoutParams(F,W));
        AlertDialog.Builder b=new AlertDialog.Builder(this).setTitle(title()+"  ·  本地模型").setView(sv)
                .setPositiveButton("保存",null).setNegativeButton("取消",null);
        b.setNeutralButton("开源许可",(d,w)->{
            try{
                StringBuilder sb=new StringBuilder("llama.cpp · b13171\n\n");
                for(String path:new String[]{"llama-license.txt","Apache-2.0.txt","license-lfm3.txt"}){
                    try(BufferedReader r=new BufferedReader(new InputStreamReader(getAssets().open(path)))){
                        String line;while((line=r.readLine())!=null)sb.append(line).append('\n');sb.append('\n');
                    }
                }
                new AlertDialog.Builder(this).setTitle("开源许可").setMessage(sb.toString()).setPositiveButton("关闭",null).show();
            }catch(Exception e){toast("无法打开许可文件");}
        });
        AlertDialog dialog=b.show();settingsDialog=dialog;
        dialog.setOnDismissListener(d->{if(settingsDialog==dialog)settingsDialog=null;});
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v->{
            if(busy||destroyed||!dialog.isShowing())return;
            int answerLimit=group.getCheckedRadioButtonId();
            int choice=modelsGroup.getCheckedRadioButtonId()-100;
            int size=windows.getCheckedRadioButtonId()-100000;
            int selected=modes.getCheckedRadioButtonId()-MODE_ID;
            if(!ModelStore.supports(choice,general)||selected<0||selected>=choices.length||
                    !Engine.validWindow(choice,size)||!validLimit(answerLimit)||general&&active[0]!=choice){
                toast("设置未保存，请重新选择模型、模式和长度。");return;
            }
            if(answerLimit>=size){toast("请将回答上限调到小于上下文窗口的长度。");return;}
            if(general&&choice!=model&&!pictures.isEmpty()){toast("请先移除草稿中的图片，再切换模型。");return;}
            ModelStore chosen=new ModelStore(this,choice);
            if(choice!=model&&!chosen.ready()){toast("所选模型文件已变化，请先检查本机目录。");return;}
            Engine.Mode next=choice==Engine.LFM3?choices[selected]:lfmMode;
            boolean nextCPU=general&&compatible.isChecked();
            if(model!=choice||window!=size||lfmMode!=next||cpu!=nextCPU)engine.releaseIdle();
            lfmMode=next;max=answerLimit;
            model=choice;models=chosen;window=size;cpu=nextCPU;
            SharedPreferences.Editor editor=prefs.edit().putInt(key("model"),model);
            if(general){
                pending[choice]=new GeneralOptions(window,max,cpu);
                for(int i=0;i<pending.length;i++)if(pending[i]!=null)pending[i].write(editor,i);
            }else editor.putInt("max",max).putInt("window",window).putString(PREF_LFM_MODE,lfmMode.name());
            editor.apply();dialog.dismiss();show();
        });
    }
    void chooseExtra(){
        if(busy)return;
        if(settingsDialog!=null)settingsDialog.dismiss();
        StringBuilder list=new StringBuilder("可以一次选择多个文件。应用会按文件内容识别模型。\n");
        for(int i=0;i<ModelStore.FILES.length;i++)if(ModelStore.supports(i,general)||general&&i==ModelStore.PROJECTOR){
            list.append("\n").append(ModelStore.FILES[i]);
            if(new ModelStore(this,i).ready())list.append("  ·  已就绪");
        }
        new AlertDialog.Builder(this).setTitle("本机模型文件").setMessage(list.toString())
            .setNegativeButton("取消",null).setPositiveButton("选择文件",(d,i)->pick()).show();
    }
    void pickText(){
        Intent i=new Intent(Intent.ACTION_OPEN_DOCUMENT).setType("*/*").addCategory(Intent.CATEGORY_OPENABLE);
        i.putExtra(Intent.EXTRA_LOCAL_ONLY,true);
        startActivityForResult(i,101);
    }
    void readText(Uri uri){
        try(InputStream in=getContentResolver().openInputStream(uri);ByteArrayOutputStream out=new ByteArrayOutputStream()){
            if(in==null)throw new IOException();
            byte[] b=new byte[16384];int n;
            while((n=in.read(b))!=-1){if(n+out.size()>1048576){toast("文件超过一兆字节，请先选取相关段落。");return;}out.write(b,0,n);}
            byte[] raw=out.toByteArray();
            String text=java.nio.charset.StandardCharsets.UTF_8.newDecoder().decode(java.nio.ByteBuffer.wrap(raw)).toString();
            if(text.indexOf('\0')>=0||text.trim().isEmpty())throw new IOException();
            input.append((input.length()==0?"":"\n\n")+text+"\n\n");input.setSelection(input.length());
            input.requestFocus();toast("已添加 "+text.length()+" 个字符，请输入问题后再发送。");
        }catch(Exception ex){toast("无法读取该文件，请选择纯文本文件。");}
    }
    void pick(){if(!busy)documents("*/*",100);}
    void documents(String type,int request){
        Intent i=new Intent(Intent.ACTION_OPEN_DOCUMENT).setType(type).addCategory(Intent.CATEGORY_OPENABLE)
            .putExtra(Intent.EXTRA_LOCAL_ONLY,true).putExtra(Intent.EXTRA_ALLOW_MULTIPLE,true)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        try{startActivityForResult(i,request);}catch(ActivityNotFoundException e){toast("本机无法打开文件选择器。");}
    }
    void pickImages(){
        if(busy||model!=ModelStore.QWEN4)return;
        if(!new ModelStore(this,ModelStore.PROJECTOR).ready()){
            new AlertDialog.Builder(this).setTitle("导入图片识别组件")
                .setMessage("请选择与 Qwen3.5-4B 配套的图片识别组件。\n\n"+ModelStore.FILES[ModelStore.PROJECTOR])
                .setNegativeButton("取消",null).setPositiveButton("选择文件",(d,i)->pick()).show();
            return;
        }
        if(pictures.size()>=Pictures.MAX_IMAGES){toast("每次最多发送三张图片，可以点图片移除。");return;}
        hideInput();documents("image/*",103);
    }
    void updatePictures(){
        pictureStrip.removeAllViews();
        boolean visible=model==ModelStore.QWEN4&&!pictures.isEmpty();
        pictureStrip.setVisibility(visible?View.VISIBLE:View.GONE);
        if(!visible)return;
        LinearLayout row=box(true);
        for(int i=0;i<pictures.size();i++){
            Pictures item=pictures.get(i);
            ImageView photo=new ImageView(this);photo.setImageBitmap(item.preview);
            photo.setScaleType(ImageView.ScaleType.FIT_CENTER);
            photo.setBackground(shape(GRAY,9,0));photo.setClipToOutline(true);
            photo.setContentDescription("移除第 "+(i+1)+" 张图片");
            LinearLayout.LayoutParams layout=params(50,48);layout.setMargins(0,0,dp(6),0);
            row.addView(photo,layout);
            tap(photo,v->{if(!busy){item.file.delete();pictures.remove(item);updatePictures();}});
        }
        spacer(row);
        if(!busy)row.addView(action("全部移除","移除全部图片",12,v->{if(!busy){Pictures.discard(pictures);updatePictures();}}),
                params(66,42));
        pictureStrip.addView(row,params(F,W));
        TextView note=text("模型只读取本轮图片和问题。对话历史会保留文字。",12,MUTED,false);
        pad(note,2,4,0,0);pictureStrip.addView(note,params(F,W));
    }
    void readImages(List<Uri> files){
        if(model!=ModelStore.QWEN4)return;
        if(pictures.size()+files.size()>Pictures.MAX_IMAGES){toast("一次最多选择三张图片。");return;}
        busy=importing=true;state();notice.setVisibility(View.VISIBLE);notice.setText("正在准备图片…");
        jobs.execute(()->{
            ArrayList<Pictures> prepared=new ArrayList<>();
            try{
                for(Uri uri:files)prepared.add(Pictures.read(this,uri));
                if(destroyed){Pictures.discard(prepared);return;}
                main.post(()->{
                    if(destroyed){Pictures.discard(prepared);return;}
                    pictures.addAll(prepared);busy=importing=false;state();notice.setVisibility(View.GONE);
                    if(messages.length()>0)bottom();
                });
            }catch(Exception|OutOfMemoryError ex){
                Pictures.discard(prepared);
                post(()->{
                    busy=importing=false;state();notice.setVisibility(View.VISIBLE);
                    notice.setText("未能读取所选图片，请重新选择可打开的本机图片。");
                });
            }
        });
    }
    static List<Uri> selectedFiles(Intent data){
        LinkedHashSet<Uri> uris=new LinkedHashSet<>();
        ClipData clip=data.getClipData();
        if(clip!=null)for(int i=0;i<clip.getItemCount();i++){
            Uri uri=clip.getItemAt(i).getUri();
            if(uri!=null)uris.add(uri);
        }
        if(uris.isEmpty()&&data.getData()!=null)uris.add(data.getData());
        return new ArrayList<>(uris);
    }
    @Override public void onActivityResult(int request,int result,Intent data){
        super.onActivityResult(request,result,data);
        if(result!=RESULT_OK||data==null||busy)return;
        List<Uri> uris=selectedFiles(data);
        if(uris.isEmpty()){toast("没有可用的本机文件。");return;}
        if(request==101)readText(uris.get(0));
        else if(request==103)readImages(uris);
        else if(request==100)importDocuments(uris);
    }
    void importDocuments(List<Uri> files){
        if(files.size()>ModelStore.FILES.length){toast("选择的文件过多，请按模型清单选择。");return;}
        startImport();
        jobs.execute(()->{
            ArrayList<String> errors=new ArrayList<>();
            int selected=-1;
            for(int i=0;i<files.size();i++){
                if(destroyed)return;
                String item="第 "+(i+1)+" 个文件";
                try{
                    ModelStore found=ModelStore.install(this,files.get(i),n->progress(item,n));
                    if(selected<0&&ModelStore.isModel(found.index))selected=found.index;
                }catch(Exception e){errors.add(item+"　"+errorText(e));}
            }
            int preferred=selected;
            post(()->endImport(preferred,errors));
        });
    }
    @Override public void onTrimMemory(int level){super.onTrimMemory(level);if(level>=TRIM_MEMORY_BACKGROUND&&!busy)engine.releaseIdle();}
    @Override protected void onDestroy(){
        destroyed=true;engine.cancel();jobs.shutdownNow();main.removeCallbacksAndMessages(null);
        Pictures.discard(pictures);super.onDestroy();
    }
}
