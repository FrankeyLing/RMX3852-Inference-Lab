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

public final class MainActivity extends Activity {
    static final int BG=0xfff5f7f6, INK=0xff142b27, MUTED=0xff536c65, GREEN=0xff006b54,
        LINE=0xffdce6e1, PALE=0xffddf3e8, WHITE=0xffffffff, NIGHT=0xff132825, GRAY=0xffe9efec;
    int window=65536;
    int model=0;
    private static final String TITLE="本地对话";
    private ChatStore chats;
    private DevicePanel devicePanel;
    private boolean visible;
    private Engine.Mode mode=Engine.Mode.FULL;
    private AlertDialog settingsDialog;
    private AlertDialog passwordDialog;
    private DebugAccess debugAccess;
    private boolean debugLimits;
    private boolean cpu,thinking;
    private int budget=ChatStore.DEFAULT_BUDGET;
    private String effort="on";
    private final ArrayList<Pictures> pictures=new ArrayList<>();
    private LinearLayout pictureStrip;
    private TextView focus,photo;
    String activeHardware(){
        return Engine.plan(model,mode,cpu).description()+"  ·  "+mode.title+(thinking?"  ·  思考 "+budget:"");
    }

    static final String[] DEMOS={
        "用纯 Python 从头实现函数 runs(row)。输入是一维整数列表。返回每段连续非零像素的 (起点, 终点) 下标元组列表，两个端点都包含，从 0 开始编号。例如 [1,0,2,3] 返回 [(0,0),(2,3)]，空列表返回 []。只输出函数代码。",
        "用纯 Python 写函数 areas(mask, lo, hi)。mask 是只含 0 和 1 的矩形二维列表。找出所有由 1 组成的八连通区域，斜对角也相连。返回面积在闭区间 [lo, hi] 内的各区域面积，按降序排列，保留重复值。空图返回空列表。不能修改输入，不能用递归。只输出函数代码，不用第三方库。用列表作为显式栈，每次把像素压栈时立即标记为已访问。函数体内只写循环，不得调用自身或定义递归函数。要能处理一行连续的 2048 个 1。",
        "请用中文解释下列代码，说明可能出错的边界条件，并给出一组能复现问题的测试输入。\n\n",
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
    JSONArray messages=new JSONArray();
    long current=0;
    int max=1024;
    boolean busy=false,importing=false,stopping=false;
    volatile boolean destroyed=false;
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
    static List<ChatStore.Legacy> readOld(String serialized) throws JSONException {
        JSONArray list=new JSONArray(serialized);
        List<ChatStore.Legacy> rows=new ArrayList<>();
        for(int i=0;i<list.length();i++){
            JSONObject row=list.getJSONObject(i);
            JSONArray turns=row.getJSONArray("turns");
            rows.add(new ChatStore.Legacy(row.getLong("id"),turns.toString(),row.toString()));
        }
        return rows;
    }
    void use(ChatStore.Options options){
        if(model!=options.model||window!=options.window||mode!=options.mode||cpu!=options.cpu||debugLimits!=options.debug||
                thinking!=options.thinking||budget!=options.budget||!effort.equals(options.effort))engine.releaseIdle();
        model=options.model;window=options.window;max=options.limit;mode=options.mode;cpu=options.cpu;
        thinking=options.thinking;budget=options.budget;effort=options.effort;debugLimits=options.debug;
        models=new ModelStore(this,model);
    }
    void availableModel(int preferred){
        int choice=ModelStore.isModel(preferred)?preferred:chats.selected();
        if(!ModelStore.included(this,choice))choice=0;
        if(!pictures.isEmpty())choice=model;
        else if(!new ModelStore(this,choice).ready()){
            for(int i=0;i<ModelStore.COUNT;i++){
                if(ModelStore.isModel(i)&&new ModelStore(this,i).ready()){choice=i;break;}
            }
        }
        use(chats.options(choice,debugLimits));
    }
    void newConversation(){
        if(busy)return;
        engine.releaseIdle();current=0;messages=new JSONArray();input.setText("");
        Pictures.discard(pictures);
        chats.select(0,model);hideInput();show();
    }
    @Override public void onCreate(Bundle b){
        super.onCreate(b);
        engine=new Engine(this);
        TextView loading=text("正在打开本机对话…",15,MUTED,false);
        loading.setGravity(Gravity.CENTER);loading.setBackgroundColor(BG);setContentView(loading);
        jobs.execute(()->{
            try{
                try{debugAccess=DebugAccess.read(getAssets().open("limits.bin"));}
                catch(IOException unavailable){debugAccess=null;}
                ChatStore db=ChatStore.open(getSharedPreferences(ChatStore.FILE,MODE_PRIVATE),MainActivity::readOld);
                long last=db.last();
                JSONArray restored=new JSONArray(db.turns(last));
                post(()->{
                    chats=db;current=last;messages=restored;
                    availableModel(chats.selected());build();show();importExtras(false);
                });
            }catch(Exception ex){
                post(()->{
                    loading.setText("无法打开本机对话。请检查存储空间后重新打开应用。");
                    pad(loading,24,0,24,0);
                });
            }
            Pictures.clearOld(this);
        });
    }
    void importExtras(boolean manual){
        if(busy)return;
        ArrayList<ModelStore> waiting=new ArrayList<>();
        for(int j=0;j<ModelStore.FILES.length;j++){
            if(!ModelStore.checkOnImport(j,manual)||!ModelStore.included(this,j))continue;
            ModelStore candidate=new ModelStore(this,j);
            if(!candidate.pieceReady()&&candidate.hasStaged())waiting.add(candidate);
        }
        if(waiting.isEmpty()){if(manual)toast("本机目录中没有待校验的完整文件。");return;}
        if(settingsDialog!=null)settingsDialog.dismiss();
        startImport();
        jobs.execute(()->{
            ArrayList<String> errors=new ArrayList<>();
            for(ModelStore entry:waiting){
                if(destroyed)return;
                String name=ModelStore.label(entry.index);
                try{entry.verifyStaged(n->progress(name,n));}
                catch(Exception e){errors.add(name+"　"+errorText(e));}
            }
            boolean split=false;
            for(ModelStore entry:waiting)split|=ModelStore.shard(entry.index);
            completeImport(-1,split,false,errors);
        });
    }
    void completeImport(int selected,boolean split,boolean fromPicker,List<String> errors){
        if(split){
            ModelStore pair=new ModelStore(this,ModelStore.FLASH);
            if(!pair.ready()){
                String name=ModelStore.FILES[pair.pieceReady()?ModelStore.TABLE:ModelStore.FLASH];
                errors.add("千问 4 原版的两份分片必须都通过校验。请补充或重新校验 "+name+"。");
            }else if(fromPicker&&selected<0)selected=ModelStore.FLASH;
        }
        final int preferred=selected;
        post(()->endImport(preferred,errors));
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
        if(ModelStore.isModel(preferred)&&pictures.isEmpty())chats.select(current,preferred);
        availableModel(chats.selected());show();
        if(!errors.isEmpty()){
            new AlertDialog.Builder(this).setTitle("部分文件未能导入").setMessage(TextUtils.join("\n\n",errors))
                    .setPositiveButton("关闭",null).show();
        }else toast("文件校验通过，已可在本机使用。");
    }
    void build(){
        root=box(false);root.setBackgroundColor(BG);root.setFocusableInTouchMode(true);
        LinearLayout bar=box(true);pad(bar,16,6,10,6);
        ImageView mark=new ImageView(this);mark.setImageResource(R.drawable.mark);mark.setBackground(shape(0xff093e38,11,0));bar.addView(mark,params(36,36));
        LinearLayout name=box(false);pad(name,11,1,0,1);name.addView(text(TITLE+"  ▾",16,INK,true));
        status=text("",11,GREEN,true);name.addView(status);bar.addView(name,new LinearLayout.LayoutParams(0,W,1));
        tap(name,v->settings());name.setContentDescription("模型设置");
        archive=action("历史","历史记录",14,v->history());bar.addView(archive,params(48,46));
        addChat=action("＋","新对话",24,v->newConversation());
        addChat.setBackground(shape(GRAY,12,0));bar.addView(addChat,params(40,40));bar.setMinimumHeight(dp(58));root.addView(bar,params(F,W));
        devicePanel=new DevicePanel(this);
        if(visible)devicePanel.start();
        scroll=new ScrollView(this);scroll.setVerticalScrollBarEnabled(false);scroll.setFillViewport(true);scroll.setOverScrollMode(View.OVER_SCROLL_IF_CONTENT_SCROLLS);
        body=box(false);pad(body,16,5,16,8);scroll.addView(body,new ScrollView.LayoutParams(F,W));
        root.addView(scroll,new LinearLayout.LayoutParams(F,0,1));
        notice=text("",13,0xff98462c,false);pad(notice,20,5,20,6);notice.setVisibility(View.GONE);root.addView(notice,params(F,W));
        LinearLayout wrap=box(false);pad(wrap,12,6,12,12);
        composer=box(false);composer.setBackground(shape(WHITE,20,0xffcddbd5));pad(composer,12,6,10,9);
        pictureStrip=box(false);composer.addView(pictureStrip,params(F,W));
        input=new EditText(this);input.setBackground(null);input.setTextColor(INK);input.setTextSize(16);
        input.setOnFocusChangeListener((v,hasFocus)->{if(hasFocus)devicePanel.compact();});
        input.setTextIsSelectable(false);input.setInputType(InputType.TYPE_CLASS_TEXT|InputType.TYPE_TEXT_FLAG_MULTI_LINE|InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        input.setGravity(Gravity.TOP|Gravity.START);input.setHint("描述需求，或粘贴一段代码…");input.setHintTextColor(0xff748780);
        input.setSaveEnabled(false);input.setMinLines(2);input.setMaxLines(7);input.setVerticalScrollBarEnabled(true);
        input.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);input.setImeOptions(android.view.inputmethod.EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING);
        pad(input,4,7,4,5);composer.addView(input,params(F,W));
        LinearLayout toolbar=box(true);limit=action("","正文上限与设置",12,v->settings());pad(limit,5,0,7,0);
        limit.setGravity(Gravity.START|Gravity.CENTER_VERTICAL);limit.setMinHeight(dp(40));
        toolbar.addView(limit,new LinearLayout.LayoutParams(0,W,1));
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
        focus.setEnabled(!busy);
        boolean visual=ModelStore.supportsImages(model);
        photo.setVisibility(visual?View.VISIBLE:View.GONE);photo.setEnabled(!busy);
        input.setHint(visual?"输入问题，或添加一至三张图片…":"输入问题，或添加本机文本文件…");
        updatePictures();
        String label=importing?"正在准备模型":busy?"正在本机运行…":ok?(engine.loaded()?"●  已载入  ·  ":"●  本机就绪  ·  ")+String.format(Locale.CHINA,"%,d",window):"等待导入";
        status.setText(debugLimits?"调试  ·  "+label.replace("●  ",""):label);
        status.setTextColor(debugLimits?0xff954617:GREEN);
        limit.setText(ModelStore.label(model)+"  ·  正文 "+max+"  ▾");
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
        if(!models.ready()&&messages.length()==0){
            scroll.scrollTo(0,0);space(body,24);body.addView(text("准备本地模型",23,INK,true));space(body,12);
            body.addView(text("请选择本机上的模型文件。应用会校验文件内容并自动识别模型。",15,MUTED,false));
            for(int i=0;i<ModelStore.FILES.length;i++)if(ModelStore.included(this,i)){
                space(body,12);TextView file=text(ModelStore.FILES[i],13,INK,true);file.setTextIsSelectable(true);body.addView(file);
            }
            space(body,10);body.addView(text("看图时，请一并导入所选模型配套的图片识别组件。",13,MUTED,false));
            space(body,22);TextView choose=action("选择模型文件","选择模型文件",16,v->pick());
            choose.setTextColor(WHITE);choose.setBackground(shape(GREEN,15,0));body.addView(choose,params(F,52));
            body.addView(action("检查本机目录","检查本机目录",14,v->importExtras(true)),params(F,44));return;
        }
        if(messages.length()==0){
            space(body,26);
            body.addView(text("今天想聊什么？",25,INK,true));space(body,9);
            body.addView(text("模型和对话都保存在这台手机上。",14,MUTED,false));space(body,20);
            sample("解释生活现象","为什么天空有时会变红？",3);
            sample("写一个函数","找出一行像素中连续非零的区间",0);
            sample("概括文章","提炼主要观点和依据",5);
            if(ModelStore.supportsImages(model)){
                boolean ready=new ModelStore(this,ModelStore.projectorFor(model)).ready();
                String title=ready?"选择图片提问":"导入图片识别组件";
                body.addView(action(title,title,14,v->pickImages()),params(F,42));
            }
            sample("检查边界条件","粘贴代码，找出能复现问题的输入",2);
            sample("规划一天的行程","先问我三个问题，再安排路线",4);
            sample("处理二值图像","按面积筛选八连通区域",1);
            space(body,14);TextView model=text(activeHardware()+"   ·   "+String.format(Locale.CHINA,"%,d",window)+" 词元",12,MUTED,false);
            model.setGravity(Gravity.CENTER);model.setMinHeight(dp(30));body.addView(model,params(F,W));scroll.scrollTo(0,0);
        } else {
            if(!models.ready())body.addView(action("选择模型文件","选择模型文件",16,v->pick()),params(F,50));
            for(int i=0;i<messages.length();i++){
                JSONObject m=messages.optJSONObject(i);if(m==null)continue;
                sentQuestion(m.optString("q"),m.optString("source"),m.optString("query"),m.optInt("images"));
                answer(m);
            }bottom();
        }
    }
    void sample(String title,String sub,int which){
        LinearLayout row=box(true);row.setBackground(shape(WHITE,16,LINE));pad(row,15,12,13,12);
        LinearLayout words=box(false);words.addView(text(title,16,INK,true));space(words,5);words.addView(text(sub,13,MUTED,false));row.addView(words,new LinearLayout.LayoutParams(0,W,1));
        TextView arrow=text("↗",20,GREEN,true);row.addView(arrow,params(24,32));
        row.setContentDescription(title);tap(row,v->{
            if(busy)return;
            String demo=DEMOS[which];
            Runnable fill=()->{input.setText(demo);input.setSelection(input.length());input.requestFocus();
                if(which==2||which==5)((InputMethodManager)getSystemService(INPUT_METHOD_SERVICE)).showSoftInput(input,InputMethodManager.SHOW_IMPLICIT);};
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

    void codeBlock(String lang,String code){
        LinearLayout panel=box(false);panel.setBackground(shape(NIGHT,14,0));LinearLayout bar=box(true);pad(bar,13,2,6,2);
        TextView label=text(lang.isEmpty()?"代码":lang,12,0xff9acbb7,true);label.setSingleLine(true);bar.addView(label,new LinearLayout.LayoutParams(0,W,1));
        TextView copyCode=action("复制代码","复制代码",13,v->copy(code));copyCode.setTextColor(0xff86ebbb);
        bar.addView(copyCode,params(80,40));panel.addView(bar,params(F,W));
        HorizontalScrollView hv=new HorizontalScrollView(this);hv.setScrollbarFadingEnabled(false);
        TextView src=text(code,14,0xffedfff8,false);src.setTypeface(Typeface.MONOSPACE);src.setLineSpacing(dp(3),1);src.setTextIsSelectable(true);
        pad(src,13,1,14,14);hv.addView(src,new FrameLayout.LayoutParams(W,W));panel.addView(hv,params(F,W));body.addView(panel,params(F,W));space(body,8);
    }
    final class ThoughtPanel {
        final LinearLayout panel=box(false);
        final LinearLayout detail=box(false);
        final TextView toggle=text("",13,GREEN,true);
        final TextView stream=text("",14,MUTED,false);
        boolean expanded;
        String state="",latest="";
        ThoughtPanel(){
            panel.setBackground(shape(0xffeef3f0,12,LINE));pad(panel,12,1,12,4);
            toggle.setGravity(Gravity.CENTER_VERTICAL);toggle.setMinHeight(dp(40));
            panel.addView(toggle,params(F,W));panel.addView(detail,params(F,W));
            detail.addView(stream,params(F,W));pad(detail,0,2,0,8);
            stream.setTextIsSelectable(true);
            tap(toggle,v->{
                expanded=!expanded;
                if(expanded&&stream.getParent()==detail)stream.setText(latest);
                showState();
            });
            showState();
            body.addView(panel,params(F,W));space(body,8);
        }
        void showState(){
            toggle.setText((expanded?"▾  ":"▸  ")+state);
            toggle.setContentDescription((expanded?"收起":"展开")+state);
            detail.setVisibility(expanded?View.VISIBLE:View.GONE);
        }
        void update(String value,int used,int budget,boolean done){
            state=Engine.Output.thoughtLabel(value,used,budget,done);
            if(expanded&&latest!=value)stream.setText(value);
            latest=value;
            showState();
        }
        void completed(String value,int used,int budget){
            update(value,used,budget,true);
            detail.removeAllViews();
            LinearLayout previous=body;
            try{body=detail;Markdown.render(MainActivity.this,value);}
            finally{body=previous;}
        }
    }
    void answer(JSONObject turn){
        String a=turn.optString("a"),meta=turn.optString("stats"),reasoning=turn.optString("thinking");
        TextView head=text(TITLE,13,GREEN,true);pad(head,2,0,1,7);body.addView(head);
        if(!reasoning.isEmpty())new ThoughtPanel().completed(reasoning,
                turn.optInt("thinking_tokens",-1),turn.optInt("thinking_budget",0));
        Markdown.render(this,a);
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
        user((images==0?"":"附图 "+images+" 张  ·  仅本轮读取\n")+"节选提问  ·  "+query);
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
        if(q.isEmpty()&&ModelStore.supportsImages(model)&&!pictures.isEmpty())q="请按顺序描述图片中的内容。";
        sendTurn(q,"","");
    }
    final class LiveReply implements Engine.Listener {
        final int budget,maximum;
        final ThoughtPanel panel;
        final TextView live=text("正在载入本地模型…",15,MUTED,false);
        Engine.Output current=Engine.Output.EMPTY;
        LiveReply(ChatStore.Options request){
            budget=request.thinking?request.budget:0;
            maximum=request.limit;
            panel=budget>0?new ThoughtPanel():null;
            if(panel!=null)panel.update("",0,budget,false);
            live.setLineSpacing(dp(3),1);pad(live,3,6,3,12);
            body.addView(live,params(F,W));bottom();
        }
        public void onProgress(String msg){post(()->{
            if(busy&&!stopping&&current==Engine.Output.EMPTY){live.setText(msg);bottom();}
        });}
        public void onOutput(Engine.Output update){post(()->{
            if(!busy||stopping)return;
            Engine.Output previous=current;
            current=update;
            status.setText(update.status(budget,maximum));
            if(update.answerTokens==0){
                boolean follow=!scroll.canScrollVertically(1);
                boolean first=previous.thoughtTokens==0;
                panel.update(update.thinking,update.thoughtTokens,budget,false);
                if(first)live.setText("正在思考，完成后会显示回答…");
                if(follow&&(first||panel.expanded))bottom();
                return;
            }
            boolean first=previous.answerTokens==0;
            if(!first&&previous.answer==update.answer)return;
            boolean follow=!scroll.canScrollVertically(1)||body.getHeight()-scroll.getScrollY()-scroll.getHeight()<dp(110);
            if(first&&panel!=null){
                if(update.thinking.trim().isEmpty())panel.panel.setVisibility(View.GONE);
                else panel.update(update.thinking,update.thoughtTokens,budget,true);
            }
            if(update.answer.trim().isEmpty())live.setText("正在生成正文…");
            else{live.setTextColor(INK);live.setText(update.answer);}
            if(follow)bottom();
        });}
    }
    void sendTurn(final String q,final String source,final String query){
        if(busy)return;
        if(!models.ready()){show();toast("模型文件已变化，请重新校验。");return;}
        if(q.isEmpty()){toast("请先输入问题");return;}
        if(!pictures.isEmpty()&&!ModelStore.supportsImages(model)){toast("当前模型无法发送图片。");return;}
        final ChatStore.Options request;
        try{request=new ChatStore.Options(model,window,max,mode,cpu,thinking,budget,effort,debugLimits);}
        catch(IllegalArgumentException e){toast(e.getMessage());return;}
        final List<File> images=new ArrayList<>();
        for(Pictures p:pictures)images.add(p.file);
        ModelStore vision=images.isEmpty()?null:new ModelStore(this,ModelStore.projectorFor(model));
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
        final LiveReply reply=new LiveReply(request);
        stopping=false;busy=true;state();
        final int version=engine.revision();
        jobs.execute(()->{
            try{
                Engine.Output output=engine.generate(version,models.file(),request.model,request.window,request.mode,request.cpu,
                        projector,images,turns,q,request.limit,reply.budget,request.nativeEffort(),reply,request.debug);
                String perf=engine.stats()+(source.isEmpty()?"":"\n已按行号或关键词选取片段");
                post(()->finishTurn(q,output,perf,source,query,reply.budget));
            }catch(Exception ex){
                post(()->{
                    if(stopping||ex instanceof InterruptedException){
                        String stopped=reply.current.stopped(reply.budget,reply.maximum);
                        if(ex instanceof Engine.FlashStop)stopped=ex.getMessage()+"\n"+stopped;
                        if(!reply.current.answer.trim().isEmpty()){
                            finishTurn(q,reply.current,stopped,source,query,reply.budget);return;
                        }
                        failed(source.isEmpty()?q:source+"\n\n"+query,stopped);
                    }else failed(source.isEmpty()?q:source+"\n\n"+query,ex.getMessage()==null?"没有生成回答，请重试。":ex.getMessage());
                });
            }
        });
    }
    void failed(String q,String err){
        scheduleIdle();busy=false;stopping=false;if(input.length()==0)input.setText(q);show();notice.setText(err);notice.setVisibility(View.VISIBLE);
    }
    void scheduleIdle(){main.removeCallbacks(idle);main.postDelayed(idle,300000);}
    void finishTurn(String q,Engine.Output output,String perf,String source,String query,int activeBudget){
        scheduleIdle();
        busy=false;stopping=false;
        try {
            JSONObject turn=new JSONObject().put("q",q).put("a",output.answer.trim()).put("stats",perf);
            String thought=output.thinking.trim();
            if(!thought.isEmpty())turn.put("thinking",thought).put("thinking_tokens",output.thoughtTokens)
                    .put("thinking_budget",activeBudget);
            if(!source.isEmpty())turn.put("source",source).put("query",query);
            if(!pictures.isEmpty()){
                turn.put("images",pictures.size());
                Pictures.discard(pictures);
            }
            messages.put(turn);
            current=chats.save(current,model,messages.toString());
        }catch(Exception ex){toast("本次对话未能保存。");}show();bottom();
    }
    void openConversation(long id){
        if(busy)return;
        try{
            JSONArray restored=new JSONArray(chats.turns(id));
            engine.releaseIdle();Pictures.discard(pictures);
            current=id;messages=restored;
            availableModel(chats.modelFor(id));chats.select(current,model);
            input.setText("");hideInput();show();
        }catch(Exception e){toast("无法打开这段对话。");}
    }
    void history(){
        if(busy)return;
        List<Long> entries=chats.entries();
        if(entries.isEmpty()){toast("还没有保存的对话");return;}
        String[] lines=new String[entries.size()];
        for(int i=0;i<lines.length;i++){
            long id=entries.get(i);
            String q="未命名对话";
            try{
                JSONObject first=new JSONArray(chats.turns(id)).optJSONObject(0);
                if(first!=null)q=first.optString("query",first.optString("q",q)).replace('\n',' ');
            }catch(JSONException ex){q="无法读取对话内容";}
            String prefix=id==current?"当前 · ":id==chats.previous()?"上次打开 · ":"";
            lines[i]=prefix+(q.length()>34?q.substring(0,34)+"…":q);
        }
        AlertDialog.Builder b=new AlertDialog.Builder(this).setTitle("本机对话").setItems(lines,(d,i)->{
            long id=entries.get(i);
            if(current==id)return;
            if(input.length()>0||!pictures.isEmpty()){
                new AlertDialog.Builder(this).setTitle("切换对话？").setMessage("切换后会清空当前草稿和附图。")
                    .setNegativeButton("取消",null).setPositiveButton("切换",(other,w)->openConversation(id)).show();
            }else openConversation(id);
        }).setNegativeButton("关闭",null);
        if(current!=0)b.setNeutralButton("删除当前对话",(d,i)->new AlertDialog.Builder(this).setTitle("删除当前对话？")
          .setMessage(chats.migrated(current)?"应用会一并删除这段对话在旧版中的记录。":"这段对话将从手机中删除。")
          .setNegativeButton("取消",null).setPositiveButton("删除",(dd,w)->{
              try{
                  chats.remove(current);engine.releaseIdle();current=0;messages=new JSONArray();show();
              }catch(Exception e){toast("无法核对原记录，本次未删除对话。");}
          }).show());
        b.show();
    }
    final class SettingsPanel {
        static final int QUICK=401,FULL=402,CONTEXT=100000,ANSWER=200000,BUDGET=300000;
        static final int LOW=501,MEDIUM=502,HIGH=503;
        final LinearLayout column=box(false);
        final RadioGroup modelsGroup=new RadioGroup(MainActivity.this),attention=new RadioGroup(MainActivity.this),
                windows=new RadioGroup(MainActivity.this),limits=new RadioGroup(MainActivity.this),
                budgets=new RadioGroup(MainActivity.this),levels=new RadioGroup(MainActivity.this);
        final TextView budgetTitle=text("思考上限（词元）",13,INK,true),
                levelTitle=text("模型原生思考强度",13,INK,true),
                levelHint=text("模型会按所选强度使用不同的思考标记。三档共用下方的思考上限。",13,MUTED,false);
        final CheckBox compatible=new CheckBox(MainActivity.this),dual=new CheckBox(MainActivity.this),
                think=new CheckBox(MainActivity.this);
        final TextView description=text("",13,MUTED,false),remaining=text("",13,GREEN,false),
                thinkingInfo=text("",13,MUTED,false),visual=text("",13,MUTED,false);
        final ChatStore.Options[] pending=new ChatStore.Options[ModelStore.COUNT];
        final Switch unlocked=new Switch(MainActivity.this);
        final TextView experimentNote=text("",12,MUTED,false);
        final LinearLayout experiment=box(false);
        final LimitSlider windowSlider=new LimitSlider(MainActivity.this,"上下文窗口",Engine.windows(model,true),this::refresh);
        final LimitSlider answerSlider=new LimitSlider(MainActivity.this,"正文上限",ChatStore.answers(true),this::refresh);
        final LimitSlider thoughtSlider=new LimitSlider(MainActivity.this,"思考上限",ChatStore.budgets(true),this::refresh);
        boolean extended=debugLimits;
        final boolean compact=getResources().getConfiguration().screenWidthDp<380||
                getResources().getConfiguration().fontScale>1.1f;
        int active=model;
        boolean changing;
        void section(String title){
            space(column,9);column.addView(text(title,14,INK,true),params(F,W));space(column,3);
        }
        RadioButton radio(RadioGroup group,int id,String label,boolean horizontal){
            RadioButton item=new RadioButton(MainActivity.this);
            item.setId(id);item.setText(label);item.setTextSize(horizontal?13:14);
            item.setMinHeight(dp(41));
            group.addView(item,horizontal?new RadioGroup.LayoutParams(0,W,1):new RadioGroup.LayoutParams(F,W));
            return item;
        }
        void checkBox(CheckBox box,String name){
            box.setText(name);box.setTextSize(14);box.setMinHeight(dp(42));column.addView(box,params(F,W));
        }
        void numbers(RadioGroup group,int offset,int[] values){
            boolean horizontal=!compact&&values.length<=4;
            group.setOrientation(horizontal?LinearLayout.HORIZONTAL:LinearLayout.VERTICAL);
            group.clearCheck();group.removeAllViews();
            for(int n:values)radio(group,offset+n,offset==CONTEXT?String.format(Locale.CHINA,"%,d",n):String.valueOf(n),horizontal);
        }
        void styleSwitch(){
            unlocked.setChecked(extended);
            unlocked.setEnabled(debugAccess!=null);
            experiment.setBackground(shape(extended?0xfffff4e7:0xfff2f7f5,14,extended?0xfff4d9b8:LINE));
            experimentNote.setTextColor(extended?0xff874511:MUTED);
            experimentNote.setText(debugAccess==null?"此安装包未配置调试密码。":extended?
                    "已解锁扩展档位。超长窗口可能耗尽内存，推理进程可能退出。关闭后会恢复普通设置。":
                    "输入密码可扩展上下文、正文和思考档位。");
        }
        void switchLimits(boolean enable){
            Arrays.fill(pending,null);
            extended=enable;styleSwitch();load(active);
        }
        void unlock(){
            if(passwordDialog!=null||destroyed||debugAccess==null)return;
            LinearLayout fields=box(false);pad(fields,22,14,22,4);
            EditText entry=new EditText(MainActivity.this);
            entry.setHint("输入调试密码");entry.setTextSize(16);entry.setSingleLine(true);
            entry.setInputType(InputType.TYPE_CLASS_TEXT|InputType.TYPE_TEXT_VARIATION_PASSWORD);
            entry.setSaveEnabled(false);entry.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO);
            entry.setImeOptions(android.view.inputmethod.EditorInfo.IME_ACTION_DONE|
                    android.view.inputmethod.EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING);
            entry.setBackground(shape(0xfff2f7f5,12,LINE));pad(entry,13,12,13,12);
            fields.addView(entry,params(F,W));space(fields,9);
            TextView hint=text("保存设置后生效。本次打开应用期间有效。",13,MUTED,false);
            fields.addView(hint,params(F,W));
            AlertDialog prompt=new AlertDialog.Builder(MainActivity.this).setTitle("启用调试模式")
                    .setView(fields).setPositiveButton("解锁",null).setNegativeButton("取消",null).create();
            passwordDialog=prompt;
            prompt.getWindow().addFlags(WindowManager.LayoutParams.FLAG_SECURE);
            prompt.setOnDismissListener(d->{entry.getText().clear();if(passwordDialog==prompt)passwordDialog=null;});
            prompt.show();
            Button submit=prompt.getButton(AlertDialog.BUTTON_POSITIVE);
            submit.setOnClickListener(v->{
                if(!submit.isEnabled()||destroyed||!prompt.isShowing())return;
                Editable s=entry.getText();
                if(s.length()==0||s.length()>256){hint.setTextColor(0xff9b4817);hint.setText("请输入有效的调试密码。");return;}
                char[] chars=new char[s.length()];s.getChars(0,s.length(),chars,0);
                entry.getText().clear();entry.setEnabled(false);submit.setEnabled(false);
                jobs.execute(()->{
                    boolean accepted=false;
                    try{accepted=debugAccess.accepts(chars);}catch(java.security.GeneralSecurityException ignored){}
                    final boolean ok=accepted;
                    post(()->{
                        if(passwordDialog!=prompt||!prompt.isShowing()||settingsDialog==null||!settingsDialog.isShowing())return;
                        if(ok){prompt.dismiss();switchLimits(true);}
                        else{
                            submit.setEnabled(true);entry.setEnabled(true);entry.requestFocus();
                            hint.setTextColor(0xff9b4817);hint.setText("密码不正确，请重新输入。");
                        }
                    });
                });
            });
            entry.setOnEditorActionListener((v,id,event)->{
                if(id!=android.view.inputmethod.EditorInfo.IME_ACTION_DONE)return false;
                submit.performClick();return true;
            });
            entry.requestFocus();
            prompt.getWindow().setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_VISIBLE);
        }
        SettingsPanel(){
            pad(column,18,2,18,12);
            pad(experiment,14,2,14,11);
            unlocked.setText("调试模式");unlocked.setTextColor(INK);unlocked.setTextSize(15);
            unlocked.setMinHeight(dp(46));unlocked.setSaveEnabled(false);
            experiment.addView(unlocked,params(F,W));experiment.addView(experimentNote,params(F,W));
            styleSwitch();
            unlocked.setOnClickListener(v->{
                unlocked.setChecked(extended);
                if(extended)switchLimits(false);else unlock();
            });
            column.addView(experiment,params(F,W));
            section("选择模型");
            for(int i=0;i<ModelStore.COUNT;i++){
                if(!ModelStore.isModel(i)||!ModelStore.included(MainActivity.this,i))continue;
                boolean ready=new ModelStore(MainActivity.this,i).ready();
                String note=ready?"":"  ·  待导入";
                if(ready&&ModelStore.supportsImages(i)){
                    boolean installed=new ModelStore(MainActivity.this,ModelStore.projectorFor(i)).ready();
                    note=installed?"  ·  支持图片":"  ·  待导入图片组件";
                }
                RadioButton item=radio(modelsGroup,100+i,ModelStore.label(i)+note,false);
                item.setEnabled(ready||i==model);
            }
            modelsGroup.check(100+model);column.addView(modelsGroup,params(F,W));
            column.addView(action("导入本机模型或图片识别组件","导入其他本地模型",14,v->chooseExtra()),params(F,42));
            column.addView(action("检查本机目录","检查本机目录",14,v->importExtras(true)),params(F,42));
            section("注意力");
            attention.setOrientation(compact?LinearLayout.VERTICAL:LinearLayout.HORIZONTAL);
            radio(attention,QUICK,"长文速读",!compact);radio(attention,FULL,"完整注意力",!compact);
            column.addView(attention,params(F,W));
            checkBox(dual,"双设备");
            checkBox(compatible,"兼容模式 · 使用中央处理器");
            description.setBackground(shape(PALE,12,0));pad(description,12,9,12,9);
            column.addView(description,params(F,W));
            section("上下文窗口");
            column.addView(windows,params(F,W));column.addView(windowSlider,params(F,W));
            section("正文上限（词元）");
            numbers(limits,ANSWER,ChatStore.answers(false));column.addView(limits,params(F,W));
            column.addView(answerSlider,params(F,W));space(column,5);
            column.addView(remaining,params(F,W));
            space(column,4);checkBox(think,"思考模式");
            levels.setOrientation(LinearLayout.HORIZONTAL);
            radio(levels,LOW,"低",true);radio(levels,MEDIUM,"中",true);radio(levels,HIGH,"高",true);
            column.addView(levelTitle,params(F,W));column.addView(levels,params(F,W));
            pad(levelHint,0,0,0,9);column.addView(levelHint,params(F,W));
            column.addView(budgetTitle,params(F,W));
            numbers(budgets,BUDGET,ChatStore.budgets(false));column.addView(budgets,params(F,W));
            column.addView(thoughtSlider,params(F,W));space(column,4);
            column.addView(thinkingInfo,params(F,W));
            space(column,10);column.addView(visual,params(F,W));
            column.addView(text("模型会把文字拆成小段，每段叫一个词元。输入越长，首次读取就越慢。闲置五分钟后，应用会释放推理内存。",13,MUTED,false));
            modelsGroup.setOnCheckedChangeListener((g,id)->{
                int choice=id-100;
                if(changing||choice==active||!ModelStore.isModel(choice))return;
                if(!pictures.isEmpty()&&choice!=model){
                    changing=true;modelsGroup.check(100+active);changing=false;
                    toast("草稿中有图片，请先移除图片再切换模型。");return;
                }
                try{
                    pending[active]=value();
                    load(choice);
                }catch(IllegalArgumentException e){
                    changing=true;modelsGroup.check(100+active);changing=false;toast(e.getMessage());
                }
            });
            attention.setOnCheckedChangeListener((g,id)->refresh());
            compatible.setOnCheckedChangeListener((v,on)->refresh());
            dual.setOnCheckedChangeListener((v,on)->refresh());
            windows.setOnCheckedChangeListener((g,id)->refresh());
            limits.setOnCheckedChangeListener((g,id)->refresh());
            budgets.setOnCheckedChangeListener((g,id)->refresh());
            think.setOnCheckedChangeListener((v,on)->refresh());
            load(model);
        }
        void load(int id){
            ChatStore.Options options=pending[id]==null?chats.options(id,extended):pending[id];
            changing=true;
            try{
                active=id;
                windows.setVisibility(extended?View.GONE:View.VISIBLE);limits.setVisibility(windows.getVisibility());
                windowSlider.setVisibility(extended?View.VISIBLE:View.GONE);answerSlider.setVisibility(windowSlider.getVisibility());
                if(extended){
                    windowSlider.select(options.window);answerSlider.select(options.limit);thoughtSlider.select(options.budget);
                }else{
                    numbers(windows,CONTEXT,Engine.windows(id));windows.check(CONTEXT+options.window);
                    limits.check(ANSWER+options.limit);budgets.check(BUDGET+options.budget);
                }
                levels.check("low".equals(options.effort)?LOW:"medium".equals(options.effort)?MEDIUM:HIGH);
                attention.check(options.mode.sparse?QUICK:FULL);
                dual.setChecked(options.mode.joint);compatible.setChecked(options.cpu);
                think.setChecked(options.thinking);
                visual.setVisibility(ModelStore.supportsImages(id)?View.VISIBLE:View.GONE);
                if(ModelStore.supportsImages(id))visual.setText(new ModelStore(MainActivity.this,ModelStore.projectorFor(id)).ready()?
                    "图片识别组件已就绪。带图提问时，模型只读取本轮图片和问题。":"看图前，请导入图片识别组件。");
            }finally{changing=false;}
            refresh();
        }
        void refresh(){
            if(changing)return;
            changing=true;
            try{
                boolean supported=ChatStore.supportsCpu(active);
                compatible.setVisibility(supported?View.VISIBLE:View.GONE);
                if(!supported)compatible.setChecked(active==ModelStore.FLASH);
                boolean fixed=Engine.fixedPlan(active);
                boolean locked=fixed||compatible.isChecked();
                if(locked){attention.check(FULL);dual.setChecked(false);}
                for(int i=0;i<attention.getChildCount();i++)attention.getChildAt(i).setEnabled(!locked);
                dual.setEnabled(!locked);
                boolean quick=attention.getCheckedRadioButtonId()==QUICK;
                String note=active==ModelStore.FLASH?"中央处理器单独计算，启用完整注意力。词组嵌入表缓存 4,096 行。"+
                    (extended?"长窗口可能耗尽内存。加载失败时请调小窗口再试。":""):
                    fixed?"此量化版本使用单设备完整注意力，启用 Hexagon 加速。":
                    locked?"兼容模式使用完整注意力，由中央处理器单独计算。":
                    quick?"短输入使用常规计算。速读会读入全部词元，但只关注部分历史，可能漏掉相隔较远的细节。":
                    "模型会使用完整注意力。";
                if(dual.isChecked())note+="输入足够长时，应用会按需启用双设备计算。";
                description.setText(note);
                int size=extended?windowSlider.selected():windows.getCheckedRadioButtonId()-CONTEXT;
                if(!Engine.validWindow(active,size,extended))return;
                int limit=extended?answerSlider.selected():limits.getCheckedRadioButtonId()-ANSWER;
                int amount=extended?thoughtSlider.selected():budgets.getCheckedRadioButtonId()-BUDGET;
                if(!ChatStore.validLimit(limit,extended)||!ChatStore.validBudget(amount,extended))return;
                boolean available=Engine.supportsThinking(active);
                if(!available)think.setChecked(false);
                think.setEnabled(available);
                int startWindow=available?ChatStore.minimumWindow(active,limit,ChatStore.DEFAULT_BUDGET,extended):size;
                String blocked=String.format(Locale.CHINA,
                        "开启思考至少需要 %,d 个词元的窗口。请扩大窗口或降低正文上限。",startWindow);
                if(!extended&&think.isChecked()&&size<startWindow){
                    think.setChecked(false);
                    toast(blocked);
                }else if(!extended&&think.isChecked()&&ChatStore.totalOutput(limit,amount)>=size){
                    // A larger budget may have been saved before the window was shortened with thinking off.
                    amount=ChatStore.DEFAULT_BUDGET;
                    budgets.check(BUDGET+amount);
                    toast("原思考上限超出当前窗口，已选用 2,048 个词元。");
                }
                int reserved=think.isChecked()?amount:0;
                int total=ChatStore.totalOutput(limit,reserved,extended);
                int minimum=total>=65536?0:ChatStore.minimumWindow(active,limit,reserved,extended);
                for(int i=0;!extended&&i<windows.getChildCount();i++){
                    View item=windows.getChildAt(i);item.setEnabled(item.getId()-CONTEXT>=minimum);
                }
                for(int i=0;!extended&&i<limits.getChildCount();i++){
                    View item=limits.getChildAt(i);item.setEnabled(ChatStore.totalOutput(item.getId()-ANSWER,reserved)<size);
                }
                for(int i=0;!extended&&i<budgets.getChildCount();i++){
                    View item=budgets.getChildAt(i);item.setEnabled(ChatStore.totalOutput(limit,item.getId()-BUDGET)<size);
                }
                remaining.setTextColor(total>=size?0xff9b4817:GREEN);
                remaining.setText(total>=size?(minimum==0?"输出占满最大窗口，请降低正文或思考上限。":
                        String.format(Locale.CHINA,"请把窗口调到至少 %,d 个词元，或降低输出上限。",minimum)):String.format(Locale.CHINA,
                        "当前设置至少需要 %,d 个词元的窗口。预留 %,d 个词元用于输出后，输入可用 %,d 个词元，包含对话、附件和格式标记。",
                        minimum,total,size-total));
                budgets.setVisibility(think.isChecked()&&!extended?View.VISIBLE:View.GONE);
                thoughtSlider.setVisibility(think.isChecked()&&extended?View.VISIBLE:View.GONE);
                budgetTitle.setVisibility(think.isChecked()?View.VISIBLE:View.GONE);
                int levelVisibility=think.isChecked()&&active==ModelStore.HORIZON?View.VISIBLE:View.GONE;
                levels.setVisibility(levelVisibility);levelTitle.setVisibility(levelVisibility);levelHint.setVisibility(levelVisibility);
                thinkingInfo.setText(!available?"此模型不支持思考模式。":size<startWindow?blocked:!think.isChecked()?
                    "开启后可以展开查看思考过程。思考会额外预留至少 2,048 个词元。":
                    String.format(Locale.CHINA,"思考最多使用 %,d 个词元（含格式标记），正文可另用 %,d 个词元。",amount,limit));
            }finally{changing=false;}
        }
        ChatStore.Options value(){
            int option=attention.getCheckedRadioButtonId();
            if(option!=QUICK&&option!=FULL)throw new IllegalArgumentException("请选择注意力模式。");
            int level=levels.getCheckedRadioButtonId();
            if(active==ModelStore.HORIZON&&level!=LOW&&level!=MEDIUM&&level!=HIGH)
                throw new IllegalArgumentException("请选择思考强度。");
            String effort=active!=ModelStore.HORIZON?"on":level==LOW?"low":level==MEDIUM?"medium":"high";
            if(extended)return new ChatStore.Options(active,windowSlider.selected(),answerSlider.selected(),
                    ChatStore.mode(option==QUICK,dual.isChecked()),compatible.isChecked(),think.isChecked(),
                    thoughtSlider.selected(),effort,true);
            return new ChatStore.Options(active,windows.getCheckedRadioButtonId()-CONTEXT,
                    limits.getCheckedRadioButtonId()-ANSWER,ChatStore.mode(option==QUICK,dual.isChecked()),
                    compatible.isChecked(),think.isChecked(),budgets.getCheckedRadioButtonId()-BUDGET,effort);
        }
    }
    void settings(){
        if(busy||destroyed||isFinishing()||settingsDialog!=null&&settingsDialog.isShowing())return;
        hideInput();
        SettingsPanel form=new SettingsPanel();
        ScrollView sv=new ScrollView(this);sv.setVerticalScrollBarEnabled(true);
        sv.addView(form.column,new ScrollView.LayoutParams(F,W));
        AlertDialog.Builder b=new AlertDialog.Builder(this).setTitle("本地模型").setView(sv)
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
        dialog.setOnDismissListener(d->{
            if(settingsDialog==dialog){
                settingsDialog=null;
                if(passwordDialog!=null)passwordDialog.dismiss();
            }
        });
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v->{
            if(busy||destroyed||!dialog.isShowing())return;
            try{
                ChatStore.Options chosen=form.value();
                if(chosen.model!=form.modelsGroup.getCheckedRadioButtonId()-100)
                    throw new IllegalArgumentException("请重新选择模型。");
                if(!pictures.isEmpty()&&chosen.model!=model)
                    throw new IllegalArgumentException("请先移除草稿中的图片。");
                if(chosen.model!=model&&!new ModelStore(this,chosen.model).ready())
                    throw new IllegalArgumentException("所选模型文件已变化，请检查本机目录。");
                chats.saveOptions(chosen,form.pending);use(chosen);
                dialog.dismiss();show();
            }catch(IllegalArgumentException e){toast(e.getMessage());}
        });
    }
    void chooseExtra(){
        if(busy)return;
        if(settingsDialog!=null)settingsDialog.dismiss();
        StringBuilder list=new StringBuilder("可以一次选择多个文件。应用会按文件内容识别模型。\n");
        if(ModelStore.included(this,ModelStore.FLASH))
            list.append("千问 4 原版有两个分片，可以分次选择。两个分片都通过校验后才能使用。\n");
        for(int i=0;i<ModelStore.FILES.length;i++)if(ModelStore.included(this,i)){
            list.append("\n").append(ModelStore.FILES[i]);
            if(new ModelStore(this,i).pieceReady())list.append(ModelStore.shard(i)?"  ·  此分片已校验":"  ·  已就绪");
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
        if(busy||!ModelStore.supportsImages(model))return;
        int projector=ModelStore.projectorFor(model);
        if(!new ModelStore(this,projector).ready()){
            new AlertDialog.Builder(this).setTitle("导入图片识别组件")
                .setMessage("请选择与 "+ModelStore.TITLES[model]+" 配套的图片识别组件。\n\n"+ModelStore.FILES[projector])
                .setNegativeButton("取消",null).setPositiveButton("选择文件",(d,i)->pick()).show();
            return;
        }
        if(pictures.size()>=Pictures.MAX_IMAGES){toast("每次最多发送三张图片，可以点图片移除。");return;}
        hideInput();documents("image/*",103);
    }
    void updatePictures(){
        pictureStrip.removeAllViews();
        boolean visible=ModelStore.supportsImages(model)&&!pictures.isEmpty();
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
        if(!ModelStore.supportsImages(model))return;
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
            boolean split=false;
            for(int i=0;i<files.size();i++){
                if(destroyed)return;
                String item="第 "+(i+1)+" 个文件";
                try{
                    ModelStore found=ModelStore.install(this,files.get(i),n->progress(item,n));
                    if(ModelStore.shard(found.index))split=true;
                    else if(selected<0&&ModelStore.isModel(found.index))selected=found.index;
                }catch(Exception e){errors.add(item+"　"+errorText(e));}
            }
            completeImport(selected,split,true,errors);
        });
    }
    @Override public void onTrimMemory(int level){super.onTrimMemory(level);if(level>=TRIM_MEMORY_BACKGROUND&&!busy)engine.releaseIdle();}
    @Override protected void onStart(){
        super.onStart();visible=true;
        if(devicePanel!=null)devicePanel.start();
    }
    @Override protected void onStop(){
        visible=false;if(devicePanel!=null)devicePanel.stop();
        super.onStop();
    }
    @Override protected void onDestroy(){
        if(passwordDialog!=null)passwordDialog.dismiss();
        if(settingsDialog!=null)settingsDialog.dismiss();
        if(devicePanel!=null)devicePanel.close();
        destroyed=true;engine.cancel();jobs.shutdownNow();main.removeCallbacksAndMessages(null);
        Pictures.discard(pictures);super.onDestroy();
    }
}
