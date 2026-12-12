package cn.local.codebook;

import android.content.Context;
import android.app.ActivityManager;
import android.os.Build;
import android.os.PowerManager;
import android.os.SystemClock;
import org.json.JSONObject;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.regex.Pattern;

public final class Engine {
    static final int LFM3=1;
    static final int JOINT_MIN=31488;
    private static final int SPARSE_KEEP=3584;
    private static final int SHORT_KEEP=1536, OTHER_JOINT_MIN=2048;
    private static final int SPARSE_DECODE_KEEP=4096;
    private static final int SPARSE_DECODE_REFRESH=32;
    private static final int SPARSE_BATCH=512, SPARSE_UBATCH=512;
    private static final String ON="1", OFF="0";
    static final int GENERAL_WINDOW=16384;
    static final int QWEN9_LAYERS=14, GEMMA_LAYERS=21, HORIZON_LAYERS=14;
    static final String VISION_DEVICE="CPU";
    static final int VISION_MIN_TOKENS=8, VISION_MAX_TOKENS=512;
    static final int GEMMA_VISION_MIN_TOKENS=70, GEMMA_VISION_MAX_TOKENS=280;
    static final class Plan {
        final int batch,ubatch,threads,layers;
        final boolean host,cpu;
        Plan(int batch,int ubatch,int threads,int layers,boolean host,boolean cpu){
            if(batch<1||ubatch<1||ubatch>batch||threads<1||layers<0||layers>99||cpu&&layers>0)
                throw new IllegalArgumentException("计算参数无效。");
            this.batch=batch;this.ubatch=ubatch;this.threads=threads;
            this.layers=layers;this.host=host;this.cpu=cpu;
        }
        String device(){return cpu?"CPU":"HTP0";}
        String description(){
            return cpu&&host?"中央处理器 · 按行读取":cpu?"兼容模式 · 中央处理器":layers>0?"Hexagon 加速 "+layers+" 层":"骁龙 Hexagon 加速";
        }
    }
    static boolean fixedPlan(int model){return model==ModelStore.QWEN9_Q3||model==ModelStore.QWEN27||ModelStore.fourth(model);}
    static void checkMode(int model,Mode mode,boolean cpu){
        if(!ModelStore.isModel(model)||mode==null)throw new IllegalArgumentException("模型或计算方式无效。");
        if(model==ModelStore.FLASH){
            if(!cpu||mode!=Mode.FULL)throw new IllegalArgumentException("原版只支持中央处理器单设备完整注意力。");
            return;
        }
        if(fixedPlan(model)&&(mode!=Mode.FULL||cpu))
            throw new IllegalArgumentException("此版本仅支持单设备完整注意力和 Hexagon 加速。");
        if(cpu&&(!ModelStore.general(model)||mode!=Mode.FULL))
            throw new IllegalArgumentException("兼容模式只能使用完整注意力和单设备。");
    }
    static Plan plan(int model,Mode mode,boolean cpu){
        checkMode(model,mode,cpu);
        if(model==ModelStore.FLASH)return new Plan(256,128,4,0,true,true);
        if(cpu)return new Plan(128,64,4,0,false,true);
        switch(model){
            case ModelStore.QWEN4: return new Plan(512,256,5,0,false,false);
            case ModelStore.QWEN9:
            case ModelStore.QWEN9_Q3: return new Plan(256,128,5,QWEN9_LAYERS,true,false);
            case ModelStore.PREVIEW:
            case ModelStore.V3: return new Plan(256,128,5,19,true,false);
            case ModelStore.QWEN27: return new Plan(256,128,5,1,true,false);
            case ModelStore.GEMMA: return new Plan(256,128,5,GEMMA_LAYERS,true,false);
            case ModelStore.HORIZON: return new Plan(256,128,5,HORIZON_LAYERS,true,false);
            case ModelStore.QWEN_SMALL: return new Plan(1024,512,5,0,false,false);
            case LFM3: return new Plan(mode.sparse?SPARSE_BATCH:512,mode.sparse?SPARSE_UBATCH:256,5,0,false,false);
            case 0: return new Plan(256,128,5,0,false,false);
            default: throw new IllegalArgumentException("模型配置不存在。");
        }
    }
    static int[] windows(int model){return windows(model,false);}
    static int[] windows(int model,boolean debug){
        if(!ModelStore.isModel(model))throw new IllegalArgumentException("模型无效。");
        if(debug||!ModelStore.general(model))return new int[]{4096,8192,16384,32768,65536};
        if(model==ModelStore.QWEN27||ModelStore.fourth(model))return new int[]{4096};
        return new int[]{4096,8192,16384};
    }
    static boolean validWindow(int model,int ctx){return validWindow(model,ctx,false);}
    static boolean validWindow(int model,int ctx,boolean debug){
        if(!ModelStore.isModel(model))return false;
        for(int window:windows(model,debug))if(ctx==window)return true;
        return false;
    }
    static boolean supportsThinking(int model){return ModelStore.isModel(model)&&model!=ModelStore.QWEN27&&!ModelStore.fourth(model);}
    enum Mode {
        QUICK("长文速读",true,false),
        QUICK_JOINT("速读与双设备",true,true),
        FULL_JOINT("完整注意力与双设备",false,true),
        FULL("完整注意力",false,false);

        final String title;
        final boolean sparse,joint;
        Mode(String title,boolean sparse,boolean joint){
            this.title=title;this.sparse=sparse;this.joint=joint;
        }
    }

    static final class Session {
        final int model,ctx,maximum,budget,total;
        final Mode mode;
        final String effort;
        final Plan plan;
        final boolean debug;
        Session(int model,int ctx,Mode mode,boolean cpu,int maximum,int budget,String effort){
            this(model,ctx,mode,cpu,maximum,budget,effort,false);
        }
        Session(int model,int ctx,Mode mode,boolean cpu,int maximum,int budget,String effort,boolean debug){
            if(!validWindow(model,ctx,debug))throw new IllegalArgumentException("模型或上下文窗口无效。");
            total=ChatStore.totalOutput(maximum,budget,debug);
            if(total>=ctx)
                throw new IllegalArgumentException("思考和正文的总上限必须小于上下文窗口。");
            if(budget==0){
                if(!"off".equals(effort))throw new IllegalArgumentException("关闭思考模式后必须停用思考强度。");
            }else{
                if(!supportsThinking(model))throw new IllegalArgumentException("此模型不支持思考模式。");
                boolean nativeLevel="low".equals(effort)||"medium".equals(effort)||"high".equals(effort);
                if(model==ModelStore.HORIZON?!nativeLevel:!"on".equals(effort))
                    throw new IllegalArgumentException("所选模型不支持当前的思考强度。");
            }
            this.plan=plan(model,mode,cpu);
            this.model=model;this.ctx=ctx;this.mode=mode;this.maximum=maximum;
            this.budget=budget;this.effort=effort;this.debug=debug;
        }
        void writeRequest(DataOutputStream input,byte[] prompt) throws IOException{
            input.writeInt(prompt.length);
            input.writeInt(total);
            input.write(prompt);
            input.flush();
        }
        String key(File file){
            return file.getAbsolutePath()+"#"+model+"#"+ctx+"#"+mode.name()+"#"+plan.device()+"#"+
                plan.batch+"/"+plan.ubatch+"#"+plan.threads+"#"+plan.layers+"#"+plan.host+"#"+budget+"#"+effort+
                (debug?"#debug":"");
        }
        void checkReady(int loaded,Object selected,int thinking,Object effort) throws IOException{
            if(loaded!=model||!mode.name().equals(selected)||thinking!=budget||!this.effort.equals(effort))
                throw new IOException("引擎返回的模型、注意力模式或思考设置与请求不一致。");
        }
        void checkCounters(int generated,int thought,int truncated,int answer,int sparse,int joint,int jointSteps) throws IOException{
            if(generated<1||generated>total||thought<0||thought>budget||answer<1||answer>maximum||
                    generated!=thought+answer||truncated<0||truncated>1||budget==0&&truncated!=0||
                    sparse<0||joint<0||!mode.sparse&&sparse!=0||!mode.joint&&joint!=0||
                    jointSteps<0||(joint==0)!=(jointSteps==0))
                throw new IOException("引擎报告的生成数量或注意力模式与设置不一致。");
        }
        String attentionSummary(int sparse,int joint,int jointSteps){
            return "\n已选"+mode.title+"\n峰值速读 "+sparse+" 层，双设备 "+joint+" 层"+
                    (mode.joint?"\n图形处理器实际参与 "+jointSteps+" 步":"");
        }
    }

    static void parameters(Map<String,String> env,Session cfg,File projector,List<File> images) throws IOException{
        if(cfg==null||images==null)throw new IOException("模型设置或图片列表无效。");
        int model=cfg.model,ctx=cfg.ctx;
        Plan plan=cfg.plan;
        Mode mode=cfg.mode;
        for(String name:new ArrayList<>(env.keySet()))
            if(name.startsWith("CB_")||name.startsWith("GGML_HEXAGON_"))env.remove(name);
        env.put("CB_MODEL_ID",Integer.toString(model));
        if(cfg.debug)env.put("CB_DEBUG_LIMITS",ON);
        env.put("CB_CONTEXT",Integer.toString(ctx));
        env.put("CB_MODE",mode.name());
        env.put("CB_NO_THINK",cfg.budget==0?ON:OFF);
        env.put("CB_THINK_BUDGET",Integer.toString(cfg.budget));
        env.put("CB_EFFORT",cfg.effort);
        boolean longLfm=model==LFM3&&ctx>=8192;
        boolean decode=longLfm&&mode==Mode.QUICK;
        env.put("CB_SPARSE",mode.sparse?ON:OFF);
        env.put("CB_JOINT",mode.joint?ON:OFF);
        env.put("CB_SPARSE_DECODE_KEEP",decode?Integer.toString(SPARSE_DECODE_KEEP):OFF);
        env.put("CB_SPARSE_FUSE",decode?ON:OFF);
        env.put("CB_CODE_ANCHORS",decode?ON:OFF);
        if(mode.sparse)env.put("CB_SPARSE_KEEP",Integer.toString(longLfm?SPARSE_KEEP:SHORT_KEEP));
        if(mode.joint)env.put("CB_JOINT_VERIFY",OFF);
        if(mode.joint)env.put("CB_JOINT_MIN",Integer.toString(model==LFM3?Math.min(JOINT_MIN,ctx/2):OTHER_JOINT_MIN));
        if(decode)env.put("CB_SPARSE_DECODE_REFRESH",Integer.toString(SPARSE_DECODE_REFRESH));
        if(plan.host)env.put("CB_SAFE_HOST",ON);
        if(model==ModelStore.FLASH){
            if(projector!=null||!images.isEmpty())throw new IOException("原版只支持文字。");
            return;
        }
        if(plan.layers>0)env.put("CB_ACCEL_LAYERS",Integer.toString(plan.layers));
        env.put("GGML_HEXAGON_MM_SELECT","3");
        env.put("GGML_HEXAGON_FA_SELECT",model==0?"3":"4");
        env.put("GGML_HEXAGON_OPLOWER",OFF);
        if(model!=0)env.put("GGML_HEXAGON_OPPOLL",ON);
        if(ModelStore.qwen(model)&&!plan.cpu){
            env.put("GGML_HEXAGON_GDN_SELECT",ON);
            env.put("GGML_HEXAGON_SSM_SELECT",ON);
        }
        if(images.isEmpty()){
            if(projector!=null)throw new IOException("纯文字提问不加载图片识别组件。");
            return;
        }
        int component=ModelStore.projectorFor(model);
        if(component<0)throw new IOException("此模型不支持图片。");
        if(images.size()>3)throw new IOException("每次最多发送三张图片。");
        if(projector==null||!projector.isFile()||!projector.isAbsolute()||!projector.canRead()||
                !ModelStore.FILES[component].equals(projector.getName())||
                projector.length()!=ModelStore.SIZES[component])
            throw new IOException("请先导入与当前模型匹配的图片识别组件。");
        StringJoiner paths=new StringJoiner(":");
        for(File image:images){
            if(image==null||!image.isAbsolute()||image.getPath().contains(":")||!image.isFile()||
                    !image.canRead()||image.length()<8||image.length()>16777216L)
                throw new IOException("本次图片已失效，请重新选择。");
            paths.add(image.getAbsolutePath());
        }
        // Preserve small visual features in the language layers. The same
        // three-image test lost one digit on this phone in integer matrix mode.
        if(!plan.cpu){
            env.put("CB_SAFE_HOST",ON);
            env.put("GGML_HEXAGON_NHMX",OFF);
            env.put("GGML_HEXAGON_MM_SELECT",ON);
            env.put("GGML_HEXAGON_FA_SELECT",ON);
        }
        env.put("CB_MMPROJ",projector.getAbsolutePath());
        env.put("CB_IMAGES",paths.toString());
        env.put("CB_VISION_DEVICE",VISION_DEVICE);
        boolean gemma=model==ModelStore.GEMMA;
        env.put("CB_IMAGE_TOKENS",Integer.toString(gemma?GEMMA_VISION_MAX_TOKENS:VISION_MAX_TOKENS));
        env.put("CB_IMAGE_MIN_TOKENS",Integer.toString(gemma?GEMMA_VISION_MIN_TOKENS:VISION_MIN_TOKENS));
    }

    public interface Listener {
        void onOutput(Output output);
        void onProgress(String text);
    }
    // Text and counters must refer to the same point in the stream, even when
    // the user stops the worker while an update is queued on the main thread.
    static final class Output {
        static final Output EMPTY=new Output("","",0,0);
        final String thinking,answer;
        final int thoughtTokens,answerTokens;
        Output(String thinking,String answer,int thoughtTokens,int answerTokens){
            this.thinking=thinking;this.answer=answer;
            this.thoughtTokens=thoughtTokens;this.answerTokens=answerTokens;
        }
        String status(int budget,int maximum){
            return answerTokens>0?"正文 "+answerTokens+" / "+maximum+" 个词元":
                    "思考 "+thoughtTokens+" / "+budget+" 个词元";
        }
        static String thoughtLabel(String value,int used,int budget,boolean done){
            // Saved turns use String.trim(). Count the same range while streaming.
            int start=0,end=value.length();
            while(start<end&&value.charAt(start)<=' ')start++;
            while(end>start&&value.charAt(end-1)<=' ')end--;
            int chars=value.codePointCount(start,end);
            String label=(done?"思考过程":"正在思考…")+(chars==0?"":"  ·  "+chars+" 个字符");
            // A saved turn retains its original counts when the current profile changes.
            if(used>=0&&used<=budget&&ChatStore.validBudget(budget,true))
                label+="\n已用 "+used+" / "+budget+" 个词元（含标记）";
            return label;
        }
        String stopped(int budget,int maximum){
            if(thoughtTokens==0&&answerTokens==0)return "已停止生成。";
            return "已停止  ·  最后一次计数\n"+
                    (thoughtTokens>0?"思考（含标记） "+thoughtTokens+" / "+budget+" 个词元":"")+
                    (thoughtTokens>0&&answerTokens>0?"\n":"")+
                    (answerTokens>0?status(budget,maximum):"");
        }
    }
    static final class Generation {
        private final Session cfg;
        private final StringBuilder reasoning=new StringBuilder(),answer=new StringBuilder();
        private Output latest=Output.EMPTY;
        private char pending;
        Generation(Session cfg){this.cfg=cfg;}
        void append(char kind,String data) throws IOException{
            if(kind=='H'){
                if(cfg.budget==0||latest.answerTokens>0||pending=='T')
                    throw new IOException("思考内容出现的顺序与请求不符。");
                reasoning.append(data);
            }else if(kind=='T'){
                if(pending=='H'||mustThink())throw new IOException("正文之前缺少思考计数。");
                answer.append(data);
            }else throw new IOException("引擎返回了未知的文本类型。");
            pending=kind;
        }
        private boolean mustThink(){
            return cfg.budget>0&&cfg.model!=ModelStore.GEMMA&&latest.thoughtTokens==0;
        }
        // Native C frames follow the corresponding H/T fragments, including
        // tokens with no visible characters. Publish only at those boundaries.
        Output counts(int h,int a) throws IOException{
            if(h<latest.thoughtTokens||h>cfg.budget||a<latest.answerTokens||a>cfg.maximum||
                    h==0&&a==0||pending=='T'&&a==0||pending=='H'&&a!=0||
                    a>0&&(mustThink()||h!=latest.thoughtTokens||latest.answerTokens==0&&a!=1))
                throw new IOException("实时词元计数与生成阶段或上限不符。");
            if(h==latest.thoughtTokens&&a==latest.answerTokens){
                if(pending!=0)throw new IOException("引擎返回了未计数的文本。");
                return null;
            }
            latest=new Output(pending=='H'?reasoning.toString():latest.thinking,
                    pending=='T'?answer.toString():latest.answer,h,a);
            pending=0;
            return latest;
        }
        Output finish(int h,int a) throws IOException{
            if(pending!=0||a<=0||h!=latest.thoughtTokens||a!=latest.answerTokens)
                throw new IOException("实时词元计数与最终统计不一致。");
            return latest;
        }
    }
    private final File lib,cache;
    private final Context app;
    private volatile Process process;
    private DataOutputStream input;
    private DataInputStream output;
    private volatile boolean cancelled;
    private volatile String identity="";
    private String stats="",weights="";
    private final Object lock=new Object();
    private volatile boolean running;
    private volatile int revision=0;
    private final StringBuilder trace=new StringBuilder();

    Engine(Context c) {
        this.app=c.getApplicationContext();
        this.lib=new File(c.getApplicationInfo().nativeLibraryDir);
        this.cache=c.getCacheDir();
    }
    String stats(){return stats;}
    int revision(){return revision;}
    boolean loaded(){Process p=process;return p!=null && p.isAlive() && !identity.isEmpty();}
    private void terminate(){
        Process p=process;process=null;identity="";
        if(p!=null) {
            if(p.isAlive())p.destroyForcibly();
            try{p.getOutputStream().close();}catch(Exception ignored){}
        }
    }
    void cancel(){
        synchronized(lock){cancelled=true;revision++;terminate();}
    }
    void releaseIdle(){
        synchronized(lock){if(!running){revision++;terminate();}}
    }
    private static final Pattern CONTROL=Pattern.compile(
        "<(?:(?:/)?(?:s|bos|eos|think)|\\|[^<>\\r\\n]{1,120}|/?ifm\\|[^<>\\r\\n]{1,96}|(?:channel|turn|tool_call|tool_response)\\|)>");
    private static String clean(String text){
        java.util.regex.Matcher matcher=CONTROL.matcher(text);
        StringBuilder result=new StringBuilder(text.length());
        int after=0;
        while(matcher.find()){
            result.append(text,after,matcher.start()).append("<\u200b").append(text,matcher.start()+1,matcher.end());
            after=matcher.end();
        }
        return result.append(text,after,text.length()).toString();
    }

    static byte[] prompt(Session cfg,List<String[]> turns,String q,boolean visual) throws IOException {
        int model=cfg.model;
        if(visual&&!ModelStore.supportsImages(model))throw new IOException("此模型不支持图片。");
        if(q==null||q.trim().isEmpty()||q.length()>2000000||q.indexOf('\0')>=0)
            throw new IOException("问题为空、过长或包含空字符。");
        // The native image path supplies each model's role and media tokens.
        // Gemma's template trims each text item before joining it to the images.
        if(visual)return (model==ModelStore.GEMMA?q.trim():q).getBytes(StandardCharsets.UTF_8);
        boolean enabled=cfg.budget>0;
        String head=model==LFM3?"<|startoftext|>":model==0?"<s>":"";
        String user="<|im_start|>user\n",end="<|im_end|>\n";
        String assistant="<|im_start|>assistant\n";
        String previous=assistant+(model==LFM3?"<think></think>":"<think>\n\n</think>\n\n");
        String current=enabled?assistant+(model==LFM3?"<think>":"<think>\n"):previous;
        // The 3.8 and 4 templates retain the empty thought block in prior turns.
        if(ModelStore.fourth(model)){
            head="<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n";
            current=previous=assistant+"<think></think>";
        }else if(ModelStore.qwen(model)&&model!=ModelStore.QWEN27)previous=assistant;
        if(model==ModelStore.GEMMA){
            head=enabled?"<bos><|turn>system\n<|think|>\n<turn|>\n":"<bos>";
            user="<|turn>user\n";end="<turn|>\n";current=previous="<|turn>model\n";
        }else if(model==ModelStore.HORIZON){
            head="<|ifm|begin_of_text|>";user="<|ifm|im_start|>user\n";end="<|ifm|im_end|>";
            assistant="<|ifm|im_start|>assistant\n";
            previous=assistant+"<ifm|think>\n</ifm|think>\n";
            String tag="low".equals(cfg.effort)?"think_faster":"medium".equals(cfg.effort)?"think_fast":"think";
            current=enabled?assistant+"<ifm|"+tag+">\n":previous;
        }
        StringBuilder text=new StringBuilder(head);
        for(String[] pair:turns){
            if(pair==null||pair.length!=2||pair[0]==null||pair[1]==null||
                    pair[0].indexOf('\0')>=0||pair[1].indexOf('\0')>=0)
                throw new IOException("对话记录不完整。");
            text.append(user).append(clean(pair[0])).append(end).append(previous).append(clean(pair[1])).append(end);
            if(text.length()>2000000)throw new IOException("对话超长，请点右上角加号新建对话。");
        }
        text.append(user).append(clean(q)).append(end).append(current);
        return text.toString().getBytes(StandardCharsets.UTF_8);
    }
    // Only permit diagnostic counters and fixed hardware identifiers. Never echo
    // native text, token positions, per-block routing decisions or generated code.
    private static final Pattern METRICS=Pattern.compile(
        "(?:sparse (?:prefill|decode|anchor_summary|configured|decode configured|reserve phase=(?:prefill|decode))|"+
        "code anchor|joint(?: scheduled| active| inactive| reference)?|"+
        "session allocation|vision (?:loading device=(?:CPU|HTP0|GPUOpenCL)|ready|prompt|evaluated))"+
        "(?: (?:step|queries|selected_queries_total|valid|padded|keep|layers|dense|rank_ms|copy_ms|fa_ms|prefix_ms|"+
        "rebuilds|appends|used_per_layer|extra_blocks_total|mode|approximate|block|prefix|recent|dynamic|min_query|"+
        "refresh|fuse|fused_ms|fences|count|ms|min|verify|real|resets|updates|kv_ms|attention_ms|submit_ms|verify_ms|gpu_vs_htp_max_relative_l2|"+
        "model|context|used|skipped_cpu|skipped_window|shared|cache_bytes|htp_max_relative_l2|"+
        "prefill|decode_layers|reserve_ms|bytes|rows|head|dim|relative_l2|max_abs|"+
        "threads|min_tokens|max_tokens|images|load_ms|tokens|image_tokens|positions|chunks|elapsed_ms|accel_layers|safe_host)"+
        "=-?[0-9]+(?:[.][0-9]+)?(?:[eE][+-]?[0-9]+)?)+");
    private static final Pattern HARDWARE=Pattern.compile(
        "session memory device=(?:HTP0|Vulkan0|CPU|host) buffer=(?:HTP0|Vulkan0|CPU|CPU_Mapped)(?:-HOST)? weight_bytes=[0-9]+ context_bytes=[0-9]+ compute_bytes=[0-9]+"+
        "|session device name=HTP0 description=Hexagon async=[01] events=[01]"+
        "|session device=(?:HTP0|CPU) threads=[0-9]+ ctx=[0-9]+ batch=[0-9]+ ubatch=[0-9]+ cache=q8_0"+
        "|ggml-hex: HTP0 hwinfo: threads [0-9]+, hvx [0-9]+, hmx [0-9]+, vtcm [0-9]+ MB"+
        "|load_tensors: offloaded [0-9]+/[0-9]+ layers to GPU"+
        "|(?:load_tensors|llama_kv_cache): +HTP0 (?:model|KV) buffer size = +[0-9.]+ MiB");
    static String diagnostic(String row) {
        if(row.length()>1024)return null;
        if(row.matches("vision image=[0-3] width=[0-9]+ height=[0-9]+")||row.equals("vision library error"))return row;
        if(row.startsWith("sparse error="))return "sparse error";
        if(row.startsWith("joint error="))return "joint error";
        if(row.contains("CANNOT LINK")||row.contains("libcdsprpc.so")&&row.contains("not found"))
            return "runtime link error";
        if(row.contains("alloc")&&row.contains("failed"))return "allocation failed";
        if(row.startsWith("ggml-hex: HTP0 new session"))return "HTP0 new session";
        return METRICS.matcher(row).matches()||HARDWARE.matcher(row).matches()?row:null;
    }
    private void drain(final Process p){
        Thread err=new Thread(()->{
            try(BufferedReader r=new BufferedReader(new InputStreamReader(p.getErrorStream(),StandardCharsets.UTF_8))){
                String row;
                while((row=r.readLine())!=null){
                    row=diagnostic(row);
                    if(row==null)continue;
                    synchronized(trace){
                        if(p!=process)break;
                        trace.append(row).append('\n');
                        if(trace.length()>32000)trace.delete(0,12000);
                    }
                    android.util.Log.i("CodebookEngine",row);
                }
            }catch(IOException ignored){}
        },"inference-diagnostics");
        err.setDaemon(true);err.start();
    }
    private String receive() throws IOException {
        int len=output.readInt();
        if(len<0||len>4194304)throw new IOException("本机推理进程返回了异常数据。");
        byte[] data=new byte[len];output.readFully(data);
        return new String(data,StandardCharsets.UTF_8);
    }
    static final class NativeFailure extends IOException {
        // E frames contain short application messages. Keep paths and multiline runtime logs out of chat.
        private static final Pattern MESSAGE=Pattern.compile("[\\u4e00-\\u9fff0-9 ，、：-]+。|"+
                "未找到计算设备 HTP0。|请为图片问答选择千问 3[.]5 视觉模型。");
        NativeFailure(String message){
            super(message!=null&&message.length()<=160&&MESSAGE.matcher(message).matches()
                    ?message:"本机推理未完成，请检查模型设置后重试。");
        }
    }
    static IOException failure(IOException ex,int model,Mode mode,boolean cpu,boolean debug,String tail,boolean exited){
        // The worker can exit as soon as it sends an E frame. Preserve its specific
        // rejection for extended settings, even if stderr also reported allocation failure.
        if((debug||model==ModelStore.FLASH)&&ex instanceof NativeFailure)return ex;
        if(mode!=null&&mode.sparse&&tail.contains("sparse error"))
            return new IOException("长文速读未完成，请在设置中选择「完整注意力」后重试。",ex);
        if(mode!=null&&mode.joint&&tail.contains("joint error"))
            return new IOException("双设备计算未完成，请在设置中取消勾选「双设备」后重试。",ex);
        if(tail.contains("runtime link error"))
            return new IOException("系统未能加载骁龙运行库。",ex);
        if(tail.contains("allocation failed"))
            return new IOException(ChatStore.supportsCpu(model)&&!cpu?"内存分配失败。请在设置中选择兼容模式，或换用更小的模型。":
                    "内存分配失败，请关闭占用内存较多的应用或使用更小的模型。",ex);
        if(ex instanceof EOFException||exited)
            return new IOException(ChatStore.supportsCpu(model)&&!cpu?"本机推理中断，请在设置中选择兼容模式后重试。":"本机推理进程中断，请重新发送。",ex);
        return ex;
    }
    private static int integer(JSONObject report,String name) throws IOException {
        return counter(report.opt(name));
    }
    static int counter(Object value) throws IOException {
        if(!(value instanceof Integer||value instanceof Long)||((Number)value).longValue()!=((Number)value).intValue())
            throw new IOException("引擎缺少有效的计数。");
        return ((Number)value).intValue();
    }
    static String weightSummary(int model,Object quant,Object bytes,Object params) throws IOException {
        if(!ModelStore.isModel(model))throw new IOException("模型编号无效。");
        String expected=ModelStore.quantization(model);
        if(!expected.equals(quant)||
                !(bytes instanceof Long||bytes instanceof Integer)||!(params instanceof Long||params instanceof Integer))
            throw new IOException("量化格式或权重统计与模型清单不符。");
        long size=((Number)bytes).longValue(), n=((Number)params).longValue();
        long maxBytes=ModelStore.SIZES[model]+(model==ModelStore.FLASH?ModelStore.SIZES[ModelStore.TABLE]:0);
        if(size<=0||size>maxBytes||n<=0||size>4.0*n||
                (model==ModelStore.FLASH ? n!=56376690560L||size!=21261327872L :
                 model==ModelStore.QWEN27 ? n!=26895998464L||size!=7195047936L :
                 model==ModelStore.V3 ? n!=8999892096L||size!=4543681024L :
                 model==ModelStore.PREVIEW ? n!=8999835008L||size!=4543648912L :
                 model==ModelStore.QWEN9_Q3 ? n!=8953803264L||size!=4662675456L : n>size*2))
            throw new IOException("权重统计超出范围。");
        return String.format(Locale.CHINA,"%s  ·  权重平均 %.4f 位/参数",expected,8.0*size/n);
    }
    static String program(int model){return model==ModelStore.FLASH?"libsession-flash.so":"libsession.so";}
    static final class FlashStop extends InterruptedException {
        FlashStop(String reason){super(reason);}
    }
    static IOException flashFailure(IOException reason,int window,int maximum){
        String detail=reason instanceof NativeFailure?reason.getMessage():new NativeFailure(reason.getMessage()).getMessage();
        return new IOException(String.format(Locale.CHINA,
                "千问 4 原版未完成本轮推理（窗口 %,d，正文上限 %,d）。\n%s",window,maximum,detail),reason);
    }
    static String flashStopReason(int thermal,boolean lowMemory){
        if(thermal<0||thermal>6)return "无法确认系统温控状态。";
        if(thermal>=PowerManager.THERMAL_STATUS_SEVERE)return "系统报告严重限频，请等手机降温后再试。";
        return lowMemory?"系统报告内存不足，请释放内存后再试。":null;
    }
    private static final class FlashHealth {
        final ActivityManager manager;
        final ActivityManager.MemoryInfo memory=new ActivityManager.MemoryInfo();
        final PowerManager power;
        long next;
        FlashHealth(Context context) throws FlashStop{
            manager=context.getSystemService(ActivityManager.class);
            power=context.getSystemService(PowerManager.class);
            if(manager==null||power==null||Build.VERSION.SDK_INT<29)
                throw new FlashStop("无法确认系统温控和内存状态。");
        }
        void check() throws FlashStop{
            long now=SystemClock.elapsedRealtime();
            if(now<next)return;
            next=now+1000;
            try{
                manager.getMemoryInfo(memory);
                String reason=flashStopReason(power.getCurrentThermalStatus(),memory.lowMemory);
                if(reason!=null)throw new FlashStop(reason);
            }catch(RuntimeException e){throw new FlashStop("无法读取系统温控或内存状态。");}
        }
    }
    static void checkFlash(Session cfg,int enabled,int rows,int stride,int skipped,int debug,int actualWindow) throws IOException{
        if(cfg.model!=ModelStore.FLASH||!cfg.plan.cpu||cfg.mode!=Mode.FULL||cfg.budget!=0||
                debug!=(cfg.debug?1:0)||actualWindow!=cfg.ctx)
            throw new NativeFailure("原版返回的窗口或调试档位不一致，已停止加载。");
        if(enabled!=1||rows!=4096||stride!=72||skipped!=30)
            throw new NativeFailure("词组表映射或行缓存校验失败。");
    }
    static String rowSummary(Session cfg,int hits,int misses,int processed,int decoded,int generated,int prompt,int reused) throws IOException{
        // A natural stop follows a decoded answer. The final capped token is emitted without another prediction.
        if(cfg.model!=ModelStore.FLASH||hits<0||misses<0||processed<0||decoded<0||generated<1||generated>cfg.maximum||
                prompt<1||prompt>cfg.ctx-cfg.total||reused<0||reused>prompt||decoded!=prompt-reused||
                processed!=(long)decoded+generated-(generated==cfg.maximum?1:0)||
                processed>cfg.ctx||(long)hits+misses!=16L*processed)
            throw new NativeFailure("词组表读取统计不完整。");
        return "\n词组表缓存 4,096 行  ·  命中 "+hits+" 行，未命中 "+misses+" 行";
    }
    private void start(File file,Session cfg,File projector,List<File> images,Listener l,int version) throws Exception {
        Plan plan=cfg.plan;
        Mode mode=cfg.mode;
        int model=cfg.model,ctx=cfg.ctx;
        String device=plan.device(),kv="q8_0";
        int batch=plan.batch,ubatch=plan.ubatch;
        ModelStore shards=model==ModelStore.FLASH?new ModelStore(app,model):null;
        ModelStore.Pair pair=shards==null?null:shards.verifiedPair();
        if(pair!=null&&!pair.first.equals(file))throw new IOException("模型分片已变化，请重新校验。");
        String key=cfg.key(file)+(pair==null?"":"#"+pair.key);
        if(images.isEmpty()&&projector==null&&loaded()&&identity.equals(key))return;
        synchronized(lock){
            if(version!=revision || cancelled)throw new InterruptedException();
            terminate();
        }
        l.onProgress(!images.isEmpty()?"正在载入本地模型和图片识别组件…":"正在载入本地模型  ·  "+mode.title+"…");
        File exe=new File(lib,program(model));
        if(!exe.canExecute())throw new IOException("本地推理程序不可用，请检查应用安装。");
        ProcessBuilder builder=new ProcessBuilder(exe.getAbsolutePath(),file.getAbsolutePath(),device,
            Integer.toString(ctx),Integer.toString(batch),Integer.toString(ubatch),Integer.toString(plan.threads),kv);
        builder.directory(lib);
        Map<String,String> env=builder.environment();
        env.put("LD_LIBRARY_PATH",lib.getAbsolutePath()+":/vendor/lib64");
        parameters(env,cfg,projector,images);
        if(pair!=null)env.put("CB_SPLIT_TABLE",pair.second.getAbsolutePath());
        env.put("ADSP_LIBRARY_PATH",lib.getAbsolutePath());
        env.put("GGML_HEXAGON_LIBHTP_DIR",lib.getAbsolutePath());
        env.put("GGML_OPENCL_KERNEL_CACHE_DIR",cache.getAbsolutePath());
        env.put("TMPDIR",cache.getAbsolutePath());env.put("HOME",cache.getAbsolutePath());
        env.put("XDG_CACHE_HOME",cache.getAbsolutePath());env.put("HF_HUB_OFFLINE","1");
        synchronized(trace){trace.setLength(0);}
        Process p;
        try{p=builder.start();}
        catch(IOException e){throw new IOException("无法启动本机推理进程，请检查应用安装。",e);}
        synchronized(lock){
            if(version!=revision||cancelled){p.destroyForcibly();throw new InterruptedException();}
            process=p;
        }
        drain(p);
        input=new DataOutputStream(new BufferedOutputStream(p.getOutputStream()));
        output=new DataInputStream(new BufferedInputStream(p.getInputStream()));
        int k=output.readUnsignedByte();String s=receive();
        if(k=='E')throw new NativeFailure(s);
        JSONObject report=new JSONObject(s);
        cfg.checkReady(integer(report,"model"),report.opt("mode"),integer(report,"thinking_budget"),report.opt("effort"));
        if(pair!=null){
            checkFlash(cfg,integer(report,"mapped"),integer(report,"row_capacity"),integer(report,"row_bytes"),
                    integer(report,"skipped"),integer(report,"debug_limits"),integer(report,"ctx"));
            if(!pair.key.equals(shards.verifiedPair().key))throw new NativeFailure("加载时分片发生变化，请重新校验。");
        }
        if(k!='R'||report.getInt("ctx")!=ctx||!device.equals(report.getString("device"))||
                !kv.equals(report.getString("cache"))||report.getInt("batch")!=batch||report.getInt("ubatch")!=ubatch)
            throw new IOException("计算设备、窗口或分批大小与设置不一致。");
        if(report.optInt("images",0)!=images.size())throw new IOException("图片数量不匹配，请重新选择。");
        weights=weightSummary(model,report.opt("quantization"),report.opt("weight_bytes"),report.opt("parameters"));
        identity=images.isEmpty()?key:"";
        android.util.Log.i("CodebookEngine","ready model="+model+" mode="+mode.name()+" ctx="+ctx+
            " thinking_budget="+cfg.budget+" effort="+cfg.effort+" device="+device+" cache="+kv+" batch="+batch+" ubatch="+ubatch+" load_ms="+report.optDouble("load_ms")+
            " images="+images.size()+" vision_load_ms="+report.optDouble("vision_load_ms",0));
    }
    Output generate(int version,File file,int model,int ctx,Mode mode,boolean cpu,File projector,List<File> images,
                    List<String[]> turns,String q,int max,int thinkingBudget,String effort,Listener l) throws Exception {
        return generate(version,file,model,ctx,mode,cpu,projector,images,turns,q,max,thinkingBudget,effort,l,false);
    }
    Output generate(int version,File file,int model,int ctx,Mode mode,boolean cpu,File projector,List<File> images,
                    List<String[]> turns,String q,int max,int thinkingBudget,String effort,Listener l,boolean debug) throws Exception {
        long begin=SystemClock.elapsedRealtime();
        synchronized(lock){
            if(version!=revision)throw new InterruptedException("已停止生成。");
            if(running)throw new IllegalStateException("上一个回答正在生成。");
            cancelled=false;running=true;stats="";
        }
        boolean reuse=false;
        try{
            Session cfg=new Session(model,ctx,mode,cpu,max,thinkingBudget,effort,debug);
            Plan plan=cfg.plan;
            if(file==null||!file.isFile()||!file.canRead()||!file.getName().equals(ModelStore.FILES[model])||
                    file.length()!=ModelStore.SIZES[model])
                throw new IOException("模型文件不完整，请重新校验。");
            if(images==null||turns==null||l==null)throw new IOException("请求数据不完整。");
            byte[] b=prompt(cfg,turns,q,!images.isEmpty());
            FlashHealth health=model==ModelStore.FLASH?new FlashHealth(app):null;
            if(health!=null)health.check();
            start(file,cfg,projector,images,l,version);
            if(health!=null)health.check();
            l.onProgress(images.isEmpty()?"正在读取输入…":"正在读取 "+images.size()+" 张图片…");
            cfg.writeRequest(input,b);
            Generation stream=new Generation(cfg);
            long first=-1;
            while(true){
                if(cancelled||revision!=version)throw new InterruptedException();
                int k=output.readUnsignedByte();
                String data=receive();
                if(k=='H'||k=='T'){
                    stream.append((char)k,data);
                    if(k=='T'&&first<0&&!data.trim().isEmpty())first=SystemClock.elapsedRealtime()-begin;
                }else if(k=='C'){
                    JSONObject c=new JSONObject(data);
                    Output update=stream.counts(integer(c,"thinking_tokens"),integer(c,"answer_tokens"));
                    if(update!=null)l.onOutput(update);
                }else if(k=='P'){
                    JSONObject p=new JSONObject(data);
                    l.onProgress("正在读取输入　"+p.getInt("done")+" / "+p.getInt("total")+" 词元");
                }else if(k=='E'){
                    NativeFailure failure=new NativeFailure(data);
                    reuse=images.isEmpty()&&failure.getMessage().startsWith("上下文不足：");
                    throw failure;
                }else if(k=='D'){
                    JSONObject d=new JSONObject(data);
                    long elapsed=SystemClock.elapsedRealtime()-begin;
                    int generated=integer(d,"generated");
                    int thought=integer(d,"thinking_tokens"),truncated=integer(d,"thinking_truncated");
                    int answerTokens=integer(d,"answer_tokens");
                    int sparse=integer(d,"sparse_layers"),joint=integer(d,"joint_layers");
                    int jointSteps=integer(d,"joint_steps");
                    cfg.checkCounters(generated,thought,truncated,answerTokens,sparse,joint,jointSteps);
                    Output result=stream.finish(thought,answerTokens);
                    if(result.answer.trim().isEmpty()||first<0)throw new IOException("模型未返回正文。");
                    int reused=d.getInt("reused");
                    int count=d.getInt("prompt");
                    double speed=d.getDouble("tps");
                    // There is no interval between successive tokens for a one-token reply.
                    stats=String.format(Locale.CHINA,"首字 %.1f 秒",first/1000.);
                    if(generated>1&&speed>0&&Double.isFinite(speed))
                        stats+=String.format(Locale.CHINA,"  ·  每秒 %.1f 个词元",speed);
                    stats+=String.format(Locale.CHINA,"\n输入 %,d  ·  复用 %,d  ·  输出 %,d",count,reused,generated);
                    stats+="\n"+ModelStore.TITLES[model]+"  ·  "+plan.description();
                    stats+="\n"+weights+cfg.attentionSummary(sparse,joint,jointSteps);
                    if(model==ModelStore.FLASH)stats+=rowSummary(cfg,integer(d,"row_hits"),integer(d,"row_misses"),
                            integer(d,"row_tokens"),integer(d,"decoded"),generated,integer(d,"prompt"),integer(d,"reused"));
                    if(cfg.budget>0){
                        String strength=model!=ModelStore.HORIZON?"":"high".equals(effort)?"高":"medium".equals(effort)?"中":"低";
                        stats+="\n思考"+strength+"（含标记） "+thought+" / "+cfg.budget+" 个词元"+
                                (thought==cfg.budget?"（已达上限）":truncated==1?"（提前结束）":"");
                    }
                    stats+="\n正文 "+answerTokens+" / "+cfg.maximum+" 个词元";
                    if(!images.isEmpty()){
                        if(d.getInt("images")!=images.size()||d.getInt("image_tokens")<=0)
                            throw new IOException("模型未能读取所有图片，请重新选择。");
                        stats+="\n本轮读取 "+images.size()+" 张图片 · "+d.getInt("image_tokens")+" 个图像词元";
                    }
                    if(d.optInt("limit")==1)stats+="\n已达正文上限";
                    android.util.Log.i("CodebookEngine","turn first_visible_ms="+first+" elapsed_ms="+elapsed+
                        " prompt="+count+" reused="+reused+" generated="+generated+" tps="+speed+
                        " thinking_tokens="+thought+" thinking_truncated="+truncated+" answer_tokens="+answerTokens+
                        " sparse_layers="+sparse+" joint_layers="+joint+" joint_steps="+jointSteps+
                        " prefill_ms="+d.optDouble("prefill_ms")+" total_ms="+d.optDouble("total_ms")+" limit="+d.optInt("limit")+
                        " images="+images.size()+" image_tokens="+d.optInt("image_tokens")+" positions="+d.optInt("positions")+
                        " vision_eval_ms="+d.optDouble("vision_eval_ms",0));
                    reuse=images.isEmpty();return result;
                }else throw new IOException("本机推理进程返回了未知消息。");
                if(health!=null)health.check();
            }
        }catch(Exception ex){
            if(cancelled||revision!=version)throw new InterruptedException("已停止生成。");
            if(ex instanceof IOException&&process!=null){
                String tail;
                synchronized(trace){tail=trace.toString();}
                Process worker=process;
                IOException reason=failure((IOException)ex,model,mode,cpu,debug,tail,worker!=null&&!worker.isAlive());
                if(model==ModelStore.FLASH)throw flashFailure(reason,ctx,max);
                throw reason;
            }
            if(model==ModelStore.FLASH&&ex instanceof org.json.JSONException)
                throw flashFailure(new NativeFailure("原版返回的数据不完整，请核对应用版本。"),ctx,max);
            throw ex;
        }finally{
            synchronized(lock){if(!reuse)terminate();running=false;}
        }
    }
}
