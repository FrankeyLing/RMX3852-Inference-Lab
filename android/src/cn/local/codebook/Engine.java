package cn.local.codebook;

import android.content.Context;
import android.os.SystemClock;
import org.json.JSONObject;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.regex.Pattern;

public final class Engine {
    // The native sparse path only understands the six global layers of this model.
    static final int LFM3=1;
    static final int JOINT_MIN=31488;
    private static final int SPARSE_KEEP=3584;
    private static final int SPARSE_MIN=3072, SPARSE_MAX=32768;
    private static final int SPARSE_DECODE_KEEP=4096;
    private static final int SPARSE_DECODE_REFRESH=32;
    private static final int SPARSE_BATCH=512, SPARSE_UBATCH=512;
    private static final int BLOCK=256;
    private static final String ON="1", OFF="0";
    static final int GENERAL_WINDOW=16384;
    static final int QWEN9_LAYERS=14, GEMMA_LAYERS=21, HORIZON_LAYERS=14;
    static final String VISION_DEVICE="CPU";
    static final int VISION_MIN_TOKENS=8, VISION_MAX_TOKENS=512;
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
            return cpu?"兼容模式 · 中央处理器":layers>0?"Hexagon 加速 "+layers+" 层":"骁龙 Hexagon 加速";
        }
    }
    static Plan plan(int model,Mode mode,boolean cpu){
        if(!ModelStore.isModel(model)||mode==null||model!=LFM3&&mode!=Mode.FULL||
                cpu&&!ModelStore.general(model))throw new IllegalArgumentException("此模型不支持所选计算方式。");
        if(cpu)return new Plan(128,64,4,0,false,true);
        switch(model){
            case ModelStore.QWEN4: return new Plan(512,256,5,0,false,false);
            case ModelStore.QWEN9: return new Plan(256,128,5,QWEN9_LAYERS,true,false);
            case ModelStore.GEMMA: return new Plan(256,128,5,GEMMA_LAYERS,true,false);
            case ModelStore.HORIZON: return new Plan(256,128,5,HORIZON_LAYERS,true,false);
            case ModelStore.QWEN_SMALL: return new Plan(1024,512,5,0,false,false);
            case LFM3: return new Plan(mode.sparse?SPARSE_BATCH:512,mode.sparse?SPARSE_UBATCH:256,5,0,false,false);
            case 0: return new Plan(256,128,5,0,false,false);
            default: throw new IllegalArgumentException("模型配置不存在。");
        }
    }
    static boolean validWindow(int model,int ctx){
        return ModelStore.isModel(model)&&(ModelStore.general(model)?ctx==GENERAL_WINDOW||ctx==8192||ctx==4096:ctx==32768||ctx==65536);
    }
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
        boolean sparseDecode(){return sparse&&!joint;}
    }
    // Clear inherited flags as well as setting each active path. A sparse decoder
    // and a joint decoder cannot own the same attention graph.
    static void configure(Map<String,String> env,int model,Mode mode) throws IOException {
        if(!ModelStore.isModel(model)||mode==null)
            throw new IOException("模型或计算模式无效，请重新选择。");
        if(model!=LFM3&&mode!=Mode.FULL)
            throw new IOException("当前模型不支持所选的长文模式。");
        for(String name:new String[]{"CB_SPARSE","CB_SPARSE_KEEP","CB_SPARSE_DECODE_KEEP",
                "CB_SPARSE_DECODE_REFRESH","CB_SPARSE_FUSE","CB_CODE_ANCHORS","CB_DECODE_ANCHORS",
                "CB_JOINT","CB_JOINT_MIN","CB_JOINT_VERIFY","CB_ACCEL_LAYERS","CB_SAFE_HOST",
                "CB_MMPROJ","CB_IMAGES","CB_VISION_DEVICE","CB_IMAGE_TOKENS","CB_IMAGE_MIN_TOKENS",
                "GGML_HEXAGON_GDN_SELECT","GGML_HEXAGON_SSM_SELECT"})env.remove(name);
        if(ModelStore.general(model)){
            env.put("CB_SPARSE",OFF);env.put("CB_JOINT",OFF);
        }
        if(model!=LFM3)return;
        if(mode.sparse&&(SPARSE_KEEP<SPARSE_MIN||SPARSE_KEEP>SPARSE_MAX||SPARSE_KEEP%BLOCK!=0||
                SPARSE_BATCH<=0||SPARSE_UBATCH>SPARSE_BATCH||SPARSE_UBATCH%BLOCK!=0||
                SPARSE_UBATCH<BLOCK||SPARSE_UBATCH>512))
            throw new IOException("长文速读的读取参数无效，请改用完整注意力。");
        if(mode.sparseDecode()&&(SPARSE_DECODE_KEEP<SPARSE_MIN||SPARSE_DECODE_KEEP>SPARSE_MAX||
                SPARSE_DECODE_KEEP%BLOCK!=0||SPARSE_DECODE_REFRESH<1||SPARSE_DECODE_REFRESH>128))
            throw new IOException("长文速读的生成参数无效，请改用完整注意力。");
        if(mode.joint&&(JOINT_MIN<4096||JOINT_MIN>65536))
            throw new IOException("双设备启用长度无效，请选择单设备模式。");
        env.put("CB_SPARSE",mode.sparse?ON:OFF);
        if(mode.sparse)env.put("CB_SPARSE_KEEP",Integer.toString(SPARSE_KEEP));
        env.put("CB_SPARSE_DECODE_KEEP",mode.sparseDecode()?Integer.toString(SPARSE_DECODE_KEEP):OFF);
        if(mode.sparseDecode())env.put("CB_SPARSE_DECODE_REFRESH",Integer.toString(SPARSE_DECODE_REFRESH));
        env.put("CB_SPARSE_FUSE",mode.sparseDecode()?ON:OFF);
        env.put("CB_CODE_ANCHORS",mode.sparseDecode()?ON:OFF);
        env.put("CB_JOINT",mode.joint?ON:OFF);
        if(mode.joint)env.put("CB_JOINT_MIN",Integer.toString(JOINT_MIN));
    }

    static void parameters(Map<String,String> env,int model,Mode mode,Plan plan,File projector,List<File> images) throws IOException{
        configure(env,model,mode);
        if(plan.host)env.put("CB_SAFE_HOST",ON);
        if(plan.layers>0)env.put("CB_ACCEL_LAYERS",Integer.toString(plan.layers));
        if(ModelStore.qwen(model)&&!plan.cpu){
            env.put("GGML_HEXAGON_GDN_SELECT",ON);
            env.put("GGML_HEXAGON_SSM_SELECT",ON);
        }
        env.remove("GGML_HEXAGON_NHMX");
        if(images.isEmpty()){
            if(projector!=null)throw new IOException("纯文字提问不加载图片识别组件。");
            return;
        }
        if(model!=ModelStore.QWEN4||images.size()>3)
            throw new IOException("请使用 Qwen3.5-4B 并选择一至三张图片。");
        if(projector==null||!projector.isFile()||!projector.canRead()||projector.length()!=ModelStore.SIZES[ModelStore.PROJECTOR])
            throw new IOException("请先导入图片识别组件。");
        StringJoiner paths=new StringJoiner(":");
        for(File image:images){
            if(image==null||!image.isAbsolute()||image.getPath().contains(":")||!image.isFile()||
                    !image.canRead()||image.length()==0)throw new IOException("本次图片已失效，请重新选择。");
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
        env.put("CB_IMAGE_TOKENS",Integer.toString(VISION_MAX_TOKENS));
        env.put("CB_IMAGE_MIN_TOKENS",Integer.toString(VISION_MIN_TOKENS));
    }

    public interface Listener {
        void onText(String fullText);
        void onProgress(String text);
    }
    private final File lib,cache;
    private volatile Process process;
    private DataOutputStream input;
    private DataInputStream output;
    private volatile boolean cancelled;
    private volatile String identity="";
    private String stats="";
    private final Object lock=new Object();
    private volatile boolean running;
    private volatile int revision=0;
    private final StringBuilder trace=new StringBuilder();

    Engine(Context c) {
        this.lib=new File(c.getApplicationInfo().nativeLibraryDir);
        this.cache=c.getCacheDir();
    }
    String stats(){return stats;}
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
    private static String clean(int model,String s) {
        if(!ModelStore.general(model))
            return s.replace("<|im_start|>","<\u200b|im_start|>").replace("<|im_end|>","<\u200b|im_end|>")
                    .replace("<|endoftext|>","<\u200b|endoftext|>").replace("<|startoftext|>","<\u200b|startoftext|>");
        return s.replace("<|","<\u200b|").replace("<turn|>","<\u200bturn|>")
                .replace("<ifm|","<\u200bifm|").replace("</ifm|","</\u200bifm|")
                .replace("<bos>","<\u200bbos>").replace("<eos>","<\u200beos>");
    }
    static byte[] prompt(int model,List<String[]> turns,String q,boolean visual) throws IOException {
        if(!ModelStore.isModel(model)||visual&&model!=ModelStore.QWEN4)throw new IOException("模型和问题类型不匹配。");
        if(q.trim().isEmpty()||q.length()>2000000)throw new IOException("问题为空或输入过长。");
        // Native vision wraps only the current question. No role labels, image tags or prior turns here.
        if(visual)return q.getBytes(StandardCharsets.UTF_8);
        String head=model==LFM3?"<|startoftext|>":model==0?"<s>":"";
        String u="<|im_start|>user\n",end="<|im_end|>\n";
        String a="<|im_start|>assistant\n"+(model==LFM3?"<think></think>":"<think>\n\n</think>\n\n");
        if(model==ModelStore.GEMMA){
            head="<bos>";u="<|turn>user\n";end="<turn|>\n";a="<|turn>model\n";
        }else if(model==ModelStore.HORIZON){
            head="<|ifm|begin_of_text|>";u="<|ifm|im_start|>user\n";end="<|ifm|im_end|>";
            a="<|ifm|im_start|>assistant\n<ifm|think>\n</ifm|think>\n";
        }
        StringBuilder text=new StringBuilder(head);
        for(String[] t:turns){
            text.append(u).append(clean(model,t[0])).append(end).append(a).append(clean(model,t[1])).append(end);
            if(text.length()>2000000)throw new IOException("对话超长，请点右上角加号新建对话。");
        }
        text.append(u).append(clean(model,q)).append(end).append(a);
        return text.toString().getBytes(StandardCharsets.UTF_8);
    }
    // Only permit diagnostic counters and fixed hardware identifiers. Never echo
    // native text, token positions, per-block routing decisions or generated code.
    private static final Pattern METRICS=Pattern.compile(
        "(?:sparse (?:prefill|decode|anchor_summary|configured|decode configured)|code anchor|joint(?: scheduled| active)?|"+
        "session allocation|vision (?:loading device=(?:CPU|HTP0|GPUOpenCL)|ready|prompt|evaluated))"+
        "(?: (?:step|queries|selected_queries_total|valid|padded|keep|layers|dense|rank_ms|copy_ms|fa_ms|prefix_ms|"+
        "rebuilds|appends|used_per_layer|extra_blocks_total|mode|approximate|block|prefix|recent|dynamic|min_query|"+
        "refresh|fuse|fused_ms|fences|count|ms|min|verify|real|resets|updates|kv_ms|attention_ms|submit_ms|verify_ms|gpu_vs_htp_max_relative_l2|"+
        "threads|min_tokens|max_tokens|images|load_ms|tokens|image_tokens|positions|chunks|elapsed_ms|accel_layers|safe_host)"+
        "=-?[0-9]+(?:[.][0-9]+)?(?:[eE][+-]?[0-9]+)?)+");
    private static final Pattern HARDWARE=Pattern.compile(
        "session memory device=(?:HTP0|Vulkan0|CPU) buffer=(?:HTP0|Vulkan0|CPU)(?:-HOST)? weight_bytes=[0-9]+ context_bytes=[0-9]+ compute_bytes=[0-9]+"+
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
    private void start(File file,int model,int ctx,Mode mode,Plan plan,File projector,List<File> images,Listener l,int version) throws Exception {
        String device=plan.device();
        String kv="q8_0";
        int batch=plan.batch,ubatch=plan.ubatch;
        String key=file.getAbsolutePath()+"#"+ctx+device+kv+mode.name()+"#"+batch+"/"+ubatch+"#"+plan.layers;
        if(images.isEmpty()&&projector==null&&loaded()&&identity.equals(key))return;
        synchronized(lock){
            if(version!=revision || cancelled)throw new InterruptedException();
            terminate();
        }
        l.onProgress(!images.isEmpty()?"正在载入本地模型和图片识别组件…":"正在载入本地模型  ·  "+(model==LFM3?mode.title:plan.description())+"…");
        File exe=new File(lib,"libsession.so");
        if(!exe.canExecute())throw new IOException("本地推理程序不可用，请检查应用安装。");
        ProcessBuilder builder=new ProcessBuilder(exe.getAbsolutePath(),file.getAbsolutePath(),device,
            Integer.toString(ctx),Integer.toString(batch),Integer.toString(ubatch),Integer.toString(plan.threads),kv);
        builder.directory(lib);
        Map<String,String> env=builder.environment();
        env.put("LD_LIBRARY_PATH",lib.getAbsolutePath()+":/vendor/lib64");
        env.put("CB_NO_THINK","1");
        env.put("ADSP_LIBRARY_PATH",lib.getAbsolutePath());
        env.put("GGML_HEXAGON_LIBHTP_DIR",lib.getAbsolutePath());
        env.put("GGML_HEXAGON_MM_SELECT","3");
        env.put("GGML_HEXAGON_FA_SELECT",model!=0?"4":"3");
        parameters(env,model,mode,plan,projector,images);
        if(model!=0)env.put("GGML_HEXAGON_OPPOLL","1");
        env.put("GGML_HEXAGON_OPLOWER","0");
        env.put("GGML_OPENCL_KERNEL_CACHE_DIR",cache.getAbsolutePath());
        env.put("TMPDIR",cache.getAbsolutePath());env.put("HOME",cache.getAbsolutePath());
        env.put("XDG_CACHE_HOME",cache.getAbsolutePath());env.put("HF_HUB_OFFLINE","1");
        synchronized(trace){trace.setLength(0);}
        Process p=builder.start();
        synchronized(lock){
            if(version!=revision||cancelled){p.destroyForcibly();throw new InterruptedException();}
            process=p;
        }
        drain(p);
        input=new DataOutputStream(new BufferedOutputStream(p.getOutputStream()));
        output=new DataInputStream(new BufferedInputStream(p.getInputStream()));
        int k=output.readUnsignedByte();String s=receive();
        if(k=='E')throw new IOException(s);
        JSONObject report=new JSONObject(s);
        if(k!='R'||report.getInt("ctx")!=ctx||!device.equals(report.getString("device"))||
                !kv.equals(report.getString("cache"))||report.getInt("batch")!=batch||report.getInt("ubatch")!=ubatch)
            throw new IOException("计算设备、窗口或分批大小与设置不一致。");
        if(report.optInt("images",0)!=images.size())throw new IOException("图片数量不匹配，请重新选择。");
        identity=images.isEmpty()?key:"";
        android.util.Log.i("CodebookEngine","ready model="+model+" mode="+mode.name()+" ctx="+ctx+
            " device="+device+" cache="+kv+" batch="+batch+" ubatch="+ubatch+" load_ms="+report.optDouble("load_ms")+
            " images="+images.size()+" vision_load_ms="+report.optDouble("vision_load_ms",0));
    }
    String generate(File file,int model,int ctx,Mode mode,boolean cpu,File projector,List<File> images,
                    List<String[]> turns,String q,int max,Listener l) throws Exception {
        long begin=SystemClock.elapsedRealtime();
        int version;
        synchronized(lock){
            if(running)throw new IllegalStateException("上一个回答正在生成。");
            cancelled=false;running=true;stats="";version=revision;
        }
        boolean reuse=false;
        try{
            Plan plan=plan(model,mode,cpu);
            if(!validWindow(model,ctx))throw new IOException("上下文窗口设置无效。");
            if(max>=ctx||(max!=512&&max!=1024&&max!=2048&&max!=4096))throw new IOException("输出上限设置无效。");
            if(!file.canRead())throw new IOException("未找到模型，请重新导入。");
            byte[] b=prompt(model,turns,q,!images.isEmpty());
            start(file,model,ctx,mode,plan,projector,images,l,version);
            l.onProgress(images.isEmpty()?"正在读取输入…":"正在读取 "+images.size()+" 张图片…");
            input.writeInt(b.length);input.writeInt(max);input.write(b);input.flush();
            StringBuilder answer=new StringBuilder();
            long first=-1;
            while(true){
                if(cancelled||revision!=version)throw new InterruptedException();
                int k=output.readUnsignedByte();
                String data=receive();
                if(k=='T'){
                    answer.append(data);
                    if(first<0&&answer.toString().trim().length()>0)first=SystemClock.elapsedRealtime()-begin;
                    if(first>=0)l.onText(answer.toString());
                }else if(k=='P'){
                    JSONObject p=new JSONObject(data);
                    l.onProgress("正在读取输入　"+p.getInt("done")+" / "+p.getInt("total")+" 词元");
                }else if(k=='E'){
                    reuse=images.isEmpty()&&data.contains("上下文不足");
                    throw new IOException(data);
                }else if(k=='D'){
                    JSONObject d=new JSONObject(data);
                    long elapsed=SystemClock.elapsedRealtime()-begin;
                    String result=answer.toString().trim();
                    if(result.isEmpty()||first<0)throw new IOException("模型未返回正文。");
                    int generated=d.getInt("generated");
                    int reused=d.getInt("reused");
                    int count=d.getInt("prompt");
                    double speed=d.getDouble("tps");
                    // There is no interval between successive tokens for a one-token reply.
                    stats=String.format(Locale.CHINA,"首字 %.1f 秒",first/1000.);
                    if(generated>1&&speed>0&&Double.isFinite(speed))
                        stats+=String.format(Locale.CHINA,"  ·  每秒 %.1f 个词元",speed);
                    stats+=String.format(Locale.CHINA,"\n输入 %,d  ·  复用 %,d  ·  输出 %,d",count,reused,generated);
                    stats+="\n"+ModelStore.TITLES[model]+(model==LFM3?" · 已选"+mode.title:" · "+plan.description());
                    if(!images.isEmpty()){
                        if(d.getInt("images")!=images.size()||d.getInt("image_tokens")<=0)
                            throw new IOException("模型未能读取所有图片，请重新选择。");
                        stats+="\n本轮读取 "+images.size()+" 张图片 · "+d.getInt("image_tokens")+" 个图像词元";
                    }
                    if(d.optInt("limit")==1)stats+="\n已达单次回答上限";
                    android.util.Log.i("CodebookEngine","turn first_visible_ms="+first+" elapsed_ms="+elapsed+
                        " prompt="+count+" reused="+reused+" generated="+generated+" tps="+speed+
                        " prefill_ms="+d.optDouble("prefill_ms")+" total_ms="+d.optDouble("total_ms")+" limit="+d.optInt("limit")+
                        " images="+images.size()+" image_tokens="+d.optInt("image_tokens")+" positions="+d.optInt("positions")+
                        " vision_eval_ms="+d.optDouble("vision_eval_ms",0));
                    reuse=images.isEmpty();return result;
                }else throw new IOException("本机推理进程返回了未知消息。");
            }
        }catch(Exception ex){
            if(cancelled||revision!=version)throw new InterruptedException("已停止生成。");
            if(ex instanceof IOException&&process!=null){
                String tail;
                synchronized(trace){tail=trace.toString();}
                if(mode!=null&&mode.sparse&&tail.contains("sparse error"))
                    throw new IOException("长文速读未完成，请在设置中选择「完整注意力」后重试。",ex);
                if(mode!=null&&mode.joint&&tail.contains("joint error"))
                    throw new IOException("双设备计算未完成，请在设置中选择「完整注意力」后重试。",ex);
                if(tail.contains("runtime link error"))
                    throw new IOException("系统未能加载骁龙运行库。",ex);
                if(tail.contains("allocation failed"))
                    throw new IOException(ModelStore.general(model)&&!cpu?"内存分配失败。请在设置中选择兼容模式，或换用更小的模型。":
                            "内存分配失败，请关闭占用内存较多的应用或使用更小的模型。",ex);
                if(ex instanceof EOFException || (process!=null&&!process.isAlive()))
                    throw new IOException(ModelStore.general(model)&&!cpu?"本机推理中断，请在设置中选择兼容模式后重试。":"本机推理进程中断，请重新发送。",ex);
            }
            throw ex;
        }finally{
            synchronized(lock){if(!reuse)terminate();running=false;}
        }
    }
}
