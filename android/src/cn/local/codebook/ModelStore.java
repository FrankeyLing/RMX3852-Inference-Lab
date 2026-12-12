package cn.local.codebook;

import android.content.Context;
import android.content.SharedPreferences;
import android.content.res.AssetFileDescriptor;
import android.net.Uri;
import android.system.Os;
import android.system.StructStat;
import java.io.*;
import java.security.MessageDigest;

public final class ModelStore {
    interface Progress { void update(int percent); }

    // Language model ids are stored in conversations. Auxiliary files follow
    // the selectable entries, and are verified independently by digest.
    static final int QWEN_SMALL=2, QWEN4=3, QWEN9=4, GEMMA=5, HORIZON=6, QWEN9_Q3=7, QWEN27=8, V3=9, PREVIEW=10;
    static final int FLASH=11, TABLE=12, PROJECTOR=13, PROJECTOR_QWEN9=14, PROJECTOR_GEMMA=15, COUNT=TABLE;
    static final String[] TITLES={"MiniCPM5-2B","LFM3-1.7B","Qwen3.5-0.8B",
        "Qwen3.5-4B","Qwen3.5-9B","Gemma-4-E4B-it","K2-Horizon-7B","Qwen3.5-9B","Qwen3.8-27B","Qwen4-9B-A3B v3","Qwen4-9B Preview · 重建",
        "Qwen4-35B-A3B · 原版","Qwen4-35B-A3B · 词组嵌入表","Qwen3.5-4B 图片识别组件",
        "Qwen3.5-9B 图片识别组件","Gemma-4-E4B-it 图片识别组件"};
    static final String[] FILES={"MiniCPM5-2B-Q4_K_M.gguf","LFM3-1.7B-Q4_K_M.gguf","Qwen3.5-0.8B-Q4_0.gguf",
        "Qwen3.5-4B-Q4_K_M.gguf","Qwen3.5-9B-Q4_K_M.gguf","gemma-4-E4B-it-Q4_K_M.gguf",
        "K2-Horizon-7B-Q4_K_M.gguf","Qwen3.5-9B-Q3_K_M.gguf","Qwen3.8-27B-UD-IQ2_XXS.gguf","Qwen4-9B-A3B-v3-Q3_K_M.gguf",
        "Qwen4-9B-Preview-Q3_K_M.gguf","Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
        "Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf","mmproj-Qwen3.5-4B-F16.gguf",
        "mmproj-Qwen3.5-9B-F16.gguf","mmproj-gemma-4-E4B-it-F16.gguf"};
    static final long[] SIZES={1561318368L,1099627808L,563036064L,
        2740937888L,5680522464L,4977171584L,5592217984L,4673643744L,7206043648L,4554687616L,4554653120L,
        9752076384L,11520258240L,672423616L,918166080L,990372672L};
    static final String[] HASHES={
        "ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd",
        "3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4",
        "57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf",
        "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4",
        "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8",
        "85a896a047553e842f25297ee5b031d64ff30147d9c4af17b1e4b394cd1fab87",
        "eb89c15a0ae9712be2ee462bf43802de14200f20f93b73da6eb68c2ebdd28e4e",
        "8fed90306e4f019e2bf35f3766470b7bc59ea1a9dae00f5ceb20b43cb5514393",
        "f51f7340110329e897623338c9458544a88a76bfbc360808c847b8d8d0277a6c",
        "b9f1c8a464830004678bd7a3e6d87b0881f868803c452fdbd2d5859b904a7373",
        "6666af802e8301036f3d66ddd3cb1ddc6d4807e787c30404a9629d8d3a49171d",
        "4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee",
        "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
        "cd88edcf8d031894960bb0c9c5b9b7e1fea6ebee02b9f7ce925a00d12891f864",
        "f70dc3509053962b0d0d3ee8a7eacebf5d60aa560cad78254ae8698516ae029f",
        "ddf46c21d7078e95338cfc22306b19b276a29a5ad089023449dd54d4b6170a51"};
    static {
        if(TITLES.length!=FILES.length||FILES.length!=SIZES.length||SIZES.length!=HASHES.length||
                FILES.length!=PROJECTOR_GEMMA+1)throw new IllegalStateException("模型清单不完整。");
        for(int i=0;i<FILES.length;i++){
            if(SIZES[i]<=0||!FILES[i].matches("[A-Za-z0-9._+-]+[.]gguf")||!HASHES[i].matches("[a-f0-9]{64}"))
                throw new IllegalStateException("模型清单有误。"+TITLES[i]);
            if(isModel(i)&&!FILES[i].endsWith("-"+quantization(i)+(i==FLASH?"-00001-of-00002":"")+".gguf"))
                throw new IllegalStateException("模型文件名与量化格式不符。"+FILES[i]);
            for(int j=0;j<i;j++)if(FILES[i].equals(FILES[j])||HASHES[i].equals(HASHES[j]))
                throw new IllegalStateException("模型清单中出现重复文件。");
        }
    }
    static boolean listed(int i){return i>=0&&i<FILES.length&&SIZES[i]>0;}
    static boolean isModel(int i){return listed(i)&&i<COUNT;}
    static boolean general(int i){return i>=QWEN4&&i<COUNT;}
    static boolean qwen9(int i){return i==QWEN9||i==QWEN9_Q3;}
    static int projectorFor(int model){
        if(model==QWEN4)return PROJECTOR;
        if(qwen9(model))return PROJECTOR_QWEN9;
        if(model==GEMMA)return PROJECTOR_GEMMA;
        return -1;
    }
    static boolean supportsImages(int model){return projectorFor(model)>=0;}
    static boolean fourth(int i){return i==V3||i==PREVIEW||i==FLASH;}
    static boolean shard(int i){return i==FLASH||i==TABLE;}
    static boolean included(Context c,int i){
        if(!listed(i))return false;
        if(!shard(i))return true;
        File lib=new File(c.getApplicationInfo().nativeLibraryDir);
        return new File(lib,"libsession-flash.so").canExecute()&&new File(lib,"libllama-flash.so").canRead();
    }
    static boolean checkOnImport(int i,boolean manual){return listed(i)&&(manual||!shard(i));}
    static boolean complete(int i,boolean own,boolean table){
        return listed(i)&&i!=TABLE&&own&&(i!=FLASH||table);
    }
    static boolean qwen(int i){return i==QWEN_SMALL||i==QWEN4||qwen9(i)||i==QWEN27||fourth(i);}
    static String quantization(int i){
        if(!isModel(i))throw new IllegalArgumentException("模型编号无效。");
        if(i==FLASH)return "UD-IQ1_S";
        if(i==QWEN27)return "UD-IQ2_XXS";
        return i==QWEN_SMALL?"Q4_0":(i==QWEN9_Q3||fourth(i))?"Q3_K_M":"Q4_K_M";
    }
    static String label(int i){
        return isModel(i)?TITLES[i]+" · "+quantization(i):TITLES[i];
    }
    static boolean supports(int i,boolean general){
        return isModel(i)&&(general?general(i):i<QWEN4);
    }
    static int defaultModel(boolean general){
        for(int i=0;i<COUNT;i++)if(supports(i,general))return i;
        throw new IllegalStateException("缺少可用的模型配置。");
    }
    final String NAME,HASH;
    final long SIZE;
    final int index;
    private final File target,staged;
    private final SharedPreferences verified;
    private final ModelStore table;
    private final boolean enabled;

    ModelStore(Context c,int model){
        if(!listed(model))throw new IllegalArgumentException("未支持此模型。");
        index=model;NAME=FILES[index];HASH=HASHES[index];SIZE=SIZES[index];
        target=new File(c.getNoBackupFilesDir(),NAME);
        File external=c.getExternalFilesDir(null);
        staged=external==null?null:new File(external,NAME);
        verified=c.getSharedPreferences("verified_models",Context.MODE_PRIVATE);
        enabled=included(c,model);
        table=model==FLASH?new ModelStore(c,TABLE):null;
    }
    private boolean matches(File f){
        return f!=null&&f.isFile()&&f.length()==SIZE&&f.canRead();
    }
    private String stamp(File f){
        if(!matches(f))return null;
        try{
            StructStat s=Os.stat(f.getPath());
            return f.getAbsolutePath()+"|"+s.st_dev+"|"+s.st_ino+"|"+s.st_size+"|"+
                s.st_mtim.tv_sec+"|"+s.st_mtim.tv_nsec+"|"+s.st_ctim.tv_sec+"|"+s.st_ctim.tv_nsec;
        }catch(Exception e){return null;}
    }
    private boolean validated(File f){
        if(f==null)return false;
        // Earlier releases wrote their three internal files only after verifying the complete digest.
        if(f==target&&index<QWEN4)return matches(f);
        String signature=stamp(f);
        return signature!=null&&signature.equals(verified.getString(HASH,""));
    }
    private File piece(){return validated(target)?target:validated(staged)?staged:null;}
    boolean pieceReady(){return enabled&&piece()!=null;}
    File file(){
        if(shard(index))return ready()?piece():null;
        File found=piece();
        return found!=null?found:target;
    }
    boolean ready(){return complete(index,pieceReady(),table!=null&&table.pieceReady());}
    static final class Pair {
        final File first,second;
        final String key;
        Pair(File a,File b,String aStamp,String bStamp) throws IOException{
            if(a==null||b==null||!a.getName().equals(FILES[FLASH])||!b.getName().equals(FILES[TABLE])||
                    !a.isFile()||!b.isFile()||!a.canRead()||!b.canRead()||
                    a.length()!=SIZES[FLASH]||b.length()!=SIZES[TABLE]||aStamp==null||bStamp==null)
                throw new IOException("千问 4 原版需要两份已校验的分片。");
            first=a;second=b;key=aStamp+"\n"+bStamp;
        }
    }
    Pair verifiedPair() throws IOException{
        if(index!=FLASH||!enabled)throw new IOException("此安装包缺少原版推理组件。");
        File a=piece(),b=table.piece();
        String sa=stamp(a),sb=table.stamp(b);
        if(sa==null||sb==null||!sa.equals(verified.getString(HASH,""))||!sb.equals(verified.getString(table.HASH,"")))
            throw new IOException("原版分片已变化，请重新校验。");
        return new Pair(a,b,sa,sb);
    }
    boolean hasStaged(){return matches(staged)||matches(target);}
    private void remember(String signature) throws IOException {
        if(signature==null||!verified.edit().putString(HASH,signature).commit())
            throw new IOException("无法保存校验结果，请检查应用存储空间。");
    }
    // Files transferred directly into either app-specific directory need no second copy.
    void verifyStaged(Progress progress) throws Exception {
        if(!enabled)throw new IOException("此安装包缺少原版推理组件。");
        if(pieceReady())return;
        File source=matches(staged)?staged:target;
        String before=stamp(source);
        if(before==null)throw new IOException("模型尚未传输完整，请检查 "+NAME+"。");
        try(InputStream in=new FileInputStream(source)){
            if(scan(in,null,SIZE,progress)!=index)throw new IOException("模型文件名与内容不符，请检查 "+NAME+"。");
        }
        if(!before.equals(stamp(source)))throw new IOException("校验期间模型文件有变化，请重新校验。");
        remember(before);
        progress.update(100);
    }
    static int identify(long size,byte[] digest) throws IOException{
        if(digest==null||digest.length!=32)throw new IOException("无法校验模型。");
        outer:for(int i=0;i<FILES.length;i++){
            if(size!=SIZES[i]||!listed(i))continue;
            for(int k=0;k<digest.length;k++)
                if((digest[k]&255)!=Integer.parseInt(HASHES[i].substring(k*2,k*2+2),16))continue outer;
            return i;
        }
        throw new IOException("文件校验未通过，请选择清单中的完整原版文件。");
    }
    static int scan(InputStream in,OutputStream out,long size,Progress progress) throws Exception {
        MessageDigest digest=MessageDigest.getInstance("SHA-256");
        long maximum=0,copied=0;
        for(long n:SIZES)if(size<=0||n==size)maximum=Math.max(maximum,n);
        if(maximum<=0)throw new IOException("文件大小不匹配，请选择清单中的模型或图片识别组件。");
        byte[] block=new byte[1024*1024];
        int percent=0;
        progress.update(size>0?0:-1);
        while(true){
            if(Thread.currentThread().isInterrupted())throw new InterruptedIOException("已停止导入。");
            int n=in.read(block);
            if(n<0)break;
            if(n==0)throw new IOException("文件读取失败。");
            copied+=n;
            if(copied>maximum)throw new IOException("文件过大，请检查所选文件。");
            if(out!=null)out.write(block,0,n);
            digest.update(block,0,n);
            if(size>0){
                int next=(int)Math.min(99,copied*100/size);
                if(next>percent)progress.update(percent=next);
            }
        }
        if(size>0&&size!=copied)throw new IOException("文件不完整，请重新选择。");
        return identify(copied,digest.digest());
    }
    // The file picker may return a stream without a length. Identify by both actual length and digest.
    static ModelStore install(Context c,Uri uri,Progress progress) throws Exception {
        File dir=c.getNoBackupFilesDir();
        if(dir==null||!dir.isDirectory())throw new IOException("应用无法访问模型存储目录。");
        try(AssetFileDescriptor source=c.getContentResolver().openAssetFileDescriptor(uri,"r")){
            if(source==null)throw new IOException("无法读取所选文件。");
            long size=source.getLength();
            boolean copy=size<=0,known=false;
            for(int i=0;i<FILES.length;i++)if(listed(i)&&size==SIZES[i]){
                known=true;
                if(!included(c,i))throw new IOException("此安装包缺少原版推理组件。");
                if(!new ModelStore(c,i).pieceReady())copy=true;
            }
            if(size>0&&!known)throw new IOException("文件大小不匹配，请选择清单中的模型或图片识别组件。");
            if(copy&&size>0&&dir.getUsableSpace()<size)
                throw new IOException("手机存储空间不足，请先释放一些空间。");
            File temp=copy?File.createTempFile("model-",".part",dir):null;
            boolean committed=false;
            try{
                int index;
                try(InputStream in=source.createInputStream();FileOutputStream out=copy?new FileOutputStream(temp):null){
                    index=scan(in,out,size,progress);
                    if(out!=null)out.getFD().sync();
                }
                ModelStore entry=new ModelStore(c,index);
                if(!entry.enabled)throw new IOException("此安装包缺少原版推理组件。");
                if(!entry.pieceReady()){
                    if(temp==null||temp.length()!=entry.SIZE)throw new IOException("模型文件已变化，请重新选择。");
                    if(Thread.currentThread().isInterrupted())throw new InterruptedIOException("已停止导入。");
                    Os.rename(temp.getPath(),entry.target.getPath());
                    committed=true;
                    entry.remember(entry.stamp(entry.target));
                }
                progress.update(100);
                return entry;
            }finally{if(!committed&&temp!=null)temp.delete();}
        }
    }
}
