package cn.local.codebook;

import android.content.Context;
import android.graphics.*;
import android.net.Uri;
import java.io.*;
import java.util.*;

/** Only resized, orientation-corrected images live in this app's private cache. */
final class Pictures {
    static final int MAX_IMAGES=3,MAX_EDGE=1024,QUALITY=92;
    final File file;
    final Bitmap preview;
    private Pictures(File file,Bitmap preview){this.file=file;this.preview=preview;}

    static int[] scaled(int width,int height,int edge) throws IOException{
        if(width<1||height<1||edge<1)throw new IOException("无法读取图片尺寸。");
        double scale=Math.min(1.,(double)edge/Math.max(width,height));
        return new int[]{Math.max(1,(int)Math.round(width*scale)),Math.max(1,(int)Math.round(height*scale))};
    }
    private static File folder(Context c){
        return new File(c.getCacheDir(),"question-images");
    }
    static void clearOld(Context c){
        File[] files=folder(c).listFiles();
        if(files!=null)for(File f:files)
            if(f.isFile()&&f.getName().startsWith("photo-")&&f.getName().endsWith(".jpg")&&
                    System.currentTimeMillis()-f.lastModified()>86400000L)f.delete();
    }
    static Pictures read(Context c,Uri uri) throws IOException{
        File dir=folder(c);
        if(!dir.isDirectory()&&!dir.mkdirs())throw new IOException("无法创建图片缓存，请检查可用空间。");
        File file=File.createTempFile("photo-",".jpg",dir);
        boolean saved=false;
        Bitmap decoded=null,opaque=null;
        try{
            // Android's decoder applies EXIF orientation before returning the pixels.
            decoded=ImageDecoder.decodeBitmap(ImageDecoder.createSource(c.getContentResolver(),uri),
                (decoder,info,src)->{
                    int w=info.getSize().getWidth(),h=info.getSize().getHeight();
                    if(w<=0||h<=0||Math.max(w,h)>65535)throw new IllegalArgumentException("图片尺寸不受支持。");
                    int[] target;
                    try{target=scaled(w,h,MAX_EDGE);}catch(IOException e){throw new IllegalArgumentException(e);}
                    decoder.setAllocator(ImageDecoder.ALLOCATOR_SOFTWARE);
                    decoder.setTargetSize(target[0],target[1]);
                    decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB));
                });
            if(decoded==null||decoded.getWidth()>MAX_EDGE||decoded.getHeight()>MAX_EDGE)
                throw new IOException("图片缩放失败，请重新选择。");
            Bitmap image=decoded;
            if(decoded.hasAlpha()){
                opaque=Bitmap.createBitmap(decoded.getWidth(),decoded.getHeight(),Bitmap.Config.ARGB_8888);
                Canvas canvas=new Canvas(opaque);canvas.drawColor(Color.WHITE);
                canvas.drawBitmap(decoded,0,0,null);image=opaque;
            }
            if(Thread.currentThread().isInterrupted())throw new InterruptedIOException();
            try(FileOutputStream out=new FileOutputStream(file)){
                if(!image.compress(Bitmap.CompressFormat.JPEG,QUALITY,out))
                    throw new IOException("图片转换失败，请重新选择。");
            }
            int[] size=scaled(image.getWidth(),image.getHeight(),144);
            Bitmap thumb=Bitmap.createScaledBitmap(image,size[0],size[1],true);
            if(thumb==image)thumb=image.copy(Bitmap.Config.ARGB_8888,false);
            if(thumb==null||file.length()==0)throw new IOException("图片保存失败，请检查可用空间。");
            saved=true;
            return new Pictures(file,thumb);
        }finally{
            if(decoded!=null)decoded.recycle();
            if(opaque!=null)opaque.recycle();
            if(!saved)file.delete();
        }
    }
    static void discard(Collection<Pictures> items){
        for(Pictures item:items)item.file.delete();
        items.clear();
    }
}
