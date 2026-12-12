package cn.local.codebook;

import android.content.res.ColorStateList;
import android.graphics.drawable.GradientDrawable;
import android.view.Gravity;
import android.view.View;
import android.widget.LinearLayout;
import android.widget.SeekBar;
import android.widget.TextView;
import java.util.Arrays;
import java.util.Locale;

/** Each stop is an exact engine-supported value. Hidden controls never change saved options. */
final class LimitSlider extends LinearLayout {
    private final int[] stops;
    private final TextView value, down, up;
    private final SeekBar bar;
    private final String label;
    private final Runnable change;

    LimitSlider(MainActivity a,String title,int[] points,Runnable onChange){
        super(a);
        if(points.length<2)throw new IllegalArgumentException("No slider range");
        stops=points.clone();
        for(int i=0;i<stops.length;i++)
            if(stops[i]<=0||i>0&&stops[i-1]>=stops[i])throw new IllegalArgumentException("Unordered slider");
        label=title;change=onChange;
        setOrientation(VERTICAL);
        setBackground(a.shape(0xfff2f7f5,14,MainActivity.LINE));a.pad(this,8,4,8,9);
        LinearLayout header=a.box(true);
        value=a.text("",18,MainActivity.GREEN,true);value.setGravity(Gravity.CENTER);
        value.setFontFeatureSettings("tnum");
        bar=new SeekBar(a);
        bar.setMax(stops.length-1);bar.setKeyProgressIncrement(1);
        bar.setProgressTintList(ColorStateList.valueOf(MainActivity.GREEN));
        bar.setThumbTintList(ColorStateList.valueOf(MainActivity.GREEN));
        GradientDrawable tick=a.shape(0xff91b6ab,4,0);tick.setSize(a.dp(4),a.dp(4));
        bar.setTickMark(tick);bar.setSaveEnabled(false);
        down=a.action("−","降低"+title+"一档",22,v->bar.setProgress(bar.getProgress()-1));
        up=a.action("+","提高"+title+"一档",22,v->bar.setProgress(bar.getProgress()+1));
        header.addView(down,a.params(46,44));
        header.addView(value,new LayoutParams(0,LayoutParams.WRAP_CONTENT,1));
        header.addView(up,a.params(46,44));
        addView(header,a.params(-1,-2));
        addView(bar,a.params(-1,42));
        LinearLayout bounds=a.box(true);a.pad(bounds,10,0,10,0);
        bounds.addView(a.text(number(stops[0]),12,MainActivity.MUTED,false));
        a.spacer(bounds);bounds.addView(a.text(number(stops[stops.length-1]),12,MainActivity.MUTED,false));
        addView(bounds,a.params(-1,-2));
        bar.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener(){
            public void onProgressChanged(SeekBar b,int p,boolean user){render();change.run();}
            public void onStartTrackingTouch(SeekBar b){}
            public void onStopTrackingTouch(SeekBar b){}
        });
        render();setVisibility(GONE);
    }

    private String number(int n){return String.format(Locale.CHINA,"%,d",n);}
    private void render(){
        String text=number(selected())+" 词元";
        value.setText(text);
        bar.setContentDescription(label+"，"+text);
        for(View v:new View[]{up,down}){
            boolean enabled=v==up?bar.getProgress()<bar.getMax():bar.getProgress()>0;
            v.setEnabled(enabled);v.setAlpha(enabled?1f:.28f);
        }
    }
    void select(int amount){
        int i=Arrays.binarySearch(stops,amount);
        if(i<0)throw new IllegalArgumentException("不支持这个词元档位。");
        bar.setProgress(i);render();
    }
    int selected(){return stops[bar.getProgress()];}
}
