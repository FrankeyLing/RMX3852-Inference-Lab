#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define STRIDE 272
#define ACTIVE 2
#define EMPTY -1.0e30f
#define PART 130
#define WT 64
#define RED 8
#define WIDTH 16
inline float dot16(float16 x,float16 y) {
    return dot(x.s0123,y.s0123)+dot(x.s4567,y.s4567)+dot(x.s89ab,y.s89ab)+dot(x.scdef,y.scdef);
}
inline float scale0(__global const char *a) { return vload_half(0,(__global const half *)a); }
__kernel __attribute__((reqd_work_group_size(WT,1,1)))
void stage1(__global const char *keys, __global const char *vals,
            __global const float *query, __global float4 *parts, const uint tiles,
            const uint rows, const float scale, __global const ushort *mask,
            const uint use_mask){
    const uint ti=get_local_id(0),h=get_group_id(0)%ACTIVE, t=get_group_id(0)/ACTIVE;
    uint lane=ti&7;
    uint block=lane>>1;
    uint base=t*TILE*STRIDE+h*136;
    const uint count=min((uint)TILE, rows-t*TILE);
    const __global float *q=query+h*512;
    float16 q0=vload16(lane,q), q1=vload16(lane,q+128), q2=vload16(lane,q+256), q3=vload16(lane,q+384);
    __local float4 sums[TILE*8];
    __local float4 scores[TILE];
    __local float4 mx[8],den[8];
    for(uint j=ti>>3;j<count;j+=8){
        if(use_mask && mask[t*TILE+j] == 0xfc00)continue;
        __global const char *p=keys+base+j*STRIDE+block*34;
        float16 v=convert_float16(vload16(lane&1,p+2));
        sums[j*8+lane]=scale0(p)*(float4)(dot16(v,q0),dot16(v,q1),dot16(v,q2),dot16(v,q3));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint j=ti;j<TILE;j+=WT){
        if(j>=count || (use_mask && mask[t*TILE+j] == 0xfc00)){
            scores[j]=(float4)(EMPTY);
            continue;
        }
        float4 a=(float4)(0);
        for(uint i=0;i<8;i++)a+=sums[j*8+i];
        float bias=use_mask ? vload_half(t*TILE+j,(__global const half*)mask) : 0.0f;
        scores[j]=a*scale+bias;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if(ti<8){
        float4 m=(float4)(EMPTY);
        for(uint j=ti;j<TILE;j+=8)m=fmax(m,scores[j]);
        mx[ti]=m;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float4 maximum=mx[0];
    for(uint j=1;j<8;j++)maximum=fmax(maximum,mx[j]);
    for(uint j=ti;j<TILE;j+=WT)scores[j]=(scores[j].x==EMPTY ? (float4)(0) : native_exp(scores[j]-maximum));
    barrier(CLK_LOCAL_MEM_FENCE);
    if(ti<8){
        float4 s=(float4)(0);
        for(uint j=ti;j<TILE;j+=8)s+=scores[j];
        den[ti]=s;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    __global float4 *out=parts+(h*tiles+t)*PART;
    if(ti==0){
        float4 s=den[0];
        for(uint i=1;i<8;i++)s+=den[i];
        out[128]=maximum;
        out[129]=s;
    }
    float4 lo=(float4)(0),hi=lo;
    const __global char *p=vals+base+(ti>>4)*34;
    for(uint j=0;j<count;j++,p+=STRIDE){
        if(use_mask && mask[t*TILE+j] == 0xfc00)continue;
        float2 v=convert_float2(vload2(ti&15,p+2))*scale0(p);
        lo=mad(scores[j],v.x,lo);
        hi=mad(scores[j],v.y,hi);
    }
    out[ti*2]=lo;out[ti*2+1]=hi;
}
__kernel __attribute__((reqd_work_group_size(WIDTH*RED,1,1)))
void stage2(__global const float4 *parts,__global float *result,const uint tiles){
    uint local_idx=get_local_id(0);
    uint h=get_group_id(0)/(128/WIDTH);
    uint lane=local_idx%WIDTH, row=local_idx/WIDTH;
    uint dim=(get_group_id(0)%(128/WIDTH))*WIDTH+lane;
    __global const float4 *start=parts+(h*tiles)*PART;
    float4 maximum=(float4)(EMPTY), numerator=(float4)(0),denominator=numerator;
    for(uint j=row;j<tiles;j+=RED)maximum=fmax(maximum,start[j*PART+128]);
    for(uint j=row;j<tiles;j+=RED){
        float4 rescale=native_exp(start[j*PART+128]-maximum);
        denominator=mad(rescale,start[j*PART+129],denominator);
        numerator=mad(rescale,start[j*PART+dim],numerator);
    }
    __local float4 nums[WIDTH*RED], maxes[RED], dens[RED];
    nums[local_idx]=numerator;
    if(lane==0){maxes[row]=maximum;dens[row]=denominator;}
    barrier(CLK_LOCAL_MEM_FENCE);
    if(row==0){
        float4 m=maxes[0];
        for(uint i=1;i<RED;i++)m=fmax(m,maxes[i]);
        float4 a=(float4)(0),b=a;
        for(uint i=0;i<RED;i++){
            float4 r=native_exp(maxes[i]-m);
            a=mad(r,nums[i*WIDTH+lane],a);
            b=mad(r,dens[i],b);
        }
        float4 out=a/b;
        result[h*512+dim]=out.x;result[h*512+128+dim]=out.y;
        result[h*512+256+dim]=out.z;result[h*512+384+dim]=out.w;
    }
}
