// Adreno 735, Qwen3.5-9B: use the measured 64 and 128 work-item subgroups.
// Arguments, intermediate float4 layout and dispatch match stream.cl.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable
#pragma OPENCL EXTENSION cl_qcom_subgroup_shuffle : enable
#if TILE != 32 || DIM != 256 || ACTIVE != 2 || GQA != 4
#error "Expected Qwen 256-dim, two groups of four GPU queries, 32-row tiles"
#endif

#define HEAD_BYTES ((DIM/32)*34)
#define STRIDE (ACTIVE*HEAD_BYTES)
#define PART (DIM+2)
#define EMPTY (-1.0e30f)
// The Qualcomm shuffle takes a scalar and a compile-time constant distance.
// All lanes participate even for the last, partially filled tile.
#define XCHG(x,n) qcom_sub_group_shuffle_xor((x), (n), CLK_SUB_GROUP_SHUFFLE_WIDTH_WAVE_SIZE_QCOM, 0.0f)
#define OTHER(v,n) ((float4)(XCHG((v).x,n),XCHG((v).y,n),XCHG((v).z,n),XCHG((v).w,n)))
#define ADD(v,n) ((v) = (v) + OTHER(v,n))
#define MAX(v,n) ((v) = fmax((v),OTHER(v,n)))

inline float dot16(float16 x,float16 y) {
    return dot(x.s0123,y.s0123)+dot(x.s4567,y.s4567)+dot(x.s89ab,y.s89ab)+dot(x.scdef,y.scdef);
}
inline float scale0(__global const char *p) {
    return vload_half(0,(__global const half *)p);
}
__kernel __attribute__((reqd_work_group_size(64,1,1)))
         __attribute__((qcom_reqd_sub_group_size("half")))
void stage1(__global const char *keys, __global const char *vals,
            __global const float *query, __global float4 *parts, const uint tiles,
            const uint rows, const float scale, __global const ushort *mask,
            const uint use_mask) {
    const uint ti=get_local_id(0), h=get_group_id(0)%ACTIVE, t=get_group_id(0)/ACTIVE;
    const uint lane=ti&15u, block=lane>>1, first=t*TILE;
    const uint base=first*STRIDE+h*HEAD_BYTES, count=min((uint)TILE,rows-first);
    const __global float *q=query+h*4*DIM;
    const float16 q0=vload16(lane,q), q1=vload16(lane,q+DIM);
    const float16 q2=vload16(lane,q+2*DIM), q3=vload16(lane,q+3*DIM);
    __local float4 scores[TILE];
    // Four sets of 16 lanes. Each reads one key row for four query heads.
    // A Q8_0 block has a two-byte scale followed by 32 signed bytes.
    for (uint j=ti>>4; j<TILE; j+=4) {
        const int valid=j<count && (!use_mask || mask[first+j]!=0xfc00u);
        float4 a=0.0f;
        if (valid) {
            const __global char *p=keys+base+j*STRIDE+block*34;
            const float16 k=convert_float16(vload16(lane&1u,p+2));
            a=scale0(p)*(float4)(dot16(k,q0),dot16(k,q1),dot16(k,q2),dot16(k,q3));
        }
        ADD(a,1u); ADD(a,2u); ADD(a,4u); ADD(a,8u);
        if (!lane) {
            const float bias=valid && use_mask ? vload_half(first+j,(__global const half*)mask) : 0.0f;
            scores[j]=valid ? a*scale+bias : (float4)(EMPTY);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Only the low 32 lanes own scores. Other lanes contribute neutral values.
    const float4 s=ti<TILE ? scores[ti] : (float4)(EMPTY);
    float4 m=s;
    MAX(m,1u); MAX(m,2u); MAX(m,4u); MAX(m,8u); MAX(m,16u); MAX(m,32u);
    const float4 w=s.x==EMPTY ? (float4)(0.0f) : native_exp(s-m);
    if (ti<TILE) scores[ti]=w;
    float4 den=w;
    ADD(den,1u); ADD(den,2u); ADD(den,4u); ADD(den,8u); ADD(den,16u); ADD(den,32u);
    barrier(CLK_LOCAL_MEM_FENCE);
    __global float4 *out=parts+(h*tiles+t)*PART;
    if (ti==0) { out[DIM]=m; out[DIM+1]=den; }
    // Each work-item owns four adjacent dimensions. vload4 works with the
    // two-byte block alignment and only one half scale is needed per row.
    const __global char *p=vals+base+(ti>>3)*34;
    float4 a=0.0f,b=0.0f,c=0.0f,d=0.0f;
    for (uint j=0;j<count;++j,p+=STRIDE) {
        if (use_mask && mask[first+j]==0xfc00u) continue;
        const float4 v=convert_float4(vload4(ti&7u,p+2))*scale0(p);
        const float4 weight=scores[j];
        a=mad(weight,v.x,a); b=mad(weight,v.y,b);
        c=mad(weight,v.z,c); d=mad(weight,v.w,d);
    }
    out[ti*4]=a; out[ti*4+1]=b; out[ti*4+2]=c; out[ti*4+3]=d;
}
__kernel __attribute__((reqd_work_group_size(128,1,1)))
         __attribute__((qcom_reqd_sub_group_size("full")))
void stage2(__global const float4 *parts, __global float *result, const uint tiles) {
    const uint ti=get_local_id(0), h=get_group_id(0)/(DIM/16);
    const uint row=ti>>4, dim=(get_group_id(0)%(DIM/16))*16+(ti&15u);
    const __global float4 *start=parts+(h*tiles)*PART;
    float4 m=EMPTY, a=0.0f, b=0.0f;
    for (uint j=row;j<tiles;j+=8) m=fmax(m,start[j*PART+DIM]);
    // Each lane first obtains the global maximum for its head. The second
    // pass accumulates weights against that common maximum in float32.
    MAX(m,16u); MAX(m,32u); MAX(m,64u);
    for (uint j=row;j<tiles;j+=8) {
        const float4 r=native_exp(start[j*PART+DIM]-m);
        b=mad(r,start[j*PART+DIM+1],b);
        a=mad(r,start[j*PART+dim],a);
    }
    ADD(a,16u); ADD(a,32u); ADD(a,64u);
    ADD(b,16u); ADD(b,32u); ADD(b,64u);
    if (!row) {
        const float4 out=a/b;
        result[h*4*DIM+dim]=out.x; result[h*4*DIM+DIM+dim]=out.y;
        result[h*4*DIM+2*DIM+dim]=out.z; result[h*4*DIM+3*DIM+dim]=out.w;
    }
}
