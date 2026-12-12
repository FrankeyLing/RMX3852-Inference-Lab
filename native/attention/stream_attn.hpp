// A single in-order queue computes the trailing query heads while Hexagon
// processes the leading heads. Persistent rows contain only the GPU's KV span.
#pragma once
#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#if CL_TARGET_OPENCL_VERSION > 120 && !defined(CL_USE_DEPRECATED_OPENCL_1_2_APIS)
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#endif
#include "CL/cl.h"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace cb {
#define CB_STREAM_SYMBOLS(F) \
    F(clGetPlatformIDs) F(clGetDeviceIDs) F(clGetDeviceInfo) F(clCreateContext) F(clCreateCommandQueue) \
    F(clCreateProgramWithSource) F(clBuildProgram) F(clGetProgramBuildInfo) F(clCreateKernel) \
    F(clCreateBuffer) F(clEnqueueCopyBuffer) F(clSetKernelArg) F(clEnqueueWriteBuffer) F(clEnqueueNDRangeKernel) \
    F(clEnqueueReadBuffer) F(clFinish) F(clFlush) F(clGetEventInfo) F(clReleaseEvent) \
    F(clReleaseMemObject) F(clReleaseKernel) F(clReleaseProgram) F(clReleaseCommandQueue) \
    F(clReleaseContext) F(clGetKernelWorkGroupInfo)
#define CB_STREAM_OK(expr) do { const cl_int rc_ = (expr); if (rc_ != CL_SUCCESS) return fail(#expr, rc_); } while (0)
class StreamAttention final {
    size_t packed=0,width=0;
    int dim_=0, groups_=0;
    static constexpr size_t max_packed=544, max_width=2048;
    static constexpr int max_layers = 128;
    static_assert(sizeof(float)==4 && sizeof(uint16_t)==2, "expected float and half formats");
    struct Layer { cl_mem k=nullptr, v=nullptr; int n=0,allocated=0; };
    Layer layers_[max_layers]{};
    struct Dispatch {
#define CB_STREAM_DECL(name) decltype(&::name) name = nullptr;
        CB_STREAM_SYMBOLS(CB_STREAM_DECL)
#undef CB_STREAM_DECL
    } api;
    void *lib_=nullptr;
    cl_context ctx_=nullptr;
    cl_command_queue queue_=nullptr;
    cl_program prog_=nullptr;
    cl_kernel first_=nullptr, second_=nullptr;
    cl_mem query_=nullptr, partial_=nullptr, result_=nullptr, mask_=nullptr;
    cl_event event_=nullptr;
    bool ready_=false, busy_=false;
    int capacity_=0, tile_=0, mode_=0, pending_=-1;
    char error_[2048]{}, device_[256]{};
    alignas(64) float q_[max_width]{}, out_[max_width]{};
    alignas(64) uint8_t step_[2*max_packed]{};
    std::unique_ptr<uint16_t[]> masks_;
    static bool valid_layer(int il) { return il>=0 && il<max_layers; }
    static bool hidden(uint16_t bits) { return bits==0xfc00u || bits==0xfbffu; }
    static bool finite(float x) {
        uint32_t u;
        std::memcpy(&u,&x,4);
        return (u & 0x7f800000u)!=0x7f800000u;
    }
    void drain() {
        if(queue_) api.clFinish(queue_);
        if(event_) { api.clReleaseEvent(event_); event_=nullptr; }
        pending_=-1;
        busy_=false;
    }
    bool fail(const char *desc, int code=0) {
        if (pending_>=0 || busy_) drain();
        std::snprintf(error_,sizeof(error_),"%s [%d]",desc,code);
        return false;
    }
    bool load_api() {
#ifdef _WIN32
        lib_=(void*)LoadLibraryW(L"OpenCL.dll");
#define CB_STREAM_RESOLVE(sym) GetProcAddress((HMODULE)lib_,sym)
#else
        lib_=dlopen("libOpenCL.so",RTLD_NOW|RTLD_LOCAL);
        if(!lib_) lib_=dlopen("/vendor/lib64/libOpenCL.so",RTLD_NOW|RTLD_LOCAL);
#define CB_STREAM_RESOLVE(sym) dlsym(lib_,sym)
#endif
        if(!lib_) return fail("OpenCL loader unavailable");
#define CB_STREAM_LOAD(name) api.name=reinterpret_cast<decltype(api.name)>(CB_STREAM_RESOLVE(#name)); if(!api.name) return fail("missing " #name);
        CB_STREAM_SYMBOLS(CB_STREAM_LOAD)
#undef CB_STREAM_LOAD
#undef CB_STREAM_RESOLVE
        return true;
    }
    void free_mem(cl_mem &b) {
        if(b) { api.clReleaseMemObject(b); b=nullptr; }
    }
    bool alloc(cl_mem &b, cl_mem_flags flags, size_t n) {
        if(b) return true;
        cl_int rc=CL_SUCCESS;
        b=api.clCreateBuffer(ctx_,flags,n,nullptr,&rc);
        if(rc!=CL_SUCCESS || !b) return fail("clCreateBuffer",rc);
        return true;
    }
    bool reserve_layer(int il,int rows) {
        auto &l=layers_[il];
        if(rows<=l.allocated)return true;
        // Grow in pages only when a text actually crosses the old range.
        // Copy old contents within the device queue before the new row.
        const int rounded=(rows+2047)&~2047;
        const int count=rounded<capacity_?rounded:capacity_;
        cl_mem k=nullptr,v=nullptr;
        if(!alloc(k,CL_MEM_READ_ONLY,packed*size_t(count))||
           !alloc(v,CL_MEM_READ_ONLY,packed*size_t(count))) {
            free_mem(k);free_mem(v);return false;
        }
        if(l.n) {
            const size_t length=size_t(l.n)*packed;
            cl_int rc=api.clEnqueueCopyBuffer(queue_,l.k,k,0,0,length,0,nullptr,nullptr);
            if(rc==CL_SUCCESS)rc=api.clEnqueueCopyBuffer(queue_,l.v,v,0,0,length,0,nullptr,nullptr);
            if(rc!=CL_SUCCESS){free_mem(k);free_mem(v);return fail("resize",rc);}
        }
        free_mem(l.k);free_mem(l.v);
        l.k=k;l.v=v;l.allocated=count;
        return true;
    }
    template<class T> bool bind(cl_kernel k, cl_uint i, const T &val) {
        CB_STREAM_OK(api.clSetKernelArg(k,i,sizeof(T),&val));
        return true;
    }
public:
    StreamAttention()=default;
    StreamAttention(const StreamAttention&)=delete;
    StreamAttention &operator=(const StreamAttention&)=delete;
    ~StreamAttention() {
        drain();
        for(auto &l:layers_) { free_mem(l.k); free_mem(l.v); }
        free_mem(query_);free_mem(partial_);free_mem(result_);free_mem(mask_);
        if(first_) api.clReleaseKernel(first_);
        if(second_) api.clReleaseKernel(second_);
        if(prog_) api.clReleaseProgram(prog_);
        if(queue_) api.clReleaseCommandQueue(queue_);
        if(ctx_) api.clReleaseContext(ctx_);
#ifdef _WIN32
        if(lib_) FreeLibrary((HMODULE)lib_);
#else
        if(lib_) dlclose(lib_);
#endif
    }
    const char *error() const { return error_; }
    const char *device() const { return device_; }
    bool has(int il) const { return valid_layer(il) && layers_[il].n>0; }
    int rows(int il) const { return valid_layer(il) ? layers_[il].n : 0; }
    void invalidate(int il) {
        if(busy_ || pending_>=0) drain();
        if(valid_layer(il)) layers_[il].n=0;
    }
    void invalidate_all() {
        if(busy_ || pending_>=0) drain();
        for(auto &l:layers_) l.n=0;
    }
    size_t cache_bytes() const {
        size_t bytes=0;
        for(const auto &l:layers_) bytes+=2*packed*size_t(l.allocated);
        return bytes;
    }
    bool ready() const { return ready_; }
    bool init(int capacity,int dim,int heads,int kv,int tile,int mode,bool adreno=false) {
        if(lib_||ready_)return fail("init already called");
        if(capacity<1||capacity>65536||tile!=32||mode<0||mode>2||
           (dim!=128&&dim!=256&&dim!=512)||heads<8||heads>32||heads%8||
           kv<1||kv>8||(kv!=1&&kv%2)||heads%kv)return fail("invalid attention layout");
        const int half_kv=kv==1?1:kv/2;
        const int group=heads/2/half_kv;
        if(group%4)return fail("queries must form groups of four");
        packed=size_t(half_kv)*(dim/32)*34;
        width=size_t(heads/2)*dim;
        if(packed>max_packed||width>max_width)return fail("attention input exceeds bounds");
        if(!load_api())return false;
        dim_=dim;groups_=heads/8;
        capacity_=capacity;tile_=tile;mode_=mode;
        masks_.reset(new(std::nothrow) uint16_t[capacity_]);
        if(!masks_)return fail("host allocation failed");
        cl_platform_id platform=nullptr;
        cl_device_id device=nullptr;
        CB_STREAM_OK(api.clGetPlatformIDs(1,&platform,nullptr));
        CB_STREAM_OK(api.clGetDeviceIDs(platform,CL_DEVICE_TYPE_GPU,1,&device,nullptr));
        CB_STREAM_OK(api.clGetDeviceInfo(device,CL_DEVICE_NAME,sizeof(device_),device_,nullptr));
        cl_ulong local_mem=0;
        CB_STREAM_OK(api.clGetDeviceInfo(device,CL_DEVICE_LOCAL_MEM_SIZE,sizeof(local_mem),&local_mem,nullptr));
        cl_int rc=CL_SUCCESS;
        ctx_=api.clCreateContext(nullptr,1,&device,nullptr,nullptr,&rc);
        CB_STREAM_OK(rc);
        queue_=api.clCreateCommandQueue(ctx_,device,0,&rc);
        CB_STREAM_OK(rc);
        const char* source=
#include "stream_kernel.inc"
        ;
        if(adreno) {
#ifdef CB_QWEN9_ADRENO
            if(dim!=256||heads!=16||kv!=4||std::strcmp(device_,"QUALCOMM Adreno(TM) 735"))
                return fail("unexpected device or dimensions for Adreno 735");
            source=
#include "qwen9_adreno.inc"
            ;
#else
            return fail("subgroup variant not compiled");
#endif
        }
        prog_=api.clCreateProgramWithSource(ctx_,1,&source,nullptr,&rc);
        CB_STREAM_OK(rc);
        char opts[160];
        std::snprintf(opts,sizeof(opts),"-cl-std=%s -cl-mad-enable -DTILE=%d -DDIM=%d -DACTIVE=%d -DGQA=%d",
                      adreno?"CL2.0":"CL1.2",tile_,dim_,groups_,group);
        rc=api.clBuildProgram(prog_,1,&device,opts,nullptr,nullptr);
        if(rc!=CL_SUCCESS) {
            char log[16384]{};
            api.clGetProgramBuildInfo(prog_,device,CL_PROGRAM_BUILD_LOG,sizeof(log)-1,log,nullptr);
            std::snprintf(error_,sizeof(error_),"clBuildProgram [%d] %.1900s",rc,log);
            return false;
        }
        first_=api.clCreateKernel(prog_,"stage1",&rc);
        CB_STREAM_OK(rc);
        second_=api.clCreateKernel(prog_,"stage2",&rc);
        CB_STREAM_OK(rc);
        for(int stage=0;stage<2;++stage) {
            cl_kernel kernel=stage?second_:first_;
            size_t cap=0;cl_ulong bytes=0;
            CB_STREAM_OK(api.clGetKernelWorkGroupInfo(kernel,device,CL_KERNEL_WORK_GROUP_SIZE,sizeof(cap),&cap,nullptr));
            CB_STREAM_OK(api.clGetKernelWorkGroupInfo(kernel,device,CL_KERNEL_LOCAL_MEM_SIZE,sizeof(bytes),&bytes,nullptr));
            if(cap<(stage?128u:64u) || bytes>local_mem) return fail("workgroup does not fit",stage);
#ifdef CB_QWEN9_ADRENO
            if(adreno) {
                // The portable path only needs OpenCL 1.2. Resolve the 2.1 query
                // separately and check each kernel's actual subgroup geometry.
                using Query=cl_int(*)(cl_kernel,cl_device_id,cl_uint,size_t,const void*,size_t,void*,size_t*);
                auto info=reinterpret_cast<Query>(dlsym(lib_,"clGetKernelSubGroupInfo"));
                if(!info)return fail("subgroup query unavailable");
                const size_t group_size=stage?128:64;
                size_t width=0,count=0;
                // CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE and CL_KERNEL_SUB_GROUP_COUNT_FOR_NDRANGE
                CB_STREAM_OK(info(kernel,device,0x2033,sizeof(group_size),&group_size,sizeof(width),&width,nullptr));
                CB_STREAM_OK(info(kernel,device,0x2034,sizeof(group_size),&group_size,sizeof(count),&count,nullptr));
                if(width!=group_size||count!=1)return fail("unexpected subgroup for Adreno 735",stage);
            }
#endif
        }
        const size_t scratch=size_t((capacity_+tile_-1)/tile_)*groups_*(dim_+2)*16;
        if(!alloc(query_,CL_MEM_READ_ONLY,width*sizeof(float)) || !alloc(partial_,CL_MEM_READ_WRITE,scratch) ||
           !alloc(result_,CL_MEM_WRITE_ONLY,width*sizeof(float)) || !alloc(mask_,CL_MEM_READ_ONLY,size_t(capacity_)*2)) return false;
        if(!bind(first_,2,query_) || !bind(first_,3,partial_) || !bind(first_,7,mask_) ||
           !bind(second_,0,partial_) || !bind(second_,1,result_)) return false;
        ready_=true;
        error_[0]=0;
        return true;
    }
    // reset and update take dense rows of trailing KV heads without padding.
    bool reset(int il,const void *k,const void *v,int realRows) {
        if(!ready_||busy_||!valid_layer(il))return fail("reset state or layer",il);
        invalidate(il);
        if(!k||!v||realRows<1||realRows>capacity_)return fail("reset row count",realRows);
        auto &l=layers_[il];
        if(!reserve_layer(il,realRows))return false;
        CB_STREAM_OK(api.clEnqueueWriteBuffer(queue_,l.k,CL_TRUE,0,size_t(realRows)*packed,k,0,nullptr,nullptr));
        CB_STREAM_OK(api.clEnqueueWriteBuffer(queue_,l.v,CL_TRUE,0,size_t(realRows)*packed,v,0,nullptr,nullptr));
        l.n=realRows;
        return true;
    }
    // k and v point to the first byte of the requested physical row.
    bool update(int il, int row, const void* k, const void* v) {
        if(!ready_ || busy_ || !has(il) || !k || !v || row<0 || row>rows(il) || row>=capacity_)
            return fail("update range or state",row);
        if(pending_>=0) drain();
        auto &l=layers_[il];
        if(!reserve_layer(il,row+1))return false;
        std::memcpy(step_,k,packed);
        std::memcpy(step_+packed,v,packed);
        pending_=il;
        const size_t offset=packed*size_t(row);
        const int n=l.n;
        l.n=0;
        CB_STREAM_OK(api.clEnqueueWriteBuffer(queue_,l.k,CL_FALSE,offset,packed,step_,0,nullptr,nullptr));
        CB_STREAM_OK(api.clEnqueueWriteBuffer(queue_,l.v,CL_FALSE,offset,packed,step_+packed,0,nullptr,nullptr));
        l.n=(row==n)?n+1:n;
        return true;
    }
    // mask is the additive half-precision mask for a single query. An absent
    // mask makes all nRows visible. Trailing masked padding never touches KV.
    bool begin(int il, const float *q, const uint16_t *mask, int nRows, float scale) {
        if(!ready_ || busy_ || !has(il) || !q || nRows<1 || nRows>65536 ||
           !finite(scale) || scale<=0) return fail("begin arguments or state",il);
        int visible=nRows;
        if(mask) while(visible && hidden(mask[visible-1])) --visible;
        if(!visible || visible>rows(il)) return fail("visible rows outside cache",visible);
        cl_uint masked=0;
        if(mask) {
            uint16_t any=0;
            for(int i=0;i<visible;++i) any|=mask[i];
            masked=(any&0x7fffu)!=0;
            if(masked) for(int i=0;i<visible;++i) {
                const uint16_t bits=mask[i];
                if(hidden(bits)) masks_[i]=0xfc00u;
                else if((bits&0x7c00u)==0x7c00u) return fail("invalid mask",i);
                else masks_[i]=bits;
            }
        }
        const cl_uint count=cl_uint(visible), tiles=cl_uint((visible+tile_-1)/tile_);
        auto &l=layers_[il];
        if(!bind(first_,0,l.k) || !bind(first_,1,l.v) || !bind(first_,4,tiles) ||
           !bind(first_,5,count) || !bind(first_,6,scale) || !bind(first_,8,masked) ||
           !bind(second_,2,tiles)) return false;
        std::memcpy(q_,q+width,width*sizeof(float));
        const size_t w1=64,w2=128,g1=size_t(tiles)*groups_*w1,g2=size_t(groups_)*(dim_/16)*w2;
        busy_=true;
        if(masked) CB_STREAM_OK(api.clEnqueueWriteBuffer(queue_,mask_,CL_FALSE,0,2*size_t(count),masks_.get(),0,nullptr,nullptr));
        CB_STREAM_OK(api.clEnqueueWriteBuffer(queue_,query_,CL_FALSE,0,width*sizeof(float),q_,0,nullptr,nullptr));
        CB_STREAM_OK(api.clEnqueueNDRangeKernel(queue_,first_,1,nullptr,&g1,&w1,0,nullptr,nullptr));
        CB_STREAM_OK(api.clEnqueueNDRangeKernel(queue_,second_,1,nullptr,&g2,&w2,0,nullptr,nullptr));
        CB_STREAM_OK(api.clEnqueueReadBuffer(queue_,result_,CL_FALSE,0,width*sizeof(float),out_,0,nullptr,&event_));
        CB_STREAM_OK(api.clFlush(queue_));
        return true;
    }
    // Only the trailing query heads are written, after the read event.
    bool finish(float *out) {
        if(!busy_ || !event_ || !out) return fail("finish arguments or state");
        using Clock=std::chrono::steady_clock;
        const auto deadline=Clock::now()+std::chrono::milliseconds(5);
        if(mode_!=2) CB_STREAM_OK(api.clFinish(queue_));
        unsigned spins=0;
        for(;;) {
            cl_int status=CL_QUEUED;
            CB_STREAM_OK(api.clGetEventInfo(event_,CL_EVENT_COMMAND_EXECUTION_STATUS,sizeof(status),&status,nullptr));
            if(status<0) return fail("read failed",status);
            if(status==CL_COMPLETE) break;
            if((++spins & 255u)==0 && Clock::now()>=deadline) {
                CB_STREAM_OK(api.clFinish(queue_));
                CB_STREAM_OK(api.clGetEventInfo(event_,CL_EVENT_COMMAND_EXECUTION_STATUS,sizeof(status),&status,nullptr));
                if(status!=CL_COMPLETE) return fail("read incomplete",status);
                break;
            }
        }
        auto ev=event_;
        busy_=false; pending_=-1; event_=nullptr;
        CB_STREAM_OK(api.clReleaseEvent(ev));
        for(size_t i=0;i<width;++i) if(!finite(out_[i])) return fail("non-finite attention output");
        std::memcpy(out+width,out_,width*sizeof(float));
        return true;
    }
};
#undef CB_STREAM_SYMBOLS
#undef CB_STREAM_OK
} // namespace cb
