// Query the first graphics device selected by StreamAttention and compile its
// Qwen3.5-9B kernels. No command queue, model weights or device setup required.
// Optional properties may be unavailable. The preferred work group multiple
// is a driver hint for selecting launch dimensions.
#define CL_TARGET_OPENCL_VERSION 300
#include "CL/cl.h"
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

// Khronos cl_ext.h, cl_khr_fp16 and cl_qcom_ext_host_ptr.
constexpr cl_device_info CL_DEVICE_HALF_FP_CONFIG = 0x1033;
constexpr cl_device_info CL_DEVICE_EXT_MEM_PADDING_IN_BYTES_QCOM = 0x40A0;
constexpr cl_device_info CL_DEVICE_PAGE_SIZE_QCOM = 0x40A1;
#if defined(CB_QWEN9_ADRENO) && CB_QWEN9_ADRENO
static constexpr char source[] =
#include "qwen9_adreno.inc"
;
static constexpr char opts[] = "-cl-std=CL2.0 -cl-mad-enable -DTILE=32 -DDIM=256 -DACTIVE=2 -DGQA=4";
#else
static constexpr char source[] =
#include "stream_kernel.inc"
;
static constexpr char opts[] = "-cl-std=CL1.2 -cl-mad-enable -DTILE=32 -DDIM=256 -DACTIVE=2 -DGQA=4";
#endif
static void *lib;
static cl_device_id d;
static decltype(&clGetDeviceInfo) device_info;
static decltype(&clGetKernelWorkGroupInfo) workgroup_info;
using Subgroup = decltype(&clGetKernelSubGroupInfo);
static Subgroup core, khr;
[[noreturn]] static void stop(const char *s, int code) {
    std::fprintf(stderr,"probe_error=%s code=%d\n",s,code);
    std::exit(1);
}
template <class T> static T load(const char *name, bool required=true) {
    auto p = reinterpret_cast<T>(dlsym(lib,name));
    if (!p && required) stop(name,-1);
    return p;
}
#define LOAD(f) load<decltype(&f)>(#f)
#define CHECK(call) do {cl_int code=(call); if(code) stop(#call,code);} while(0)
static void printval(const char *key, int code, const void *buf, size_t n) {
    unsigned long long x=0;
    if (code || !n || n>sizeof(x)) {
        std::printf("%s=unavailable(%d,%zu)\n",key,code,n);
        return;
    }
    std::memcpy(&x,buf,n);
    std::printf("%s=%llu\n",key,x);
}
static void number(cl_device_info tag, const char *key) {
    cl_ulong x=0;
    size_t n=0;
    int code=device_info(d,tag,sizeof(x),&x,&n);
    printval(key,code,&x,n);
}
static char strings[65536];
static void text(cl_device_info tag, const char *key) {
    size_t n=0;
    CHECK(device_info(d,tag,sizeof(strings),strings,&n));
    if (!n || n>sizeof(strings)) stop(key,-1);
    strings[sizeof(strings)-1]=0;
    std::printf("%s=%s\n",key,strings);
}
#define NUM(tag) number(tag,#tag)
#define STR(tag) text(tag,#tag)
static void group(cl_kernel k, cl_kernel_work_group_info tag, const char *key) {
    cl_ulong x=0;
    size_t n=0;
    int code=workgroup_info(k,d,tag,sizeof(x),&x,&n);
    printval(key,code,&x,n);
}
#define WG(tag) group(k,tag,#tag)
static void subgroup(cl_kernel k,size_t threads,cl_kernel_sub_group_info tag,const char *key) {
    size_t out=0,n=0;
    int code=CL_INVALID_OPERATION;
    if(core) code=core(k,d,tag,sizeof(threads),&threads,sizeof(out),&out,&n);
    if(code && khr) code=khr(k,d,tag,sizeof(threads),&threads,sizeof(out),&out,&n);
    printval(key,code,&out,n);
}
static void inspect(cl_program program,const char *name,size_t expected) {
    int err=0;
    auto k=LOAD(clCreateKernel)(program,name,&err);
    if (!k || err) stop(name,err);
    std::printf("[kernel %s]\n",name);
    size_t local[3]{};
    CHECK(workgroup_info(k,d,CL_KERNEL_COMPILE_WORK_GROUP_SIZE,sizeof(local),local,nullptr));
    std::printf("CL_KERNEL_COMPILE_WORK_GROUP_SIZE=%zu,%zu,%zu\n",local[0],local[1],local[2]);
    if(local[0]!=expected || local[1]!=1 || local[2]!=1) stop("unexpected kernel dimensions",-1);
    WG(CL_KERNEL_WORK_GROUP_SIZE); WG(CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE);
    WG(CL_KERNEL_LOCAL_MEM_SIZE); WG(CL_KERNEL_PRIVATE_MEM_SIZE);
    subgroup(k,expected,CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE,"CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE");
    subgroup(k,expected,CL_KERNEL_SUB_GROUP_COUNT_FOR_NDRANGE,"CL_KERNEL_SUB_GROUP_COUNT_FOR_NDRANGE");
    CHECK(LOAD(clReleaseKernel)(k));
}
int main() {
    setvbuf(stdout,nullptr,_IONBF,0);
    std::printf("variant=%s\n",DEVICE_VARIANT);
    lib=dlopen("libOpenCL.so",RTLD_NOW|RTLD_LOCAL);
    if(!lib) lib=dlopen("/vendor/lib64/libOpenCL.so",RTLD_NOW|RTLD_LOCAL);
    if(!lib) stop("OpenCL loader unavailable",-1);
    cl_platform_id platform=nullptr;
    CHECK(LOAD(clGetPlatformIDs)(1,&platform,nullptr));
    CHECK(LOAD(clGetDeviceIDs)(platform,CL_DEVICE_TYPE_GPU,1,&d,nullptr));
    device_info=LOAD(clGetDeviceInfo);
    workgroup_info=LOAD(clGetKernelWorkGroupInfo);
    STR(CL_DEVICE_NAME); STR(CL_DEVICE_VENDOR); STR(CL_DEVICE_VERSION);
    STR(CL_DRIVER_VERSION); STR(CL_DEVICE_OPENCL_C_VERSION);
    NUM(CL_DEVICE_VENDOR_ID); NUM(CL_DEVICE_MAX_COMPUTE_UNITS); NUM(CL_DEVICE_MAX_CLOCK_FREQUENCY);
    NUM(CL_DEVICE_MAX_WORK_GROUP_SIZE); NUM(CL_DEVICE_PREFERRED_WORK_GROUP_SIZE_MULTIPLE);
    NUM(CL_DEVICE_MAX_NUM_SUB_GROUPS); NUM(CL_DEVICE_SUB_GROUP_INDEPENDENT_FORWARD_PROGRESS);
    size_t dims[16]{},bytes=0;
    CHECK(device_info(d,CL_DEVICE_MAX_WORK_ITEM_SIZES,sizeof(dims),dims,&bytes));
    if (bytes>sizeof(dims) || bytes%sizeof(size_t)) stop("unexpected work item sizes",-1);
    std::printf("CL_DEVICE_MAX_WORK_ITEM_SIZES=");
    for(size_t i=0;i<bytes/sizeof(size_t);++i) std::printf("%s%zu",i?",":"",dims[i]);
    std::puts("");
    NUM(CL_DEVICE_LOCAL_MEM_SIZE); NUM(CL_DEVICE_LOCAL_MEM_TYPE); NUM(CL_DEVICE_GLOBAL_MEM_SIZE);
    NUM(CL_DEVICE_MAX_MEM_ALLOC_SIZE); NUM(CL_DEVICE_GLOBAL_MEM_CACHE_TYPE);
    NUM(CL_DEVICE_GLOBAL_MEM_CACHELINE_SIZE); NUM(CL_DEVICE_GLOBAL_MEM_CACHE_SIZE);
    NUM(CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE); NUM(CL_DEVICE_MEM_BASE_ADDR_ALIGN);
    NUM(CL_DEVICE_SVM_CAPABILITIES); NUM(CL_DEVICE_PROFILING_TIMER_RESOLUTION);
    NUM(CL_DEVICE_SINGLE_FP_CONFIG); NUM(CL_DEVICE_HALF_FP_CONFIG); NUM(CL_DEVICE_DOUBLE_FP_CONFIG);
    NUM(CL_DEVICE_PREFERRED_VECTOR_WIDTH_HALF); NUM(CL_DEVICE_NATIVE_VECTOR_WIDTH_HALF);
    NUM(CL_DEVICE_PREFERRED_VECTOR_WIDTH_FLOAT); NUM(CL_DEVICE_NATIVE_VECTOR_WIDTH_FLOAT);
    NUM(CL_DEVICE_PREFERRED_VECTOR_WIDTH_CHAR); NUM(CL_DEVICE_NATIVE_VECTOR_WIDTH_CHAR);
    NUM(CL_DEVICE_IMAGE_SUPPORT); NUM(CL_DEVICE_IMAGE2D_MAX_WIDTH); NUM(CL_DEVICE_IMAGE2D_MAX_HEIGHT);
    NUM(CL_DEVICE_IMAGE_PITCH_ALIGNMENT); NUM(CL_DEVICE_IMAGE_BASE_ADDRESS_ALIGNMENT);
    STR(CL_DEVICE_EXTENSIONS);
    if (std::strstr(strings,"cl_qcom_ext_host_ptr")) {
        NUM(CL_DEVICE_EXT_MEM_PADDING_IN_BYTES_QCOM); NUM(CL_DEVICE_PAGE_SIZE_QCOM);
    }
    core=load<Subgroup>("clGetKernelSubGroupInfo",false);
    if (std::strstr(strings,"cl_khr_subgroups")) {
        auto ext=load<decltype(&clGetExtensionFunctionAddressForPlatform)>("clGetExtensionFunctionAddressForPlatform",false);
        if(ext) khr=reinterpret_cast<Subgroup>(ext(platform,"clGetKernelSubGroupInfoKHR"));
        if(!khr) khr=load<Subgroup>("clGetKernelSubGroupInfoKHR",false);
    }
    std::printf("subgroup_query_core=%d subgroup_query_khr=%d\n",int(core!=nullptr),int(khr!=nullptr));
    std::printf("source_sha256=%s\noptions=%s\n",SOURCE_DIGEST,opts);
    int err=0;
    auto ctx=LOAD(clCreateContext)(nullptr,1,&d,nullptr,nullptr,&err);
    if (!ctx || err) stop("clCreateContext",err);
    const char* src=source;
    auto prog=LOAD(clCreateProgramWithSource)(ctx,1,&src,nullptr,&err);
    if(!prog || err) stop("clCreateProgramWithSource",err);
    err=LOAD(clBuildProgram)(prog,1,&d,opts,nullptr,nullptr);
    if(err) {
        if (!LOAD(clGetProgramBuildInfo)(prog,d,CL_PROGRAM_BUILD_LOG,sizeof(strings),strings,nullptr)) {
            strings[sizeof(strings)-1]=0;
            std::fprintf(stderr,"%s\n",strings);
        }
        stop("clBuildProgram",err);
    }
    inspect(prog,"stage1",64);
    inspect(prog,"stage2",128);
    CHECK(LOAD(clReleaseProgram)(prog));
    CHECK(LOAD(clReleaseContext)(ctx));
    dlclose(lib);
    std::puts("probe_status=ok");
}
