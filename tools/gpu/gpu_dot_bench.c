/* gpu_dot_bench.c - Adreno OpenCL int8 matvec over 512 MB: native
 * dot_acc_sat_4x8packed (cl_khr_integer_dot_product) vs manual char4 MACs,
 * row-per-item vs workgroup-per-row. Run with the ICD env (see fp16_probe.c).
 * Build: clang -O2 tools/gpu/gpu_dot_bench.c -o tools/gpu/out/gpu_dot_bench -ldl */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <time.h>
#include <stdint.h>

typedef int cl_int;
typedef unsigned long long cl_bitfield;
typedef unsigned int cl_uint;
typedef void *cl_platform_id;
typedef void *cl_device_id;
typedef void *cl_context;
typedef void *cl_command_queue;
typedef void *cl_program;
typedef void *cl_kernel;
typedef void *cl_mem;
typedef void *cl_event;

typedef cl_int (*p_get_platforms)(cl_uint, cl_platform_id *, cl_uint *);
typedef cl_int (*p_get_devices)(cl_platform_id, cl_bitfield, cl_uint,
                                cl_device_id *, cl_uint *);
typedef cl_int (*p_get_dev_info)(cl_device_id, cl_bitfield, size_t, void *, size_t *);
typedef cl_context (*p_create_ctx)(const void *, cl_uint, const cl_device_id *,
                                   void (*)(void *, cl_uint, const char **, void *),
                                   void *, cl_int *);
typedef cl_command_queue (*p_create_q)(cl_context, cl_device_id, cl_bitfield, cl_int *);
typedef cl_program (*p_create_prog)(cl_context, cl_uint, const char **, const size_t *,
                                    cl_int *);
typedef cl_int (*p_build)(cl_program, cl_uint, const char *, const char *,
                          void (*)(void *, cl_uint, const char **, void *), void *);
typedef cl_int (*p_build_info)(cl_program, cl_device_id, cl_bitfield, size_t,
                               void *, size_t *);
typedef cl_kernel (*p_create_kernel)(cl_program, const char *, cl_int *);
typedef cl_int (*p_set_arg)(cl_kernel, cl_uint, size_t, const void *);
typedef cl_mem (*p_create_buf)(cl_context, cl_bitfield, size_t, void *, cl_int *);
typedef cl_int (*p_enqueue)(cl_command_queue, cl_kernel, cl_uint, const size_t *,
                            const size_t *, const size_t *, cl_uint,
                            const cl_event *, cl_event *);
typedef cl_int (*p_finish)(cl_command_queue);

#define CL_SUCCESS 0
#define CL_DEVICE_TYPE_GPU (1ull << 2)
#define CL_DEVICE_MAX_COMPUTE_UNITS 0x1002
#define CL_DEVICE_MAX_WORK_GROUP_SIZE 0x1004
#define CL_PROGRAM_BUILD_LOG 0x1183
/* buffer flags following src/gpu.c's working convention on this driver */
#define CL_MEM_READ_ONLY 0x4
#define CL_MEM_WRITE_ONLY 0x2
#define CL_MEM_COPY_HOST_PTR 0x20
#define CL_MEM_ALLOC_HOST_PTR 0x10

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* v2: raw half2 vector loads (not vload_half2, which returned float2 here),
 * and FOUR independent accumulators in both kernels - the v1 single-chain
 * version was latency-bound, so its ratio was ~1 by construction. */
static const char *SRC =
"#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable\n"
"#define DOT(a,b,s) dot_acc_sat_4x8packed_ss_int(a,b,s)\n"
"inline int man4(uint a, uint b, int s){ char4 p=as_char4(a), q=as_char4(b); return s+(int)p.x*q.x+(int)p.y*q.y+(int)p.z*q.z+(int)p.w*q.w; }\n"
"#define MAN(a,b,s) man4(a,b,s)\n"
"#define ROWK(name,OP) __kernel void name(__global const uint4 *w, __global const uint4 *x, __global int *y, int nv) {\\\n"
"  int r=get_global_id(0); __global const uint4 *a=w+(size_t)r*nv; int s0=0,s1=0;\\\n"
"  for(int i=0;i<nv;i++){ uint4 p=a[i], q=x[i]; s0=OP(p.x,q.x,s0); s1=OP(p.y,q.y,s1); s0=OP(p.z,q.z,s0); s1=OP(p.w,q.w,s1);} y[r]=s0+s1; }\n"
"#define WGK(name,OP) __kernel void name(__global const uint4 *w, __global const uint4 *x, __global int *y, int nv) {\\\n"
"  __local int red[64]; int r=get_group_id(0), l=get_local_id(0); __global const uint4 *a=w+(size_t)r*nv; int s=0;\\\n"
"  for(int i=l;i<nv;i+=64){ uint4 p=a[i], q=x[i]; s=OP(p.x,q.x,s); s=OP(p.y,q.y,s); s=OP(p.z,q.z,s); s=OP(p.w,q.w,s);}\\\n"
"  red[l]=s; barrier(CLK_LOCAL_MEM_FENCE); for(int k=32;k>0;k>>=1){ if(l<k) red[l]+=red[l+k]; barrier(CLK_LOCAL_MEM_FENCE);} if(!l) y[r]=red[0]; }\n"
"ROWK(row_dot,DOT)\nROWK(row_man,MAN)\nWGK(wg_dot,DOT)\nWGK(wg_man,MAN)\n";

int main(void) {
    void *lib = dlopen("libOpenCL.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
#define SYM(t, var, real) t var = (t)dlsym(lib, real)
    SYM(p_get_platforms, get_platforms, "clGetPlatformIDs");
    SYM(p_get_devices, get_devices, "clGetDeviceIDs");
    SYM(p_create_ctx, create_ctx, "clCreateContext");
    SYM(p_create_q, create_q, "clCreateCommandQueue");
    SYM(p_create_prog, create_prog, "clCreateProgramWithSource");
    SYM(p_build, build, "clBuildProgram");
    SYM(p_build_info, build_info, "clGetProgramBuildInfo");
    SYM(p_create_kernel, create_kernel, "clCreateKernel");
    SYM(p_set_arg, set_arg, "clSetKernelArg");
    SYM(p_create_buf, create_buf, "clCreateBuffer");
    SYM(p_enqueue, enqueue, "clEnqueueNDRangeKernel");
    SYM(p_finish, finish, "clFinish");
    typedef cl_int (*p_read)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void *, cl_uint, const cl_event *, cl_event *);
    SYM(p_read, readbuf, "clEnqueueReadBuffer");
#undef SYM
    cl_platform_id plat; cl_uint np; get_platforms(1, &plat, &np);
    cl_device_id dev; cl_uint nd; get_devices(plat, CL_DEVICE_TYPE_GPU, 1, &dev, &nd);
    cl_int err; cl_context ctx = create_ctx(NULL, 1, &dev, NULL, NULL, &err);
    cl_command_queue q = create_q(ctx, dev, 0, &err);
    cl_program pr = create_prog(ctx, 1, &SRC, NULL, &err);
    if (build(pr, 1, &dev, "-cl-std=CL3.0", NULL, NULL) != CL_SUCCESS) {
        static char log[16384]; build_info(pr, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
        fprintf(stderr, "build failed:\n%s\n", log); return 1;
    }
    const uint32_t n = 1024, nv = n / 16; const size_t wb = (size_t)512 << 20; const uint32_t rows = wb / n;
    int8_t *w = malloc(wb), *x = malloc(n); int32_t *y = malloc(rows * 4);
    uint64_t s = 0x9E3779B97F4A7C15ull;
    for (size_t i = 0; i < wb; i += 8) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; memcpy(w + i, &s, 8); }
    for (uint32_t i = 0; i < n; i++) x[i] = (int8_t)(i * 37 + 11);
    cl_mem dw = create_buf(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, wb, w, &err);
    if (err) { fprintf(stderr, "buf %d\n", err); return 1; }
    cl_mem dx = create_buf(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, n, x, &err);
    cl_mem dy = create_buf(ctx, CL_MEM_WRITE_ONLY, rows * 4, NULL, &err);
    const char *names[] = { "row_dot", "row_man", "wg_dot", "wg_man" };
    for (int kk = 0; kk < 4; kk++) {
        cl_kernel K = create_kernel(pr, names[kk], &err);
        int nvi = nv;
        set_arg(K, 0, sizeof dw, &dw); set_arg(K, 1, sizeof dx, &dx); set_arg(K, 2, sizeof dy, &dy); set_arg(K, 3, 4, &nvi);
        size_t g = kk < 2 ? rows : (size_t)rows * 64, l = 64;
        enqueue(q, K, 1, NULL, &g, &l, 0, NULL, NULL); finish(q);
        double t0 = now_sec();
        for (int r = 0; r < 8; r++) enqueue(q, K, 1, NULL, &g, &l, 0, NULL, NULL);
        finish(q);
        double t = (now_sec() - t0) / 8;
        readbuf(q, dy, 1, 0, rows * 4, y, 0, NULL, NULL);
        int bad = 0;
        for (uint32_t r = 0; r < rows; r += rows / 64 + 1) { int32_t a = 0; for (uint32_t j = 0; j < n; j++) a += w[(size_t)r * n + j] * x[j]; if (a != y[r]) bad++; }
        printf("%-8s %.2f ms/pass  %.1f GB/s  -> %.0f tok/s @0.6GB  bad=%d\n", names[kk], t * 1e3, wb / t / 1e9, wb / t / 0.6e9, bad);
    }
    return 0;
}
