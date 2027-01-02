/*
 * Adreno 840 (OpenCL 3.0) compute backend for fold8.
 *
 * Features:
 *  - Self-bootstrapping OpenCL ICD loader (gpu_prepare_env) matching npu_prepare_env.
 *  - Context performance hints (CL_CONTEXT_PERF_HINT_QCOM: high/normal/low).
 *  - Zero-copy I/O-coherent /dev/dma_heap/system buffers (CL_MEM_ION_HOST_PTR_QCOM |
 *    CL_MEM_HOST_IOCOHERENT_QCOM): CPU reads/writes at cached speed (~67 GB/s),
 *    Adreno 840 reads/writes coherently (~55-65 GB/s) with no cache maintenance.
 *  - Subgroup-shuffle reductions (cl_khr_subgroups + cl_khr_subgroup_shuffle,
 *    zero local-memory barriers) and hardware vload_half().
 *  - Persistent GEMV kernels (Q4_0, Q4_K, Q5_K, Q6_K, Q8_0, F32, BF16, IQ1_S, IQ1_M).
 *  - Batched GEMM kernels (BT=8 tokens per weight load) + multi-matrix batching
 *    (gpu_mm_run_batch) for dense prefill/decode.
 *  - Online FlashAttention prefill kernel (gpu_attn_prefill) for causal &
 *    sliding-window GQA on f16 KV caches (Dory 2.0 and Gemma 4).
 */

#define _GNU_SOURCE
#include "gpu.h"
#include "quant.h"
#include "quant_tables.h"   /* iq1s_grid_bytes */

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef void *cl_platform_id;
typedef void *cl_device_id;
typedef void *cl_context;
typedef void *cl_command_queue;
typedef void *cl_program;
typedef void *cl_kernel;
typedef void *cl_mem;
typedef void *cl_event;
typedef int32_t cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef uint64_t cl_bitfield;
typedef cl_bitfield cl_mem_flags;
typedef cl_bitfield cl_command_queue_properties;
typedef intptr_t cl_context_properties;

enum {
    CL_SUCCESS = 0,
    CL_DEVICE_TYPE_GPU = (1 << 2),
    CL_DEVICE_TYPE_ALL = 0xFFFFFFFF,
    CL_DEVICE_NAME = 0x102B,
    CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002,
    CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F,
    CL_MEM_READ_WRITE = (1 << 0),
    CL_MEM_WRITE_ONLY = (1 << 1),
    CL_MEM_READ_ONLY = (1 << 2),
    CL_MEM_USE_HOST_PTR = (1 << 3),
    CL_MEM_COPY_HOST_PTR = (1 << 5),
    CL_MEM_EXT_HOST_PTR_QCOM = (1 << 29),
    CL_MEM_ION_HOST_PTR_QCOM = 0x40A8,
    CL_MEM_HOST_IOCOHERENT_QCOM = 0x40A9,
    CL_PROGRAM_BUILD_LOG = 0x1183,
    CL_CONTEXT_PERF_HINT_QCOM = 0x40C2,
    CL_PERF_HINT_HIGH_QCOM = 0x40C3,
    CL_PERF_HINT_NORMAL_QCOM = 0x40C4,
    CL_PERF_HINT_LOW_QCOM = 0x40C5,
};

typedef struct {
    cl_uint allocation_type;
    cl_uint host_cache_policy;
    int ion_filedesc;
    void *ion_hostptr;
} cl_ion_host_ptr_qcom;

struct gpu_dma_req { uint64_t len; uint32_t fd, fd_flags; uint64_t heap_flags; };
#define GPU_DMA_ALLOC _IOWR('H', 0, struct gpu_dma_req)

typedef struct {
    void *lib;
    int loaded;
    cl_int (*GetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
    cl_int (*GetDeviceIDs)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id *, cl_uint *);
    cl_int (*GetDeviceInfo)(cl_device_id, cl_uint, size_t, void *, size_t *);
    cl_context (*CreateContext)(const cl_context_properties *, cl_uint,
                                const cl_device_id *, void *, void *, cl_int *);
    cl_command_queue (*CreateCommandQueue)(cl_context, cl_device_id,
                                           cl_command_queue_properties, cl_int *);
    cl_program (*CreateProgramWithSource)(cl_context, cl_uint, const char **,
                                          const size_t *, cl_int *);
    cl_int (*BuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *,
                           void (*)(cl_program, void *), void *);
    cl_int (*GetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void *, size_t *);
    cl_kernel (*CreateKernel)(cl_program, const char *, cl_int *);
    cl_mem (*CreateBuffer)(cl_context, cl_mem_flags, size_t, void *, cl_int *);
    cl_int (*SetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
    cl_int (*EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *,
                                   const size_t *, const size_t *, cl_uint,
                                   const cl_event *, cl_event *);
    cl_int (*EnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t,
                                 const void *, cl_uint, const cl_event *, cl_event *);
    cl_int (*EnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t,
                                void *, cl_uint, const cl_event *, cl_event *);
    cl_int (*Flush)(cl_command_queue);
    cl_int (*Finish)(cl_command_queue);
    cl_int (*ReleaseMemObject)(cl_mem);
    cl_int (*ReleaseKernel)(cl_kernel);
    cl_int (*ReleaseProgram)(cl_program);
    cl_int (*ReleaseCommandQueue)(cl_command_queue);
    cl_int (*ReleaseContext)(cl_context);
} cl_api;

static cl_api api;

/* Shared I/O-coherent dma_heap arena (zero-copy CPU<->Adreno). */
typedef struct {
    int fd;
    uint8_t *va;
    size_t sz;
    cl_mem buf;
    int coherent; /* 1 = dma_heap ION IOCOHERENT, 0 = fallback standard CL buffer */
} gpu_arena;

typedef struct {
    cl_context ctx;
    cl_command_queue queue;
    cl_program program;
    cl_kernel k_q4_0, k_q4, k_q5, k_q6, k_q8, k_f32, k_bf16, k_iq1s, k_iq1m;
    cl_kernel k_q4_0_m, k_q4_m, k_q5_m, k_q6_m, k_q8_m;
    cl_kernel k_attn64, k_attn128, k_attn256, k_attn512;
    cl_kernel k_gdp;
    cl_mem gridbuf;
    gpu_arena io; /* 64 MiB zero-copy staging/IO arena */
    cl_ulong gmem;
    int refs;
    int state; /* 0 = uninit, 1 = ready, -1 = failed */
    int perf_hint;
    /* telemetry */
    double mm_s, mm_stage_s, attn_s, attn_copy_s, gdp_s, gdp_copy_s;
    long mm_calls, mm_batches, attn_calls, gdp_calls;
    /* async FlashAttention in-flight state */
    int attn_inflight;
    size_t attn_o_off, attn_o_bytes;
    double attn_t0, attn_tc1;
} gpu_dev;

static gpu_dev dev;

struct gpu_tensor {
    cl_mem wbuf, xbuf, ybuf;
    uint64_t n_in, n_out;
    uint32_t type;
    int failed;
};

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ---- self-bootstrapping OpenCL ICD env (matches npu_prepare_env) ---- */

static int ocl_dir_ok(const char *dir) {
    char p1[4200], p2[4200];
    if (!dir || !*dir) return 0;
    snprintf(p1, sizeof p1, "%s/libOpenCL.so", dir);
    snprintf(p2, sizeof p2, "%s/adreno.icd", dir);
    return access(p1, R_OK) == 0 && access(p2, R_OK) == 0;
}

static const char *ocl_icd_dir(void) {
    static char buf[4096];
    if (buf[0] && ocl_dir_ok(buf)) return buf;
    buf[0] = 0;
    const char *env = getenv("FOLD8_OCL_DIR");
    if (env && *env && ocl_dir_ok(env)) {
        snprintf(buf, sizeof buf, "%s", env);
        return buf;
    }
    if (ocl_dir_ok("tools/gpu/out/icd")) {
        if (realpath("tools/gpu/out/icd", buf)) return buf;
        snprintf(buf, sizeof buf, "tools/gpu/out/icd");
        return buf;
    }
    char exe[4096];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n > 0) {
        exe[n] = 0;
        char *slash = strrchr(exe, '/');
        if (slash) {
            *slash = 0;
            snprintf(buf, sizeof buf, "%s/tools/gpu/out/icd", exe);
            if (ocl_dir_ok(buf)) return buf;
        }
    }
    const char *home = getenv("HOME");
    if (home && *home) {
        snprintf(buf, sizeof buf, "%s/.cache/fold8-cl", home);
        if (ocl_dir_ok(buf)) return buf;
    }
    buf[0] = 0;
    return NULL;
}

static void gpu_prepend_env(const char *name, const char *dir) {
    const char *old = getenv(name);
    if (old && strstr(old, dir)) return;
    size_t n = strlen(dir) + (old && *old ? strlen(old) + 2 : 1);
    char *v = (char *)malloc(n);
    if (!v) return;
    if (old && *old) snprintf(v, n, "%s:%s", dir, old);
    else snprintf(v, n, "%s", dir);
    setenv(name, v, 1);
    free(v);
}

void gpu_prepare_env(int argc, char **argv) {
    const char *dir = ocl_icd_dir();
    if (!dir || getenv("FOLD8_GPU_REEXEC")) return;
    const char *ld = getenv("LD_LIBRARY_PATH");
    const char *icd = getenv("OCL_ICD_VENDORS");
    if (ld && strstr(ld, dir) && icd && strstr(icd, dir)) return;
    gpu_prepend_env("LD_LIBRARY_PATH", dir);
    setenv("OCL_ICD_VENDORS", dir, 1);
    setenv("FOLD8_GPU_REEXEC", "1", 1);
    (void)argc;
    execv("/proc/self/exe", argv);
    fprintf(stderr, "gpu: re-exec with OpenCL env failed: %s\n", strerror(errno));
}

/* ---- mode / strict / request state ---- */

static int strict_set, strict_val;
static int mode_set, mode_val;

void gpu_set_strict(int on) { strict_set = 1; strict_val = on ? 1 : 0; }
int gpu_strict(void) {
    if (!strict_set) {
        const char *s = getenv("FOLD8_GPU_STRICT");
        strict_val = s && *s && strcmp(s, "0") != 0;
        strict_set = 1;
    }
    return strict_val;
}

int gpu_parse_mode(const char *s) {
    if (!s || !*s || !strcmp(s, "all") || !strcmp(s, "1")) return GPU_MODE_ALL;
    if (!strcmp(s, "off") || !strcmp(s, "0")) return GPU_MODE_OFF;
    if (!strcmp(s, "attn") || !strcmp(s, "attention")) return GPU_MODE_ATTN;
    if (!strcmp(s, "prefill")) return GPU_MODE_PREFILL;
    if (!strcmp(s, "decode")) return GPU_MODE_DECODE;
    if (!strcmp(s, "head")) return GPU_MODE_HEAD;
    return -1;
}

void gpu_set_mode(int mode) { mode_set = 1; mode_val = mode; }
int gpu_mode(void) {
    if (!mode_set) {
        const char *s = getenv("FOLD8_GPU_MODE");
        if (s && *s) {
            int m = gpu_parse_mode(s);
            mode_val = m >= 0 ? m : GPU_MODE_ALL;
        } else {
            const char *ho = getenv("FOLD8_GPU_HEAD_ONLY");
            mode_val = (ho && *ho && strcmp(ho, "0") != 0) ? GPU_MODE_HEAD : GPU_MODE_ALL;
        }
        mode_set = 1;
    }
    return mode_val;
}

int gpu_requested(int cli_flag) {
    if (cli_flag) return 1;
    if (gpu_strict()) return 1;
    const char *s = getenv("FOLD8_GPU");
    return s && *s && strcmp(s, "0") != 0;
}

/* Heat caps the clocks of both processors, and the GPU falls further: at 160 of 1300 MHz its attention took
 * 3.2 s where a cool one took 0.4 s, and reading fell to half. At full clocks it is only ~20% ahead of the CPU
 * here, so it is used while its share of the full clock is at least 0.8 of the CPU's. --gpu-strict never asks. */
static long first_number(const char *path) {
    char b[64]; const int fd = open(path, O_RDONLY | O_CLOEXEC); if (fd < 0) return 0;
    const ssize_t n = read(fd, b, sizeof b - 1); close(fd); if (n <= 0) return 0;
    b[n] = 0; return strtol(b, NULL, 10);
}
static int gpu_too_hot(void) {
    if (gpu_strict()) return 0;
    static long gpu_full, cpu_full;
    if (!gpu_full) { gpu_full = first_number("/sys/class/kgsl/kgsl-3d0/gpu_available_frequencies") / 1000000; if (gpu_full <= 0) gpu_full = -1; }
    if (!cpu_full) { cpu_full = first_number("/sys/devices/system/cpu/cpufreq/policy0/cpuinfo_max_freq"); if (cpu_full <= 0) cpu_full = -1; }
    const long gpu = first_number("/sys/class/kgsl/kgsl-3d0/max_clock_mhz"), cpu = first_number("/sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq");
    if (gpu <= 0 || cpu <= 0 || gpu_full < 0 || cpu_full < 0) return 0;      /* unknown: as before */
    if (5.0 * (double)gpu / (double)gpu_full >= 4.0 * (double)cpu / (double)cpu_full) return 0;
    static int said;
    if (!said) { said = 1; fprintf(stderr, "gpu: heat holds it at %ld of %ld MHz, the CPU takes over until that ends\n", gpu, gpu_full); }
    return 1;
}

/* ---- OpenCL dynamic loader ---- */

static void *sym(const char *name) {
    void *p = dlsym(api.lib, name);
    if (!p) fprintf(stderr, "gpu: missing OpenCL symbol %s: %s\n", name, dlerror());
    return p;
}

static int cl_load(void) {
    if (api.loaded) return api.lib ? 0 : -1;
    api.loaded = 1;
    api.lib = dlopen("libOpenCL.so", RTLD_NOW | RTLD_LOCAL);
    if (!api.lib) {
        fprintf(stderr, "gpu: dlopen(libOpenCL.so) failed: %s\n", dlerror());
        return -1;
    }
#define LOAD(field, name) \
    do { *(void **)(&api.field) = sym(name); if (!api.field) goto fail; } while (0)
    LOAD(GetPlatformIDs, "clGetPlatformIDs");
    LOAD(GetDeviceIDs, "clGetDeviceIDs");
    LOAD(GetDeviceInfo, "clGetDeviceInfo");
    LOAD(CreateContext, "clCreateContext");
    LOAD(CreateCommandQueue, "clCreateCommandQueue");
    LOAD(CreateProgramWithSource, "clCreateProgramWithSource");
    LOAD(BuildProgram, "clBuildProgram");
    LOAD(GetProgramBuildInfo, "clGetProgramBuildInfo");
    LOAD(CreateKernel, "clCreateKernel");
    LOAD(CreateBuffer, "clCreateBuffer");
    LOAD(SetKernelArg, "clSetKernelArg");
    LOAD(EnqueueNDRangeKernel, "clEnqueueNDRangeKernel");
    LOAD(EnqueueWriteBuffer, "clEnqueueWriteBuffer");
    LOAD(EnqueueReadBuffer, "clEnqueueReadBuffer");
    LOAD(Flush, "clFlush");
    LOAD(Finish, "clFinish");
    LOAD(ReleaseMemObject, "clReleaseMemObject");
    LOAD(ReleaseKernel, "clReleaseKernel");
    LOAD(ReleaseProgram, "clReleaseProgram");
    LOAD(ReleaseCommandQueue, "clReleaseCommandQueue");
    LOAD(ReleaseContext, "clReleaseContext");
#undef LOAD
    return 0;
fail:
    dlclose(api.lib);
    api.lib = NULL;
    return -1;
}

/* ---- OpenCL Kernels (Adreno 840: hardware fp16 + subgroup shuffle + FlashAttention) ---- */

static const char *kernel_src_p1 =
"#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
"#pragma OPENCL EXTENSION cl_khr_subgroups : enable\n"
"#pragma OPENCL EXTENSION cl_khr_subgroup_shuffle : enable\n"
"inline float f16_to_f32(ushort h) {\n"
"    return vload_half(0, (const __private half *)&h);\n"
"}\n"
"inline float reduce8(float v) {\n"
"    v += sub_group_shuffle_xor(v, 4);\n"
"    v += sub_group_shuffle_xor(v, 2);\n"
"    v += sub_group_shuffle_xor(v, 1);\n"
"    return v;\n"
"}\n"
"inline float reduce16(float v) {\n"
"    v += sub_group_shuffle_xor(v, 8);\n"
"    v += sub_group_shuffle_xor(v, 4);\n"
"    v += sub_group_shuffle_xor(v, 2);\n"
"    v += sub_group_shuffle_xor(v, 1);\n"
"    return v;\n"
"}\n"
"inline float reduce32(float v) {\n"
"    v += sub_group_shuffle_xor(v, 16);\n"
"    v += sub_group_shuffle_xor(v, 8);\n"
"    v += sub_group_shuffle_xor(v, 4);\n"
"    v += sub_group_shuffle_xor(v, 2);\n"
"    v += sub_group_shuffle_xor(v, 1);\n"
"    return v;\n"
"}\n"
"inline int sb(uint4 h, int j) {\n"
"    uint w = (j < 4) ? h.y : ((j < 8) ? h.z : h.w);\n"
"    return (int)((w >> (8 * (j & 3))) & 0xffu);\n"
"}\n"
"inline void km_scale_min(int j, uint4 h, uchar *d, uchar *m) {\n"
"    if (j < 4) {\n"
"        *d = (uchar)(sb(h, j) & 63);\n"
"        *m = (uchar)(sb(h, j + 4) & 63);\n"
"    } else {\n"
"        *d = (uchar)((sb(h, j + 4) & 0x0f) | ((sb(h, j - 4) >> 6) << 4));\n"
"        *m = (uchar)((sb(h, j + 4) >> 4) | ((sb(h, j) >> 6) << 4));\n"
"    }\n"
"}\n"
"#define LPR 32\n"
"#define BT 16\n"
"/* ---- GEMV kernels (subgroup-shuffle reduced, zero local-memory barriers) ---- */\n"
"__kernel void q4_0_gemv(__global const uchar *w, __global const float *x,\n"
"                        __global float *y, const int n_in, const int n_out) {\n"
"    const int lid = get_local_id(0);\n"
"    const int row_in_grp = lid >> 5;\n"
"    const int lane = lid & 31;\n"
"    const int r = get_group_id(0) * (get_local_size(0) >> 5) + row_in_grp;\n"
"    float acc = 0.0f;\n"
"    if (r < n_out) {\n"
"        const int nb = n_in >> 5;\n"
"        const __global uchar *row = w + (size_t)r * (size_t)nb * 18u;\n"
"        for (int b = lane; b < nb; b += LPR) {\n"
"            const __global uchar *p = row + (size_t)b * 18u;\n"
"            float d = f16_to_f32((ushort)((uint)p[0] | ((uint)p[1] << 8)));\n"
"            const __global float *xb = x + b * 32;\n"
"            float s = 0.0f;\n"
"            #pragma unroll\n"
"            for (int j = 0; j < 16; j++) {\n"
"                uint q = p[2 + j];\n"
"                s = mad((float)((int)(q & 15u) - 8), xb[j], s);\n"
"                s = mad((float)((int)(q >> 4) - 8), xb[j + 16], s);\n"
"            }\n"
"            acc = mad(d, s, acc);\n"
"        }\n"
"    }\n"
"    acc = reduce32(acc);\n"
"    if (lane == 0 && r < n_out) y[r] = acc;\n"
"}\n"
"__kernel void q4k_gemv(__global const uchar *w, __global const float *x,\n"
"                       __global float *y, const int n_in, const int n_out) {\n"
"    const int lid = get_local_id(0);\n"
"    const int row_in_grp = lid >> 5;\n"
"    const int lane = lid & 31;\n"
"    const int r = get_group_id(0) * (get_local_size(0) >> 5) + row_in_grp;\n"
"    float acc = 0.0f;\n"
"    if (r < n_out) {\n"
"        int nb = n_in >> 8;\n"
"        int nchunk = nb << 3;\n"
"        const __global uint4 *base = (const __global uint4 *)(w + (size_t)r * (size_t)nb * 144u);\n"
"        for (int c = lane; c < nchunk; c += LPR) {\n"
"            int b = c >> 3, ci = c & 7, g = ci >> 1, t = ci & 1, is = ci & ~1;\n"
"            uint4 h = base[9 * b];\n"
"            uint4 q = base[9 * b + 1 + ci];\n"
"            const __global float *xb = x + b * 256 + 64 * g + t * 16;\n"
"            float d = f16_to_f32((ushort)(h.x & 0xffffu));\n"
"            float dmin = f16_to_f32((ushort)(h.x >> 16));\n"
"            uchar sc0, mn0, sc1, mn1;\n"
"            km_scale_min(is, h, &sc0, &mn0);\n"
"            km_scale_min(is + 1, h, &sc1, &mn1);\n"
"            float ds0 = d * (float)sc0, ms0 = dmin * (float)mn0;\n"
"            float ds1 = d * (float)sc1, ms1 = dmin * (float)mn1;\n"
"            float s0 = 0.0f, s1 = 0.0f, sx0 = 0.0f, sx1 = 0.0f;\n"
"            uint qv[4] = { q.x, q.y, q.z, q.w };\n"
"            #pragma unroll\n"
"            for (int w4 = 0; w4 < 4; w4++) {\n"
"                uint wv = qv[w4];\n"
"                float4 x0 = vload4(w4, xb);\n"
"                float4 x1 = vload4(w4, xb + 32);\n"
"                float4 lo = (float4)((wv) & 15u, (wv >> 8) & 15u, (wv >> 16) & 15u, (wv >> 24) & 15u);\n"
"                float4 hi = (float4)((wv >> 4) & 15u, (wv >> 12) & 15u, (wv >> 20) & 15u, (wv >> 28) & 15u);\n"
"                s0 += dot(lo, x0); sx0 += (x0.x + x0.y) + (x0.z + x0.w);\n"
"                s1 += dot(hi, x1); sx1 += (x1.x + x1.y) + (x1.z + x1.w);\n"
"            }\n"
"            acc += mad(ds0, s0, -ms0 * sx0) + mad(ds1, s1, -ms1 * sx1);\n"
"        }\n"
"    }\n"
"    acc = reduce32(acc);\n"
"    if (lane == 0 && r < n_out) y[r] = acc;\n"
"}\n"
"__kernel void q5k_gemv(__global const uchar *w, __global const float *x,\n"
"                       __global float *y, const int n_in, const int n_out) {\n"
"    const int lid = get_local_id(0);\n"
"    const int row_in_grp = lid >> 5;\n"
"    const int lane = lid & 31;\n"
"    const int r = get_group_id(0) * (get_local_size(0) >> 5) + row_in_grp;\n"
"    float acc = 0.0f;\n"
"    if (r < n_out) {\n"
"        int nb = n_in >> 8;\n"
"        int nchunk = nb << 3;\n"
"        const __global uint4 *base = (const __global uint4 *)(w + (size_t)r * (size_t)nb * 176u);\n"
"        for (int c = lane; c < nchunk; c += LPR) {\n"
"            int b = c >> 3, ci = c & 7, g = ci >> 1, t = ci & 1, is = ci & ~1;\n"
"            uint4 h = base[11 * b];\n"
"            uint4 q = base[11 * b + 3 + ci];\n"
"            uint4 qhb = base[11 * b + 1 + t];\n"
"            const __global float *xb = x + b * 256 + 64 * g + t * 16;\n"
"            float d = f16_to_f32((ushort)(h.x & 0xffffu));\n"
"            float dmin = f16_to_f32((ushort)(h.x >> 16));\n"
"            uchar sc0, mn0, sc1, mn1;\n"
"            km_scale_min(is, h, &sc0, &mn0);\n"
"            km_scale_min(is + 1, h, &sc1, &mn1);\n"
"            float ds0 = d * (float)sc0, ms0 = dmin * (float)mn0;\n"
"            float ds1 = d * (float)sc1, ms1 = dmin * (float)mn1;\n"
"            uint u1 = 1u << is, u2 = 2u << is;\n"
"            float s0 = 0.0f, s1 = 0.0f, sx0 = 0.0f, sx1 = 0.0f;\n"
"            uint qv[4] = { q.x, q.y, q.z, q.w };\n"
"            uint hv[4] = { qhb.x, qhb.y, qhb.z, qhb.w };\n"
"            #pragma unroll\n"
"            for (int w4 = 0; w4 < 4; w4++) {\n"
"                uint wv = qv[w4], hvv = hv[w4];\n"
"                float4 x0 = vload4(w4, xb);\n"
"                float4 x1 = vload4(w4, xb + 32);\n"
"                float4 lo = (float4)(\n"
"                    (float)((wv & 15u) + ((hvv & u1) ? 16u : 0u)),\n"
"                    (float)(((wv >> 8) & 15u) + (((hvv >> 8) & u1) ? 16u : 0u)),\n"
"                    (float)(((wv >> 16) & 15u) + (((hvv >> 16) & u1) ? 16u : 0u)),\n"
"                    (float)(((wv >> 24) & 15u) + (((hvv >> 24) & u1) ? 16u : 0u)));\n"
"                float4 hi = (float4)(\n"
"                    (float)(((wv >> 4) & 15u) + ((hvv & u2) ? 16u : 0u)),\n"
"                    (float)(((wv >> 12) & 15u) + (((hvv >> 8) & u2) ? 16u : 0u)),\n"
"                    (float)(((wv >> 20) & 15u) + (((hvv >> 16) & u2) ? 16u : 0u)),\n"
"                    (float)(((wv >> 28) & 15u) + (((hvv >> 24) & u2) ? 16u : 0u)));\n"
"                s0 += dot(lo, x0); sx0 += (x0.x + x0.y) + (x0.z + x0.w);\n"
"                s1 += dot(hi, x1); sx1 += (x1.x + x1.y) + (x1.z + x1.w);\n"
"            }\n"
"            acc += mad(ds0, s0, -ms0 * sx0) + mad(ds1, s1, -ms1 * sx1);\n"
"        }\n"
"    }\n"
"    acc = reduce32(acc);\n"
"    if (lane == 0 && r < n_out) y[r] = acc;\n"
"}\n"
"__kernel void q6k_gemv(__global const uchar *w, __global const float *x,\n"
"                       __global float *y, const int n_in, const int n_out) {\n"
"    const int lid = get_local_id(0);\n"
"    const int row_in_grp = lid >> 5;\n"
"    const int lane = lid & 31;\n"
"    const int r = get_group_id(0) * (get_local_size(0) >> 5) + row_in_grp;\n"
"    float acc = 0.0f;\n"
"    if (r < n_out) {\n"
"        int nb = n_in >> 8;\n"
"        const __global uchar *row = w + (size_t)r * (size_t)nb * 210u;\n"
"        for (int b = 0; b < nb; b++) {\n"
"            const __global uchar *p = row + (size_t)b * 210u;\n"
"            float d = f16_to_f32((ushort)((uint)p[208] | ((uint)p[209] << 8)));\n"
"            const __global char *sc = (const __global char *)(p + 192);\n"
"            const __global float *xb = x + b * 256;\n"
"            int is = lane >> 4;\n"
"            #pragma unroll\n"
"            for (int n = 0; n < 2; n++) {\n"
"                const __global uchar *ql = p + 64 * n;\n"
"                const __global uchar *qh = p + 128 + 32 * n;\n"
"                const __global char *scp = sc + 8 * n;\n"
"                const __global float *xn = xb + 128 * n;\n"
"                uint ql0 = ql[lane], ql1 = ql[lane + 32], qhv = qh[lane];\n"
"                int q1 = (int)((ql0 & 15u) | (((qhv) & 3u) << 4)) - 32;\n"
"                int q2 = (int)((ql1 & 15u) | (((qhv >> 2) & 3u) << 4)) - 32;\n"
"                int q3 = (int)((ql0 >> 4)  | (((qhv >> 4) & 3u) << 4)) - 32;\n"
"                int q4 = (int)((ql1 >> 4)  | (((qhv >> 6) & 3u) << 4)) - 32;\n"
"                float s = (float)scp[is]     * (float)q1 * xn[lane]\n"
"                        + (float)scp[is + 2] * (float)q2 * xn[lane + 32]\n"
"                        + (float)scp[is + 4] * (float)q3 * xn[lane + 64]\n"
"                        + (float)scp[is + 6] * (float)q4 * xn[lane + 96];\n"
"                acc = mad(d, s, acc);\n"
"            }\n"
"        }\n"
"    }\n"
"    acc = reduce32(acc);\n"
"    if (lane == 0 && r < n_out) y[r] = acc;\n"
"}\n"
"__kernel void q8_0_gemv(__global const uchar *w, __global const float *x,\n"
"                        __global float *y, const int n_in, const int n_out) {\n"
"    const int lid = get_local_id(0);\n"
"    const int row_in_grp = lid >> 5;\n"
"    const int lane = lid & 31;\n"
"    const int r = get_group_id(0) * (get_local_size(0) >> 5) + row_in_grp;\n"
"    float acc = 0.0f;\n"
"    if (r < n_out) {\n"
"        int nb = n_in >> 5;\n"
"        const __global uchar *row = w + (size_t)r * (size_t)nb * 34u;\n"
"        for (int b = lane; b < nb; b += LPR) {\n"
"            const __global uchar *p = row + (size_t)b * 34u;\n"
"            float d = f16_to_f32((ushort)((uint)p[0] | ((uint)p[1] << 8)));\n"
"            const __global char *qs = (const __global char *)(p + 2);\n"
"            const __global float *xb = x + b * 32;\n"
"            char16 q0 = vload16(0, qs), q1 = vload16(1, qs);\n"
"            float s = dot(convert_float4(q0.s0123), vload4(0, xb)) + dot(convert_float4(q0.s4567), vload4(1, xb))\n"
"                    + dot(convert_float4(q0.s89ab), vload4(2, xb)) + dot(convert_float4(q0.scdef), vload4(3, xb))\n"
"                    + dot(convert_float4(q1.s0123), vload4(4, xb)) + dot(convert_float4(q1.s4567), vload4(5, xb))\n"
"                    + dot(convert_float4(q1.s89ab), vload4(6, xb)) + dot(convert_float4(q1.scdef), vload4(7, xb));\n"
"            acc = mad(d, s, acc);\n"
"        }\n"
"    }\n"
"    acc = reduce32(acc);\n"
"    if (lane == 0 && r < n_out) y[r] = acc;\n"
"}\n"
"__kernel void f32_gemv(__global const float *w, __global const float *x,\n"
"                       __global float *y, const int n_in, const int n_out) {\n"
"    const int lid = get_local_id(0), row_in_grp = lid >> 5, lane = lid & 31;\n"
"    const int r = get_group_id(0) * (get_local_size(0) >> 5) + row_in_grp;\n"
"    float acc = 0.0f;\n"
"    if (r < n_out) {\n"
"        const __global float *row = w + (size_t)r * (size_t)n_in;\n"
"        float4 a4 = (float4)(0.0f);\n"
"        int nv = n_in >> 2;\n"
"        for (int c = lane; c < nv; c += LPR) a4 = mad(vload4(c, row), vload4(c, x), a4);\n"
"        acc = (a4.x + a4.y) + (a4.z + a4.w);\n"
"        for (int i = (nv << 2) + lane; i < n_in; i += LPR) acc = mad(row[i], x[i], acc);\n"
"    }\n"
"    acc = reduce32(acc);\n"
"    if (lane == 0 && r < n_out) y[r] = acc;\n"
"}\n"
"__kernel void bf16_gemv(__global const uchar *w, __global const float *x,\n"
"                        __global float *y, const int n_in, const int n_out) {\n"
"    const int lid = get_local_id(0), row_in_grp = lid >> 5, lane = lid & 31;\n"
"    const int r = get_group_id(0) * (get_local_size(0) >> 5) + row_in_grp;\n"
"    float acc = 0.0f;\n"
"    if (r < n_out) {\n"
"        const __global ushort *row = (const __global ushort *)(w + (size_t)r * (size_t)n_in * 2u);\n"
"        float8 a8 = (float8)(0.0f);\n"
"        int nv = n_in >> 3;\n"
"        for (int c = lane; c < nv; c += LPR) {\n"
"            uint8 u = convert_uint8(vload8(c, row)) << 16;\n"
"            a8 = mad(as_float8(u), vload8(c, x), a8);\n"
"        }\n"
"        acc = ((a8.s0 + a8.s1) + (a8.s2 + a8.s3)) + ((a8.s4 + a8.s5) + (a8.s6 + a8.s7));\n"
"        for (int i = (nv << 3) + lane; i < n_in; i += LPR) acc = mad(as_float((uint)row[i] << 16), x[i], acc);\n"
"    }\n"
"    acc = reduce32(acc);\n"
"    if (lane == 0 && r < n_out) y[r] = acc;\n"
"}\n"
"#define IQ1_DELTA 0.125f\n"
"inline float iq1_dot8(__global const char *g, float delta, __global const float *xp) {\n"
"    char8 gv = vload8(0, g);\n"
"    float8 xv = vload8(0, xp);\n"
"    float8 wv = convert_float8(gv) + delta;\n"
"    return dot(wv.lo, xv.lo) + dot(wv.hi, xv.hi);\n"
"}\n"
"__kernel void iq1s_gemv(__global const uchar *w, __global const float *x,\n"
"                        __global float *y, const int n_in, const int n_out,\n"
"                        __global const char *grid) {\n"
"    const int lid = get_local_id(0), row_in_grp = lid >> 5, lane = lid & 31;\n"
"    const int r = get_group_id(0) * (get_local_size(0) >> 5) + row_in_grp;\n"
"    float acc = 0.0f;\n"
"    if (r < n_out) {\n"
"        int nb = n_in >> 8, nsub = nb << 3;\n"
"        const __global uchar *row = w + (size_t)r * (size_t)nb * 50u;\n"
"        for (int s = lane; s < nsub; s += LPR) {\n"
"            int b = s >> 3, ib = s & 7;\n"
"            const __global uchar *p = row + (size_t)b * 50u;\n"
"            float d = f16_to_f32((ushort)((uint)p[0] | ((uint)p[1] << 8)));\n"
"            uint h = (uint)p[34 + 2 * ib] | ((uint)p[35 + 2 * ib] << 8);\n"
"            float dl = d * (float)(2u * ((h >> 12) & 7u) + 1u);\n"
"            float delta = (h & 0x8000u) ? -IQ1_DELTA : IQ1_DELTA;\n"
"            const __global float *xb = x + b * 256 + ib * 32;\n"
"            #pragma unroll\n"
"            for (int l = 0; l < 4; l++) {\n"
"                uint idx = (uint)p[2 + 4 * ib + l] | (((h >> (3 * l)) & 7u) << 8);\n"
"                acc = mad(dl, iq1_dot8(grid + idx * 8, delta, xb + l * 8), acc);\n"
"            }\n"
"        }\n"
"    }\n"
"    acc = reduce32(acc);\n"
"    if (lane == 0 && r < n_out) y[r] = acc;\n"
"}\n"
"__kernel void iq1m_gemv(__global const uchar *w, __global const float *x,\n"
"                        __global float *y, const int n_in, const int n_out,\n"
"                        __global const char *grid) {\n"
"    const int lid = get_local_id(0), row_in_grp = lid >> 5, lane = lid & 31;\n"
"    const int r = get_group_id(0) * (get_local_size(0) >> 5) + row_in_grp;\n"
"    float acc = 0.0f;\n"
"    if (r < n_out) {\n"
"        int nb = n_in >> 8, nsub = nb << 3;\n"
"        const __global uchar *row = w + (size_t)r * (size_t)nb * 56u;\n"
"        for (int s = lane; s < nsub; s += LPR) {\n"
"            int b = s >> 3, ib = s & 7;\n"
"            const __global uchar *p = row + (size_t)b * 56u;\n"
"            uint s0 = (uint)p[48] | ((uint)p[49] << 8), s1 = (uint)p[50] | ((uint)p[51] << 8);\n"
"            uint s2 = (uint)p[52] | ((uint)p[53] << 8), s3 = (uint)p[54] | ((uint)p[55] << 8);\n"
"            uint su = (s0 >> 12) | ((s1 >> 8) & 0x00f0u) | ((s2 >> 4) & 0x0f00u) | (s3 & 0xf000u);\n"
"            float d = f16_to_f32((ushort)su);\n"
"            int sh = 6 * (ib & 1);\n"
"            uint sc = (ib < 2) ? s0 : ((ib < 4) ? s1 : ((ib < 6) ? s2 : s3));\n"
"            float dl1 = d * (float)(2u * ((sc >> sh) & 7u) + 1u);\n"
"            float dl2 = d * (float)(2u * ((sc >> (sh + 3)) & 7u) + 1u);\n"
"            const __global uchar *qs = p + 4 * ib;\n"
"            uint qh0 = (uint)p[32 + 2 * ib], qh1 = (uint)p[33 + 2 * ib];\n"
"            const __global float *xb = x + b * 256 + ib * 32;\n"
"            acc = mad(dl1, iq1_dot8(grid + ((uint)qs[0] | ((qh0 & 7u) << 8)) * 8, (qh0 & 0x08u) ? -IQ1_DELTA : IQ1_DELTA, xb), acc);\n"
"            acc = mad(dl1, iq1_dot8(grid + ((uint)qs[1] | (((qh0 >> 4) & 7u) << 8)) * 8, (qh0 & 0x80u) ? -IQ1_DELTA : IQ1_DELTA, xb + 8), acc);\n"
"            acc = mad(dl2, iq1_dot8(grid + ((uint)qs[2] | ((qh1 & 7u) << 8)) * 8, (qh1 & 0x08u) ? -IQ1_DELTA : IQ1_DELTA, xb + 16), acc);\n"
"            acc = mad(dl2, iq1_dot8(grid + ((uint)qs[3] | (((qh1 >> 4) & 7u) << 8)) * 8, (qh1 & 0x80u) ? -IQ1_DELTA : IQ1_DELTA, xb + 24), acc);\n"
"        }\n"
"    }\n"
"    acc = reduce32(acc);\n"
"    if (lane == 0 && r < n_out) y[r] = acc;\n"
"}\n";

/* Part 2: Tiled BT=16 NR=8 __local-shared GEMM kernels + FlashAttention-2 prefill */
static const char *kernel_src_p2 =
"/* ---- Tiled Batched GEMM (BT=16 tokens x NR=8 rows, coalesced __local half4 lx[16][64]) ----\n"
" * 256 threads/WG = 8 rows x 32 lanes. 8 KiB local mem (high occupancy), 100% coalesced loads. */\n"
"#define LOAD_LX_COALESCED(X, LDA, K, T, T0, B) do { \\\n"
"    const int _c4 = lid & 63, _u0 = lid >> 6, _koff = (B) * 256 + _c4 * 4; \\\n"
"    for (int _s = 0; _s < 4; _s++) { \\\n"
"        int _u = _u0 + _s * 4; \\\n"
"        lx[_u][_c4] = ((T0) + _u < (T) && _koff < (K)) \\\n"
"            ? convert_half4(vload4(0, (X) + (size_t)_u * (size_t)(LDA) + (size_t)_koff)) \\\n"
"            : (half4)(0); \\\n"
"    } \\\n"
"} while (0)\n"
"#define STORE16(Y, LDC, R, M, T, T0) do { \\\n"
"    float _v0=reduce32(a0.x), _v1=reduce32(a0.y), _v2=reduce32(a0.z), _v3=reduce32(a0.w); \\\n"
"    float _v4=reduce32(a1.x), _v5=reduce32(a1.y), _v6=reduce32(a1.z), _v7=reduce32(a1.w); \\\n"
"    float _v8=reduce32(a2.x), _v9=reduce32(a2.y), _v10=reduce32(a2.z), _v11=reduce32(a2.w); \\\n"
"    float _v12=reduce32(a3.x), _v13=reduce32(a3.y), _v14=reduce32(a3.z), _v15=reduce32(a3.w); \\\n"
"    if (lane == 0 && (R) < (M)) { \\\n"
"        int _nt = (T) - (T0); \\\n"
"        __global float *_yo = (Y) + (size_t)(T0) * (size_t)(LDC) + (size_t)(R); \\\n"
"        if (_nt > 0)  _yo[0  * (size_t)(LDC)] = _v0;  if (_nt > 1)  _yo[1  * (size_t)(LDC)] = _v1;  \\\n"
"        if (_nt > 2)  _yo[2  * (size_t)(LDC)] = _v2;  if (_nt > 3)  _yo[3  * (size_t)(LDC)] = _v3;  \\\n"
"        if (_nt > 4)  _yo[4  * (size_t)(LDC)] = _v4;  if (_nt > 5)  _yo[5  * (size_t)(LDC)] = _v5;  \\\n"
"        if (_nt > 6)  _yo[6  * (size_t)(LDC)] = _v6;  if (_nt > 7)  _yo[7  * (size_t)(LDC)] = _v7;  \\\n"
"        if (_nt > 8)  _yo[8  * (size_t)(LDC)] = _v8;  if (_nt > 9)  _yo[9  * (size_t)(LDC)] = _v9;  \\\n"
"        if (_nt > 10) _yo[10 * (size_t)(LDC)] = _v10; if (_nt > 11) _yo[11 * (size_t)(LDC)] = _v11; \\\n"
"        if (_nt > 12) _yo[12 * (size_t)(LDC)] = _v12; if (_nt > 13) _yo[13 * (size_t)(LDC)] = _v13; \\\n"
"        if (_nt > 14) _yo[14 * (size_t)(LDC)] = _v14; if (_nt > 15) _yo[15 * (size_t)(LDC)] = _v15; \\\n"
"    } \\\n"
"} while (0)\n"
"__kernel void q4_0_gemm(__global const uchar *arena, ulong w_off, ulong x_off, ulong y_off,\n"
"                        int K, int M, int T, int lda, int ldc) {\n"
"    __local half4 lx[16][64];\n"
"    const int lid = get_local_id(0), row_in_grp = lid >> 5, lane = lid & 31;\n"
"    const int r = get_group_id(0) * 8 + row_in_grp;\n"
"    const int t0 = get_group_id(1) * 16;\n"
"    const __global float *x = (const __global float *)(arena + x_off) + (size_t)t0 * (size_t)lda;\n"
"    const int nb32 = K >> 5, nsb = (K + 255) >> 8;\n"
"    const __global uchar *row = (arena + w_off) + (size_t)min(r, M - 1) * (size_t)nb32 * 18u;\n"
"    const int blk = lane >> 2, l4 = lane & 3, klo = blk * 8 + l4, khi = klo + 4;\n"
"    float4 a0 = (float4)(0.0f), a1 = (float4)(0.0f), a2 = (float4)(0.0f), a3 = (float4)(0.0f);\n"
"    for (int b = 0; b < nsb; b++) {\n"
"        LOAD_LX_COALESCED(x, lda, K, T, t0, b);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        int b32 = b * 8 + blk;\n"
"        if (r < M && b32 < nb32) {\n"
"            const __global uchar *p = row + (size_t)b32 * 18u;\n"
"            half d = (half)f16_to_f32((ushort)((uint)p[0] | ((uint)p[1] << 8)));\n"
"            const __global uchar *qs = p + 2 + l4 * 4;\n"
"            uint q0 = qs[0], q1 = qs[1], q2 = qs[2], q3 = qs[3];\n"
"            half4 wlo = (half4)((half)((int)(q0 & 15u) - 8), (half)((int)(q1 & 15u) - 8), (half)((int)(q2 & 15u) - 8), (half)((int)(q3 & 15u) - 8)) * d;\n"
"            half4 whi = (half4)((half)((int)(q0 >> 4)  - 8), (half)((int)(q1 >> 4)  - 8), (half)((int)(q2 >> 4)  - 8), (half)((int)(q3 >> 4)  - 8)) * d;\n"
"            for (int u = 0; u < 16; u++) {\n"
"                half4 _p = mad(whi, lx[u][khi], wlo * lx[u][klo]);\n"
"                float v = ((float)_p.x + (float)_p.y) + ((float)_p.z + (float)_p.w);\n"
"                if (u < 4) { if (u == 0) a0.x += v; else if (u == 1) a0.y += v; else if (u == 2) a0.z += v; else a0.w += v; }\n"
"                else if (u < 8) { if (u == 4) a1.x += v; else if (u == 5) a1.y += v; else if (u == 6) a1.z += v; else a1.w += v; }\n"
"                else if (u < 12) { if (u == 8) a2.x += v; else if (u == 9) a2.y += v; else if (u == 10) a2.z += v; else a2.w += v; }\n"
"                else { if (u == 12) a3.x += v; else if (u == 13) a3.y += v; else if (u == 14) a3.z += v; else a3.w += v; }\n"
"            }\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    STORE16((__global float *)(arena + y_off), ldc, r, M, T, t0);\n"
"}\n"
"__kernel void q4k_gemm(__global const uchar *arena, ulong w_off, ulong x_off, ulong y_off,\n"
"                       int K, int M, int T, int lda, int ldc) {\n"
"    __local half4 lx[16][64];\n"
"    const int lid = get_local_id(0), row_in_grp = lid >> 5, lane = lid & 31;\n"
"    const int r = get_group_id(0) * 8 + row_in_grp;\n"
"    const int t0 = get_group_id(1) * 16;\n"
"    const __global float *x = (const __global float *)(arena + x_off) + (size_t)t0 * (size_t)lda;\n"
"    const int nb = K >> 8;\n"
"    const __global uchar *row = (arena + w_off) + (size_t)min(r, M - 1) * (size_t)nb * 144u;\n"
"    const int g = lane >> 3, l8 = lane & 7, klo = g * 16 + l8, khi = klo + 8;\n"
"    float4 a0 = (float4)(0.0f), a1 = (float4)(0.0f), a2 = (float4)(0.0f), a3 = (float4)(0.0f);\n"
"    for (int b = 0; b < nb; b++) {\n"
"        LOAD_LX_COALESCED(x, lda, K, T, t0, b);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        if (r < M) {\n"
"            const __global uchar *p = row + (size_t)b * 144u;\n"
"            uint4 h = ((const __global uint4 *)p)[0];\n"
"            float d = f16_to_f32((ushort)(h.x & 0xffffu));\n"
"            float dm = f16_to_f32((ushort)(h.x >> 16));\n"
"            uchar sc0, mn0, sc1, mn1;\n"
"            km_scale_min(2 * g, h, &sc0, &mn0);\n"
"            km_scale_min(2 * g + 1, h, &sc1, &mn1);\n"
"            half ds0 = (half)(d * (float)sc0), ms0 = (half)(-dm * (float)mn0);\n"
"            half ds1 = (half)(d * (float)sc1), ms1 = (half)(-dm * (float)mn1);\n"
"            uint qv = ((const __global uint *)(p + 16 + g * 32))[l8];\n"
"            half4 wlo = mad((half4)((half)(qv & 15u), (half)((qv >> 8) & 15u), (half)((qv >> 16) & 15u), (half)((qv >> 24) & 15u)), (half4)(ds0), (half4)(ms0));\n"
"            half4 whi = mad((half4)((half)((qv >> 4) & 15u), (half)((qv >> 12) & 15u), (half)((qv >> 20) & 15u), (half)((qv >> 28) & 15u)), (half4)(ds1), (half4)(ms1));\n"
"#define HD2(U) ({ half4 _p = mad(whi, lx[U][khi], wlo * lx[U][klo]); ((float)_p.x + (float)_p.y) + ((float)_p.z + (float)_p.w); })\n"
"            a0 += (float4)(HD2(0),  HD2(1),  HD2(2),  HD2(3));\n"
"            a1 += (float4)(HD2(4),  HD2(5),  HD2(6),  HD2(7));\n"
"            a2 += (float4)(HD2(8),  HD2(9),  HD2(10), HD2(11));\n"
"            a3 += (float4)(HD2(12), HD2(13), HD2(14), HD2(15));\n"
"#undef HD2\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    STORE16((__global float *)(arena + y_off), ldc, r, M, T, t0);\n"
"}\n"
"__kernel void q5k_gemm(__global const uchar *arena, ulong w_off, ulong x_off, ulong y_off,\n"
"                       int K, int M, int T, int lda, int ldc) {\n"
"    __local half4 lx[16][64];\n"
"    const int lid = get_local_id(0), row_in_grp = lid >> 5, lane = lid & 31;\n"
"    const int r = get_group_id(0) * 8 + row_in_grp;\n"
"    const int t0 = get_group_id(1) * 16;\n"
"    const __global float *x = (const __global float *)(arena + x_off) + (size_t)t0 * (size_t)lda;\n"
"    const int nb = K >> 8;\n"
"    const __global uchar *row = (arena + w_off) + (size_t)min(r, M - 1) * (size_t)nb * 176u;\n"
"    const int g = lane >> 3, l8 = lane & 7, klo = g * 16 + l8, khi = klo + 8;\n"
"    const uint u1 = 1u << (2 * g), u2 = 2u << (2 * g);\n"
"    float4 a0 = (float4)(0.0f), a1 = (float4)(0.0f), a2 = (float4)(0.0f), a3 = (float4)(0.0f);\n"
"    for (int b = 0; b < nb; b++) {\n"
"        LOAD_LX_COALESCED(x, lda, K, T, t0, b);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        if (r < M) {\n"
"            const __global uchar *p = row + (size_t)b * 176u;\n"
"            uint4 h = ((const __global uint4 *)p)[0];\n"
"            float d = f16_to_f32((ushort)(h.x & 0xffffu));\n"
"            float dm = f16_to_f32((ushort)(h.x >> 16));\n"
"            uchar sc0, mn0, sc1, mn1;\n"
"            km_scale_min(2 * g, h, &sc0, &mn0);\n"
"            km_scale_min(2 * g + 1, h, &sc1, &mn1);\n"
"            half ds0 = (half)(d * (float)sc0), ms0 = (half)(-dm * (float)mn0);\n"
"            half ds1 = (half)(d * (float)sc1), ms1 = (half)(-dm * (float)mn1);\n"
"            uint qv = ((const __global uint *)(p + 48 + g * 32))[l8];\n"
"            uint hv = ((const __global uint *)(p + 16))[l8];\n"
"            half4 wlo = mad((half4)(\n"
"                (half)((qv & 15u) + ((hv & u1) ? 16u : 0u)),\n"
"                (half)(((qv >> 8) & 15u) + (((hv >> 8) & u1) ? 16u : 0u)),\n"
"                (half)(((qv >> 16) & 15u) + (((hv >> 16) & u1) ? 16u : 0u)),\n"
"                (half)(((qv >> 24) & 15u) + (((hv >> 24) & u1) ? 16u : 0u))), (half4)(ds0), (half4)(ms0));\n"
"            half4 whi = mad((half4)(\n"
"                (half)(((qv >> 4) & 15u) + ((hv & u2) ? 16u : 0u)),\n"
"                (half)(((qv >> 12) & 15u) + (((hv >> 8) & u2) ? 16u : 0u)),\n"
"                (half)(((qv >> 20) & 15u) + (((hv >> 16) & u2) ? 16u : 0u)),\n"
"                (half)(((qv >> 28) & 15u) + (((hv >> 24) & u2) ? 16u : 0u))), (half4)(ds1), (half4)(ms1));\n"
"#define HD2(U) ({ half4 _p = mad(whi, lx[U][khi], wlo * lx[U][klo]); ((float)_p.x + (float)_p.y) + ((float)_p.z + (float)_p.w); })\n"
"            a0 += (float4)(HD2(0),  HD2(1),  HD2(2),  HD2(3));\n"
"            a1 += (float4)(HD2(4),  HD2(5),  HD2(6),  HD2(7));\n"
"            a2 += (float4)(HD2(8),  HD2(9),  HD2(10), HD2(11));\n"
"            a3 += (float4)(HD2(12), HD2(13), HD2(14), HD2(15));\n"
"#undef HD2\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    STORE16((__global float *)(arena + y_off), ldc, r, M, T, t0);\n"
"}\n"
"__kernel void q6k_gemm(__global const uchar *arena, ulong w_off, ulong x_off, ulong y_off,\n"
"                       int K, int M, int T, int lda, int ldc) {\n"
"    __local half4 lx[16][64];\n"
"    const int lid = get_local_id(0), row_in_grp = lid >> 5, lane = lid & 31;\n"
"    const int r = get_group_id(0) * 8 + row_in_grp;\n"
"    const int t0 = get_group_id(1) * 16;\n"
"    const __global float *x = (const __global float *)(arena + x_off) + (size_t)t0 * (size_t)lda;\n"
"    const int nb = K >> 8;\n"
"    const __global uchar *row = (arena + w_off) + (size_t)min(r, M - 1) * (size_t)nb * 210u;\n"
"    const int half128 = lane >> 4, q4 = (lane >> 2) & 3, l4 = lane & 3;\n"
"    const int k0 = half128 * 32 + q4 * 8 + l4, k1 = k0 + 4;\n"
"    float4 a0 = (float4)(0.0f), a1 = (float4)(0.0f), a2 = (float4)(0.0f), a3 = (float4)(0.0f);\n"
"    for (int b = 0; b < nb; b++) {\n"
"        LOAD_LX_COALESCED(x, lda, K, T, t0, b);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        if (r < M) {\n"
"            const __global uchar *p = row + (size_t)b * 210u;\n"
"            float d = f16_to_f32((ushort)((uint)p[208] | ((uint)p[209] << 8)));\n"
"            const __global char *sc = (const __global char *)(p + 192) + half128 * 8;\n"
"            const __global uchar *ql = p + half128 * 64 + ((q4 & 1) ? 32 : 0);\n"
"            const __global uchar *qh = p + 128 + half128 * 32;\n"
"            int ql_sh = (q4 >= 2) ? 4 : 0, qh_sh = q4 * 2;\n"
"            half s0 = (half)(d * (float)sc[q4 * 2]), s1 = (half)(d * (float)sc[q4 * 2 + 1]);\n"
"            int o0 = l4 * 4, o1 = 16 + l4 * 4;\n"
"            half4 wlo = (half4)(\n"
"                (half)((int)(((ql[o0+0] >> ql_sh) & 15u) | (((qh[o0+0] >> qh_sh) & 3u) << 4)) - 32),\n"
"                (half)((int)(((ql[o0+1] >> ql_sh) & 15u) | (((qh[o0+1] >> qh_sh) & 3u) << 4)) - 32),\n"
"                (half)((int)(((ql[o0+2] >> ql_sh) & 15u) | (((qh[o0+2] >> qh_sh) & 3u) << 4)) - 32),\n"
"                (half)((int)(((ql[o0+3] >> ql_sh) & 15u) | (((qh[o0+3] >> qh_sh) & 3u) << 4)) - 32)) * s0;\n"
"            half4 whi = (half4)(\n"
"                (half)((int)(((ql[o1+0] >> ql_sh) & 15u) | (((qh[o1+0] >> qh_sh) & 3u) << 4)) - 32),\n"
"                (half)((int)(((ql[o1+1] >> ql_sh) & 15u) | (((qh[o1+1] >> qh_sh) & 3u) << 4)) - 32),\n"
"                (half)((int)(((ql[o1+2] >> ql_sh) & 15u) | (((qh[o1+2] >> qh_sh) & 3u) << 4)) - 32),\n"
"                (half)((int)(((ql[o1+3] >> ql_sh) & 15u) | (((qh[o1+3] >> qh_sh) & 3u) << 4)) - 32)) * s1;\n"
"#define HD2(U) ({ half4 _p = mad(whi, lx[U][k1], wlo * lx[U][k0]); ((float)_p.x + (float)_p.y) + ((float)_p.z + (float)_p.w); })\n"
"            a0 += (float4)(HD2(0),  HD2(1),  HD2(2),  HD2(3));\n"
"            a1 += (float4)(HD2(4),  HD2(5),  HD2(6),  HD2(7));\n"
"            a2 += (float4)(HD2(8),  HD2(9),  HD2(10), HD2(11));\n"
"            a3 += (float4)(HD2(12), HD2(13), HD2(14), HD2(15));\n"
"#undef HD2\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    STORE16((__global float *)(arena + y_off), ldc, r, M, T, t0);\n"
"}\n"
"__kernel void q8_0_gemm(__global const uchar *arena, ulong w_off, ulong x_off, ulong y_off,\n"
"                        int K, int M, int T, int lda, int ldc) {\n"
"    __local half4 lx[16][64];\n"
"    const int lid = get_local_id(0), row_in_grp = lid >> 5, lane = lid & 31;\n"
"    const int r = get_group_id(0) * 8 + row_in_grp;\n"
"    const int t0 = get_group_id(1) * 16;\n"
"    const __global float *x = (const __global float *)(arena + x_off) + (size_t)t0 * (size_t)lda;\n"
"    const int nb32 = K >> 5, nsb = (K + 255) >> 8;\n"
"    const __global uchar *row = (arena + w_off) + (size_t)min(r, M - 1) * (size_t)nb32 * 34u;\n"
"    const int blk = lane >> 2, l4 = lane & 3, klo = blk * 8 + l4, khi = klo + 4;\n"
"    float4 a0 = (float4)(0.0f), a1 = (float4)(0.0f), a2 = (float4)(0.0f), a3 = (float4)(0.0f);\n"
"    for (int b = 0; b < nsb; b++) {\n"
"        LOAD_LX_COALESCED(x, lda, K, T, t0, b);\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        int b32 = b * 8 + blk;\n"
"        if (r < M && b32 < nb32) {\n"
"            const __global uchar *p = row + (size_t)b32 * 34u;\n"
"            half d = (half)f16_to_f32((ushort)((uint)p[0] | ((uint)p[1] << 8)));\n"
"            const __global char *qs = (const __global char *)(p + 2);\n"
"            half4 wlo = convert_half4(vload4(l4, qs)) * d;\n"
"            half4 whi = convert_half4(vload4(l4 + 4, qs)) * d;\n"
"#define HD2(U) ({ half4 _p = mad(whi, lx[U][khi], wlo * lx[U][klo]); ((float)_p.x + (float)_p.y) + ((float)_p.z + (float)_p.w); })\n"
"            a0 += (float4)(HD2(0),  HD2(1),  HD2(2),  HD2(3));\n"
"            a1 += (float4)(HD2(4),  HD2(5),  HD2(6),  HD2(7));\n"
"            a2 += (float4)(HD2(8),  HD2(9),  HD2(10), HD2(11));\n"
"            a3 += (float4)(HD2(12), HD2(13), HD2(14), HD2(15));\n"
"#undef HD2\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    STORE16((__global float *)(arena + y_off), ldc, r, M, T, t0);\n"
"}\n"
"/* ---- Tiled FlashAttention-2 prefill (dual k_tile+v_tile = 2 barriers/tile, FP16 block-V) ----\n"
" * D=64/128/256: 256 threads = 16 queries x 16 lanes (16x KV reuse, 1Q/thread = low regs!).\n"
" * D=512: 256 threads = 8 queries x 32 lanes, BK=4 (8 KiB total local mem = high CU occupancy!). */\n"
"#define DEF_ATTN_16L(NAME, DD, LOAD_K, ZERO_K, LOAD_V, ZERO_V, INIT_Q, DOT_FN, SCALE_FN, ZERO_BV, ACC_BV, FLUSH_BV, STORE_FN) \\\n"
"__kernel void NAME(__global const uchar *arena, \\\n"
"                   ulong q_off, ulong k_off, ulong v_off, ulong o_off, \\\n"
"                   ulong lo_off, ulong cnt_off, \\\n"
"                   int T, int H, int KV, int cap, float scale) { \\\n"
"    __local half k_tile[8 * (DD)]; \\\n"
"    __local half v_tile[8 * (DD)]; \\\n"
"    __local int lm[16], lh[16]; \\\n"
"    const int lid = get_local_id(0), qi = lid >> 4, lane = lid & 15; \\\n"
"    const int G = H / KV; \\\n"
"    const int kh = get_group_id(1); \\\n"
"    const int qg = get_group_id(0) * 16 + qi; \\\n"
"    const int valid = qg < T * G; \\\n"
"    const int t = valid ? (qg / G) : 0; \\\n"
"    const int h = kh * G + (valid ? (qg - t * G) : 0); \\\n"
"    const int lo_q  = valid ? ((const __global int *)(arena + lo_off))[t] : 0; \\\n"
"    const int cnt_q = valid ? ((const __global int *)(arena + cnt_off))[t] : 0; \\\n"
"    const int hi_q  = lo_q + cnt_q; \\\n"
"    if (lane == 0) { lm[qi] = valid ? lo_q : 0x7fffffff; lh[qi] = valid ? hi_q : 0; } \\\n"
"    barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"    int p_start = lm[0], p_end = lh[0]; \\\n"
"    for (int i = 1; i < 16; i++) { p_start = min(p_start, lm[i]); p_end = max(p_end, lh[i]); } \\\n"
"    const __global float *Q = (const __global float *)(arena + q_off) + ((size_t)t * (size_t)H + (size_t)h) * (size_t)(DD); \\\n"
"    const __global half  *K = (const __global half  *)(arena + k_off) + (size_t)kh * (size_t)cap * (size_t)(DD); \\\n"
"    const __global half  *V = (const __global half  *)(arena + v_off) + (size_t)kh * (size_t)cap * (size_t)(DD); \\\n"
"    __global float *O = (__global float *)(arena + o_off) + ((size_t)t * (size_t)H + (size_t)h) * (size_t)(DD); \\\n"
"    INIT_Q; \\\n"
"    float m_i = -1e30f, l_i = 0.0f; \\\n"
"    const int lr = lid >> 5, lc = lid & 31; \\\n"
"    for (int p0 = p_start; p0 < p_end; p0 += 8) { \\\n"
"        int pk = p0 + lr; \\\n"
"        if (pk < p_end) { \\\n"
"            int ck = pk < cap ? pk : (pk % cap); \\\n"
"            const __global half *sk = K + (size_t)ck * (size_t)(DD); \\\n"
"            const __global half *sv = V + (size_t)ck * (size_t)(DD); \\\n"
"            LOAD_K; LOAD_V; \\\n"
"        } else { \\\n"
"            ZERO_K; ZERO_V; \\\n"
"        } \\\n"
"        barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"        if (valid) { \\\n"
"            float s0 = -1e30f, s1 = -1e30f, s2 = -1e30f, s3 = -1e30f; \\\n"
"            float s4 = -1e30f, s5 = -1e30f, s6 = -1e30f, s7 = -1e30f; \\\n"
"            const __local half *row; float _d; \\\n"
"            row = k_tile + 0 * (DD); _d = reduce16(DOT_FN); if (p0 + 0 >= lo_q && p0 + 0 < hi_q) s0 = _d; \\\n"
"            row = k_tile + 1 * (DD); _d = reduce16(DOT_FN); if (p0 + 1 >= lo_q && p0 + 1 < hi_q) s1 = _d; \\\n"
"            row = k_tile + 2 * (DD); _d = reduce16(DOT_FN); if (p0 + 2 >= lo_q && p0 + 2 < hi_q) s2 = _d; \\\n"
"            row = k_tile + 3 * (DD); _d = reduce16(DOT_FN); if (p0 + 3 >= lo_q && p0 + 3 < hi_q) s3 = _d; \\\n"
"            row = k_tile + 4 * (DD); _d = reduce16(DOT_FN); if (p0 + 4 >= lo_q && p0 + 4 < hi_q) s4 = _d; \\\n"
"            row = k_tile + 5 * (DD); _d = reduce16(DOT_FN); if (p0 + 5 >= lo_q && p0 + 5 < hi_q) s5 = _d; \\\n"
"            row = k_tile + 6 * (DD); _d = reduce16(DOT_FN); if (p0 + 6 >= lo_q && p0 + 6 < hi_q) s6 = _d; \\\n"
"            row = k_tile + 7 * (DD); _d = reduce16(DOT_FN); if (p0 + 7 >= lo_q && p0 + 7 < hi_q) s7 = _d; \\\n"
"            float m_blk = fmax(fmax(fmax(s0, s1), fmax(s2, s3)), fmax(fmax(s4, s5), fmax(s6, s7))); \\\n"
"            if (m_blk > -1e29f) { \\\n"
"                float m_new = fmax(m_i, m_blk); \\\n"
"                float alpha = l_i > 0.0f ? native_exp(m_i - m_new) : 0.0f; \\\n"
"                SCALE_FN; \\\n"
"                s0 = (s0 > -1e29f) ? native_exp(s0 - m_new) : 0.0f; \\\n"
"                s1 = (s1 > -1e29f) ? native_exp(s1 - m_new) : 0.0f; \\\n"
"                s2 = (s2 > -1e29f) ? native_exp(s2 - m_new) : 0.0f; \\\n"
"                s3 = (s3 > -1e29f) ? native_exp(s3 - m_new) : 0.0f; \\\n"
"                s4 = (s4 > -1e29f) ? native_exp(s4 - m_new) : 0.0f; \\\n"
"                s5 = (s5 > -1e29f) ? native_exp(s5 - m_new) : 0.0f; \\\n"
"                s6 = (s6 > -1e29f) ? native_exp(s6 - m_new) : 0.0f; \\\n"
"                s7 = (s7 > -1e29f) ? native_exp(s7 - m_new) : 0.0f; \\\n"
"                l_i = mad(l_i, alpha, (s0 + s1 + s2 + s3) + (s4 + s5 + s6 + s7)); \\\n"
"                m_i = m_new; \\\n"
"                ZERO_BV; half wh; \\\n"
"                row = v_tile + 0 * (DD); wh = (half)s0; ACC_BV; \\\n"
"                row = v_tile + 1 * (DD); wh = (half)s1; ACC_BV; \\\n"
"                row = v_tile + 2 * (DD); wh = (half)s2; ACC_BV; \\\n"
"                row = v_tile + 3 * (DD); wh = (half)s3; ACC_BV; \\\n"
"                row = v_tile + 4 * (DD); wh = (half)s4; ACC_BV; \\\n"
"                row = v_tile + 5 * (DD); wh = (half)s5; ACC_BV; \\\n"
"                row = v_tile + 6 * (DD); wh = (half)s6; ACC_BV; \\\n"
"                row = v_tile + 7 * (DD); wh = (half)s7; ACC_BV; \\\n"
"                FLUSH_BV; \\\n"
"            } \\\n"
"        } \\\n"
"        barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"    } \\\n"
"    if (valid) { float inv_l = l_i > 0.0f ? (1.0f / l_i) : 0.0f; STORE_FN; } \\\n"
"}\n"
"inline float hdot4(half4 a, half4 b) {\n"
"    half4 p = a * b;\n"
"    return ((float)p.x + (float)p.y) + ((float)p.z + (float)p.w);\n"
"}\n"
"DEF_ATTN_16L(attn_f16_d64, 64,\n"
"    ((__local uint *)(k_tile + lr * 64))[lc] = ((const __global uint *)sk)[lc],\n"
"    ((__local uint *)(k_tile + lr * 64))[lc] = 0u,\n"
"    ((__local uint *)(v_tile + lr * 64))[lc] = ((const __global uint *)sv)[lc],\n"
"    ((__local uint *)(v_tile + lr * 64))[lc] = 0u,\n"
"    half4 q0 = valid ? convert_half4(vload4(lane, Q) * scale) : (half4)(0); float4 o0 = (float4)(0.0f),\n"
"    hdot4(q0, ((const __local half4 *)row)[lane]),\n"
"    o0 *= alpha,\n"
"    half4 bv0 = (half4)(0),\n"
"    bv0 = mad(((const __local half4 *)row)[lane], (half4)(wh), bv0),\n"
"    o0 += convert_float4(bv0),\n"
"    vstore4(o0 * inv_l, lane, O))\n"
"DEF_ATTN_16L(attn_f16_d128, 128,\n"
"    ((__local ulong *)(k_tile + lr * 128))[lc] = ((const __global ulong *)sk)[lc],\n"
"    ((__local ulong *)(k_tile + lr * 128))[lc] = 0ul,\n"
"    ((__local ulong *)(v_tile + lr * 128))[lc] = ((const __global ulong *)sv)[lc],\n"
"    ((__local ulong *)(v_tile + lr * 128))[lc] = 0ul,\n"
"    half4 q0 = valid ? convert_half4(vload4(lane, Q) * scale) : (half4)(0); half4 q1 = valid ? convert_half4(vload4(16 + lane, Q) * scale) : (half4)(0); float4 o0 = (float4)(0.0f); float4 o1 = (float4)(0.0f),\n"
"    ({ half4 _p = mad(q1, ((const __local half4 *)row)[16 + lane], q0 * ((const __local half4 *)row)[lane]); ((float)_p.x + (float)_p.y) + ((float)_p.z + (float)_p.w); }),\n"
"    { o0 *= alpha; o1 *= alpha; },\n"
"    half4 bv0 = (half4)(0); half4 bv1 = (half4)(0),\n"
"    { bv0 = mad(((const __local half4 *)row)[lane], (half4)(wh), bv0); bv1 = mad(((const __local half4 *)row)[16 + lane], (half4)(wh), bv1); },\n"
"    { o0 += convert_float4(bv0); o1 += convert_float4(bv1); },\n"
"    { vstore4(o0 * inv_l, lane, O); vstore4(o1 * inv_l, 16 + lane, O); })\n"
"DEF_ATTN_16L(attn_f16_d256, 256,\n"
"    ((__local uint4 *)(k_tile + lr * 256))[lc] = ((const __global uint4 *)sk)[lc],\n"
"    ((__local uint4 *)(k_tile + lr * 256))[lc] = (uint4)(0u),\n"
"    ((__local uint4 *)(v_tile + lr * 256))[lc] = ((const __global uint4 *)sv)[lc],\n"
"    ((__local uint4 *)(v_tile + lr * 256))[lc] = (uint4)(0u),\n"
"    half4 q0 = valid ? convert_half4(vload4(lane, Q) * scale) : (half4)(0); half4 q1 = valid ? convert_half4(vload4(16 + lane, Q) * scale) : (half4)(0); half4 q2 = valid ? convert_half4(vload4(32 + lane, Q) * scale) : (half4)(0); half4 q3 = valid ? convert_half4(vload4(48 + lane, Q) * scale) : (half4)(0); float4 o0 = (float4)(0.0f); float4 o1 = (float4)(0.0f); float4 o2 = (float4)(0.0f); float4 o3 = (float4)(0.0f),\n"
"    ({ half4 _p = mad(q3, ((const __local half4 *)row)[48 + lane], mad(q2, ((const __local half4 *)row)[32 + lane], mad(q1, ((const __local half4 *)row)[16 + lane], q0 * ((const __local half4 *)row)[lane]))); ((float)_p.x + (float)_p.y) + ((float)_p.z + (float)_p.w); }),\n"
"    { o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha; },\n"
"    half4 bv0 = (half4)(0); half4 bv1 = (half4)(0); half4 bv2 = (half4)(0); half4 bv3 = (half4)(0),\n"
"    { bv0 = mad(((const __local half4 *)row)[lane], (half4)(wh), bv0); bv1 = mad(((const __local half4 *)row)[16 + lane], (half4)(wh), bv1); bv2 = mad(((const __local half4 *)row)[32 + lane], (half4)(wh), bv2); bv3 = mad(((const __local half4 *)row)[48 + lane], (half4)(wh), bv3); },\n"
"    { o0 += convert_float4(bv0); o1 += convert_float4(bv1); o2 += convert_float4(bv2); o3 += convert_float4(bv3); },\n"
"    { vstore4(o0 * inv_l, lane, O); vstore4(o1 * inv_l, 16 + lane, O); vstore4(o2 * inv_l, 32 + lane, O); vstore4(o3 * inv_l, 48 + lane, O); })\n"
"__kernel void attn_f16_d512(__global const uchar *arena,\n"
"                            ulong q_off, ulong k_off, ulong v_off, ulong o_off,\n"
"                            ulong lo_off, ulong cnt_off,\n"
"                            int T, int H, int KV, int cap, float scale) {\n"
"    __local half k_tile[4 * 512];\n"
"    __local half v_tile[4 * 512];\n"
"    __local int lm[8], lh[8];\n"
"    const int lid = get_local_id(0), qi = lid >> 5, lane = lid & 31;\n"
"    const int G = H / KV, kh = get_group_id(1), qg = get_group_id(0) * 8 + qi;\n"
"    const int valid = qg < T * G, t = valid ? (qg / G) : 0, h = kh * G + (valid ? (qg - t * G) : 0);\n"
"    const int lo_q = valid ? ((const __global int *)(arena + lo_off))[t] : 0;\n"
"    const int hi_q = lo_q + (valid ? ((const __global int *)(arena + cnt_off))[t] : 0);\n"
"    if (lane == 0) { lm[qi] = valid ? lo_q : 0x7fffffff; lh[qi] = valid ? hi_q : 0; }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    int p_start = lm[0], p_end = lh[0];\n"
"    for (int i = 1; i < 8; i++) { p_start = min(p_start, lm[i]); p_end = max(p_end, lh[i]); }\n"
"    const __global float *Q = (const __global float *)(arena + q_off) + ((size_t)t * (size_t)H + (size_t)h) * 512u;\n"
"    const __global half  *K = (const __global half  *)(arena + k_off) + (size_t)kh * (size_t)cap * 512u;\n"
"    const __global half  *V = (const __global half  *)(arena + v_off) + (size_t)kh * (size_t)cap * 512u;\n"
"    __global float *O = (__global float *)(arena + o_off) + ((size_t)t * (size_t)H + (size_t)h) * 512u;\n"
"    half4 q0 = valid ? convert_half4(vload4(lane, Q) * scale) : (half4)(0);\n"
"    half4 q1 = valid ? convert_half4(vload4(32 + lane, Q) * scale) : (half4)(0);\n"
"    half4 q2 = valid ? convert_half4(vload4(64 + lane, Q) * scale) : (half4)(0);\n"
"    half4 q3 = valid ? convert_half4(vload4(96 + lane, Q) * scale) : (half4)(0);\n"
"    float4 o0 = (float4)(0.0f), o1 = (float4)(0.0f), o2 = (float4)(0.0f), o3 = (float4)(0.0f);\n"
"    float m_i = -1e30f, l_i = 0.0f;\n"
"    const int lr = lid >> 6, lc = lid & 63;\n"
"    for (int p0 = p_start; p0 < p_end; p0 += 4) {\n"
"        int pk = p0 + lr;\n"
"        if (pk < p_end) {\n"
"            int ck = pk < cap ? pk : (pk % cap);\n"
"            ((__local uint4 *)(k_tile + lr * 512))[lc] = ((const __global uint4 *)(K + (size_t)ck * 512u))[lc];\n"
"            ((__local uint4 *)(v_tile + lr * 512))[lc] = ((const __global uint4 *)(V + (size_t)ck * 512u))[lc];\n"
"        } else {\n"
"            ((__local uint4 *)(k_tile + lr * 512))[lc] = (uint4)(0u);\n"
"            ((__local uint4 *)(v_tile + lr * 512))[lc] = (uint4)(0u);\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        if (valid) {\n"
"#define D512(R) ({ const __local half4 *_r = (const __local half4 *)(R); half4 _p = mad(q3,_r[96+lane],mad(q2,_r[64+lane],mad(q1,_r[32+lane],q0*_r[lane]))); ((float)_p.x+(float)_p.y)+((float)_p.z+(float)_p.w); })\n"
"            float s0 = -1e30f, s1 = -1e30f, s2 = -1e30f, s3 = -1e30f, _d;\n"
"            _d = reduce32(D512(k_tile + 0 * 512)); if (p0 + 0 >= lo_q && p0 + 0 < hi_q) s0 = _d;\n"
"            _d = reduce32(D512(k_tile + 1 * 512)); if (p0 + 1 >= lo_q && p0 + 1 < hi_q) s1 = _d;\n"
"            _d = reduce32(D512(k_tile + 2 * 512)); if (p0 + 2 >= lo_q && p0 + 2 < hi_q) s2 = _d;\n"
"            _d = reduce32(D512(k_tile + 3 * 512)); if (p0 + 3 >= lo_q && p0 + 3 < hi_q) s3 = _d;\n"
"#undef D512\n"
"            float m_blk = fmax(fmax(s0, s1), fmax(s2, s3));\n"
"            if (m_blk > -1e29f) {\n"
"                float m_new = fmax(m_i, m_blk);\n"
"                float alpha = l_i > 0.0f ? native_exp(m_i - m_new) : 0.0f;\n"
"                o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;\n"
"                s0 = (s0 > -1e29f) ? native_exp(s0 - m_new) : 0.0f;\n"
"                s1 = (s1 > -1e29f) ? native_exp(s1 - m_new) : 0.0f;\n"
"                s2 = (s2 > -1e29f) ? native_exp(s2 - m_new) : 0.0f;\n"
"                s3 = (s3 > -1e29f) ? native_exp(s3 - m_new) : 0.0f;\n"
"                l_i = mad(l_i, alpha, (s0 + s1) + (s2 + s3));\n"
"                m_i = m_new;\n"
"                half4 bv0 = (half4)(0), bv1 = (half4)(0), bv2 = (half4)(0), bv3 = (half4)(0);\n"
"#define V512(R, W) do { const __local half4 *_r = (const __local half4 *)(R); half4 _w = (half4)((half)(W)); bv0 = mad(_r[lane], _w, bv0); bv1 = mad(_r[32+lane], _w, bv1); bv2 = mad(_r[64+lane], _w, bv2); bv3 = mad(_r[96+lane], _w, bv3); } while (0)\n"
"                V512(v_tile + 0 * 512, s0); V512(v_tile + 1 * 512, s1);\n"
"                V512(v_tile + 2 * 512, s2); V512(v_tile + 3 * 512, s3);\n"
"#undef V512\n"
"                o0 += convert_float4(bv0); o1 += convert_float4(bv1); o2 += convert_float4(bv2); o3 += convert_float4(bv3);\n"
"            }\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    if (valid) {\n"
"        float inv_l = l_i > 0.0f ? (1.0f / l_i) : 0.0f;\n"
"        vstore4(o0 * inv_l, lane, O);      vstore4(o1 * inv_l, 32 + lane, O);\n"
"        vstore4(o2 * inv_l, 64 + lane, O); vstore4(o3 * inv_l, 96 + lane, O);\n"
"    }\n"
"}\n"
"/* ---- Dory 2.0 Gated DeltaProduct (M=3, sv=32, sk=64) ----\n"
" * 256 threads/WG = 32 rows (j=0..31) x 8 lanes/row (2 float4s = 8 floats/lane).\n"
" * Entire state W[32][64] stays in GPU registers (w0, w1) for all T tokens! */\n"
"__kernel void dory_gdp_m3(__global uchar *arena,\n"
"                          ulong s_off, ulong kq_off, ulong v_off, ulong gb_off, ulong gr_off, ulong o_off,\n"
"                          int T, int hv, int hk, float scale) {\n"
"    __local float lk[8 * 256]; /* 8 tokens x 4 vecs (k0,k1,k2,q) x 64 floats = 8 KiB */\n"
"    __local float lv[8 * 96];  /* 8 tokens x 3 vecs (v0,v1,v2) x 32 floats = 3 KiB */\n"
"    __local float lg[8 * 4];   /* 8 tokens x (g, b0, b1, b2) = 128 B */\n"
"    __local float lgr[8 * 6];  /* 8 tokens x 6 precomputed Gram dots = 192 B */\n"
"    const int h = get_group_id(0);\n"
"    if (h >= hv) return;\n"
"    const int kh = h / (hv / hk);\n"
"    const int lid = get_local_id(0), row = lid >> 3, l8 = lid & 7;\n"
"    __global float *S = (__global float *)(arena + s_off) + (size_t)h * 2048u;\n"
"    const __global float *KQ = (const __global float *)(arena + kq_off);\n"
"    const __global float *V  = (const __global float *)(arena + v_off);\n"
"    const __global float *GB = (const __global float *)(arena + gb_off);\n"
"    const __global float *GR = (const __global float *)(arena + gr_off);\n"
"    __global float *O = (__global float *)(arena + o_off);\n"
"    float4 w0 = vload4(l8 * 2,     S + row * 64);\n"
"    float4 w1 = vload4(l8 * 2 + 1, S + row * 64);\n"
"    for (int t0 = 0; t0 < T; t0 += 8) {\n"
"        int nt = min(8, T - t0);\n"
"        for (int u = 0; u < nt; u++) {\n"
"            size_t kq_base = ((size_t)(t0 + u) * (size_t)hk + (size_t)kh) * 256u;\n"
"            lk[u * 256 + lid] = KQ[kq_base + lid];\n"
"        }\n"
"        for (int idx = lid; idx < nt * 96; idx += 256) {\n"
"            int u = idx / 96, c = idx - u * 96;\n"
"            lv[idx] = V[(((size_t)(t0 + u) * (size_t)hv + (size_t)h) * 96u) + (size_t)c];\n"
"        }\n"
"        if (lid < nt * 4) {\n"
"            int u = lid >> 2, c = lid & 3;\n"
"            lg[lid] = GB[(((size_t)(t0 + u) * (size_t)hv + (size_t)h) * 4u) + (size_t)c];\n"
"        }\n"
"        if (lid < nt * 6) {\n"
"            int u = lid / 6, c = lid - u * 6;\n"
"            lgr[lid] = GR[(((size_t)(t0 + u) * (size_t)hk + (size_t)kh) * 6u) + (size_t)c];\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"#define FD8(A0,A1,B0,B1) ({ float4 _p = mad((A1),(B1),(A0)*(B0)); reduce8((_p.x+_p.y)+(_p.z+_p.w)); })\n"
"        for (int u = 0; u < nt; u++) {\n"
"            const __local float *kb = lk + u * 256;\n"
"            float4 k0a = vload4(l8 * 2, kb),       k0b = vload4(l8 * 2 + 1, kb);\n"
"            float4 k1a = vload4(l8 * 2, kb + 64),  k1b = vload4(l8 * 2 + 1, kb + 64);\n"
"            float4 k2a = vload4(l8 * 2, kb + 128), k2b = vload4(l8 * 2 + 1, kb + 128);\n"
"            float4 qa  = vload4(l8 * 2, kb + 192), qb  = vload4(l8 * 2 + 1, kb + 192);\n"
"            float g  = lg[u * 4 + 0], b0 = lg[u * 4 + 1], b1 = lg[u * 4 + 2], b2 = lg[u * 4 + 3];\n"
"            float s0 = FD8(w0, w1, k0a, k0b) * g;\n"
"            float s1 = FD8(w0, w1, k1a, k1b) * g;\n"
"            float s2 = FD8(w0, w1, k2a, k2b) * g;\n"
"            float s3 = FD8(w0, w1, qa,  qb)  * g;\n"
"            const __local float *vb = lv + u * 96;\n"
"            const __local float *gr = lgr + u * 6;\n"
"            float d0 = (vb[row]      - s0) * b0;\n"
"            float d1 = (vb[32 + row] - (s1 + d0 * gr[0])) * b1;\n"
"            float d2 = (vb[64 + row] - (s2 + d0 * gr[1] + d1 * gr[2])) * b2;\n"
"            w0 = mad(k2a, (float4)(d2), mad(k1a, (float4)(d1), mad(k0a, (float4)(d0), w0 * g)));\n"
"            w1 = mad(k2b, (float4)(d2), mad(k1b, (float4)(d1), mad(k0b, (float4)(d0), w1 * g)));\n"
"            if (l8 == 0) {\n"
"                float ov = (s3 + d0 * gr[3] + d1 * gr[4] + d2 * gr[5]) * scale;\n"
"                O[(((size_t)(t0 + u) * (size_t)hv + (size_t)h) * 32u) + (size_t)row] = ov;\n"
"            }\n"
"        }\n"
"#undef FD8\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    vstore4(w0, l8 * 2,     S + row * 64);\n"
"    vstore4(w1, l8 * 2 + 1, S + row * 64);\n"
"}\n";

/* ---- zero-copy I/O-coherent dma_heap arena ---- */

static void arena_free(gpu_arena *a) {
    if (!a) return;
    if (a->buf && api.lib) api.ReleaseMemObject(a->buf);
    if (a->va) {
        if (a->coherent) munmap(a->va, a->sz);
        else free(a->va);
    }
    if (a->fd >= 0) close(a->fd);
    memset(a, 0, sizeof(*a));
    a->fd = -1;
}

static int arena_alloc(gpu_arena *a, size_t sz) {
    memset(a, 0, sizeof(*a));
    a->fd = -1;
    a->sz = sz;
    cl_int err = CL_SUCCESS;
    int hfd = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
    if (hfd >= 0) {
        struct gpu_dma_req req = { .len = sz, .fd_flags = O_RDWR | O_CLOEXEC };
        if (ioctl(hfd, GPU_DMA_ALLOC, &req) == 0) {
            void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_SHARED, (int)req.fd, 0);
            if (p != MAP_FAILED) {
                cl_ion_host_ptr_qcom ion = {
                    .allocation_type = CL_MEM_ION_HOST_PTR_QCOM,
                    .host_cache_policy = CL_MEM_HOST_IOCOHERENT_QCOM,
                    .ion_filedesc = (int)req.fd,
                    .ion_hostptr = p
                };
                cl_mem buf = api.CreateBuffer(dev.ctx,
                    CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR | CL_MEM_EXT_HOST_PTR_QCOM,
                    sz, &ion, &err);
                if (err == CL_SUCCESS && buf) {
                    close(hfd);
                    a->fd = (int)req.fd;
                    a->va = (uint8_t *)p;
                    a->buf = buf;
                    a->coherent = 1;
                    return 0;
                }
                munmap(p, sz);
            }
            close((int)req.fd);
        }
        close(hfd);
    }
    /* Fallback: host buffer + standard OpenCL device buffer */
    a->va = (uint8_t *)malloc(sz);
    if (!a->va) return -1;
    a->buf = api.CreateBuffer(dev.ctx, CL_MEM_READ_WRITE, sz, NULL, &err);
    if (err != CL_SUCCESS || !a->buf) { free(a->va); a->va = NULL; return -1; }
    a->coherent = 0;
    return 0;
}

/* ---- device lifecycle ---- */

static void dev_release(void) {
    arena_free(&dev.io);
    if (dev.k_q4_0) api.ReleaseKernel(dev.k_q4_0);
    if (dev.k_q4) api.ReleaseKernel(dev.k_q4);
    if (dev.k_q5) api.ReleaseKernel(dev.k_q5);
    if (dev.k_q6) api.ReleaseKernel(dev.k_q6);
    if (dev.k_q8) api.ReleaseKernel(dev.k_q8);
    if (dev.k_f32) api.ReleaseKernel(dev.k_f32);
    if (dev.k_bf16) api.ReleaseKernel(dev.k_bf16);
    if (dev.k_iq1s) api.ReleaseKernel(dev.k_iq1s);
    if (dev.k_iq1m) api.ReleaseKernel(dev.k_iq1m);
    if (dev.k_q4_0_m) api.ReleaseKernel(dev.k_q4_0_m);
    if (dev.k_q4_m) api.ReleaseKernel(dev.k_q4_m);
    if (dev.k_q5_m) api.ReleaseKernel(dev.k_q5_m);
    if (dev.k_q6_m) api.ReleaseKernel(dev.k_q6_m);
    if (dev.k_q8_m) api.ReleaseKernel(dev.k_q8_m);
    if (dev.k_attn64) api.ReleaseKernel(dev.k_attn64);
    if (dev.k_attn128) api.ReleaseKernel(dev.k_attn128);
    if (dev.k_attn256) api.ReleaseKernel(dev.k_attn256);
    if (dev.k_attn512) api.ReleaseKernel(dev.k_attn512);
    if (dev.k_gdp) api.ReleaseKernel(dev.k_gdp);
    if (dev.gridbuf) api.ReleaseMemObject(dev.gridbuf);
    if (dev.program) api.ReleaseProgram(dev.program);
    if (dev.queue) api.ReleaseCommandQueue(dev.queue);
    if (dev.ctx) api.ReleaseContext(dev.ctx);
    memset(&dev, 0, sizeof dev);
    dev.io.fd = -1;
}

void gpu_stats_print(void) {
    if (dev.mm_calls)
        fprintf(stderr, "gpu mm: %ld calls (%ld batches), %.2f s (stage %.2f s)\n",
                dev.mm_calls, dev.mm_batches, dev.mm_s, dev.mm_stage_s);
    if (dev.attn_calls)
        fprintf(stderr, "gpu attn: %ld calls, %.2f s (copy %.2f s)\n",
                dev.attn_calls, dev.attn_s, dev.attn_copy_s);
    if (dev.gdp_calls)
        fprintf(stderr, "gpu gdp: %ld calls, %.2f s (copy %.2f s)\n",
                dev.gdp_calls, dev.gdp_s, dev.gdp_copy_s);
}

static int dev_init(void) {
    if (dev.state == 1) return 0;
    if (dev.state == -1) return -1;
    dev.state = -1;
    dev.io.fd = -1;
    if (cl_load() != 0) return -1;

    cl_platform_id platform = NULL;
    cl_uint nplat = 0;
    if (api.GetPlatformIDs(1, &platform, &nplat) != CL_SUCCESS || nplat < 1) {
        fprintf(stderr, "gpu: no OpenCL platform\n");
        return -1;
    }
    cl_device_id device = NULL;
    cl_uint ndev = 0;
    if (api.GetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, &ndev) != CL_SUCCESS || ndev < 1) {
        if (api.GetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 1, &device, &ndev) != CL_SUCCESS || ndev < 1) {
            fprintf(stderr, "gpu: no OpenCL device\n");
            return -1;
        }
    }
    char name[256] = {0};
    cl_ulong gmem = 0;
    cl_uint cus = 0;
    api.GetDeviceInfo(device, CL_DEVICE_NAME, sizeof(name), name, NULL);
    api.GetDeviceInfo(device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gmem), &gmem, NULL);
    api.GetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cus), &cus, NULL);
    dev.gmem = gmem;

    int ph = CL_PERF_HINT_HIGH_QCOM;
    const char *pe = getenv("FOLD8_GPU_PERF");
    if (pe && !strcmp(pe, "normal")) ph = CL_PERF_HINT_NORMAL_QCOM;
    else if (pe && !strcmp(pe, "low")) ph = CL_PERF_HINT_LOW_QCOM;
    dev.perf_hint = ph;

    cl_int err = CL_SUCCESS;
    cl_context_properties props[3] = { CL_CONTEXT_PERF_HINT_QCOM, (cl_context_properties)ph, 0 };
    dev.ctx = api.CreateContext(props, 1, &device, NULL, NULL, &err);
    if (!dev.ctx || err != CL_SUCCESS)
        dev.ctx = api.CreateContext(NULL, 1, &device, NULL, NULL, &err);
    if (!dev.ctx) { fprintf(stderr, "gpu: clCreateContext failed (%d)\n", err); goto fail; }
    dev.queue = api.CreateCommandQueue(dev.ctx, device, 0, &err);
    if (err != CL_SUCCESS || !dev.queue) { fprintf(stderr, "gpu: clCreateCommandQueue failed: %d\n", err); goto fail; }

    dev.gridbuf = api.CreateBuffer(dev.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                   sizeof(iq1s_grid_bytes), (void *)iq1s_grid_bytes, &err);
    if (err != CL_SUCCESS || !dev.gridbuf) { fprintf(stderr, "gpu: IQ1 grid buffer failed: %d\n", err); goto fail; }

    const char *srcs[2] = { kernel_src_p1, kernel_src_p2 };
    dev.program = api.CreateProgramWithSource(dev.ctx, 2, srcs, NULL, &err);
    if (err != CL_SUCCESS || !dev.program) { fprintf(stderr, "gpu: clCreateProgramWithSource failed: %d\n", err); goto fail; }
    err = api.BuildProgram(dev.program, 1, &device, "-cl-std=CL3.0 -cl-mad-enable -cl-fast-relaxed-math", NULL, NULL);
    if (err != CL_SUCCESS)
        err = api.BuildProgram(dev.program, 1, &device, "-cl-std=CL3.0", NULL, NULL);
    if (err != CL_SUCCESS) {
        char log[8192] = {0};
        api.GetProgramBuildInfo(dev.program, device, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, NULL);
        fprintf(stderr, "gpu: clBuildProgram failed: %d\n%s\n", err, log);
        goto fail;
    }

#define MK_K(field, kname) \
    do { dev.field = api.CreateKernel(dev.program, kname, &err); \
         if (err != CL_SUCCESS || !dev.field) { fprintf(stderr, "gpu: clCreateKernel(%s) failed: %d\n", kname, err); goto fail; } \
    } while (0)
    MK_K(k_q4_0, "q4_0_gemv");
    MK_K(k_q4,   "q4k_gemv");
    MK_K(k_q5,   "q5k_gemv");
    MK_K(k_q6,   "q6k_gemv");
    MK_K(k_q8,   "q8_0_gemv");
    MK_K(k_f32,  "f32_gemv");
    MK_K(k_bf16, "bf16_gemv");
    MK_K(k_iq1s, "iq1s_gemv");
    MK_K(k_iq1m, "iq1m_gemv");
    MK_K(k_q4_0_m, "q4_0_gemm");
    MK_K(k_q4_m,   "q4k_gemm");
    MK_K(k_q5_m,   "q5k_gemm");
    MK_K(k_q6_m,   "q6k_gemm");
    MK_K(k_q8_m,   "q8_0_gemm");
    MK_K(k_attn64,  "attn_f16_d64");
    MK_K(k_attn128, "attn_f16_d128");
    MK_K(k_attn256, "attn_f16_d256");
    MK_K(k_attn512, "attn_f16_d512");
    MK_K(k_gdp,     "dory_gdp_m3");
#undef MK_K

    /* Allocate 64 MiB zero-copy I/O-coherent dma_heap arena for GEMM + FlashAttention. */
    if (arena_alloc(&dev.io, 64u << 20) != 0)
        (void)arena_alloc(&dev.io, 32u << 20);

    fprintf(stderr, "gpu: %s (%u CUs, %.0f MiB) | OpenCL 3.0 subgroup+fp16 perf=%s io=%s (%zu MiB)\n",
            name[0] ? name : "Adreno", cus, (double)gmem / 1048576.0,
            ph == CL_PERF_HINT_LOW_QCOM ? "low" : ph == CL_PERF_HINT_NORMAL_QCOM ? "normal" : "high",
            dev.io.coherent ? "iocoherent-dmabuf" : "cl-copy", dev.io.sz >> 20);
    atexit(gpu_stats_print);
    dev.state = 1;
    return 0;
fail:
    dev_release();
    dev.state = -1;
    return -1;
}

int gpu_init(void) { return dev_init() == 0; }
int gpu_ready(void) { return dev.state == 1; }

/* ---- persistent tensor GEMV API (Qwen4) ---- */

int gpu_tensor_supported(uint32_t type) {
    return type == Q4_T_Q4_0 || type == Q4_T_Q4_K || type == Q4_T_Q5_K ||
           type == Q4_T_Q6_K || type == Q4_T_Q8_0 || type == Q4_T_F32 ||
           type == Q4_T_BF16;
}

static int expert_type_supported(uint32_t type) {
    return gpu_tensor_supported(type) || type == Q4_T_IQ1_S || type == Q4_T_IQ1_M;
}

static uint64_t block_elems(uint32_t type) {
    return (type == Q4_T_Q4_0 || type == Q4_T_Q8_0) ? 32u :
           (type == Q4_T_F32 || type == Q4_T_BF16) ? 1u : 256u;
}

static size_t block_bytes(uint32_t type) {
    switch (type) {
    case Q4_T_Q4_0:  return 18u;
    case Q4_T_Q4_K:  return 144u;
    case Q4_T_Q5_K:  return 176u;
    case Q4_T_Q6_K:  return 210u;
    case Q4_T_Q8_0:  return 34u;
    case Q4_T_IQ1_S: return 50u;
    case Q4_T_IQ1_M: return 56u;
    case Q4_T_F32:   return 4u;
    case Q4_T_BF16:  return 2u;
    default:         return 0u;
    }
}

static gpu_tensor *tensor_create(const void *w, uint32_t type, uint64_t n_in, uint64_t n_out) {
    if (!w || !n_in || !n_out || !block_bytes(type) || (n_in % block_elems(type)) != 0) {
        fprintf(stderr, "gpu: unsupported tensor %s shape %llux%llu\n",
                q4_type_name(type), (unsigned long long)n_in, (unsigned long long)n_out);
        return NULL;
    }
    if (dev_init() != 0) return NULL;
    size_t wbytes = (size_t)(n_in / block_elems(type)) * block_bytes(type) * (size_t)n_out;
    size_t ybytes = (size_t)n_out * sizeof(float);

    gpu_tensor *g = (gpu_tensor *)calloc(1, sizeof(*g));
    if (!g) return NULL;
    g->n_in = n_in; g->n_out = n_out; g->type = type;

    cl_int err = CL_SUCCESS;
    g->wbuf = api.CreateBuffer(dev.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, wbytes, (void *)w, &err);
    if (err != CL_SUCCESS || !g->wbuf) {
        fprintf(stderr, "gpu: %s weight buffer (%zu MiB) failed: %d\n", q4_type_name(type), wbytes >> 20, err);
        free(g);
        return NULL;
    }
    g->xbuf = api.CreateBuffer(dev.ctx, CL_MEM_READ_ONLY, (size_t)n_in * sizeof(float), NULL, &err);
    if (err != CL_SUCCESS || !g->xbuf) { api.ReleaseMemObject(g->wbuf); free(g); return NULL; }
    g->ybuf = api.CreateBuffer(dev.ctx, CL_MEM_WRITE_ONLY, ybytes, NULL, &err);
    if (err != CL_SUCCESS || !g->ybuf) { api.ReleaseMemObject(g->wbuf); api.ReleaseMemObject(g->xbuf); free(g); return NULL; }
    dev.refs++;
    return g;
}

gpu_tensor *gpu_tensor_create(const void *w, uint32_t type, uint64_t n_in, uint64_t n_out) {
    if (!gpu_tensor_supported(type)) {
        fprintf(stderr, "gpu: unsupported tensor %s shape %llux%llu\n",
                q4_type_name(type), (unsigned long long)n_in, (unsigned long long)n_out);
        return NULL;
    }
    return tensor_create(w, type, n_in, n_out);
}

static void mark_failed(gpu_tensor *g) {
    if (!g->failed) {
        if (gpu_strict())
            fprintf(stderr, "gpu-strict: %s matvec dispatch failed; refusing CPU fallback\n", q4_type_name(g->type));
        else
            fprintf(stderr, "gpu: %s matvec failed, keeping this tensor on the CPU path\n", q4_type_name(g->type));
    }
    g->failed = 1;
}

int gpu_tensor_matvec(gpu_tensor *g, const float *x, float *y) {
    if (!g || g->failed || !x || !y) return -1;
    cl_kernel k;
    switch (g->type) {
    case Q4_T_Q4_0:  k = dev.k_q4_0; break;
    case Q4_T_Q4_K:  k = dev.k_q4;   break;
    case Q4_T_Q5_K:  k = dev.k_q5;   break;
    case Q4_T_Q6_K:  k = dev.k_q6;   break;
    case Q4_T_Q8_0:  k = dev.k_q8;   break;
    case Q4_T_IQ1_S: k = dev.k_iq1s; break;
    case Q4_T_IQ1_M: k = dev.k_iq1m; break;
    case Q4_T_F32:   k = dev.k_f32;  break;
    case Q4_T_BF16:  k = dev.k_bf16; break;
    default:         mark_failed(g); return -1;
    }
    int n_in_i = (int)g->n_in, n_out_i = (int)g->n_out;
    if (api.SetKernelArg(k, 0, sizeof(cl_mem), &g->wbuf) != CL_SUCCESS ||
        api.SetKernelArg(k, 1, sizeof(cl_mem), &g->xbuf) != CL_SUCCESS ||
        api.SetKernelArg(k, 2, sizeof(cl_mem), &g->ybuf) != CL_SUCCESS ||
        api.SetKernelArg(k, 3, sizeof(int), &n_in_i) != CL_SUCCESS ||
        api.SetKernelArg(k, 4, sizeof(int), &n_out_i) != CL_SUCCESS) {
        mark_failed(g); return -1;
    }
    if ((g->type == Q4_T_IQ1_S || g->type == Q4_T_IQ1_M) &&
        api.SetKernelArg(k, 5, sizeof(cl_mem), &dev.gridbuf) != CL_SUCCESS) {
        mark_failed(g); return -1;
    }
    size_t xbytes = (size_t)g->n_in * sizeof(float);
    size_t ybytes = (size_t)g->n_out * sizeof(float);
    if (api.EnqueueWriteBuffer(dev.queue, g->xbuf, 0, 0, xbytes, x, 0, NULL, NULL) != CL_SUCCESS) {
        mark_failed(g); return -1;
    }
    const size_t local = 256;
    size_t global = (size_t)((g->n_out + local / 32 - 1) / (local / 32)) * local;
    if (api.EnqueueNDRangeKernel(dev.queue, k, 1, NULL, &global, &local, 0, NULL, NULL) != CL_SUCCESS) {
        mark_failed(g); return -1;
    }
    if (api.EnqueueReadBuffer(dev.queue, g->ybuf, 1, 0, ybytes, y, 0, NULL, NULL) != CL_SUCCESS) {
        mark_failed(g); return -1;
    }
    return 0;
}

void gpu_tensor_free(gpu_tensor *g) {
    if (!g) return;
    if (api.lib) {
        if (g->wbuf) api.ReleaseMemObject(g->wbuf);
        if (g->xbuf) api.ReleaseMemObject(g->xbuf);
        if (g->ybuf) api.ReleaseMemObject(g->ybuf);
    }
    free(g);
    if (dev.refs > 0 && --dev.refs == 0 && !dev.io.buf) dev_release();
}

gpu_head *gpu_head_create(const void *w, uint64_t n_in, uint64_t n_out) {
    return gpu_tensor_create(w, Q4_T_Q4_K, n_in, n_out);
}
int gpu_head_matvec(gpu_head *g, const float *x, float *y) { return gpu_tensor_matvec(g, x, y); }
void gpu_head_free(gpu_head *g) { gpu_tensor_free(g); }

/* ---- Batched dense GEMM (zero-copy coherent dma_heap + mmap GGUF) ---- */

typedef struct { uint64_t dev, ino; const uint8_t *base; size_t sz; } gpu_fmap;
static gpu_fmap g_gfmaps[4];

static const gpu_fmap *gpu_fmap_get(int fd) {
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) return NULL;
    uint64_t d = (uint64_t)st.st_dev, ino = (uint64_t)st.st_ino;
    size_t sz = (size_t)st.st_size;
    for (int i = 0; i < 4; i++)
        if (g_gfmaps[i].base && g_gfmaps[i].dev == d && g_gfmaps[i].ino == ino && g_gfmaps[i].sz == sz)
            return &g_gfmaps[i];
    int slot = -1;
    for (int i = 0; i < 4; i++) if (!g_gfmaps[i].base) { slot = i; break; }
    if (slot < 0) {
        munmap((void *)g_gfmaps[0].base, g_gfmaps[0].sz);
        memmove(&g_gfmaps[0], &g_gfmaps[1], 3 * sizeof(g_gfmaps[0]));
        slot = 3;
    }
    void *p = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) return NULL;
    g_gfmaps[slot] = (gpu_fmap){ d, ino, (const uint8_t *)p, sz };
    return &g_gfmaps[slot];
}

static cl_kernel gemm_kernel_for(uint32_t type) {
    switch (type) {
    case Q4_T_Q4_0: return dev.k_q4_0_m;
    case Q4_T_Q4_K: return dev.k_q4_m;
    case Q4_T_Q5_K: return dev.k_q5_m;
    case Q4_T_Q6_K: return dev.k_q6_m;
    case Q4_T_Q8_0: return dev.k_q8_m;
    default: return NULL;
    }
}

static inline size_t align256(size_t v) { return (v + 255u) & ~(size_t)255u; }

int gpu_mm_run_batch(const gpu_mm_item *items, int n_items) {
    if (!items || n_items < 1) return 0;
    if (dev_init() != 0 || !dev.io.buf || !dev.io.va) return 0;
    double t0 = now_s();

    /* Process items in arena-sized waves; pack multiple matrices sharing X into one GPU submit. */
    int idx = 0;
    while (idx < n_items) {
        size_t pos = 0;
        typedef struct {
            int ii, m0, dm;
            cl_uint w_off, x_off, y_off;
            size_t y_bytes;
        } sub_t;
        sub_t subs[64];
        int ns = 0;
        const float *shared_A = NULL;
        int shared_K = 0, shared_T = 0, shared_lda = 0;
        size_t shared_xoff = 0;

        double ts0 = now_s();
        while (idx < n_items && ns < 64) {
            const gpu_mm_item *it = &items[idx];
            cl_kernel k = gemm_kernel_for(it->type);
            if (!k || it->K < 32 || (it->K % (int)block_elems(it->type)) != 0 || it->M < 1 || it->T < 1 ||
                !it->A || !it->C || (!it->raw_w && (it->fd < 0 || it->file_off < 0)))
                return 0;
            const size_t rb = q4_row_bytes(it->type, (uint64_t)it->K);
            const size_t x_need = (size_t)it->T * (size_t)it->K * sizeof(float);
            const int reuse_x = (shared_A == it->A && shared_K == it->K &&
                                 shared_T == it->T && shared_lda == it->lda);
            size_t x_off = reuse_x ? shared_xoff : pos;
            size_t after_x = reuse_x ? pos : align256(pos + x_need);
            if (after_x + rb + (size_t)it->T * sizeof(float) + 512u > dev.io.sz) {
                if (ns > 0) break; /* flush current wave first */
                return 0;          /* single row + X doesn't fit in arena */
            }
            /* Determine how many rows fit in remaining arena. */
            const size_t per_row = rb + (size_t)it->T * sizeof(float);
            size_t avail = dev.io.sz - after_x - 512u;
            int dm = (int)(avail / per_row);
            if (dm > it->M) dm = it->M;
            if (dm < 1) { if (ns > 0) break; return 0; }
            /* If the whole matrix fits, pack it; if larger than arena, stripe M in separate waves. */
            const int whole = (dm == it->M);
            if (!whole && ns > 0) break;

            if (!reuse_x) {
                float *xdst = (float *)(dev.io.va + x_off);
                if (it->lda == it->K) {
                    memcpy(xdst, it->A, x_need);
                } else {
                    for (int t = 0; t < it->T; t++)
                        memcpy(xdst + (size_t)t * (size_t)it->K,
                               it->A + (size_t)t * (size_t)it->lda,
                               (size_t)it->K * sizeof(float));
                }
                shared_A = it->A; shared_K = it->K; shared_T = it->T; shared_lda = it->lda;
                shared_xoff = x_off;
                pos = after_x;
            }

            const gpu_fmap *fm = it->raw_w ? NULL : gpu_fmap_get(it->fd);
            int m0 = 0;
            do {
                int take = it->M - m0 < dm ? it->M - m0 : dm;
                if (m0 > 0) {
                    /* Flush previous stripe before starting next stripe of an oversized matrix. */
                    break;
                }
                size_t w_bytes = (size_t)take * rb;
                size_t y_bytes = (size_t)it->T * (size_t)take * sizeof(float);
                size_t w_off = pos;
                size_t y_off = align256(w_off + w_bytes);
                if (y_off + y_bytes > dev.io.sz) break;
                if (it->raw_w) {
                    memcpy(dev.io.va + w_off, it->raw_w + (size_t)m0 * rb, w_bytes);
                } else if (fm && (size_t)it->file_off + (size_t)(m0 + take) * rb <= fm->sz) {
                    memcpy(dev.io.va + w_off, fm->base + (size_t)it->file_off + (size_t)m0 * rb, w_bytes);
                } else {
                    size_t done = 0;
                    off_t fo = (off_t)it->file_off + (off_t)((size_t)m0 * rb);
                    while (done < w_bytes) {
                        ssize_t r = pread(it->fd, dev.io.va + w_off + done, w_bytes - done, fo + (off_t)done);
                        if (r <= 0) return 0;
                        done += (size_t)r;
                    }
                }
                subs[ns++] = (sub_t){ idx, m0, take, (cl_uint)w_off, (cl_uint)x_off, (cl_uint)y_off, y_bytes };
                pos = align256(y_off + y_bytes);
                m0 += take;
            } while (0);
            if (whole) idx++;
            else {
                /* Oversized single matrix: handle full M-striping directly and advance idx. */
                /* Dispatch stripe 0 now, then loop remaining stripes. */
                for (int cur_m0 = subs[0].dm; ; ) {
                    /* Dispatch current subs[0] */
                    if (!dev.io.coherent) {
                        if (api.EnqueueWriteBuffer(dev.queue, dev.io.buf, 0, 0, pos, dev.io.va, 0, NULL, NULL) != CL_SUCCESS) return 0;
                    }
                    cl_ulong wo = subs[0].w_off, xo = subs[0].x_off, yo = subs[0].y_off;
                    int K_i = it->K, M_i = subs[0].dm, T_i = it->T, lda_i = it->K, ldc_i = subs[0].dm;
                    if (api.SetKernelArg(k, 0, sizeof(cl_mem), &dev.io.buf) != CL_SUCCESS ||
                        api.SetKernelArg(k, 1, sizeof(cl_ulong), &wo) != CL_SUCCESS ||
                        api.SetKernelArg(k, 2, sizeof(cl_ulong), &xo) != CL_SUCCESS ||
                        api.SetKernelArg(k, 3, sizeof(cl_ulong), &yo) != CL_SUCCESS ||
                        api.SetKernelArg(k, 4, sizeof(int), &K_i) != CL_SUCCESS ||
                        api.SetKernelArg(k, 5, sizeof(int), &M_i) != CL_SUCCESS ||
                        api.SetKernelArg(k, 6, sizeof(int), &T_i) != CL_SUCCESS ||
                        api.SetKernelArg(k, 7, sizeof(int), &lda_i) != CL_SUCCESS ||
                        api.SetKernelArg(k, 8, sizeof(int), &ldc_i) != CL_SUCCESS) return 0;
                    size_t local[2] = { 256, 1 };
                    size_t global[2] = { (size_t)((M_i + 7) / 8) * 256u, (size_t)((T_i + 15) / 16) };
                    if (api.EnqueueNDRangeKernel(dev.queue, k, 2, NULL, global, local, 0, NULL, NULL) != CL_SUCCESS) return 0;
                    if (!dev.io.coherent) {
                        if (api.EnqueueReadBuffer(dev.queue, dev.io.buf, 1, subs[0].y_off, subs[0].y_bytes, dev.io.va + subs[0].y_off, 0, NULL, NULL) != CL_SUCCESS) return 0;
                    } else {
                        if (api.Finish(dev.queue) != CL_SUCCESS) return 0;
                    }
                    const float *ysrc = (const float *)(dev.io.va + subs[0].y_off);
                    for (int t = 0; t < it->T; t++)
                        memcpy(it->C + (size_t)t * (size_t)it->ldc + subs[0].m0,
                               ysrc + (size_t)t * (size_t)subs[0].dm,
                               (size_t)subs[0].dm * sizeof(float));
                    if (cur_m0 >= it->M) break;
                    int take = it->M - cur_m0 < dm ? it->M - cur_m0 : dm;
                    size_t w_bytes = (size_t)take * rb;
                    size_t y_bytes = (size_t)it->T * (size_t)take * sizeof(float);
                    size_t w_off = after_x;
                    size_t y_off = align256(w_off + w_bytes);
                    if (it->raw_w) memcpy(dev.io.va + w_off, it->raw_w + (size_t)cur_m0 * rb, w_bytes);
                    else if (fm && (size_t)it->file_off + (size_t)(cur_m0 + take) * rb <= fm->sz)
                        memcpy(dev.io.va + w_off, fm->base + (size_t)it->file_off + (size_t)cur_m0 * rb, w_bytes);
                    else {
                        size_t done = 0;
                        off_t fo = (off_t)it->file_off + (off_t)((size_t)cur_m0 * rb);
                        while (done < w_bytes) {
                            ssize_t r = pread(it->fd, dev.io.va + w_off + done, w_bytes - done, fo + (off_t)done);
                            if (r <= 0) return 0;
                            done += (size_t)r;
                        }
                    }
                    subs[0] = (sub_t){ idx, cur_m0, take, (cl_uint)w_off, (cl_uint)x_off, (cl_uint)y_off, y_bytes };
                    pos = align256(y_off + y_bytes);
                    cur_m0 += take;
                }
                dev.mm_calls++; dev.mm_batches++;
                ns = 0;
                idx++;
                break;
            }
        }
        dev.mm_stage_s += now_s() - ts0;
        if (ns == 0) continue;

        if (!dev.io.coherent) {
            if (api.EnqueueWriteBuffer(dev.queue, dev.io.buf, 0, 0, pos, dev.io.va, 0, NULL, NULL) != CL_SUCCESS) return 0;
        }
        for (int s = 0; s < ns; s++) {
            const gpu_mm_item *it = &items[subs[s].ii];
            cl_kernel k = gemm_kernel_for(it->type);
            cl_ulong wo = subs[s].w_off, xo = subs[s].x_off, yo = subs[s].y_off;
            int K_i = it->K, M_i = subs[s].dm, T_i = it->T, lda_i = it->K, ldc_i = subs[s].dm;
            if (api.SetKernelArg(k, 0, sizeof(cl_mem), &dev.io.buf) != CL_SUCCESS ||
                api.SetKernelArg(k, 1, sizeof(cl_ulong), &wo) != CL_SUCCESS ||
                api.SetKernelArg(k, 2, sizeof(cl_ulong), &xo) != CL_SUCCESS ||
                api.SetKernelArg(k, 3, sizeof(cl_ulong), &yo) != CL_SUCCESS ||
                api.SetKernelArg(k, 4, sizeof(int), &K_i) != CL_SUCCESS ||
                api.SetKernelArg(k, 5, sizeof(int), &M_i) != CL_SUCCESS ||
                api.SetKernelArg(k, 6, sizeof(int), &T_i) != CL_SUCCESS ||
                api.SetKernelArg(k, 7, sizeof(int), &lda_i) != CL_SUCCESS ||
                api.SetKernelArg(k, 8, sizeof(int), &ldc_i) != CL_SUCCESS) return 0;
            size_t local[2] = { 256, 1 };
            size_t global[2] = { (size_t)((M_i + 7) / 8) * 256u, (size_t)((T_i + 15) / 16) };
            if (api.EnqueueNDRangeKernel(dev.queue, k, 2, NULL, global, local, 0, NULL, NULL) != CL_SUCCESS) return 0;
        }
        if (!dev.io.coherent) {
            for (int s = 0; s < ns; s++)
                if (api.EnqueueReadBuffer(dev.queue, dev.io.buf, s == ns - 1 ? 1 : 0, subs[s].y_off, subs[s].y_bytes,
                                          dev.io.va + subs[s].y_off, 0, NULL, NULL) != CL_SUCCESS) return 0;
        } else {
            if (api.Finish(dev.queue) != CL_SUCCESS) return 0;
        }
        for (int s = 0; s < ns; s++) {
            const gpu_mm_item *it = &items[subs[s].ii];
            const float *ysrc = (const float *)(dev.io.va + subs[s].y_off);
            if (it->ldc == subs[s].dm && subs[s].m0 == 0) {
                memcpy(it->C, ysrc, subs[s].y_bytes);
            } else {
                for (int t = 0; t < it->T; t++)
                    memcpy(it->C + (size_t)t * (size_t)it->ldc + subs[s].m0,
                           ysrc + (size_t)t * (size_t)subs[s].dm,
                           (size_t)subs[s].dm * sizeof(float));
            }
        }
        dev.mm_calls += ns;
        dev.mm_batches++;
    }
    dev.mm_s += now_s() - t0;
    return 1;
}

/* ---- Causal / sliding-window FlashAttention prefill on GPU ---- */

int gpu_attn_prefill_start(const float *Q, const uint16_t *K, const uint16_t *V,
                           int T, int H, int KV, int D, int cap,
                           const int *lo, const int *cnt, float scale) {
    if (!Q || !K || !V || !lo || !cnt || dev.attn_inflight) return 0;
    if (T < 1 || H < 1 || KV < 1 || (H % KV) != 0 || D < 64 || D > 512 || (D & 63) || cap < 1)
        return 0;
    if (gpu_too_hot()) return 0;
    if (dev_init() != 0 || !dev.io.buf || !dev.io.va) return 0;

    int klen = 0;
    for (int t = 0; t < T; t++) {
        int end = lo[t] + cnt[t];
        if (end > cap) { klen = cap; break; }
        if (end > klen) klen = end;
    }
    if (klen < 1) klen = 1;

    const size_t q_bytes = (size_t)T * (size_t)H * (size_t)D * sizeof(float);
    const size_t kv_bytes = (size_t)KV * (size_t)klen * (size_t)D * sizeof(uint16_t);
    const size_t o_bytes = q_bytes;
    const size_t idx_bytes = (size_t)T * sizeof(int);

    size_t q_off = 0;
    size_t k_off = align256(q_off + q_bytes);
    size_t v_off = align256(k_off + kv_bytes);
    size_t o_off = align256(v_off + kv_bytes);
    size_t lo_off = align256(o_off + o_bytes);
    size_t cnt_off = align256(lo_off + idx_bytes);
    size_t total = align256(cnt_off + idx_bytes);
    if (total > dev.io.sz) return 0;

    double t0 = now_s();
    memcpy(dev.io.va + q_off, Q, q_bytes);
    if (klen == cap) {
        memcpy(dev.io.va + k_off, K, kv_bytes);
        memcpy(dev.io.va + v_off, V, kv_bytes);
    } else {
        const size_t row_b = (size_t)klen * (size_t)D * sizeof(uint16_t);
        const size_t stride_e = (size_t)cap * (size_t)D;
        for (int kh = 0; kh < KV; kh++) {
            memcpy(dev.io.va + k_off + (size_t)kh * row_b, K + (size_t)kh * stride_e, row_b);
            memcpy(dev.io.va + v_off + (size_t)kh * row_b, V + (size_t)kh * stride_e, row_b);
        }
    }
    memcpy(dev.io.va + lo_off, lo, idx_bytes);
    memcpy(dev.io.va + cnt_off, cnt, idx_bytes);
    double tc1 = now_s();

    if (!dev.io.coherent) {
        if (api.EnqueueWriteBuffer(dev.queue, dev.io.buf, 0, 0, total, dev.io.va, 0, NULL, NULL) != CL_SUCCESS) return 0;
    }

    cl_ulong uq = q_off, uk = k_off, uv = v_off, uo = o_off, ulo = lo_off, ucnt = cnt_off;
    int eff_cap = (klen == cap) ? cap : klen;
    cl_kernel k = (D == 64) ? dev.k_attn64 : (D == 128) ? dev.k_attn128 :
                  (D == 256) ? dev.k_attn256 : (D == 512) ? dev.k_attn512 : NULL;
    if (!k) return 0;
    if (api.SetKernelArg(k, 0, sizeof(cl_mem), &dev.io.buf) != CL_SUCCESS ||
        api.SetKernelArg(k, 1, sizeof(cl_ulong), &uq) != CL_SUCCESS ||
        api.SetKernelArg(k, 2, sizeof(cl_ulong), &uk) != CL_SUCCESS ||
        api.SetKernelArg(k, 3, sizeof(cl_ulong), &uv) != CL_SUCCESS ||
        api.SetKernelArg(k, 4, sizeof(cl_ulong), &uo) != CL_SUCCESS ||
        api.SetKernelArg(k, 5, sizeof(cl_ulong), &ulo) != CL_SUCCESS ||
        api.SetKernelArg(k, 6, sizeof(cl_ulong), &ucnt) != CL_SUCCESS ||
        api.SetKernelArg(k, 7, sizeof(int), &T) != CL_SUCCESS ||
        api.SetKernelArg(k, 8, sizeof(int), &H) != CL_SUCCESS ||
        api.SetKernelArg(k, 9, sizeof(int), &KV) != CL_SUCCESS ||
        api.SetKernelArg(k, 10, sizeof(int), &eff_cap) != CL_SUCCESS ||
        api.SetKernelArg(k, 11, sizeof(float), &scale) != CL_SUCCESS)
        return 0;

    int G = H / KV;
    int q_per_wg = (D <= 256) ? 16 : 8;
    size_t local[2] = { 256, 1 };
    size_t global[2] = { (size_t)((T * G + q_per_wg - 1) / q_per_wg) * 256u, (size_t)KV };
    cl_int err = api.EnqueueNDRangeKernel(dev.queue, k, 2, NULL, global, local, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "gpu: attn D=%d enqueue failed: %d\n", D, err);
        return 0;
    }
    api.Flush(dev.queue);
    dev.attn_inflight = 1;
    dev.attn_o_off = o_off;
    dev.attn_o_bytes = o_bytes;
    dev.attn_t0 = t0;
    dev.attn_tc1 = tc1;
    return 1;
}

int gpu_attn_prefill_wait(float *O, int T, int H, int D) {
    (void)T; (void)H; (void)D;
    if (!dev.attn_inflight || !O) return 0;
    dev.attn_inflight = 0;
    if (!dev.io.coherent) {
        if (api.EnqueueReadBuffer(dev.queue, dev.io.buf, 1, dev.attn_o_off, dev.attn_o_bytes, O, 0, NULL, NULL) != CL_SUCCESS)
            return 0;
    } else {
        if (api.Finish(dev.queue) != CL_SUCCESS) return 0;
        memcpy(O, dev.io.va + dev.attn_o_off, dev.attn_o_bytes);
    }
    double t1 = now_s();
    dev.attn_copy_s += (dev.attn_tc1 - dev.attn_t0);
    dev.attn_s += (t1 - dev.attn_t0);
    dev.attn_calls++;
    return 1;
}

int gpu_attn_prefill(const float *Q, const uint16_t *K, const uint16_t *V,
                     float *O, int T, int H, int KV, int D, int cap,
                     const int *lo, const int *cnt, float scale) {
    if (!gpu_attn_prefill_start(Q, K, V, T, H, KV, D, cap, lo, cnt, scale)) return 0;
    return gpu_attn_prefill_wait(O, T, H, D);
}

int gpu_dory_gdp(float *S, const float *KQ, const float *V, const float *GB,
                 const float *GR, float *O, int T, int hv, int hk, float scale) {
    if (!S || !KQ || !V || !GB || !GR || !O || T < 1 || hv < 1 || hk < 1 || (hv % hk) != 0) return 0;
    if (dev_init() != 0 || !dev.io.buf || !dev.io.va || !dev.k_gdp) return 0;

    const size_t s_bytes  = (size_t)hv * 2048u * sizeof(float);
    const size_t kq_bytes = (size_t)T * (size_t)hk * 256u * sizeof(float);
    const size_t v_bytes  = (size_t)T * (size_t)hv * 96u * sizeof(float);
    const size_t gb_bytes = (size_t)T * (size_t)hv * 4u * sizeof(float);
    const size_t gr_bytes = (size_t)T * (size_t)hk * 6u * sizeof(float);
    const size_t o_bytes  = (size_t)T * (size_t)hv * 32u * sizeof(float);

    size_t s_off  = 0;
    size_t kq_off = align256(s_off + s_bytes);
    size_t v_off  = align256(kq_off + kq_bytes);
    size_t gb_off = align256(v_off + v_bytes);
    size_t gr_off = align256(gb_off + gb_bytes);
    size_t o_off  = align256(gr_off + gr_bytes);
    size_t total  = align256(o_off + o_bytes);
    if (total > dev.io.sz) return 0;

    double t0 = now_s();
    memcpy(dev.io.va + s_off,  S,  s_bytes);
    memcpy(dev.io.va + kq_off, KQ, kq_bytes);
    memcpy(dev.io.va + v_off,  V,  v_bytes);
    memcpy(dev.io.va + gb_off, GB, gb_bytes);
    memcpy(dev.io.va + gr_off, GR, gr_bytes);
    double tc1 = now_s();

    if (!dev.io.coherent) {
        if (api.EnqueueWriteBuffer(dev.queue, dev.io.buf, 0, 0, o_off, dev.io.va, 0, NULL, NULL) != CL_SUCCESS) return 0;
    }

    cl_ulong us = s_off, ukq = kq_off, uv = v_off, ugb = gb_off, ugr = gr_off, uo = o_off;
    cl_kernel k = dev.k_gdp;
    if (api.SetKernelArg(k, 0, sizeof(cl_mem), &dev.io.buf) != CL_SUCCESS ||
        api.SetKernelArg(k, 1, sizeof(cl_ulong), &us) != CL_SUCCESS ||
        api.SetKernelArg(k, 2, sizeof(cl_ulong), &ukq) != CL_SUCCESS ||
        api.SetKernelArg(k, 3, sizeof(cl_ulong), &uv) != CL_SUCCESS ||
        api.SetKernelArg(k, 4, sizeof(cl_ulong), &ugb) != CL_SUCCESS ||
        api.SetKernelArg(k, 5, sizeof(cl_ulong), &ugr) != CL_SUCCESS ||
        api.SetKernelArg(k, 6, sizeof(cl_ulong), &uo) != CL_SUCCESS ||
        api.SetKernelArg(k, 7, sizeof(int), &T) != CL_SUCCESS ||
        api.SetKernelArg(k, 8, sizeof(int), &hv) != CL_SUCCESS ||
        api.SetKernelArg(k, 9, sizeof(int), &hk) != CL_SUCCESS ||
        api.SetKernelArg(k, 10, sizeof(float), &scale) != CL_SUCCESS)
        return 0;

    size_t local = 256, global = (size_t)hv * local;
    cl_int err = api.EnqueueNDRangeKernel(dev.queue, k, 1, NULL, &global, &local, 0, NULL, NULL);
    if (err != CL_SUCCESS) {
        fprintf(stderr, "gpu: dory_gdp enqueue failed: %d\n", err);
        return 0;
    }
    if (!dev.io.coherent) {
        if (api.EnqueueReadBuffer(dev.queue, dev.io.buf, 0, s_off, s_bytes, S, 0, NULL, NULL) != CL_SUCCESS ||
            api.EnqueueReadBuffer(dev.queue, dev.io.buf, 1, o_off, o_bytes, O, 0, NULL, NULL) != CL_SUCCESS)
            return 0;
    } else {
        if (api.Finish(dev.queue) != CL_SUCCESS) return 0;
        memcpy(S, dev.io.va + s_off, s_bytes);
        memcpy(O, dev.io.va + o_off, o_bytes);
    }
    double t1 = now_s();
    dev.gdp_copy_s += (tc1 - t0);
    dev.gdp_s += (t1 - t0);
    dev.gdp_calls++;
    return 1;
}

/* ---------------- persistent expert-slice cache (Qwen4) ---------------- */

enum { EX_EMPTY = 0, EX_USED = 1, EX_TOMB = 2 };

typedef struct {
    const void *key;
    uint32_t type;
    uint64_t n_in, n_out;
    uint64_t bytes;
    uint64_t tick;
    gpu_tensor *t;
    int state;
} expert_slot;

static expert_slot *ex_slots;
static size_t ex_nslots, ex_used, ex_count;
static uint64_t ex_bytes, ex_budget, ex_tick;
static int ex_budget_set;
static gpu_expert_stats ex_stats;

static uint64_t ex_hash(const void *p) {
    uint64_t x = (uint64_t)(uintptr_t)p;
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static expert_slot *ex_find(const void *key, uint32_t type, uint64_t n_in, uint64_t n_out) {
    if (!ex_nslots) return NULL;
    size_t mask = ex_nslots - 1;
    size_t i = (size_t)ex_hash(key) & mask;
    for (size_t step = 0; step < ex_nslots; step++) {
        expert_slot *s = &ex_slots[i];
        if (s->state == EX_EMPTY) return NULL;
        if (s->state == EX_USED && s->key == key && s->type == type &&
            s->n_in == n_in && s->n_out == n_out)
            return s;
        i = (i + 1) & mask;
    }
    return NULL;
}

static int ex_grow(size_t nslots) {
    expert_slot *ns = (expert_slot *)calloc(nslots, sizeof(*ns));
    if (!ns) return -1;
    size_t mask = nslots - 1;
    for (size_t i = 0; i < ex_nslots; i++) {
        expert_slot *s = &ex_slots[i];
        if (s->state != EX_USED) continue;
        size_t j = (size_t)ex_hash(s->key) & mask;
        while (ns[j].state == EX_USED) j = (j + 1) & mask;
        ns[j] = *s;
    }
    free(ex_slots);
    ex_slots = ns; ex_nslots = nslots; ex_used = ex_count;
    return 0;
}

static int ex_reserve(void) {
    if (!ex_nslots) return ex_grow(64);
    if ((ex_used + 1) * 10 >= ex_nslots * 7) return ex_grow(ex_nslots * 2);
    return 0;
}

static int ex_evict_lru(void) {
    expert_slot *victim = NULL;
    for (size_t i = 0; i < ex_nslots; i++) {
        expert_slot *s = &ex_slots[i];
        if (s->state != EX_USED) continue;
        if (!victim || s->tick < victim->tick) victim = s;
    }
    if (!victim) return -1;
    gpu_tensor_free(victim->t);
    ex_bytes -= victim->bytes; ex_count--; ex_stats.evictions++;
    victim->state = EX_TOMB; victim->t = NULL; victim->bytes = 0;
    return 0;
}

static void ex_budget_init(void) {
    if (ex_budget_set) return;
    ex_budget_set = 1;
    const char *s = getenv("FOLD8_GPU_EXPERT_MB");
    if (s && *s) ex_budget = strtoull(s, NULL, 10) << 20;
    else ex_budget = dev.gmem ? (uint64_t)dev.gmem / 2 : (uint64_t)512 << 20;
    ex_stats.budget = ex_budget;
}

void gpu_expert_set_budget(uint64_t bytes) {
    ex_budget = bytes; ex_budget_set = 1; ex_stats.budget = bytes;
}

int gpu_expert_matvec(const void *w, uint32_t type, uint64_t n_in, uint64_t n_out,
                      const float *x, float *y) {
    if (!w || !x || !y || !n_in || !n_out) return -1;
    if (!expert_type_supported(type) || (n_in % block_elems(type)) != 0) return -1;
    if (dev_init() != 0) return -1;
    ex_budget_init();

    expert_slot *s = ex_find(w, type, n_in, n_out);
    if (s) { s->tick = ++ex_tick; ex_stats.hits++; return gpu_tensor_matvec(s->t, x, y); }
    ex_stats.misses++;

    uint64_t wbytes = (uint64_t)((n_in / block_elems(type)) * block_bytes(type)) * n_out;
    gpu_tensor *t = tensor_create(w, type, n_in, n_out);
    if (!t) return -1;
    if (wbytes > ex_budget) { int rc = gpu_tensor_matvec(t, x, y); gpu_tensor_free(t); return rc; }
    while (ex_bytes + wbytes > ex_budget && ex_count > 0) if (ex_evict_lru() != 0) break;
    if (ex_reserve() != 0) { gpu_tensor_free(t); return -1; }

    size_t mask = ex_nslots - 1, i = (size_t)ex_hash(w) & mask, tomb = SIZE_MAX;
    expert_slot *slot = NULL;
    for (;;) {
        expert_slot *e = &ex_slots[i];
        if (e->state == EX_EMPTY) { slot = tomb != SIZE_MAX ? &ex_slots[tomb] : e; break; }
        if (e->state == EX_TOMB && tomb == SIZE_MAX) tomb = i;
        i = (i + 1) & mask;
    }
    if (slot->state == EX_EMPTY) ex_used++;
    slot->state = EX_USED; slot->key = w; slot->type = type;
    slot->n_in = n_in; slot->n_out = n_out; slot->bytes = wbytes;
    slot->tick = ++ex_tick; slot->t = t;
    ex_count++; ex_bytes += wbytes;
    ex_stats.bytes = ex_bytes; ex_stats.entries = ex_count; ex_stats.uploads++;
    return gpu_tensor_matvec(t, x, y);
}

void gpu_expert_flush(void) {
    if (!ex_slots) return;
    for (size_t i = 0; i < ex_nslots; i++)
        if (ex_slots[i].state == EX_USED) gpu_tensor_free(ex_slots[i].t);
    free(ex_slots);
    ex_slots = NULL; ex_nslots = ex_used = ex_count = 0;
    ex_bytes = 0; ex_stats.bytes = 0; ex_stats.entries = 0;
}

void gpu_expert_stats_get(gpu_expert_stats *out) {
    if (!out) return;
    *out = ex_stats; out->bytes = ex_bytes; out->entries = ex_count; out->budget = ex_budget;
}
