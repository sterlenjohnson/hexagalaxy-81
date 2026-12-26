/*
 * Optional Adreno (OpenCL 3.0) backend for Qwen4 matvecs.
 *
 * Q4_K, Q5_K, Q8_0, F32 and BF16 weights are uploaded to the GPU once and kept
 * in persistent device buffers. IQ1_S and IQ1_M (the MoE expert gate/up/down
 * types) are handled by fused dequant+dot kernels whose 1-bit codebook lives
 * in one shared device buffer. Per call only the activation is written, the
 * GEMV kernel runs, and the result is read back.
 *
 * No OpenCL headers are used: entry points are resolved with dlopen/dlsym,
 * the same style as tools/gpu/opencl_test.c. In default mode any failure
 * leaves the engine on the CPU path; strict mode (--gpu-strict) refuses that.
 */

#define _GNU_SOURCE
#include "gpu.h"
#include "quant.h"
#include "quant_tables.h"   /* iq1s_grid_bytes, shared with the CPU IQ1 path */

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    CL_DEVICE_TYPE_ALL = 0xFFFFFFFF,
    CL_DEVICE_NAME = 0x102B,
    CL_DEVICE_VENDOR = 0x102C,
    CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002,
    CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F,
    CL_MEM_READ_ONLY = (1 << 2),
    CL_MEM_WRITE_ONLY = (1 << 1),
    CL_MEM_COPY_HOST_PTR = (1 << 5),
    CL_PROGRAM_BUILD_LOG = 0x1183,
};

typedef struct {
    void *lib;
    int loaded;
    cl_int (*GetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
    cl_int (*GetDeviceIDs)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id *, cl_uint *);
    cl_int (*GetDeviceInfo)(cl_device_id, cl_uint, size_t, void *, size_t *);
    cl_context (*CreateContext)(const cl_context_properties *, cl_uint,
                                const cl_device_id *, void *, void *);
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
    cl_int (*Finish)(cl_command_queue);
    cl_int (*ReleaseMemObject)(cl_mem);
    cl_int (*ReleaseKernel)(cl_kernel);
    cl_int (*ReleaseProgram)(cl_program);
    cl_int (*ReleaseCommandQueue)(cl_command_queue);
    cl_int (*ReleaseContext)(cl_context);
} cl_api;

static cl_api api;

/* One shared OpenCL device/context/queue/program for every offloaded tensor. */
typedef struct {
    cl_context ctx;
    cl_command_queue queue;
    cl_program program;
    cl_kernel k_q4, k_q5, k_q8, k_f32, k_bf16, k_iq1s, k_iq1m;
    cl_mem gridbuf;         /* iq1s_grid_bytes, shared by the IQ1 kernels */
    cl_ulong gmem;
    int refs;
    int state;              /* 0 = uninit, 1 = ready, -1 = failed */
} gpu_dev;

static gpu_dev dev;

struct gpu_tensor {
    cl_mem wbuf, xbuf, ybuf;
    uint64_t n_in, n_out;
    uint32_t type;
    int failed;
};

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
    do { *(void **) (&api.field) = sym(name); if (!api.field) goto fail; } while (0)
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

/*
 * Q4_K / Q5_K / Q8_0 dequant + dot, ported from src/quant.c (deq_q4_k /
 * deq_q5_k / deq_q8_0 / km_scale_min). One work item per output row.
 *
 * Q4_K block = 144 bytes: fp16 d, fp16 dmin, 12 scale/min bytes, 128 packed
 * 4-bit values. Q5_K block = 176 bytes: the same 16-byte header, then 32
 * high-bit bytes, then the 128 low-nibble bytes. Q8_0 block = 34 bytes: fp16
 * d followed by 32 int8 values.
 */
static const char *kernel_src =
"inline float f16_to_f32(ushort h) {\n"
"    uint s = (uint)(h >> 15) << 31;\n"
"    uint e = (h >> 10) & 0x1f;\n"
"    uint mm = h & 0x3ff;\n"
"    uint u;\n"
"    if (e == 0) {\n"
"        if (mm == 0) { u = s; }\n"
"        else {\n"
"            mm <<= 1;\n"
"            int shift = 0;\n"
"            while (!(mm & 0x400)) { mm <<= 1; shift++; }\n"
"            mm &= 0x3ff;\n"
"            u = s | (uint)(127 - 15 - shift) << 23 | (mm << 13);\n"
"        }\n"
"    } else if (e == 31) {\n"
"        u = s | 0x7f800000u | (mm << 13);\n"
"    } else {\n"
"        u = s | ((e + (127 - 15)) << 23) | (mm << 13);\n"
"    }\n"
"    return as_float(u);\n"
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
"/* Cooperative GEMV: a 32-lane team per output row, 8 rows per 256-item\n"
"   workgroup. Consecutive lanes read consecutive 128-bit weight chunks, and\n"
"   the 32 partial sums are reduced through local memory. */\n"
"#define LPR 32\n"
"#define REDUCE_ROW(red, lid, lane, row_in_grp, r, n_out) \\\n"
"    red[lid] = acc; \\\n"
"    barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"    for (int off = LPR / 2; off > 0; off >>= 1) { \\\n"
"        if (lane < off) red[row_in_grp * LPR + lane] += red[row_in_grp * LPR + lane + off]; \\\n"
"        barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"    } \\\n"
"    if (lane == 0 && r < n_out) y[r] = red[row_in_grp * LPR];\n"
"__kernel void q4k_gemv(__global const uchar *w, __global const float *x,\n"
"                      __global float *y, const int n_in, const int n_out) {\n"
"    const int lid = get_local_id(0);\n"
"    const int row_in_grp = lid / LPR;\n"
"    const int lane = lid - row_in_grp * LPR;\n"
"    const int r = get_group_id(0) * (get_local_size(0) / LPR) + row_in_grp;\n"
"    __local float red[256];\n"
"    float pa[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
"    if (r < n_out) {\n"
"        int nb = n_in >> 8;\n"
"        int nchunk = nb << 3;\n"
"        const __global uint4 *base = (const __global uint4 *)(w + (size_t)r * (size_t)nb * 144u);\n"
"        for (int c = lane; c < nchunk; c += LPR) {\n"
"            int b = c >> 3;\n"
"            int ci = c & 7;\n"
"            int g = ci >> 1;\n"
"            int t = ci & 1;\n"
"            int is = ci & ~1;\n"
"            uint4 h = base[9 * b];\n"
"            uint4 q = base[9 * b + 1 + ci];\n"
"            const __global float *xb = x + b * 256;\n"
"            int j = 64 * g + t * 16;\n"
"            float d = f16_to_f32((ushort)(h.x & 0xffffu));\n"
"            float dmin = f16_to_f32((ushort)(h.x >> 16));\n"
"            uchar sc, mn;\n"
"            km_scale_min(is, h, &sc, &mn);\n"
"            float ds = d * (float)sc, ms = dmin * (float)mn;\n"
"            #pragma unroll\n"
"            for (int k = 0; k < 16; k++) {\n"
"                uint wv = (k < 4) ? q.x : ((k < 8) ? q.y : ((k < 12) ? q.z : q.w));\n"
"                int lo = (int)((wv >> (8 * (k & 3))) & 15u);\n"
"                pa[k & 3] += (ds * (float)lo - ms) * xb[j + k];\n"
"            }\n"
"            km_scale_min(is + 1, h, &sc, &mn);\n"
"            ds = d * (float)sc; ms = dmin * (float)mn;\n"
"            #pragma unroll\n"
"            for (int k = 0; k < 16; k++) {\n"
"                uint wv = (k < 4) ? q.x : ((k < 8) ? q.y : ((k < 12) ? q.z : q.w));\n"
"                int hi = (int)(((wv >> (8 * (k & 3))) >> 4) & 15u);\n"
"                pa[k & 3] += (ds * (float)hi - ms) * xb[32 + j + k];\n"
"            }\n"
"        }\n"
"    }\n"
"    float acc = (pa[0] + pa[1]) + (pa[2] + pa[3]);\n"
"    REDUCE_ROW(red, lid, lane, row_in_grp, r, n_out)\n"
"}\n"
"__kernel void q5k_gemv(__global const uchar *w, __global const float *x,\n"
"                      __global float *y, const int n_in, const int n_out) {\n"
"    const int lid = get_local_id(0);\n"
"    const int row_in_grp = lid / LPR;\n"
"    const int lane = lid - row_in_grp * LPR;\n"
"    const int r = get_group_id(0) * (get_local_size(0) / LPR) + row_in_grp;\n"
"    __local float red[256];\n"
"    float pa[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n"
"    if (r < n_out) {\n"
"        int nb = n_in >> 8;\n"
"        int nchunk = nb << 3;\n"
"        const __global uint4 *base = (const __global uint4 *)(w + (size_t)r * (size_t)nb * 176u);\n"
"        for (int c = lane; c < nchunk; c += LPR) {\n"
"            int b = c >> 3;\n"
"            int ci = c & 7;\n"
"            int g = ci >> 1;\n"
"            int t = ci & 1;\n"
"            int is = ci & ~1;\n"
"            uint4 h = base[11 * b];\n"
"            uint4 q = base[11 * b + 3 + ci];\n"
"            uint4 qhb = base[11 * b + 1 + t];\n"
"            const __global float *xb = x + b * 256;\n"
"            int j = 64 * g + t * 16;\n"
"            float d = f16_to_f32((ushort)(h.x & 0xffffu));\n"
"            float dmin = f16_to_f32((ushort)(h.x >> 16));\n"
"            uchar sc, mn;\n"
"            km_scale_min(is, h, &sc, &mn);\n"
"            float ds = d * (float)sc, ms = dmin * (float)mn;\n"
"            uint u1 = 1u << is;\n"
"            #pragma unroll\n"
"            for (int k = 0; k < 16; k++) {\n"
"                uint wv = (k < 4) ? q.x : ((k < 8) ? q.y : ((k < 12) ? q.z : q.w));\n"
"                uint hv = (k < 4) ? qhb.x : ((k < 8) ? qhb.y : ((k < 12) ? qhb.z : qhb.w));\n"
"                int sh = 8 * (k & 3);\n"
"                int lo = (int)((wv >> sh) & 15u) + (((hv >> sh) & u1) ? 16 : 0);\n"
"                pa[k & 3] += (ds * (float)lo - ms) * xb[j + k];\n"
"            }\n"
"            km_scale_min(is + 1, h, &sc, &mn);\n"
"            ds = d * (float)sc; ms = dmin * (float)mn;\n"
"            uint u2 = 2u << is;\n"
"            #pragma unroll\n"
"            for (int k = 0; k < 16; k++) {\n"
"                uint wv = (k < 4) ? q.x : ((k < 8) ? q.y : ((k < 12) ? q.z : q.w));\n"
"                uint hv = (k < 4) ? qhb.x : ((k < 8) ? qhb.y : ((k < 12) ? qhb.z : qhb.w));\n"
"                int sh = 8 * (k & 3);\n"
"                int hi = (int)(((wv >> sh) >> 4) & 15u) + (((hv >> sh) & u2) ? 16 : 0);\n"
"                pa[k & 3] += (ds * (float)hi - ms) * xb[32 + j + k];\n"
"            }\n"
"        }\n"
"    }\n"
"    float acc = (pa[0] + pa[1]) + (pa[2] + pa[3]);\n"
"    REDUCE_ROW(red, lid, lane, row_in_grp, r, n_out)\n"
"}\n"
"__kernel void q8_0_gemv(__global const uchar *w, __global const float *x,\n"
"                       __global float *y, const int n_in, const int n_out) {\n"
"    const int lid = get_local_id(0);\n"
"    const int row_in_grp = lid / LPR;\n"
"    const int lane = lid - row_in_grp * LPR;\n"
"    const int r = get_group_id(0) * (get_local_size(0) / LPR) + row_in_grp;\n"
"    __local float red[256];\n"
"    float acc = 0.0f;\n"
"    if (r < n_out) {\n"
"        int nb = n_in >> 5;\n"
"        const __global uchar *row = w + (size_t)r * (size_t)nb * 34u;\n"
"        for (int b = lane; b < nb; b += LPR) {\n"
"            const __global uchar *p = row + (size_t)b * 34u;\n"
"            float d = f16_to_f32((ushort)(p[0] | ((uint)p[1] << 8)));\n"
"            const __global char *qs = (const __global char *)(p + 2);\n"
"            const __global float *xb = x + b * 32;\n"
"            char16 q0 = vload16(0, qs);\n"
"            char16 q1 = vload16(1, qs);\n"
"            float s0 = dot(convert_float4(q0.s0123), vload4(0, xb))\n"
"                     + dot(convert_float4(q0.s4567), vload4(1, xb));\n"
"            float s1 = dot(convert_float4(q0.s89ab), vload4(2, xb))\n"
"                     + dot(convert_float4(q0.scdef), vload4(3, xb));\n"
"            float s2 = dot(convert_float4(q1.s0123), vload4(4, xb))\n"
"                     + dot(convert_float4(q1.s4567), vload4(5, xb));\n"
"            float s3 = dot(convert_float4(q1.s89ab), vload4(6, xb))\n"
"                     + dot(convert_float4(q1.scdef), vload4(7, xb));\n"
"            acc += d * ((s0 + s1) + (s2 + s3));\n"
"        }\n"
"    }\n"
"    REDUCE_ROW(red, lid, lane, row_in_grp, r, n_out)\n"
"}\n"
"/* F32: cooperative row teams, 128-bit vector loads. */\n"
"__kernel void f32_gemv(__global const float *w, __global const float *x,\n"
"                      __global float *y, const int n_in, const int n_out) {\n"
"    const int lid = get_local_id(0);\n"
"    const int row_in_grp = lid / LPR;\n"
"    const int lane = lid - row_in_grp * LPR;\n"
"    const int r = get_group_id(0) * (get_local_size(0) / LPR) + row_in_grp;\n"
"    __local float red[256];\n"
"    float acc = 0.0f;\n"
"    if (r < n_out) {\n"
"        const __global float *row = w + (size_t)r * (size_t)n_in;\n"
"        float4 a4 = (float4)(0.0f);\n"
"        int nv = n_in >> 2;\n"
"        for (int c = lane; c < nv; c += LPR)\n"
"            a4 += vload4(c, row) * vload4(c, x);\n"
"        acc = (a4.x + a4.y) + (a4.z + a4.w);\n"
"        for (int i = (nv << 2) + lane; i < n_in; i += LPR) acc += row[i] * x[i];\n"
"    }\n"
"    REDUCE_ROW(red, lid, lane, row_in_grp, r, n_out)\n"
"}\n"
"/* BF16: stored as the upper 16 bits of an f32, so widen with a shift. */\n"
"__kernel void bf16_gemv(__global const uchar *w, __global const float *x,\n"
"                       __global float *y, const int n_in, const int n_out) {\n"
"    const int lid = get_local_id(0);\n"
"    const int row_in_grp = lid / LPR;\n"
"    const int lane = lid - row_in_grp * LPR;\n"
"    const int r = get_group_id(0) * (get_local_size(0) / LPR) + row_in_grp;\n"
"    __local float red[256];\n"
"    float acc = 0.0f;\n"
"    if (r < n_out) {\n"
"        const __global ushort *row = (const __global ushort *)(w + (size_t)r * (size_t)n_in * 2u);\n"
"        float8 a8 = (float8)(0.0f);\n"
"        int nv = n_in >> 3;\n"
"        for (int c = lane; c < nv; c += LPR) {\n"
"            uint8 u = convert_uint8(vload8(c, row)) << 16;\n"
"            a8 += as_float8(u) * vload8(c, x);\n"
"        }\n"
"        acc = ((a8.s0 + a8.s1) + (a8.s2 + a8.s3)) + ((a8.s4 + a8.s5) + (a8.s6 + a8.s7));\n"
"        for (int i = (nv << 3) + lane; i < n_in; i += LPR)\n"
"            acc += as_float((uint)row[i] << 16) * x[i];\n"
"    }\n"
"    REDUCE_ROW(red, lid, lane, row_in_grp, r, n_out)\n"
"}\n"
"/* IQ1_S / IQ1_M: fused dequant+dot, ported from dot_iq1_s / dot_iq1_m in\n"
"   src/quant.c. A 32-lane team owns one row, and each lane takes whole\n"
"   32-element sub-blocks (4 codebook entries of 8 int8 values). The shared\n"
"   2048x8 codebook is a device buffer (grid), one byte per value. */\n"
"#define IQ1_DELTA 0.125f\n"
"inline float iq1_dot8(__global const char *g, float delta, __global const float *xp) {\n"
"    float s = 0.0f;\n"
"    for (int j = 0; j < 8; j++) s += ((float)g[j] + delta) * xp[j];\n"
"    return s;\n"
"}\n"
"__kernel void iq1s_gemv(__global const uchar *w, __global const float *x,\n"
"                       __global float *y, const int n_in, const int n_out,\n"
"                       __global const char *grid) {\n"
"    const int lid = get_local_id(0);\n"
"    const int row_in_grp = lid / LPR;\n"
"    const int lane = lid - row_in_grp * LPR;\n"
"    const int r = get_group_id(0) * (get_local_size(0) / LPR) + row_in_grp;\n"
"    __local float red[256];\n"
"    float acc = 0.0f;\n"
"    if (r < n_out) {\n"
"        int nb = n_in >> 8;\n"
"        int nsub = nb << 3;\n"
"        const __global uchar *row = w + (size_t)r * (size_t)nb * 50u;\n"
"        for (int s = lane; s < nsub; s += LPR) {\n"
"            int b = s >> 3;\n"
"            int ib = s & 7;\n"
"            const __global uchar *p = row + (size_t)b * 50u;\n"
"            float d = f16_to_f32((ushort)((uint)p[0] | ((uint)p[1] << 8)));\n"
"            uint h = (uint)p[34 + 2 * ib] | ((uint)p[35 + 2 * ib] << 8);\n"
"            float dl = d * (float)(2u * ((h >> 12) & 7u) + 1u);\n"
"            float delta = (h & 0x8000u) ? -IQ1_DELTA : IQ1_DELTA;\n"
"            const __global float *xb = x + b * 256 + ib * 32;\n"
"            for (int l = 0; l < 4; l++) {\n"
"                uint idx = (uint)p[2 + 4 * ib + l] | (((h >> (3 * l)) & 7u) << 8);\n"
"                acc += dl * iq1_dot8(grid + idx * 8, delta, xb + l * 8);\n"
"            }\n"
"        }\n"
"    }\n"
"    REDUCE_ROW(red, lid, lane, row_in_grp, r, n_out)\n"
"}\n"
"__kernel void iq1m_gemv(__global const uchar *w, __global const float *x,\n"
"                       __global float *y, const int n_in, const int n_out,\n"
"                       __global const char *grid) {\n"
"    const int lid = get_local_id(0);\n"
"    const int row_in_grp = lid / LPR;\n"
"    const int lane = lid - row_in_grp * LPR;\n"
"    const int r = get_group_id(0) * (get_local_size(0) / LPR) + row_in_grp;\n"
"    __local float red[256];\n"
"    float acc = 0.0f;\n"
"    if (r < n_out) {\n"
"        int nb = n_in >> 8;\n"
"        int nsub = nb << 3;\n"
"        const __global uchar *row = w + (size_t)r * (size_t)nb * 56u;\n"
"        for (int s = lane; s < nsub; s += LPR) {\n"
"            int b = s >> 3;\n"
"            int ib = s & 7;\n"
"            const __global uchar *p = row + (size_t)b * 56u;\n"
"            uint s0 = (uint)p[48] | ((uint)p[49] << 8);\n"
"            uint s1 = (uint)p[50] | ((uint)p[51] << 8);\n"
"            uint s2 = (uint)p[52] | ((uint)p[53] << 8);\n"
"            uint s3 = (uint)p[54] | ((uint)p[55] << 8);\n"
"            uint su = (s0 >> 12) | ((s1 >> 8) & 0x00f0u) | ((s2 >> 4) & 0x0f00u) | (s3 & 0xf000u);\n"
"            float d = f16_to_f32((ushort)su);\n"
"            int sh = 6 * (ib & 1);\n"
"            uint sc = (ib < 2) ? s0 : ((ib < 4) ? s1 : ((ib < 6) ? s2 : s3));\n"
"            float dl1 = d * (float)(2u * ((sc >> sh) & 7u) + 1u);\n"
"            float dl2 = d * (float)(2u * ((sc >> (sh + 3)) & 7u) + 1u);\n"
"            const __global uchar *qs = p + 4 * ib;\n"
"            uint qh0 = (uint)p[32 + 2 * ib];\n"
"            uint qh1 = (uint)p[33 + 2 * ib];\n"
"            const __global float *xb = x + b * 256 + ib * 32;\n"
"            acc += dl1 * iq1_dot8(grid + ((uint)qs[0] | ((qh0 & 7u) << 8)) * 8,\n"
"                                 (qh0 & 0x08u) ? -IQ1_DELTA : IQ1_DELTA, xb);\n"
"            acc += dl1 * iq1_dot8(grid + ((uint)qs[1] | (((qh0 >> 4) & 7u) << 8)) * 8,\n"
"                                 (qh0 & 0x80u) ? -IQ1_DELTA : IQ1_DELTA, xb + 8);\n"
"            acc += dl2 * iq1_dot8(grid + ((uint)qs[2] | ((qh1 & 7u) << 8)) * 8,\n"
"                                 (qh1 & 0x08u) ? -IQ1_DELTA : IQ1_DELTA, xb + 16);\n"
"            acc += dl2 * iq1_dot8(grid + ((uint)qs[3] | (((qh1 >> 4) & 7u) << 8)) * 8,\n"
"                                 (qh1 & 0x80u) ? -IQ1_DELTA : IQ1_DELTA, xb + 24);\n"
"        }\n"
"    }\n"
"    REDUCE_ROW(red, lid, lane, row_in_grp, r, n_out)\n"
"}\n";

static void dev_release(void) {
    if (dev.k_q4) api.ReleaseKernel(dev.k_q4);
    if (dev.k_q5) api.ReleaseKernel(dev.k_q5);
    if (dev.k_q8) api.ReleaseKernel(dev.k_q8);
    if (dev.k_f32) api.ReleaseKernel(dev.k_f32);
    if (dev.k_bf16) api.ReleaseKernel(dev.k_bf16);
    if (dev.k_iq1s) api.ReleaseKernel(dev.k_iq1s);
    if (dev.k_iq1m) api.ReleaseKernel(dev.k_iq1m);
    if (dev.gridbuf) api.ReleaseMemObject(dev.gridbuf);
    if (dev.program) api.ReleaseProgram(dev.program);
    if (dev.queue) api.ReleaseCommandQueue(dev.queue);
    if (dev.ctx) api.ReleaseContext(dev.ctx);
    dev.k_q4 = dev.k_q5 = dev.k_q8 = dev.k_f32 = dev.k_bf16 = NULL;
    dev.k_iq1s = dev.k_iq1m = NULL;
    dev.gridbuf = NULL;
    dev.program = NULL;
    dev.queue = NULL;
    dev.ctx = NULL;
    dev.state = 0;
}

static int dev_init(void) {
    if (dev.state == 1) return 0;
    if (dev.state == -1) return -1;
    dev.state = -1;         /* one attempt only */
    if (cl_load() != 0) return -1;

    cl_platform_id platform = NULL;
    cl_uint nplat = 0;
    if (api.GetPlatformIDs(1, &platform, &nplat) != CL_SUCCESS || nplat < 1) {
        fprintf(stderr, "gpu: no OpenCL platform\n");
        return -1;
    }
    cl_device_id device = NULL;
    cl_uint ndev = 0;
    if (api.GetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 1, &device, &ndev) != CL_SUCCESS || ndev < 1) {
        fprintf(stderr, "gpu: no OpenCL device\n");
        return -1;
    }
    char name[256] = {0};
    cl_ulong gmem = 0;
    api.GetDeviceInfo(device, CL_DEVICE_NAME, sizeof(name), name, NULL);
    api.GetDeviceInfo(device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gmem), &gmem, NULL);
    dev.gmem = gmem;

    cl_int err = CL_SUCCESS;
    dev.ctx = api.CreateContext(NULL, 1, &device, NULL, NULL);
    if (!dev.ctx) { fprintf(stderr, "gpu: clCreateContext failed\n"); goto fail; }
    dev.queue = api.CreateCommandQueue(dev.ctx, device, 0, &err);
    if (err != CL_SUCCESS || !dev.queue) { fprintf(stderr, "gpu: clCreateCommandQueue failed: %d\n", err); goto fail; }
    /* The IQ1 codebook is format constant: one 16 KiB read-only buffer. */
    dev.gridbuf = api.CreateBuffer(dev.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                   sizeof(iq1s_grid_bytes), (void *) iq1s_grid_bytes, &err);
    if (err != CL_SUCCESS || !dev.gridbuf) { fprintf(stderr, "gpu: IQ1 grid buffer failed: %d\n", err); goto fail; }

    dev.program = api.CreateProgramWithSource(dev.ctx, 1, &kernel_src, NULL, &err);
    if (err != CL_SUCCESS || !dev.program) { fprintf(stderr, "gpu: clCreateProgramWithSource failed: %d\n", err); goto fail; }
    err = api.BuildProgram(dev.program, 1, &device, "-cl-std=CL3.0", NULL, NULL);
    if (err != CL_SUCCESS) {
        char log[8192] = {0};
        api.GetProgramBuildInfo(dev.program, device, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, NULL);
        fprintf(stderr, "gpu: clBuildProgram failed: %d\n%s\n", err, log);
        goto fail;
    }
    dev.k_q4 = api.CreateKernel(dev.program, "q4k_gemv", &err);
    if (err != CL_SUCCESS || !dev.k_q4) { fprintf(stderr, "gpu: clCreateKernel(q4k_gemv) failed: %d\n", err); goto fail; }
    dev.k_q5 = api.CreateKernel(dev.program, "q5k_gemv", &err);
    if (err != CL_SUCCESS || !dev.k_q5) { fprintf(stderr, "gpu: clCreateKernel(q5k_gemv) failed: %d\n", err); goto fail; }
    dev.k_q8 = api.CreateKernel(dev.program, "q8_0_gemv", &err);
    if (err != CL_SUCCESS || !dev.k_q8) { fprintf(stderr, "gpu: clCreateKernel(q8_0_gemv) failed: %d\n", err); goto fail; }
    dev.k_f32 = api.CreateKernel(dev.program, "f32_gemv", &err);
    if (err != CL_SUCCESS || !dev.k_f32) { fprintf(stderr, "gpu: clCreateKernel(f32_gemv) failed: %d\n", err); goto fail; }
    dev.k_bf16 = api.CreateKernel(dev.program, "bf16_gemv", &err);
    if (err != CL_SUCCESS || !dev.k_bf16) { fprintf(stderr, "gpu: clCreateKernel(bf16_gemv) failed: %d\n", err); goto fail; }
    dev.k_iq1s = api.CreateKernel(dev.program, "iq1s_gemv", &err);
    if (err != CL_SUCCESS || !dev.k_iq1s) { fprintf(stderr, "gpu: clCreateKernel(iq1s_gemv) failed: %d\n", err); goto fail; }
    dev.k_iq1m = api.CreateKernel(dev.program, "iq1m_gemv", &err);
    if (err != CL_SUCCESS || !dev.k_iq1m) { fprintf(stderr, "gpu: clCreateKernel(iq1m_gemv) failed: %d\n", err); goto fail; }

    fprintf(stderr, "gpu: %s | OpenCL attention/SSM + output-head + IQ1 expert offload ready (device mem %.0f MiB)\n",
            name, (double) gmem / 1048576.0);
    dev.state = 1;
    return 0;
fail:
    dev_release();
    dev.state = -1;
    return -1;
}

static int strict_set;
static int strict_val;

void gpu_set_strict(int on) {
    strict_set = 1;
    strict_val = on ? 1 : 0;
}

int gpu_strict(void) {
    if (!strict_set) {
        const char *s = getenv("FOLD8_GPU_STRICT");
        strict_val = s && *s && strcmp(s, "0") != 0;
        strict_set = 1;
    }
    return strict_val;
}

int gpu_requested(int cli_flag) {
    if (cli_flag) return 1;
    if (gpu_strict()) return 1;
    const char *s = getenv("FOLD8_GPU");
    return s && *s && strcmp(s, "0") != 0;
}

int gpu_tensor_supported(uint32_t type) {
    return type == Q4_T_Q4_K || type == Q4_T_Q5_K || type == Q4_T_Q8_0 ||
           type == Q4_T_F32 || type == Q4_T_BF16;
}

/* Types the expert-slice cache can keep on the GPU. IQ1_S/IQ1_M are the MoE
   expert types; they are deliberately not offered through gpu_tensor_create,
   whose support list also drives --gpu-strict reporting in the engine. */
static int expert_type_supported(uint32_t type) {
    return gpu_tensor_supported(type) ||
           type == Q4_T_IQ1_S || type == Q4_T_IQ1_M;
}

/* Elements and storage bytes per quantized block for each offloaded type. */
static uint64_t block_elems(uint32_t type) {
    return type == Q4_T_Q8_0 ? 32u : (type == Q4_T_F32 || type == Q4_T_BF16) ? 1u : 256u;
}

static size_t block_bytes(uint32_t type) {
    switch (type) {
    case Q4_T_Q4_K: return 144u;
    case Q4_T_Q5_K: return 176u;
    case Q4_T_Q8_0: return 34u;
    case Q4_T_IQ1_S: return 50u;
    case Q4_T_IQ1_M: return 56u;
    case Q4_T_F32:  return 4u;
    case Q4_T_BF16: return 2u;
    default:        return 0u;
    }
}

static gpu_tensor *tensor_create(const void *w, uint32_t type,
                                 uint64_t n_in, uint64_t n_out) {
    if (!w || !n_in || !n_out || !block_bytes(type) ||
        (n_in % block_elems(type)) != 0) {
        fprintf(stderr, "gpu: unsupported tensor %s shape %llux%llu\n",
                q4_type_name(type), (unsigned long long) n_in, (unsigned long long) n_out);
        return NULL;
    }
    if (dev_init() != 0) return NULL;

    size_t wbytes = (size_t) (n_in / block_elems(type)) * block_bytes(type) * (size_t) n_out;
    size_t ybytes = (size_t) n_out * sizeof(float);

    gpu_tensor *g = (gpu_tensor *) calloc(1, sizeof(*g));
    if (!g) return NULL;
    g->n_in = n_in;
    g->n_out = n_out;
    g->type = type;

    cl_int err = CL_SUCCESS;
    g->wbuf = api.CreateBuffer(dev.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, wbytes, (void *) w, &err);
    if (err != CL_SUCCESS || !g->wbuf) {
        fprintf(stderr, "gpu: %s weight buffer (%zu MiB) failed: %d\n",
                q4_type_name(type), wbytes >> 20, err);
        free(g);
        return NULL;
    }
    g->xbuf = api.CreateBuffer(dev.ctx, CL_MEM_READ_ONLY, (size_t) n_in * sizeof(float), NULL, &err);
    if (err != CL_SUCCESS || !g->xbuf) {
        fprintf(stderr, "gpu: x buffer failed: %d\n", err);
        api.ReleaseMemObject(g->wbuf);
        free(g);
        return NULL;
    }
    g->ybuf = api.CreateBuffer(dev.ctx, CL_MEM_WRITE_ONLY, ybytes, NULL, &err);
    if (err != CL_SUCCESS || !g->ybuf) {
        fprintf(stderr, "gpu: y buffer failed: %d\n", err);
        api.ReleaseMemObject(g->wbuf);
        api.ReleaseMemObject(g->xbuf);
        free(g);
        return NULL;
    }
    dev.refs++;
    return g;
}

gpu_tensor *gpu_tensor_create(const void *w, uint32_t type,
                              uint64_t n_in, uint64_t n_out) {
    if (!gpu_tensor_supported(type)) {
        fprintf(stderr, "gpu: unsupported tensor %s shape %llux%llu\n",
                q4_type_name(type), (unsigned long long) n_in, (unsigned long long) n_out);
        return NULL;
    }
    return tensor_create(w, type, n_in, n_out);
}

static void mark_failed(gpu_tensor *g) {
    if (!g->failed) {
        if (gpu_strict())
            fprintf(stderr, "gpu-strict: %s matvec dispatch failed; refusing CPU fallback\n",
                    q4_type_name(g->type));
        else
            fprintf(stderr, "gpu: %s matvec failed, keeping this tensor on the CPU path\n",
                    q4_type_name(g->type));
    }
    g->failed = 1;
}

int gpu_tensor_matvec(gpu_tensor *g, const float *x, float *y) {
    if (!g || g->failed || !x || !y) return -1;
    cl_kernel k;
    switch (g->type) {
    case Q4_T_Q4_K: k = dev.k_q4; break;
    case Q4_T_Q5_K: k = dev.k_q5; break;
    case Q4_T_Q8_0: k = dev.k_q8; break;
    case Q4_T_IQ1_S: k = dev.k_iq1s; break;
    case Q4_T_IQ1_M: k = dev.k_iq1m; break;
    case Q4_T_F32:  k = dev.k_f32; break;
    case Q4_T_BF16: k = dev.k_bf16; break;
    default:        mark_failed(g); return -1;
    }
    int n_in_i = (int) g->n_in;
    int n_out_i = (int) g->n_out;
    if (api.SetKernelArg(k, 0, sizeof(cl_mem), &g->wbuf) != CL_SUCCESS ||
        api.SetKernelArg(k, 1, sizeof(cl_mem), &g->xbuf) != CL_SUCCESS ||
        api.SetKernelArg(k, 2, sizeof(cl_mem), &g->ybuf) != CL_SUCCESS ||
        api.SetKernelArg(k, 3, sizeof(int), &n_in_i) != CL_SUCCESS ||
        api.SetKernelArg(k, 4, sizeof(int), &n_out_i) != CL_SUCCESS) {
        mark_failed(g);
        return -1;
    }
    if ((g->type == Q4_T_IQ1_S || g->type == Q4_T_IQ1_M) &&
        api.SetKernelArg(k, 5, sizeof(cl_mem), &dev.gridbuf) != CL_SUCCESS) {
        mark_failed(g);
        return -1;
    }
    size_t xbytes = (size_t) g->n_in * sizeof(float);
    size_t ybytes = (size_t) g->n_out * sizeof(float);
    /* Non-blocking write: x stays valid until the blocking read below returns,
       so the host need not wait for the copy to land before enqueueing. */
    if (api.EnqueueWriteBuffer(dev.queue, g->xbuf, 0, 0, xbytes, x, 0, NULL, NULL) != CL_SUCCESS) {
        mark_failed(g);
        return -1;
    }
    /* Explicit local size: without it the driver can schedule work-groups far
       smaller than a hardware wavefront, which wastes almost all lanes. The
       GEMV kernels put a 32-lane team on each output row, 8 rows per group. */
    const size_t local = 256;
    size_t global = (size_t) ((g->n_out + local / 32 - 1) / (local / 32)) * local;
    if (api.EnqueueNDRangeKernel(dev.queue, k, 1, NULL, &global, &local, 0, NULL, NULL) != CL_SUCCESS) {
        mark_failed(g);
        return -1;
    }
    /* Blocking read: it waits for the kernel too (in-order queue), so a
       separate clFinish would only add another round trip. */
    if (api.EnqueueReadBuffer(dev.queue, g->ybuf, 1, 0, ybytes, y, 0, NULL, NULL) != CL_SUCCESS) {
        mark_failed(g);
        return -1;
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
    if (dev.refs > 0 && --dev.refs == 0) dev_release();
}

gpu_head *gpu_head_create(const void *w, uint64_t n_in, uint64_t n_out) {
    return gpu_tensor_create(w, Q4_T_Q4_K, n_in, n_out);
}

int gpu_head_matvec(gpu_head *g, const float *x, float *y) {
    return gpu_tensor_matvec(g, x, y);
}

void gpu_head_free(gpu_head *g) {
    gpu_tensor_free(g);
}

/* ---------------- persistent expert-slice cache ----------------
 *
 * MoE expert tensors are 3D, so the engine dispatches one expert slice at a
 * time. This cache keeps the device copy of each slice alive across tokens,
 * keyed by the host slice pointer plus type and shape (the GGUF mapping is
 * stable for the life of the model). Entries are evicted LRU-first when the
 * byte budget is exceeded; the budget defaults to half of the device's global
 * memory and can be overridden with FOLD8_GPU_EXPERT_MB.
 */

enum { EX_EMPTY = 0, EX_USED = 1, EX_TOMB = 2 };

typedef struct {
    const void *key;
    uint32_t type;
    uint64_t n_in, n_out;
    uint64_t bytes;      /* device weight bytes */
    uint64_t tick;       /* LRU stamp */
    gpu_tensor *t;
    int state;
} expert_slot;

static expert_slot *ex_slots;
static size_t ex_nslots;      /* power of two */
static size_t ex_used;        /* used + tombstones */
static size_t ex_count;
static uint64_t ex_bytes, ex_budget, ex_tick;
static int ex_budget_set;
static gpu_expert_stats ex_stats;

static uint64_t ex_hash(const void *p) {
    uint64_t x = (uint64_t) (uintptr_t) p;
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static expert_slot *ex_find(const void *key, uint32_t type,
                            uint64_t n_in, uint64_t n_out) {
    if (!ex_nslots) return NULL;
    size_t mask = ex_nslots - 1;
    size_t i = (size_t) ex_hash(key) & mask;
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
    expert_slot *ns = (expert_slot *) calloc(nslots, sizeof(*ns));
    if (!ns) return -1;
    size_t mask = nslots - 1;
    for (size_t i = 0; i < ex_nslots; i++) {
        expert_slot *s = &ex_slots[i];
        if (s->state != EX_USED) continue;
        size_t j = (size_t) ex_hash(s->key) & mask;
        while (ns[j].state == EX_USED) j = (j + 1) & mask;
        ns[j] = *s;
    }
    free(ex_slots);
    ex_slots = ns;
    ex_nslots = nslots;
    ex_used = ex_count;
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
    ex_bytes -= victim->bytes;
    ex_count--;
    ex_stats.evictions++;
    victim->state = EX_TOMB;
    victim->t = NULL;
    victim->bytes = 0;
    return 0;
}

static void ex_budget_init(void) {
    if (ex_budget_set) return;
    ex_budget_set = 1;
    const char *s = getenv("FOLD8_GPU_EXPERT_MB");
    if (s && *s) ex_budget = strtoull(s, NULL, 10) << 20;
    else ex_budget = dev.gmem ? (uint64_t) dev.gmem / 2 : (uint64_t) 512 << 20;
    ex_stats.budget = ex_budget;
}

void gpu_expert_set_budget(uint64_t bytes) {
    ex_budget = bytes;
    ex_budget_set = 1;
    ex_stats.budget = bytes;
}

int gpu_expert_matvec(const void *w, uint32_t type, uint64_t n_in, uint64_t n_out,
                      const float *x, float *y) {
    if (!w || !x || !y || !n_in || !n_out) return -1;
    if (!expert_type_supported(type) || (n_in % block_elems(type)) != 0) return -1;
    if (dev_init() != 0) return -1;
    ex_budget_init();

    expert_slot *s = ex_find(w, type, n_in, n_out);
    if (s) {
        s->tick = ++ex_tick;
        ex_stats.hits++;
        return gpu_tensor_matvec(s->t, x, y);
    }
    ex_stats.misses++;

    uint64_t wbytes = (uint64_t) ((n_in / block_elems(type)) * block_bytes(type)) * n_out;
    gpu_tensor *t = tensor_create(w, type, n_in, n_out);
    if (!t) return -1;
    if (wbytes > ex_budget) {
        /* Larger than the whole budget: dispatch once without caching. */
        int rc = gpu_tensor_matvec(t, x, y);
        gpu_tensor_free(t);
        return rc;
    }
    while (ex_bytes + wbytes > ex_budget && ex_count > 0) {
        if (ex_evict_lru() != 0) break;
    }
    if (ex_reserve() != 0) { gpu_tensor_free(t); return -1; }

    size_t mask = ex_nslots - 1;
    size_t i = (size_t) ex_hash(w) & mask;
    expert_slot *slot = NULL;
    size_t tomb = SIZE_MAX;
    for (;;) {
        expert_slot *e = &ex_slots[i];
        if (e->state == EX_EMPTY) { slot = tomb != SIZE_MAX ? &ex_slots[tomb] : e; break; }
        if (e->state == EX_TOMB && tomb == SIZE_MAX) tomb = i;
        i = (i + 1) & mask;
    }
    if (slot->state == EX_EMPTY) ex_used++;
    slot->state = EX_USED;
    slot->key = w;
    slot->type = type;
    slot->n_in = n_in;
    slot->n_out = n_out;
    slot->bytes = wbytes;
    slot->tick = ++ex_tick;
    slot->t = t;
    ex_count++;
    ex_bytes += wbytes;
    ex_stats.bytes = ex_bytes;
    ex_stats.entries = ex_count;
    ex_stats.uploads++;
    return gpu_tensor_matvec(t, x, y);
}

void gpu_expert_flush(void) {
    if (!ex_slots) return;
    for (size_t i = 0; i < ex_nslots; i++)
        if (ex_slots[i].state == EX_USED) gpu_tensor_free(ex_slots[i].t);
    free(ex_slots);
    ex_slots = NULL;
    ex_nslots = ex_used = ex_count = 0;
    ex_bytes = 0;
    ex_stats.bytes = 0;
    ex_stats.entries = 0;
}

void gpu_expert_stats_get(gpu_expert_stats *out) {
    if (!out) return;
    *out = ex_stats;
    out->bytes = ex_bytes;
    out->entries = ex_count;
    out->budget = ex_budget;
}
