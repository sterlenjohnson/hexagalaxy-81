/* zc_bench.c - can the Adreno GPU compute routed experts straight out of the
 * CPU expert-cache arena (zero copy), and how fast is one multi-expert
 * dispatch? (2026-12-20)
 *
 * 1. mmap a 1 GiB anonymous region (like FOLD8_EC_ARENA), fill it with
 *    random IQ1_S expert gate/up matrices (512 x 2048 each).
 * 2. Wrap it once with clCreateBuffer(CL_MEM_USE_HOST_PTR).
 * 3. One kernel computes gate and up rows for K experts given byte offsets
 *    into the arena (silu(g)*u fused at the end), result read back.
 * 4. Check against the CPU dequant dot, after CPU rewrites of an expert
 *    (coherence), and time the round trip for K = 1..8.
 *
 * Build: clang -O2 -march=armv8.2-a+fp16+dotprod+i8mm -Isrc tools/gpu/zc_bench.c \
 *          src/quant.c -ldl -lm -o tools/gpu/out/zc_bench
 * Run:   OCL_ICD_VENDORS=tools/gpu/out/icd LD_LIBRARY_PATH=tools/gpu/out/icd tools/gpu/out/zc_bench
 */
#include "quant.h"
#include "quant_tables.h"
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

typedef int32_t cl_int; typedef uint32_t cl_uint; typedef uint64_t cl_ulong;
typedef cl_ulong cl_bitfield, cl_mem_flags, cl_device_type;
typedef void *cl_platform_id, *cl_device_id, *cl_context, *cl_command_queue,
             *cl_mem, *cl_program, *cl_kernel, *cl_event;
#define CL_MEM_READ_ONLY (1 << 2)
#define CL_MEM_USE_HOST_PTR (1 << 3)
#define CL_MEM_COPY_HOST_PTR (1 << 5)
#define CL_MEM_WRITE_ONLY (1 << 1)
#define CL_DEVICE_TYPE_GPU (1 << 2)
#define CL_PROGRAM_BUILD_LOG 0x1183

static struct {
    cl_int (*GetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
    cl_int (*GetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id *, cl_uint *);
    cl_context (*CreateContext)(void *, cl_uint, const cl_device_id *, void *, void *, cl_int *);
    cl_command_queue (*CreateCommandQueue)(cl_context, cl_device_id, cl_bitfield, cl_int *);
    cl_mem (*CreateBuffer)(cl_context, cl_mem_flags, size_t, void *, cl_int *);
    cl_program (*CreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *);
    cl_int (*BuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *, void *, void *);
    cl_int (*GetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void *, size_t *);
    cl_kernel (*CreateKernel)(cl_program, const char *, cl_int *);
    cl_int (*SetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
    cl_int (*EnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void *, cl_uint, const cl_event *, cl_event *);
    cl_int (*EnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void *, cl_uint, const cl_event *, cl_event *);
    cl_int (*EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *, cl_uint, const cl_event *, cl_event *);
    cl_int (*Finish)(cl_command_queue);
    cl_int (*Flush)(cl_command_queue);
    void *(*EnqueueMapBuffer)(cl_command_queue, cl_mem, cl_uint, cl_bitfield, size_t, size_t, cl_uint, const cl_event *, cl_event *, cl_int *);
} cl;
#define CL_MEM_ALLOC_HOST_PTR (1 << 4)

static const char *src =
"inline float h2f(ushort h) { return vload_half(0, (const __private half *)&h); }\n"
"#define LPR 16\n"
"__kernel void moe_gu_iq1s(__global const uchar *arena, __global const ulong *offs,\n"
"                          __global const float *x, __global float *hid,\n"
"                          const int n_in, const int n_ff, __global const char *grid) {\n"
"    const int lid = get_local_id(0);\n"
"    const int rg = lid / LPR, lane = lid % LPR;\n"
"    const int R = get_group_id(0) * (get_local_size(0) / LPR) + rg; /* expert*n_ff + row */\n"
"    const int e = R / n_ff, row = R % n_ff;\n"
"    __local float red[2][256];\n"
"    float ag = 0.0f, au = 0.0f;\n"
"    int nb = n_in >> 8, nsub = nb << 3;\n"
"    for (int m = 0; m < 2; m++) {\n"
"        const __global uchar *w = arena + offs[2 * e + m] + (size_t)row * (size_t)nb * 50u;\n"
"        float acc = 0.0f;\n"
"        for (int s = lane; s < nsub; s += LPR) {\n"
"            int b = s >> 3, ib = s & 7;\n"
"            const __global uchar *p = w + (size_t)b * 50u;\n"
"            float d = h2f((ushort)((uint)p[0] | ((uint)p[1] << 8)));\n"
"            uint h = (uint)p[34 + 2 * ib] | ((uint)p[35 + 2 * ib] << 8);\n"
"            float dl = d * (float)(2u * ((h >> 12) & 7u) + 1u);\n"
"            float delta = (h & 0x8000u) ? -0.125f : 0.125f;\n"
"            const __global float4 *xb = (const __global float4 *)(x + b * 256 + ib * 32);\n"
"            float sub = 0.0f, xs = 0.0f;\n"
"            for (int l = 0; l < 4; l++) {\n"
"                uint idx = (uint)p[2 + 4 * ib + l] | (((h >> (3 * l)) & 7u) << 8);\n"
"                char8 g = vload8(idx, grid);\n"
"                float4 x0 = xb[2 * l], x1 = xb[2 * l + 1];\n"
"                sub += dot(convert_float4(g.lo), x0) + dot(convert_float4(g.hi), x1);\n"
"                xs += dot(x0, (float4)(1.0f)) + dot(x1, (float4)(1.0f));\n"
"            }\n"
"            acc += dl * (sub + delta * xs);\n"
"        }\n"
"        if (m == 0) ag = acc; else au = acc;\n"
"    }\n"
"    red[0][lid] = ag; red[1][lid] = au;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (int o = LPR / 2; o > 0; o >>= 1) {\n"
"        if (lane < o) { red[0][lid] += red[0][lid + o]; red[1][lid] += red[1][lid + o]; }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    if (lane == 0) { float g = red[0][lid], u = red[1][lid]; hid[R] = g / (1.0f + exp(-g)) * u; }\n"
"}\n"
"#define LPR2 8\n"
"__kernel void moe_gu_iq1s_v2(__global const uchar *arena, __global const ulong *offs,\n"
"                          __global const float *x, __global float *hid,\n"
"                          const int n_in, const int n_ff, __constant ushort *g2) {\n"
"    const int lid = get_local_id(0);\n"
"    const int rg = lid / LPR2, lane = lid % LPR2;\n"
"    const int R = get_group_id(0) * (get_local_size(0) / LPR2) + rg;\n"
"    const int e = R / n_ff, row = R % n_ff;\n"
"    __local float red[2][256];\n"
"    int nb = n_in >> 8;\n"
"    float acc[2] = {0.0f, 0.0f};\n"
"    for (int b = lane; b < nb; b += LPR2) {\n"
"        const __global float4 *xb = (const __global float4 *)(x + b * 256);\n"
"        for (int m = 0; m < 2; m++) {\n"
"            const __global uchar *p = arena + offs[2 * e + m] + ((size_t)row * nb + b) * 50u;\n"
"            uchar16 qa = vload16(0, p), qb = vload16(0, p + 16), qc = vload16(0, p + 32);\n"
"            uchar2 qd = vload2(0, p + 48);\n"
"            uchar qs[32] = { qa.s2, qa.s3, qa.s4, qa.s5, qa.s6, qa.s7, qa.s8, qa.s9, qa.sa, qa.sb, qa.sc, qa.sd, qa.se, qa.sf,\n"
"                             qb.s0, qb.s1, qb.s2, qb.s3, qb.s4, qb.s5, qb.s6, qb.s7, qb.s8, qb.s9, qb.sa, qb.sb, qb.sc, qb.sd, qb.se, qb.sf,\n"
"                             qc.s0, qc.s1 };\n"
"            ushort qh[8] = { (ushort)(qc.s2 | (qc.s3 << 8)), (ushort)(qc.s4 | (qc.s5 << 8)), (ushort)(qc.s6 | (qc.s7 << 8)),\n"
"                             (ushort)(qc.s8 | (qc.s9 << 8)), (ushort)(qc.sa | (qc.sb << 8)), (ushort)(qc.sc | (qc.sd << 8)),\n"
"                             (ushort)(qc.se | (qc.sf << 8)), (ushort)(qd.s0 | (qd.s1 << 8)) };\n"
"            float d = h2f((ushort)(qa.s0 | (qa.s1 << 8)));\n"
"            float a = 0.0f;\n"
"            for (int ib = 0; ib < 8; ib++) {\n"
"                uint h = qh[ib];\n"
"                float dl = d * (float)(2u * ((h >> 12) & 7u) + 1u);\n"
"                float delta = (h & 0x8000u) ? -0.125f : 0.125f;\n"
"                float sub = 0.0f, xs = 0.0f;\n"
"                for (int l = 0; l < 4; l++) {\n"
"                    uint g = g2[(uint)qs[4 * ib + l] | (((h >> (3 * l)) & 7u) << 8)];\n"
"                    float4 w0 = (float4)((float)(g & 3u), (float)((g >> 2) & 3u), (float)((g >> 4) & 3u), (float)((g >> 6) & 3u)) - 1.0f;\n"
"                    float4 w1 = (float4)((float)((g >> 8) & 3u), (float)((g >> 10) & 3u), (float)((g >> 12) & 3u), (float)((g >> 14) & 3u)) - 1.0f;\n"
"                    float4 x0 = xb[ib * 8 + 2 * l], x1 = xb[ib * 8 + 2 * l + 1];\n"
"                    sub += dot(w0, x0) + dot(w1, x1);\n"
"                    xs += dot(x0 + x1, (float4)(1.0f));\n"
"                }\n"
"                a += dl * (sub + delta * xs);\n"
"            }\n"
"            acc[m] += a;\n"
"        }\n"
"    }\n"
"    red[0][lid] = acc[0]; red[1][lid] = acc[1];\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (int o = LPR2 / 2; o > 0; o >>= 1) {\n"
"        if (lane < o) { red[0][lid] += red[0][lid + o]; red[1][lid] += red[1][lid + o]; }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    if (lane == 0) { float g = red[0][lid], u = red[1][lid]; hid[R] = g / (1.0f + exp(-g)) * u; }\n"
"}\n"
"__kernel void moe_gu_iq1s_v3(__global const uchar *arena, __global const ulong *offs,\n"
"                          __global const float *x, __global float *hid,\n"
"                          const int n_in, const int n_ff, __global const ushort *g2g) {\n"
"    __local ushort g2[2048];\n"
"    for (int t = get_local_id(0); t < 2048; t += get_local_size(0)) g2[t] = g2g[t];\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    const int lid = get_local_id(0);\n"
"    const int rg = lid / LPR2, lane = lid % LPR2;\n"
"    const int R = get_group_id(0) * (get_local_size(0) / LPR2) + rg;\n"
"    const int e = R / n_ff, row = R % n_ff;\n"
"    __local float red[2][256];\n"
"    int nb = n_in >> 8;\n"
"    float acc[2] = {0.0f, 0.0f};\n"
"    for (int b = lane; b < nb; b += LPR2) {\n"
"        const __global float4 *xb = (const __global float4 *)(x + b * 256);\n"
"        for (int m = 0; m < 2; m++) {\n"
"            const __global uchar *p = arena + offs[2 * e + m] + ((size_t)row * nb + b) * 50u;\n"
"            uchar16 qa = vload16(0, p), qb = vload16(0, p + 16), qc = vload16(0, p + 32);\n"
"            uchar2 qd = vload2(0, p + 48);\n"
"            uchar qs[32] = { qa.s2, qa.s3, qa.s4, qa.s5, qa.s6, qa.s7, qa.s8, qa.s9, qa.sa, qa.sb, qa.sc, qa.sd, qa.se, qa.sf,\n"
"                             qb.s0, qb.s1, qb.s2, qb.s3, qb.s4, qb.s5, qb.s6, qb.s7, qb.s8, qb.s9, qb.sa, qb.sb, qb.sc, qb.sd, qb.se, qb.sf,\n"
"                             qc.s0, qc.s1 };\n"
"            ushort qh[8] = { (ushort)(qc.s2 | (qc.s3 << 8)), (ushort)(qc.s4 | (qc.s5 << 8)), (ushort)(qc.s6 | (qc.s7 << 8)),\n"
"                             (ushort)(qc.s8 | (qc.s9 << 8)), (ushort)(qc.sa | (qc.sb << 8)), (ushort)(qc.sc | (qc.sd << 8)),\n"
"                             (ushort)(qc.se | (qc.sf << 8)), (ushort)(qd.s0 | (qd.s1 << 8)) };\n"
"            float d = h2f((ushort)(qa.s0 | (qa.s1 << 8)));\n"
"            float a = 0.0f;\n"
"            for (int ib = 0; ib < 8; ib++) {\n"
"                uint h = qh[ib];\n"
"                float dl = d * (float)(2u * ((h >> 12) & 7u) + 1u);\n"
"                float delta = (h & 0x8000u) ? -0.125f : 0.125f;\n"
"                float sub = 0.0f, xs = 0.0f;\n"
"                for (int l = 0; l < 4; l++) {\n"
"                    uint g = g2[(uint)qs[4 * ib + l] | (((h >> (3 * l)) & 7u) << 8)];\n"
"                    float4 w0 = (float4)((float)(g & 3u), (float)((g >> 2) & 3u), (float)((g >> 4) & 3u), (float)((g >> 6) & 3u)) - 1.0f;\n"
"                    float4 w1 = (float4)((float)((g >> 8) & 3u), (float)((g >> 10) & 3u), (float)((g >> 12) & 3u), (float)((g >> 14) & 3u)) - 1.0f;\n"
"                    float4 x0 = xb[ib * 8 + 2 * l], x1 = xb[ib * 8 + 2 * l + 1];\n"
"                    sub += dot(w0, x0) + dot(w1, x1);\n"
"                    xs += dot(x0 + x1, (float4)(1.0f));\n"
"                }\n"
"                a += dl * (sub + delta * xs);\n"
"            }\n"
"            acc[m] += a;\n"
"        }\n"
"    }\n"
"    red[0][lid] = acc[0]; red[1][lid] = acc[1];\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (int o = LPR2 / 2; o > 0; o >>= 1) {\n"
"        if (lane < o) { red[0][lid] += red[0][lid + o]; red[1][lid] += red[1][lid + o]; }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    if (lane == 0) { float g = red[0][lid], u = red[1][lid]; hid[R] = g / (1.0f + exp(-g)) * u; }\n"
"}\n"

"/* v4: 64 lanes = 64 sub-blocks of a 2048-wide row; x slice in registers,\n"
" * each lane walks RPW rows (gate rows then up rows of one expert slice),\n"
" * partials in local memory, then lane r reduces row r. */\n"
"#define RPW 64\n"
"__kernel void moe_gu_iq1s_v4(__global const uchar *arena, __global const ulong *offs,\n"
"                          __global const float *x, __global float *hid,\n"
"                          const int n_in, const int n_ff, __global const char *grid) {\n"
"    const int lane = get_local_id(0);            /* sub-block 0..63 */\n"
"    const int rows_per_exp = n_ff / (RPW / 2);    /* WGs per expert */\n"
"    const int e = get_group_id(0) / rows_per_exp;\n"
"    const int r0 = (get_group_id(0) % rows_per_exp) * (RPW / 2);\n"
"    const int b = lane >> 3, ib = lane & 7, nb = n_in >> 8;\n"
"    __local float part[RPW][65];\n"
"    const __global float4 *xv = (const __global float4 *)(x + lane * 32);\n"
"    float4 xr[8];\n"
"    float xs = 0.0f;\n"
"    for (int i = 0; i < 8; i++) { xr[i] = xv[i]; xs += dot(xr[i], (float4)(1.0f)); }\n"
"    for (int rr = 0; rr < RPW; rr++) {\n"
"        int m = rr >= RPW / 2, row = r0 + (rr & (RPW / 2 - 1));\n"
"        const __global uchar *p = arena + offs[2 * e + m] + ((size_t)row * nb + b) * 50u;\n"
"        float d = vload_half(0, (const __global half *)0 + 0) * 0.0f;\n"
"        ushort dh = (ushort)((uint)p[0] | ((uint)p[1] << 8));\n"
"        d = vload_half(0, (const __private half *)&dh);\n"
"        uint h = (uint)p[34 + 2 * ib] | ((uint)p[35 + 2 * ib] << 8);\n"
"        uchar4 q = vload4(0, p + 2 + 4 * ib);\n"
"        float dl = d * (float)(2u * ((h >> 12) & 7u) + 1u);\n"
"        float delta = (h & 0x8000u) ? -0.125f : 0.125f;\n"
"        char8 g0 = vload8((uint)q.s0 | ((h & 7u) << 8), grid);\n"
"        char8 g1 = vload8((uint)q.s1 | (((h >> 3) & 7u) << 8), grid);\n"
"        char8 g2 = vload8((uint)q.s2 | (((h >> 6) & 7u) << 8), grid);\n"
"        char8 g3 = vload8((uint)q.s3 | (((h >> 9) & 7u) << 8), grid);\n"
"        float sub = dot(convert_float4(g0.lo), xr[0]) + dot(convert_float4(g0.hi), xr[1])\n"
"                  + dot(convert_float4(g1.lo), xr[2]) + dot(convert_float4(g1.hi), xr[3])\n"
"                  + dot(convert_float4(g2.lo), xr[4]) + dot(convert_float4(g2.hi), xr[5])\n"
"                  + dot(convert_float4(g3.lo), xr[6]) + dot(convert_float4(g3.hi), xr[7]);\n"
"        part[rr][lane] = dl * (sub + delta * xs);\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    float a = 0.0f;\n"
"    for (int i = 0; i < 64; i++) a += part[lane][i];\n"
"    part[lane][64] = a;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane < RPW / 2) { float g = part[lane][64], u = part[lane + RPW / 2][64];\n"
"        hid[e * n_ff + r0 + lane] = g / (1.0f + exp(-g)) * u; }\n"
"}\n";



static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static uint16_t f2h(float f) { __fp16 h = (__fp16)f; uint16_t u; memcpy(&u, &h, 2); return u; }

static void fill_expert(uint8_t *p, size_t bytes, int rows, int nb) {
    for (size_t i = 0; i < bytes; i++) p[i] = (uint8_t)rand();
    for (int r = 0; r < rows * nb; r++) {
        uint16_t h = f2h(0.005f + 0.01f * (float)rand() / (float)RAND_MAX);
        memcpy(p + (size_t)r * 50, &h, 2);
    }
}

static void cpu_ref(const uint8_t *arena, const uint64_t *offs, int K, const float *x,
                    int n_in, int n_ff, float *out) {
    size_t rb = (size_t)n_in / 256 * 50;
    float *wf = malloc(sizeof(float) * n_in);
    for (int e = 0; e < K; e++)
        for (int r = 0; r < n_ff; r++) {
            float gu[2];
            for (int m = 0; m < 2; m++) {
                q4_dequant_row(Q4_T_IQ1_S, arena + offs[2 * e + m] + r * rb, wf, n_in);
                double s = 0; for (int i = 0; i < n_in; i++) s += (double)wf[i] * x[i];
                gu[m] = (float)s;
            }
            out[e * n_ff + r] = gu[0] / (1.0f + expf(-gu[0])) * gu[1];
        }
    free(wf);
}

int main(void) {
    void *lib = dlopen("libOpenCL.so", RTLD_NOW);
    if (!lib) { printf("dlopen: %s\n", dlerror()); return 1; }
#define L(f, n) *(void **)&cl.f = dlsym(lib, n)
    L(GetPlatformIDs, "clGetPlatformIDs"); L(GetDeviceIDs, "clGetDeviceIDs");
    L(CreateContext, "clCreateContext"); L(CreateCommandQueue, "clCreateCommandQueue");
    L(CreateBuffer, "clCreateBuffer"); L(CreateProgramWithSource, "clCreateProgramWithSource");
    L(BuildProgram, "clBuildProgram"); L(GetProgramBuildInfo, "clGetProgramBuildInfo");
    L(CreateKernel, "clCreateKernel"); L(SetKernelArg, "clSetKernelArg");
    L(EnqueueWriteBuffer, "clEnqueueWriteBuffer"); L(EnqueueReadBuffer, "clEnqueueReadBuffer");
    L(EnqueueNDRangeKernel, "clEnqueueNDRangeKernel"); L(Finish, "clFinish"); L(Flush, "clFlush");
    L(EnqueueMapBuffer, "clEnqueueMapBuffer");
    cl_platform_id plat; cl_device_id dev; cl_int err;
    cl.GetPlatformIDs(1, &plat, NULL);
    cl.GetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &dev, NULL);
    cl_context ctx = cl.CreateContext(NULL, 1, &dev, NULL, NULL, &err);
    cl_command_queue q = cl.CreateCommandQueue(ctx, dev, 0, &err);
    cl_program prog = cl.CreateProgramWithSource(ctx, 1, &src, NULL, &err);
    if (cl.BuildProgram(prog, 1, &dev, "-cl-std=CL3.0 -cl-fast-relaxed-math", NULL, NULL)) {
        char log[8192]; cl.GetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
        printf("build failed:\n%s\n", log); return 1;
    }
    int kv = getenv("ZC_K") ? atoi(getenv("ZC_K")) : 2;
    cl_kernel k = cl.CreateKernel(prog, kv == 4 ? "moe_gu_iq1s_v4" : kv == 3 ? "moe_gu_iq1s_v3" : kv == 2 ? "moe_gu_iq1s_v2" : "moe_gu_iq1s", &err);
    if (err) { printf("kernel err %d\n", err); return 1; }

    const int n_in = 2048, n_ff = 512, nb = n_in / 256;
    const size_t mat = (size_t)n_ff * nb * 50; /* 204800 B */
    const size_t AR = (size_t)1 << 30;
    /* ZC_MODE=0: USE_HOST_PTR over an mmap arena (copies on this driver);
     * ZC_MODE=1: driver-allocated ALLOC_HOST_PTR buffer, mapped once and
     * kept mapped; the CPU writes experts through the mapping. */
    int mode = getenv("ZC_MODE") ? atoi(getenv("ZC_MODE")) : 1;
    uint8_t *arena; cl_mem abuf; double t0 = now();
    if (mode == 0) {
        arena = mmap(NULL, AR, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        abuf = cl.CreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_USE_HOST_PTR, AR, arena, &err);
    } else {
        abuf = cl.CreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_ALLOC_HOST_PTR, AR, NULL, &err);
        if (err) { printf("ALLOC_HOST_PTR create err=%d\n", err); return 1; }
        arena = cl.EnqueueMapBuffer(q, abuf, 1, 3, 0, AR, 0, NULL, NULL, &err);
    }
    printf("mode %d arena 1 GiB: err=%d, %.2f ms, ptr %p\n", mode, err, (now() - t0) * 1e3, (void *)arena);
    if (err || !arena) return 1;
    enum { NE = 64 };
    uint64_t pool[2 * NE];
    for (int i = 0; i < 2 * NE; i++) {
        pool[i] = ((uint64_t)(rand() % (int)(AR / (2 * mat) - 1)) * 2 * mat + (uint64_t)(i & 1) * mat) & ~(uint64_t)63;
        fill_expert(arena + pool[i], mat, n_ff, nb);
    }
    static uint16_t g2[2048];
    for (int i = 0; i < 2048; i++) { uint16_t v = 0; for (int j = 0; j < 8; j++) v |= (uint16_t)((iq1s_grid_bytes[i][j] + 1) & 3) << (2 * j); g2[i] = v; }
    cl_mem gbuf = (kv == 2 || kv == 3) ? cl.CreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof g2, g2, &err)
                          : cl.CreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(iq1s_grid_bytes), (void *)iq1s_grid_bytes, &err);
    cl_mem obuf = cl.CreateBuffer(ctx, CL_MEM_READ_ONLY, 16 * 8, NULL, &err);
    cl_mem xbuf = cl.CreateBuffer(ctx, CL_MEM_READ_ONLY, 4 * n_in, NULL, &err);
    cl_mem hbuf = cl.CreateBuffer(ctx, CL_MEM_WRITE_ONLY, 4 * 8 * n_ff, NULL, &err);
    float x[2048], hid[8 * 512], ref[8 * 512];
    for (int i = 0; i < n_in; i++) x[i] = (float)rand() / (float)RAND_MAX - 0.5f;

    if (getenv("ZC_LOOP")) {
        /* background GPU load: K=4 dispatches, 50 per sync, no CPU checks */
        uint64_t offs[8]; for (int e = 0; e < 4; e++) { offs[2 * e] = pool[2 * e]; offs[2 * e + 1] = pool[2 * e + 1]; }
        cl.EnqueueWriteBuffer(q, obuf, 1, 0, 64, offs, 0, NULL, NULL);
        cl.EnqueueWriteBuffer(q, xbuf, 1, 0, 4 * n_in, x, 0, NULL, NULL);
        int ni = n_in, nf = n_ff;
        cl.SetKernelArg(k, 0, sizeof(cl_mem), &abuf); cl.SetKernelArg(k, 1, sizeof(cl_mem), &obuf);
        cl.SetKernelArg(k, 2, sizeof(cl_mem), &xbuf); cl.SetKernelArg(k, 3, sizeof(cl_mem), &hbuf);
        cl.SetKernelArg(k, 4, 4, &ni); cl.SetKernelArg(k, 5, 4, &nf); cl.SetKernelArg(k, 6, sizeof(cl_mem), &gbuf);
        size_t local = kv == 4 ? 64 : 256, global = kv == 4 ? (size_t)4 * (n_ff / 32) * 64 : (size_t)4 * n_ff * 16;
        double t_end = now() + atof(getenv("ZC_LOOP")); long n = 0;
        while (now() < t_end) {
            for (int i = 0; i < 50; i++) cl.EnqueueNDRangeKernel(q, k, 1, NULL, &global, &local, 0, NULL, NULL);
            cl.Flush(q); usleep(getenv("ZC_SLEEP_US") ? atoi(getenv("ZC_SLEEP_US")) : 9000); cl.Finish(q); n += 50;
        }
        printf("loop: %ld kernels\n", n);
        return 0;
    }
    for (int K = 1; K <= 8; K *= 2) {
        double best = 1e9, sum = 0; int reps = 200; double maxerr = 0, err_pre = 0;
        for (int it = 0; it < reps; it++) {
            uint64_t offs[16];
            for (int e = 0; e < K; e++) { int j = rand() % NE; offs[2 * e] = pool[2 * j]; offs[2 * e + 1] = pool[2 * j + 1]; }
            if (it == reps - 1) {
                /* coherence: CPU rewrites the chosen experts after buffer creation */
                for (int e = 0; e < K; e++) fill_expert(arena + offs[2 * e], mat, n_ff, nb);
            }
            double a = now();
            cl.EnqueueWriteBuffer(q, obuf, 0, 0, 16 * K, offs, 0, NULL, NULL);
            cl.EnqueueWriteBuffer(q, xbuf, 0, 0, 4 * n_in, x, 0, NULL, NULL);
            int ni = n_in, nf = n_ff;
            cl.SetKernelArg(k, 0, sizeof(cl_mem), &abuf); cl.SetKernelArg(k, 1, sizeof(cl_mem), &obuf);
            cl.SetKernelArg(k, 2, sizeof(cl_mem), &xbuf); cl.SetKernelArg(k, 3, sizeof(cl_mem), &hbuf);
            cl.SetKernelArg(k, 4, 4, &ni); cl.SetKernelArg(k, 5, 4, &nf); cl.SetKernelArg(k, 6, sizeof(cl_mem), &gbuf);
            size_t local = kv == 4 ? 64 : 256;
            size_t global = kv == 4 ? (size_t)K * (n_ff / 32) * 64 : (size_t)K * n_ff * (kv >= 2 ? 8 : 16);
            static int inner = -1; if (inner < 0) inner = getenv("ZC_REP") ? atoi(getenv("ZC_REP")) : 1;
            for (int ii = 0; ii < inner; ii++)
                cl.EnqueueNDRangeKernel(q, k, 1, NULL, &global, &local, 0, NULL, NULL);
            cl.EnqueueReadBuffer(q, hbuf, 1, 0, 4 * K * n_ff, hid, 0, NULL, NULL);
            double dt = now() - a;
            if (it >= 5) { sum += dt; if (dt < best) best = dt; }
            if (it == 3 || it == reps - 1) {
                cpu_ref(arena, offs, K, x, n_in, n_ff, ref);
                for (int i = 0; i < K * n_ff; i++) {
                    double e = fabs(hid[i] - ref[i]) / (fabs(ref[i]) + 1e-3);
                    if (e > maxerr) maxerr = e;
                }
                if (it == 3) err_pre = maxerr;
            }
        }
        double mb = 2.0 * mat * K / 1e6;
        printf("K=%d experts gate+up: %.2f MB  mean %.3f ms  best %.3f ms  (%.1f GB/s best)  err before rewrite %.2e, after %.2e%s\n",
               K, mb, sum / (reps - 5) * 1e3, best * 1e3, mb / 1e3 / best, err_pre, maxerr,
               maxerr < 1e-3 ? "" : "  <-- MISMATCH");
    }
    return 0;
}
