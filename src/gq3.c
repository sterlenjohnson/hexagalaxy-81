/* gq3.c - whole-token Qwen3 decode on the Adreno GPU (see gq3.h).
 *
 * Design (from tools/gpu/gpu_dot_bench.c, 2026-12-22): a Q8_0 matvec
 * reaches ~68 GB/s on the Adreno 840 when lanes of a work-group read
 * consecutive 16-byte chunks of one row (vs ~20 GB/s with a row per
 * work-item); native int8 dot vs emulated MACs is a wash. So weights are
 * repacked once into qs[rows][n] int8 + d[rows][n/32] half, activations are
 * quantized to int8 per 32 on the GPU exactly like quantize_row_q8_0
 * (amax/127, round-to-nearest-even), and the token's ~13 kernels/layer
 * are recorded once (cl_qcom_recordable_queues) and replayed per token;
 * the position/token come from a small parameter buffer written before
 * each replay. KV cache and the residual stream live on the GPU.
 * FOLD8_GQ3_REC=0 enqueues the kernels directly instead (A/B arm).
 */
#include "gq3.h"
#include "gguf.h"
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef int cl_int;
typedef unsigned int cl_uint;
typedef unsigned long long cl_bitfield;
typedef void *cl_platform_id, *cl_device_id, *cl_context, *cl_command_queue,
             *cl_program, *cl_kernel, *cl_mem, *cl_event, *cl_recording_qcom;

#define CL_DEVICE_TYPE_GPU (1ull << 2)
#define CL_PROGRAM_BUILD_LOG 0x1183
#define CL_MEM_READ_WRITE 0x1
#define CL_MEM_READ_ONLY 0x4
#define CL_MEM_COPY_HOST_PTR 0x20
#define CL_QUEUE_RECORDABLE_QCOM (1u << 30)

static struct {
    void *lib;
    cl_int (*GetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
    cl_int (*GetDeviceIDs)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id *, cl_uint *);
    cl_context (*CreateContext)(const void *, cl_uint, const cl_device_id *, void *, void *, cl_int *);
    cl_command_queue (*CreateCommandQueue)(cl_context, cl_device_id, cl_bitfield, cl_int *);
    cl_program (*CreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *);
    cl_int (*BuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *, void *, void *);
    cl_int (*GetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void *, size_t *);
    cl_kernel (*CreateKernel)(cl_program, const char *, cl_int *);
    cl_mem (*CreateBuffer)(cl_context, cl_bitfield, size_t, void *, cl_int *);
    cl_int (*SetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
    cl_int (*EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *,
                                   const size_t *, cl_uint, const cl_event *, cl_event *);
    cl_int (*EnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void *,
                                 cl_uint, const cl_event *, cl_event *);
    cl_int (*EnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void *,
                                cl_uint, const cl_event *, cl_event *);
    cl_int (*Finish)(cl_command_queue);
    cl_mem (*CreateSubBuffer)(cl_mem, cl_bitfield, cl_uint, const void *, cl_int *);
    cl_int (*GetEventProfilingInfo)(cl_event, cl_uint, size_t, void *, size_t *);
    cl_int (*ReleaseEvent)(cl_event);
    void *(*GetExtAddr)(cl_platform_id, const char *);
    cl_recording_qcom (*NewRecording)(cl_command_queue, cl_int *);
    cl_int (*EndRecording)(cl_recording_qcom);
    cl_int (*EnqueueRecording)(cl_command_queue, cl_recording_qcom, size_t, const void *, size_t,
                               const void *, size_t, const void *, size_t, const void *,
                               cl_uint, const cl_event *, cl_event *);
} cl;

static const char *KSRC =
"#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
"#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable\n"
"#ifndef LPR\n#define LPR 64\n#endif\n"
"#ifndef LPRD\n#define LPRD 16\n#endif\n"
"inline int dot16(uint4 a, uint4 b) {\n"
"  int s = dot_acc_sat_4x8packed_ss_int(a.x, b.x, 0);\n"
"  s = dot_acc_sat_4x8packed_ss_int(a.y, b.y, s);\n"
"  s = dot_acc_sat_4x8packed_ss_int(a.z, b.z, s);\n"
"  return dot_acc_sat_4x8packed_ss_int(a.w, b.w, s);\n"
"}\n"
/* quantize 32 floats like quantize_row_q8_0 */
"inline void q32(const float *v, __global char *q, __global float *d) {\n"
"  float amax = 0.0f; for (int j = 0; j < 32; j++) amax = fmax(amax, fabs(v[j]));\n"
"  float dd = amax / 127.0f, id = dd > 0.0f ? 1.0f / dd : 0.0f; *d = dd;\n"
"  for (int j = 0; j < 32; j++) q[j] = convert_char_sat_rte(v[j] * id);\n"
"}\n"
/* whole-group rmsnorm(x)*w -> int8 blocks; L lanes, red[] >= L floats */
"inline void norm_q(__global const float *x, __global const float *w, __global char *yq,\n"
"                   __global float *yd, int n, float eps, __local float *red, int l, int L) {\n"
"  float ss = 0.0f; for (int i = l; i < n; i += L) { float v = x[i]; ss += v * v; }\n"
"  red[l] = ss; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int k = L / 2; k > 0; k >>= 1) { if (l < k) red[l] += red[l + k]; barrier(CLK_LOCAL_MEM_FENCE); }\n"
"  float s = 1.0f / sqrt(red[0] / (float)n + eps);\n"
"  for (int b = l; b < n / 32; b += L) {\n"
"    float v[32]; for (int j = 0; j < 32; j++) v[j] = x[b * 32 + j] * s * w[b * 32 + j];\n"
"    q32(v, yq + b * 32, yd + b);\n"
"  }\n"
"}\n"
/* after a residual matvec: the last work-group to finish normalises x for the next matvec */
"inline void last_norm(volatile __global int *cnt, int nwg, __global const float *x,\n"
"                      __global const float *w, __global char *yq, __global float *yd, int n, float eps,\n"
"                      __local float *red, __local int *flag, int l, int L) {\n"
"  barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);\n"
"  if (l == 0) { mem_fence(CLK_GLOBAL_MEM_FENCE); *flag = atomic_inc(cnt) == nwg - 1; }\n"
"  barrier(CLK_LOCAL_MEM_FENCE);\n"
"  if (*flag) { mem_fence(CLK_GLOBAL_MEM_FENCE); norm_q(x, w, yq, yd, n, eps, red, l, L); if (l == 0) *cnt = 0; }\n"
"}\n"
/* embedding + layer-0 attn norm, one work-group of 256 */
"__kernel void emb_norm(__global const char *qs, __global const half *d, __global const int *prm,\n"
"                       __global float *x, __global const float *w, __global char *yq, __global float *yd,\n"
"                       int n, float eps) {\n"
"  __local float red[256]; int l = get_local_id(0); size_t t = (size_t)prm[1];\n"
"  for (int i = l; i < n; i += 256) x[i] = (float)qs[t * n + i] * vload_half(t * (n / 32) + i / 32, d);\n"
"  barrier(CLK_GLOBAL_MEM_FENCE);\n"
"  norm_q(x, w, yq, yd, n, eps, red, l, 256);\n"
"}\n"
/* Q8_0 x int8 matvec: 64 lanes = (64/LPR) rows x LPR lanes; optional residual add + last-WG norm */
"__kernel __attribute__((reqd_work_group_size(64, 1, 1)))\n"
"void mv_q8(__global const uint4 *qs, __global const half *d, __global const uint4 *xq,\n"
"           __global const float *xd, __global float *y, int n, int rows, int acc,\n"
"           volatile __global int *cnt, __global const float *nw, __global char *nq, __global float *nd,\n"
"           float eps, int donorm) {\n"
"  __local float red[64]; __local int flag;\n"
"  const int RPW = 64 / LPR;\n"
"  int l = get_local_id(0), lane = l % LPR, r = get_group_id(0) * RPW + l / LPR;\n"
"  int nc = n >> 4; float s = 0.0f;\n"
"  if (r < rows) {\n"
"    __global const uint4 *a = qs + (size_t)r * nc; size_t db = (size_t)r * (n >> 5);\n"
"    for (int c = lane; c < nc; c += LPR)\n"
"      s += (float)dot16(a[c], xq[c]) * (vload_half(db + (c >> 1), d) * xd[c >> 1]);\n"
"  }\n"
"  red[l] = s; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int k = LPR / 2; k > 0; k >>= 1) { if (lane < k) red[l] += red[l + k]; barrier(CLK_LOCAL_MEM_FENCE); }\n"
"  if (lane == 0 && r < rows) { if (acc) y[r] += red[l]; else y[r] = red[l]; }\n"
"  if (donorm) last_norm(cnt, get_num_groups(0), y, nw, nq, nd, rows, eps, red, &flag, l, 64);\n"
"}\n"
/* gate|up interleaved (row 2r = gate r, 2r+1 = up r), 32 lanes per row: ff[r] = silu(g) * u */
"__kernel __attribute__((reqd_work_group_size(64, 1, 1)))\n"
"void mv_gu(__global const uint4 *qs, __global const half *d, __global const uint4 *xq,\n"
"           __global const float *xd, __global float *ff, int n, int nff) {\n"
"  __local float red[64];\n"
"  int l = get_local_id(0), lane = l & 31, rr = get_group_id(0) * 2 + (l >> 5);\n"
"  int nc = n >> 4; float s = 0.0f;\n"
"  __global const uint4 *a = qs + (size_t)rr * nc; size_t db = (size_t)rr * (n >> 5);\n"
"  for (int c = lane; c < nc; c += 32)\n"
"    s += (float)dot16(a[c], xq[c]) * (vload_half(db + (c >> 1), d) * xd[c >> 1]);\n"
"  red[l] = s; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int k = 16; k > 0; k >>= 1) { if (lane < k) red[l] += red[l + k]; barrier(CLK_LOCAL_MEM_FENCE); }\n"
"  if (l == 0) { float g = red[0], u = red[32]; ff[get_group_id(0)] = g / (1.0f + exp(-g)) * u; }\n"
"}\n"
/* Q8_0 x f32-activation matvec (down proj): residual add + last-WG norm */
"__kernel __attribute__((reqd_work_group_size(64, 1, 1)))\n"
"void mv_f32(__global const uint4 *qs, __global const half *d, __global const float *x,\n"
"            __global float *y, int n, int rows,\n"
"            volatile __global int *cnt, __global const float *nw, __global char *nq, __global float *nd,\n"
"            float eps) {\n"
"  __local float red[64]; __local int flag;\n"
"  const int RPW = 64 / LPRD;\n"
"  int l = get_local_id(0), lane = l % LPRD, r = get_group_id(0) * RPW + l / LPRD;\n"
"  int nc = n >> 4; float s = 0.0f;\n"
"  if (r < rows) {\n"
"    __global const uint4 *a = qs + (size_t)r * nc; size_t db = (size_t)r * (n >> 5);\n"
"    for (int c = lane; c < nc; c += LPRD) {\n"
"      float16 wf = convert_float16(as_char16(a[c])); float16 xf = vload16(c, x);\n"
"      float p = dot(wf.s0123, xf.s0123) + dot(wf.s4567, xf.s4567) + dot(wf.s89ab, xf.s89ab) + dot(wf.scdef, xf.scdef);\n"
"      s += p * vload_half(db + (c >> 1), d);\n"
"    }\n"
"  }\n"
"  red[l] = s; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int k = LPRD / 2; k > 0; k >>= 1) { if (lane < k) red[l] += red[l + k]; barrier(CLK_LOCAL_MEM_FENCE); }\n"
"  if (lane == 0 && r < rows) y[r] += red[l];\n"
"  last_norm(cnt, get_num_groups(0), y, nw, nq, nd, rows, eps, red, &flag, l, 64);\n"
"}\n"
/* q head norm+rope, its kv head's norm+rope+cache store, then attention; output quantized.
   One work-group (128 lanes) per q head; head_dim D <= 256. */
"__kernel __attribute__((reqd_work_group_size(128, 1, 1)))\n"
"void attn_rope(__global const float *qkv, __global const float *wq, __global const float *wk,\n"
"              __global const float *cs, __global const float *sn, __global half *kc, __global half *vc,\n"
"              __global char *oq, __global float *od, __global const int *prm, int nh, int nkv, int D,\n"
"              int Q, int KV, int layer, int n_ctx, float eps, float scale) {\n"
"  __local float qv[256]; __local float sc[4096]; __local float red[128];\n"
"  int h = get_group_id(0), l = get_local_id(0), L = 128, hd = D / 2;\n"
"  int pos = prm[0], npos = pos + 1, kvh = h / (nh / nkv);\n"
"  size_t base = (size_t)layer * n_ctx * KV + (size_t)kvh * D;\n"
"  for (int pass = 0; pass < 2; pass++) {\n"
"    __global const float *src = pass == 0 ? qkv + h * D : qkv + Q + kvh * D;\n"
"    __global const float *w = pass == 0 ? wq : wk;\n"
"    float x1 = 0.0f, x2 = 0.0f;\n"
"    if (l < hd) { x1 = src[l]; x2 = src[l + hd]; }\n"
"    red[l] = x1 * x1 + x2 * x2; barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (int k = L / 2; k > 0; k >>= 1) { if (l < k) red[l] += red[l + k]; barrier(CLK_LOCAL_MEM_FENCE); }\n"
"    float s = 1.0f / sqrt(red[0] / (float)D + eps);\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (l < hd) {\n"
"      x1 = x1 * s * w[l]; x2 = x2 * s * w[l + hd];\n"
"      float c = cs[pos * hd + l], sv = sn[pos * hd + l];\n"
"      float o1 = x1 * c - x2 * sv, o2 = x2 * c + x1 * sv;\n"
"      if (pass == 0) { qv[l] = o1; qv[l + hd] = o2; }\n"
"      else {\n"
"        size_t off = base + (size_t)pos * KV;\n"
"        vstore_half_rte(o1, off + l, kc); vstore_half_rte(o2, off + l + hd, kc);\n"
"        __global const float *v = qkv + Q + KV + kvh * D;\n"
"        vstore_half_rte(v[l], off + l, vc); vstore_half_rte(v[l + hd], off + l + hd, vc);\n"
"      }\n"
"    }\n"
"  }\n"
"  barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE);\n"
"  float mx = -INFINITY;\n"
"  for (int p = l; p < npos; p += L) {\n"
"    size_t o = base + (size_t)p * KV; float s = 0.0f;\n"
"    for (int dd = 0; dd < D; dd += 8) {\n"
"      float8 kk = vload_half8(0, kc + o + dd);\n"
"      s += kk.s0 * qv[dd] + kk.s1 * qv[dd + 1] + kk.s2 * qv[dd + 2] + kk.s3 * qv[dd + 3]\n"
"         + kk.s4 * qv[dd + 4] + kk.s5 * qv[dd + 5] + kk.s6 * qv[dd + 6] + kk.s7 * qv[dd + 7];\n"
"    }\n"
"    s *= scale; sc[p] = s; mx = fmax(mx, s);\n"
"  }\n"
"  red[l] = mx; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int k = L / 2; k > 0; k >>= 1) { if (l < k) red[l] = fmax(red[l], red[l + k]); barrier(CLK_LOCAL_MEM_FENCE); }\n"
"  mx = red[0]; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  float sum = 0.0f;\n"
"  for (int p = l; p < npos; p += L) { float e = exp(sc[p] - mx); sc[p] = e; sum += e; }\n"
"  red[l] = sum; barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int k = L / 2; k > 0; k >>= 1) { if (l < k) red[l] += red[l + k]; barrier(CLK_LOCAL_MEM_FENCE); }\n"
"  float inv = 1.0f / red[0];\n"
"  barrier(CLK_LOCAL_MEM_FENCE);\n"
"  for (int dd = l; dd < D; dd += L) {\n"
"    float a = 0.0f; size_t o = base + dd;\n"
"    for (int p = 0; p < npos; p++) a += sc[p] * vload_half(o + (size_t)p * KV, vc);\n"
"    qv[dd] = a * inv;\n"
"  }\n"
"  barrier(CLK_LOCAL_MEM_FENCE);\n"
"  if (l < D / 32) { float v[32]; for (int j = 0; j < 32; j++) v[j] = qv[l * 32 + j];\n"
"    q32(v, oq + h * D + l * 32, od + (h * D) / 32 + l); }\n"
"}\n";

typedef struct { cl_mem qs, d; int n, rows; } gq_w;
typedef struct { gq_w qkv, o, gu, down; cl_mem an, fn, qn, kn; } gq_layer;  /* gu: gate/up rows interleaved */

static struct {
    int tried, ok, rec_on, lpr, lprd;
    qwen_model *m;
    cl_platform_id plat; cl_device_id dev; cl_context ctx;
    cl_command_queue q, rq;
    cl_program prog;
    cl_kernel k_emb, k_mv, k_gu, k_f32, k_attn;
    gq_layer *L; gq_w emb; cl_mem onorm, cs, sn;
    cl_mem x, xq, xd, qb, ff, logits, kc, vc, prm, cnt;
    cl_recording_qcom rec;
    int gpu_pos;   /* GPU KV rows valid for positions < gpu_pos */
    int cpu_pos;   /* CPU KV rows valid for positions < cpu_pos (after a GPU decode) */
    double t_sum; int n_tok;
} G;

static double nowd(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static int load_cl(void) {
    cl.lib = dlopen("libOpenCL.so", RTLD_NOW | RTLD_LOCAL);
    if (!cl.lib) { fprintf(stderr, "gq3: dlopen libOpenCL.so: %s\n", dlerror()); return -1; }
#define S(f, n) do { *(void **)&cl.f = dlsym(cl.lib, n); if (!cl.f) { fprintf(stderr, "gq3: missing %s\n", n); return -1; } } while (0)
    S(GetPlatformIDs, "clGetPlatformIDs"); S(GetDeviceIDs, "clGetDeviceIDs");
    S(CreateContext, "clCreateContext"); S(CreateCommandQueue, "clCreateCommandQueue");
    S(CreateProgramWithSource, "clCreateProgramWithSource"); S(BuildProgram, "clBuildProgram");
    S(GetProgramBuildInfo, "clGetProgramBuildInfo"); S(CreateKernel, "clCreateKernel");
    S(CreateBuffer, "clCreateBuffer"); S(SetKernelArg, "clSetKernelArg");
    S(EnqueueNDRangeKernel, "clEnqueueNDRangeKernel"); S(EnqueueWriteBuffer, "clEnqueueWriteBuffer");
    S(EnqueueReadBuffer, "clEnqueueReadBuffer"); S(Finish, "clFinish");
    S(GetExtAddr, "clGetExtensionFunctionAddressForPlatform");
    S(CreateSubBuffer, "clCreateSubBuffer");
    S(GetEventProfilingInfo, "clGetEventProfilingInfo"); S(ReleaseEvent, "clReleaseEvent");
#undef S
    return 0;
}

static cl_mem buf(size_t bytes, const void *src) {
    cl_int e;
    cl_mem b = cl.CreateBuffer(G.ctx, src ? (CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR) : CL_MEM_READ_WRITE,
                               bytes, (void *)src, &e);
    if (e) { fprintf(stderr, "gq3: buffer %zu B failed (%d)\n", bytes, e); return NULL; }
    return b;
}

/* Q8_0 block = fp16 d + 32 int8 -> qs[rows][n], d[rows][n/32]; the given
 * tensors (same n) are stacked row-wise into one matrix */
static int upload_q8n(gq_w *w, const gguf_tensor **ts, int nt) {
    int n = (int)ts[0]->dims[0], nb = n / 32, rows = 0;
    for (int i = 0; i < nt; i++) rows += (int)ts[i]->dims[1];
    int8_t *qs = (int8_t *)malloc((size_t)rows * n);
    uint16_t *d = (uint16_t *)malloc((size_t)rows * nb * 2);
    if (!qs || !d) { free(qs); free(d); return -1; }
    size_t b0 = 0;
    for (int i = 0; i < nt; i++) {
        const uint8_t *src = (const uint8_t *)ts[i]->data;
        size_t nbk = (size_t)ts[i]->dims[1] * nb;
        for (size_t b = 0; b < nbk; b++) {
            memcpy(&d[b0 + b], src + b * 34, 2);
            memcpy(qs + (b0 + b) * 32, src + b * 34 + 2, 32);
        }
        b0 += nbk;
    }
    w->n = n; w->rows = rows;
    w->qs = buf((size_t)rows * n, qs);
    w->d = buf((size_t)rows * nb * 2, d);
    free(qs); free(d);
    return (w->qs && w->d) ? 0 : -1;
}
static int upload_q8(gq_w *w, const gguf_tensor *t) { return upload_q8n(w, &t, 1); }
/* two same-shape tensors, rows interleaved: row 2r = a r, row 2r+1 = b r */
static int upload_q8_il(gq_w *w, const gguf_tensor *ta, const gguf_tensor *tb) {
    int n = (int)ta->dims[0], nb = n / 32, r1 = (int)ta->dims[1], rows = 2 * r1;
    if ((int)tb->dims[0] != n || (int)tb->dims[1] != r1) return -1;
    int8_t *qs = (int8_t *)malloc((size_t)rows * n);
    uint16_t *d = (uint16_t *)malloc((size_t)rows * nb * 2);
    if (!qs || !d) { free(qs); free(d); return -1; }
    for (int r = 0; r < rows; r++) {
        const uint8_t *src = (const uint8_t *)((r & 1) ? tb->data : ta->data) + (size_t)(r >> 1) * nb * 34;
        for (int b = 0; b < nb; b++) {
            memcpy(&d[(size_t)r * nb + b], src + b * 34, 2);
            memcpy(qs + ((size_t)r * nb + b) * 32, src + b * 34 + 2, 32);
        }
    }
    w->n = n; w->rows = rows;
    w->qs = buf((size_t)rows * n, qs);
    w->d = buf((size_t)rows * nb * 2, d);
    free(qs); free(d);
    return (w->qs && w->d) ? 0 : -1;
}
static cl_mem upload_f32(const gguf_tensor *t, size_t n) { return buf(n * 4, t->data); }

/* FOLD8_GQ3_KPROF=1: per-kernel GPU time from a profiling queue (direct mode) */
static int kprof;
static cl_event kev[1024]; static int kev_tag[1024], kev_n;
static double ktime[16]; static int kcount[16];
static const char *ktag_name[] = { "emb+norm", "mv qkv", "attn+rope+q", "mv o+norm", "mv gate|up+swiglu",
                                   "mv down+norm", "mv head", "", "", "", "" };
static int ktag;
#define ARG(k, i, v) cl.SetKernelArg(k, i, sizeof(v), &(v))

/* enqueue one token's kernels on queue qq (recordable or normal): 5 per layer */
static int enqueue_token(cl_command_queue qq) {
    qwen_model *m = G.m; qwen_cfg *c = &m->c;
    int H = c->n_embd, Q = c->q_dim, KV = c->kv_dim, FF = c->n_ff, D = c->head_dim;
    int NH = c->n_head, NKV = c->n_head_kv, ctx = c->n_ctx, zero = 0, one = 1;
    int RPW = 64 / G.lpr, RPWD = 64 / G.lprd;
    float eps = c->rms_eps, scale = 1.0f / sqrtf((float)D);
    cl_mem none = NULL;
    cl_int e = 0;
    size_t g1, l1;
#define RUN(k, gsz, lsz) do { g1 = (gsz); l1 = (lsz); cl_event *ev = NULL; \
        if (kprof && kev_n < 1024) { kev_tag[kev_n] = ktag; ev = &kev[kev_n++]; } \
        e |= cl.EnqueueNDRangeKernel(qq, k, 1, NULL, &g1, &l1, 0, NULL, ev); } while (0)
#define TAG(t) (ktag = (t))
#define MV(w, out, acc_, donorm_, nw_) do { \
        ARG(G.k_mv, 0, (w).qs); ARG(G.k_mv, 1, (w).d); ARG(G.k_mv, 2, G.xq); ARG(G.k_mv, 3, G.xd); \
        ARG(G.k_mv, 4, out); ARG(G.k_mv, 5, (w).n); ARG(G.k_mv, 6, (w).rows); ARG(G.k_mv, 7, acc_); \
        ARG(G.k_mv, 8, G.cnt); ARG(G.k_mv, 9, nw_); ARG(G.k_mv, 10, G.xq); ARG(G.k_mv, 11, G.xd); \
        ARG(G.k_mv, 12, eps); ARG(G.k_mv, 13, donorm_); \
        RUN(G.k_mv, (size_t)((w).rows + RPW - 1) / RPW * 64, 64); } while (0)
    ARG(G.k_emb, 0, G.emb.qs); ARG(G.k_emb, 1, G.emb.d); ARG(G.k_emb, 2, G.prm); ARG(G.k_emb, 3, G.x);
    ARG(G.k_emb, 4, G.L[0].an); ARG(G.k_emb, 5, G.xq); ARG(G.k_emb, 6, G.xd); ARG(G.k_emb, 7, H); ARG(G.k_emb, 8, eps);
    TAG(0); RUN(G.k_emb, 256, 256);
    for (int l = 0; l < c->n_layer; l++) {
        gq_layer *ly = &G.L[l];
        TAG(1); MV(ly->qkv, G.qb, zero, zero, none);
        ARG(G.k_attn, 0, G.qb); ARG(G.k_attn, 1, ly->qn); ARG(G.k_attn, 2, ly->kn); ARG(G.k_attn, 3, G.cs);
        ARG(G.k_attn, 4, G.sn); ARG(G.k_attn, 5, G.kc); ARG(G.k_attn, 6, G.vc); ARG(G.k_attn, 7, G.xq);
        ARG(G.k_attn, 8, G.xd); ARG(G.k_attn, 9, G.prm); ARG(G.k_attn, 10, NH); ARG(G.k_attn, 11, NKV);
        ARG(G.k_attn, 12, D); ARG(G.k_attn, 13, Q); ARG(G.k_attn, 14, KV); ARG(G.k_attn, 15, l);
        ARG(G.k_attn, 16, ctx); ARG(G.k_attn, 17, eps); ARG(G.k_attn, 18, scale);
        TAG(2); RUN(G.k_attn, (size_t)NH * 128, 128);
        TAG(3); MV(ly->o, G.x, one, one, ly->fn);
        ARG(G.k_gu, 0, ly->gu.qs); ARG(G.k_gu, 1, ly->gu.d); ARG(G.k_gu, 2, G.xq); ARG(G.k_gu, 3, G.xd);
        ARG(G.k_gu, 4, G.ff); ARG(G.k_gu, 5, ly->gu.n); ARG(G.k_gu, 6, FF);
        TAG(4); RUN(G.k_gu, (size_t)FF * 64, 64);
        cl_mem nw = l + 1 < c->n_layer ? G.L[l + 1].an : G.onorm;
        ARG(G.k_f32, 0, ly->down.qs); ARG(G.k_f32, 1, ly->down.d); ARG(G.k_f32, 2, G.ff); ARG(G.k_f32, 3, G.x);
        ARG(G.k_f32, 4, ly->down.n); ARG(G.k_f32, 5, ly->down.rows); ARG(G.k_f32, 6, G.cnt); ARG(G.k_f32, 7, nw);
        ARG(G.k_f32, 8, G.xq); ARG(G.k_f32, 9, G.xd); ARG(G.k_f32, 10, eps);
        TAG(5); RUN(G.k_f32, (size_t)(ly->down.rows + RPWD - 1) / RPWD * 64, 64);
    }
    TAG(6); MV(G.emb, G.logits, zero, zero, none);
#undef MV
#undef RUN
    return e ? -1 : 0;
}

static int init(qwen_model *m) {
    qwen_cfg *c = &m->c;
    if (c->n_embd > 4096 || c->n_ctx > 4096 || c->head_dim > 256 || c->head_dim % 32 ||
        c->n_embd % 256 || c->q_dim % 16) {
        fprintf(stderr, "gq3: unsupported shape (n_embd %d, ctx %d, head_dim %d)\n", c->n_embd, c->n_ctx, c->head_dim);
        return -1;
    }
    if (load_cl()) return -1;
    cl_uint n; cl_int e;
    if (cl.GetPlatformIDs(1, &G.plat, &n) || cl.GetDeviceIDs(G.plat, CL_DEVICE_TYPE_GPU, 1, &G.dev, &n)) {
        fprintf(stderr, "gq3: no OpenCL GPU (set OCL_ICD_VENDORS/LD_LIBRARY_PATH to the Adreno ICD)\n");
        return -1;
    }
    /* cl_qcom_perf_hint: FOLD8_GQ3_PERF=high|normal|low|none (default high) */
    {
        const char *ph = getenv("FOLD8_GQ3_PERF");
        intptr_t hint = 0x40C3;                                /* CL_PERF_HINT_HIGH_QCOM */
        if (ph && !strcmp(ph, "normal")) hint = 0x40C4;
        else if (ph && !strcmp(ph, "low")) hint = 0x40C5;
        else if (ph && !strcmp(ph, "none")) hint = 0;
        intptr_t props[3] = { 0x40C2, hint, 0 };                /* CL_CONTEXT_PERF_HINT_QCOM */
        G.ctx = cl.CreateContext(hint ? (const void *)props : NULL, 1, &G.dev, NULL, NULL, &e);
        if (e && hint) { fprintf(stderr, "gq3: perf hint rejected (%d)\n", e); G.ctx = cl.CreateContext(NULL, 1, &G.dev, NULL, NULL, &e); }
        if (e) return -1;
    }
    kprof = getenv("FOLD8_GQ3_KPROF") != NULL;
    G.q = cl.CreateCommandQueue(G.ctx, G.dev, kprof ? 2 : 0, &e); if (e) return -1;
    G.prog = cl.CreateProgramWithSource(G.ctx, 1, &KSRC, NULL, &e);
    G.lpr = getenv("FOLD8_GQ3_LPR") ? atoi(getenv("FOLD8_GQ3_LPR")) : 64;
    if (G.lpr != 4 && G.lpr != 8 && G.lpr != 16 && G.lpr != 32 && G.lpr != 64) G.lpr = 64;
    G.lprd = getenv("FOLD8_GQ3_LPRD") ? atoi(getenv("FOLD8_GQ3_LPRD")) : 16;
    if (G.lprd != 4 && G.lprd != 8 && G.lprd != 16 && G.lprd != 32 && G.lprd != 64) G.lprd = 16;
    char opts[96]; snprintf(opts, sizeof opts, "-cl-std=CL3.0 -DLPR=%d -DLPRD=%d", G.lpr, G.lprd);
    if (cl.BuildProgram(G.prog, 1, &G.dev, opts, NULL, NULL)) {
        static char log[32768]; cl.GetProgramBuildInfo(G.prog, G.dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
        fprintf(stderr, "gq3: build failed:\n%s\n", log); return -1;
    }
#define K(v, nm) do { G.v = cl.CreateKernel(G.prog, nm, &e); if (e) { fprintf(stderr, "gq3: kernel %s\n", nm); return -1; } } while (0)
    K(k_emb, "emb_norm"); K(k_mv, "mv_q8"); K(k_gu, "mv_gu"); K(k_f32, "mv_f32"); K(k_attn, "attn_rope");
#undef K
    double t0 = nowd();
    G.L = (gq_layer *)calloc((size_t)c->n_layer, sizeof(gq_layer));
    int H = c->n_embd;
    for (int l = 0; l < c->n_layer; l++) {
        qwen_layer *s = &m->L[l]; gq_layer *d = &G.L[l];
        const gguf_tensor *qkv[3] = { s->attn_q, s->attn_k, s->attn_v };
        const gguf_tensor *gu[2] = { s->ffn_gate, s->ffn_up };
        if (upload_q8n(&d->qkv, qkv, 3) || upload_q8(&d->o, s->attn_o) || upload_q8_il(&d->gu, gu[0], gu[1]) ||
            upload_q8(&d->down, s->ffn_down)) return -1;
        d->an = upload_f32(s->attn_norm, H); d->fn = upload_f32(s->ffn_norm, H);
        d->qn = upload_f32(s->attn_q_norm, c->head_dim); d->kn = upload_f32(s->attn_k_norm, c->head_dim);
        if (!d->an || !d->fn || !d->qn || !d->kn) return -1;
    }
    if (upload_q8(&G.emb, m->tok_embd)) return -1;
    G.onorm = upload_f32(m->out_norm, H);
    size_t half = (size_t)c->head_dim / 2;
    G.cs = buf((size_t)c->n_ctx * half * 4, m->cos_tab); G.sn = buf((size_t)c->n_ctx * half * 4, m->sin_tab);
    int big = c->q_dim > c->n_ff ? c->q_dim : c->n_ff; if (H > big) big = H;
    G.x = buf((size_t)H * 4, NULL); G.xq = buf((size_t)big, NULL); G.xd = buf((size_t)big / 32 * 4, NULL);
    G.qb = buf((size_t)(c->q_dim + 2 * c->kv_dim) * 4, NULL); G.ff = buf((size_t)c->n_ff * 4, NULL);
    G.logits = buf((size_t)c->n_vocab * 4, NULL);
    size_t kvb = (size_t)c->n_layer * c->n_ctx * c->kv_dim * 2;
    G.kc = buf(kvb, NULL); G.vc = buf(kvb, NULL); G.prm = buf(16, NULL);
    { int z[4] = { 0, 0, 0, 0 }; G.cnt = buf(16, NULL); if (G.cnt) cl.EnqueueWriteBuffer(G.q, G.cnt, 1, 0, 16, z, 0, NULL, NULL); }
    if (!G.onorm || !G.cs || !G.sn || !G.x || !G.xq || !G.xd || !G.qb || !G.ff || !G.logits ||
        !G.kc || !G.vc || !G.prm || !G.cnt) return -1;
    cl.Finish(G.q);
    /* recordable queue: record the token once, replay per token */
    const char *rs = getenv("FOLD8_GQ3_REC");
    G.rec_on = !(rs && !strcmp(rs, "0")) && !kprof;
    if (G.rec_on) {
        *(void **)&cl.NewRecording = cl.GetExtAddr(G.plat, "clNewRecordingQCOM");
        *(void **)&cl.EndRecording = cl.GetExtAddr(G.plat, "clEndRecordingQCOM");
        *(void **)&cl.EnqueueRecording = cl.GetExtAddr(G.plat, "clEnqueueRecordingQCOM");
        G.rec_on = 0;
        if (cl.NewRecording && cl.EndRecording && cl.EnqueueRecording) {
            G.rq = cl.CreateCommandQueue(G.ctx, G.dev, CL_QUEUE_RECORDABLE_QCOM, &e);
            if (!e) G.rec = cl.NewRecording(G.rq, &e);
            if (!e && G.rec && enqueue_token(G.rq) == 0 && cl.EndRecording(G.rec) == 0) G.rec_on = 1;
            else fprintf(stderr, "gq3: recording unavailable (err %d), using direct enqueue\n", e);
        } else fprintf(stderr, "gq3: cl_qcom_recordable_queues entry points not found\n");
    }
    fprintf(stderr, "gq3: GPU decode ready (%d layers, %.2f s upload, %s)\n", c->n_layer, nowd() - t0,
            G.rec_on ? "recorded token" : "direct enqueue");
    return 0;
}

int gq3_enabled(qwen_model *m) {
    if (!G.tried) {
        G.tried = 1;
        const char *e = getenv("FOLD8_GQ3");
        if (e && strcmp(e, "0")) { G.m = m; G.ok = init(m) == 0; if (!G.ok) fprintf(stderr, "gq3: disabled, CPU decode\n"); }
    }
    return G.ok && G.m == m;
}

/* KV rows [p0, p1) of every layer: CPU cache <-> GPU cache */
static void kv_copy(int p0, int p1, int to_gpu) {
    qwen_cfg *c = &G.m->c;
    if (p1 <= p0) return;
    for (int l = 0; l < c->n_layer; l++) {
        size_t off = ((size_t)l * c->n_ctx + p0) * c->kv_dim * 2, len = (size_t)(p1 - p0) * c->kv_dim * 2;
        char *kc = (char *)G.m->k_cache + off, *vc = (char *)G.m->v_cache + off;
        if (to_gpu) { cl.EnqueueWriteBuffer(G.q, G.kc, 0, off, len, kc, 0, NULL, NULL);
                      cl.EnqueueWriteBuffer(G.q, G.vc, 0, off, len, vc, 0, NULL, NULL); }
        else { cl.EnqueueReadBuffer(G.q, G.kc, 0, off, len, kc, 0, NULL, NULL);
               cl.EnqueueReadBuffer(G.q, G.vc, 0, off, len, vc, 0, NULL, NULL); }
    }
    cl.Finish(G.q);
}

/* KV validity: CPU rows < cpu_pos, GPU rows < gpu_pos are current */
void gq3_before_cpu_eval(qwen_model *m, int pos0) {
    if (!G.ok || G.m != m) return;
    if (G.cpu_pos < pos0) { kv_copy(G.cpu_pos, pos0, 0); G.cpu_pos = pos0; }
    if (G.gpu_pos > pos0) G.gpu_pos = pos0;
}
void gq3_after_cpu_eval(qwen_model *m, int end) {
    if (!G.ok || G.m != m) return;
    G.cpu_pos = end;
}

float *gq3_decode(qwen_model *m, int token, int pos) {
    if (!gq3_enabled(m)) return NULL;
    double t0 = nowd();
    if (G.gpu_pos < pos) { kv_copy(G.gpu_pos, pos, 1); G.gpu_pos = pos; }
    if (G.cpu_pos > pos) G.cpu_pos = pos;
    int prm[4] = { pos, token, 0, 0 };
    cl.EnqueueWriteBuffer(G.q, G.prm, 0, 0, sizeof prm, prm, 0, NULL, NULL);
    cl_int e;
    if (G.rec_on) e = cl.EnqueueRecording(G.q, G.rec, 0, NULL, 0, NULL, 0, NULL, 0, NULL, 0, NULL, NULL);
    else e = enqueue_token(G.q);
    if (e) { fprintf(stderr, "gq3: enqueue failed (%d)\n", e); return NULL; }
    if (cl.EnqueueReadBuffer(G.q, G.logits, 1, 0, (size_t)m->c.n_vocab * 4, m->logits, 0, NULL, NULL)) return NULL;
    if (kprof) {
        for (int i = 0; i < kev_n; i++) {
            unsigned long long a = 0, b = 0;
            cl.GetEventProfilingInfo(kev[i], 0x1282, 8, &a, NULL);   /* START */
            cl.GetEventProfilingInfo(kev[i], 0x1283, 8, &b, NULL);   /* END */
            ktime[kev_tag[i]] += (double)(b - a) * 1e-6; kcount[kev_tag[i]]++;
            cl.ReleaseEvent(kev[i]);
        }
        kev_n = 0;
        if ((G.n_tok + 1) % 64 == 0) {
            double tot = 0; for (int i = 0; i < 7; i++) tot += ktime[i];
            fprintf(stderr, "gq3 kprof per token (GPU busy %.2f ms):", tot / (G.n_tok + 1));
            for (int i = 0; i < 7; i++) fprintf(stderr, " %s %.2f", ktag_name[i], ktime[i] / (G.n_tok + 1));
            fprintf(stderr, " ms\n");
        }
    }
    G.gpu_pos = pos + 1;
    G.t_sum += nowd() - t0; G.n_tok++;
    if (getenv("FOLD8_GQ3_PROF") && G.n_tok % 32 == 0)
        fprintf(stderr, "gq3: %d tok, %.2f ms/token\n", G.n_tok, G.t_sum / G.n_tok * 1e3);
    return m->logits;
}

void gq3_free(void) { memset(&G, 0, sizeof G); }
