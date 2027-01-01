/* gx.c - GPU routed experts for Qwen4 (see gx.h).
 *
 * Memory (probed 2026-12-22 on Adreno 840, tools/gpu/gx_probe{,2}.c):
 *  - CL_MEM_ALLOC_HOST_PTR mapped buffers are zero-copy but CPU-uncached:
 *    CPU reads 4.2 GB/s vs 67.6 GB/s, useless for an arena the CPU also
 *    computes from.
 *  - dma-bufs from /dev/dma_heap/system (world-readable) mmap CPU-cached
 *    (67-69 GB/s), import into OpenCL as cl_qcom_ion_host_ptr with the
 *    IOCOHERENT policy (GPU reads 55 GB/s) and the GPU sees CPU stores
 *    with no cache maintenance. O_DIRECT into the mapping fails (EFAULT:
 *    VM_PFNMAP), so prefetch.c/async_io.c bounce those reads.
 *  - max single allocation 1.45 GB: the expert arena is several segments.
 *
 * Small per-layer I/O (expert table, token map, x, hidden, down rows) sits
 * in one more coherent dma-buf, so a layer is two kernel enqueues + flush,
 * no buffer writes/reads; the CPU reads the down rows after clFinish.
 *
 * Kernels (one 64-lane workgroup each):
 *  gx_gu: lane = one 32-weight sub-block of the 2048-wide input; the WG
 *    walks 8 gate + 8 up rows of one expert, decodes each sub-block once
 *    and dots it with up to 4 slot vectors; local-memory transpose reduce;
 *    writes silu(gate)*up.  Slots beyond 4 loop (prefill).
 *  gx_dn: 16 lanes per 512-wide row (16 sub-blocks), 4 row groups x 16 rows
 *    = 64 rows per WG; same reduce.
 * Weights decode to f32 exactly as quant.c's _ref dequant does. */
#define _GNU_SOURCE
#include "gx.h"
#include "expert_cache.h"
#include "quant_tables.h"
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#include <math.h>

typedef int32_t cl_int; typedef uint32_t cl_uint; typedef uint64_t cl_ulong;
typedef void *cl_platform_id, *cl_device_id, *cl_context, *cl_command_queue, *cl_mem,
             *cl_program, *cl_kernel, *cl_event;
static struct {
    void *lib;
    cl_int (*GetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
    cl_int (*GetDeviceIDs)(cl_platform_id, cl_ulong, cl_uint, cl_device_id *, cl_uint *);
    cl_context (*CreateContext)(const intptr_t *, cl_uint, cl_device_id *, void *, void *, cl_int *);
    cl_command_queue (*CreateCommandQueue)(cl_context, cl_device_id, cl_ulong, cl_int *);
    cl_mem (*CreateBuffer)(cl_context, cl_ulong, size_t, void *, cl_int *);
    cl_mem (*CreateBufferWithProperties)(cl_context, const cl_ulong *, cl_ulong, size_t, void *, cl_int *);
    cl_program (*CreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *);
    cl_int (*BuildProgram)(cl_program, cl_uint, cl_device_id *, const char *, void *, void *);
    cl_int (*GetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void *, size_t *);
    cl_kernel (*CreateKernel)(cl_program, const char *, cl_int *);
    cl_mem (*CreateImage)(cl_context, cl_ulong, const void *, const void *, void *, cl_int *);
    cl_int (*SetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
    cl_int (*EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *,
                                   const size_t *, cl_uint, void *, void *);
    cl_int (*Flush)(cl_command_queue);
    cl_int (*GetEventInfo)(cl_event, cl_uint, size_t, void *, size_t *);
    cl_int (*ReleaseEvent)(cl_event);
    cl_int (*Finish)(cl_command_queue);
} cl;

#define CL_DEVICE_TYPE_GPU (1ull << 2)
#define CL_MEM_READ_WRITE 0x1
#define CL_MEM_USE_HOST_PTR (1 << 3)
#define CL_MEM_COPY_HOST_PTR (1 << 5)
#define CL_MEM_READ_ONLY 0x4
#define CL_MEM_EXT_HOST_PTR_QCOM (1 << 29)
#define CL_MEM_ION_HOST_PTR_QCOM 0x40A8
#define CL_MEM_HOST_IOCOHERENT_QCOM 0x40A9
#define CL_EXTERNAL_MEMORY_HANDLE_DMA_BUF_KHR 0x2067
#define CL_PROGRAM_BUILD_LOG 0x1183
#define CL_CONTEXT_PERF_HINT_QCOM 0x40C2
#define CL_PERF_HINT_HIGH_QCOM 0x40C3
#define CL_PERF_HINT_NORMAL_QCOM 0x40C4
#define CL_PERF_HINT_LOW_QCOM 0x40C5

struct dma_heap_allocation_data { uint64_t len; uint32_t fd; uint32_t fd_flags; uint64_t heap_flags; };
#define DMA_HEAP_IOCTL_ALLOC _IOWR('H', 0x0, struct dma_heap_allocation_data)

#define GX_MAXSEG 4
#define TAB_IQ1S 0
#define TAB_IQ2XXS 16384
#define TAB_IQ2XS (16384 + 2048)
#define TAB_KSIGNS (16384 + 2048 + 4096)
#define TAB_BYTES (TAB_KSIGNS + 128)


/* Build options: -DTY=<quant type> -DGS=<slots per pass: 1, 2 or 4>.
 * gx_gu: 64 lanes = the 64 sub-blocks (32 weights) of a 2048-wide row; a WG
 *   does RG gate + RG up rows of one expert (RG = 32/GS so the GS*2*RG
 *   partial rows reduce one per lane). IQ1 scales/deltas are factored out:
 *   sum = dl*(grid.x + delta*sum(x)); IQ2 signs flip the float sign bit.
 * gx_dn: 16 lanes per 512-wide row, 4 row groups x 16 rows = 64 rows. */
#define GX_SRC_BODY \
"#ifndef GS\n#define GS 4\n#endif\n" \
"#define RD 64\n" \
"inline float h2f(uint u) { ushort h = (ushort)u; return vload_half(0, (const __private half *)&h); }\n" \
"inline uint ld16(const __global uchar *p) { return (uint)*(const __global ushort *)p; }\n" \
"inline const __global uchar *segp(const __global uchar *a0, const __global uchar *a1,\n" \
"        const __global uchar *a2, const __global uchar *a3, ulong v) {\n" \
"    uint s = (uint)(v >> 56); ulong o = v & 0x00ffffffffffffffUL;\n" \
"    return (s == 0 ? a0 : s == 1 ? a1 : s == 2 ? a2 : a3) + o;\n" \
"}\n" \
"inline float dot8(float8 a, float8 b) { return dot(a.lo, b.lo) + dot(a.hi, b.hi); }\n" \
"inline float hsum8(float8 a) { return dot(a.lo + a.hi, (float4)(1.0f)); }\n" \
"inline float8 sgn8(float8 g, uint s) {\n" \
"    uint8 m = ((uint8)(s) << (uint8)(31, 30, 29, 28, 27, 26, 25, 24)) & (uint8)(0x80000000u);\n" \
"    return as_float8(as_uint8(g) ^ m);\n" \
"}\n" \
"#ifndef GSRC\n#define GSRC 0\n#endif\n" \
"#if GSRC == 2\n" \
"#define GROW(i) as_uint2(read_imageui(gimg, (int)(i)).xy)\n" \
"#elif GSRC == 1\n" \
"#define GROW(i) (((const __global uint2 *)(tab + LGOFF))[(i)])\n" \
"#else\n" \
"#define GROW(i) lg[(i)]\n" \
"#endif\n" \
"#if defined(G1P) && GSRC == 2 && (TY == 19 || TY == 29)\n" \
/* 2-bit packed IQ1 grid: one ushort texel per entry, field i = grid[i] + 1 (4 KB vs 16 KB) */ \
"inline uint spr4(uint a) { return (a | (a << 6) | (a << 12) | (a << 18)) & 0x03030303u; }\n" \
"inline float8 g1p(uint u) { return convert_float8(as_uchar8((uint2)(spr4(u & 255u), spr4(u >> 8)))) - (float8)(1.0f); }\n" \
"#define G1(i) g1p(read_imageui(gimg, (int)(i)).x)\n" \
"#else\n" \
"#define G1(i) convert_float8(as_char8(GROW(i)))\n" \
"#endif\n" \
"#define G2XXS(i) convert_float8(as_uchar8(GROW(i)))\n" \
"#define G2XS(i) convert_float8(as_uchar8(GROW(i)))\n" \
"#ifdef KSC\n#define KS(i) ((uint)(i) | ((popcount((uint)(i)) & 1u) << 7))\n#else\n#define KS(i) ((uint)lks[(i)])\n#endif\n" \
"#if TY == 19 || TY == 29\n#define LGN 2048\n#define LGOFF 0\n#elif TY == 16\n#define LGN 256\n#define LGOFF 16384\n#else\n#define LGN 512\n#define LGOFF 18432\n#endif\n" \
"#define LOADTAB \\\n" \
"    __local uint2 lg[LGN]; __local uchar lks[128];\\\n" \
"    if (GSRC == 0) for (int i_ = get_local_id(0); i_ < LGN; i_ += 64) lg[i_] = ((const __global uint2 *)(tab + LGOFF))[i_];\\\n" \
"    for (int i_ = get_local_id(0); i_ < 128; i_ += 64) lks[i_] = tab[22528 + i_];\\\n" \
"    barrier(CLK_LOCAL_MEM_FENCE);\n" \
/* slot loops: S(k) expands per slot k < GS */ \
"#if GS == 1\n#define FOR_S(M) M(0)\n#elif GS == 2\n#define FOR_S(M) M(0) M(1)\n#else\n#define FOR_S(M) M(0) M(1) M(2) M(3)\n#endif\n" \
/* DECODE(p, ib): leaves the sub-block dot for slot k in acc[k], using
 * X[k][0..3] (float8 x groups) and XS[k][0..3] (their sums) */ \
"#if TY == 19\n" \
"#define BB 50\n" \
"#define DECODE(p, ib) { \\\n" \
"    float d = h2f(ld16(p)); uint h = ld16(p + 34 + 2 * ib);\\\n" \
"    float dl = d * (float)(2u * ((h >> 12) & 7u) + 1u); float delta = (h & 0x8000u) ? -0.125f : 0.125f;\\\n" \
"    uint qa = ld16(p + 2 + 4 * ib), qb = ld16(p + 4 + 4 * ib);\\\n" \
"    float8 w0 = G1((qa & 255u) | ((h & 7u) << 8)), w1 = G1((qa >> 8) | (((h >> 3) & 7u) << 8));\\\n" \
"    float8 w2 = G1((qb & 255u) | (((h >> 6) & 7u) << 8)), w3 = G1((qb >> 8) | (((h >> 9) & 7u) << 8));\\\n" \
"    _Pragma(\"unroll\") for (int k = 0; k < GS; k++)\\\n" \
"        acc[k] = dl * (dot8(w0, X[k][0]) + dot8(w1, X[k][1]) + dot8(w2, X[k][2]) + dot8(w3, X[k][3]) + delta * XT[k]); }\n" \
"#elif TY == 29\n" \
"#define BB 56\n" \
"#define DECODE(p, ib) { \\\n" \
"    uint sc0 = ld16(p + 48), sc1 = ld16(p + 50), sc2 = ld16(p + 52), sc3 = ld16(p + 54);\\\n" \
"    float d = h2f((sc0 >> 12) | ((sc1 >> 8) & 0xf0u) | ((sc2 >> 4) & 0xf00u) | (sc3 & 0xf000u));\\\n" \
"    uint sc = (ib >> 1) == 0 ? sc0 : (ib >> 1) == 1 ? sc1 : (ib >> 1) == 2 ? sc2 : sc3; int sh = 6 * (ib & 1);\\\n" \
"    float dl1 = d * (float)(2u * ((sc >> sh) & 7u) + 1u), dl2 = d * (float)(2u * ((sc >> (sh + 3)) & 7u) + 1u);\\\n" \
"    uint qh = ld16(p + 32 + 2 * ib), q0 = qh & 255u, q1 = qh >> 8; uint qa = ld16(p + 4 * ib), qb = ld16(p + 4 * ib + 2);\\\n" \
"    float e0 = (q0 & 0x08u) ? -0.125f : 0.125f, e1 = (q0 & 0x80u) ? -0.125f : 0.125f;\\\n" \
"    float e2 = (q1 & 0x08u) ? -0.125f : 0.125f, e3 = (q1 & 0x80u) ? -0.125f : 0.125f;\\\n" \
"    float8 w0 = G1((qa & 255u) | ((q0 & 7u) << 8)), w1 = G1((qa >> 8) | (((q0 >> 4) & 7u) << 8));\\\n" \
"    float8 w2 = G1((qb & 255u) | ((q1 & 7u) << 8)), w3 = G1((qb >> 8) | (((q1 >> 4) & 7u) << 8));\\\n" \
"    _Pragma(\"unroll\") for (int k = 0; k < GS; k++)\\\n" \
"        acc[k] = dl1 * (dot8(w0, X[k][0]) + dot8(w1, X[k][1]) + e0 * XS[k][0] + e1 * XS[k][1])\\\n" \
"               + dl2 * (dot8(w2, X[k][2]) + dot8(w3, X[k][3]) + e2 * XS[k][2] + e3 * XS[k][3]); }\n" \
"#elif TY == 16\n" \
"#define BB 66\n" \
"#define DECODE(p, ib) { \\\n" \
"    float d = h2f(ld16(p)); uint x0 = ld16(p + 2 + 8 * ib), x1 = ld16(p + 4 + 8 * ib);\\\n" \
"    uint aux1 = ld16(p + 6 + 8 * ib) | (ld16(p + 8 + 8 * ib) << 16);\\\n" \
"    float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;\\\n" \
"    float8 w0 = sgn8(G2XXS(x0 & 255u), KS(aux1 & 127u)), w1 = sgn8(G2XXS(x0 >> 8), KS((aux1 >> 7) & 127u));\\\n" \
"    float8 w2 = sgn8(G2XXS(x1 & 255u), KS((aux1 >> 14) & 127u)), w3 = sgn8(G2XXS(x1 >> 8), KS((aux1 >> 21) & 127u));\\\n" \
"    _Pragma(\"unroll\") for (int k = 0; k < GS; k++)\\\n" \
"        acc[k] = db * (dot8(w0, X[k][0]) + dot8(w1, X[k][1]) + dot8(w2, X[k][2]) + dot8(w3, X[k][3])); }\n" \
"#else\n" \
"#define BB 74\n" \
"#define DECODE(p, ib) { \\\n" \
"    float d = h2f(ld16(p)); uint sc = p[66 + ib];\\\n" \
"    float db0 = d * (0.5f + (float)(sc & 15u)) * 0.25f, db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;\\\n" \
"    const __global ushort *qp = (const __global ushort *)(p + 2 + 8 * ib); uint4 q = (uint4)(qp[0], qp[1], qp[2], qp[3]);\\\n" \
"    float8 w0 = sgn8(G2XS(q.s0 & 511u), KS(q.s0 >> 9)), w1 = sgn8(G2XS(q.s1 & 511u), KS(q.s1 >> 9));\\\n" \
"    float8 w2 = sgn8(G2XS(q.s2 & 511u), KS(q.s2 >> 9)), w3 = sgn8(G2XS(q.s3 & 511u), KS(q.s3 >> 9));\\\n" \
"    _Pragma(\"unroll\") for (int k = 0; k < GS; k++)\\\n" \
"        acc[k] = db0 * (dot8(w0, X[k][0]) + dot8(w1, X[k][1])) + db1 * (dot8(w2, X[k][2]) + dot8(w3, X[k][3])); }\n" \
"#endif\n" \
"#if defined(IDOT) && (TY == 19 || TY == 29)\n" \
"#define IREC(n) ((n) + (n) / 32 * 4 + (n) / 8 * 4)\n" \
"#define IDOT8(ga, gb, gc, gd) (dot(as_char4(ga.x), as_char4(XQ.s0)) + dot(as_char4(ga.y), as_char4(XQ.s1)) + dot(as_char4(gb.x), as_char4(XQ.s2)) + dot(as_char4(gb.y), as_char4(XQ.s3)) \\\n" \
"    + dot(as_char4(gc.x), as_char4(XQ.s4)) + dot(as_char4(gc.y), as_char4(XQ.s5)) + dot(as_char4(gd.x), as_char4(XQ.s6)) + dot(as_char4(gd.y), as_char4(XQ.s7)))\n" \
"#undef DECODE\n" \
"#if TY == 19\n" \
"#define DECODE(p, ib) { \\\n" \
"    float d = h2f(ld16(p)); uint h = ld16(p + 34 + 2 * ib);\\\n" \
"    float dl = d * (float)(2u * ((h >> 12) & 7u) + 1u); float delta = (h & 0x8000u) ? -0.125f : 0.125f;\\\n" \
"    uint qa = ld16(p + 2 + 4 * ib), qb = ld16(p + 4 + 4 * ib);\\\n" \
"    uint2 g0 = GROW((qa & 255u) | ((h & 7u) << 8)), g1 = GROW((qa >> 8) | (((h >> 3) & 7u) << 8));\\\n" \
"    uint2 g2 = GROW((qb & 255u) | (((h >> 6) & 7u) << 8)), g3 = GROW((qb >> 8) | (((h >> 9) & 7u) << 8));\\\n" \
"    acc[0] = dl * (DX * (float)IDOT8(g0, g1, g2, g3) + delta * XTT); }\n" \
"#else\n" \
"#define DECODE(p, ib) { \\\n" \
"    uint sc0 = ld16(p + 48), sc1 = ld16(p + 50), sc2 = ld16(p + 52), sc3 = ld16(p + 54);\\\n" \
"    float d = h2f((sc0 >> 12) | ((sc1 >> 8) & 0xf0u) | ((sc2 >> 4) & 0xf00u) | (sc3 & 0xf000u));\\\n" \
"    uint sc = (ib >> 1) == 0 ? sc0 : (ib >> 1) == 1 ? sc1 : (ib >> 1) == 2 ? sc2 : sc3; int sh = 6 * (ib & 1);\\\n" \
"    float dl1 = d * (float)(2u * ((sc >> sh) & 7u) + 1u), dl2 = d * (float)(2u * ((sc >> (sh + 3)) & 7u) + 1u);\\\n" \
"    uint qh = ld16(p + 32 + 2 * ib), q0 = qh & 255u, q1 = qh >> 8; uint qa = ld16(p + 4 * ib), qb = ld16(p + 4 * ib + 2);\\\n" \
"    uint2 g0 = GROW((qa & 255u) | ((q0 & 7u) << 8)), g1 = GROW((qa >> 8) | (((q0 >> 4) & 7u) << 8));\\\n" \
"    uint2 g2 = GROW((qb & 255u) | ((q1 & 7u) << 8)), g3 = GROW((qb >> 8) | (((q1 >> 4) & 7u) << 8));\\\n" \
"    int i01 = dot(as_char4(g0.x), as_char4(XQ.s0)) + dot(as_char4(g0.y), as_char4(XQ.s1)) + dot(as_char4(g1.x), as_char4(XQ.s2)) + dot(as_char4(g1.y), as_char4(XQ.s3));\\\n" \
"    int i23 = dot(as_char4(g2.x), as_char4(XQ.s4)) + dot(as_char4(g2.y), as_char4(XQ.s5)) + dot(as_char4(g3.x), as_char4(XQ.s6)) + dot(as_char4(g3.y), as_char4(XQ.s7));\\\n" \
"    acc[0] = dl1 * (DX * (float)i01 + ((q0 & 0x08u) ? -0.125f : 0.125f) * XS4.x + ((q0 & 0x80u) ? -0.125f : 0.125f) * XS4.y)\\\n" \
"           + dl2 * (DX * (float)i23 + ((q1 & 0x08u) ? -0.125f : 0.125f) * XS4.z + ((q1 & 0x80u) ? -0.125f : 0.125f) * XS4.w); }\n" \
"#endif\n" \
"#define GU_IDOT 1\n" \
"#endif\n" \
"#ifdef NODEC\n#undef DECODE\n#define DECODE(p, ib) { _Pragma(\"unroll\") for (int k = 0; k < GS; k++) acc[k] = (float)p[ib] * X[k][0].s0; }\n#endif\n" \
"#define LOADX(base, stride, lane32) \\\n" \
"    float8 X[GS][4]; float XS[GS][4], XT[GS];\\\n" \
"    _Pragma(\"unroll\") for (int k = 0; k < GS; k++) {\\\n" \
"        const __global float8 *v_ = (const __global float8 *)(base(k) + lane32);\\\n" \
"        XT[k] = 0.0f;\\\n" \
"        _Pragma(\"unroll\") for (int i = 0; i < 4; i++) { X[k][i] = v_[i]; XS[k][i] = hsum8(X[k][i]); XT[k] += XS[k][i]; } }\n" \
/* register butterfly: lane L ends with sum over lanes of v[L's index] */ \
"#define BFLY(V, w) { const int up_ = (lane & (w)) != 0;\\\n" \
"    _Pragma(\"unroll\") for (int i = 0; i < (w); i++) {\\\n" \
"        float s_ = up_ ? V[i] : V[i + (w)]; float k_ = up_ ? V[i + (w)] : V[i];\\\n" \
"        V[i] = k_ + sub_group_shuffle_xor(s_, (uint)(w)); } }\n" \
"#ifndef RGW\n#define RGW 64\n#endif\n#define RG RGW\n" \
/* 8 partial rows per lane -> lane (l & 7) holds row (l & 7) summed over all 64 lanes */ \
"#define RED8(V) { BFLY(V, 4) BFLY(V, 2) BFLY(V, 1)\\\n" \
"    V[0] += sub_group_shuffle_xor(V[0], 8u); V[0] += sub_group_shuffle_xor(V[0], 16u); V[0] += sub_group_shuffle_xor(V[0], 32u); }\n" \
"__kernel __attribute__((reqd_work_group_size(64, 1, 1)))\n" \
"void gx_gu(__global const uchar *a0, __global const uchar *a1, __global const uchar *a2,\n" \
"                    __global const uchar *a3, __global const uchar *io, const uint o_eo, const uint o_em,\n" \
"                    const uint o_tok, const uint o_x, const uint o_hid, const int n_in, const int n_ff,\n" \
"                    const int e0, const int unused, __global const uchar *tab, __read_only image1d_buffer_t gimg) {\n" \
"    const __global ulong *eo = (const __global ulong *)(io + o_eo);\n" \
"    const __global int *em = (const __global int *)(io + o_em);\n" \
"    const __global int *tok = (const __global int *)(io + o_tok);\n" \
"    const __global float *x = (const __global float *)(io + o_x);\n" \
"    __global float *hid = (__global float *)(io + o_hid);\n" \
"    const int lane = get_local_id(0);\n" \
"    const int wpe = n_ff / RG;\n" \
"    const int e = e0 + get_group_id(0) / wpe, r0 = (get_group_id(0) % wpe) * RG;\n" \
"    const int pos = em[4 * e], g = em[4 * e + 1];\n" \
"    const int rb = (n_in >> 8) * BB, ib = lane & 7, boff = (lane >> 3) * BB;\n" \
"    const __global uchar *gb = segp(a0, a1, a2, a3, eo[3 * e]) + (size_t)r0 * rb + boff;\n" \
"    const __global uchar *ub = segp(a0, a1, a2, a3, eo[3 * e + 1]) + (size_t)r0 * rb + boff;\n" \
"    __local float rs[GS][2 * RG];\n" \
"    LOADTAB\n" \
"    for (int c0 = 0; c0 < g; c0 += GS) {\n" \
"        const int gs = min(GS, g - c0);\n" \
"#ifdef GU_IDOT\n" \
"        const __global uchar *xr_ = (const __global uchar *)x + (size_t)tok[pos + c0] * IREC(n_in);\n" \
"        const int8 XQ = ((const __global int8 *)xr_)[lane];\n" \
"        const float DX = ((const __global float *)(xr_ + n_in))[lane];\n" \
"        const float4 XS4 = ((const __global float4 *)(xr_ + n_in + n_in / 8))[lane];\n" \
"        const float XTT = XS4.x + XS4.y + XS4.z + XS4.w;\n" \
"#else\n" \
"#define XB(k) (x + (size_t)tok[pos + c0 + min(k, gs - 1)] * n_in)\n" \
"        LOADX(XB, n_in, lane * 32)\n" \
"#endif\n" \
"        for (int r8 = 0; r8 < 2 * RG; r8 += 8) {\n" \
"            const __global uchar *pb = (r8 >= RG ? ub - (size_t)RG * rb : gb) + (size_t)r8 * rb;\n" \
"            float V0[8], V1[8];\n" \
"            _Pragma(\"unroll\") for (int j = 0; j < 8; j++) {\n" \
"                const __global uchar *p = pb + j * rb;\n" \
"                float acc[GS];\n" \
"                DECODE(p, ib)\n" \
"                V0[j] = acc[0];\n" \
"#if GS > 1\n" \
"                V1[j] = acc[1];\n" \
"#endif\n" \
"            }\n" \
"            RED8(V0)\n" \
"            if (lane < 8) rs[0][r8 + lane] = V0[0];\n" \
"#if GS > 1\n" \
"            RED8(V1)\n" \
"            if (lane < 8) rs[1][r8 + lane] = V1[0];\n" \
"#endif\n" \
"        }\n" \
"        barrier(CLK_LOCAL_MEM_FENCE);\n" \
"        for (int t_ = lane; t_ < gs * RG; t_ += 64) {\n" \
"            const int k = t_ / RG, r = t_ % RG;\n" \
"            const float gg = rs[k][r], uu = rs[k][RG + r];\n" \
"            hid[(size_t)(pos + c0 + k) * n_ff + r0 + r] = gg / (1.0f + native_exp(-gg)) * uu;\n" \
"        }\n" \
"        barrier(CLK_LOCAL_MEM_FENCE);\n" \
"    }\n" \
"}\n" \
/* down: 16 lanes per 512-wide row; 4 lane groups x 16 rows = 64 rows per WG */ \
"__kernel __attribute__((reqd_work_group_size(64, 1, 1)))\n" \
"void gx_dn(__global const uchar *a0, __global const uchar *a1, __global const uchar *a2,\n" \
"                    __global const uchar *a3, __global uchar *io, const uint o_eo, const uint o_em,\n" \
"                    const uint o_hid, const uint o_out, const int n_ff, const int n_embd,\n" \
"                    const int e0, __global const uchar *tab, __read_only image1d_buffer_t gimg) {\n" \
"    const __global ulong *eo = (const __global ulong *)(io + o_eo);\n" \
"    const __global int *em = (const __global int *)(io + o_em);\n" \
"    const __global float *hid = (const __global float *)(io + o_hid);\n" \
"    __global float *out = (__global float *)(io + o_out);\n" \
"    LOADTAB\n" \
"    const int lane = get_local_id(0), sb = lane & 15, rq = lane >> 4;\n" \
"    const int wpe = n_embd / 64;\n" \
"    const int e = e0 + get_group_id(0) / wpe, r0 = (get_group_id(0) % wpe) * 64;\n" \
"    const int pos = em[4 * e], g = em[4 * e + 1];\n" \
"    const int rb = (n_ff >> 8) * BB, ib = sb & 7;\n" \
"    const __global uchar *db = segp(a0, a1, a2, a3, eo[3 * e + 2]) + (size_t)r0 * rb + (sb >> 3) * BB;\n" \
"    for (int c0 = 0; c0 < g; c0 += GS) {\n" \
"        const int gs = min(GS, g - c0);\n" \
"#define HB(k) (hid + (size_t)(pos + c0 + min(k, gs - 1)) * n_ff)\n" \
"        LOADX(HB, n_ff, sb * 32)\n" \
"        float my_out = 0.0f;\n" \
"        for (int j = 0; j < 16; j++) {\n" \
"            const int rl = rq * 16 + j;\n" \
"            const __global uchar *p = db + rl * rb;\n" \
"            float acc[GS];\n" \
"            DECODE(p, ib)\n" \
"            float v = acc[0];\n" \
"            v += sub_group_shuffle_xor(v, 8u);\n" \
"            v += sub_group_shuffle_xor(v, 4u);\n" \
"            v += sub_group_shuffle_xor(v, 2u);\n" \
"            v += sub_group_shuffle_xor(v, 1u);\n" \
"            if (sb == j) my_out = v;\n" \
"        }\n" \
"        out[(size_t)(pos + c0) * n_embd + r0 + lane] = my_out;\n" \
"    }\n" \
"}\n" \
"__kernel void gx_sgsize(__global int *o) { if (get_global_id(0) == 0) { o[0] = (int)get_sub_group_size(); o[1] = (int)get_max_sub_group_size(); } }\n"
static const char *gx_src = GX_SRC_BODY;

typedef struct { unsigned char *p; size_t n; cl_mem m; int fd; } gx_seg;
static struct {
    int state;             /* 0 untried, 1 ready, -1 failed */
    cl_context ctx; cl_device_id dev; cl_command_queue q;
    cl_kernel kgu[32][3], kdn[32][3];   /* by quant type, GS = 1/2/4 */
    cl_mem tab;
    cl_mem gimg[32];                /* codebook views as image1d_buffer (uint2 texels), by type */
    gx_seg seg[GX_MAXSEG]; int nseg;
    gx_seg io; size_t io_cap;
    /* pending layer */
    int pend, n, ns, n_embd;
    size_t out_off;
    cl_event ev;                    /* last kernel of the pending layer */
    int spin;                       /* FOLD8_GX_SPIN: poll the event instead of clFinish */
    int gpos[512], gcnt[512];       /* engine slot start + count per submitted expert */
    double t_sub, t_wait, t_gpu;    /* host seconds */
    long layers, experts, slots, fails;
} G;

int gx_requested(void) {
    const char *e = getenv("FOLD8_GPU_EXPERTS");
    return e && atoi(e) > 0;
}
int gx_ready(void) { return G.state == 1; }

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static int gx_dbg_skip;     /* bench: 1 = skip gate+up, 2 = skip down */
static int gx_rgw = 64;    /* gate rows (and up rows) per gate+up workgroup: FOLD8_GX_RGW */
static int gx_idot;       /* FOLD8_GX_IDOT=1: int8 x + integer dot for IQ1 gate/up */
static int gx_ksc = 1;    /* FOLD8_GX_KSC (default 1): IQ2 ksigns via popcount, not a table: down -14% (0.255 -> 0.220 ms / 16 experts) */
static int gx_g1p;        /* FOLD8_GX_G1P=1: IQ1 grid as 2-bit packed ushort image (needs GSRC 2) */
static int gx_gsrc = 2;   /* FOLD8_GX_GSRC: codebook from 0 local, 1 global, 2 image1d_buffer (default: texture-cache gathers, 1.7x faster than local) */
static int heap_fd = -1;
static int gx_dmabuf(size_t n, gx_seg *s) {
    if (heap_fd < 0) heap_fd = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
    if (heap_fd < 0) { fprintf(stderr, "gx: /dev/dma_heap/system: %s\n", strerror(errno)); return -1; }
    struct dma_heap_allocation_data ad = { .len = n, .fd_flags = O_RDWR | O_CLOEXEC };
    if (ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &ad)) {
        fprintf(stderr, "gx: dma-heap alloc %zu MB: %s\n", n >> 20, strerror(errno)); return -1;
    }
    void *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_SHARED, (int)ad.fd, 0);
    if (p == MAP_FAILED) { close((int)ad.fd); return -1; }
    struct { cl_uint type, policy; int fd; int pad; void *hp; } ext =
        { CL_MEM_ION_HOST_PTR_QCOM, CL_MEM_HOST_IOCOHERENT_QCOM, (int)ad.fd, 0, p };
    cl_int err = 0;
    cl_mem m = cl.CreateBuffer(G.ctx, CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR | CL_MEM_EXT_HOST_PTR_QCOM, n, &ext, &err);
    if (err || !m) {
        if (cl.CreateBufferWithProperties) {
            cl_ulong props[] = { CL_EXTERNAL_MEMORY_HANDLE_DMA_BUF_KHR, (cl_ulong)ad.fd, 0 };
            m = cl.CreateBufferWithProperties(G.ctx, props, CL_MEM_READ_WRITE, n, NULL, &err);
        }
        if (err || !m) {
            fprintf(stderr, "gx: import dma-buf (%zu MB): err %d\n", n >> 20, err);
            munmap(p, n); close((int)ad.fd); return -1;
        }
    }
    s->p = (unsigned char *)p; s->n = n; s->m = m; s->fd = (int)ad.fd;
    return 0;
}

static void *gx_provider(size_t bytes, int idx) {
    if (idx >= GX_MAXSEG || idx != G.nseg) return NULL;
    if (gx_dmabuf(bytes, &G.seg[idx]) != 0) return NULL;
    G.nseg++;
    fprintf(stderr, "gx: expert arena segment %d: %zu MB dma-buf (GPU coherent)\n", idx, bytes >> 20);
    return G.seg[idx].p;
}

int gx_init(void) {
    if (G.state) return G.state == 1 ? 0 : -1;
    G.state = -1;
    cl.lib = dlopen("libOpenCL.so", RTLD_NOW | RTLD_LOCAL);
    if (!cl.lib) { fprintf(stderr, "gx: dlopen libOpenCL.so: %s\n", dlerror()); return -1; }
#define L(f) *(void **)&cl.f = dlsym(cl.lib, "cl" #f)
    L(GetPlatformIDs); L(GetDeviceIDs); L(CreateContext); L(CreateCommandQueue); L(CreateBuffer);
    L(CreateBufferWithProperties); L(CreateProgramWithSource); L(BuildProgram); L(GetProgramBuildInfo);
    L(CreateKernel); L(SetKernelArg); L(EnqueueNDRangeKernel); L(Flush); L(Finish);
    L(GetEventInfo); L(ReleaseEvent); L(CreateImage);
#undef L
    if (!cl.GetPlatformIDs || !cl.CreateBuffer || !cl.EnqueueNDRangeKernel) return -1;
    cl_platform_id plat; cl_int err;
    if (cl.GetPlatformIDs(1, &plat, NULL) || cl.GetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 1, &G.dev, NULL)) {
        fprintf(stderr, "gx: no OpenCL GPU (set OCL_ICD_VENDORS/LD_LIBRARY_PATH to the Adreno ICD)\n");
        return -1;
    }
    /* FOLD8_GX_PERF: 0 low, 1 normal, 2 high (default: normal clocks made the kernels 3.4x slower) */
    const char *pe = getenv("FOLD8_GX_PERF");
    int perf = pe && *pe ? atoi(pe) : 2;
    intptr_t props[] = { CL_CONTEXT_PERF_HINT_QCOM,
                         perf == 0 ? CL_PERF_HINT_LOW_QCOM : perf >= 2 ? CL_PERF_HINT_HIGH_QCOM : CL_PERF_HINT_NORMAL_QCOM, 0 };
    G.ctx = cl.CreateContext(props, 1, &G.dev, NULL, NULL, &err);
    if (err || !G.ctx) G.ctx = cl.CreateContext(NULL, 1, &G.dev, NULL, NULL, &err);
    if (err || !G.ctx) return -1;
    G.q = cl.CreateCommandQueue(G.ctx, G.dev, 0, &err);
    if (err) return -1;
    static const int tys[] = { 19, 29, 16, 17 };
    if (getenv("FOLD8_GX_RGW")) gx_rgw = atoi(getenv("FOLD8_GX_RGW"));
    if (getenv("FOLD8_GX_IDOT")) gx_idot = atoi(getenv("FOLD8_GX_IDOT"));
    if (getenv("FOLD8_GX_GSRC")) gx_gsrc = atoi(getenv("FOLD8_GX_GSRC"));
    if (getenv("FOLD8_GX_G1P")) gx_g1p = atoi(getenv("FOLD8_GX_G1P"));
    if (getenv("FOLD8_GX_KSC")) gx_ksc = atoi(getenv("FOLD8_GX_KSC"));
    double tb = now_s();
    cl_kernel ksg = NULL;
    for (int ti = 0; ti < 4; ti++) for (int gi = 0; gi < 1; gi++) {
        cl_program pr = cl.CreateProgramWithSource(G.ctx, 1, &gx_src, NULL, &err);
        char opt[160];
        snprintf(opt, sizeof opt, "-cl-std=CL3.0 -cl-mad-enable -cl-fast-relaxed-math -DTY=%d -DGS=%d -DRGW=%d -DGSRC=%d%s%s %s", tys[ti], 1 << gi, gx_rgw,
                 gx_gsrc, gx_idot ? " -DIDOT" : gx_g1p ? " -DG1P" : "", gx_ksc ? " -DKSC" : "",
                 getenv("FOLD8_GX_OPT") ? getenv("FOLD8_GX_OPT") : "");
        if (cl.BuildProgram(pr, 1, &G.dev, opt, NULL, NULL)) {
            snprintf(opt, sizeof opt, "-cl-std=CL3.0 -cl-mad-enable -DTY=%d -DGS=%d -DRGW=%d -DGSRC=%d%s%s %s", tys[ti], 1 << gi, gx_rgw,
                     gx_gsrc, gx_idot ? " -DIDOT" : gx_g1p ? " -DG1P" : "", gx_ksc ? " -DKSC" : "",
                     getenv("FOLD8_GX_OPT") ? getenv("FOLD8_GX_OPT") : "");
            if (cl.BuildProgram(pr, 1, &G.dev, opt, NULL, NULL)) {
                static char log[16384];
                cl.GetProgramBuildInfo(pr, G.dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
                fprintf(stderr, "gx: kernel build (%s) failed:\n%s\n", opt, log);
                return -1;
            }
        }
        if (tys[ti] != 17) { G.kgu[tys[ti]][gi] = cl.CreateKernel(pr, "gx_gu", &err); if (err) return -1; }
        if (tys[ti] == 16 || tys[ti] == 17) { G.kdn[tys[ti]][gi] = cl.CreateKernel(pr, "gx_dn", &err); if (err) return -1; }
        if (!ksg) ksg = cl.CreateKernel(pr, "gx_sgsize", &err);
    }
    fprintf(stderr, "gx: 4 kernel builds in %.2f s\n", now_s() - tb);
    static unsigned char tab[TAB_BYTES];
    memcpy(tab + TAB_IQ1S, iq1s_grid_bytes, sizeof iq1s_grid_bytes);
    memcpy(tab + TAB_IQ2XXS, iq2xxs_grid_bytes, sizeof iq2xxs_grid_bytes);
    memcpy(tab + TAB_IQ2XS, iq2xs_grid_bytes, sizeof iq2xs_grid_bytes);
    memcpy(tab + TAB_KSIGNS, ksigns_iq2xs, sizeof ksigns_iq2xs);
    G.tab = cl.CreateBuffer(G.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, TAB_BYTES, tab, &err);
    if (err) return -1;
    {   /* image1d_buffer views of each codebook: texture-cache gathers (GSRC=2) */
        struct { cl_uint order, type; } fmt = { 0x10B2 /* CL_RG */, 0x10DC /* CL_UNSIGNED_INT32 */ };
        static const int tt[4] = { 19, 29, 16, 17 };
        static const size_t toff[4] = { TAB_IQ1S, TAB_IQ1S, TAB_IQ2XXS, TAB_IQ2XS }, tn[4] = { 2048, 2048, 256, 512 };
        for (int i = 0; i < 4; i++) {
            cl_mem b = cl.CreateBuffer(G.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, tn[i] * 8, tab + toff[i], &err);
            struct { cl_uint type; size_t w, h, d, as, rp, sp; cl_uint nm, ns; cl_mem buf; } desc =
                { 0x10F6 /* CL_MEM_OBJECT_IMAGE1D_BUFFER */, tn[i], 0, 0, 0, 0, 0, 0, 0, b };
            G.gimg[tt[i]] = (cl.CreateImage && !err) ? cl.CreateImage(G.ctx, CL_MEM_READ_ONLY, &fmt, &desc, NULL, &err) : NULL;
            if (err || !G.gimg[tt[i]]) { fprintf(stderr, "gx: codebook image (type %d): err %d\n", tt[i], err); return -1; }
        }
        if (gx_g1p && gx_gsrc == 2 && !gx_idot) {
            /* packed IQ1 grid: u16 per entry, 2 bits per value (value + 1) */
            static uint16_t pk[2048];
            for (int j = 0; j < 2048; j++) {
                const signed char *g = (const signed char *)(tab + TAB_IQ1S + 8 * j);
                unsigned u = 0;
                for (int q = 0; q < 8; q++) u |= (unsigned)(g[q] + 1) << (2 * q);
                pk[j] = (uint16_t)u;
            }
            struct { cl_uint order, type; } f16 = { 0x10B0 /* CL_R */, 0x10DB /* CL_UNSIGNED_INT16 */ };
            cl_mem b = cl.CreateBuffer(G.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof pk, pk, &err);
            struct { cl_uint type; size_t w, h, d, as, rp, sp; cl_uint nm, ns; cl_mem buf; } desc =
                { 0x10F6, 2048, 0, 0, 0, 0, 0, 0, 0, b };
            cl_mem im = err ? NULL : cl.CreateImage(G.ctx, CL_MEM_READ_ONLY, &f16, &desc, NULL, &err);
            if (err || !im) { fprintf(stderr, "gx: packed IQ1 grid image: err %d\n", err); return -1; }
            G.gimg[19] = G.gimg[29] = im;
        }
    }
    G.io_cap = (size_t)(getenv("FOLD8_GX_IO_MB") ? atoi(getenv("FOLD8_GX_IO_MB")) : 48) << 20;
    if (gx_dmabuf(G.io_cap, &G.io) != 0) return -1;
    {   /* the butterfly reductions need one 64-lane subgroup per 64-lane WG */
        int *sg = (int *)G.io.p; sg[0] = sg[1] = -1;
        size_t l64 = 64;
        cl.SetKernelArg(ksg, 0, sizeof(cl_mem), &G.io.m);
        cl.EnqueueNDRangeKernel(G.q, ksg, 1, NULL, &l64, &l64, 0, NULL, NULL);
        cl.Finish(G.q);
        if (sg[0] != 64) {
            fprintf(stderr, "gx: subgroup size %d (max %d) for a 64-lane WG, need 64; GPU experts off\n", sg[0], sg[1]);
            return -1;
        }
    }
    expert_cache_set_arena_provider(gx_provider, (size_t)1400 << 20);
    { const char *sp = getenv("FOLD8_GX_SPIN"); G.spin = sp && *sp ? atoi(sp) : 1; }
    G.state = 1;
    fprintf(stderr, "gx: GPU experts ready (perf hint %d, io %zu MB)\n", perf, G.io_cap >> 20);
    return 0;
}

int gx_types_ok(uint32_t gt, uint32_t ut, uint32_t dt) {
    int ok_in = (gt == 19 || gt == 29 || gt == 16) && ut == gt;
    return ok_in && (dt == 16 || dt == 17);
}

static int seg_of(const void *p, uint64_t *enc) {
    const unsigned char *q = (const unsigned char *)p;
    for (int i = 0; i < G.nseg; i++)
        if (q >= G.seg[i].p && q < G.seg[i].p + G.seg[i].n) {
            *enc = ((uint64_t)i << 56) | (uint64_t)(q - G.seg[i].p);
            return i;
        }
    return -1;
}
int gx_in_arena(const void *p) { uint64_t e; return G.state == 1 && seg_of(p, &e) >= 0; }

static size_t al64(size_t v) { return (v + 63) & ~(size_t)63; }

int gx_moe_submit(uint32_t gt, uint32_t ut, uint32_t dt, int n_embd, int n_ff,
                  const gx_expert *ex, int n, const float *x, int T,
                  const int *tok, int nslots) {
    (void) nslots;
    if (G.state != 1 || G.pend || n <= 0 || n > 512) return -1;
    if (n_embd != 2048 || n_ff != 512 || !gx_types_ok(gt, ut, dt)) return -1;
    double t0 = now_s();
    int ns = 0;
    for (int k = 0; k < n; k++) ns += ex[k].g;
    size_t o_eo = 0, o_em = al64(o_eo + (size_t)n * 24), o_tok = al64(o_em + (size_t)n * 16);
    size_t o_x = al64(o_tok + (size_t)ns * 4), o_hid = al64(o_x + (size_t)T * n_embd * 4);
    size_t o_out = al64(o_hid + (size_t)ns * n_ff * 4), end = o_out + (size_t)ns * n_embd * 4;
    if (end > G.io_cap) { G.fails++; return -1; }
    unsigned char *io = G.io.p;
    uint64_t *eo = (uint64_t *)(io + o_eo);
    int *em = (int *)(io + o_em), *tk = (int *)(io + o_tok);
    /* bucket by slot count: g == 1 (GS = 1), g >= 2 (GS = 2, chunks of 2) */
    int order[512], bstart[3] = {0}, bcnt[2] = {0};
    for (int k = 0; k < n; k++) bcnt[0]++;
    bstart[1] = bcnt[0]; bstart[2] = n;
    { int fill[2] = { bstart[0], bstart[1] };
      for (int k = 0; k < n; k++) order[fill[0]++] = k; }
    int c = 0;
    for (int j = 0; j < n; j++) {
        const gx_expert *xe = &ex[order[j]];
        if (seg_of(xe->gw, &eo[3 * j]) < 0 || seg_of(xe->uw, &eo[3 * j + 1]) < 0 ||
            seg_of(xe->dw, &eo[3 * j + 2]) < 0) { G.fails++; return -1; }
        em[4 * j] = c; em[4 * j + 1] = xe->g; em[4 * j + 2] = em[4 * j + 3] = 0;
        for (int sl = 0; sl < xe->g; sl++) tk[c + sl] = tok[xe->pos + sl];
        G.gpos[j] = xe->pos; G.gcnt[j] = xe->g;
        c += xe->g;
    }
    if (gx_idot && (gt == 19 || gt == 29)) {
        /* per token: n chars (q = x / d, d = amax/127 per 32), n/32 scales, n/8 float group sums */
        size_t rec = (size_t)n_embd + n_embd / 32 * 4 + n_embd / 8 * 4;
        for (int t = 0; t < T; t++) {
            const float *xt = x + (size_t)t * n_embd;
            signed char *q = (signed char *)(io + o_x + t * rec);
            float *dx = (float *)(io + o_x + t * rec + n_embd), *xs = dx + n_embd / 32;
            for (int b = 0; b < n_embd / 32; b++) {
                float am = 0;
                for (int i = 0; i < 32; i++) { float a = fabsf(xt[b * 32 + i]); if (a > am) am = a; }
                float d = am / 127.0f, id = d > 0 ? 1.0f / d : 0.0f;
                dx[b] = d;
                for (int i = 0; i < 32; i++) q[b * 32 + i] = (signed char)lrintf(xt[b * 32 + i] * id);
                for (int g8 = 0; g8 < 4; g8++) {
                    float sm = 0; for (int i = 0; i < 8; i++) sm += xt[b * 32 + g8 * 8 + i];
                    xs[b * 4 + g8] = sm;
                }
            }
        }
    } else memcpy(io + o_x, x, (size_t)T * n_embd * 4);
    cl_mem a[4];
    for (int i = 0; i < 4; i++) a[i] = G.seg[i < G.nseg ? i : 0].m;
    cl_uint u_eo = (cl_uint)o_eo, u_em = (cl_uint)o_em, u_tok = (cl_uint)o_tok, u_x = (cl_uint)o_x,
            u_hid = (cl_uint)o_hid, u_out = (cl_uint)o_out;
    int zero = 0;
    cl_int e1 = 0, e2 = 0;
    size_t lws = 64;
    for (int gi = 0; gi < 2; gi++) {
        if (!bcnt[gi] || (gx_dbg_skip & 1)) continue;
        cl_kernel k = G.kgu[gt][gi];
        int e0 = bstart[gi], rg = gx_rgw;
        for (int i = 0; i < 4; i++) cl.SetKernelArg(k, i, sizeof(cl_mem), &a[i]);
        cl.SetKernelArg(k, 4, sizeof(cl_mem), &G.io.m);
        cl.SetKernelArg(k, 5, 4, &u_eo); cl.SetKernelArg(k, 6, 4, &u_em); cl.SetKernelArg(k, 7, 4, &u_tok);
        cl.SetKernelArg(k, 8, 4, &u_x); cl.SetKernelArg(k, 9, 4, &u_hid);
        cl.SetKernelArg(k, 10, 4, &n_embd); cl.SetKernelArg(k, 11, 4, &n_ff);
        cl.SetKernelArg(k, 12, 4, &e0); cl.SetKernelArg(k, 13, 4, &zero);
        cl.SetKernelArg(k, 14, sizeof(cl_mem), &G.tab);
        cl.SetKernelArg(k, 15, sizeof(cl_mem), &G.gimg[gt]);
        size_t gws = (size_t)bcnt[gi] * (n_ff / rg) * 64;
        e1 |= cl.EnqueueNDRangeKernel(G.q, k, 1, NULL, &gws, &lws, 0, NULL, NULL);
    }
    for (int gi = 0; gi < 2; gi++) {
        if (!bcnt[gi] || (gx_dbg_skip & 2)) continue;
        cl_kernel k = G.kdn[dt][gi];
        int e0 = bstart[gi];
        for (int i = 0; i < 4; i++) cl.SetKernelArg(k, i, sizeof(cl_mem), &a[i]);
        cl.SetKernelArg(k, 4, sizeof(cl_mem), &G.io.m);
        cl.SetKernelArg(k, 5, 4, &u_eo); cl.SetKernelArg(k, 6, 4, &u_em);
        cl.SetKernelArg(k, 7, 4, &u_hid); cl.SetKernelArg(k, 8, 4, &u_out);
        cl.SetKernelArg(k, 9, 4, &n_ff); cl.SetKernelArg(k, 10, 4, &n_embd);
        cl.SetKernelArg(k, 11, 4, &e0); cl.SetKernelArg(k, 12, sizeof(cl_mem), &G.tab);
        cl.SetKernelArg(k, 13, sizeof(cl_mem), &G.gimg[dt]);
        size_t gws = (size_t)bcnt[gi] * (n_embd / 64) * 64;
        if (G.ev) { cl.ReleaseEvent(G.ev); G.ev = NULL; }
        e2 |= cl.EnqueueNDRangeKernel(G.q, k, 1, NULL, &gws, &lws, 0, NULL, (G.spin && cl.GetEventInfo) ? &G.ev : NULL);
    }
    cl.Flush(G.q);
    if (e1 || e2) {
        fprintf(stderr, "gx: enqueue failed (%d, %d); GPU experts off\n", e1, e2);
        cl.Finish(G.q); G.state = -1; G.fails++; return -1;
    }
    G.pend = 1; G.n = n; G.ns = ns; G.n_embd = n_embd;
    G.out_off = o_out;
    G.layers++; G.experts += n; G.slots += ns;
    G.t_sub += now_s() - t0;
    return 0;
}

int gx_moe_wait(float *down) {
    if (!G.pend) return -1;
    double t0 = now_s();
    cl_int e = 0;
    if (G.ev) {
        /* busy-poll: sleeping in clFinish ~0.5 ms per layer let the CPU
         * governor drop the main core's clock for every later stage */
        cl_int st = 1;
        for (;;) {
            if (cl.GetEventInfo(G.ev, 0x11D3 /* CL_EVENT_COMMAND_EXECUTION_STATUS */, sizeof st, &st, NULL)) { e = -1; break; }
            if (st <= 0) { if (st < 0) e = st; break; }
        }
        cl.ReleaseEvent(G.ev); G.ev = NULL;
    } else e = cl.Finish(G.q);
    double t1 = now_s();
    G.pend = 0;
    if (e) { fprintf(stderr, "gx: clFinish %d; GPU experts off\n", e); G.state = -1; G.fails++; return -1; }
    const float *o = (const float *)(G.io.p + G.out_off);
    size_t rb = (size_t)G.n_embd * 4;
    int c = 0;
    for (int k = 0; k < G.n; k++) {
        memcpy(down + (size_t)G.gpos[k] * G.n_embd, o + (size_t)c * G.n_embd, rb * G.gcnt[k]);
        c += G.gcnt[k];
    }
    G.t_wait += t1 - t0;
    G.t_gpu += now_s() - t0;
    return 0;
}

void gx_report(void) {
    if (!G.layers && G.state != 1) return;
    fprintf(stderr, "gx: %ld layers, %.1f experts/layer, %.1f slots/layer; host submit %.3f s, "
            "blocked in wait %.3f s (%.0f us/layer), fails %ld\n",
            G.layers, G.layers ? (double)G.experts / G.layers : 0, G.layers ? (double)G.slots / G.layers : 0,
            G.t_sub, G.t_wait, G.layers ? G.t_wait / G.layers * 1e6 : 0, G.fails);
}
