/* npu_mm - host side of the DSP matmul (see npu_mm.h).
 *
 * Tokens go in chunks of at most 256 (T * K <= 1M on the DSP). While the DSP runs chunk i the
 * CPU converts the result of chunk i-1 and stages chunk i+1. Inputs are scaled per token by a
 * power of two so their largest value is in [1, 2); results are scaled back.
 * Cache maintenance is explicit: X lines are cleaned after staging, Y lines dropped before reading. */
#include "npu_mm.h"
#include "npu_gdn.h"
#include "quant.h"

#include <arm_neon.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

enum { TMAX = 256, XELEMS = 1 << 20, MMAX = 12288, XB = XELEMS * 2, YB = TMAX * MMAX * 2, NREG = 16 };

static struct { const uint8_t *va; size_t size; int fd; uint32_t dsp; } R[NREG];
static int n_reg, up;
static uint8_t *ar; static uint32_t ar_off;
static double t_wait, t_dsp, t_all; static long n_jobs, n_calls, n_redo;

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void report(void) {
    if (n_calls) fprintf(stderr, "npu mm: %ld calls, %ld jobs, %.2f s (dsp %.2f, waited %.2f), %ld redone on the CPU\n",
                         n_calls, n_jobs, t_all, t_dsp, t_wait, n_redo);
}

void npu_mm_region(const void *va, int fd, size_t size) {
    if (n_reg == NREG) { close(fd); return; }
    R[n_reg].va = va; R[n_reg].fd = fd; R[n_reg].size = size; R[n_reg].dsp = 0;
    n_reg++;
}

size_t npu_mm_arena(void) { return 2 * (size_t)(XB + YB); }

int npu_mm_init(void) {
    if (up) return 0;
    if (!n_reg) { fprintf(stderr, "npu mm: weights are not in dma-bufs (FOLD8_DENSE_PIN=0), staying on the CPU\n"); return -1; }
    ar = npu_gdn_extra(&ar_off);
    if (!ar) return -1;
    double t0 = now(); size_t tot = 0; int n = 0;
    for (int i = 0; i < n_reg; i++) {
        npu_gdn_cache_flush(R[i].va, R[i].size);
        if (npu_gdn_map(R[i].va, R[i].fd, R[i].size, &R[i].dsp)) { R[i].dsp = 0; continue; }
        tot += R[i].size; n++;
    }
    if (!n) { fprintf(stderr, "npu mm: the DSP cannot map the weights, staying on the CPU\n"); return -1; }
    fprintf(stderr, "npu mm: %d of %d weight segments mapped, %.2f GB, %.0f ms\n", n, n_reg, tot / 1e9, (now() - t0) * 1e3);
    atexit(report);
    up = 1;
    return 0;
}

typedef struct {
    const float *A; const int *idx; float *C;
    int K, M;
    int st0, stn; uint16_t *x; float *xs;        /* stage tokens [st0, st0 + stn) */
    int dr0, drn; const uint8_t *y; const float *ys;   /* drain */
    atomic_int next, bad;
} cvt_job;

static void stage_row(const float *a, int K, uint16_t *x, float *back) {
    float32x4_t mx = vdupq_n_f32(0);
    for (int k = 0; k < K; k += 4) mx = vmaxq_f32(mx, vabsq_f32(vld1q_f32(a + k)));
    float m = vmaxvq_f32(mx); int e = 0;
    if (m > 0 && isfinite(m)) frexpf(m, &e);
    const float s = ldexpf(1.0f, 1 - e);
    for (int k = 0; k < K; k += 8)
        vst1q_u16(x + k, vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(vmulq_n_f32(vld1q_f32(a + k), s)),
                                                         vcvt_f16_f32(vmulq_n_f32(vld1q_f32(a + k + 4), s)))));
    *back = ldexpf(1.0f, e - 1);
}

static int drain_row(const uint8_t *y, size_t ys, int M, float s, float *c) {
    const int nc = (M + 31) / 32;
    for (int i = 0; i < nc; i++) __asm__ volatile("dc civac, %0" :: "r"(y + (size_t)i * ys) : "memory");
    __asm__ volatile("dsb sy" ::: "memory");
    float32x4_t mx = vdupq_n_f32(0);
    float tail[32];
    for (int i = 0; i < nc; i++) {
        const float16_t *h = (const float16_t *)(y + (size_t)i * ys);
        const int n = M - i * 32;
        float *o = n < 32 ? tail : c + i * 32;
        for (int r = 0; r < 32; r += 8) {
            float16x8_t v = vld1q_f16(h + r);
            float32x4_t a = vmulq_n_f32(vcvt_f32_f16(vget_low_f16(v)), s), b = vmulq_n_f32(vcvt_high_f32_f16(v), s);
            vst1q_f32(o + r, a); vst1q_f32(o + r + 4, b);
            if (n >= 32) mx = vmaxq_f32(mx, vmaxq_f32(vabsq_f32(a), vabsq_f32(b)));
        }
        if (n < 32) for (int r = 0; r < n; r++) { c[i * 32 + r] = tail[r]; mx = vmaxq_f32(mx, vdupq_n_f32(fabsf(tail[r]))); }
    }
    return !isfinite(vmaxvq_f32(mx));     /* FMAX passes NaN on */
}

static void cvt_worker(void *arg, int tid, int nt, int n) {
    (void)tid; (void)nt;
    cvt_job *j = arg;
    const size_t ys = (size_t)((j->drn + 1) & ~1) * 64;
    for (;;) {
        int b = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed) * 8;
        if (b >= n) break;
        for (int i = b; i < b + 8 && i < n; i++) {
            if (i < j->drn) {
                if (drain_row(j->y + (size_t)i * 64, ys, j->M, j->ys[i], j->C + (size_t)(j->dr0 + i) * j->M))
                    atomic_store_explicit(&j->bad, 1, memory_order_relaxed);
            }
            else if (i >= TMAX && i - TMAX < j->stn) {
                int t = j->st0 + i - TMAX;
                uint16_t *x = j->x + (size_t)(i - TMAX) * j->K;
                stage_row(j->A + (size_t)(j->idx ? j->idx[t] : t) * j->K, j->K, x, &j->xs[i - TMAX]);
                npu_gdn_cache_flush(x, (size_t)j->K * 2);
            }
        }
    }
}

int npu_mm_run(pool_t *pool, uint32_t type, const void *w, int K, int M,
               const float *A, const int *idx, int T, float *C) {
    if (!up || !npu_gdn_ready() || (type != Q4_T_Q4_K && type != Q4_T_Q5_K && type != Q4_T_Q8_0) ||
        K < 256 || K > 8192 || (K & 255) || M < 1 || M > MMAX || T < 1) return 0;
    const uint8_t *wp = w; uint32_t wd = 0;
    const size_t wb = q4_row_bytes(type, (uint64_t)K) * (size_t)M;
    for (int i = 0; i < n_reg; i++)
        if (R[i].dsp && wp >= R[i].va && wp + wb <= R[i].va + R[i].size) wd = R[i].dsp + (uint32_t)(wp - R[i].va);
    if (!wd) return 0;
    if (type == Q4_T_Q8_0 ? K % 1024 : K > 2048 && K % 2048) return 0;
    int tc = (XELEMS / K) & ~31; if (tc > TMAX) tc = TMAX;
    const int n = (T + tc - 1) / tc;
    float sc[2][TMAX];
    double t0 = now();
    cvt_job j = { .A = A, .idx = idx, .C = C, .K = K, .M = M };
    int prev = 0;
    for (int i = -1; i <= n; i++) {        /* the DSP runs chunk i during this step */
        int rn = i >= 0 && i < n ? (T - i * tc < tc ? T - i * tc : tc) : 0;
        const uint32_t xo = ar_off + (uint32_t)(i & 1) * XB, yo = ar_off + 2u * XB + (uint32_t)(i & 1) * YB;
        if (rn) {
            const uint32_t job[8] = { type, (uint32_t)K, (uint32_t)M, (uint32_t)rn, xo, yo, 1, wd };
            npu_gdn_post(job, 8);
        }
        j.drn = i >= 1 ? prev : 0; j.dr0 = (i - 1) * tc;
        j.y = ar + 2 * (size_t)XB + (size_t)((i - 1) & 1) * YB; j.ys = sc[(i - 1) & 1];
        j.stn = 0;
        float next_sc[TMAX];
        if (i + 1 < n) {
            j.st0 = (i + 1) * tc; j.stn = T - j.st0 < tc ? T - j.st0 : tc;
            j.x = (uint16_t *)(ar + (size_t)((i + 1) & 1) * XB); j.xs = next_sc;
        }
        atomic_store(&j.next, 0);
        if (j.drn || j.stn) pool_run(pool, cvt_worker, &j, TMAX + j.stn);
        for (int t = 0; t < j.stn; t++) sc[(i + 1) & 1][t] = next_sc[t];
        if (rn) {
            double w0 = now(), us = 0;
            if (npu_gdn_wait(&us)) { up = 0; fprintf(stderr, "npu mm: DSP lost, continuing on the CPU\n"); return 0; }
            t_wait += now() - w0; t_dsp += us * 1e-6; n_jobs++;
        }
        prev = rn;
    }
    n_calls++; t_all += now() - t0;
    if (atomic_load(&j.bad)) { n_redo++; return 0; }
    return 1;
}
