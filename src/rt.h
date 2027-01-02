#pragma once
/* Shared by the looped models (ink2.c, dory.c): scratch arena, vector math, parallel
 * products of quantized matrices with int16 activations, and weight loading. */
#include "gguf.h"
#include "pool.h"
#include "quant.h"
#include "pack8.h"
#include "sme.h"
#include "npu_mm.h"
#include "gpu.h"
#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#define RT_FIELDS gguf_file g; int fd_g; pool_t *pool; int nth; uint8_t *sbuf; size_t sused, scap; int pk, pk_h32, pk_h256, pk_h16, pk_unp, pk_i8_off, npu_on, npu_mint   /* pk: 1 = some matrices packed, 2 = all of them */
typedef struct { RT_FIELDS; } rt;
typedef struct { uint32_t type; const uint8_t *w; int n_in, n_out; size_t rb; p8_fn p8; p8_i8_fn p8i8; int raw, d256; long long file_off; } mat;   /* p8/p8i8: eight rows per rb * 8 bytes */
typedef struct {                        /* activations of one input matrix; pl = planar copy for one-token kernels */
    int T; const float *x; int n; int8_t *hl; float *dy, *bs; int8_t *pl;
    int8_t *px; float *pd; int32_t *p16, *p32, *pb8;            /* for int16 packed matrices */
    int8_t *q32, *q32p, *q256, *q256p; float *d32, *d256; int32_t *s32, *b16, *b32; /* for int8 packed matrices */
    uint16_t *ap; float *sa;                                    /* for SME f16 prefill */
} act;
typedef struct {
    q4_hl_mt_fn fn; q4_row1_fn f1; const uint8_t *w; size_t rb; int n_in, n_out, nt;
    const int8_t **xs; const float **dys, **bss; const float **xf; float **ys; uint32_t type;
    p8_fn p8; const p8_act *pa; p8_i8_fn p8i8; p8_i8_batch ia; int raw; /* raw: rows as in the file, packed eight at a time while computing */
    const uint16_t *ap; const float *sa; float *y_base; size_t y_ldc;
    const float *x_raw; long long file_off; const mat *mat_src;
} task;
static int exact_mode;
static int rt_defer_off;
static __attribute__((unused)) double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static __attribute__((unused)) int envi(const char *k, int d) {
    const char *s = getenv(k);
    if (!s || !*s) return d;
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno || end == s || *end) return d;
    if (v > INT_MAX) return INT_MAX;
    if (v < INT_MIN) return INT_MIN;
    return (int)v;
}
static __attribute__((unused)) int rt_p8_i8_on(void) { static int v = -1; if (v < 0) v = envi("FOLD8_P8_I8", 1); return v; }
static __attribute__((unused)) int rt_sme_min_for(int is_xq) {
    static int v = -2;
    if (v == -2) { const char *s = getenv("FOLD8_RT_SME"); v = s && *s ? atoi(s) : -1; }
    if (v >= 0) return v;
    return is_xq ? 24 : 64;
}
static __attribute__((unused)) void *rt_sget(rt *m, size_t n) {
    n = (n + 63) & ~(size_t)63;
    if (m->sused + n > m->scap) { fprintf(stderr, "scratch arena too small\n"); abort(); }
    void *p = m->sbuf + m->sused; m->sused += n; return p;
}
static __attribute__((unused)) float *rt_sgetf(rt *m, size_t n) { return (float *)rt_sget(m, n * 4); }

/* Prompt length from which the NPU reads Dory and Gemma. Every batch copies all weights to it, whatever its length:
 * 24 tokens took Dory 1.4 s there and 0.4 s on the CPU; the two meet near 128 (2027-01-01). */
enum { RT_NPU_MINT = 128 };

/* ---- vector math ---- */
static inline float32x4_t vexp(float32x4_t x) {
    /* Cephes-style exp, relative error ~2e-7 */
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0f)), vdupq_n_f32(88.0f));
    float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, n, vdupq_n_f32(0.693359375f)), n, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vaddq_f32(vfmaq_f32(r, vmulq_f32(r, r), p), vdupq_n_f32(1.0f));
    return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(p), vshlq_n_s32(vcvtq_s32_f32(n), 23)));
}
static inline float32x4_t vsigm(float32x4_t x) { float32x4_t o = vdupq_n_f32(1); return vdivq_f32(o, vaddq_f32(o, vexp(vnegq_f32(x)))); }
static inline float32x4_t vtanh_(float32x4_t x) {
    float32x4_t o = vdupq_n_f32(1), e = vexp(vaddq_f32(x, x));
    return vbslq_f32(vcltq_f32(vabsq_f32(x), vdupq_n_f32(1e-3f)), x, vdivq_f32(vsubq_f32(e, o), vaddq_f32(e, o)));
}
static __attribute__((unused)) float dotf(const float *a, const float *b, int n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));         s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8)); s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}
static __attribute__((unused)) void rmsnorm(const float *x, const float *w, float *y, int n, float eps) {
    const float k = 1.0f / sqrtf(dotf(x, x, n) / (float)n + eps);
    const float32x4_t vk = vdupq_n_f32(k);
    int i = 0;
    if (w) {
        for (; i + 16 <= n; i += 16) {
            vst1q_f32(y + i,      vmulq_f32(vmulq_f32(vld1q_f32(x + i),      vk), vld1q_f32(w + i)));
            vst1q_f32(y + i + 4,  vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4),  vk), vld1q_f32(w + i + 4)));
            vst1q_f32(y + i + 8,  vmulq_f32(vmulq_f32(vld1q_f32(x + i + 8),  vk), vld1q_f32(w + i + 8)));
            vst1q_f32(y + i + 12, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 12), vk), vld1q_f32(w + i + 12)));
        }
        for (; i + 4 <= n; i += 4)
            vst1q_f32(y + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vk), vld1q_f32(w + i)));
        for (; i < n; i++) y[i] = x[i] * k * w[i];
    } else {
        for (; i + 16 <= n; i += 16) {
            vst1q_f32(y + i,      vmulq_f32(vld1q_f32(x + i),      vk));
            vst1q_f32(y + i + 4,  vmulq_f32(vld1q_f32(x + i + 4),  vk));
            vst1q_f32(y + i + 8,  vmulq_f32(vld1q_f32(x + i + 8),  vk));
            vst1q_f32(y + i + 12, vmulq_f32(vld1q_f32(x + i + 12), vk));
        }
        for (; i + 4 <= n; i += 4)
            vst1q_f32(y + i, vmulq_f32(vld1q_f32(x + i), vk));
        for (; i < n; i++) y[i] = x[i] * k;
    }
}
static __attribute__((unused)) void clip(float *x, const float *s, int n, float thr) {
    if (s) for (int i = 0; i < n; i++) x[i] *= s[i];
    float l = sqrtf(dotf(x, x, n));
    if (l > thr) { l = thr / l; for (int i = 0; i < n; i++) x[i] *= l; }
}

/* ---- parallel matrix products ---- */
typedef struct { const task *tk; const int *cum; int ntask, chunk; atomic_int next; } runner;
static __attribute__((unused)) int rt_sme_eligible(const task *k) {
    if (!k->ap || !k->y_base || !k->p8 || k->n_in % 32 != 0) return 0;
    const int xq = k->type == Q4_T_Q4_0 || k->type == Q4_T_Q8_0;
    if (!xq && k->type != Q4_T_Q4_K && k->type != Q4_T_Q5_K && k->type != Q4_T_Q6_K && k->type != Q4_T_IQ4_XS) return 0;
    const int thr = rt_sme_min_for(xq);
    return thr > 0 && k->nt >= thr;
}
/* xp_pack consumes eight rows.  A streamed matrix can end in a partial group;
 * pad that group in private memory instead of reading into the next allocation. */
static __attribute__((unused)) void rt_xp_pack_raw(uint32_t type, const uint8_t *w, size_t rb, int n, int rows, uint8_t *out) {
    if (rows >= 8) { xp_pack(type, w, rb, n, out); return; }
    static __thread uint8_t *pad; static __thread size_t padc;
    const size_t need = (size_t)8 * rb;
    if (padc < need) { free(pad); pad = malloc(need); if (!pad) abort(); padc = need; }
    if (rows > 0) memcpy(pad, w, (size_t)rows * rb);
    memset(pad + (size_t)rows * rb, 0, need - (size_t)rows * rb);
    xp_pack(type, pad, rb, n, out);
}
static __attribute__((unused)) void run_rows(const task *k, int r0, int r1) {
    if (rt_sme_eligible(k)) {
        const int K = k->n_in;
        const int xq = k->type == Q4_T_Q4_0 || k->type == Q4_T_Q8_0;
        const size_t b8 = k->raw ? xp_bytes(k->type, K) : k->rb * 8;
        static __thread uint16_t *wp; static __thread size_t wpc;
        static __thread float *wf; static __thread size_t wfc;
        static __thread uint8_t *pb; static __thread size_t pbc;
        const size_t need_wp = (size_t)32 * K * 2;
        if (wpc < need_wp) { free(wp); if (posix_memalign((void **)&wp, 64, need_wp)) abort(); wpc = need_wp; }
        if (!xq) {
            const size_t need_wf = (size_t)32 * K * 4;
            if (wfc < need_wf) { free(wf); if (posix_memalign((void **)&wf, 64, need_wf)) abort(); wfc = need_wf; }
        }
        if (k->raw && pbc < 2 * b8) { free(pb); pb = malloc(2 * b8); pbc = 2 * b8; }
        float sw[32];
        for (int r = r0; r < r1; r += 32) {
            const int nr = r1 - r < 32 ? r1 - r : 32;
            if (xq) {
                for (int h = 0; h < 2 && h * 16 < nr; h++) {
                    const int nh = nr - h * 16 < 16 ? nr - h * 16 : 16;
                    const uint8_t *src;
                    if (k->raw) {
                        for (int b = 0; b < 2 && b * 8 < nh; b++) {
                            const int rows = nh - b * 8 < 8 ? nh - b * 8 : 8;
                            rt_xp_pack_raw(k->type, k->w + (size_t)(r + h * 16 + b * 8) * k->rb, k->rb, K, rows, pb + (size_t)b * b8);
                        }
                        src = pb;
                    } else {
                        src = k->w + (size_t)((r + h * 16) / 8) * b8;
                    }
                    uint32_t *dst = (uint32_t *)wp + (size_t)h * (K / 2) * 16;
                    if (k->type == Q4_T_Q4_0) xp_q4_0_to_sme16(src, nh, K, dst, sw + h * 16);
                    else                      xp_q8_0_to_sme16(src, nh, K, dst, sw + h * 16);
                }
            } else {
                const int nblk = (nr + 7) / 8;
                for (int b = 0; b < nblk; b++)
                    p8_dequant8(k->type, k->w + (size_t)(r / 8 + b) * b8, K, wf + (size_t)b * 8 * K);
                sme_pack_w(wf, nr, K, wp, sw);
            }
            sme_gemm_panel(k->ap, k->sa, k->nt, K, wp, sw, nr, k->y_base, k->y_ldc, (size_t)r);
        }
        return;
    }
    if (k->p8i8) {
        float o[64]; const size_t b8 = k->raw ? xp_bytes(k->type, k->n_in) : k->rb * 8;
        static __thread uint8_t *pb; static __thread size_t pbc;
        if (k->raw && pbc < b8) { free(pb); pb = malloc(b8); pbc = b8; }
        for (int r = r0; r < r1; r += 8) for (int t = 0; t < k->nt; t += 8) {
            const int nt = k->nt - t < 8 ? k->nt - t : 8;
            const int nr = r1 - r < 8 ? r1 - r : 8;
            const uint8_t *w = k->w + (size_t)(k->raw ? r : r / 8) * (k->raw ? k->rb : b8);
            if (k->raw) { if (!t) rt_xp_pack_raw(k->type, w, k->rb, k->n_in, nr, pb); w = pb; }
            k->p8i8(w, &k->ia, t, nt, k->n_in, o);
            for (int j = 0; j < nt; j++) memcpy(k->ys[t + j] + r, o + 8 * j, 4 * (size_t)nr);
        }
        return;
    }
    if (k->p8) {
        float o[32]; const size_t b8 = k->raw ? xp_bytes(k->type, k->n_in) : k->rb * 8;
        static __thread uint8_t *pb; static __thread size_t pbc;
        if (k->raw && pbc < b8) { free(pb); pb = malloc(b8); pbc = b8; }
        for (int r = r0; r < r1; r += 8) for (int t = 0; t < k->nt; t += 4) {
            const int nt = k->nt - t < 4 ? k->nt - t : 4;
            const int nr = r1 - r < 8 ? r1 - r : 8;
            const uint8_t *w = k->w + (size_t)(k->raw ? r : r / 8) * (k->raw ? k->rb : b8);
            if (k->raw) { if (!t) rt_xp_pack_raw(k->type, w, k->rb, k->n_in, nr, pb); w = pb; }
            k->p8(w, k->pa + t, nt, k->n_in, o);
            for (int j = 0; j < nt; j++) memcpy(k->ys[t + j] + r, o + 8 * j, 4 * (size_t)nr);
        }
        return;
    }
    for (int t = 0; t < k->nt; t += 4) {
        int nt = k->nt - t < 4 ? k->nt - t : 4;
        if (k->fn && exact_mode && k->xf) {                  /* INK2_EXACT=1: float weights and activations, for validation */
            static __thread float *row; static __thread int row_cap;
            if (k->n_in > row_cap) { float *nr = realloc(row, sizeof(float) * (size_t)k->n_in); if (!nr) abort(); row = nr; row_cap = k->n_in; }
            for (int r = r0; r < r1; r++) { q4_dequant_row(k->type, k->w + r * k->rb, row, (uint64_t)k->n_in); for (int j = t; j < t + nt; j++) k->ys[j][r] = dotf(row, k->xf[j], k->n_in); }
            continue;
        }
        if (!k->fn) {
            for (int j = t; j < t + nt; j++)
                for (int r = r0; r < r1; r++) k->ys[j][r] = dotf((const float *)(const void *)(k->w + r * k->rb), k->xf[j], k->n_in);
            continue;
        }
        if (k->f1) { for (int r = r0; r < r1; r++) k->ys[0][r] = k->f1(k->w + r * k->rb, k->xs[0], k->dys[0], k->bss[0], (uint64_t)k->n_in); continue; }
        float o[8];
        for (int r = r0; r < r1; r += 2) {
            const uint8_t *w0 = k->w + r * k->rb, *w1 = r + 1 < r1 ? w0 + k->rb : w0;
            k->fn(w0, w1, k->xs + t, k->dys + t, k->bss + t, (uint64_t)k->n_in, nt, o);
            for (int j = 0; j < nt; j++) { k->ys[t + j][r] = o[2 * j]; if (r + 1 < r1) k->ys[t + j][r + 1] = o[2 * j + 1]; }
        }
    }
}
static __attribute__((unused)) void run_worker(void *a, int tid, int nt, int n) {
    (void)tid; (void)nt; (void)n;
    runner *R = a; int c, k = 0;
    while ((c = atomic_fetch_add_explicit(&R->next, 1, memory_order_relaxed)) < R->cum[R->ntask]) {
        while (c >= R->cum[k + 1]) k++;
        int r0 = (c - R->cum[k]) * R->chunk, r1 = r0 + R->chunk;
        if (r1 > R->tk[k].n_out) r1 = R->tk[k].n_out;
        run_rows(&R->tk[k], r0, r1);
    }
}
static __attribute__((unused)) act rt_quantize(rt *m, const float *x, const float *const *rows, int T, int n);
static __attribute__((unused)) task rt_mk(rt *m, const mat *w, const act *c, float *y);
static __attribute__((unused)) int rt_npu_ok(const rt *m, uint32_t type, int K, int M, int T, long long foff) {
    if (!m->npu_on || m->fd_g < 0 || foff < 0 || T < m->npu_mint || exact_mode) return 0;
    if (type != Q4_T_Q4_0 && type != Q4_T_Q4_K && type != Q4_T_Q5_K && type != Q4_T_Q6_K && type != Q4_T_Q8_0) return 0;
    return K >= 256 && (K & 255) == 0 && (uint64_t)K * (uint64_t)M >= (512u << 10);
}
static __attribute__((unused)) int rt_gpu_mm_ok(const rt *m, uint32_t type, int K, int M, int T, long long foff) {
    if (m->npu_on || !gpu_requested(0) || exact_mode) return 0;
    if (m->fd_g < 0 && foff < 0) return 0;
    int gm = gpu_mode();
    if (gm != GPU_MODE_ALL && gm != GPU_MODE_PREFILL && gm != GPU_MODE_DECODE) return 0;
    static int mint_p = -1, want = 0;
    static uint64_t min_macs = 0;
    static int init = 0;
    if (!init) {
        want = envi("FOLD8_GPU_MM", 0) || gpu_strict() || gm == GPU_MODE_DECODE;      /* only on request: a cool GPU read Gemma at 31 tok/s, four CPU cores at 63 (2027-01-01) */
        mint_p = envi("FOLD8_GPU_MM_MINT", 16);
        int mm = envi("FOLD8_GPU_MIN_MACS", 262144);
        min_macs = mm > 0 ? (uint64_t)mm : 0;
        init = 1;
    }
    if (!want) return 0;
    if (gm == GPU_MODE_DECODE) { if (T < 1) return 0; }
    else { if (T < mint_p) return 0; }
    if (type == Q4_T_Q4_0 || type == Q4_T_Q8_0) { if (K < 256 || (K & 31) != 0) return 0; }
    else if (type == Q4_T_Q4_K || type == Q4_T_Q5_K || type == Q4_T_Q6_K) { if (K < 256 || (K & 255) != 0) return 0; }
    else return 0;
    return (uint64_t)K * (uint64_t)M >= min_macs;
}
static __attribute__((unused)) void rt_run_tasks(rt *m, const task *tk, int n) {
    if (n <= 0) return;
    size_t mark = m->sused;
    if (m->npu_on) {
        task *rem = rt_sget(m, sizeof(task) * (size_t)n);
        int nr = 0;
        npu_mm_batch_item bi[16];
        int bidx[16], nb = 0;
        for (int i = 0; i < n; i++) {
            const task *k = &tk[i];
            if (nb < 16 && k->x_raw && k->y_base && rt_npu_ok(m, k->type, k->n_in, k->n_out, k->nt, k->file_off)) {
                bi[nb] = (npu_mm_batch_item){
                    .type = k->type,
                    .fd = (k->raw && k->w) ? -1 : m->fd_g,
                    .file_off = (k->raw && k->w) ? -1 : k->file_off,
                    .raw_w = (k->raw && k->w) ? k->w : NULL,
                    .K = k->n_in, .M = k->n_out, .T = k->nt,
                    .lda = k->n_in, .ldc = (int)k->y_ldc,
                    .A = k->x_raw, .C = k->y_base
                };
                bidx[nb++] = i;
            } else {
                rem[nr++] = *k;
            }
        }
        if (nb > 0 && !npu_mm_run_batch(m->pool, bi, nb)) {
            if (!npu_mm_ready()) m->npu_on = 0;
            /* Rebuild CPU fallback tasks for any NPU items whose quantization was deferred */
            for (int b = 0; b < nb; b++) {
                const task *k = &tk[bidx[b]];
                if (k->mat_src && !k->p8i8 && !k->p8 && !k->fn) {
                    const int saved = m->npu_on; m->npu_on = 0;
                    act fa = rt_quantize(m, k->x_raw, NULL, k->nt, k->n_in);
                    task fk = rt_mk(m, k->mat_src, &fa, k->y_base);
                    fk.y_ldc = k->y_ldc;
                    for (int t = 0; t < k->nt; t++) fk.ys[t] = k->ys[t];
                    m->npu_on = saved;
                    rem[nr++] = fk;
                } else {
                    rem[nr++] = *k;
                }
            }
        }
        if (nr == 0) { m->sused = mark; return; }
        tk = rem; n = nr;
    } else if (gpu_requested(0) && !exact_mode) {
        task *rem = rt_sget(m, sizeof(task) * (size_t)n);
        int nr = 0;
        gpu_mm_item gi[16];
        int gidx[16], ng = 0;
        for (int i = 0; i < n; i++) {
            const task *k = &tk[i];
            if (ng < 16 && k->x_raw && k->y_base && rt_gpu_mm_ok(m, k->type, k->n_in, k->n_out, k->nt, k->file_off)) {
                gi[ng] = (gpu_mm_item){
                    .type = k->type,
                    .fd = (k->raw && k->w) ? -1 : m->fd_g,
                    .file_off = (k->raw && k->w) ? -1 : k->file_off,
                    .raw_w = (k->raw && k->w) ? k->w : NULL,
                    .K = k->n_in, .M = k->n_out, .T = k->nt,
                    .lda = k->n_in, .ldc = (int)k->y_ldc,
                    .A = k->x_raw, .C = k->y_base
                };
                gidx[ng++] = i;
            } else {
                rem[nr++] = *k;
            }
        }
        if (ng > 0 && !gpu_mm_run_batch(gi, ng)) {
            if (gpu_strict()) { fprintf(stderr, "gpu-strict: GPU dense matmul failed\n"); abort(); }
            for (int b = 0; b < ng; b++) {
                const task *k = &tk[gidx[b]];
                if (k->mat_src && !k->p8i8 && !k->p8 && !k->fn) {
                    const int saved = rt_defer_off; rt_defer_off = 1;
                    act fa = rt_quantize(m, k->x_raw, NULL, k->nt, k->n_in);
                    task fk = rt_mk(m, k->mat_src, &fa, k->y_base);
                    fk.y_ldc = k->y_ldc;
                    for (int t = 0; t < k->nt; t++) fk.ys[t] = k->ys[t];
                    rt_defer_off = saved;
                    rem[nr++] = fk;
                } else {
                    rem[nr++] = *k;
                }
            }
        }
        if (nr == 0) { m->sused = mark; return; }
        tk = rem; n = nr;
    }
    int *cum = rt_sget(m, sizeof(int) * (size_t)(n + 1)); long rows = 0;
    int any_sme = 0;
    for (int i = 0; i < n; i++) { rows += tk[i].n_out; if (rt_sme_eligible(&tk[i])) any_sme = 1; }
    int chunk = (int)(rows / (m->nth * 10)); chunk = chunk < 16 ? 16 : chunk > 512 ? 512 : chunk;
    if (any_sme) { chunk = (chunk + 31) & ~31; if (chunk < 32) chunk = 32; }
    else chunk &= ~7;
    cum[0] = 0;
    for (int i = 0; i < n; i++) cum[i + 1] = cum[i] + (tk[i].n_out + chunk - 1) / chunk;
    runner R = { tk, cum, n, chunk, 0 };
    pool_run(m->pool, run_worker, &R, m->nth);
    m->sused = mark;
}
typedef struct { act *a; const float *const *rows; } qjob;
static __attribute__((unused)) void quant_worker(void *a, int tid, int nt, int n) {
    qjob *q = a; act *c = q->a;
    const int t0 = n * tid / nt, t1 = n * (tid + 1) / nt;
    for (int t = t0; t < t1; t++) {
        const float *src = q->rows ? q->rows[t] : c->x + (size_t)t * c->n;
        if (c->q32) p8_quant_i8_32(src, c->q32 + (size_t)t * c->n, c->d32 + (size_t)t * (c->n / 32), c->s32 ? c->s32 + (size_t)t * (c->n / 32) : NULL, c->n);
        if (c->q256) p8_quant_i8_256(src, c->q256 + (size_t)t * c->n, c->d256 + (size_t)t * (c->n / 256), c->b16 + (size_t)t * (c->n / 16), c->b32 + (size_t)t * (c->n / 32), c->n);
        if (c->px) p8_quant(src, c->px + (size_t)t * 2 * c->n, c->pd + (size_t)t * ((c->n + 255) / 256), c->p16 + (size_t)t * (c->n / 16), c->p32 + (size_t)t * (c->n / 32), c->pb8 ? c->pb8 + (size_t)t * (c->n / 8) : NULL, c->n);
        if (c->hl) q4_quant_row_q8k_hl(src, c->hl + (size_t)t * 2 * c->n, c->dy + (size_t)t * (c->n / 32), c->bs + (size_t)t * (c->n / 32), (uint64_t)c->n);
    }
}
typedef struct { act *a; int np; } pjob;
static __attribute__((unused)) void pair_worker(void *a, int tid, int nt, int n) {
    pjob *p = a; act *c = p->a;
    const int p0 = n * tid / nt, p1 = n * (tid + 1) / nt;
    for (int pr = p0; pr < p1; pr++) {
        const int t0 = 2 * pr, t1 = t0 + 1 < c->T ? t0 + 1 : t0;
        if (c->q32p) p8_pair_i8(c->q32 + (size_t)t0 * c->n, c->q32 + (size_t)t1 * c->n, c->q32p + (size_t)pr * 2 * c->n, c->n);
        if (c->q256p) p8_pair_i8(c->q256 + (size_t)t0 * c->n, c->q256 + (size_t)t1 * c->n, c->q256p + (size_t)pr * 2 * c->n, c->n);
    }
}
typedef struct { act *a; } sajob;
static __attribute__((unused)) void sa_worker(void *a, int tid, int nt, int n) {
    sajob *s = a; act *c = s->a; (void)n;
    const int ntb = (c->T + 31) / 32 * 2;
    sme_pack_a_range(c->x, NULL, c->T, c->n, c->ap, c->sa, ntb * tid / nt, ntb * (tid + 1) / nt);
}
static __attribute__((unused)) act rt_quantize(rt *m, const float *x, const float *const *rows, int T, int n) {
    act c = { .T = T, .x = x, .n = n };
    if (!rt_defer_off && !rows && !exact_mode && n >= 256) {
        if (m->npu_on && T >= m->npu_mint && (n & 255) == 0)
            return c;   /* defer CPU quantization until an un-offloaded matrix actually needs it */
        if (!m->npu_on && (n & 31) == 0 && rt_gpu_mm_ok(m, Q4_T_Q4_0, n, 1024, T, 0))
            return c;
    }
    const int pk = n % 32 ? 0 : m->pk;
    const int thr32 = rt_sme_min_for(1), thr_k = rt_sme_min_for(0);
    const int has32 = m->pk_h32 || (!m->pk_h256 && !m->pk_h16);
    const int hask = m->pk_h256 || m->pk_h16;
    const int sme32 = has32 && thr32 > 0 && T >= thr32;
    const int smek = hask && thr_k > 0 && T >= thr_k;
    const int use_sme = pk && !rows && !exact_mode && n % 32 == 0 && sme_available() && (sme32 || smek);
    const int i8 = rt_p8_i8_on();
    const int any_flag = m->pk_h32 || m->pk_h256 || m->pk_h16;
    const int want32 = pk && i8 && !(use_sme && sme32) && (!any_flag || m->pk_h32);
    const int want256 = pk && i8 && !(use_sme && smek) && (n % 256 == 0) && (!any_flag || m->pk_h256);
    const int want_p8 = pk && ((!(use_sme && smek) && !i8) || m->pk_h16);
    if (pk < 2 || m->pk_unp) { c.hl = rt_sget(m, (size_t)T * 2 * n); c.dy = rt_sgetf(m, (size_t)T * (n / 32)); c.bs = rt_sgetf(m, (size_t)T * (n / 32)); }
    if (want_p8) { c.px = rt_sget(m, (size_t)T * 2 * n); c.pd = rt_sgetf(m, (size_t)T * ((n + 255) / 256)); c.p16 = rt_sget(m, (size_t)T * (n / 16) * 4); c.p32 = rt_sget(m, (size_t)T * (n / 32) * 4); }
    if (want32) { c.q32 = rt_sget(m, (size_t)T * n); c.d32 = rt_sgetf(m, (size_t)T * (n / 32)); c.s32 = rt_sget(m, (size_t)T * (n / 32) * 4); }
    if (want256) { c.q256 = rt_sget(m, (size_t)T * n); c.d256 = rt_sgetf(m, (size_t)T * (n / 256)); c.b16 = rt_sget(m, (size_t)T * (n / 16) * 4); c.b32 = rt_sget(m, (size_t)T * (n / 32) * 4); }
    if (use_sme) {
        c.ap = rt_sget(m, sme_ap_elems(T, n) * 2);
        c.sa = rt_sgetf(m, (size_t)T + 32);
        sajob sj = { &c };
        pool_run(m->pool, sa_worker, &sj, m->nth);
    }
    if (c.hl || c.px || c.q32 || c.q256) {
        qjob q = { &c, rows };
        if (T >= 2 && (size_t)T * n >= 8192) pool_run(m->pool, quant_worker, &q, T); else quant_worker(&q, 0, 1, T);
    }
    if (T >= 2 && (want32 || want256)) {
        const int np = (T + 1) / 2;
        if (want32) c.q32p = rt_sget(m, (size_t)np * 2 * n);
        if (want256) c.q256p = rt_sget(m, (size_t)np * 2 * n);
        pjob pj = { &c, np };
        if (np >= 2 && (size_t)np * n >= 8192) pool_run(m->pool, pair_worker, &pj, np); else pair_worker(&pj, 0, 1, np);
    }
    if (T == 1 && c.hl) { c.pl = rt_sget(m, (size_t)2 * n); memcpy(c.pl, c.hl, (size_t)2 * n); q4_hl_to_planar(c.pl, (uint64_t)n); }
    return c;
}
/* y [T][n_out] = W x for a quantized activation set */
static __attribute__((unused)) task rt_mk(rt *m, const mat *w, const act *c, float *y) {
    int T = c->T; task k = { NULL, NULL, w->w, w->rb, w->n_in, w->n_out, T, NULL, NULL, NULL, NULL, rt_sget(m, sizeof(float *) * (size_t)T), 0, NULL, NULL, NULL, {0}, w->raw, c->ap, c->sa, y, (size_t)w->n_out, c->x, w->file_off, w };
    for (int t = 0; t < T; t++) k.ys[t] = y + (size_t)t * w->n_out;
    k.type = w->type;
    if (!rt_defer_off && (rt_npu_ok(m, w->type, w->n_in, w->n_out, T, w->file_off) ||
                          rt_gpu_mm_ok(m, w->type, w->n_in, w->n_out, T, w->file_off)) && c->x) return k;
    /* If rt_quantize deferred CPU quantization (npu/gpu), quantize lazily for CPU fallback matrices */
    act tmp_a;
    if (w->type != Q4_T_F32 && !exact_mode && !c->q32 && !c->q256 && !c->px && !c->hl && !c->ap && c->x) {
        const int saved = rt_defer_off; rt_defer_off = 1;
        tmp_a = rt_quantize(m, c->x, NULL, T, c->n);
        rt_defer_off = saved;
        c = &tmp_a;
        k.ap = c->ap; k.sa = c->sa;
    }
    if (w->type == Q4_T_F32 || exact_mode) {
        k.xf = rt_sget(m, sizeof(float *) * (size_t)T);
        for (int t = 0; t < T; t++) k.xf[t] = c->x + (size_t)t * c->n;
        if (w->type == Q4_T_F32) return k;
    }
    if (w->p8i8 && (w->d256 ? c->q256 != NULL : c->q32 != NULL)) {
        k.p8i8 = w->p8i8; k.p8 = w->p8; k.raw = w->raw;
        if (w->d256) k.ia = (p8_i8_batch){ c->q256, c->q256p, c->d256, c->b16, c->b32, c->n / 256, c->n / 16, c->n / 32 };
        else         k.ia = (p8_i8_batch){ c->q32,  c->q32p,  c->d32,  NULL,   c->s32, c->n / 32,  0,         c->n / 32 };
        return k;
    }
    if (w->p8) {
        p8_act *a = rt_sget(m, sizeof(p8_act) * (size_t)T); k.p8 = w->p8; k.pa = a; k.raw = w->raw;
        for (int t = 0; t < T; t++) a[t] = (p8_act){ c->px + (size_t)t * 2 * c->n, c->pd + (size_t)t * ((c->n + 255) / 256), c->p16 + (size_t)t * (c->n / 16), c->p32 + (size_t)t * (c->n / 32), NULL };
        return k;
    }
    k.fn = q4_hl_mt_for(w->type);
    k.xs = rt_sget(m, sizeof(void *) * (size_t)T); k.dys = rt_sget(m, sizeof(void *) * (size_t)T); k.bss = rt_sget(m, sizeof(void *) * (size_t)T);
    for (int t = 0; t < T; t++) { k.xs[t] = c->hl + (size_t)t * 2 * c->n; k.dys[t] = c->dy + (size_t)t * (c->n / 32); k.bss[t] = c->bs + (size_t)t * (c->n / 32); }
    if (T == 1 && c->pl && (k.f1 = q4_row1_for(w->type))) k.xs[0] = c->pl;
    return k;
}

struct dma_req { uint64_t len; uint32_t fd, fd_flags; uint64_t heap_flags; };
#define DMA_ALLOC _IOWR('H', 0, struct dma_req)
static uint8_t *seg, *seg_end; static size_t pinned;
/* dense weights live in dma-buf memory (not swappable on Android), malloc as fallback */
static __attribute__((unused)) uint8_t *dalloc(size_t n) {
    n = (n + 63) & ~(size_t)63;
    if (!seg || seg + n > seg_end) {
        static int hfd = -2; size_t sz = n > (64u << 20) ? n : (64u << 20); sz = (sz + 4095) & ~(size_t)4095;
        if (hfd == -2) hfd = envi("FOLD8_DENSE_PIN", 1) ? open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC) : -1;
        struct dma_req r = { .len = sz, .fd_flags = O_RDWR | O_CLOEXEC }; void *p = MAP_FAILED;
        if (hfd >= 0 && !ioctl(hfd, DMA_ALLOC, &r)) { p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_SHARED, (int)r.fd, 0); close((int)r.fd); }
        if (p == MAP_FAILED) p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) { fprintf(stderr, "out of memory\n"); abort(); }
        seg = p; seg_end = seg + sz;
    }
    uint8_t *p = seg; seg += n; pinned += n; return p;
}
static __attribute__((unused)) void rt_readw(rt *m, const gguf_tensor *t, void *dst, size_t n) {
    off_t o = (off_t)((const uint8_t *)t->data - (const uint8_t *)m->g.maps[0]); size_t d = 0;
    while (d < n) { ssize_t k = pread(m->fd_g, (char *)dst + d, n - d, o + (off_t)d); if (k <= 0) { fprintf(stderr, "read error\n"); abort(); } d += (size_t)k; }
    posix_fadvise(m->fd_g, o, (off_t)n, POSIX_FADV_DONTNEED);
}
static __attribute__((unused)) gguf_tensor *rt_ten(rt *m, int il, const char *n, int need) {
    char b[96]; if (il >= 0) snprintf(b, sizeof b, "blk.%d.%s", il, n); else snprintf(b, sizeof b, "%s", n);
    gguf_tensor *t = gguf_find(&m->g, b);
    if (!t && need) { fprintf(stderr, "missing tensor %s\n", b); exit(1); }
    return t;
}
static __attribute__((unused)) const float *rt_vecf(rt *m, int il, const char *n, int need) {
    gguf_tensor *t = rt_ten(m, il, n, need); if (!t) return NULL;
    size_t c = 1; for (uint32_t i = 0; i < t->ndim; i++) c *= t->dims[i];
    size_t b = q4_row_bytes(t->type, c); uint8_t *tmp = malloc(b); float *f = (float *)(void *)dalloc(c * 4);
    rt_readw(m, t, tmp, b); q4_dequant_row(t->type, tmp, f, c); free(tmp); return f;
}
/* q8: small unquantized matrices are stored as Q8_0 */
static __attribute__((unused)) mat rt_matf(rt *m, int il, const char *n, int q8) {
    gguf_tensor *t = rt_ten(m, il, n, 1);
    const long long foff = (long long)((const uint8_t *)t->data - (const uint8_t *)m->g.maps[0]);
    mat w = { t->type, NULL, (int)t->dims[0], (int)t->dims[1], q4_row_bytes(t->type, t->dims[0]), NULL, NULL, 0, 0, foff };
    size_t b = w.rb * (size_t)w.n_out;
    const int i8 = rt_p8_i8_on();
    const int xq = t->type == Q4_T_Q4_0 || t->type == Q4_T_Q8_0;
    const int use_i8 = i8 && (!m->pk_i8_off || i8 >= 2);
    const int align = xq ? 32 : 256;
    p8_fn pf = xq ? xp_for(t->type) : p8_for(t->type);
    p8_i8_fn pi = xq ? xp_i8_for(t->type) : p8_i8_for(t->type);
    if (m->pk && !exact_mode && (pf || pi) && w.n_in % align == 0 && w.n_out % 8 == 0) {   /* read and repack 256 rows at a time */
        const size_t pb = xq ? xp_bytes(t->type, w.n_in) : p8_bytes(t->type, w.n_in); uint8_t *d = dalloc(pb * (size_t)(w.n_out / 8)), *tmp = malloc(w.rb * 256);
        for (int r = 0; r < w.n_out; r += 256) { gguf_tensor part = *t; const int k = w.n_out - r < 256 ? w.n_out - r : 256; part.data = (uint8_t *)(uintptr_t)t->data + (size_t)r * w.rb; rt_readw(m, &part, tmp, w.rb * (size_t)k); for (int j = 0; j < k; j += 8) (xq ? xp_pack : p8_pack)(t->type, tmp + (size_t)j * w.rb, w.rb, w.n_in, d + (size_t)((r + j) / 8) * pb); }
        free(tmp); w.w = d; w.rb = pb / 8; w.p8 = pf; w.p8i8 = use_i8 ? pi : NULL; w.d256 = !xq;
        if (use_i8 && pi) { if (xq) m->pk_h32 = 1; else m->pk_h256 = 1; } else m->pk_h16 = 1;
        return w;
    }
    if (q4_hl_mt_for(t->type)) { uint8_t *d = dalloc(b); rt_readw(m, t, d, b); w.w = d; m->pk_unp = 1; return w; }
    uint8_t *tmp = malloc(b); rt_readw(m, t, tmp, b); float *row = malloc(sizeof(float) * (size_t)w.n_in);
    const int pack_q8 = q8 && m->pk && !exact_mode && w.n_in % 32 == 0 && w.n_out % 8 == 0;
    w.type = q8 ? Q4_T_Q8_0 : Q4_T_F32; w.file_off = -1; w.rb = q4_row_bytes(w.type, (uint64_t)w.n_in); uint8_t *d = pack_q8 ? malloc(w.rb * (size_t)w.n_out) : dalloc(w.rb * (size_t)w.n_out);
    for (int r = 0; r < w.n_out; r++) { q4_dequant_row(t->type, tmp + (size_t)r * (b / (size_t)w.n_out), row, (uint64_t)w.n_in); if (q8) q4_quant_row_q8_0(row, d + (size_t)r * w.rb, (uint64_t)w.n_in); else memcpy(d + (size_t)r * w.rb, row, w.rb); }
    free(tmp); free(row);
    if (pack_q8) {
        const size_t pb = xp_bytes(Q4_T_Q8_0, w.n_in); uint8_t *pkd = dalloc(pb * (size_t)(w.n_out / 8));
        for (int r = 0; r < w.n_out; r += 8) xp_pack(Q4_T_Q8_0, d + (size_t)r * w.rb, w.rb, w.n_in, pkd + (size_t)(r / 8) * pb);
        free(d); w.w = pkd; w.rb = pb / 8; w.p8 = xp_for(Q4_T_Q8_0); w.p8i8 = use_i8 ? xp_i8_for(Q4_T_Q8_0) : NULL; w.d256 = 0;
        if (use_i8 && w.p8i8) m->pk_h32 = 1; else m->pk_h16 = 1;
        return w;
    }
    if (q8) m->pk_unp = 1;
    w.w = d; return w;
}
#define sget(m, ...) rt_sget(&(m)->rt_, __VA_ARGS__)
#define sgetf(m, ...) rt_sgetf(&(m)->rt_, __VA_ARGS__)
#define run_tasks(m, ...) rt_run_tasks(&(m)->rt_, __VA_ARGS__)
#define quantize(m, ...) rt_quantize(&(m)->rt_, __VA_ARGS__)
#define mk(m, ...) rt_mk(&(m)->rt_, __VA_ARGS__)
#define readw(m, ...) rt_readw(&(m)->rt_, __VA_ARGS__)
#define ten(m, ...) rt_ten(&(m)->rt_, __VA_ARGS__)
#define vecf(m, ...) rt_vecf(&(m)->rt_, __VA_ARGS__)
#define matf(m, ...) rt_matf(&(m)->rt_, __VA_ARGS__)
