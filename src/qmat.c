#define _GNU_SOURCE
#include "qmat.h"
#include <arm_neon.h>
#include <arm_fp16.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdatomic.h>
#include <time.h>

double qmat_t_quant = 0, qmat_t_gemm = 0;
static double qnow(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static inline float f16_to_f32(uint16_t u) {
    union { uint16_t u; float16_t f; } v;
    v.u = u;
    return (float)v.f;
}

void quantize_row_q8_0(const float *x, int k, int8_t *q, float *scale) {
    int nb = k / QK8_0;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + b * QK8_0;
        float32x4_t m0 = vdupq_n_f32(0), m1 = vdupq_n_f32(0);
        float32x4_t m2 = vdupq_n_f32(0), m3 = vdupq_n_f32(0);
        for (int i = 0; i < QK8_0; i += 16) {
            m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(xb + i)));
            m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(xb + i + 4)));
            m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(xb + i + 8)));
            m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(xb + i + 12)));
        }
        float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        float d = amax / 127.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        scale[b] = d;
        int8_t *qb = q + b * QK8_0;
        float32x4_t vid = vdupq_n_f32(id);
        for (int i = 0; i < QK8_0; i += 16) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i), vid));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 4), vid));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 8), vid));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 12), vid));
            int16x8_t h01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t h23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            int8x16_t v = vcombine_s8(vqmovn_s16(h01), vqmovn_s16(h23));
            vst1q_s8(qb + i, v);
        }
    }
}

typedef struct {
    const uint8_t *W;
    int n, k, nb, T;
    int npairs;              /* T/2 token pairs handled by the i8mm path */
    int use_i8mm;
    size_t row_bytes;
    const int8_t *aq;
    const float *as;
    float *C;
    const int8_t *act_pack;  /* [pair][block][4 x 16B] */
    const float *act_scale;  /* [pair][block][4 floats] */
} gemm_job;

/* returns (int8 dot of one 32-block) * weight block scale */
static inline float dot_block(const uint8_t *wp, const int8_t *ap) {
    uint16_t db;
    memcpy(&db, wp, 2);
    float wd = f16_to_f32(db);
    int8x16_t w0 = vld1q_s8((const int8_t *)(wp + 2));
    int8x16_t w1 = vld1q_s8((const int8_t *)(wp + 18));
    int32x4_t acc = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(ap));
    acc = vdotq_s32(acc, w1, vld1q_s8(ap + 16));
    return (float)vaddvq_s32(acc) * wd;
}

/* vdot path for a single row across all T tokens (4-token blocked) */
static void gemm_row(gemm_job *j, int row) {
    const uint8_t *wrow = j->W + (size_t)row * j->row_bytes;
    const int k = j->k, nb = j->nb, T = j->T, n = j->n;
    int t = 0;

    for (; t + 4 <= T; t += 4) {
        const int8_t *a0 = j->aq + (size_t)(t + 0) * k;
        const int8_t *a1 = j->aq + (size_t)(t + 1) * k;
        const int8_t *a2 = j->aq + (size_t)(t + 2) * k;
        const int8_t *a3 = j->aq + (size_t)(t + 3) * k;
        const float *s0 = j->as + (size_t)(t + 0) * nb;
        const float *s1 = j->as + (size_t)(t + 1) * nb;
        const float *s2 = j->as + (size_t)(t + 2) * nb;
        const float *s3 = j->as + (size_t)(t + 3) * nb;
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        const uint8_t *wp = wrow;
        for (int b = 0; b < nb; b++) {
            uint16_t db;
            memcpy(&db, wp, 2);
            float wd = f16_to_f32(db);
            int8x16_t w0 = vld1q_s8((const int8_t *)(wp + 2));
            int8x16_t w1 = vld1q_s8((const int8_t *)(wp + 18));
            int32x4_t c0 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(a0));
            c0 = vdotq_s32(c0, w1, vld1q_s8(a0 + 16));
            sum0 += (float)vaddvq_s32(c0) * (wd * s0[b]);
            int32x4_t c1 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(a1));
            c1 = vdotq_s32(c1, w1, vld1q_s8(a1 + 16));
            sum1 += (float)vaddvq_s32(c1) * (wd * s1[b]);
            int32x4_t c2 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(a2));
            c2 = vdotq_s32(c2, w1, vld1q_s8(a2 + 16));
            sum2 += (float)vaddvq_s32(c2) * (wd * s2[b]);
            int32x4_t c3 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(a3));
            c3 = vdotq_s32(c3, w1, vld1q_s8(a3 + 16));
            sum3 += (float)vaddvq_s32(c3) * (wd * s3[b]);
            wp += Q8_0_BLOCK_BYTES;
            a0 += 32; a1 += 32; a2 += 32; a3 += 32;
        }
        j->C[(size_t)(t + 0) * n + row] = sum0;
        j->C[(size_t)(t + 1) * n + row] = sum1;
        j->C[(size_t)(t + 2) * n + row] = sum2;
        j->C[(size_t)(t + 3) * n + row] = sum3;
    }

    for (; t < T; t++) {
        const int8_t *ap = j->aq + (size_t)t * k;
        const float *sp = j->as + (size_t)t * nb;
        const uint8_t *wp = wrow;
        float sum = 0.0f;
        for (int b = 0; b < nb; b++) {
            sum += dot_block(wp, ap) * sp[b];
            wp += Q8_0_BLOCK_BYTES;
            ap += 32;
        }
        j->C[(size_t)t * n + row] = sum;
    }
}

/* Quantize + prepack one token pair (2 tokens) for the i8mm path. */
typedef struct {
    const float *A;
    int k, nb, T, npairs, prepack;
    int8_t *aq;
    float *as;
    int8_t *act_pack;
    float *act_scale;
} qprep_job;

static void prepack_pair(qprep_job *q, int p, const int8_t *a0, const int8_t *a1,
                         const float *s0, const float *s1) {
    int nb = q->nb;
    int8_t *dst = q->act_pack + (size_t)p * nb * 64;
    float *dsc = q->act_scale + (size_t)p * nb * 4;
    for (int b = 0; b < nb; b++) {
        const int8_t *x0 = a0 + b * 32;
        const int8_t *x1 = a1 + b * 32;
        int8x16_t lo0 = vld1q_s8(x0);
        int8x16_t lo1 = vld1q_s8(x1);
        int8x16_t hi0 = vld1q_s8(x0 + 16);
        int8x16_t hi1 = vld1q_s8(x1 + 16);
        int8x16_t r0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(lo0), vreinterpretq_s64_s8(lo1)));
        int8x16_t r1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(lo0), vreinterpretq_s64_s8(lo1)));
        int8x16_t r2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(hi0), vreinterpretq_s64_s8(hi1)));
        int8x16_t r3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(hi0), vreinterpretq_s64_s8(hi1)));
        vst1q_s8(dst + b * 64 + 0, r0);
        vst1q_s8(dst + b * 64 + 16, r1);
        vst1q_s8(dst + b * 64 + 32, r2);
        vst1q_s8(dst + b * 64 + 48, r3);
        float f0 = s0[b], f1 = s1[b];
        float32x4_t sc = { f0, f1, f0, f1 };
        vst1q_f32(dsc + b * 4, sc);
    }
}

static void qprep_range(void *arg, int tid, int nt, int n) {
    qprep_job *q = (qprep_job *)arg;
    int a = (int)((long long)n * tid / nt);
    int b = (int)((long long)n * (tid + 1) / nt);
    const int k = q->k, nb = q->nb;
    if (!q->prepack) {
        for (int t = a; t < b; t++)
            quantize_row_q8_0(q->A + (size_t)t * k, k, q->aq + (size_t)t * k, q->as + (size_t)t * nb);
        return;
    }
    int np = q->npairs;
    for (int i = a; i < b; i++) {
        if (i < np) {
            int t0 = 2 * i, t1 = 2 * i + 1;
            int8_t *q0 = q->aq + (size_t)t0 * k, *q1 = q->aq + (size_t)t1 * k;
            float *s0 = q->as + (size_t)t0 * nb, *s1 = q->as + (size_t)t1 * nb;
            quantize_row_q8_0(q->A + (size_t)t0 * k, k, q0, s0);
            quantize_row_q8_0(q->A + (size_t)t1 * k, k, q1, s1);
            prepack_pair(q, i, q0, q1, s0, s1);
        } else {
            int t = 2 * np;
            quantize_row_q8_0(q->A + (size_t)t * k, k, q->aq + (size_t)t * k, q->as + (size_t)t * nb);
        }
    }
}

/* i8mm path: two output rows x two tokens at a time using SMMLA.
 * total lanes accumulate [row0*tok0, row0*tok1, row1*tok0, row1*tok1]. */
static void gemm_pair_rows(gemm_job *j, int r0, int r1) {
    const uint8_t *wr0 = j->W + (size_t)r0 * j->row_bytes;
    const uint8_t *wr1 = j->W + (size_t)r1 * j->row_bytes;
    const int nb = j->nb, k = j->k, n = j->n;

    /* per-block weight scale vectors for the row pair: {w0, w0, w1, w1} */
    float wsv[128 * 4];
    for (int b = 0; b < nb; b++) {
        uint16_t u0, u1;
        memcpy(&u0, wr0 + (size_t)b * Q8_0_BLOCK_BYTES, 2);
        memcpy(&u1, wr1 + (size_t)b * Q8_0_BLOCK_BYTES, 2);
        float f0 = f16_to_f32(u0), f1 = f16_to_f32(u1);
        wsv[b * 4 + 0] = f0; wsv[b * 4 + 1] = f0;
        wsv[b * 4 + 2] = f1; wsv[b * 4 + 3] = f1;
    }

    for (int p = 0; p < j->npairs; p++) {
        const int8_t *ap = j->act_pack + (size_t)p * nb * 64;
        const float *asp = j->act_scale + (size_t)p * nb * 4;
        float32x4_t total = vdupq_n_f32(0.0f);
        const uint8_t *wp0 = wr0, *wp1 = wr1;
        for (int b = 0; b < nb; b++) {
            int8x16_t lo0 = vld1q_s8((const int8_t *)(wp0 + 2));
            int8x16_t lo1 = vld1q_s8((const int8_t *)(wp1 + 2));
            int8x16_t hi0 = vld1q_s8((const int8_t *)(wp0 + 18));
            int8x16_t hi1 = vld1q_s8((const int8_t *)(wp1 + 18));
            int8x16_t l0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(lo0), vreinterpretq_s64_s8(lo1)));
            int8x16_t l1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(lo0), vreinterpretq_s64_s8(lo1)));
            int8x16_t l2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(hi0), vreinterpretq_s64_s8(hi1)));
            int8x16_t l3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(hi0), vreinterpretq_s64_s8(hi1)));
            const int8_t *ab = ap + b * 64;
            int8x16_t rv0 = vld1q_s8(ab + 0);
            int8x16_t rv1 = vld1q_s8(ab + 16);
            int8x16_t rv2 = vld1q_s8(ab + 32);
            int8x16_t rv3 = vld1q_s8(ab + 48);
            int32x4_t acc = vdupq_n_s32(0);
            acc = vmmlaq_s32(acc, l0, rv0);
            acc = vmmlaq_s32(acc, l1, rv1);
            acc = vmmlaq_s32(acc, l2, rv2);
            acc = vmmlaq_s32(acc, l3, rv3);
            float32x4_t sc = vmulq_f32(vld1q_f32(wsv + b * 4), vld1q_f32(asp + b * 4));
            total = vfmaq_f32(total, vcvtq_f32_s32(acc), sc);
            wp0 += Q8_0_BLOCK_BYTES;
            wp1 += Q8_0_BLOCK_BYTES;
        }
        float out[4];
        vst1q_f32(out, total);
        int t0 = 2 * p, t1 = 2 * p + 1;
        j->C[(size_t)t0 * n + r0] = out[0];
        j->C[(size_t)t1 * n + r0] = out[1];
        j->C[(size_t)t0 * n + r1] = out[2];
        j->C[(size_t)t1 * n + r1] = out[3];
    }

    /* odd trailing token (if T is odd): vdot for both rows */
    for (int t = j->npairs * 2; t < j->T; t++) {
        const int8_t *ap = j->aq + (size_t)t * k;
        const float *sp = j->as + (size_t)t * nb;
        const uint8_t *wp0 = wr0, *wp1 = wr1;
        float s0 = 0.0f, s1 = 0.0f;
        for (int b = 0; b < nb; b++) {
            s0 += dot_block(wp0, ap) * sp[b];
            s1 += dot_block(wp1, ap) * sp[b];
            wp0 += Q8_0_BLOCK_BYTES;
            wp1 += Q8_0_BLOCK_BYTES;
            ap += 32;
        }
        j->C[(size_t)t * n + r0] = s0;
        j->C[(size_t)t * n + r1] = s1;
    }
}

static void gemm_range(void *arg, int tid, int nt, int n) {
    gemm_job *j = (gemm_job *)arg;
    int r0 = (int)((long long)n * tid / nt);
    int r1 = (int)((long long)n * (tid + 1) / nt);
    int row = r0;
    if (j->use_i8mm) {
        for (; row + 1 < r1; row += 2) gemm_pair_rows(j, row, row + 1);
    }
    for (; row < r1; row++) gemm_row(j, row);
}

void q8_0_gemm(const void *W, int n, int k, const float *A, int T, float *C, pool_t *pool) {
    int nb = k / QK8_0;
    int8_t *aq = (int8_t *)malloc((size_t)T * k);
    float *as = (float *)malloc((size_t)T * nb * sizeof(float));
    double t0 = qnow();
    gemm_job j;
    memset(&j, 0, sizeof(j));
    j.W = (const uint8_t *)W;
    j.n = n; j.k = k; j.nb = nb; j.T = T;
    j.row_bytes = (size_t)nb * Q8_0_BLOCK_BYTES;
    j.aq = aq; j.as = as; j.C = C;
    j.npairs = T / 2;
    j.use_i8mm = (T >= 2) && j.npairs > 0 && getenv("FOLD8_NO_I8MM") == NULL;
    int8_t *act_pack = NULL;
    float *act_scale = NULL;
    qprep_job qj;
    qj.A = A; qj.k = k; qj.nb = nb; qj.T = T;
    qj.npairs = j.npairs;
    qj.aq = aq; qj.as = as;
    qj.act_pack = NULL; qj.act_scale = NULL;
    qj.prepack = j.use_i8mm;
    if (j.use_i8mm) {
        act_pack = (int8_t *)malloc((size_t)j.npairs * nb * 64);
        act_scale = (float *)malloc((size_t)j.npairs * nb * 4 * sizeof(float));
        qj.act_pack = act_pack; qj.act_scale = act_scale;
        j.act_pack = act_pack; j.act_scale = act_scale;
    }
    int qn = j.use_i8mm ? (j.npairs + (T & 1)) : T;
    if (pool && pool_size(pool) > 1 && qn > 1) pool_run(pool, qprep_range, &qj, qn);
    else qprep_range(&qj, 0, 1, qn);
    double t1 = qnow();
    pool_run(pool, gemm_range, &j, n);
    double t2 = qnow();
    qmat_t_quant += t1 - t0;
    qmat_t_gemm += t2 - t1;
    free(act_pack);
    free(act_scale);
    free(aq);
    free(as);
}

void q8_0_dequant_row(const void *W, int row, int k, float *out) {
    int nb = k / QK8_0;
    const uint8_t *p = (const uint8_t *)W + (size_t)row * nb * Q8_0_BLOCK_BYTES;
    for (int b = 0; b < nb; b++) {
        uint16_t db;
        memcpy(&db, p, 2);
        float d = f16_to_f32(db);
        const int8_t *q = (const int8_t *)(p + 2);
        for (int i = 0; i < QK8_0; i++) out[b * QK8_0 + i] = d * (float)q[i];
        p += Q8_0_BLOCK_BYTES;
    }
}

/* ---- Q8_0 x int16 hi/lo via SMMLA (T=1 matvec, 2026-12-19) ----
 * Activations: per-32 amax/16256 quantization split as 128*xh + xl
 * (xh, xl int8; the q4_quant_row_q8k_i16 scheme), interleaved per 8
 * elements [xh 8B | xl 8B]. One vmmlaq_s32 against two weight rows
 * [w0 8B | w1 8B] gives {xh.w0, xh.w1, xl.w0, xl.w1}. 1/128 the int8
 * activation error at the int8 instruction count. Row lanes never mix,
 * so results are independent of the thread split (lone row = paired
 * with itself). |c| <= 32*127*127*128 + 32*127*64 < 2^31. */
static void q8_quant_hl(const float *x, int k, int8_t *xhl, float *dy) {
    int nb = k / QK8_0;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + b * 32;
        float32x4_t m0 = vdupq_n_f32(0), m1 = m0, m2 = m0, m3 = m0;
        for (int i = 0; i < 32; i += 16) {
            m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(xb + i)));
            m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(xb + i + 4)));
            m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(xb + i + 8)));
            m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(xb + i + 12)));
        }
        float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        float d = amax > 0.0f ? amax / 16256.0f : 1.0f;
        dy[b] = d;
        float32x4_t iv = vdupq_n_f32(1.0f / d);
        for (int i = 0; i < 32; i += 8) {
            int32x4_t v0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i), iv));
            int32x4_t v1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 4), iv));
            int32x4_t h0 = vcvtnq_s32_f32(vmulq_f32(vcvtq_f32_s32(v0), vdupq_n_f32(1.0f / 128.0f)));
            int32x4_t h1 = vcvtnq_s32_f32(vmulq_f32(vcvtq_f32_s32(v1), vdupq_n_f32(1.0f / 128.0f)));
            int32x4_t l0 = vsubq_s32(v0, vshlq_n_s32(h0, 7));
            int32x4_t l1 = vsubq_s32(v1, vshlq_n_s32(h1, 7));
            int8_t *o = xhl + 2 * (b * 32 + i);
            vst1_s8(o, vqmovn_s16(vcombine_s16(vqmovn_s32(h0), vqmovn_s32(h1))));
            vst1_s8(o + 8, vqmovn_s16(vcombine_s16(vqmovn_s32(l0), vqmovn_s32(l1))));
        }
    }
}

static inline int32x4_t q8_mm_block(const uint8_t *p0, const uint8_t *p1, const int8_t *a) {
    int64x2_t A0 = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p0 + 2)));
    int64x2_t A1 = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p0 + 18)));
    int64x2_t B0 = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p1 + 2)));
    int64x2_t B1 = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(p1 + 18)));
    int32x4_t acc = vmmlaq_s32(vdupq_n_s32(0), vld1q_s8(a), vreinterpretq_s8_s64(vzip1q_s64(A0, B0)));
    acc = vmmlaq_s32(acc, vld1q_s8(a + 16), vreinterpretq_s8_s64(vzip2q_s64(A0, B0)));
    acc = vmmlaq_s32(acc, vld1q_s8(a + 32), vreinterpretq_s8_s64(vzip1q_s64(A1, B1)));
    acc = vmmlaq_s32(acc, vld1q_s8(a + 48), vreinterpretq_s8_s64(vzip2q_s64(A1, B1)));
    return acc;
}

static void q8_2row_hl(const uint8_t *w0, const uint8_t *w1, const int8_t *xhl,
                       const float *dy, int nb, float *out) {
    float32x4_t sv = vdupq_n_f32(0);
    int b = 0;
    for (; b + 1 < nb; b += 2) {
        const uint8_t *p0 = w0 + (size_t)b * Q8_0_BLOCK_BYTES, *p1 = w1 + (size_t)b * Q8_0_BLOCK_BYTES;
        int32x4_t aA = q8_mm_block(p0, p1, xhl + 64 * b);
        int32x4_t aB = q8_mm_block(p0 + Q8_0_BLOCK_BYTES, p1 + Q8_0_BLOCK_BYTES, xhl + 64 * (b + 1));
        int32x4_t t = vcombine_s32(vget_low_s32(aA), vget_low_s32(aB));
        int32x4_t u = vcombine_s32(vget_high_s32(aA), vget_high_s32(aB));
        int32x4_t c = vaddq_s32(vshlq_n_s32(t, 7), u);
        uint16_t h[4];
        memcpy(&h[0], p0, 2); memcpy(&h[1], p1, 2);
        memcpy(&h[2], p0 + Q8_0_BLOCK_BYTES, 2); memcpy(&h[3], p1 + Q8_0_BLOCK_BYTES, 2);
        float s4[4] = { f16_to_f32(h[0]) * dy[b], f16_to_f32(h[1]) * dy[b],
                        f16_to_f32(h[2]) * dy[b + 1], f16_to_f32(h[3]) * dy[b + 1] };
        sv = vfmaq_f32(sv, vcvtq_f32_s32(c), vld1q_f32(s4));
    }
    float r0 = vgetq_lane_f32(sv, 0) + vgetq_lane_f32(sv, 2);
    float r1 = vgetq_lane_f32(sv, 1) + vgetq_lane_f32(sv, 3);
    if (b < nb) {
        const uint8_t *p0 = w0 + (size_t)b * Q8_0_BLOCK_BYTES, *p1 = w1 + (size_t)b * Q8_0_BLOCK_BYTES;
        int32x4_t a = q8_mm_block(p0, p1, xhl + 64 * b);
        uint16_t h0, h1; memcpy(&h0, p0, 2); memcpy(&h1, p1, 2);
        r0 += (float)(128 * vgetq_lane_s32(a, 0) + vgetq_lane_s32(a, 2)) * (f16_to_f32(h0) * dy[b]);
        r1 += (float)(128 * vgetq_lane_s32(a, 1) + vgetq_lane_s32(a, 3)) * (f16_to_f32(h1) * dy[b]);
    }
    out[0] = r0; out[1] = r1;
}

typedef struct {
    const uint8_t *W; size_t rb; int nb, n;
    const int8_t *xhl; const float *dy; float *y;
} q8hl_job;

static void q8hl_rows(q8hl_job *j, int r0, int r1) {
    int r = r0;
    for (; r + 1 < r1; r += 2)
        q8_2row_hl(j->W + (size_t)r * j->rb, j->W + (size_t)(r + 1) * j->rb,
                   j->xhl, j->dy, j->nb, &j->y[r]);
    if (r < r1) {
        float o[2];
        q8_2row_hl(j->W + (size_t)r * j->rb, j->W + (size_t)r * j->rb,
                   j->xhl, j->dy, j->nb, o);
        j->y[r] = o[0];
    }
}

void q8_0_dot_range_hl(const void *W, uint64_t rb, int nb, int r0, int r1,
                       const int8_t *xhl, const float *dy, float *y) {
    q8hl_job j = { (const uint8_t *)W, (size_t)rb, nb, r1, xhl, dy, y };
    q8hl_rows(&j, r0, r1);
}

static void q8hl_range(void *arg, int tid, int nt, int n) {
    q8hl_job *j = (q8hl_job *)arg;
    q8hl_rows(j, (int)((long long)n * tid / nt),
                 (int)((long long)n * (tid + 1) / nt));
}

/* Dynamic row chunks for the Q8_0 hi/lo matvec (FOLD8_Q8_DYN=1, default):
 * the 64/128-row projections otherwise split equally across fast and slow
 * cores, idling the fast ones. Chunks are even so row pairs stay aligned. */
static int q8_dyn_on(void) {
    static int v = -1;
    if (v < 0) {
        const char *s = getenv("FOLD8_Q8_DYN");
        v = s ? strcmp(s, "0") != 0 : 1;
    }
    return v;
}
static uint64_t q8_dyn_chunk(uint64_t n, int nt) {
    uint64_t c = n / ((uint64_t)nt * 8);
    if (c < 8) c = 8;
    return (c + 1) & ~(uint64_t)1;
}
typedef struct { q8hl_job *j; _Atomic uint64_t next; uint64_t n, chunk; } q8hl_dyn;
static void q8hl_dyn_worker(void *arg, int tid, int nt, int n) {
    q8hl_dyn *d = (q8hl_dyn *)arg;
    (void)tid; (void)nt; (void)n;
    for (;;) {
        uint64_t r0 = atomic_fetch_add_explicit(&d->next, d->chunk, memory_order_relaxed);
        if (r0 >= d->n) break;
        uint64_t r1 = r0 + d->chunk < d->n ? r0 + d->chunk : d->n;
        q8hl_rows(d->j, (int)r0, (int)r1);
    }
}

void q8_0_matvec_hl(const void *W, int n, int k, const float *x, float *y, pool_t *pool) {
    int nb = k / QK8_0;
    static int8_t *s_xhl; static size_t s_xhl_cap;
    static float *s_dy; static size_t s_dy_cap;
    size_t nx = (size_t)2 * k;
    if (nx > s_xhl_cap) { int8_t *p = (int8_t *)realloc(s_xhl, nx); if (!p) return; s_xhl = p; s_xhl_cap = nx; }
    if ((size_t)nb > s_dy_cap) { float *p = (float *)realloc(s_dy, (size_t)nb * sizeof(float)); if (!p) return; s_dy = p; s_dy_cap = (size_t)nb; }
    int8_t *xhl = s_xhl;
    float *dy = s_dy;
    q8_quant_hl(x, k, xhl, dy);
    q8hl_job j = { (const uint8_t *)W, (size_t)nb * Q8_0_BLOCK_BYTES, nb, n, xhl, dy, y };
    if (pool && pool_size(pool) > 1 && n >= 64) {
        if (q8_dyn_on()) {
            q8hl_dyn d = { &j, 0, (uint64_t)n, q8_dyn_chunk((uint64_t)n, pool_size(pool)) };
            pool_run(pool, q8hl_dyn_worker, &d, n);
        } else {
            pool_run(pool, q8hl_range, &j, n);
        }
    } else {
        q8hl_range(&j, 0, 1, n);
    }
}

/* Batched (T tokens) Q8_0 hi/lo SMMLA: each row pair is dotted against
 * every token while it is L1-resident (weights read once); per token the
 * result is bit-identical to q8_0_matvec_hl. A row for token t is
 * idx ? idx[t] : t. */
typedef struct {
    const uint8_t *W; size_t rb; int nb, n, T, k;
    const int8_t *xhl; const float *dy; float *C;
} q8hlb_job;

/* T tokens (<= 4) against one row pair: weights zipped once per block,
 * per-token integer accumulation and float scaling exactly as q8_2row_hl
 * (same operations in the same order), so each token's result is
 * bit-identical to the single-token kernel (2026-12-22). */
static void q8_2row_hl_mt(const uint8_t *w0, const uint8_t *w1, const int8_t *xhl, size_t xstride,
                          const float *dy, int dstride, int nb, int T, float *o0, float *o1) {
    float32x4_t sv[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
    int b = 0;
    for (; b + 1 < nb; b += 2) {
        const uint8_t *p0 = w0 + (size_t)b * Q8_0_BLOCK_BYTES, *p1 = w1 + (size_t)b * Q8_0_BLOCK_BYTES;
        int8x16_t z[8];
        for (int q = 0; q < 2; q++) {
            const uint8_t *a0 = p0 + q * Q8_0_BLOCK_BYTES, *a1 = p1 + q * Q8_0_BLOCK_BYTES;
            int64x2_t A0 = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(a0 + 2)));
            int64x2_t A1 = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(a0 + 18)));
            int64x2_t B0 = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(a1 + 2)));
            int64x2_t B1 = vreinterpretq_s64_s8(vld1q_s8((const int8_t *)(a1 + 18)));
            z[4 * q + 0] = vreinterpretq_s8_s64(vzip1q_s64(A0, B0));
            z[4 * q + 1] = vreinterpretq_s8_s64(vzip2q_s64(A0, B0));
            z[4 * q + 2] = vreinterpretq_s8_s64(vzip1q_s64(A1, B1));
            z[4 * q + 3] = vreinterpretq_s8_s64(vzip2q_s64(A1, B1));
        }
        uint16_t h[4];
        memcpy(&h[0], p0, 2); memcpy(&h[1], p1, 2);
        memcpy(&h[2], p0 + Q8_0_BLOCK_BYTES, 2); memcpy(&h[3], p1 + Q8_0_BLOCK_BYTES, 2);
        float f[4] = { f16_to_f32(h[0]), f16_to_f32(h[1]), f16_to_f32(h[2]), f16_to_f32(h[3]) };
        for (int t = 0; t < T; t++) {
            const int8_t *a = xhl + (size_t)t * xstride + 64 * b;
            const float *d = dy + (size_t)t * dstride;
            int32x4_t aA = vmmlaq_s32(vdupq_n_s32(0), vld1q_s8(a), z[0]);
            aA = vmmlaq_s32(aA, vld1q_s8(a + 16), z[1]);
            aA = vmmlaq_s32(aA, vld1q_s8(a + 32), z[2]);
            aA = vmmlaq_s32(aA, vld1q_s8(a + 48), z[3]);
            int32x4_t aB = vmmlaq_s32(vdupq_n_s32(0), vld1q_s8(a + 64), z[4]);
            aB = vmmlaq_s32(aB, vld1q_s8(a + 80), z[5]);
            aB = vmmlaq_s32(aB, vld1q_s8(a + 96), z[6]);
            aB = vmmlaq_s32(aB, vld1q_s8(a + 112), z[7]);
            int32x4_t tt = vcombine_s32(vget_low_s32(aA), vget_low_s32(aB));
            int32x4_t u = vcombine_s32(vget_high_s32(aA), vget_high_s32(aB));
            int32x4_t c = vaddq_s32(vshlq_n_s32(tt, 7), u);
            float s4[4] = { f[0] * d[b], f[1] * d[b], f[2] * d[b + 1], f[3] * d[b + 1] };
            sv[t] = vfmaq_f32(sv[t], vcvtq_f32_s32(c), vld1q_f32(s4));
        }
    }
    for (int t = 0; t < T; t++) {
        const float *d = dy + (size_t)t * dstride;
        float r0 = vgetq_lane_f32(sv[t], 0) + vgetq_lane_f32(sv[t], 2);
        float r1 = vgetq_lane_f32(sv[t], 1) + vgetq_lane_f32(sv[t], 3);
        if (b < nb) {
            const uint8_t *p0 = w0 + (size_t)b * Q8_0_BLOCK_BYTES, *p1 = w1 + (size_t)b * Q8_0_BLOCK_BYTES;
            int32x4_t a = q8_mm_block(p0, p1, xhl + (size_t)t * xstride + 64 * b);
            uint16_t h0, h1; memcpy(&h0, p0, 2); memcpy(&h1, p1, 2);
            r0 += (float)(128 * vgetq_lane_s32(a, 0) + vgetq_lane_s32(a, 2)) * (f16_to_f32(h0) * d[b]);
            r1 += (float)(128 * vgetq_lane_s32(a, 1) + vgetq_lane_s32(a, 3)) * (f16_to_f32(h1) * d[b]);
        }
        o0[t] = r0; o1[t] = r1;
    }
}

static int q8_mt_on(void) {
    static int v = -1;
    if (v < 0) { const char *s = getenv("FOLD8_Q8_MT"); v = s ? strcmp(s, "0") != 0 : 1; }
    return v;
}

static void q8hlb_rows(q8hlb_job *j, int r0, int r1) {
    for (int r = r0; r < r1; r += 2) {
        const uint8_t *w0 = j->W + (size_t)r * j->rb;
        const uint8_t *w1 = r + 1 < r1 ? w0 + j->rb : w0;
        for (int t0 = 0; t0 < j->T; t0 += 4) {
            int tn = j->T - t0 < 4 ? j->T - t0 : 4;
            float o0[4], o1[4];
            q8_2row_hl_mt(w0, w1, j->xhl + (size_t)t0 * 2 * j->k, (size_t)2 * j->k,
                          j->dy + (size_t)t0 * j->nb, j->nb, j->nb, tn, o0, o1);
            for (int t = 0; t < tn; t++) {
                j->C[(size_t)(t0 + t) * j->n + r] = o0[t];
                if (r + 1 < r1) j->C[(size_t)(t0 + t) * j->n + r + 1] = o1[t];
            }
        }
    }
}
typedef struct { q8hlb_job *j; _Atomic uint64_t next; uint64_t n, chunk; } q8hlb_dyn;
static void q8hlb_dyn_worker(void *arg, int tid, int nt, int n) {
    q8hlb_dyn *d = (q8hlb_dyn *)arg;
    (void)tid; (void)nt; (void)n;
    for (;;) {
        uint64_t r0 = atomic_fetch_add_explicit(&d->next, d->chunk, memory_order_relaxed);
        if (r0 >= d->n) break;
        uint64_t r1 = r0 + d->chunk < d->n ? r0 + d->chunk : d->n;
        q8hlb_rows(d->j, (int)r0, (int)r1);
    }
}

static void q8hlb_range(void *arg, int tid, int nt, int n) {
    q8hlb_job *j = (q8hlb_job *)arg;
    int r0 = (int)((long long)n * tid / nt), r1 = (int)((long long)n * (tid + 1) / nt);
    if (q8_mt_on()) { q8hlb_rows(j, r0, r1); return; }
    for (int r = r0; r < r1; r += 2) {
        const uint8_t *w0 = j->W + (size_t)r * j->rb;
        const uint8_t *w1 = r + 1 < r1 ? w0 + j->rb : w0;
        for (int t = 0; t < j->T; t++) {
            float o[2];
            q8_2row_hl(w0, w1, j->xhl + (size_t)t * 2 * j->k, j->dy + (size_t)t * j->nb, j->nb, o);
            j->C[(size_t)t * j->n + r] = o[0];
            if (r + 1 < r1) j->C[(size_t)t * j->n + r + 1] = o[1];
        }
    }
}

void q8_0_matmul_hl(const void *W, int n, int k, const float *A, const int *idx,
                    int T, float *C, pool_t *pool) {
    int nb = k / QK8_0;
    static int8_t *s_xhl; static size_t s_xhl_cap;
    static float *s_dy; static size_t s_dy_cap;
    size_t nx = (size_t)T * 2 * k;
    size_t nd = (size_t)T * nb;
    if (nx > s_xhl_cap) { int8_t *p = (int8_t *)realloc(s_xhl, nx); if (!p) return; s_xhl = p; s_xhl_cap = nx; }
    if (nd > s_dy_cap) { float *p = (float *)realloc(s_dy, nd * sizeof(float)); if (!p) return; s_dy = p; s_dy_cap = nd; }
    int8_t *xhl = s_xhl;
    float *dy = s_dy;
    for (int t = 0; t < T; t++)
        q8_quant_hl(A + (size_t)(idx ? idx[t] : t) * k, k, xhl + (size_t)t * 2 * k, dy + (size_t)t * nb);
    q8hlb_job j = { (const uint8_t *)W, (size_t)nb * Q8_0_BLOCK_BYTES, nb, n, T, k, xhl, dy, C };
    if (pool && pool_size(pool) > 1 && n >= 64 && q8_mt_on() && q8_dyn_on()) {
        q8hlb_dyn d = { &j, 0, (uint64_t)n, q8_dyn_chunk((uint64_t)n, pool_size(pool)) };
        pool_run(pool, q8hlb_dyn_worker, &d, n);
    } else if (pool && pool_size(pool) > 1 && n >= 64) pool_run(pool, q8hlb_range, &j, n);
    else q8hlb_range(&j, 0, 1, n);
}

/* ---- Q8_0 x int8 two-token SMMLA (i8x2) ----
 * Same activation layout as q4_quant_2tok_i8: per 8 elements [t0 x8 | t1 x8],
 * per-32 amax/127 scales dy0[nb], dy1[nb]. Halves SMMLA instructions vs hl. */
static void q8_quant_2tok_i8(const float *x0, const float *x1, int8_t *xi,
                             float *dy0, float *dy1, int k) {
    int nb = k / QK8_0;
    for (int b = 0; b < nb; b++) {
        const float *a0 = x0 + b * 32, *a1 = x1 + b * 32;
        float32x4_t m0 = vdupq_n_f32(0), m1 = m0, m2 = m0, m3 = m0;
        float32x4_t n0 = m0, n1 = m0, n2 = m0, n3 = m0;
        for (int i = 0; i < 32; i += 16) {
            m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(a0 + i)));
            m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(a0 + i + 4)));
            m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(a0 + i + 8)));
            m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(a0 + i + 12)));
            n0 = vmaxq_f32(n0, vabsq_f32(vld1q_f32(a1 + i)));
            n1 = vmaxq_f32(n1, vabsq_f32(vld1q_f32(a1 + i + 4)));
            n2 = vmaxq_f32(n2, vabsq_f32(vld1q_f32(a1 + i + 8)));
            n3 = vmaxq_f32(n3, vabsq_f32(vld1q_f32(a1 + i + 12)));
        }
        float am0 = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        float am1 = vmaxvq_f32(vmaxq_f32(vmaxq_f32(n0, n1), vmaxq_f32(n2, n3)));
        float d0 = am0 > 0.0f ? am0 / 127.0f : 1.0f;
        float d1 = am1 > 0.0f ? am1 / 127.0f : 1.0f;
        dy0[b] = d0; dy1[b] = d1;
        float32x4_t iv0 = vdupq_n_f32(1.0f / d0), iv1 = vdupq_n_f32(1.0f / d1);
        int8_t *o = xi + b * 64;
        for (int i = 0; i < 32; i += 8) {
            int32x4_t p0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(a0 + i), iv0));
            int32x4_t p1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(a0 + i + 4), iv0));
            int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(a1 + i), iv1));
            int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(a1 + i + 4), iv1));
            int8x8_t r0 = vqmovn_s16(vcombine_s16(vqmovn_s32(p0), vqmovn_s32(p1)));
            int8x8_t r1 = vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1)));
            vst1q_s8(o + 2 * i, vcombine_s8(r0, r1));
        }
    }
}

static void q8_2row_i8x2(const uint8_t *w0, const uint8_t *w1, const int8_t *xi,
                         const float *dy0, const float *dy1, int nb, float *out) {
    float32x4_t sv0 = vdupq_n_f32(0), sv1 = vdupq_n_f32(0);
    int b = 0;
    for (; b + 1 < nb; b += 2) {
        const uint8_t *p0 = w0 + (size_t)b * Q8_0_BLOCK_BYTES;
        const uint8_t *p1 = w1 + (size_t)b * Q8_0_BLOCK_BYTES;
        int32x4_t aA = q8_mm_block(p0, p1, xi + 64 * b);
        int32x4_t aB = q8_mm_block(p0 + Q8_0_BLOCK_BYTES, p1 + Q8_0_BLOCK_BYTES, xi + 64 * (b + 1));
        int32x4_t c0 = vcombine_s32(vget_low_s32(aA), vget_low_s32(aB));
        int32x4_t c1 = vcombine_s32(vget_high_s32(aA), vget_high_s32(aB));
        uint16_t h[4];
        memcpy(&h[0], p0, 2); memcpy(&h[1], p1, 2);
        memcpy(&h[2], p0 + Q8_0_BLOCK_BYTES, 2); memcpy(&h[3], p1 + Q8_0_BLOCK_BYTES, 2);
        float32x4_t w4 = { f16_to_f32(h[0]), f16_to_f32(h[1]), f16_to_f32(h[2]), f16_to_f32(h[3]) };
        float32x4_t d0v = { dy0[b], dy0[b], dy0[b + 1], dy0[b + 1] };
        float32x4_t d1v = { dy1[b], dy1[b], dy1[b + 1], dy1[b + 1] };
        sv0 = vfmaq_f32(sv0, vcvtq_f32_s32(c0), vmulq_f32(w4, d0v));
        sv1 = vfmaq_f32(sv1, vcvtq_f32_s32(c1), vmulq_f32(w4, d1v));
    }
    float r00 = vgetq_lane_f32(sv0, 0) + vgetq_lane_f32(sv0, 2);
    float r01 = vgetq_lane_f32(sv0, 1) + vgetq_lane_f32(sv0, 3);
    float r10 = vgetq_lane_f32(sv1, 0) + vgetq_lane_f32(sv1, 2);
    float r11 = vgetq_lane_f32(sv1, 1) + vgetq_lane_f32(sv1, 3);
    if (b < nb) {
        const uint8_t *p0 = w0 + (size_t)b * Q8_0_BLOCK_BYTES;
        const uint8_t *p1 = w1 + (size_t)b * Q8_0_BLOCK_BYTES;
        int32x4_t a = q8_mm_block(p0, p1, xi + 64 * b);
        uint16_t h0, h1; memcpy(&h0, p0, 2); memcpy(&h1, p1, 2);
        float f0 = f16_to_f32(h0), f1 = f16_to_f32(h1);
        r00 += (float)vgetq_lane_s32(a, 0) * (f0 * dy0[b]);
        r01 += (float)vgetq_lane_s32(a, 1) * (f1 * dy0[b]);
        r10 += (float)vgetq_lane_s32(a, 2) * (f0 * dy1[b]);
        r11 += (float)vgetq_lane_s32(a, 3) * (f1 * dy1[b]);
    }
    out[0] = r00; out[1] = r01; out[2] = r10; out[3] = r11;
}

void q8_0_dot_range_i8x2(const void *W, uint64_t rb, int nb, int r0, int r1,
                         const int8_t *xi, const float *dy, size_t ds, int T,
                         float *C, int ldc) {
    const uint8_t *wb = (const uint8_t *)W;
    size_t k = (size_t)nb * QK8_0;
    for (int r = r0; r < r1; r += 2) {
        const uint8_t *w0 = wb + (size_t)r * rb;
        const uint8_t *w1 = r + 1 < r1 ? w0 + rb : w0;
        for (int t0 = 0; t0 < T; t0 += 2) {
            float o[4];
            q8_2row_i8x2(w0, w1, xi + (size_t)t0 * k,
                         dy + (size_t)t0 * ds, dy + (size_t)(t0 + 1) * ds, nb, o);
            int nt = T - t0 < 2 ? 1 : 2;
            for (int t = 0; t < nt; t++) {
                C[(size_t)(t0 + t) * ldc + r] = o[2 * t];
                if (r + 1 < r1) C[(size_t)(t0 + t) * ldc + r + 1] = o[2 * t + 1];
            }
        }
    }
}

typedef struct {
    const uint8_t *W; size_t rb; int nb, n, T;
    const int8_t *xi; const float *dy; float *C;
    _Atomic uint64_t next; uint64_t chunk;
} q8i8_job;

static void q8i8_dyn_worker(void *arg, int tid, int nt, int n) {
    q8i8_job *j = (q8i8_job *)arg;
    (void)tid; (void)nt; (void)n;
    for (;;) {
        uint64_t r0 = atomic_fetch_add_explicit(&j->next, j->chunk, memory_order_relaxed);
        if (r0 >= (uint64_t)j->n) break;
        uint64_t r1 = r0 + j->chunk < (uint64_t)j->n ? r0 + j->chunk : (uint64_t)j->n;
        q8_0_dot_range_i8x2(j->W, j->rb, j->nb, (int)r0, (int)r1,
                            j->xi, j->dy, (size_t)j->nb, j->T, j->C, j->n);
    }
}

void q8_0_matmul_i8x2(const void *W, int n, int k, const float *A, const int *idx,
                      int T, float *C, pool_t *pool) {
    int nb = k / QK8_0;
    static int8_t *s_xi; static size_t s_xi_cap;
    static float *s_dy; static size_t s_dy_cap;
    int tp = (T + 1) & ~1;
    size_t nx = (size_t)tp * k, nd = (size_t)tp * nb;
    if (nx > s_xi_cap) { int8_t *p = (int8_t *)realloc(s_xi, nx); if (!p) return; s_xi = p; s_xi_cap = nx; }
    if (nd > s_dy_cap) { float *p = (float *)realloc(s_dy, nd * sizeof(float)); if (!p) return; s_dy = p; s_dy_cap = nd; }
    for (int t = 0; t < T; t += 2) {
        const float *a0 = A + (size_t)(idx ? idx[t] : t) * k;
        const float *a1 = t + 1 < T ? A + (size_t)(idx ? idx[t + 1] : t + 1) * k : a0;
        q8_quant_2tok_i8(a0, a1, s_xi + (size_t)t * k,
                         s_dy + (size_t)t * nb, s_dy + (size_t)(t + 1) * nb, k);
    }
    size_t rb = (size_t)nb * Q8_0_BLOCK_BYTES;
    if (pool && pool_size(pool) > 1 && n >= 64) {
        q8i8_job j = { (const uint8_t *)W, rb, nb, n, T, s_xi, s_dy, C, 0,
                       q8_dyn_chunk((uint64_t)n, pool_size(pool)) };
        pool_run(pool, q8i8_dyn_worker, &j, n);
    } else {
        q8_0_dot_range_i8x2(W, rb, nb, 0, n, s_xi, s_dy, (size_t)nb, T, C, n);
    }
}
