/* sme.c - SME f16 outer-product GEMM panels for batched prefill (see sme.h).
 * Built with -march=armv9-a+sme (Makefile); only the panel kernel runs in
 * streaming mode, packing is plain NEON/scalar code. */
#include "sme.h"
#include <arm_sme.h>
#include <math.h>
#include <string.h>
#include <string.h>
#include <sys/auxv.h>

#ifndef HWCAP2_SME
#define HWCAP2_SME (1UL << 23)
#endif

/* kept out of line: inlined, the compiler may read the vector length before
 * testing the hwcap, which is an illegal instruction on a CPU without SME */
static __attribute__((noinline)) int sme_words(void) {
    __asm__ volatile("");
    return (int)svcntsw();
}
int sme_available(void) {
    static int v = -1;
    if (v < 0) v = (getauxval(AT_HWCAP2) & HWCAP2_SME) ? sme_words() == SME_TB : 0;
    return v;
}

#include <arm_neon.h>

/* scale so max|x| lands in [2^13, 2^14): f16 keeps its full 11-bit mantissa
 * for the large entries, nothing overflows, and the scale is exact */
static float pow2_scale(const float *x, int n, float *inv) {
    float32x4_t m0 = vdupq_n_f32(0), m1 = m0;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(x + i)));
        m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(x + i + 4)));
    }
    float m = vmaxvq_f32(vmaxq_f32(m0, m1));
    for (; i < n; i++) { float a = fabsf(x[i]); m = a > m ? a : m; }
    if (!(m > 0) || !isfinite(m)) { *inv = 1; return 1; }
    /* Fast IEEE-754 exponent extraction for normal floats (avoids libm ilogbf/ldexpf). */
    uint32_t bits;
    memcpy(&bits, &m, 4);
    int raw_e = (int)((bits >> 23) & 0xffu);
    if (__builtin_expect(raw_e > 0 && raw_e < 255, 1)) {
        int e = raw_e - 127;
        int inv_e = e - 13 + 127;
        int sc_e  = 13 - e + 127;
        if (inv_e > 0 && inv_e < 255 && sc_e > 0 && sc_e < 255) {
            uint32_t ib = (uint32_t)inv_e << 23, sb = (uint32_t)sc_e << 23;
            float scv;
            memcpy(inv, &ib, 4);
            memcpy(&scv, &sb, 4);
            return scv;
        }
    }
    int e = ilogbf(m);
    *inv = ldexpf(1.0f, e - 13);
    return ldexpf(1.0f, 13 - e);
}

/* 16 rows (NULL = zero row) x K -> dst[K/2][16] f16 pairs (u32) */
static void pack16(const float *const rows[16], const float *scale, int K, uint32_t *dst) {
    static const float zero[8];
    for (int g = 0; g < 16; g += 4) {
        const float *r[4]; float32x4_t sc[4];
        for (int i = 0; i < 4; i++) {
            r[i] = rows[g + i];
            sc[i] = vdupq_n_f32(r[i] ? scale[g + i] : 0.0f);
        }
        for (int k = 0; k < K; k += 8) {
            uint32x4_t v[4];
            for (int i = 0; i < 4; i++) {
                const float *x = r[i] ? r[i] + k : zero;
                float16x8_t h = vcombine_f16(vcvt_f16_f32(vmulq_f32(vld1q_f32(x), sc[i])),
                                             vcvt_f16_f32(vmulq_f32(vld1q_f32(x + 4), sc[i])));
                v[i] = vreinterpretq_u32_f16(h);          /* 4 pairs: kp .. kp+3 */
            }
            uint32x4_t t0 = vtrn1q_u32(v[0], v[1]), t1 = vtrn2q_u32(v[0], v[1]);
            uint32x4_t t2 = vtrn1q_u32(v[2], v[3]), t3 = vtrn2q_u32(v[2], v[3]);
            uint32x4_t o0 = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
            uint32x4_t o1 = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
            uint32x4_t o2 = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
            uint32x4_t o3 = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
            uint32_t *d = dst + (size_t)(k / 2) * 16 + g;
            vst1q_u32(d, o0); vst1q_u32(d + 16, o1); vst1q_u32(d + 32, o2); vst1q_u32(d + 48, o3);
        }
    }
}

size_t sme_ap_elems(int T, int K) {
    size_t tp = ((size_t)T + 2 * SME_TB - 1) / (2 * SME_TB) * (2 * SME_TB);
    return tp * (size_t)K;
}

void sme_pack_a_range(const float *A, const int *idx, int T, int K, uint16_t *ap, float *sa, int tb0, int tb1) {
    for (int tb = tb0; tb < tb1; tb++) {
        int t0 = tb * 16;
        const float *rows[16]; float sc[16];
        for (int i = 0; i < 16; i++) {
            int t = t0 + i;
            rows[i] = t < T ? A + (size_t)(idx ? idx[t] : t) * K : NULL;
            if (rows[i]) sc[i] = pow2_scale(rows[i], K, &sa[t]);
        }
        pack16(rows, sc, K, (uint32_t *)ap + (size_t)tb * (K / 2) * 16);
    }
}

void sme_pack_a(const float *A, const int *idx, int T, int K, uint16_t *ap, float *sa) {
    int ntb = (int)(sme_ap_elems(T, K) / (size_t)K) / 16;
    sme_pack_a_range(A, idx, T, K, ap, sa, 0, ntb);
}

void sme_pack_w(const float *w, int nrows, int K, uint16_t *wp, float *sw) {
    for (int r0 = 0; r0 < 32; r0 += 16) {
        const float *rows[16]; float sc[16];
        for (int i = 0; i < 16; i++) {
            int r = r0 + i;
            rows[i] = r < nrows ? w + (size_t)r * K : NULL;
            if (rows[i]) sc[i] = pow2_scale(rows[i], K, &sw[r]); else sw[r] = 0;
        }
        pack16(rows, sc, K, (uint32_t *)wp + (size_t)(r0 / 16) * (K / 2) * 16);
    }
}

#define SME_STORE_TILE(TILE, I, J)                                                  \
    do {                                                                            \
        svbool_t pr = svwhilelt_b32(0, nrows - (J) * SME_TB);                       \
        svfloat32_t swv = svld1_f32(svptrue_b32(), sw + (J) * SME_TB);              \
        for (int h = 0; h < SME_TB; h++) {                                          \
            int t = t0 + (I) * SME_TB + h;                                          \
            if (t >= T) break;                                                      \
            svfloat32_t v = svread_hor_za32_f32_m(svdup_f32(0), svptrue_b32(), TILE, h); \
            v = svmul_n_f32_x(svptrue_b32(), svmul_f32_x(svptrue_b32(), v, swv), sa[t]); \
            svst1_f32(pr, C + (size_t)t * ldc + r0 + (J) * SME_TB, v);              \
        }                                                                           \
    } while (0)

__arm_locally_streaming __arm_new("za")
void sme_gemm_panel(const uint16_t *ap, const float *sa, int T, int K,
                    const uint16_t *wp, const float *sw, int nrows,
                    float *C, size_t ldc, size_t r0) {
    const svbool_t ph = svptrue_b16();
    const size_t kh = (size_t)K / 2;
    const float16_t *w0 = (const float16_t *)wp;
    const float16_t *w1 = w0 + kh * 2 * SME_TB;
    for (int t0 = 0; t0 < T; t0 += 2 * SME_TB) {
        const float16_t *a0 = (const float16_t *)ap + (size_t)(t0 / SME_TB) * kh * 2 * SME_TB;
        const float16_t *a1 = a0 + kh * 2 * SME_TB;
        const int has_t1 = (t0 + SME_TB) < T;
        const int has_w1 = nrows > SME_TB;
        svzero_za();
        if (has_t1 && has_w1) {
            for (size_t kp = 0; kp < kh; kp++) {
                size_t o = kp * 2 * SME_TB;
                svfloat16_t va0 = svld1_f16(ph, a0 + o), va1 = svld1_f16(ph, a1 + o);
                svfloat16_t vw0 = svld1_f16(ph, w0 + o), vw1 = svld1_f16(ph, w1 + o);
                svmopa_za32_f16_m(0, ph, ph, va0, vw0);
                svmopa_za32_f16_m(1, ph, ph, va0, vw1);
                svmopa_za32_f16_m(2, ph, ph, va1, vw0);
                svmopa_za32_f16_m(3, ph, ph, va1, vw1);
            }
            SME_STORE_TILE(0, 0, 0);
            SME_STORE_TILE(1, 0, 1);
            SME_STORE_TILE(2, 1, 0);
            SME_STORE_TILE(3, 1, 1);
        } else if (has_w1) {
            for (size_t kp = 0; kp < kh; kp++) {
                size_t o = kp * 2 * SME_TB;
                svfloat16_t va0 = svld1_f16(ph, a0 + o);
                svfloat16_t vw0 = svld1_f16(ph, w0 + o), vw1 = svld1_f16(ph, w1 + o);
                svmopa_za32_f16_m(0, ph, ph, va0, vw0);
                svmopa_za32_f16_m(1, ph, ph, va0, vw1);
            }
            SME_STORE_TILE(0, 0, 0);
            SME_STORE_TILE(1, 0, 1);
        } else if (has_t1) {
            for (size_t kp = 0; kp < kh; kp++) {
                size_t o = kp * 2 * SME_TB;
                svfloat16_t va0 = svld1_f16(ph, a0 + o), va1 = svld1_f16(ph, a1 + o);
                svfloat16_t vw0 = svld1_f16(ph, w0 + o);
                svmopa_za32_f16_m(0, ph, ph, va0, vw0);
                svmopa_za32_f16_m(2, ph, ph, va1, vw0);
            }
            SME_STORE_TILE(0, 0, 0);
            SME_STORE_TILE(2, 1, 0);
        } else {
            for (size_t kp = 0; kp < kh; kp++) {
                size_t o = kp * 2 * SME_TB;
                svfloat16_t va0 = svld1_f16(ph, a0 + o), vw0 = svld1_f16(ph, w0 + o);
                svmopa_za32_f16_m(0, ph, ph, va0, vw0);
            }
            SME_STORE_TILE(0, 0, 0);
        }
    }
}

/* ---- f32 FMOPA variant (exact f32 products; for the F32 router) ----
 * layouts: ap[tb][K][16] f32 (tokens padded to 32), wp[2][K][16] f32 */
/* 16 rows (NULL = zero) x K f32 -> dst[K][16] via NEON 4x4 transposes */
static void pack16_f32(const float *const rows[16], int K, float *dst) {
    static const float zero[4];
    for (int g = 0; g < 16; g += 4) {
        const float *r[4];
        for (int i = 0; i < 4; i++) r[i] = rows[g + i];
        for (int k = 0; k < K; k += 4) {
            float32x4_t v0 = vld1q_f32(r[0] ? r[0] + k : zero), v1 = vld1q_f32(r[1] ? r[1] + k : zero);
            float32x4_t v2 = vld1q_f32(r[2] ? r[2] + k : zero), v3 = vld1q_f32(r[3] ? r[3] + k : zero);
            float32x4_t t0 = vtrn1q_f32(v0, v1), t1 = vtrn2q_f32(v0, v1);
            float32x4_t t2 = vtrn1q_f32(v2, v3), t3 = vtrn2q_f32(v2, v3);
            float *d = dst + (size_t)k * 16 + g;
            vst1q_f32(d,      vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2))));
            vst1q_f32(d + 16, vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3))));
            vst1q_f32(d + 32, vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2))));
            vst1q_f32(d + 48, vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3))));
        }
    }
}

void sme_pack_a_f32_range(const float *A, const int *idx, int T, int K, float *ap, int tb0, int tb1) {
    for (int tb = tb0; tb < tb1; tb++) {
        int t0 = tb * 16;
        const float *rows[16];
        for (int i = 0; i < 16; i++) {
            int t = t0 + i;
            rows[i] = t < T ? A + (size_t)(idx ? idx[t] : t) * K : NULL;
        }
        pack16_f32(rows, K, ap + (size_t)tb * K * 16);
    }
}

void sme_pack_a_f32(const float *A, const int *idx, int T, int K, float *ap) {
    int ntb = (int)(sme_ap_elems(T, K) / (size_t)K) / 16;
    sme_pack_a_f32_range(A, idx, T, K, ap, 0, ntb);
}

void sme_pack_w_f32(const float *w, int nrows, int K, float *wp) {
    for (int r0 = 0; r0 < 32; r0 += 16) {
        const float *rows[16];
        for (int i = 0; i < 16; i++) rows[i] = r0 + i < nrows ? w + (size_t)(r0 + i) * K : NULL;
        pack16_f32(rows, K, wp + (size_t)(r0 / 16) * K * 16);
    }
}

#define SME_STORE_TILE_F32(TILE, I, J)                                              \
    do {                                                                            \
        svbool_t pr = svwhilelt_b32(0, nrows - (J) * SME_TB);                       \
        for (int h = 0; h < SME_TB; h++) {                                          \
            int t = t0 + (I) * SME_TB + h;                                          \
            if (t >= T) break;                                                      \
            svst1_f32(pr, C + (size_t)t * ldc + r0 + (J) * SME_TB,                  \
                      svread_hor_za32_f32_m(svdup_f32(0), svptrue_b32(), TILE, h)); \
        }                                                                           \
    } while (0)

__arm_locally_streaming __arm_new("za")
void sme_gemm_panel_f32(const float *ap, int T, int K, const float *wp, int nrows,
                        float *C, size_t ldc, size_t r0) {
    const svbool_t p = svptrue_b32();
    const float *w0 = wp, *w1 = wp + (size_t)K * 16;
    for (int t0 = 0; t0 < T; t0 += 32) {
        const float *a0 = ap + (size_t)(t0 / 16) * K * 16, *a1 = a0 + (size_t)K * 16;
        const int has_t1 = (t0 + SME_TB) < T;
        const int has_w1 = nrows > SME_TB;
        svzero_za();
        if (has_t1 && has_w1) {
            for (int k = 0; k < K; k++) {
                size_t o = (size_t)k * 16;
                svfloat32_t va0 = svld1_f32(p, a0 + o), va1 = svld1_f32(p, a1 + o);
                svfloat32_t vw0 = svld1_f32(p, w0 + o), vw1 = svld1_f32(p, w1 + o);
                svmopa_za32_f32_m(0, p, p, va0, vw0);
                svmopa_za32_f32_m(1, p, p, va0, vw1);
                svmopa_za32_f32_m(2, p, p, va1, vw0);
                svmopa_za32_f32_m(3, p, p, va1, vw1);
            }
            SME_STORE_TILE_F32(0, 0, 0);
            SME_STORE_TILE_F32(1, 0, 1);
            SME_STORE_TILE_F32(2, 1, 0);
            SME_STORE_TILE_F32(3, 1, 1);
        } else if (has_w1) {
            for (int k = 0; k < K; k++) {
                size_t o = (size_t)k * 16;
                svfloat32_t va0 = svld1_f32(p, a0 + o);
                svfloat32_t vw0 = svld1_f32(p, w0 + o), vw1 = svld1_f32(p, w1 + o);
                svmopa_za32_f32_m(0, p, p, va0, vw0);
                svmopa_za32_f32_m(1, p, p, va0, vw1);
            }
            SME_STORE_TILE_F32(0, 0, 0);
            SME_STORE_TILE_F32(1, 0, 1);
        } else if (has_t1) {
            for (int k = 0; k < K; k++) {
                size_t o = (size_t)k * 16;
                svfloat32_t va0 = svld1_f32(p, a0 + o), va1 = svld1_f32(p, a1 + o);
                svfloat32_t vw0 = svld1_f32(p, w0 + o);
                svmopa_za32_f32_m(0, p, p, va0, vw0);
                svmopa_za32_f32_m(2, p, p, va1, vw0);
            }
            SME_STORE_TILE_F32(0, 0, 0);
            SME_STORE_TILE_F32(2, 1, 0);
        } else {
            for (int k = 0; k < K; k++) {
                size_t o = (size_t)k * 16;
                svfloat32_t va0 = svld1_f32(p, a0 + o), vw0 = svld1_f32(p, w0 + o);
                svmopa_za32_f32_m(0, p, p, va0, vw0);
            }
            SME_STORE_TILE_F32(0, 0, 0);
        }
    }
}

/* ---- prefill attention (see sme.h) ---- */
#define SA_NEG (-1e30f)

void sme_attn_pack_k(const float *const rows[SA_PAN], int hd, uint16_t *kp, float *ks) {
    float sc[SA_PAN];
    for (int i = 0; i < SA_PAN; i++) {
        ks[i] = 0; sc[i] = 0;
        if (rows[i]) sc[i] = pow2_scale(rows[i], hd, &ks[i]);
    }
    for (int g = 0; g < 2; g++) pack16(rows + g * 16, sc + g * 16, hd, (uint32_t *)kp + (size_t)g * (hd / 2) * 16);
}

/* vp[hd/32][16 key pairs][32 dims][2]: the two keys of a pair interleaved */
void sme_attn_pack_v(const float *const rows[SA_PAN], int hd, float vscale, uint16_t *vp) {
    static const float zero[SA_HD];
    for (int k = 0; k < SA_PAN; k += 2) {
        const float *a = rows[k] ? rows[k] : zero, *b = rows[k + 1] ? rows[k + 1] : zero;
        for (int d = 0; d < hd; d += 8) {
            float16x8_t x = vcombine_f16(vcvt_f16_f32(vmulq_n_f32(vld1q_f32(a + d), vscale)),
                                         vcvt_f16_f32(vmulq_n_f32(vld1q_f32(a + d + 4), vscale)));
            float16x8_t y = vcombine_f16(vcvt_f16_f32(vmulq_n_f32(vld1q_f32(b + d), vscale)),
                                         vcvt_f16_f32(vmulq_n_f32(vld1q_f32(b + d + 4), vscale)));
            uint16_t *o = vp + ((size_t)(d / 32) * (SA_PAN / 2) + k / 2) * 64 + (d % 32) * 2;
            vst1q_u16(o, vreinterpretq_u16_f16(vzip1q_f16(x, y)));
            vst1q_u16(o + 8, vreinterpretq_u16_f16(vzip2q_f16(x, y)));
        }
    }
}

void sme_attn_begin(sme_attn_state *s, const float *const q[SA_ROWS], int hd) {
    float sc[SA_ROWS];
    for (int i = 0; i < SA_ROWS; i++) {
        s->sa[i] = 0; sc[i] = 0; s->mx[i] = SA_NEG; s->sum[i] = 0;
        if (q[i]) sc[i] = pow2_scale(q[i], hd, &s->sa[i]);
    }
    for (int g = 0; g < 2; g++) pack16(q + g * 16, sc + g * 16, hd, (uint32_t *)s->q + (size_t)g * (hd / 2) * 16);
    memset(s->acc, 0, sizeof(s->acc));
}

/* exp for x <= 0, same polynomial as vexpf4 in qwen4.c */
static inline svfloat32_t sa_exp(svfloat32_t x) __arm_streaming {
    const svbool_t p = svptrue_b32();
    x = svmax_n_f32_x(p, x, -87.3f);
    svfloat32_t n = svrintn_f32_x(p, svmul_n_f32_x(p, x, 1.44269504088896341f));
    svfloat32_t r = svmls_n_f32_x(p, x, n, 0.693359375f);
    r = svmls_n_f32_x(p, r, n, -2.12194440e-4f);
    svfloat32_t y = svdup_f32(1.0f / 720.0f);
    y = svmla_f32_x(p, svdup_f32(1.0f / 120.0f), y, r);
    y = svmla_f32_x(p, svdup_f32(1.0f / 24.0f), y, r);
    y = svmla_f32_x(p, svdup_f32(1.0f / 6.0f), y, r);
    y = svmla_f32_x(p, svdup_f32(0.5f), y, r);
    y = svmla_f32_x(p, svdup_f32(1.0f), y, r);
    y = svmla_f32_x(p, svdup_f32(1.0f), y, r);
    return svscale_f32_x(p, y, svcvt_s32_f32_x(p, n));
}

__arm_locally_streaming __arm_new("za")
void sme_attn_chunk(sme_attn_state *s, int hd, const uint16_t *kp, const float *ks, const uint16_t *vp,
                    const int *pan, int np, const uint8_t *mask, float scale, float vinv) {
    float S[SA_CHUNK * SA_PAN * SA_ROWS] __attribute__((aligned(64)));
    float16_t P[SA_CHUNK * SA_PAN * SA_ROWS] __attribute__((aligned(64)));   /* [pair][32 rows][2] */
    const svbool_t p = svptrue_b32(), ph = svptrue_b16();
    const size_t kh = (size_t)hd / 2, pe = SA_PANEL_ELEMS(hd);
    const float16_t *q0 = (const float16_t *)s->q, *q1 = q0 + kh * 32;
    const svfloat32_t sa0 = svmul_n_f32_x(p, svld1_f32(p, s->sa), scale), sa1 = svmul_n_f32_x(p, svld1_f32(p, s->sa + 16), scale);
    const svfloat32_t neg = svdup_f32(SA_NEG);
    const svbool_t lo = svwhilelt_b32(0, 8), hi = svnot_b_z(p, lo), none = svpfalse_b();
    svfloat32_t m0 = svld1_f32(p, s->mx), m1 = svld1_f32(p, s->mx + 16);
    const svfloat32_t o0 = m0, o1 = m1;

    /* scores */
    for (int i = 0; i < np; i++) {
        const float16_t *k0 = (const float16_t *)kp + (size_t)pan[i] * pe, *k1 = k0 + kh * 32;
        const float *sk = ks + (size_t)pan[i] * SA_PAN;
        svzero_za();
        for (size_t j = 0; j < kh; j++) {
            svfloat16_t a0 = svld1_f16(ph, q0 + j * 32), a1 = svld1_f16(ph, q1 + j * 32);
            svfloat16_t b0 = svld1_f16(ph, k0 + j * 32), b1 = svld1_f16(ph, k1 + j * 32);
            svmopa_za32_f16_m(0, ph, ph, a0, b0);
            svmopa_za32_f16_m(1, ph, ph, a0, b1);
            svmopa_za32_f16_m(2, ph, ph, a1, b0);
            svmopa_za32_f16_m(3, ph, ph, a1, b1);
        }
#define SA_KEY(TA, TB, K0)                                                                       \
        for (int k = 0; k < 16; k++) {                                                           \
            int mk = mask[i * SA_PAN + (K0) + k];                                                \
            float *d = S + ((size_t)i * SA_PAN + (K0) + k) * SA_ROWS;                            \
            svbool_t c0 = (mk & 3) == 3 ? p : (mk & 1) ? lo : (mk & 2) ? hi : none;              \
            svbool_t c1 = (mk >> 2) == 3 ? p : (mk & 4) ? lo : (mk & 8) ? hi : none;             \
            svfloat32_t v0 = svread_ver_za32_f32_m(neg, p, TA, k);                               \
            svfloat32_t v1 = svread_ver_za32_f32_m(neg, p, TB, k);                               \
            v0 = svsel_f32(c0, svmul_n_f32_x(p, svmul_f32_x(p, v0, sa0), sk[(K0) + k]), neg);    \
            v1 = svsel_f32(c1, svmul_n_f32_x(p, svmul_f32_x(p, v1, sa1), sk[(K0) + k]), neg);    \
            m0 = svmax_f32_x(p, m0, v0); m1 = svmax_f32_x(p, m1, v1);                            \
            svst1_f32(p, d, v0); svst1_f32(p, d + 16, v1);                                       \
        }
        SA_KEY(0, 2, 0)
        SA_KEY(1, 3, 16)
#undef SA_KEY
    }
    svst1_f32(p, s->mx, m0); svst1_f32(p, s->mx + 16, m1);

    /* weights relative to the new maximum; what is already summed is rescaled */
    const svfloat32_t f0 = sa_exp(svsub_f32_x(p, o0, m0)), f1 = sa_exp(svsub_f32_x(p, o1, m1));
    svfloat32_t l0 = svmul_f32_x(p, svld1_f32(p, s->sum), f0), l1 = svmul_f32_x(p, svld1_f32(p, s->sum + 16), f1);
    const svfloat32_t cut = svdup_f32(SA_NEG * 0.5f), z = svdup_f32(0);
#define SA_W(X, M) svsel_f32(svcmpgt_f32(p, X, cut), sa_exp(svsub_f32_x(p, X, M)), z)
    for (int k = 0; k < np * SA_PAN; k += 2) {
        const float *d = S + (size_t)k * SA_ROWS;
        svfloat32_t a = svld1_f32(p, d), b = svld1_f32(p, d + 32);
        svfloat32_t ea = SA_W(a, m0), eb = SA_W(b, m0);
        l0 = svadd_f32_x(p, l0, svadd_f32_x(p, ea, eb));
        svst1_f16(ph, P + (size_t)k * SA_ROWS,
                  svcvtnt_f16_f32_m(svcvt_f16_f32_x(p, svmul_n_f32_x(p, ea, 8192.0f)), p, svmul_n_f32_x(p, eb, 8192.0f)));
        a = svld1_f32(p, d + 16); b = svld1_f32(p, d + 48);
        ea = SA_W(a, m1); eb = SA_W(b, m1);
        l1 = svadd_f32_x(p, l1, svadd_f32_x(p, ea, eb));
        svst1_f16(ph, P + (size_t)k * SA_ROWS + 32,
                  svcvtnt_f16_f32_m(svcvt_f16_f32_x(p, svmul_n_f32_x(p, ea, 8192.0f)), p, svmul_n_f32_x(p, eb, 8192.0f)));
    }
#undef SA_W
    svst1_f32(p, s->sum, l0); svst1_f32(p, s->sum + 16, l1);
    float f[SA_ROWS];
    svst1_f32(p, f, f0); svst1_f32(p, f + 16, f1);

    /* weighted values, 32 dimensions at a time */
    const float back = vinv / 8192.0f;
    for (int g = 0; g < hd / 32; g++) {
        svzero_za();
        for (int i = 0; i < np; i++) {
            const float16_t *v = (const float16_t *)vp + (size_t)pan[i] * pe + (size_t)g * (SA_PAN / 2) * 64;
            const float16_t *w = P + (size_t)i * SA_PAN * SA_ROWS;
            for (int k = 0; k < SA_PAN / 2; k++) {
                svfloat16_t a0 = svld1_f16(ph, w + (size_t)k * 64), a1 = svld1_f16(ph, w + (size_t)k * 64 + 32);
                svfloat16_t b0 = svld1_f16(ph, v + (size_t)k * 64), b1 = svld1_f16(ph, v + (size_t)k * 64 + 32);
                svmopa_za32_f16_m(0, ph, ph, a0, b0);
                svmopa_za32_f16_m(1, ph, ph, a0, b1);
                svmopa_za32_f16_m(2, ph, ph, a1, b0);
                svmopa_za32_f16_m(3, ph, ph, a1, b1);
            }
        }
#define SA_OUT(TA, TB, R0)                                                                       \
        for (int r = 0; r < 16; r++) {                                                           \
            float *o = s->acc + (size_t)((R0) + r) * hd + g * 32;                                \
            svfloat32_t x0 = svmul_n_f32_x(p, svread_hor_za32_f32_m(z, p, TA, r), back);         \
            svfloat32_t x1 = svmul_n_f32_x(p, svread_hor_za32_f32_m(z, p, TB, r), back);         \
            svst1_f32(p, o, svmla_n_f32_x(p, x0, svld1_f32(p, o), f[(R0) + r]));                 \
            svst1_f32(p, o + 16, svmla_n_f32_x(p, x1, svld1_f32(p, o + 16), f[(R0) + r]));       \
        }
        SA_OUT(0, 1, 0)
        SA_OUT(2, 3, 16)
#undef SA_OUT
    }
}
