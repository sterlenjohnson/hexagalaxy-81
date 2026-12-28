/* sme.c - SME f16 outer-product GEMM panels for batched prefill (see sme.h).
 * Built with -march=armv9-a+sme (Makefile); only the panel kernel runs in
 * streaming mode, packing is plain NEON/scalar code. */
#include "sme.h"
#include <arm_sme.h>
#include <math.h>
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
        svzero_za();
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
        if (nrows > SME_TB) SME_STORE_TILE(1, 0, 1);
        SME_STORE_TILE(2, 1, 0);
        if (nrows > SME_TB) SME_STORE_TILE(3, 1, 1);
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
        svzero_za();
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
        if (nrows > SME_TB) SME_STORE_TILE_F32(1, 0, 1);
        SME_STORE_TILE_F32(2, 1, 0);
        if (nrows > SME_TB) SME_STORE_TILE_F32(3, 1, 1);
    }
}
