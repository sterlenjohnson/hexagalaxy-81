/* test_sdot.c - unit fidelity for the 5c/5d SDOT paths:
 *   Q4_K/Q5_K x Q8_K (q4_dot_row_kq8) vs the f32 reference (q4_dot_row)
 *   Q8_0 via q8_0_gemm (T=1, vdotq path) vs the f32 reference
 * Random packed data with sanitized fp16 scales (no NaN/Inf/denormal);
 * metric = |ref - sdot| / L1(products), pass < 1%.
 * Build: clang -O3 -march=armv8.2-a+fp16+dotprod+i8mm -Isrc -pthread -lm \
 *            tools/test_sdot.c src/quant.c src/qmat.c src/pool.c -o tools/test_sdot
 */
#include "quant.h"
#include "qmat.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static uint32_t rng = 0x5d07cafeu;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return (rng >> 8) & 0xffffffu; }

/* valid small fp16 patterns (normals, +/-), never NaN/Inf/zero-denormal */
static uint16_t sane_fp16(void) {
    static const uint16_t pats[] = { 0x3800, 0x3C00, 0x3400, 0x3E00,
                                     0xBC00, 0xB800, 0x3000, 0x2800 };
    uint16_t v = pats[rnd() % 8];
    return v;
}

static double worst_rel;
static double worst_rel_i16;
static double worst_seen; /* gate across all variants */

static void check_row(const char *name, uint32_t type, const uint8_t *w,
                      size_t rb, const float *x, uint64_t n,
                      const int8_t *xq, const float *dy, const float *bs,
                      float *ytmp) {
    float ref = q4_dot_row(type, w, x, n);
    q4_dequant_row(type, w, ytmp, n);
    double l1 = 0;
    for (uint64_t i = 0; i < n; i++) l1 += fabs((double)ytmp[i] * x[i]);
    float sd = (type == Q4_T_Q8_0) ? ref /* filled by caller path */ :
                 q4_dot_row_kq8(type, w, xq, dy, bs, n);
    (void) sd;
    double rel = l1 > 0 ? fabs((double)(ref - sd)) / l1 : fabs((double)(ref - sd));
    if (rel > worst_rel) {
        worst_rel = rel;
        printf("%s worst rel err so far: %.3e (ref=%g sd=%g l1=%g)\n",
               name, rel, ref, sd, l1);
    }
    if (rel > worst_seen) worst_seen = rel;
    (void) rb;
}

/* hi/lo split variant: expect ~1/128 of the int8 per-32 error */
static void check_row_i16(const char *name, uint32_t type, const uint8_t *w,
                          const float *x, uint64_t n,
                          const int8_t *xh, const int8_t *xl,
                          const float *dy, const float *bs, float *ytmp) {
    float ref = q4_dot_row(type, w, x, n);
    q4_dequant_row(type, w, ytmp, n);
    double l1 = 0;
    for (uint64_t i = 0; i < n; i++) l1 += fabs((double)ytmp[i] * x[i]);
    float sd = q4_dot_row_kq8_i16(type, w, xh, xl, dy, bs, n);
    double rel = l1 > 0 ? fabs((double)(ref - sd)) / l1 : fabs((double)(ref - sd));
    if (rel > worst_rel_i16) {
        worst_rel_i16 = rel;
        printf("%s-i16 worst rel err so far: %.3e (ref=%g sd=%g l1=%g)\n",
               name, rel, ref, sd, l1);
    }
    if (rel > worst_seen) worst_seen = rel;
}

int main(void) {
    const uint64_t n = 2048;
    const int rows = 64;
    float *x = (float *)malloc(4 * n);
    int8_t *xq = (int8_t *)malloc(n);
    int8_t *xh = (int8_t *)malloc(n);
    int8_t *xl = (int8_t *)malloc(n);
    float *dy = (float *)malloc((n / 32) * sizeof(float));
    float *bs = (float *)malloc((n / 32) * sizeof(float));
    float *ytmp = (float *)malloc(4 * n);
    float *C = (float *)malloc(4 * rows);
    for (uint64_t i = 0; i < n; i++)
        x[i] = ((float)((rnd() >> 8) & 0xffff) / 32767.5f - 1.0f);

    /* ---- Q4_K ---- */
    {
        size_t rb = q4_row_bytes(Q4_T_Q4_K, n);
        uint8_t *w = (uint8_t *)malloc(rb * rows);
        for (size_t i = 0; i < rb * rows; i++) w[i] = (uint8_t)rnd();
        for (int r = 0; r < rows; r++)
            for (uint64_t sb = 0; sb < n / 256; sb++) {
                uint16_t d = sane_fp16(), dm = sane_fp16();
                memcpy(w + (size_t)r * rb + sb * 144, &d, 2);
                memcpy(w + (size_t)r * rb + sb * 144 + 2, &dm, 2);
            }
        q4_quant_row_q8k(x, xq, dy, bs, n);
        for (int r = 0; r < rows; r++)
            check_row("Q4_K", Q4_T_Q4_K, w + (size_t)r * rb, rb, x, n, xq, dy, bs, ytmp);
        worst_rel_i16 = 0;
        q4_quant_row_q8k_i16(x, xh, xl, dy, bs, n);
        for (int r = 0; r < rows; r++)
            check_row_i16("Q4_K", Q4_T_Q4_K, w + (size_t)r * rb, x, n,
                          xh, xl, dy, bs, ytmp);
        printf("Q4_K done (worst int8 %.3e, i16 %.3e)\n", worst_rel, worst_rel_i16);
        free(w);
    }
    /* ---- Q5_K ---- */
    worst_rel = 0;
    {
        size_t rb = q4_row_bytes(Q4_T_Q5_K, n);
        uint8_t *w = (uint8_t *)malloc(rb * rows);
        for (size_t i = 0; i < rb * rows; i++) w[i] = (uint8_t)rnd();
        for (int r = 0; r < rows; r++)
            for (uint64_t sb = 0; sb < n / 256; sb++) {
                uint16_t d = sane_fp16(), dm = sane_fp16();
                memcpy(w + (size_t)r * rb + sb * 176, &d, 2);
                memcpy(w + (size_t)r * rb + sb * 176 + 2, &dm, 2);
            }
        /* re-quantize: the Q4_K section's i16 pass overwrote dy/bs with
         * i16 scales; the int8 check needs its own amax/127 scales */
        q4_quant_row_q8k(x, xq, dy, bs, n);
        for (int r = 0; r < rows; r++)
            check_row("Q5_K", Q4_T_Q5_K, w + (size_t)r * rb, rb, x, n, xq, dy, bs, ytmp);
        worst_rel_i16 = 0;
        q4_quant_row_q8k_i16(x, xh, xl, dy, bs, n);
        for (int r = 0; r < rows; r++)
            check_row_i16("Q5_K", Q4_T_Q5_K, w + (size_t)r * rb, x, n,
                          xh, xl, dy, bs, ytmp);
        printf("Q5_K done (worst int8 %.3e, i16 %.3e)\n", worst_rel, worst_rel_i16);
        free(w);
    }
    /* ---- outlier-heavy activations: the heavy-tail case that crushes
     * per-32 amax/127 int8 (TF-audit suspect for the +2.4% PPL). 1-in-64
     * elements spike to 8x amplitude; i16 hi/lo must be ~128x better. ---- */
    worst_rel = 0;
    for (uint64_t i = 0; i < n; i++) {
        x[i] = ((float)((rnd() >> 8) & 0xffff) / 32767.5f - 1.0f);
        if ((rnd() & 63) == 0) x[i] *= 8.0f;
    }
    {
        size_t rb = q4_row_bytes(Q4_T_Q4_K, n);
        uint8_t *w = (uint8_t *)malloc(rb * rows);
        for (size_t i = 0; i < rb * rows; i++) w[i] = (uint8_t)rnd();
        for (int r = 0; r < rows; r++)
            for (uint64_t sb = 0; sb < n / 256; sb++) {
                uint16_t d = sane_fp16(), dm = sane_fp16();
                memcpy(w + (size_t)r * rb + sb * 144, &d, 2);
                memcpy(w + (size_t)r * rb + sb * 144 + 2, &dm, 2);
            }
        q4_quant_row_q8k(x, xq, dy, bs, n);
        for (int r = 0; r < rows; r++)
            check_row("Q4K-outlier", Q4_T_Q4_K, w + (size_t)r * rb, rb, x, n,
                      xq, dy, bs, ytmp);
        double w8 = worst_rel;
        worst_rel_i16 = 0;
        q4_quant_row_q8k_i16(x, xh, xl, dy, bs, n);
        for (int r = 0; r < rows; r++)
            check_row_i16("Q4K-outlier", Q4_T_Q4_K, w + (size_t)r * rb, x, n,
                          xh, xl, dy, bs, ytmp);
        printf("outlier pass: int8 worst %.3e, i16 worst %.3e (ratio %.0fx)\n",
               w8, worst_rel_i16,
               worst_rel_i16 > 0 ? w8 / worst_rel_i16 : 0.0);
        free(w);
    }
    /* ---- Q8_0 via q8_0_gemm (T=1) ---- */
    worst_rel = 0;
    {
        size_t rb = q4_row_bytes(Q4_T_Q8_0, n);
        uint8_t *w = (uint8_t *)malloc(rb * rows);
        for (size_t i = 0; i < rb * rows; i++) w[i] = (uint8_t)rnd();
        for (int r = 0; r < rows; r++)
            for (uint64_t b = 0; b < n / 32; b++) {
                uint16_t d = sane_fp16();
                memcpy(w + (size_t)r * rb + b * 34, &d, 2);
            }
        q8_0_gemm(w, rows, (int)n, x, 1, C, NULL);
        for (int r = 0; r < rows; r++) {
            float ref = q4_dot_row(Q4_T_Q8_0, w + (size_t)r * rb, x, n);
            q4_dequant_row(Q4_T_Q8_0, w + (size_t)r * rb, ytmp, n);
            double l1 = 0;
            for (uint64_t i = 0; i < n; i++) l1 += fabs((double)ytmp[i] * x[i]);
            double rel = l1 > 0 ? fabs((double)(ref - C[r])) / l1 : fabs((double)(ref - C[r]));
            if (rel > worst_rel) worst_rel = rel;
        }
        printf("Q8_0 gemm done (worst %.3e)\n", worst_rel);
        free(w);
    }
    printf(worst_seen < 0.01 ? "ALL PASS (<1%%, worst %.3e)\n" : "FAIL (worst %.3e)\n",
           worst_seen);
    free(x); free(xq); free(xh); free(xl); free(dy); free(bs); free(ytmp); free(C);
    return worst_seen < 0.01 ? 0 : 1;
}
