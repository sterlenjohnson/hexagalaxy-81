/* test_exp_mt.c - IQ1_S / IQ2_XXS / IQ2_XS multi-token hl kernels must
 * equal the single-token hl kernels bit for bit; also times T=4.
 * Build: clang -O3 -march=armv8.2-a+fp16+dotprod+i8mm -Isrc tools/test_exp_mt.c src/quant.c -lm */
#include "quant.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint16_t f2h(float f) { _Float16 h = (_Float16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
typedef void (*k1_fn)(const uint8_t *, const uint8_t *, const int8_t *, const float *, const float *, uint64_t, float *);
typedef void (*kmt_fn)(const uint8_t *, const uint8_t *, const int8_t *const *, const float *const *, const float *const *, uint64_t, int, float *);
int main(void) {
    const uint64_t n = 2048; const int rows = 512, T = 4;
    struct { const char *nm; uint32_t type; size_t sbb; k1_fn k1; kmt_fn kmt; } ks[4] = {
        { "IQ1_S", Q4_T_IQ1_S, 50, q4_dot_2row_iq1_s_hl, q4_dot_2row_iq1_s_hl_mt },
        { "IQ1_M", Q4_T_IQ1_M, 56, q4_dot_2row_iq1_m_hl, q4_dot_2row_iq1_m_hl_mt },
        { "IQ2_XXS", Q4_T_IQ2_XXS, 66, q4_dot_2row_iq2_xxs_hl, q4_dot_2row_iq2_xxs_hl_mt },
        { "IQ2_XS", Q4_T_IQ2_XS, 74, q4_dot_2row_iq2_xs_hl, q4_dot_2row_iq2_xs_hl_mt } };
    int fails = 0;
    float *x = malloc(sizeof(float) * n * 8);
    int8_t *xhl = malloc(2 * n * 8); float *dy = malloc(sizeof(float) * n / 32 * 8), *bs = malloc(sizeof(float) * n / 32 * 8);
    srand(7);
    for (uint64_t i = 0; i < n * 8; i++) x[i] = (float)rand() / RAND_MAX * 2 - 1;
    for (int t = 0; t < 8; t++) q4_quant_row_q8k_hl(x + t * n, xhl + t * 2 * n, dy + t * n / 32, bs + t * n / 32, n);
    for (int k = 0; k < 4; k++) {
        size_t rb = (n / 256) * ks[k].sbb;
        uint8_t *w = malloc(rb * rows);
        for (size_t i = 0; i < rb * rows; i++) w[i] = (uint8_t)rand();
        for (int r = 0; r < rows; r++) for (uint64_t sb = 0; sb < n / 256; sb++) {
            uint16_t d = f2h(0.01f + (rand() % 100) * 1e-4f); memcpy(w + r * rb + sb * ks[k].sbb, &d, 2); }
        int perm[8] = { 5, 2, 7, 0, 3, 6, 1, 4 };   /* gathered, non-contiguous tokens */
        const int8_t *xs[4]; const float *dys[4], *bss[4];
        for (int r = 0; r + 1 < rows; r += 2) for (int nt = 1; nt <= 4; nt++) {
            for (int t = 0; t < nt; t++) { int ti = perm[(r / 2 + t) % 8]; xs[t] = xhl + ti * 2 * n; dys[t] = dy + ti * n / 32; bss[t] = bs + ti * n / 32; }
            float o[8], ref[2];
            ks[k].kmt(w + r * rb, w + (r + 1) * rb, xs, dys, bss, n, nt, o);
            for (int t = 0; t < nt; t++) {
                ks[k].k1(w + r * rb, w + (r + 1) * rb, xs[t], dys[t], bss[t], n, ref);
                if (memcmp(ref, o + 2 * t, 8) && fails++ < 5) printf("%s mismatch r=%d nt=%d t=%d %g vs %g\n", ks[k].nm, r, nt, t, ref[0], o[2 * t]);
            }
        }
        for (int t = 0; t < T; t++) { xs[t] = xhl + t * 2 * n; dys[t] = dy + t * n / 32; bss[t] = bs + t * n / 32; }
        double b1 = 1e9, b4 = 1e9;
        for (int it = 0; it < 20; it++) {
            float o[8]; double t0 = now();
            for (int r = 0; r + 1 < rows; r += 2) for (int t = 0; t < T; t++) ks[k].k1(w + r * rb, w + (r + 1) * rb, xs[t], dys[t], bss[t], n, o);
            double d = now() - t0; if (d < b1) b1 = d;
            t0 = now();
            for (int r = 0; r + 1 < rows; r += 2) ks[k].kmt(w + r * rb, w + (r + 1) * rb, xs, dys, bss, n, T, o);
            d = now() - t0; if (d < b4) b4 = d;
        }
        printf("%-8s 4x single %.3f ms, mt4 %.3f ms (%.2fx)\n", ks[k].nm, b1 * 1e3, b4 * 1e3, b1 / b4);
        free(w);
    }
    printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
    return fails != 0;
}
