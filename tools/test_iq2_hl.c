/* test_iq2_hl.c - IQ2_XXS / IQ2_XS SMMLA two-row kernels vs f32 reference.
 * Build: clang -O3 -march=armv8.2-a+fp16+dotprod+i8mm -Isrc -lm \
 *   tools/test_iq2_hl.c src/quant.c -o tools/test_iq2_hl */
#include "quant.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
static uint32_t rng = 0x9e3779u;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return (rng >> 8) & 0xffffffu; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(void) {
    const uint64_t n = 512; const int rows = 2048; int fail = 0;
    float *x = malloc(4 * n), *yt = malloc(4 * n), *y = malloc(4 * rows);
    for (uint64_t i = 0; i < n; i++) x[i] = ((float)rnd() / 16777216.0f - 0.5f) * ((i % 64) ? 1.0f : 8.0f);
    int8_t *xhl = malloc(2 * n); float dy[16], bs[16];
    q4_quant_row_q8k_hl(x, xhl, dy, bs, n);
    uint32_t types[2] = { Q4_T_IQ2_XXS, Q4_T_IQ2_XS }; size_t sbb[2] = { 66, 74 };
    for (int ti = 0; ti < 2; ti++) {
        uint32_t t = types[ti]; size_t rb = q4_row_bytes(t, n);
        uint8_t *w = malloc(rb * rows);
        for (size_t i = 0; i < rb * rows; i++) w[i] = (uint8_t)rnd();
        for (int r = 0; r < rows; r++) for (uint64_t b = 0; b < n / 256; b++) { uint16_t d = 0x2000 + rnd() % 0x300; memcpy(w + r * rb + b * sbb[ti], &d, 2); }
        double wr = 0; int bad = 0;
        for (int r = 0; r + 1 < rows; r += 2) {
            float o[2], s0[2];
            if (ti) { q4_dot_2row_iq2_xs_hl(w + r * rb, w + (r + 1) * rb, xhl, dy, bs, n, o); q4_dot_2row_iq2_xs_hl(w + r * rb, w + r * rb, xhl, dy, bs, n, s0); }
            else { q4_dot_2row_iq2_xxs_hl(w + r * rb, w + (r + 1) * rb, xhl, dy, bs, n, o); q4_dot_2row_iq2_xxs_hl(w + r * rb, w + r * rb, xhl, dy, bs, n, s0); }
            if (s0[0] != o[0]) bad++;
            for (int k = 0; k < 2; k++) {
                const uint8_t *p = w + (r + k) * rb;
                float ref = q4_dot_row(t, p, x, n);
                q4_dequant_row(t, p, yt, n);
                double l1 = 0; for (uint64_t i = 0; i < n; i++) l1 += fabs((double)yt[i] * x[i]);
                double e = fabs((double)o[k] - ref) / l1; if (e > wr) wr = e;
            }
        }
        double bf = 1e9, bh = 1e9;
        for (int it = 0; it < 20; it++) {
            double t0 = now(); for (int r = 0; r < rows; r++) y[r] = q4_dot_row(t, w + r * rb, x, n);
            double t1 = now();
            for (int r = 0; r < rows; r += 2) { if (ti) q4_dot_2row_iq2_xs_hl(w + r * rb, w + (r + 1) * rb, xhl, dy, bs, n, &y[r]); else q4_dot_2row_iq2_xxs_hl(w + r * rb, w + (r + 1) * rb, xhl, dy, bs, n, &y[r]); }
            double t2 = now(); if (t1 - t0 < bf) bf = t1 - t0; if (t2 - t1 < bh) bh = t2 - t1;
        }
        printf("%s: worst rel vs f32 %.2e, pairing mismatches %d | ms f32 %.3f hl %.3f (%.2fx)\n", ti ? "IQ2_XS " : "IQ2_XXS", wr, bad, bf * 1e3, bh * 1e3, bf / bh);
        if (wr > 1e-3 || bad) fail = 1;
        free(w);
    }
    printf(fail ? "FAIL\n" : "PASS\n"); return fail;
}
