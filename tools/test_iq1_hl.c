/* test_iq1_hl.c - IQ1_S SMMLA two-row kernel vs q4_dot_row_iq1_s_i16 / f32.
 * Build: clang -O3 -march=armv8.2-a+fp16+dotprod+i8mm -Isrc -lm \
 *   tools/test_iq1_hl.c src/quant.c -o tools/test_iq1_hl */
#include "quant.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
static uint32_t rng = 0x31337u;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return (rng >> 8) & 0xffffffu; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(void) {
    const uint64_t n = 2048; const int rows = 512;
    size_t rb = q4_row_bytes(Q4_T_IQ1_S, n);
    uint8_t *w = malloc(rb * rows);
    for (size_t i = 0; i < rb * rows; i++) w[i] = (uint8_t)rnd();
    for (int r = 0; r < rows; r++) for (uint64_t b = 0; b < n / 256; b++) { uint16_t d = 0x2000 + rnd() % 0x300; memcpy(w + r * rb + b * 50, &d, 2); }
    float *x = malloc(4 * n), *yt = malloc(4 * n);
    for (uint64_t i = 0; i < n; i++) x[i] = ((float)rnd() / 16777216.0f - 0.5f) * ((i % 64) ? 1.0f : 8.0f);
    int8_t *xh = malloc(n), *xl = malloc(n), *xhl = malloc(2 * n);
    float dy[64], bs[64], dy2[64], bs2[64];
    q4_quant_row_q8k_i16(x, xh, xl, dy, bs, n);
    q4_quant_row_q8k_hl(x, xhl, dy2, bs2, n);
    double wi = 0, wr = 0; int bad = 0;
    float *yh = malloc(4 * rows);
    for (int r = 0; r + 1 < rows; r += 2) {
        float o[2], s0[2];
        q4_dot_2row_iq1_s_hl(w + r * rb, w + (r + 1) * rb, xhl, dy, bs, n, o);
        q4_dot_2row_iq1_s_hl(w + r * rb, w + r * rb, xhl, dy, bs, n, s0);
        if (s0[0] != o[0]) bad++;
        for (int k = 0; k < 2; k++) {
            const uint8_t *p = w + (r + k) * rb;
            float ref = q4_dot_row(Q4_T_IQ1_S, p, x, n);
            float i16 = q4_dot_row_iq1_s_i16(p, xh, xl, dy, bs, n);
            q4_dequant_row(Q4_T_IQ1_S, p, yt, n);
            double l1 = 0; for (uint64_t i = 0; i < n; i++) l1 += fabs((double)yt[i] * x[i]);
            double e1 = fabs((double)o[k] - i16) / l1, e2 = fabs((double)o[k] - ref) / l1;
            if (e1 > wi) wi = e1; if (e2 > wr) wr = e2;
        }
    }
    double best[3] = { 1e9, 1e9, 1e9 };
    for (int it = 0; it < 20; it++) {
        double t0 = now(); for (int r = 0; r < rows; r++) yh[r] = q4_dot_row(Q4_T_IQ1_S, w + r * rb, x, n);
        double t1 = now(); for (int r = 0; r < rows; r++) yh[r] = q4_dot_row_iq1_s_i16(w + r * rb, xh, xl, dy, bs, n);
        double t2 = now(); for (int r = 0; r < rows; r += 2) q4_dot_2row_iq1_s_hl(w + r * rb, w + (r + 1) * rb, xhl, dy, bs, n, &yh[r]);
        double t3 = now();
        if (t1 - t0 < best[0]) best[0] = t1 - t0; if (t2 - t1 < best[1]) best[1] = t2 - t1; if (t3 - t2 < best[2]) best[2] = t3 - t2;
    }
    printf("IQ1_S: worst rel vs i16 %.2e, vs f32 %.2e, pairing mismatches %d\n", wi, wr, bad);
    printf("ms/%d rows: f32 %.3f  i16-sdot %.3f  hl-smmla %.3f\n", rows, best[0] * 1e3, best[1] * 1e3, best[2] * 1e3);
    int ok = wi < 1e-5 && wr < 1e-3 && !bad; printf(ok ? "PASS\n" : "FAIL\n"); return !ok;
}
