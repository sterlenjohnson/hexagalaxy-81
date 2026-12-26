/* test_q8_hl.c - Q8_0 int16 hi/lo SMMLA matvec vs f32 and the int8 path.
 * Build: clang -O3 -march=armv8.2-a+fp16+dotprod+i8mm -Isrc -pthread -lm \
 *   tools/test_q8_hl.c src/qmat.c src/pool.c -o tools/test_q8_hl */
#include "qmat.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
static uint32_t rng = 0x77aa55u;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return (rng >> 8) & 0xffffffu; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(void) {
    int k = 8192, n = 257; /* odd n exercises the lone-row path */
    int nb = k / 32; size_t rb = (size_t)nb * 34;
    uint8_t *W = malloc(rb * n);
    for (size_t i = 0; i < rb * n; i++) W[i] = (uint8_t)rnd();
    for (int r = 0; r < n; r++) for (int b = 0; b < nb; b++) { uint16_t d = 0x2000 + (rnd() % 0x400); memcpy(W + r * rb + b * 34, &d, 2); }
    float *x = malloc(4 * k), *yr = malloc(4 * n), *y8 = malloc(4 * n), *yh = malloc(4 * n), *yh4 = malloc(4 * n), *row = malloc(4 * k);
    for (int i = 0; i < k; i++) x[i] = ((float)rnd() / 16777216.0f - 0.5f) * ((i % 64) ? 1.0f : 8.0f);
    for (int r = 0; r < n; r++) { q8_0_dequant_row(W, r, k, row); double s = 0; for (int i = 0; i < k; i++) s += (double)row[i] * x[i]; yr[r] = (float)s; }
    q8_0_gemm(W, n, k, x, 1, y8, NULL);
    q8_0_matvec_hl(W, n, k, x, yh, NULL);
    pool_t *p = pool_create(4);
    q8_0_matvec_hl(W, n, k, x, yh4, p);
    double e8 = 0, eh = 0, s = 0; int split = 0;
    for (int r = 0; r < n; r++) { e8 += (y8[r] - yr[r]) * (y8[r] - yr[r]); eh += (yh[r] - yr[r]) * (yh[r] - yr[r]); s += yr[r] * yr[r]; if (yh[r] != yh4[r]) split++; }
    printf("rel-rms vs f64: int8 %.2e  hl %.2e  (ratio %.0fx); thread-split mismatches %d\n", sqrt(e8 / s), sqrt(eh / s), sqrt(e8 / eh), split);
    double t0 = now(); for (int i = 0; i < 200; i++) q8_0_gemm(W, n, k, x, 1, y8, NULL);
    double t1 = now(); for (int i = 0; i < 200; i++) q8_0_matvec_hl(W, n, k, x, yh, NULL);
    double t2 = now();
    printf("1-thread: int8 %.3f ms  hl %.3f ms\n", (t1 - t0) / 200 * 1e3, (t2 - t1) / 200 * 1e3);
    int ok = sqrt(eh / s) < 1e-4 && split == 0;
    printf(ok ? "PASS\n" : "FAIL\n");
    return !ok;
}
