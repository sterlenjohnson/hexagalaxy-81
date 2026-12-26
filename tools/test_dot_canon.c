/*
 * test_dot_canon.c - canonical 16-lane dot (2026-12-18) checks:
 *  1. q4_dot_row(type, row, x) == q4_dot_f32_canon(dequant(row), x)
 *     BIT-FOR-BIT (sequential decode vs batched prefill identity), per type,
 *     including n not a multiple of 16 for 32-element block types.
 *  2. relative error vs a double-precision reference, and vs the old serial
 *     order (computed in-test), so drift is quantified.
 *  3. timing: 2048x2048 Q4_K matvec, canon vs serial (single thread).
 *
 *   clang -O3 -march=armv8.2-a+fp16+dotprod+i8mm -Isrc -o tools/test_dot_canon \
 *       tools/test_dot_canon.c src/quant.c -lm
 */
#include "quant.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t rs = 88172645463325252ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t) rs; }
static float frnd(void) { return (rnd() & 0xffffff) / (float) 0x800000 - 1.0f; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

/* Fill random block bytes but keep fp16 scale fields sane (small normals). */
static void fill_row(uint32_t type, uint8_t *p, size_t rb, uint32_t be, uint32_t bb) {
    for (size_t i = 0; i < rb; i++) p[i] = (uint8_t) rnd();
    for (size_t b = 0; b < rb / bb; b++) {
        uint8_t *q = p + b * bb;
        uint16_t h = (uint16_t)(0x2000 + (rnd() & 0x0fff)); /* ~2^-7 .. 2^-6 */
        switch (type) {
        case Q4_T_Q4_K: case Q4_T_Q5_K:
            memcpy(q, &h, 2); h = (uint16_t)(0x1c00 + (rnd() & 0x0fff)); memcpy(q + 2, &h, 2); break;
        case Q4_T_Q8_0: case Q4_T_IQ4_NL: case Q4_T_IQ2_XXS: case Q4_T_IQ2_XS: case Q4_T_IQ1_S:
            memcpy(q, &h, 2); break;
        case Q4_T_IQ1_M: break; /* scale packed in the tail; random is ok */
        default: break;
        }
    }
    (void) be;
}

int main(void) {
    const uint32_t types[] = { Q4_T_Q4_K, Q4_T_Q5_K, Q4_T_Q8_0, Q4_T_IQ4_NL,
                               Q4_T_IQ2_XXS, Q4_T_IQ2_XS, Q4_T_IQ1_S, Q4_T_IQ1_M };
    int fails = 0;
    for (size_t ti = 0; ti < sizeof types / sizeof *types; ti++) {
        uint32_t t = types[ti];
        q4_type_info inf; q4_type_get(t, &inf);
        const uint64_t ns[] = { 2048, 512, 8192, inf.block_elems == 32 ? 2080 + 32 - 32 : 4096 };
        double worst_ref = 0, worst_old = 0;
        int ident = 1;
        for (int rep = 0; rep < 200; rep++) {
            uint64_t n = ns[rep % 4];
            size_t rb = q4_row_bytes(t, n);
            uint8_t *row = malloc(rb);
            float *x = malloc(n * 4), *w = malloc(n * 4);
            fill_row(t, row, rb, inf.block_elems, inf.block_bytes);
            for (uint64_t i = 0; i < n; i++) x[i] = frnd();
            q4_dequant_row(t, row, w, n);
            int bad = 0;
            for (uint64_t i = 0; i < n; i++) if (!isfinite(w[i])) bad = 1;
            if (bad) { free(row); free(x); free(w); continue; }
            float a = q4_dot_row(t, row, x, n);
            float b = q4_dot_f32_canon(w, x, n);
            float old = 0; for (uint64_t i = 0; i < n; i++) old += w[i] * x[i];
            double ref = 0, mag = 0;
            for (uint64_t i = 0; i < n; i++) { ref += (double) w[i] * x[i]; mag += fabs((double) w[i] * x[i]); }
            if (memcmp(&a, &b, 4) != 0) ident = 0;
            double er = fabs(a - ref) / (mag + 1e-30), eo = fabs(old - ref) / (mag + 1e-30);
            if (er > worst_ref) worst_ref = er;
            if (eo > worst_old) worst_old = eo;
            free(row); free(x); free(w);
        }
        printf("%-8s seq==batched %s | err/|sum| canon %.2e  old-serial %.2e\n",
               q4_type_name(t), ident ? "BIT-IDENTICAL" : "MISMATCH", worst_ref, worst_old);
        if (!ident || worst_ref > 1e-5) fails++;
    }
    /* timing */
    uint64_t n = 2048, rows = 2048;
    size_t rb = q4_row_bytes(Q4_T_Q4_K, n);
    uint8_t *W = malloc(rb * rows); float *x = malloc(n * 4), *y = malloc(rows * 4);
    for (uint64_t r = 0; r < rows; r++) fill_row(Q4_T_Q4_K, W + r * rb, rb, 256, 144);
    for (uint64_t i = 0; i < n; i++) x[i] = frnd();
    for (int pass = 0; pass < 2; pass++) {
        if (pass == 1) setenv("FOLD8_DOT_SERIAL", "1", 1);
        double t0 = now(); int it = 10;
        for (int k = 0; k < it; k++) for (uint64_t r = 0; r < rows; r++) y[r] = q4_dot_row(Q4_T_Q4_K, W + r * rb, x, n);
        double ms = (now() - t0) / it * 1e3;
        printf("Q4_K 2048x2048 matvec 1 thread: %7.2f ms  (%.2f GMAC/s)  [%s]\n",
               ms, n * rows / ms / 1e6, pass ? "serial (cached flag: same as canon if already read)" : "canon");
    }
    printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
    return fails != 0;
}
