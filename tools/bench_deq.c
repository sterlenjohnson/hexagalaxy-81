/* bench_deq.c - dequant kernel throughput per type, before/after comparison.
 * Times q4_dequant_row over random packed data shaped like real tensors.
 * Build: clang -O3 -march=armv8.2-a+fp16+dotprod+i8mm -Isrc -o bench_deq \
 *            tools/bench_deq.c src/quant.c -lm
 * (quant_tables.h is included by quant.c; nothing extra needed.)
 */
#include "quant.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static uint32_t rng = 0x1234567u;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return (rng >> 8) & 0xffffffu; }

struct case_t { const char *name; uint32_t type; uint64_t rows; uint64_t n; };

int main(void) {
    static const struct case_t cases[] = {
        { "IQ1_S   2048x512", Q4_T_IQ1_S,   512, 2048 },
        { "IQ2_XXS 2048x512", Q4_T_IQ2_XXS, 512, 2048 },
        { "IQ2_XS  2048x512", Q4_T_IQ2_XS,  512, 2048 },
        { "IQ4_NL  8x1250016", Q4_T_IQ4_NL, 8, 1250016 },
        { "Q4_K    2048x2048", Q4_T_Q4_K,   2048, 2048 },
        { "Q5_K    2048x512", Q4_T_Q5_K,    512, 2048 },
        { "BF16    8192x2048", Q4_T_BF16,   8192, 2048 },
    };
    float *dst = (float *)malloc(16 << 20);
    const int reps = 20;
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        const struct case_t *k = &cases[c];
        size_t rb = q4_row_bytes(k->type, k->n);
        if (!rb || k->n * 4 > (16 << 20)) { printf("%-26s SKIP\n", k->name); continue; }
        uint8_t *src = (uint8_t *)malloc(rb * k->rows);
        for (size_t i = 0; i < rb * k->rows; i++) src[i] = (uint8_t)rnd();
        double t0 = now();
        for (int r = 0; r < reps; r++)
            for (uint64_t row = 0; row < k->rows; row++)
                q4_dequant_row(k->type, src + row * rb, dst, k->n);
        double dt = (now() - t0) / reps;
        double elems = (double)k->rows * k->n;
        printf("%-26s %8.3f ms/pass  %7.1f Melem/s  (%.2f ns/elem)\n",
               k->name, dt * 1e3, elems / dt / 1e6, dt * 1e9 / elems);
        free(src);
    }
    free(dst);
    return 0;
}
