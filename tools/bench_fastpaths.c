/* bench_fastpaths.c - kernel-level A/B for the P1 (BF16 bfdot) and P5
 * (int8 SDOT IQ1_S) fast paths, isolated from model/session noise.
 * Shapes mirror the real tensors:
 *   P1: ple_key  [8192 rows x 2048] BF16, ple_value [2048 x 2048] BF16
 *   P5: IQ1_S gate/up [512 rows x 2048] - quantization pass amortized over
 *       all rows, as in matvec().
 * Build: clang -O3 -march=armv8.2-a+fp16+dotprod+i8mm -funroll-loops -Isrc
 *            -lm tools/bench_fastpaths.c -o tools/bench_fastpaths
 */
#include "../src/quant.c"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static uint32_t rng = 0xfeedfaceu;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return (rng >> 8) & 0xffffffu; }

static void bench_bf16(const char *name, uint64_t rows, uint64_t n) {
    size_t rb = q4_row_bytes(Q4_T_BF16, n);
    uint8_t *w = (uint8_t *)malloc(rb * rows);
    float *x = (float *)malloc(4 * n);
    uint16_t *xb = (uint16_t *)malloc(2 * n);
    for (uint64_t r = 0; r < rows; r++) {
        /* valid positive bf16 patterns, deterministic */
        for (uint64_t i = 0; i < n; i++) {
            uint16_t bits = (uint16_t)(0x3F00 | (rnd() & 0x7F));
            w[r * rb + 2 * i] = (uint8_t)(bits & 0xFF);
            w[r * rb + 2 * i + 1] = (uint8_t)(bits >> 8);
        }
    }
    for (uint64_t i = 0; i < n; i++) x[i] = (float)(rnd() & 0xffff) / 65535.0f;
    const int reps = 30;
    double sink = 0;
    /* scalar reference path */
    double t0 = now();
    for (int r = 0; r < reps; r++)
        for (uint64_t row = 0; row < rows; row++)
            sink += q4_dot_row(Q4_T_BF16, w + row * rb, x, n);
    double t_scalar = (now() - t0) / reps;
    /* bfdot path: one conversion + rows of native bf16 dots */
    t0 = now();
    for (int r = 0; r < reps; r++) {
        q4_f32_to_bf16(x, xb, n);
        for (uint64_t row = 0; row < rows; row++)
            sink += q4_dot_row_bf16(w + row * rb, xb, n);
    }
    double t_bf16 = (now() - t0) / reps;
    printf("%-22s scalar %7.2f ms/pass   bfdot %7.2f ms/pass   speedup %5.2fx  (sink %g)\n",
           name, t_scalar * 1e3, t_bf16 * 1e3, t_scalar / t_bf16, sink);
    free(w); free(x); free(xb);
}

static void bench_iq1_int8(const char *name, uint64_t rows, uint64_t n) {
    size_t rb = q4_row_bytes(Q4_T_IQ1_S, n);
    uint8_t *w = (uint8_t *)malloc(rb * rows);
    float *x = (float *)malloc(4 * n);
    int8_t *xq = (int8_t *)malloc(n);
    float *sx = (float *)malloc((n / 32) * 4);
    float *bs = (float *)malloc((n / 32) * 4);
    for (uint64_t i = 0; i < rb * rows; i++) w[i] = (uint8_t)rnd();
    for (uint64_t i = 0; i < n; i++)
        x[i] = (float)((rnd() >> 8) & 0xffff) / 32767.5f - 1.0f;
    const int reps = 30;
    double sink = 0;
    double t0 = now();
    for (int r = 0; r < reps; r++)
        for (uint64_t row = 0; row < rows; row++)
            sink += q4_dot_row(Q4_T_IQ1_S, w + row * rb, x, n);
    double t_f32 = (now() - t0) / reps;
    t0 = now();
    for (int r = 0; r < reps; r++) {
        q4_quant_row_i8(x, xq, sx, n);
        q4_block_sums_f32(x, bs, n);
        for (uint64_t row = 0; row < rows; row++)
            sink += q4_dot_row_iq1_s_int8(w + row * rb, xq, sx, bs, n);
    }
    double t_i8 = (now() - t0) / reps;
    printf("%-22s dequant+f32 %7.2f ms/pass   int8 SDOT %7.2f ms/pass   speedup %5.2fx  (sink %g)\n",
           name, t_f32 * 1e3, t_i8 * 1e3, t_f32 / t_i8, sink);
    free(w); free(x); free(xq); free(sx); free(bs);
}

int main(void) {
    bench_bf16("P1 ple_key 8192x2048", 8192, 2048);
    bench_bf16("P1 ple_value 2048x2048", 2048, 2048);
    bench_iq1_int8("P5 gate/up 512x2048", 512, 2048);
    return 0;
}
