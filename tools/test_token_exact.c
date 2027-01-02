/* test_token_exact.c - a token must get the same bits whether its row is computed alone
 * (plain decoding) or next to another token (verifying a guess). Speculative output equals
 * plain output only while every pair of kernels below agrees bit for bit:
 *   Q4_K / Q5_K int8:  q4_dot_2row_kq8_i8_t1  = q4_dot_2row_kq8_i8x2
 *   BF16:              q4_dot_row_bf16        = ..._bf16_t2 = ..._bf16_t2x2 */
#include "quant.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rng = 0x5eed1234u;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; }
static float frnd(float a) { return ((float)(rnd() & 0xffffff) / 8388608.0f - 1.0f) * a; }
static uint16_t f2h(float f) { __fp16 h = (__fp16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
static int fails;
#define CHECK(c, ...) do { if (!(c) && fails++ < 8) { printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); } } while (0)

static void kq8(int q5, uint64_t n) {
    enum { ROWS = 64 };
    const uint32_t type = q5 ? Q4_T_Q5_K : Q4_T_Q4_K;
    const size_t rb = q4_row_bytes(type, n), sbb = q5 ? 176 : 144, nb = n / 32;
    uint8_t *w = malloc(rb * ROWS);
    float *x = malloc(sizeof(float) * n * 2), *dy = malloc(4 * nb), *bs = malloc(4 * nb), *dy2 = malloc(8 * nb), *bs2 = malloc(8 * nb);
    int8_t *xq = malloc(n), *xi = malloc(2 * n);
    for (size_t i = 0; i < rb * ROWS; i++) w[i] = (uint8_t)rnd();
    for (size_t b = 0; b < rb * ROWS / sbb; b++) {
        const uint16_t d = f2h(0.001f + fabsf(frnd(0.02f))), dm = f2h(fabsf(frnd(0.02f)));
        memcpy(w + b * sbb, &d, 2); memcpy(w + b * sbb + 2, &dm, 2);
    }
    /* uneven block sizes, as in real activations: equal ones can hide a changed order */
    for (uint64_t i = 0; i < 2 * n; i++) x[i] = frnd(ldexpf(1.0f, (int)(i / 32 * 7 % 9) - 4));
    q4_quant_2tok_i8(x, x + n, xi, dy2, bs2, nb, n);
    for (int t = 0; t < 2; t++) {
        q4_quant_row_q8k(x + (size_t)t * n, xq, dy, bs, n);
        CHECK(!memcmp(dy, dy2 + (size_t)t * nb, 4 * nb) && !memcmp(bs, bs2 + (size_t)t * nb, 4 * nb), "q%d n=%d t=%d: input scales differ", 4 + q5, (int)n, t);
        for (int r = 0; r < ROWS; r += 2) {
            float one[2], two[4];
            q4_dot_2row_kq8_i8_t1(type, w + r * rb, w + (r + 1) * rb, NULL, NULL, xq, dy, bs, n, one);
            q4_dot_2row_kq8_i8x2(type, w + r * rb, w + (r + 1) * rb, NULL, NULL, xi, dy2, bs2, nb, n, two);
            CHECK(!memcmp(one, two + 2 * t, 8), "q%d n=%d row %d token %d: alone %.9g %.9g, paired %.9g %.9g", 4 + q5, (int)n, r, t, one[0], one[1], two[2 * t], two[2 * t + 1]);
        }
    }
    free(w); free(x); free(dy); free(bs); free(dy2); free(bs2); free(xq); free(xi);
}

static void bf16(uint64_t n) {
    uint16_t *w = malloc(2 * n), *hi[2], *lo[2]; float *x = malloc(4 * n);
    for (int t = 0; t < 2; t++) {
        hi[t] = malloc(2 * n); lo[t] = malloc(2 * n);
        for (uint64_t i = 0; i < n; i++) x[i] = frnd(ldexpf(1.0f, (int)(rnd() % 9) - 4));
        q4_f32_to_bf16x2(x, hi[t], lo[t], n);
    }
    for (int it = 0; it < 64; it++) {
        for (uint64_t i = 0; i < n; i++) x[i] = frnd(ldexpf(1.0f, (int)(rnd() % 9) - 4));
        q4_f32_to_bf16(x, w, n);
        float a[2], b[2], c[2];
        for (int t = 0; t < 2; t++) a[t] = q4_dot_row_bf16(w, hi[t], n);
        q4_dot_row_bf16_t2(w, hi[0], hi[1], n, &b[0], &b[1]);
        CHECK(!memcmp(a, b, 8), "bf16 n=%d: alone %.9g %.9g, paired %.9g %.9g", (int)n, a[0], a[1], b[0], b[1]);
        for (int t = 0; t < 2; t++) a[t] += q4_dot_row_bf16(w, lo[t], n);
        q4_dot_row_bf16_t2x2(w, hi[0], lo[0], hi[1], lo[1], n, &c[0], &c[1]);
        CHECK(!memcmp(a, c, 8), "bf16 hi+lo n=%d: alone %.9g %.9g, paired %.9g %.9g", (int)n, a[0], a[1], c[0], c[1]);
    }
    /* the vector rounding must be the scalar one (nearest, ties to even) */
    for (uint64_t i = 0; i < n; i++) { uint32_t u = rnd(); if ((u >> 23 & 255) == 255 || !(u >> 23 & 255)) u = 0x3f808000u + (u & 0x1ffffu); if (i % 3 == 0) u = (u & ~0xffffu) | 0x8000u; memcpy(&x[i], &u, 4); }
    q4_f32_to_bf16(x, w, n);
    for (uint64_t i = 0; i < n; i++) { uint32_t u; memcpy(&u, &x[i], 4); u += 0x7fffu + ((u >> 16) & 1u); CHECK(w[i] == (uint16_t)(u >> 16), "bf16 rounding of %.9g: %04x, expected %04x", x[i], w[i], u >> 16); }
    for (int t = 0; t < 2; t++) { free(hi[t]); free(lo[t]); }
    free(w); free(x);
}

int main(void) {
    for (int q5 = 0; q5 < 2; q5++) for (uint64_t n = 256; n <= 4096; n *= 2) kq8(q5, n);
    for (uint64_t n = 8; n <= 2056; n += 64) bf16(n);
    printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
    return fails != 0;
}
