/* test_kq8_hl.c - SMMLA two-row KQ8 int16 kernel vs q4_dot_row_kq8_i16 and
 * the f32 reference, Q4_K and Q5_K; plus pairing independence.
 * Build: clang -O3 -march=armv8.2-a+fp16+dotprod+i8mm -Isrc -lm \
 *            tools/test_kq8_hl.c src/quant.c -o tools/test_kq8_hl */
#include "quant.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
static uint32_t rng = 0x1234abcdu;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return (rng >> 8) & 0xffffffu; }
int main(void) {
    const uint64_t n = 2048; const int rows = 64; int fail = 0;
    static const uint16_t pats[] = { 0x2000, 0x2400, 0x1C00, 0x2200, 0xA000 };
    float *x = malloc(4 * n);
    for (uint64_t i = 0; i < n; i++) x[i] = ((float)rnd() / 16777216.0f - 0.5f) * ((i % 64) ? 1.0f : 8.0f);
    int8_t *xh = malloc(n), *xl = malloc(n), *xhl = malloc(2 * n);
    float dy[64], bs[64], dy2[64], bs2[64];
    q4_quant_row_q8k_i16(x, xh, xl, dy, bs, n);
    q4_quant_row_q8k_hl(x, xhl, dy2, bs2, n);
    for (int i = 0; i < 64; i++) if (dy[i] != dy2[i] || bs[i] != bs2[i]) { printf("quant scale mismatch\n"); fail = 1; break; }
    for (uint64_t c = 0; c < n / 8; c++)
        if (memcmp(xhl + 16 * c, xh + 8 * c, 8) || memcmp(xhl + 16 * c + 8, xl + 8 * c, 8)) { printf("interleave mismatch\n"); fail = 1; break; }
    uint32_t types[2] = { Q4_T_Q4_K, Q4_T_Q5_K };
    for (int ti = 0; ti < 2; ti++) {
        uint32_t t = types[ti]; size_t rb = q4_row_bytes(t, n); size_t sbb = rb / (n / 256);
        uint8_t *w = malloc(rb * rows);
        for (size_t i = 0; i < rb * rows; i++) w[i] = (uint8_t)rnd();
        for (int r = 0; r < rows; r++) for (uint64_t b = 0; b < n / 256; b++) {
            uint8_t *p = w + r * rb + b * sbb; uint16_t d = pats[rnd() % 5], dm = pats[rnd() % 4];
            memcpy(p, &d, 2); memcpy(p + 2, &dm, 2); }
        double worst_i16 = 0, worst_ref = 0; int pair_bad = 0;
        float *yt = malloc(4 * n);
        for (int r = 0; r + 1 < rows; r += 2) {
            float o[2], s0[2], s1[2];
            q4_dot_2row_kq8_hl(t, w + r * rb, w + (r + 1) * rb, xhl, dy, bs, n, o);
            q4_dot_2row_kq8_hl(t, w + r * rb, w + r * rb, xhl, dy, bs, n, s0);
            q4_dot_2row_kq8_hl(t, w + (r + 1) * rb, w + (r + 1) * rb, xhl, dy, bs, n, s1);
            if (o[0] != s0[0] || o[1] != s1[0] || s0[0] != s0[1]) pair_bad++;
            for (int k = 0; k < 2; k++) {
                const uint8_t *p = w + (r + k) * rb;
                float ref = q4_dot_row(t, p, x, n);
                float i16 = q4_dot_row_kq8_i16(t, p, xh, xl, dy, bs, n);
                q4_dequant_row(t, p, yt, n);
                double l1 = 0; for (uint64_t i = 0; i < n; i++) l1 += fabs((double)yt[i] * x[i]);
                double e1 = fabs((double)o[k] - i16) / l1, e2 = fabs((double)o[k] - ref) / l1;
                if (e1 > worst_i16) worst_i16 = e1;
                if (e2 > worst_ref) worst_ref = e2;
            }
        }
        printf("%s: worst rel vs i16 %.2e, vs f32 %.2e, pairing mismatches %d\n",
               ti ? "Q5_K" : "Q4_K", worst_i16, worst_ref, pair_bad);
        if (worst_i16 > 1e-5 || worst_ref > 1e-3 || pair_bad) fail = 1;
        free(w); free(yt);
    }
    printf(fail ? "FAIL\n" : "PASS\n");
    return fail;
}
