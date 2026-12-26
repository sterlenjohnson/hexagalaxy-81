/* test_kq8_mt.c - q4_dot_2row_kq8_hl_mt must equal q4_dot_2row_kq8_hl bit
 * for bit per token (Q4_K and Q5_K), plus a speed comparison at T=4.
 * Build: clang -O3 -march=armv8.2-a+fp16+dotprod+i8mm -Isrc tools/test_kq8_mt.c src/quant.c -lm */
#include "quant.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint16_t f2h(float f) { _Float16 h = (_Float16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
int main(void) {
    const uint64_t n = 2048; const int T = 4; const int rows = 512;
    int fails = 0;
    for (int q5 = 0; q5 < 2; q5++) {
        uint32_t type = q5 ? Q4_T_Q5_K : Q4_T_Q4_K;
        size_t rb = q4_row_bytes(type, n);
        uint8_t *w = malloc(rb * rows);
        srand(1 + q5);
        for (size_t i = 0; i < rb * rows; i++) w[i] = (uint8_t)rand();
        for (int r = 0; r < rows; r++)
            for (uint64_t sb = 0; sb < n / 256; sb++) {
                uint8_t *b = w + r * rb + sb * (q5 ? 176 : 144);
                uint16_t d = f2h(0.01f + (rand() % 100) * 1e-4f), dm = f2h((rand() % 100) * 1e-4f);
                memcpy(b, &d, 2); memcpy(b + 2, &dm, 2);
            }
        float *x = malloc(sizeof(float) * n * T);
        for (uint64_t i = 0; i < n * T; i++) x[i] = (float)rand() / RAND_MAX * 2 - 1;
        int8_t *xhl = malloc(2 * n * T); float *dy = malloc(sizeof(float) * n / 32 * T), *bs = malloc(sizeof(float) * n / 32 * T);
        for (int t = 0; t < T; t++)
            q4_quant_row_q8k_hl(x + t * n, xhl + t * 2 * n, dy + t * n / 32, bs + t * n / 32, n);
        for (int r = 0; r + 1 < rows; r += 2)
            for (int nt = 1; nt <= 4; nt++) {
                float o[8], ref[2];
                q4_dot_2row_kq8_hl_mt(type, w + r * rb, w + (r + 1) * rb, xhl, 2 * n, dy, bs, n / 32, n, nt, o);
                for (int t = 0; t < nt; t++) {
                    q4_dot_2row_kq8_hl(type, w + r * rb, w + (r + 1) * rb, xhl + t * 2 * n, dy + t * n / 32, bs + t * n / 32, n, ref);
                    if (memcmp(ref, o + 2 * t, 8)) { if (fails++ < 5) printf("mismatch q5=%d r=%d nt=%d t=%d %g/%g vs %g/%g\n", q5, r, nt, t, ref[0], ref[1], o[2*t], o[2*t+1]); }
                }
            }
        double b1 = 1e9, b4 = 1e9;
        for (int it = 0; it < 20; it++) {
            float o[8]; double t0 = now();
            for (int r = 0; r + 1 < rows; r += 2) for (int t = 0; t < 4; t++)
                q4_dot_2row_kq8_hl(type, w + r * rb, w + (r + 1) * rb, xhl + t * 2 * n, dy + t * n / 32, bs + t * n / 32, n, o);
            double d = now() - t0; if (d < b1) b1 = d;
            t0 = now();
            for (int r = 0; r + 1 < rows; r += 2)
                q4_dot_2row_kq8_hl_mt(type, w + r * rb, w + (r + 1) * rb, xhl, 2 * n, dy, bs, n / 32, n, 4, o);
            d = now() - t0; if (d < b4) b4 = d;
        }
        printf("%s: 4x single %.3f ms, mt4 %.3f ms (%.2fx)\n", q5 ? "Q5_K" : "Q4_K", b1 * 1e3, b4 * 1e3, b1 / b4);
    }
    printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
    return fails != 0;
}
