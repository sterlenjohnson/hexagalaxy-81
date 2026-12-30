/* checks the quant_more.h formats against ggml's reference decoders on random blocks,
 * and times the two-row kernels. cc -O3 ... tools/test_formats.c src/quant.c libggml-base.a */
#include "quant.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
void dequantize_row_iq4_xs(const void *, float *, int64_t); void dequantize_row_iq4_nl(const void *, float *, int64_t);
void dequantize_row_iq2_s(const void *, float *, int64_t);  void dequantize_row_q2_0(const void *, float *, int64_t);
void dequantize_row_q6_K(const void *, float *, int64_t);   void dequantize_row_q8_0(const void *, float *, int64_t);
void dequantize_row_q4_K(const void *, float *, int64_t);   void dequantize_row_q5_K(const void *, float *, int64_t);
void dequantize_row_iq2_xs(const void *, float *, int64_t); void dequantize_row_iq1_s(const void *, float *, int64_t);
void dequantize_row_iq2_xxs(const void *, float *, int64_t); void dequantize_row_iq1_m(const void *, float *, int64_t);
void dequantize_row_iq3_xxs(const void *, float *, int64_t); void dequantize_row_iq3_s(const void *, float *, int64_t);
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(void) {
    struct { uint32_t t; void (*f)(const void *, float *, int64_t); int n; int doff; } T[] = {
        { Q4_T_IQ4_XS, dequantize_row_iq4_xs, 2304, 0 }, { Q4_T_IQ4_NL, dequantize_row_iq4_nl, 1152, 0 },
        { Q4_T_IQ2_S, dequantize_row_iq2_s, 2304, 0 }, { Q4_T_Q2_0, dequantize_row_q2_0, 1152, 0 },
        { Q4_T_Q6_K, dequantize_row_q6_K, 2304, 208 }, { Q4_T_Q8_0, dequantize_row_q8_0, 2304, 0 },
        { Q4_T_Q4_K, dequantize_row_q4_K, 2304, 140 }, { Q4_T_Q5_K, dequantize_row_q5_K, 2304, 172 },
        { Q4_T_IQ2_XS, dequantize_row_iq2_xs, 2304, 0 }, { Q4_T_IQ2_XXS, dequantize_row_iq2_xxs, 2304, 0 },
        { Q4_T_IQ3_XXS, dequantize_row_iq3_xxs, 2304, 0 }, { Q4_T_IQ3_S, dequantize_row_iq3_s, 2304, 0 },
        { Q4_T_IQ1_S, dequantize_row_iq1_s, 2304, 0 }, { Q4_T_IQ1_M, dequantize_row_iq1_m, 2304, 0 } };
    enum { ROWS = 2304 }; int bad = 0;
    srand(1);
    for (unsigned k = 0; k < sizeof T / sizeof *T; k++) {
        int n = T[k].n; q4_type_info ti; q4_type_get(T[k].t, &ti);
        size_t rb = q4_row_bytes(T[k].t, n); uint8_t *w = malloc(rb * ROWS);
        for (size_t i = 0; i < rb * ROWS; i++) w[i] = rand();
        for (size_t b = 0; b < rb * ROWS; b += ti.block_bytes) { w[b + T[k].doff] = rand(); w[b + T[k].doff + 1] = 0x20 | (rand() & 3);
            if (T[k].t == Q4_T_Q4_K || T[k].t == Q4_T_Q5_K) { w[b + T[k].doff + 2] = rand(); w[b + T[k].doff + 3] = 0x20; } }
        float *a = malloc(4 * n), *c = malloc(4 * n), x[4][2304], dy[4][72], bs[4][72]; int8_t hl[4][4608];
        const int8_t *xs[4]; const float *dys[4], *bss[4];
        for (int t = 0; t < 4; t++) { for (int i = 0; i < n; i++) x[t][i] = (rand() % 2001 - 1000) * 1e-3f; q4_quant_row_q8k_hl(x[t], hl[t], dy[t], bs[t], n); xs[t] = hl[t]; dys[t] = dy[t]; bss[t] = bs[t]; }
        double md = 0, me = 0, mr = 0; q4_hl_mt_fn f = q4_hl_mt_for(T[k].t);
        for (int r = 0; r < 64; r++) {
            T[k].f(w + r * rb, a, n); q4_dequant_row(T[k].t, w + r * rb, c, n);
            for (int i = 0; i < n; i++) md = fmax(md, fabs(a[i] - c[i]));
            float o[8]; f(w + r * rb, w + (r ^ 1) * rb, xs, dys, bss, n, 4, o);
            for (int t = 0; t < 4; t++) { double s = 0, z = 0; for (int i = 0; i < n; i++) { s += (double)a[i] * x[t][i]; z += fabs((double)a[i] * x[t][i]); } me = fmax(me, fabs(o[2 * t] - s) / z); mr = fmax(mr, z); }
        }
        double g[5];
        for (int nt = 1; nt <= 4; nt++) { double t0 = now(); float o[8], q = 0; int it = 0; do { for (int r = 0; r < ROWS; r += 2) { f(w + r * rb, w + (r + 1) * rb, xs, dys, bss, n, nt, o); q += o[0]; } it++; } while (now() - t0 < 0.15); g[nt] = (double)it * ROWS * n * nt / (now() - t0) * 1e-9; if (q == 12345) puts(""); }
        q4_row1_fn f1 = q4_row1_for(T[k].t); g[0] = 0;
        if (f1) {
            static int8_t xp[4608]; memcpy(xp, hl[0], 2 * n); q4_hl_to_planar(xp, n);
            for (int r = 0; r < 64; r++) { float o[8]; f(w + r * rb, w + r * rb, xs, dys, bss, n, 1, o); double z = 0; q4_dequant_row(T[k].t, w + r * rb, c, n); for (int i = 0; i < n; i++) z += fabs((double)c[i] * x[0][i]); me = fmax(me, fabs(f1(w + r * rb, xp, dy[0], bs[0], n) - o[0]) / z); }
            double t0 = now(); float q = 0; int it = 0; do { for (int r = 0; r < ROWS; r++) q += f1(w + r * rb, xp, dy[0], bs[0], n); it++; } while (now() - t0 < 0.15); g[0] = (double)it * ROWS * n / (now() - t0) * 1e-9; if (q == 12345) puts("");
        }
        int ok = md == 0 && me < 2e-5; bad += !ok;
        printf("%-8s decode diff %.1e  dot err %.1e  %s   GMAC/s 1x1 %.1f  T1 %.1f T2 %.1f T3 %.1f T4 %.1f\n", ti.name, md, me, ok ? "ok" : "BAD", g[0], g[1], g[2], g[3], g[4]);
        free(w); free(a); free(c);
    }
    return bad;
}
