/* test_sme.c - SME f16 panel GEMM vs f32 reference: error + GMAC/s.
 * clang -O3 -march=armv9-a+sme+fp16 -Isrc tools/test_sme.c src/sme.c -o tools/test_sme -lm */
#include <stdlib.h>
#include "sme.h"
#include <math.h>
#include <stdio.h>
#define _GNU_SOURCE
#include <stdlib.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static float rnd(unsigned *s) { *s = *s * 1103515245u + 12345u; return ((*s >> 8) & 0xffff) / 32768.0f - 1.0f; }
int main(int argc, char **argv) {
    int T = argc > 1 ? atoi(argv[1]) : 77, K = argc > 2 ? atoi(argv[2]) : 2048, N = argc > 3 ? atoi(argv[3]) : 200;
    if (!sme_available()) { puts("no SME"); return 77; }
    unsigned s = 1;
    float *A = malloc((size_t)T * K * 4), *W = malloc((size_t)N * K * 4);
    for (size_t i = 0; i < (size_t)T * K; i++) A[i] = rnd(&s) * (i % 97 == 0 ? 300.0f : 3.0f);
    for (size_t i = 0; i < (size_t)N * K; i++) W[i] = rnd(&s) * 0.02f;
    float *C = calloc((size_t)T * N, 4), *R = malloc((size_t)T * N * 4);
    for (int t = 0; t < T; t++) for (int n = 0; n < N; n++) {
        double a = 0; for (int k = 0; k < K; k++) a += (double)A[(size_t)t * K + k] * W[(size_t)n * K + k];
        R[(size_t)t * N + n] = (float)a;
    }
    uint16_t *ap = malloc(sme_ap_elems(T, K) * 2), *wp = malloc((size_t)32 * K * 2);
    float sa[4096], sw[32];
    double t0 = now();
    sme_pack_a(A, NULL, T, K, ap, sa);
    double tpa = now() - t0, tpw = 0, tg = 0;
    for (int r = 0; r < N; r += 32) {
        int nr = N - r < 32 ? N - r : 32;
        double a = now(); sme_pack_w(W + (size_t)r * K, nr, K, wp, sw);
        double b = now(); sme_gemm_panel(ap, sa, T, K, wp, sw, nr, C, N, r);
        tg += now() - b; tpw += b - a;
    }
    double me = 0, mr = 0;
    for (size_t i = 0; i < (size_t)T * N; i++) { double e = fabs(C[i] - R[i]); me = e > me ? e : me; mr += fabs(R[i]); }
    mr /= (double)T * N;
    printf("T=%d K=%d N=%d: max abs err %.3g (mean |ref| %.3g, rel %.2g)  pack_a %.2f ms pack_w %.2f ms gemm %.2f ms = %.0f GMAC/s (gemm only), %.0f incl packs\n",
           T, K, N, me, mr, me / mr, tpa * 1e3, tpw * 1e3, tg * 1e3, (double)T * K * N / tg / 1e9,
           (double)T * K * N / (tg + tpw + tpa) / 1e9);
    if (!(me / mr < 0.01)) { puts("FAIL: relative error above 1%"); return 1; }
    puts("PASS"); return 0;
}
