/* test_iq1m_hl.c - q4_dot_2row_iq1_m_hl (int16 hi/lo SMMLA) against the
 * exact f32 dot of q4_dequant_row, on random IQ1_M rows; the IQ1_S hl
 * kernel's error on the same activations is the reference level.
 * Build: clang -O2 -march=armv8.2-a+fp16+dotprod+i8mm -Isrc \
 *          tools/test_iq1m_hl.c src/quant.c -lm -o tools/test_iq1m_hl */
#include "quant.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint16_t f2h(float f) { __fp16 h = (__fp16)f; uint16_t u; memcpy(&u, &h, 2); return u; }

static double rel_err(uint32_t type, int bsz, const uint8_t *w, int rows, int K,
                      const float *x, const int8_t *xhl, const float *dy, const float *bs,
                      void (*k2)(const uint8_t *, const uint8_t *, const int8_t *,
                                 const float *, const float *, uint64_t, float *)) {
    size_t rb = (size_t)(K / 256) * bsz;
    float *wf = malloc(sizeof(float) * K);
    double worst = 0;
    for (int r = 0; r < rows; r += 2) {
        float o[2];
        k2(w + r * rb, w + (r + 1) * rb, xhl, dy, bs, K, o);
        for (int q = 0; q < 2; q++) {
            q4_dequant_row(type, w + (r + q) * rb, wf, K);
            double ref = 0, mag = 0;
            for (int i = 0; i < K; i++) { ref += (double)wf[i] * x[i]; mag += fabs((double)wf[i] * x[i]); }
            double e = fabs(o[q] - ref) / (mag > 0 ? mag : 1);
            if (e > worst) worst = e;
        }
        /* lone row must equal its paired value */
        float l[2];
        k2(w + r * rb, w + r * rb, xhl, dy, bs, K, l);
        if (l[0] != o[0]) { printf("pairing mismatch row %d: %g vs %g\n", r, l[0], o[0]); worst = 1; }
    }
    free(wf);
    return worst;
}

int main(void) {
    srand(7);
    int K = 2048, rows = 64;
    float *x = malloc(sizeof(float) * K);
    int8_t *xhl = malloc(2 * K);
    float dy[K / 32], bs[K / 32];
    for (int i = 0; i < K; i++) x[i] = ((float)rand() / RAND_MAX - 0.5f) * (i % 97 == 0 ? 40.0f : 2.0f);
    q4_quant_row_q8k_hl(x, xhl, dy, bs, K);
    int nb = K / 256;
    uint8_t *wm = malloc((size_t)rows * nb * 56), *ws = malloc((size_t)rows * nb * 50);
    for (size_t i = 0; i < (size_t)rows * nb * 56; i++) wm[i] = (uint8_t)rand();
    for (size_t i = 0; i < (size_t)rows * nb * 50; i++) ws[i] = (uint8_t)rand();
    for (int r = 0; r < rows; r++) for (int b = 0; b < nb; b++) {
        /* IQ1_S: sane f16 d at offset 0 */
        uint16_t h = f2h(0.01f + 0.02f * (float)rand() / RAND_MAX);
        memcpy(ws + ((size_t)r * nb + b) * 50, &h, 2);
        /* IQ1_M: d lives in the top nibbles of the 4 scale words */
        uint8_t *sc = wm + ((size_t)r * nb + b) * 56 + 48;
        uint16_t d = f2h(0.01f + 0.02f * (float)rand() / RAND_MAX);
        for (int k = 0; k < 4; k++) {
            uint16_t v; memcpy(&v, sc + 2 * k, 2);
            v = (uint16_t)((v & 0x0fff) | (((d >> (4 * k)) & 0xf) << 12));
            memcpy(sc + 2 * k, &v, 2);
        }
    }
    double em = rel_err(Q4_T_IQ1_M, 56, wm, rows, K, x, xhl, dy, bs, q4_dot_2row_iq1_m_hl);
    double es = rel_err(Q4_T_IQ1_S, 50, ws, rows, K, x, xhl, dy, bs, q4_dot_2row_iq1_s_hl);
    printf("max |err|/sum|w*x|: IQ1_M hl %.3e   (IQ1_S hl reference %.3e)\n", em, es);
    int ok = em < 1e-4 && em < 10 * es + 1e-6;
    printf("%s\n", ok ? "PASS" : "FAIL");
    return !ok;
}
