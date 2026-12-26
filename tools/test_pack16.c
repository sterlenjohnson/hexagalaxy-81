/* Exactness test: q4_pack16_f16 vs sme_pack_w(q4_dequant_row) - every
 * packed value times its row scale must match exactly. */
#include "quant.h"
#include "sme.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <arm_neon.h>

static uint16_t f2h(float f) { __fp16 h = (__fp16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
static float h2f(uint16_t u) { __fp16 h; memcpy(&h, &u, 2); return (float)h; }

int main(void) {
    srand(1234);
    int fails = 0, checks = 0;
    uint32_t types[2] = { Q4_T_IQ1_S, Q4_T_IQ2_XXS };
    int bszs[2] = { 50, 66 };
    int Ks[2] = { 2048, 512 };
    for (int ti = 0; ti < 2; ti++) for (int ki = 0; ki < 2; ki++) for (int trial = 0; trial < 20; trial++) {
        int K = Ks[ki], nb = K / 256, bsz = bszs[ti];
        size_t rb = (size_t)nb * bsz;
        int nrows = trial % 3 == 0 ? 16 : 1 + rand() % 16;
        uint8_t *w = malloc(rb * 16);
        for (size_t i = 0; i < rb * 16; i++) w[i] = (uint8_t)rand();
        for (int r = 0; r < 16; r++) for (int b = 0; b < nb; b++) {
            float d = ldexpf((float)(rand() % 1000 + 1) / 1000.0f, -(rand() % 12)) * (rand() & 1 ? -1 : 1);
            if (trial == 7 && b == 0) d = 0;
            uint16_t h = f2h(d);
            memcpy(w + (size_t)r * rb + (size_t)b * bsz, &h, 2);
        }
        float *wf = calloc((size_t)32 * K, sizeof(float));
        for (int r = 0; r < nrows; r++) q4_dequant_row(types[ti], w + (size_t)r * rb, wf + (size_t)r * K, K);
        uint16_t *ref = calloc((size_t)32 * K, 2), *got = calloc((size_t)16 * K, 2);
        float swr[32], swg[16];
        sme_pack_w(wf, nrows, K, ref, swr);
        if (!q4_pack16_f16(types[ti], w, rb, nrows, K, (uint32_t *)got, swg)) { printf("unsupported\n"); return 1; }
        for (int kp = 0; kp < K / 2; kp++) for (int r = 0; r < 16; r++) for (int j = 0; j < 2; j++) {
            size_t o = ((size_t)kp * 16 + r) * 2 + j;
            double a = (double)h2f(ref[o]) * (r < nrows ? swr[r] : 0);
            double b = (double)h2f(got[o]) * (r < nrows ? swg[r] : 0);
            checks++;
            if (a != b) { if (fails < 5) printf("mismatch t%d K%d r%d kp%d: %g vs %g\n", ti, K, r, kp, a, b); fails++; }
        }
        free(w); free(wf); free(ref); free(got);
    }
    printf("%d checks, %d mismatches\n", checks, fails);
    return fails != 0;
}
