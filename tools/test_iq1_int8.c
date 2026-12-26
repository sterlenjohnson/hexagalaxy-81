/* test_iq1_int8.c - tolerance gate for the P5 int8 SDOT IQ1_S path:
 * q4_dot_row_iq1_s_int8 (int8 activations, exact-f32 delta correction) vs
 * the f32 reference q4_dot_row(Q4_T_IQ1_S). Signed random activations
 * (expert inputs are signed), so the meaningful metric is error relative to
 * the L1 norm of the products, not to the (possibly cancelling) dot.
 * Build: clang -O3 -march=armv8.2-a+fp16+dotprod+i8mm -Isrc -lm \
 *            tools/test_iq1_int8.c -o tools/test_iq1_int8
 */
#include "../src/quant.c"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

static uint32_t rng = 0xbeeff00du;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return (rng >> 8) & 0xffffffu; }

int main(void) {
    const uint64_t n = 2048;
    size_t rb = q4_row_bytes(Q4_T_IQ1_S, n);
    uint8_t *w = (uint8_t *)malloc(rb);
    float *x = (float *)malloc(4 * n);
    int8_t *xq = (int8_t *)malloc(n);
    float *sx = (float *)malloc((n / 32) * sizeof(float));
    float *bs = (float *)malloc((n / 32) * sizeof(float));
    double worst_l1 = 0, worst_abs = 0;
    const int iters = 50;
    for (int it = 0; it < iters; it++) {
        for (size_t i = 0; i < rb; i++) w[i] = (uint8_t)rnd();
        for (uint64_t i = 0; i < n; i++)
            x[i] = ((float)((rnd() >> 8) & 0xffff) / 32767.5f - 1.0f); /* signed */
        q4_quant_row_i8(x, xq, sx, n);
        q4_block_sums_f32(x, bs, n);
        float a = q4_dot_row(Q4_T_IQ1_S, w, x, n);       /* f32 reference */
        float b = q4_dot_row_iq1_s_int8(w, xq, sx, bs, n); /* int8 SDOT */
        double l1 = 0;
        {
            float *y = (float *)malloc(4 * n);
            q4_dequant_row(Q4_T_IQ1_S, w, y, n);
            for (uint64_t i = 0; i < n; i++) l1 += fabs((double)y[i] * x[i]);
            free(y);
        }
        double abs_err = fabs((double)(a - b));
        double rel_l1 = l1 > 0 ? abs_err / l1 : abs_err;
        if (rel_l1 > worst_l1) worst_l1 = rel_l1;
        if (abs_err > worst_abs) worst_abs = abs_err;
    }
    printf("iters=%d n=%llu  worst abs err=%.3e  worst err/L1(products)=%.3e\n",
           iters, (unsigned long long)n, worst_abs, worst_l1);
    printf(worst_l1 < 0.005 ? "PASS (<0.5%% of product L1)\n" : "FAIL\n");
    free(w); free(x); free(xq); free(sx); free(bs);
    return worst_l1 < 0.005 ? 0 : 1;
}
