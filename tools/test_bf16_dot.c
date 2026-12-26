/* test_bf16_dot.c - tolerance check for the P1 BF16 fast path:
 * q4_dot_row_bf16 (NEON bfdot, activations pre-rounded to BF16) vs the
 * scalar q4_dot_row BF16 branch (exact weights, f32 activations).
 * Positive weights/activations (no cancellation) so the relative error is
 * meaningful; expected ~1e-3 (activation rounding), pass threshold 2%.
 * Build: clang -O3 -march=armv8.2-a+fp16+dotprod+i8mm -Isrc -lm \
 *            tools/test_bf16_dot.c -o tools/test_bf16_dot
 */
#include "../src/quant.c"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

static uint32_t rng = 0xbf16cafeu;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return (rng >> 8) & 0xffffffu; }

int main(void) {
    const uint64_t n = 2048;
    uint8_t *w = (uint8_t *)malloc(2 * n);
    uint16_t *xb = (uint16_t *)malloc(2 * n);
    float *x = (float *)malloc(4 * n);
    for (uint64_t i = 0; i < n; i++) {
        uint32_t r = rnd();
        uint16_t bits = (uint16_t)(0x3F00 | (r & 0x7F));   /* positive bf16, ~[0.5,2) */
        w[2 * i] = (uint8_t)(bits & 0xFF);
        w[2 * i + 1] = (uint8_t)(bits >> 8);
        x[i] = (float)((r >> 16) & 0xFFFF) / 65535.0f;     /* [0,1) */
    }
    q4_f32_to_bf16(x, xb, n);
    float a = q4_dot_row(Q4_T_BF16, w, x, n);
    float b = q4_dot_row_bf16(w, xb, n);
    double rel = fabs((double)(a - b) / (double)a);
    printf("scalar=%f  bfdot=%f  rel_err=%.3e\n", a, b, rel);
    printf(rel < 0.02 ? "PASS (<2%%)\n" : "FAIL\n");
    free(w); free(xb); free(x);
    return rel < 0.02 ? 0 : 1;
}
