/* test_deq_exact.c - verify the vectorized dequantizers are BIT-IDENTICAL
 * to the scalar _ref versions on random packed data. Includes quant.c to
 * reach the static functions. Build:
 *   clang -O3 -march=armv8.2-a+fp16+dotprod+i8mm -Isrc -lm \
 *       tools/test_deq_exact.c -o tools/test_deq_exact
 */
#include "../src/quant.c"
#include <stdio.h>

static uint32_t rng = 0xcafebabeu;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return (rng >> 8) & 0xffffffu; }

typedef void (*deq_fn)(const uint8_t *, float *, uint64_t);

/* NaN sign normalization: random fp16 scales can be NaN, and scalar
 * *(±1) compiles to a sign-bit flip while NEON vmul propagates the NaN
 * sign - identical quiet-NaN payloads, different sign bit. Real GGUF
 * scales are finite, so this only affects garbage-input rows; everything
 * else must match bit-for-bit. */
static uint32_t norm32(uint32_t x) {
    if (((x >> 23) & 0xFF) == 0xFF && (x & 0x7FFFFF)) x &= 0x7FFFFFFFu;
    return x;
}

static int check(const char *name, deq_fn fast, deq_fn ref,
                 uint32_t type, uint64_t n, int iters) {
    size_t rb = q4_row_bytes(type, n);
    uint8_t *src = (uint8_t *)malloc(rb);
    float *a = (float *)malloc((size_t)n * 4), *b = (float *)malloc((size_t)n * 4);
    int bad = 0;
    unsigned long long nan_sign = 0, elems = 0;
    for (int it = 0; it < iters && !bad; it++) {
        for (size_t i = 0; i < rb; i++) src[i] = (uint8_t)rnd();
        fast(src, a, n);
        ref(src, b, n);
        for (uint64_t k = 0; k < n; k++) {
            uint32_t x, y;
            memcpy(&x, &a[k], 4); memcpy(&y, &b[k], 4);
            elems++;
            if (x != y) {
                if (norm32(x) == norm32(y)) { nan_sign++; continue; }
                printf("%s MISMATCH row %d elem %llu: fast=%08x ref=%08x\n",
                       name, it, (unsigned long long)k, x, y);
                bad = 1;
                break;
            }
        }
    }
    if (!bad)
        printf("%-14s bit-identical (%d rows x %llu elems, %llu NaN-sign-only diffs)\n",
               name, iters, (unsigned long long)n, nan_sign);
    free(src); free(a); free(b);
    return bad;
}

int main(void) {
    int bad = 0;
    bad |= check("IQ1_S n=2048", deq_iq1_s, deq_iq1_s_ref, Q4_T_IQ1_S, 2048, 300);
    bad |= check("IQ1_S n=512", deq_iq1_s, deq_iq1_s_ref, Q4_T_IQ1_S, 512, 300);
    bad |= check("IQ2_XXS n=2048", deq_iq2_xxs, deq_iq2_xxs_ref, Q4_T_IQ2_XXS, 2048, 300);
    bad |= check("IQ2_XS n=2048", deq_iq2_xs, deq_iq2_xs_ref, Q4_T_IQ2_XS, 2048, 300);
    bad |= check("IQ2_XS n=512", deq_iq2_xs, deq_iq2_xs_ref, Q4_T_IQ2_XS, 512, 300);
    bad |= check("IQ1_M n=2048", deq_iq1_m, deq_iq1_m_ref, Q4_T_IQ1_M, 2048, 300);
    bad |= check("Q8_0 n=2048", deq_q8_0, deq_q8_0_ref, Q4_T_Q8_0, 2048, 300);
    bad |= check("Q4_K n=2048", deq_q4_k, deq_q4_k_ref, Q4_T_Q4_K, 2048, 300);
    bad |= check("Q5_K n=2048", deq_q5_k, deq_q5_k_ref, Q4_T_Q5_K, 2048, 300);
    printf(bad ? "FAIL\n" : "ALL EXACT\n");
    return bad ? 1 : 0;
}
