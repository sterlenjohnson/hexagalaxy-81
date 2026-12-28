#pragma once
#include "pool.h"
#include <stddef.h>
#include <stdint.h>

/* Q8_0: 34-byte blocks = fp16 scale + 32 int8 values */
#define QK8_0 32
#define Q8_0_BLOCK_BYTES 34

void quantize_row_q8_0(const float *x, int k, int8_t *q, float *scale);
void q8_0_gemm(const void *W, int n, int k, const float *A, int T, float *C, pool_t *pool);
void q8_0_dequant_row(const void *W, int row, int k, float *out);
/* T=1 Q8_0 matvec with int16 hi/lo activations via SMMLA (row-split
 * independent, 1/128 the int8 activation error of q8_0_gemm's T=1 path). */
void q8_0_matvec_hl(const void *W, int n, int k, const float *x, float *y, pool_t *pool);
/* Row range of the same hi/lo SMMLA kernel for batched dense dispatches:
 * xhl/dy must come from the q8k hl quantization (identical layout/values). */
void q8_0_dot_range_hl(const void *W, uint64_t rb, int nb, int r0, int r1,
                       const int8_t *xhl, const float *dy, float *y);
/* T-token Q8_0 hi/lo SMMLA matmul (C[t][n]); per token bit-identical to
 * q8_0_matvec_hl. A row for token t is idx ? idx[t] : t. */
void q8_0_matmul_hl(const void *W, int n, int k, const float *A, const int *idx,
                    int T, float *C, pool_t *pool);
/* Int8 2-token SMMLA Q8_0 matmul & row-range helper (matches q4_quant_2tok_i8 layout). */
void q8_0_dot_range_i8x2(const void *W, uint64_t rb, int nb, int r0, int r1,
                         const int8_t *xi, const float *dy, size_t ds, int T,
                         float *C, int ldc);
void q8_0_matmul_i8x2(const void *W, int n, int k, const float *A, const int *idx,
                      int T, float *C, pool_t *pool);
