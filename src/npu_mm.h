#pragma once
/* npu_mm - batched dense matmul on the Hexagon v81 CDSP (tools/htp/npu_mm.h, docs/npu-matmul.md).
 * The DSP reads GGUF rows in place, so weights must lie in a dma-buf registered with npu_mm_region. */
#include <stddef.h>
#include <stdint.h>
#include "pool.h"

/* remember a dma-buf holding weights (takes over fd); mapped to the DSP by npu_mm_init */
void npu_mm_region(const void *va, int fd, size_t size);
/* shared memory npu_mm needs in the worker's arena (full = dense + MoE, dense = dense only) */
size_t npu_mm_arena(void);
size_t npu_mm_arena_dense(void);
/* after npu_gdn_init: map the regions; 0 = ok */
int npu_mm_init(void);
/* standalone dense init for models whose weights are staged from file (Dory, Gemma, Inkling); 0 = ok */
int npu_mm_init_staged(void);

/* C [T][M] = A [T][K] * W [M][K]^T, W in GGUF layout, rows of A picked by idx if given.
 * 1 = done, 0 = not possible here (C undefined): use the CPU */
int npu_mm_ready(void);       /* initialised, and the DSP still answers */
int npu_mm_run(pool_t *pool, uint32_t type, const void *w, int K, int M,
               const float *A, const int *idx, int T, float *C);
/* Staged dense matmul from raw GGUF file fd/offset; supports arbitrary K % 256 == 0 (K-tiled)
 * and M >= 1 (M-striped), with custom input/output row strides lda/ldc. 1 = done, 0 = CPU fallback */
int npu_mm_run_fd(pool_t *pool, uint32_t type, int fd, long long file_off, int K, int M,
                  const float *A, int lda, int T, float *C, int ldc);
/* Same, when raw GGUF weight rows are already in host RAM (e.g. flash-streamed buffers) */
int npu_mm_run_mem(pool_t *pool, uint32_t type, const uint8_t *raw_w, int K, int M,
                   const float *A, int lda, int T, float *C, int ldc);
/* Batched staged dense matmuls: shares the dma-buf weight cache, overlaps
 * staging of the next matrix/tile with DSP compute, and reuses converted FP16
 * activations across consecutive tasks sharing (A, lda, K, T) (e.g. Q/K/V, Gate/Up).
 * Returns 1 if all items completed on NPU, 0 on failure. */
typedef struct {
    uint32_t type;
    int fd;
    long long file_off;
    const uint8_t *raw_w;
    int K, M, T, lda, ldc;
    const float *A;
    float *C;
} npu_mm_batch_item;
int npu_mm_run_batch(pool_t *pool, const npu_mm_batch_item *items, int n_items);

/* Pre-stage the first tile of the next dense matrix into scratch slot 0 while
 * another accelerator (e.g. Adreno GPU FlashAttention-2) is executing. */
void npu_mm_prestage(pool_t *pool, uint32_t type, int fd, long long file_off,
                     const uint8_t *raw_w, int K, int M);

/* Experts of one layer: down [pos + i][2048] = down(SiLU(gate(x)) * up(x)) for x = row tok[pos + i], i < g.
 * *staged = 0 on the layer's first call: x [T][2048] is converted once. 1 = done, 0 = use the CPU */
typedef struct { const uint8_t *gw, *uw, *dw; int pos, g; } npu_moe_ex;
int npu_moe_run(pool_t *pool, uint32_t gt, uint32_t ut, uint32_t dt, const float *x, int T, int *staged,
                const npu_moe_ex *ex, int n, const int *tok, float *down);

/* One hyper-connection step (norm is prep's work): mixed [T][2048], inject [T][4]. down is Q8_0 8192 x 260, up is
 * Q4_K, Q5_K or Q8_0 256 x 8192, both in registered memory. prep writes the 8192 inputs of token t; it runs on the
 * pool, once per token. 1 = done, 0 = prep has run for every token but the CPU must do the rest, -1 = not started */
int npu_hc_run(pool_t *pool, const void *down, uint32_t up_type, const void *up, int T,
               void (*prep)(void *ctx, int t, float *x), void *ctx, float *mixed, float *inject);
