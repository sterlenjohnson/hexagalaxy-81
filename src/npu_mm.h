#pragma once
/* npu_mm - batched dense matmul on the Hexagon v81 CDSP (tools/htp/npu_mm.h, docs/npu-matmul.md).
 * The DSP reads GGUF rows in place, so weights must lie in a dma-buf registered with npu_mm_region. */
#include <stddef.h>
#include <stdint.h>
#include "pool.h"

/* remember a dma-buf holding weights (takes over fd); mapped to the DSP by npu_mm_init */
void npu_mm_region(const void *va, int fd, size_t size);
/* shared memory npu_mm needs in the worker's arena */
size_t npu_mm_arena(void);
/* after npu_gdn_init: map the regions; 0 = ok */
int npu_mm_init(void);

/* C [T][M] = A [T][K] * W [M][K]^T, W in GGUF layout, rows of A picked by idx if given.
 * 1 = done, 0 = not possible here (C undefined): use the CPU */
int npu_mm_run(pool_t *pool, uint32_t type, const void *w, int K, int M,
               const float *A, const int *idx, int T, float *C);
