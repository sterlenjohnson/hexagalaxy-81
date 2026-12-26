#pragma once
/* npu_mb - persistent Hexagon NPU worker driven through a shared-memory
 * mailbox (tools/htp/f8npu_skel.c). One FastRPC invoke serves every job;
 * a job round trip costs ~1 us instead of ~0.4 ms per FastRPC call.
 * Current job type: Q4_K matmul over a repacked copy of selected rows,
 * 1..4 tokens, hi/lo (int16-equivalent) activations. */
#include <stddef.h>
#include <stdint.h>

typedef struct npu_q4k npu_q4k;   /* a registered Q4_K row range */

/* start the worker with an arena of `bytes` (weights + I/O); 0 on success */
int npu_mb_init(size_t bytes);
int npu_mb_ready(void);
void npu_mb_shutdown(void);
size_t npu_mb_used(void);

/* copy rows [r0, r1) of a Q4_K tensor (row bytes = n_in/256*144) into the
 * arena in the NPU layout; NULL if out of arena or unsupported */
npu_q4k *npu_q4k_register(const void *w, uint64_t n_in, uint64_t r0, uint64_t r1);
uint64_t npu_q4k_r0(const npu_q4k *h);
uint64_t npu_q4k_r1(const npu_q4k *h);

/* start C[t*ldc + r] for r in [r0, r1) for T tokens of A (row stride n_in);
 * idx (may be NULL) picks A rows. Returns 0 if posted. Exactly one job may
 * be in flight. */
int npu_q4k_submit(npu_q4k *h, const float *A, const int *idx, int T, float *C, size_t ldc);
/* wait for the posted job and scatter its output into C; returns 0 on success */
int npu_q4k_wait(void);
/* last job's DSP time in microseconds */
double npu_mb_last_us(void);
