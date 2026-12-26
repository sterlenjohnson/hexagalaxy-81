#pragma once
/* GPU routed experts for Qwen4 (FOLD8_GPU_EXPERTS=1, 2026-12-22).
 *
 * The expert cache arena is built from OpenCL CL_MEM_ALLOC_HOST_PTR buffers
 * kept mapped (zero copy: O_DIRECT reads and CPU writes land in memory the
 * GPU reads directly). A batched MoE layer hands its cache-hit experts to
 * gx_moe_submit(), which enqueues one gate+up(+silu) and one down dispatch
 * and returns at once; the CPU computes the cold experts and the shared
 * expert meanwhile, then gx_moe_wait() delivers the down rows. */
#include <stddef.h>
#include <stdint.h>

typedef struct {
    const void *gw, *uw, *dw;   /* weight slices: must lie in the gx arena */
    int pos, g;                 /* slot range [pos, pos+g) of this expert */
} gx_expert;

int gx_requested(void);                 /* FOLD8_GPU_EXPERTS=1 */
int gx_init(void);                      /* 0 = ready; sets the cache arena provider */
int gx_ready(void);
int gx_types_ok(uint32_t gt, uint32_t ut, uint32_t dt);
int gx_in_arena(const void *p);
/* x: T rows of n_embd floats; tok[slot] = token row of each slot (nslots).
 * Returns 0 if enqueued (then gx_moe_wait must follow), else -1. */
int gx_moe_submit(uint32_t gt, uint32_t ut, uint32_t dt, int n_embd, int n_ff,
                  const gx_expert *ex, int n, const float *x, int T,
                  const int *tok, int nslots);
/* waits; writes down[slot * n_embd ..] for every submitted expert slot */
int gx_moe_wait(float *down);
void gx_report(void);
