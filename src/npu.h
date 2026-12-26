#pragma once
#include <stdint.h>
#include <stddef.h>

/* Optional Hexagon NPU backend.
 *
 * The NPU is never used unless requested (--npu or FOLD8_NPU=1); the CPU is
 * the default.  The backend talks to the app-private libfold8_skel.so through
 * the vendor FastRPC user PD (no QNN, no llama.cpp).  Every op falls back to
 * the CPU on any failure, so enabling the NPU can never make a run fail.
 */

/* flag (from --npu) OR FOLD8_NPU=1 */
int npu_requested(int flag);

/* Export the FastRPC library env (re-executing once if bionic was started
 * without it).  Call after option parsing when the NPU is requested. */
void npu_prepare_env(int argc, char **argv);

/* Open the FastRPC session once.  Returns 0 when the NPU is usable, -1 when it
 * is not (a clear reason is printed to stderr).  Safe to call repeatedly. */
int npu_init(void);

int npu_available(void);

/* Close the persistent handle (also runs at exit). */
void npu_shutdown(void);

/* Run as many rows of an IQ1_S matvec as the NPU is willing to take:
 *   y[0 .. *returned-1] = dot(W[row], x), W row bytes = 50 * (n_in / 256).
 * Returns the number of rows completed (0 .. n_out).  The caller must compute
 * the remaining rows on the CPU.  Never fails: returns 0 when the NPU is
 * unavailable, out of budget, or an invoke fails. */
uint64_t npu_matvec_iq1_s(const void *w, uint64_t n_in, uint64_t n_out,
                         const float *x, float *y);

/* Batched IQ1_S matvec: ONE FastRPC invoke (skel method 7) computes
 *   y[0 .. *returned-1] = dot(W[row], x), W row bytes = 50 * (n_in / 256).
 * Amortizes the ~0.1 ms dispatch cost that makes the per-row path unusable for
 * large n_out.  Returns the number of rows completed (0 .. n_out); 0 on failure
 * (caller redoes the whole op on the CPU).  Same budget / fallback /
 * consecutive-fail semantics as npu_matvec_iq1_s(), which is kept as fallback. */
uint64_t npu_matvec_iq1_s_batch(const void *w, uint64_t n_in, uint64_t n_out,
                                const float *x, float *y);

/* Fused IQ1_S expert triple (skel method 8): ONE FastRPC invoke computes the
 * whole expert FFN for one expert:
 *   hidden[r] = silu(dot(W1_row_r, x)) * dot(W2_row_r, x)
 *   y[i]      = dot(W3_row_i, hidden)
 * Shapes: W1/W2 (gate/up) = nff rows x 50*(n/256) bytes; W3 (down) = n rows x
 * 50*(nff/256) bytes; n and nff must both be multiples of 256.  Returns n when
 * y[0..n-1] hold the result, 0 on failure (caller redoes the expert on the
 * CPU).  Same budget / fallback / consecutive-fail semantics as above; one
 * invoke replaces three dispatches plus the host-side silu loop. */
uint64_t npu_expert_fused_iq1_s(const void *gate_w, const void *up_w,
                                const void *down_w, const float *x,
                                uint64_t n, uint64_t nff, float *y);

/* Print the offload/fallback/timing summary (registered with atexit). */
void npu_stats_print(void);

/* ---- rpcmem (NPU-visible pinned DMA memory) for the Tier-1 expert cache ----
 * Independent of NPU compute: this never enables offload and never opens a
 * FastRPC skel session - it only dlopens libcdsprpc.so from the private dir
 * and resolves rpcmem_alloc/rpcmem_free (the same symbols tools/htp/
 * npu_int_bench.c proves work on this device). The caller must have run
 * npu_prepare_env() first (main does when FOLD8_EC_T1_MB > 0). */
int npu_rpcmem_init(void);                 /* 0 usable, -1 disabled (reason printed once) */
int npu_rpcmem_ok(void);
void *npu_rpcmem_alloc(size_t bytes);      /* NULL on failure; <= 2 GiB per call */
void npu_rpcmem_free(void *p);
