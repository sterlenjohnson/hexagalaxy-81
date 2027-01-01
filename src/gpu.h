#pragma once
#include <stddef.h>
#include <stdint.h>

/* Adreno OpenCL 3.0 compute backend (headerless dlopen/dlsym).
 * Supports:
 *   - Self-bootstrapping ICD environment (gpu_prepare_env)
 *   - Context perf hint (CL_CONTEXT_PERF_HINT_QCOM: high/normal/low)
 *   - Zero-copy I/O-coherent /dev/dma_heap/system staging buffers
 *   - Subgroup-accelerated GEMV & batched GEMM (Q4_0, Q4_K, Q5_K, Q6_K, Q8_0, F32, BF16, IQ1_S/M)
 *   - Online FlashAttention prefill (causal & sliding-window GQA, f16 KV) */

typedef struct gpu_tensor gpu_tensor;
typedef gpu_tensor gpu_head;

enum {
    GPU_MODE_OFF     = 0,
    GPU_MODE_ALL     = 1,
    GPU_MODE_ATTN    = 2,
    GPU_MODE_PREFILL = 3,
    GPU_MODE_DECODE  = 4,
    GPU_MODE_HEAD    = 5
};

/* 1 if the GPU was requested via the CLI flag or FOLD8_GPU=1. */
int gpu_requested(int cli_flag);

/* Active GPU offload mode (from --gpu-mode / FOLD8_GPU_MODE; default ALL when requested). */
int gpu_mode(void);
void gpu_set_mode(int mode);
int gpu_parse_mode(const char *s);

/* Auto-locate tools/gpu/out/icd (or FOLD8_OCL_DIR / ~/.cache/fold8-cl) and
 * re-exec once with OCL_ICD_VENDORS + LD_LIBRARY_PATH exported so --gpu works
 * out of the box with no manual environment wrapper. */
void gpu_prepare_env(int argc, char **argv);

/* Strict policy: no silent CPU fallback. Enabled by --gpu-strict or
 * FOLD8_GPU_STRICT=1. */
void gpu_set_strict(int on);
int gpu_strict(void);

/* 1 if the Adreno OpenCL device initialized cleanly. */
int gpu_init(void);
int gpu_ready(void);

/* 1 if a plain gpu_tensor can be created for this GGUF tensor type. */
int gpu_tensor_supported(uint32_t type);

/* Upload weights [n_in, n_out] once into a persistent device buffer. */
gpu_tensor *gpu_tensor_create(const void *w, uint32_t type,
                              uint64_t n_in, uint64_t n_out);

/* y[n_out] = W * x[n_in] on the GPU. Returns 0 on success, -1 on failure. */
int gpu_tensor_matvec(gpu_tensor *g, const float *x, float *y);
void gpu_tensor_free(gpu_tensor *g);

/* Output-head convenience wrappers (Q4_K). */
gpu_head *gpu_head_create(const void *w, uint64_t n_in, uint64_t n_out);
int gpu_head_matvec(gpu_head *g, const float *x, float *y);
void gpu_head_free(gpu_head *g);

/* Persistent GPU copies of routed-expert slices (Qwen4 MoE). */
typedef struct {
    uint64_t bytes;      /* resident device weight bytes */
    uint64_t budget;     /* configured byte budget */
    uint64_t hits, misses, evictions, uploads;
    size_t entries;      /* resident expert slices */
} gpu_expert_stats;

int gpu_expert_matvec(const void *w, uint32_t type, uint64_t n_in, uint64_t n_out,
                      const float *x, float *y);
void gpu_expert_set_budget(uint64_t bytes);
void gpu_expert_flush(void);
void gpu_expert_stats_get(gpu_expert_stats *out);

/* ---- Batched dense matmul on GPU (Q4_0, Q4_K, Q5_K, Q6_K, Q8_0) ---- */
typedef struct {
    uint32_t type;
    int fd;
    long long file_off;
    const uint8_t *raw_w;
    int K, M, T, lda, ldc;
    const float *A;
    float *C;
} gpu_mm_item;

/* Run one or more dense matmuls (T >= 1) in a single batched GPU submission
 * using zero-copy I/O-coherent dma_heap buffers. Returns 1 if all completed,
 * 0 on unsupported/failure (caller falls back to CPU). */
int gpu_mm_run_batch(const gpu_mm_item *items, int n_items);

/* ---- Causal / sliding-window FlashAttention prefill on GPU ----
 * Q: [T][H][D] float, K/V: [KV][cap][D] uint16_t (fp16), O: [T][H][D] float.
 * lo[t] = first KV position (0 for full causal, max(0, pos[t]-win+1) for SWA),
 * cnt[t] = number of KV positions attended by token t (ring-indexed mod cap).
 * scale: dot-product scale (1/sqrt(D) for Dory, 1.0 for pre-scaled Gemma).
 * Returns 1 on success, 0 on unsupported/failure (caller falls back to CPU). */
int gpu_attn_prefill(const float *Q, const uint16_t *K, const uint16_t *V,
                     float *O, int T, int H, int KV, int D, int cap,
                     const int *lo, const int *cnt, float scale);

/* ---- Dory 2.0 Gated DeltaProduct (M=3, sv=32, sk=64) recurrence on GPU ----
 * State W[hv][32][64] stays 100% in GPU registers across all T tokens!
 * KQ: [T][hk][4][64] float (k0,k1,k2,q), V: [T][hv][3][32] float (v0,v1,v2),
 * GB: [T][hv][4] float (g,b0,b1,b2), S: [hv][32][64] float (in-place updated),
 * O:  [T][hv][32] float. Returns 1 on success, 0 on fallback. */
int gpu_dory_gdp(float *S, const float *KQ, const float *V, const float *GB,
                 const float *GR, float *O, int T, int hv, int hk, float scale);

/* Async GPU FlashAttention-2 (start enqueues + flushes; wait finishes & reads O).
 * Lets CPU pre-stage next NPU weights while Adreno 840 executes FlashAttention! */
int gpu_attn_prefill_start(const float *Q, const uint16_t *K, const uint16_t *V,
                           int T, int H, int KV, int D, int cap,
                           const int *lo, const int *cnt, float scale);
int gpu_attn_prefill_wait(float *O, int T, int H, int D);

void gpu_stats_print(void);
