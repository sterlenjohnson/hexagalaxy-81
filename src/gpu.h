#pragma once
#include <stdint.h>

/* Optional Adreno OpenCL backend for Qwen4 attention/SSM matvecs and the
   output head. Headerless: the OpenCL entry points are resolved with
   dlopen/dlsym. */

typedef struct gpu_tensor gpu_tensor;
/* Kept for the existing output-head call sites. */
typedef gpu_tensor gpu_head;

/* 1 if the GPU was requested via the CLI flag or FOLD8_GPU=1. */
int gpu_requested(int cli_flag);

/* Strict policy: no silent CPU fallback. Enabled by --gpu-strict or
   FOLD8_GPU_STRICT=1. CPU is still allowed when the documented speed
   heuristic in qwen4.c says a tiny matvec is faster there (that choice is
   logged). */
void gpu_set_strict(int on);
int gpu_strict(void);

/* 1 if a plain gpu_tensor can be created for this GGUF tensor type. The
   expert-slice API below additionally accepts IQ1_S/IQ1_M. */
int gpu_tensor_supported(uint32_t type);

/* Upload weights [n_in, n_out] once and keep them in a persistent device
   buffer. Returns NULL (after printing a warning) if OpenCL is unavailable
   or the type/shape is unsupported; the caller must then keep using CPU
   unless strict mode is on (then it is a hard error). */
gpu_tensor *gpu_tensor_create(const void *w, uint32_t type,
                             uint64_t n_in, uint64_t n_out);

/* y[n_out] = W * x[n_in] on the GPU. Returns 0 on success, -1 on failure
   (after which the tensor stays permanently on the CPU fallback path, or
   strict mode makes the failure fatal). */
int gpu_tensor_matvec(gpu_tensor *g, const float *x, float *y);

void gpu_tensor_free(gpu_tensor *g);

/* Output-head convenience wrappers (Q4_K). */
gpu_head *gpu_head_create(const void *w, uint64_t n_in, uint64_t n_out);
int gpu_head_matvec(gpu_head *g, const float *x, float *y);
void gpu_head_free(gpu_head *g);

/* Persistent GPU copies of routed-expert slices (MoE gate/up/down). Expert
   tensors are 3D, so the caller passes one expert's 2D slice [n_in, n_out] per
   call; the device copy is cached by host pointer + type + shape and survives
   across tokens. Entries are evicted LRU-first under a byte budget that
   defaults to half the device memory (override: FOLD8_GPU_EXPERT_MB).
   gpu_expert_matvec returns 0 on success, -1 on failure (CPU fallback). */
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
