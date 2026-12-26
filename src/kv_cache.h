#pragma once
#include <stddef.h>
#include <stdint.h>

/* Quantized key/value cache for Qwen4 attention.
 *
 * K and V are stored independently as int8 codes with a per-(head, group)
 * scale (and zero point for asymmetric quantization).  Qwen4 uses
 * head_dim = 256 and n_kv_head = 2; a group of 0 means one group per head.
 *
 * Storage is a fixed n_ctx-position slab.  Without ring mode appends fail once
 * the cache is full.  With ring mode the oldest position is overwritten and
 * logical positions keep increasing; the valid window is always the most
 * recent min(total, n_ctx) positions.  Logical position p lives in physical
 * slot p % n_ctx.
 *
 * This module is standalone: no engine integration yet.
 */

#define KV_CACHE_QWEN4_KV_HEADS 2
#define KV_CACHE_QWEN4_HEAD_DIM 256

typedef enum {
    /* int8 codes in [-127, 127], implicit zero point 0. */
    KV_QUANT_SYMMETRIC = 0,
    /* uint8 codes in [0, 255] with an explicit per-group zero point. */
    KV_QUANT_ASYMMETRIC = 1
} kv_quant_mode;

typedef enum {
    KV_SCALE_F32 = 0,
    KV_SCALE_F16 = 1
} kv_scale_type;

typedef struct {
    int n_ctx;           /* capacity in positions, > 0 */
    int n_kv_head;       /* KV heads per position, Qwen4: 2 */
    int head_dim;        /* elements per KV head, Qwen4: 256 */
    int group;           /* elements per scale group; 0 or <0 => head_dim */
    kv_quant_mode mode;  /* symmetric or asymmetric */
    kv_scale_type scale_type; /* fp32 or fp16 scale/zero-point storage */
    int ring;            /* 0: reject when full, 1: overwrite oldest */
} kv_cache_config;

typedef struct {
    uint64_t appends;      /* successful appends */
    uint64_t reads;        /* read calls (combined or per-tensor) */
    uint64_t read_hits;     /* reads of a valid position */
    uint64_t read_misses;   /* reads of an invalid position */
    uint64_t wraps;        /* ring-mode positions overwritten */
    size_t bytes;          /* quantized K+V storage bytes */
    size_t fp32_bytes;     /* equivalent fp32 K+V storage bytes */
    int len;               /* currently valid positions */
    int capacity;          /* n_ctx */
} kv_cache_stats;

typedef struct kv_cache kv_cache;

/* Qwen4-shaped defaults: n_ctx = 2048, 2 KV heads, head_dim 256, one group per
 * head, symmetric int8 with fp32 scales, no ring.  The caller may override any
 * field, including n_ctx. */
void kv_cache_config_defaults(kv_cache_config *cfg);

/* Allocate a cache.  Returns NULL for an invalid configuration (non-positive
 * dimensions, bad enum values, or a size overflow) or allocation failure. */
kv_cache *kv_cache_create(const kv_cache_config *cfg);

/* Free the cache.  NULL is accepted. */
void kv_cache_free(kv_cache *c);

/* Invalidate every stored position and reset statistics.  Capacity is kept. */
void kv_cache_clear(kv_cache *c);

/* Quantize and store one K/V vector (n_kv_head * head_dim floats each) at the
 * next logical position.  Returns that position, or -1 when the arguments are
 * invalid, the cache is full and not in ring mode, or the position would
 * overflow int. */
int kv_cache_append(kv_cache *c, const float *k, const float *v);

/* Dequantize K and/or V at a logical position into caller buffers of
 * n_kv_head * head_dim floats.  Either output may be NULL (both NULL is
 * invalid).  Returns 0 on success, -1 for an invalid position or argument. */
int kv_cache_read(const kv_cache *c, int pos, float *k_out, float *v_out);
int kv_cache_read_k(const kv_cache *c, int pos, float *k_out);
int kv_cache_read_v(const kv_cache *c, int pos, float *v_out);

/* 1 if pos is inside the valid window, else 0. */
int kv_cache_valid(const kv_cache *c, int pos);

/* Number of valid positions (min(total appends, n_ctx)). */
int kv_cache_len(const kv_cache *c);

/* First valid logical position (0 until a ring cache wraps). */
int kv_cache_first_pos(const kv_cache *c);

/* Total appends ever performed (monotonic, including cleared history? no:
 * clear resets it).  The next position to be written. */
int kv_cache_next_pos(const kv_cache *c);

/* Quantized storage bytes and the fp32 K+V equivalent for the same shape. */
size_t kv_cache_bytes(const kv_cache *c);
size_t kv_cache_fp32_bytes(const kv_cache_config *cfg);

/* Snapshot statistics (zeroed when out is non-NULL and c is NULL). */
void kv_cache_stats_get(const kv_cache *c, kv_cache_stats *out);
