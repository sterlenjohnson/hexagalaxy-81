#include "kv_cache.h"

#include <float.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

/* Storage for one of K or V.  Codes are laid out [pos][head][dim]; scales and
 * zero points are [pos][head][group]. */
typedef struct {
    uint8_t *codes;
    uint8_t *scales;
    uint8_t *zeros; /* asymmetric only */
} kv_tensor;

struct kv_cache {
    kv_cache_config cfg; /* group normalized to 1..head_dim */
    int n_groups;
    size_t scale_bytes;
    size_t vec_elems; /* n_kv_head * head_dim */
    kv_tensor k, v;

    int total; /* logical positions appended since clear */
    int len;   /* valid positions, min(total, n_ctx) */

    size_t bytes;
    size_t fp32_bytes;

    uint64_t appends, reads, hits, misses, wraps;
};

/* ------------------------------------------------------------------ */
/* Overflow-checked size arithmetic                                    */
/* ------------------------------------------------------------------ */

static int mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0 && b > SIZE_MAX / a) return -1;
    *out = a * b;
    return 0;
}

static int add_size(size_t a, size_t b, size_t *out) {
    if (b > SIZE_MAX - a) return -1;
    *out = a + b;
    return 0;
}

/* ------------------------------------------------------------------ */
/* fp16 <-> fp32 (no libm dependency)                                   */
/* ------------------------------------------------------------------ */

static uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, sizeof x);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xffu) - 127;
    uint32_t mant = x & 0x7fffffu;

    if (((x >> 23) & 0xffu) == 0xffu) /* inf / NaN */
        return (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0));

    if (exp > 15) return (uint16_t)(sign | 0x7c00u); /* overflow -> inf */

    if (exp >= -14) { /* normal half */
        int32_t he = exp + 15;
        uint32_t m = mant >> 13;
        uint32_t rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
            m++;
            if (m == 0x400u) {
                m = 0;
                he++;
            }
        }
        if (he >= 31) return (uint16_t)(sign | 0x7c00u);
        return (uint16_t)(sign | ((uint32_t)he << 10) | m);
    }

    if (exp < -25) return (uint16_t)sign; /* rounds to zero */

    /* subnormal half: m = round((1.mant) * 2^(exp + 24)) */
    uint32_t shift = (uint32_t)(-exp - 1);
    uint32_t s = 0x800000u | mant;
    uint32_t m = s >> shift;
    uint32_t rem = s & ((1u << shift) - 1u);
    uint32_t halfway = 1u << (shift - 1);
    if (rem > halfway || (rem == halfway && (m & 1u))) m++;
    return (uint16_t)(sign | m);
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else { /* subnormal half -> normalized float */
            int shift = 0;
            while (!(mant & 0x400u)) {
                mant <<= 1;
                shift++;
            }
            uint32_t fexp = (uint32_t)(113 - shift); /* (1-shift)+127-15 */
            x = sign | (fexp << 23) | ((mant & 0x3ffu) << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7f800000u | (mant << 13);
    } else {
        x = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &x, sizeof f);
    return f;
}

/* ------------------------------------------------------------------ */
/* Scale / zero-point accessors                                        */
/* ------------------------------------------------------------------ */

static void scale_store(const kv_cache *c, uint8_t *base, size_t idx, float s) {
    if (c->cfg.scale_type == KV_SCALE_F16) {
        uint16_t h = f32_to_f16(s);
        memcpy(base + idx * 2, &h, 2);
    } else {
        memcpy(base + idx * 4, &s, 4);
    }
}

static float scale_load(const kv_cache *c, const uint8_t *base, size_t idx) {
    if (c->cfg.scale_type == KV_SCALE_F16) {
        uint16_t h;
        memcpy(&h, base + idx * 2, 2);
        return f16_to_f32(h);
    }
    float s;
    memcpy(&s, base + idx * 4, 4);
    return s;
}

static int float_finite(float x) {
    return x == x && x <= FLT_MAX && x >= -FLT_MAX;
}

/* Non-finite inputs do not contribute useful range information. */
static float finite_or_zero(float x) {
    return float_finite(x) ? x : 0.0f;
}

/* Quantize with the scale value that will actually be stored (fp16 rounding
 * included) so the encoder and decoder agree exactly.  A scale that overflows
 * fp16 is clamped to the largest half instead of becoming inf (which would
 * make dequantization produce NaN). */
static float effective_scale(const kv_cache *c, float s) {
    if (!float_finite(s) || s <= 0.0f) return 0.0f;
    if (c->cfg.scale_type == KV_SCALE_F16) {
        if (s > 65504.0f) return 65504.0f; /* fp16 max finite */
        float e = f16_to_f32(f32_to_f16(s));
        if (!float_finite(e) || e <= 0.0f) return 0.0f;
        if (e > 65504.0f) e = 65504.0f;
        return e;
    }
    return s;
}

static int round_i(float x) {
    if (x != x) return 0; /* NaN: use the zero code */
    float r = x >= 0.0f ? x + 0.5f : x - 0.5f;
    if (r != r) return 0;
    /* Adding 0.5 can round a finite float up to the first out-of-range
     * integer, so validate the rounded value immediately before the cast. */
    if ((double)r >= (double)INT_MAX) return INT_MAX;
    if ((double)r <= (double)INT_MIN) return INT_MIN;
    return (int)r;
}

static int clamp_i(int x, int lo, int hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

/* ------------------------------------------------------------------ */
/* Quantize / dequantize one head-group                                  */
/* ------------------------------------------------------------------ */

static void quantize_group(const kv_cache *c, const float *x, int n,
                           uint8_t *codes, uint8_t *scale_base,
                           uint8_t *zero_base, size_t scale_idx) {
    if (c->cfg.mode == KV_QUANT_SYMMETRIC) {
        float amax = 0.0f;
        for (int i = 0; i < n; i++) {
            float v = finite_or_zero(x[i]);
            float a = v < 0.0f ? -v : v;
            if (a > amax) amax = a;
        }
        float s = effective_scale(c, amax > 0.0f ? amax / 127.0f : 0.0f);
        scale_store(c, scale_base, scale_idx, s);
        if (s > 0.0f) {
            for (int i = 0; i < n; i++) {
                float v = finite_or_zero(x[i]);
                int q = clamp_i(round_i(v / s), -127, 127);
                codes[i] = (uint8_t)(int8_t)q;
            }
        } else {
            memset(codes, 0, (size_t)n);
        }
    } else {
        float first = finite_or_zero(x[0]);
        float mn = first, mx = first;
        for (int i = 1; i < n; i++) {
            float v = finite_or_zero(x[i]);
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        float s = 0.0f;
        int zp = 0;
        int clamped_scale = 0;
        if (mx == mn) {
            /* Constant group: encode exactly at one endpoint. */
            if (mn > 0.0f) {
                s = mn / 255.0f;
                zp = 0;
            } else if (mn < 0.0f) {
                s = -mn / 255.0f;
                zp = 255;
            }
        } else {
            /* Subtract in double: mx-mn can overflow float even though the
             * resulting scale is representable (e.g. FLT_MAX to -FLT_MAX). */
            double range = (double)mx - (double)mn;
            s = (float)(range / 255.0);
            /* A subnormal range can underflow its scale to zero.  Do not
             * form a zero point from an invalid scale. */
            if (float_finite(s) && s > 0.0f) {
                double z = -(double)mn / (double)s;
                if (z <= 0.0) { /* all non-negative: anchor zero point at 0 */
                    s = mx / 255.0f;
                    zp = 0;
                } else if (z >= 255.0) { /* all non-positive: anchor at 255 */
                    s = -mn / 255.0f;
                    zp = 255;
                } else {
                    zp = clamp_i(round_i((float)z), 0, 255);
                    /* Zero-point rounding must not push an endpoint out of range. */
                    float need = 0.0f;
                    if (mx > 0.0f && zp < 255) {
                        float t = mx / (float)(255 - zp);
                        if (t > need) need = t;
                    }
                    if (mn < 0.0f && zp > 0) {
                        float t = -mn / (float)zp;
                        if (t > need) need = t;
                    }
                    if (need > s) s = need;
                }
            } else {
                s = 0.0f;
                zp = 0;
            }
        }
        if (c->cfg.scale_type == KV_SCALE_F16 && s > 65504.0f)
            clamped_scale = 1;
        s = effective_scale(c, s);
        if (!(s > 0.0f)) {
            s = 0.0f;
            zp = 0;
        } else if (mx != mn) {
            /* Use double here as well: a small stored scale can make the
             * float quotient overflow even though the zero point is just a
             * clamped integer. */
            double z = -(double)mn / (double)s;
            if (z <= 0.0) zp = 0;
            else if (z >= 255.0) zp = 255;
            else zp = clamp_i(round_i((float)z), 0, 255);
            /* If FP16 clamping makes the zero point coincide with an
             * endpoint, a mixed-sign group loses one sign entirely.  Keep
             * one code on each side; saturation is preferable to silently
             * turning an endpoint into zero. */
            if (clamped_scale && mn < 0.0f && mx > 0.0f) {
                if (zp == 0) zp = 1;
                else if (zp == 255) zp = 254;
            }
        }
        scale_store(c, scale_base, scale_idx, s);
        zero_base[scale_idx] = (uint8_t)zp;
        if (s > 0.0f) {
            for (int i = 0; i < n; i++) {
                float v = finite_or_zero(x[i]);
                /* Clamp before adding zp so even saturated round_i results
                 * cannot overflow the integer addition. */
                int q = clamp_i(round_i(v / s), -zp, 255 - zp);
                codes[i] = (uint8_t)(q + zp);
            }
        } else {
            memset(codes, zp, (size_t)n);
        }
    }
}

/* Endpoint multiplication can overflow even with a finite scale. */
static float dequant_finite(float x) {
    if (x != x) return 0.0f;
    if (x > FLT_MAX) return FLT_MAX;
    if (x < -FLT_MAX) return -FLT_MAX;
    return x;
}

static void dequantize_group(const kv_cache *c, const uint8_t *codes,
                             const uint8_t *scale_base, const uint8_t *zero_base,
                             size_t scale_idx, float *out, int n) {
    float s = scale_load(c, scale_base, scale_idx);
    if (c->cfg.mode == KV_QUANT_SYMMETRIC) {
        for (int i = 0; i < n; i++)
            out[i] = dequant_finite((float)(int8_t)codes[i] * s);
    } else {
        int zp = zero_base ? (int)zero_base[scale_idx] : 0;
        for (int i = 0; i < n; i++)
            out[i] = dequant_finite(((float)codes[i] - (float)zp) * s);
    }
}

/* ------------------------------------------------------------------ */
/* Per-position tensor encode / decode                                   */
/* ------------------------------------------------------------------ */

static void quantize_tensor(const kv_cache *c, kv_tensor *t, int slot,
                            const float *x) {
    size_t code_base = (size_t)slot * c->vec_elems;
    size_t grp_base =
        (size_t)slot * (size_t)c->cfg.n_kv_head * (size_t)c->n_groups;
    for (int h = 0; h < c->cfg.n_kv_head; h++) {
        const float *xh = x + (size_t)h * (size_t)c->cfg.head_dim;
        uint8_t *ch = t->codes + code_base + (size_t)h * (size_t)c->cfg.head_dim;
        for (int g = 0; g < c->n_groups; g++) {
            int off = g * c->cfg.group;
            int n = c->cfg.head_dim - off;
            if (n > c->cfg.group) n = c->cfg.group;
            size_t gi = grp_base + (size_t)h * (size_t)c->n_groups + (size_t)g;
            quantize_group(c, xh + off, n, ch + off, t->scales,
                           c->cfg.mode == KV_QUANT_ASYMMETRIC ? t->zeros : NULL,
                           gi);
        }
    }
}

static void dequantize_tensor(const kv_cache *c, const kv_tensor *t, int slot,
                              float *out) {
    size_t code_base = (size_t)slot * c->vec_elems;
    size_t grp_base =
        (size_t)slot * (size_t)c->cfg.n_kv_head * (size_t)c->n_groups;
    for (int h = 0; h < c->cfg.n_kv_head; h++) {
        float *oh = out + (size_t)h * (size_t)c->cfg.head_dim;
        const uint8_t *ch =
            t->codes + code_base + (size_t)h * (size_t)c->cfg.head_dim;
        for (int g = 0; g < c->n_groups; g++) {
            int off = g * c->cfg.group;
            int n = c->cfg.head_dim - off;
            if (n > c->cfg.group) n = c->cfg.group;
            size_t gi = grp_base + (size_t)h * (size_t)c->n_groups + (size_t)g;
            dequantize_group(c, ch + off, t->scales, t->zeros, gi, oh + off, n);
        }
    }
}

/* ------------------------------------------------------------------ */
/* Public API                                                           */
/* ------------------------------------------------------------------ */

void kv_cache_config_defaults(kv_cache_config *cfg) {
    if (!cfg) return;
    cfg->n_ctx = 2048;
    cfg->n_kv_head = KV_CACHE_QWEN4_KV_HEADS;
    cfg->head_dim = KV_CACHE_QWEN4_HEAD_DIM;
    cfg->group = 0;
    cfg->mode = KV_QUANT_SYMMETRIC;
    cfg->scale_type = KV_SCALE_F32;
    cfg->ring = 0;
}

static int tensor_alloc(kv_tensor *t, size_t codes, size_t scales, size_t zeros) {
    t->codes = (uint8_t *)calloc(codes ? codes : 1, 1);
    t->scales = (uint8_t *)calloc(scales ? scales : 1, 1);
    t->zeros = zeros ? (uint8_t *)calloc(zeros, 1) : NULL;
    return (t->codes && t->scales && (zeros == 0 || t->zeros)) ? 0 : -1;
}

static void tensor_free(kv_tensor *t) {
    free(t->codes);
    free(t->scales);
    free(t->zeros);
    t->codes = t->scales = t->zeros = NULL;
}

kv_cache *kv_cache_create(const kv_cache_config *cfg) {
    if (!cfg) return NULL;
    if (cfg->n_ctx <= 0 || cfg->n_kv_head <= 0 || cfg->head_dim <= 0) return NULL;
    if (cfg->mode != KV_QUANT_SYMMETRIC && cfg->mode != KV_QUANT_ASYMMETRIC)
        return NULL;
    if (cfg->scale_type != KV_SCALE_F32 && cfg->scale_type != KV_SCALE_F16)
        return NULL;

    int group = cfg->group > 0 ? cfg->group : cfg->head_dim;
    if (group > cfg->head_dim) group = cfg->head_dim;
    int n_groups = (cfg->head_dim - 1) / group + 1;

    size_t npos = (size_t)cfg->n_ctx;
    size_t heads = (size_t)cfg->n_kv_head;
    size_t dim = (size_t)cfg->head_dim;
    size_t ng = (size_t)n_groups;

    size_t codes, gcount, scales, zeros = 0, per_tensor, total;
    if (mul_size(npos, heads, &codes) || mul_size(codes, dim, &codes) ||
        mul_size(npos, heads, &gcount) || mul_size(gcount, ng, &gcount))
        return NULL;
    size_t scale_bytes = cfg->scale_type == KV_SCALE_F16 ? 2u : 4u;
    if (mul_size(gcount, scale_bytes, &scales)) return NULL;
    if (cfg->mode == KV_QUANT_ASYMMETRIC) zeros = gcount;
    if (add_size(codes, scales, &per_tensor) ||
        add_size(per_tensor, zeros, &per_tensor) ||
        mul_size(per_tensor, 2, &total))
        return NULL;

    size_t fp32;
    if (mul_size(codes, sizeof(float), &fp32) || mul_size(fp32, 2, &fp32))
        return NULL;

    kv_cache *c = (kv_cache *)calloc(1, sizeof(*c));
    if (!c) return NULL;
    c->cfg = *cfg;
    c->cfg.group = group;
    c->n_groups = n_groups;
    c->scale_bytes = scale_bytes;
    c->vec_elems = heads * dim;
    c->bytes = total;
    c->fp32_bytes = fp32;

    if (tensor_alloc(&c->k, codes, scales, zeros) != 0 ||
        tensor_alloc(&c->v, codes, scales, zeros) != 0) {
        tensor_free(&c->k);
        tensor_free(&c->v);
        free(c);
        return NULL;
    }
    return c;
}

void kv_cache_free(kv_cache *c) {
    if (!c) return;
    tensor_free(&c->k);
    tensor_free(&c->v);
    free(c);
}

void kv_cache_clear(kv_cache *c) {
    if (!c) return;
    c->total = 0;
    c->len = 0;
    c->appends = c->reads = c->hits = c->misses = c->wraps = 0;
}

int kv_cache_append(kv_cache *c, const float *k, const float *v) {
    if (!c || !k || !v) return -1;
    if (c->total == INT_MAX) return -1; /* logical positions are int-ranged */
    if (!c->cfg.ring && c->total >= c->cfg.n_ctx) return -1;

    int pos = c->total;
    int slot = pos % c->cfg.n_ctx;
    if (c->cfg.ring && c->total >= c->cfg.n_ctx) c->wraps++;

    quantize_tensor(c, &c->k, slot, k);
    quantize_tensor(c, &c->v, slot, v);

    c->total++;
    c->len = c->total < c->cfg.n_ctx ? c->total : c->cfg.n_ctx;
    c->appends++;
    return pos;
}

int kv_cache_valid(const kv_cache *c, int pos) {
    if (!c || pos < 0) return 0;
    int first = c->total - c->len;
    return pos >= first && pos < c->total;
}

static int read_impl(const kv_cache *c, int pos, float *k_out, float *v_out) {
    kv_cache *mc = (kv_cache *)c; /* statistics are updated through const API */
    if (mc) mc->reads++;
    if (!c || (!k_out && !v_out) || !kv_cache_valid(c, pos)) {
        if (mc) mc->misses++;
        return -1;
    }
    mc->hits++;
    int slot = pos % c->cfg.n_ctx;
    if (k_out) dequantize_tensor(c, &c->k, slot, k_out);
    if (v_out) dequantize_tensor(c, &c->v, slot, v_out);
    return 0;
}

int kv_cache_read(const kv_cache *c, int pos, float *k_out, float *v_out) {
    return read_impl(c, pos, k_out, v_out);
}

int kv_cache_read_k(const kv_cache *c, int pos, float *k_out) {
    return read_impl(c, pos, k_out, NULL);
}

int kv_cache_read_v(const kv_cache *c, int pos, float *v_out) {
    return read_impl(c, pos, NULL, v_out);
}

int kv_cache_len(const kv_cache *c) { return c ? c->len : 0; }

int kv_cache_first_pos(const kv_cache *c) { return c ? c->total - c->len : 0; }

int kv_cache_next_pos(const kv_cache *c) { return c ? c->total : 0; }

size_t kv_cache_bytes(const kv_cache *c) { return c ? c->bytes : 0; }

size_t kv_cache_fp32_bytes(const kv_cache_config *cfg) {
    if (!cfg || cfg->n_ctx <= 0 || cfg->n_kv_head <= 0 || cfg->head_dim <= 0)
        return 0;
    size_t n, tmp;
    if (mul_size((size_t)cfg->n_ctx, (size_t)cfg->n_kv_head, &n) ||
        mul_size(n, (size_t)cfg->head_dim, &n) ||
        mul_size(n, sizeof(float), &n) || mul_size(n, 2, &tmp))
        return 0;
    return tmp;
}

void kv_cache_stats_get(const kv_cache *c, kv_cache_stats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!c) return;
    out->appends = c->appends;
    out->reads = c->reads;
    out->read_hits = c->hits;
    out->read_misses = c->misses;
    out->wraps = c->wraps;
    out->bytes = c->bytes;
    out->fp32_bytes = c->fp32_bytes;
    out->len = c->len;
    out->capacity = c->cfg.n_ctx;
}
