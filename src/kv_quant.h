#pragma once
/*
 * kv_quant.h - NEON KV cache quantization & dequantization primitives
 * Supports: f32, f16, q8_0, q5_0, q4_0 (group size 32 for integer formats).
 */
#include <arm_neon.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <strings.h>

typedef enum {
    Q4_KV_F32  = 0,
    Q4_KV_F16  = 1,
    Q4_KV_Q8_0 = 2,
    Q4_KV_Q5_0 = 3,
    Q4_KV_Q4_0 = 4,
} q4_kv_type;

static inline int q4_kv_parse(const char *s) {
    if (!s || !*s) return -1;
    if (!strcasecmp(s, "f32") || !strcasecmp(s, "fp32")) return Q4_KV_F32;
    if (!strcasecmp(s, "f16") || !strcasecmp(s, "fp16")) return Q4_KV_F16;
    if (!strcasecmp(s, "q8")  || !strcasecmp(s, "q8_0")) return Q4_KV_Q8_0;
    if (!strcasecmp(s, "q5")  || !strcasecmp(s, "q5_0")) return Q4_KV_Q5_0;
    if (!strcasecmp(s, "q4")  || !strcasecmp(s, "q4_0")) return Q4_KV_Q4_0;
    return -1;
}

static inline const char *q4_kv_name(q4_kv_type t) {
    switch (t) {
    case Q4_KV_F32:  return "f32";
    case Q4_KV_F16:  return "f16";
    case Q4_KV_Q8_0: return "q8_0";
    case Q4_KV_Q5_0: return "q5_0";
    case Q4_KV_Q4_0: return "q4_0";
    default:         return "unknown";
    }
}

static inline size_t q4_kv_row_bytes(q4_kv_type t, int d) {
    int nb = d / 32;
    switch (t) {
    case Q4_KV_F32:  return (size_t)d * 4u;
    case Q4_KV_F16:  return (size_t)d * 2u;
    case Q4_KV_Q8_0: return (size_t)nb * 34u; /* 2B fp16 scale + 32 int8 */
    case Q4_KV_Q5_0: return (size_t)nb * 22u; /* 2B fp16 scale + 4B qh + 16B qs */
    case Q4_KV_Q4_0: return (size_t)nb * 18u; /* 2B fp16 scale + 16B qs */
    default:         return (size_t)d * 4u;
    }
}

static inline float q4_kv_fp16_ld(const uint8_t *p) {
    __fp16 h;
    memcpy(&h, p, 2);
    return (float)h;
}

static inline void q4_kv_fp16_st(uint8_t *p, float v) {
    __fp16 h = (__fp16)v;
    memcpy(p, &h, 2);
}

static inline float q4_kv_amax32(const float *x) {
    float32x4_t m0 = vabsq_f32(vld1q_f32(x + 0));
    float32x4_t m1 = vabsq_f32(vld1q_f32(x + 4));
    float32x4_t m2 = vabsq_f32(vld1q_f32(x + 8));
    float32x4_t m3 = vabsq_f32(vld1q_f32(x + 12));
    m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(x + 16)));
    m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(x + 20)));
    m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(x + 24)));
    m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(x + 28)));
    return vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
}

static inline void q4_kv_quant_vec(q4_kv_type t, uint8_t *dst, const float *src, int d) {
    if (t == Q4_KV_F32) {
        memcpy(dst, src, (size_t)d * 4u);
        return;
    }
    if (t == Q4_KV_F16) {
        for (int i = 0; i < d; i += 8) {
            float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
            float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4));
            vst1q_f16((float16_t *)(dst + (size_t)i * 2u), vcombine_f16(lo, hi));
        }
        return;
    }
    int nb = d / 32;
    if (t == Q4_KV_Q8_0) {
        for (int b = 0; b < nb; b++, src += 32, dst += 34) {
            float amax = q4_kv_amax32(src);
            float scale = amax / 127.0f;
            q4_kv_fp16_st(dst, scale);
            float ds = q4_kv_fp16_ld(dst);
            float inv = ds > 0.0f ? 1.0f / ds : 0.0f;
            float32x4_t iv = vdupq_n_f32(inv);
            int8_t *q = (int8_t *)(dst + 2);
            for (int i = 0; i < 32; i += 8) {
                int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i), iv));
                int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i + 4), iv));
                int16x8_t h = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
                vst1_s8(q + i, vqmovn_s16(h));
            }
        }
        return;
    }
    if (t == Q4_KV_Q5_0) {
        for (int b = 0; b < nb; b++, src += 32, dst += 22) {
            float amax = q4_kv_amax32(src);
            float scale = amax / 15.0f;
            q4_kv_fp16_st(dst, scale);
            float ds = q4_kv_fp16_ld(dst);
            float inv = ds > 0.0f ? 1.0f / ds : 0.0f;
            uint32_t qh = 0;
            uint8_t *qs = dst + 6;
            for (int j = 0; j < 16; j++) {
                int q0 = (int)lrintf(src[j] * inv) + 16;
                int q1 = (int)lrintf(src[j + 16] * inv) + 16;
                if (q0 < 0) q0 = 0; else if (q0 > 31) q0 = 31;
                if (q1 < 0) q1 = 0; else if (q1 > 31) q1 = 31;
                qs[j] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                if (q0 & 16) qh |= (1u << j);
                if (q1 & 16) qh |= (1u << (j + 16));
            }
            memcpy(dst + 2, &qh, 4);
        }
        return;
    }
    if (t == Q4_KV_Q4_0) {
        for (int b = 0; b < nb; b++, src += 32, dst += 18) {
            float amax = q4_kv_amax32(src);
            float scale = amax / 7.0f;
            q4_kv_fp16_st(dst, scale);
            float ds = q4_kv_fp16_ld(dst);
            float inv = ds > 0.0f ? 1.0f / ds : 0.0f;
            uint8_t *qs = dst + 2;
            for (int j = 0; j < 16; j++) {
                int q0 = (int)lrintf(src[j] * inv) + 8;
                int q1 = (int)lrintf(src[j + 16] * inv) + 8;
                if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                qs[j] = (uint8_t)(q0 | (q1 << 4));
            }
        }
        return;
    }
}

static inline void q4_kv_dequant_vec(q4_kv_type t, const uint8_t *src, float *dst, int d) {
    if (t == Q4_KV_F32) {
        memcpy(dst, src, (size_t)d * 4u);
        return;
    }
    if (t == Q4_KV_F16) {
        for (int i = 0; i < d; i += 8) {
            float16x8_t h = vld1q_f16((const float16_t *)(src + (size_t)i * 2u));
            vst1q_f32(dst + i,     vcvt_f32_f16(vget_low_f16(h)));
            vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(h)));
        }
        return;
    }
    int nb = d / 32;
    if (t == Q4_KV_Q8_0) {
        for (int b = 0; b < nb; b++, src += 34, dst += 32) {
            float32x4_t sc = vdupq_n_f32(q4_kv_fp16_ld(src));
            const int8_t *q = (const int8_t *)(src + 2);
            int8x16_t v0 = vld1q_s8(q);
            int8x16_t v1 = vld1q_s8(q + 16);
            int16x8_t w0 = vmovl_s8(vget_low_s8(v0));
            int16x8_t w1 = vmovl_s8(vget_high_s8(v0));
            int16x8_t w2 = vmovl_s8(vget_low_s8(v1));
            int16x8_t w3 = vmovl_s8(vget_high_s8(v1));
            vst1q_f32(dst + 0,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0))),  sc));
            vst1q_f32(dst + 4,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w0))), sc));
            vst1q_f32(dst + 8,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1))),  sc));
            vst1q_f32(dst + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w1))), sc));
            vst1q_f32(dst + 16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w2))),  sc));
            vst1q_f32(dst + 20, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w2))), sc));
            vst1q_f32(dst + 24, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w3))),  sc));
            vst1q_f32(dst + 28, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w3))), sc));
        }
        return;
    }
    if (t == Q4_KV_Q5_0) {
        const uint8x16_t mask15 = vdupq_n_u8(15);
        const int16x8_t bias = vdupq_n_s16(16);
        static const uint8_t bit_shift[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
        const uint8x8_t bmask = vld1_u8(bit_shift);
        for (int b = 0; b < nb; b++, src += 22, dst += 32) {
            float32x4_t sc = vdupq_n_f32(q4_kv_fp16_ld(src));
            uint32_t qh;
            memcpy(&qh, src + 2, 4);
            uint8x16_t qbytes = vld1q_u8(src + 6);
            uint8x16_t lo4 = vandq_u8(qbytes, mask15);
            uint8x16_t hi4 = vshrq_n_u8(qbytes, 4);
            /* Expand 4 bytes of qh into 32 bytes of 0 or 16 */
            uint8x8_t h0 = vtst_u8(vdup_n_u8((uint8_t)(qh & 0xFFu)), bmask);
            uint8x8_t h1 = vtst_u8(vdup_n_u8((uint8_t)((qh >> 8) & 0xFFu)), bmask);
            uint8x8_t h2 = vtst_u8(vdup_n_u8((uint8_t)((qh >> 16) & 0xFFu)), bmask);
            uint8x8_t h3 = vtst_u8(vdup_n_u8((uint8_t)((qh >> 24) & 0xFFu)), bmask);
            uint8x16_t hbit_lo = vandq_u8(vcombine_u8(h0, h1), vdupq_n_u8(16));
            uint8x16_t hbit_hi = vandq_u8(vcombine_u8(h2, h3), vdupq_n_u8(16));
            uint8x16_t u_lo = vorrq_u8(lo4, hbit_lo);
            uint8x16_t u_hi = vorrq_u8(hi4, hbit_hi);
            int16x8_t w0 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(u_lo))),  bias);
            int16x8_t w1 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(u_lo))), bias);
            int16x8_t w2 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(u_hi))),  bias);
            int16x8_t w3 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(u_hi))), bias);
            vst1q_f32(dst + 0,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0))),  sc));
            vst1q_f32(dst + 4,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w0))), sc));
            vst1q_f32(dst + 8,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1))),  sc));
            vst1q_f32(dst + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w1))), sc));
            vst1q_f32(dst + 16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w2))),  sc));
            vst1q_f32(dst + 20, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w2))), sc));
            vst1q_f32(dst + 24, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w3))),  sc));
            vst1q_f32(dst + 28, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w3))), sc));
        }
        return;
    }
    if (t == Q4_KV_Q4_0) {
        const uint8x16_t mask15 = vdupq_n_u8(15);
        const int16x8_t bias = vdupq_n_s16(8);
        for (int b = 0; b < nb; b++, src += 18, dst += 32) {
            float32x4_t sc = vdupq_n_f32(q4_kv_fp16_ld(src));
            uint8x16_t qbytes = vld1q_u8(src + 2);
            uint8x16_t lo4 = vandq_u8(qbytes, mask15);
            uint8x16_t hi4 = vshrq_n_u8(qbytes, 4);
            int16x8_t w0 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(lo4))),  bias);
            int16x8_t w1 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(lo4))), bias);
            int16x8_t w2 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(hi4))),  bias);
            int16x8_t w3 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(hi4))), bias);
            vst1q_f32(dst + 0,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0))),  sc));
            vst1q_f32(dst + 4,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w0))), sc));
            vst1q_f32(dst + 8,  vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1))),  sc));
            vst1q_f32(dst + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w1))), sc));
            vst1q_f32(dst + 16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w2))),  sc));
            vst1q_f32(dst + 20, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w2))), sc));
            vst1q_f32(dst + 24, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w3))),  sc));
            vst1q_f32(dst + 28, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w3))), sc));
        }
        return;
    }
}
