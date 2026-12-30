#pragma once
/* Eight-row interleaved copies of quantized matrices, for weights that stay in memory.
 * Same codes and scales as the GGUF blocks, only reordered so that every load feeds
 * SMMLA directly (2 rows x 8 elements) and eight rows form one sequential stream.
 * Activations: int16, one scale per 256 elements, split into hi * 128 + lo.
 * Per 8 rows and 256 columns:
 *   Q4_K   d, dmin f16[8] | 8 x { scale u8[8], min u8[8], nibbles[128] }
 *   Q5_K   d, dmin f16[8] | 8 x { scale u8[8], min u8[8], nibbles[128], high bits[32] }
 *   IQ4_XS d f16[8]       | 8 x { scale i8[8], nibbles[128] }
 *   Q6_K   d f16[8]       | 8 x { scale i8[8] x 2, low nibbles[128], high 2 bits[64] }
 * Nibbles of 32 columns: row pairs 0..3, each 32 bytes: columns 0-7 (low) and 8-15
 * (high), then 16-23 and 24-31; 8 bytes per row. */
#include "quant.h"
#include <arm_neon.h>
#include <math.h>
#include <string.h>
static __attribute__((unused)) void p8_quant(const float *x, int8_t *o, float *d, int32_t *b16, int32_t *b32, int32_t *b8, int n) {   /* b8 may be NULL */
    for (int left = n; left > 0; left -= 256, x += 256) {
        const int L = left < 256 ? left : 256;
        float32x4_t m = vdupq_n_f32(0); for (int i = 0; i < L; i += 4) m = vmaxq_f32(m, vabsq_f32(vld1q_f32(x + i)));
        const float mx = vmaxvq_f32(m), s = mx > 0 ? mx / 16256.0f : 1.0f; const float32x4_t iv = vdupq_n_f32(1.0f / s); *d++ = s;
        for (int i = 0; i < L; i += 16) {
            int32x4_t acc = vdupq_n_s32(0);
            for (int j = 0; j < 16; j += 8, o += 16) {
                int16x8_t v = vcombine_s16(vmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + j), iv))), vmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + j + 4), iv))));
                int16x8_t h = vrshrq_n_s16(v, 7), l = vsubq_s16(v, vshlq_n_s16(h, 7));
                if (b8) *b8++ = vaddlvq_s16(v);
                acc = vpadalq_s16(acc, v); vst1q_s8(o, vcombine_s8(vmovn_s16(h), vmovn_s16(l)));
            }
            b16[i / 16] = vaddvq_s32(acc);
        }
        for (int i = 0; i < L / 32; i++) b32[i] = b16[2 * i] + b16[2 * i + 1];
        b16 += 16; b32 += 8;
    }
}
static __attribute__((unused)) void p8_quant_i8_32(const float *x, int8_t *q, float *d, int32_t *b32, int n) {
    for (int i = 0; i < n; i += 32, x += 32, q += 32) {
        float32x4_t m0 = vabsq_f32(vld1q_f32(x)), m1 = vabsq_f32(vld1q_f32(x + 4));
        m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(x + 8)));  m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(x + 12)));
        m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(x + 16))); m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(x + 20)));
        m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(x + 24))); m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(x + 28)));
        const float mx = vmaxvq_f32(vmaxq_f32(m0, m1)), s = mx > 0 ? mx / 127.0f : 0.0f;
        const float32x4_t iv = vdupq_n_f32(s > 0 ? 1.0f / s : 0.0f); *d++ = s;
        int16x8_t v0 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x), iv))), vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + 4), iv))));
        int16x8_t v1 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + 8), iv))), vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + 12), iv))));
        int16x8_t v2 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + 16), iv))), vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + 20), iv))));
        int16x8_t v3 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + 24), iv))), vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + 28), iv))));
        int8x16_t q0 = vcombine_s8(vqmovn_s16(v0), vqmovn_s16(v1)), q1 = vcombine_s8(vqmovn_s16(v2), vqmovn_s16(v3));
        vst1q_s8(q, q0); vst1q_s8(q + 16, q1);
        if (b32) *b32++ = vaddlvq_s8(q0) + vaddlvq_s8(q1);
    }
}
static __attribute__((unused)) void p8_quant_i8_256(const float *x, int8_t *q, float *d, int32_t *b16, int32_t *b32, int n) {
    for (int left = n; left > 0; left -= 256, x += 256) {
        const int L = left < 256 ? left : 256;
        float32x4_t m0 = vdupq_n_f32(0), m1 = m0;
        for (int i = 0; i < L; i += 8) { m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(x + i))); m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(x + i + 4))); }
        const float mx = vmaxvq_f32(vmaxq_f32(m0, m1)), s = mx > 0 ? mx / 127.0f : 0.0f;
        const float32x4_t iv = vdupq_n_f32(s > 0 ? 1.0f / s : 0.0f); *d++ = s;
        for (int i = 0; i < L; i += 16, q += 16) {
            int16x8_t v0 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i), iv))), vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 4), iv))));
            int16x8_t v1 = vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 8), iv))), vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + i + 12), iv))));
            int8x16_t qv = vcombine_s8(vqmovn_s16(v0), vqmovn_s16(v1));
            vst1q_s8(q, qv);
            b16[i / 16] = vaddlvq_s8(qv);
        }
        for (int i = 0; i < L / 32; i++) b32[i] = b16[2 * i] + b16[2 * i + 1];
        b16 += 16; b32 += 8;
    }
}
static __attribute__((unused)) void p8_pair_i8(const int8_t *q0, const int8_t *q1, int8_t *dst, int n) {
    for (int i = 0; i < n; i += 16, q0 += 16, q1 += 16, dst += 32) {
        int8x16_t a = vld1q_s8(q0), b = vld1q_s8(q1);
        vst1q_s8(dst, vcombine_s8(vget_low_s8(a), vget_low_s8(b)));
        vst1q_s8(dst + 16, vcombine_s8(vget_high_s8(a), vget_high_s8(b)));
    }
}
static size_t p8_sb(uint32_t type) { return type == Q4_T_Q4_K ? 1184 : type == Q4_T_Q5_K ? 1440 : type == Q4_T_IQ4_XS ? 1104 : type == Q4_T_Q6_K ? 1680 : 0; }
static __attribute__((unused)) size_t p8_bytes(uint32_t type, int n) { return n % 256 ? 0 : p8_sb(type) * (size_t)(n / 256); }   /* per 8 rows */

/* codes and scales of one 256-element block */
static void p8_decode(uint32_t type, const uint8_t *p, uint8_t *c, uint8_t *sc, uint8_t *mn, uint8_t *d, uint8_t *dm) {
    if (type == Q4_T_Q4_K) {
        memcpy(d, p, 2); memcpy(dm, p + 2, 2); const uint8_t *s = p + 4, *q = p + 16;
        for (int j = 0; j < 4; j++) { sc[j] = s[j] & 63; mn[j] = s[4 + j] & 63; sc[4 + j] = (uint8_t)((s[8 + j] & 15) | ((s[j] >> 6) << 4)); mn[4 + j] = (uint8_t)((s[8 + j] >> 4) | ((s[4 + j] >> 6) << 4)); }
        for (int b = 0; b < 4; b++) for (int i = 0; i < 32; i++) { c[b * 64 + i] = q[b * 32 + i] & 15; c[b * 64 + 32 + i] = q[b * 32 + i] >> 4; }
    } else if (type == Q4_T_Q5_K) {
        memcpy(d, p, 2); memcpy(dm, p + 2, 2); const uint8_t *s = p + 4, *qh = p + 16, *q = p + 48;
        for (int j = 0; j < 4; j++) { sc[j] = s[j] & 63; mn[j] = s[4 + j] & 63; sc[4 + j] = (uint8_t)((s[8 + j] & 15) | ((s[j] >> 6) << 4)); mn[4 + j] = (uint8_t)((s[8 + j] >> 4) | ((s[4 + j] >> 6) << 4)); }
        for (int b = 0; b < 4; b++) for (int i = 0; i < 32; i++) {
            c[b * 64 + i]      = (uint8_t)((q[b * 32 + i] & 15) | (((qh[i] >> (2 * b)) & 1) << 4));
            c[b * 64 + 32 + i] = (uint8_t)((q[b * 32 + i] >> 4) | (((qh[i] >> (2 * b + 1)) & 1) << 4));
        }
    } else if (type == Q4_T_IQ4_XS) {
        memcpy(d, p, 2); const unsigned h = p[2] | (unsigned)p[3] << 8; const uint8_t *q = p + 8;
        for (int j = 0; j < 8; j++) sc[j] = (uint8_t)(int8_t)((int)(((p[4 + j / 2] >> (4 * (j & 1))) & 15) | (((h >> (2 * j)) & 3) << 4)) - 32);
        for (int b = 0; b < 8; b++) for (int i = 0; i < 16; i++) { c[b * 32 + i] = q[b * 16 + i] & 15; c[b * 32 + 16 + i] = q[b * 16 + i] >> 4; }
    } else {                                                   /* Q6_K */
        memcpy(d, p + 208, 2); memcpy(sc, p + 192, 16);
        for (int b = 0; b < 2; b++) for (int i = 0; i < 32; i++) {
            const uint8_t *l = p + b * 64, *h = p + 128 + b * 32; uint8_t *o = c + b * 128;
            o[i] = (uint8_t)((l[i] & 15) | ((h[i] & 3) << 4)); o[32 + i] = (uint8_t)((l[32 + i] & 15) | (((h[i] >> 2) & 3) << 4));
            o[64 + i] = (uint8_t)((l[i] >> 4) | (((h[i] >> 4) & 3) << 4)); o[96 + i] = (uint8_t)((l[32 + i] >> 4) | ((h[i] >> 6) << 4));
        }
    }
}
/* w: 8 rows, rb bytes apart */
static __attribute__((unused)) void p8_pack(uint32_t type, const uint8_t *w, size_t rb, int n, uint8_t *o) {
    const size_t bb = rb / (size_t)(n / 256); const int q6 = type == Q4_T_Q6_K, q5 = type == Q4_T_Q5_K, q4 = type == Q4_T_Q4_K || q5;
    for (int b = 0; b < n / 256; b++) {
        uint8_t c[8][256], sc[8][16], mn[8][8];
        for (int r = 0; r < 8; r++) p8_decode(type, w + r * rb + b * bb, c[r], sc[r], mn[r], o + 2 * r, o + 16 + 2 * r);   /* dm is overwritten below unless Q4_K/Q5_K */
        o += q4 ? 32 : 16;
        for (int k = 0; k < 8; k++) {
            for (int j = 0; j < (q6 ? 2 : 1); j++) { for (int r = 0; r < 8; r++) o[r] = sc[r][q6 ? 2 * k + j : k]; o += 8; }
            if (q4) { for (int r = 0; r < 8; r++) o[r] = mn[r][k]; o += 8; }
            if (q5) memset(o + 128, 0, 32);
            for (int r = 0; r < 8; r++) for (int i = 0; i < 8; i++) {
                const uint8_t *e = c[r] + k * 32 + i; uint8_t *q = o + (r / 2) * 32 + (r & 1) * 8 + i;
                q[0] = (uint8_t)((e[0] & 15) | (e[8] & 15) << 4); q[16] = (uint8_t)((e[16] & 15) | (e[24] & 15) << 4);
                if (q5) o[128 + (r / 2) * 8 + i] |= (uint8_t)((((e[0] >> 4) & 1) | (((e[8] >> 4) & 1) << 1) | (((e[16] >> 4) & 1) << 2) | (((e[24] >> 4) & 1) << 3)) << (4 * (r & 1)));
                if (q6) o[128 + (r / 2) * 16 + (r & 1) * 8 + i] = (uint8_t)((e[0] >> 4) | (e[8] >> 4) << 2 | (e[16] >> 4) << 4 | (e[24] >> 4) << 6);
            }
            o += q6 ? 192 : q5 ? 160 : 128;
        }
    }
}
static const uint8_t p8_dup[4][16] = {
    { 0, 255, 255, 255, 0, 255, 255, 255, 1, 255, 255, 255, 1, 255, 255, 255 }, { 2, 255, 255, 255, 2, 255, 255, 255, 3, 255, 255, 255, 3, 255, 255, 255 },
    { 4, 255, 255, 255, 4, 255, 255, 255, 5, 255, 255, 255, 5, 255, 255, 255 }, { 6, 255, 255, 255, 6, 255, 255, 255, 7, 255, 255, 255, 7, 255, 255, 255 } };
static const int8_t p8_nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
static inline __attribute__((always_inline)) void p8_run(uint32_t type, const uint8_t *w, const p8_act *a, int nt, int n, float *out) {
    const int q6 = type == Q4_T_Q6_K, q5 = type == Q4_T_Q5_K, q4 = type == Q4_T_Q4_K || q5;
    const uint8x16_t m4 = vdupq_n_u8(15), m6 = vdupq_n_u8(63), b4 = vdupq_n_u8(16); const int8x16_t nl = vld1q_s8(p8_nl);
    const uint8x16_t dup[4] = { vld1q_u8(p8_dup[0]), vld1q_u8(p8_dup[1]), vld1q_u8(p8_dup[2]), vld1q_u8(p8_dup[3]) };
    float32x4_t f[4][2]; for (int t = 0; t < nt; t++) f[t][0] = f[t][1] = vdupq_n_f32(0);
    for (int b = 0; b < n / 256; b++) {
        float32x4_t d0 = vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)w)), d1 = vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)(w + 8))), e0 = d0, e1 = d1;
        if (q4) { e0 = vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)(w + 16))); e1 = vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)(w + 24))); }
        w += q4 ? 32 : 16;
        int32x4_t s[4][4], mm[4][2]; for (int t = 0; t < nt; t++) { mm[t][0] = mm[t][1] = vdupq_n_s32(0); for (int r = 0; r < 4; r++) s[t][r] = vdupq_n_s32(0); }
        for (int k = 0; k < 8; k++) {
            uint8x8_t sc = vld1_u8(w), sc2 = sc; w += 8;
            if (q6) { sc2 = vld1_u8(w); w += 8; }
            if (q4) {
                uint16x8_t mn = vmovl_u8(vld1_u8(w)); w += 8; int32x4_t a0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(mn))), a1 = vreinterpretq_s32_u32(vmovl_high_u16(mn));
                for (int t = 0; t < nt; t++) { mm[t][0] = vmlaq_n_s32(mm[t][0], a0, a[t].b32[b * 8 + k]); mm[t][1] = vmlaq_n_s32(mm[t][1], a1, a[t].b32[b * 8 + k]); }
            }
            if (q6) {
                int16x8_t u = vmovl_s8(vreinterpret_s8_u8(sc)), v = vmovl_s8(vreinterpret_s8_u8(sc2));
                for (int t = 0; t < nt; t++) { const int32_t x0 = a[t].b16[b * 16 + 2 * k], x1 = a[t].b16[b * 16 + 2 * k + 1];
                    mm[t][0] = vmlaq_n_s32(vmlaq_n_s32(mm[t][0], vmovl_s16(vget_low_s16(u)), x0), vmovl_s16(vget_low_s16(v)), x1); mm[t][1] = vmlaq_n_s32(vmlaq_n_s32(mm[t][1], vmovl_high_s16(u), x0), vmovl_high_s16(v), x1); }
            }
            const uint8x16_t scq = vcombine_u8(sc, sc), scq2 = vcombine_u8(sc2, sc2);
            for (int r = 0; r < 4; r++) {
                uint8x16_t p = vld1q_u8(w + r * 32), q = vld1q_u8(w + r * 32 + 16), c0, c1, c2, c3;
                if (q6) {
                    uint8x16_t h = vld1q_u8(w + 128 + r * 16);
                    c0 = vandq_u8(vsliq_n_u8(p, h, 4), m6); c1 = vandq_u8(vsriq_n_u8(vshlq_n_u8(h, 2), p, 4), m6);
                    c2 = vandq_u8(vsliq_n_u8(q, vshrq_n_u8(h, 4), 4), m6); c3 = vandq_u8(vsriq_n_u8(vshrq_n_u8(h, 2), q, 4), m6);
                } else if (q5) {
                    uint8x8_t hh = vld1_u8(w + 128 + r * 8); uint8x16_t h = vcombine_u8(hh, vshr_n_u8(hh, 4));
                    c0 = vorrq_u8(vandq_u8(p, m4), vandq_u8(vshlq_n_u8(h, 4), b4));
                    c1 = vorrq_u8(vshrq_n_u8(p, 4), vandq_u8(vshlq_n_u8(h, 3), b4));
                    c2 = vorrq_u8(vandq_u8(q, m4), vandq_u8(vshlq_n_u8(h, 2), b4));
                    c3 = vorrq_u8(vshrq_n_u8(q, 4), vandq_u8(vshlq_n_u8(h, 1), b4));
                } else { c0 = vandq_u8(p, m4); c1 = vshrq_n_u8(p, 4); c2 = vandq_u8(q, m4); c3 = vshrq_n_u8(q, 4); }
                /* scale of each row, twice (for the hi and lo sums), sign-extended */
                int32x4_t z = vreinterpretq_s32_u8(vqtbl1q_u8(scq, dup[r])), z2 = z;
                if (q6) { z = vshrq_n_s32(vshlq_n_s32(z, 24), 24); z2 = vshrq_n_s32(vshlq_n_s32(vreinterpretq_s32_u8(vqtbl1q_u8(scq2, dup[r])), 24), 24); }
                if (!q6 && !q4) {
                    z = vshrq_n_s32(vshlq_n_s32(z, 24), 24); const int8x16_t g0 = vqtbl1q_s8(nl, c0), g1 = vqtbl1q_s8(nl, c1), g2 = vqtbl1q_s8(nl, c2), g3 = vqtbl1q_s8(nl, c3);
                    for (int t = 0; t < nt; t++) { const int8_t *x = a[t].x + b * 512 + k * 64; s[t][r] = vmlaq_s32(s[t][r], vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), g0, vld1q_s8(x)), g1, vld1q_s8(x + 16)), g2, vld1q_s8(x + 32)), g3, vld1q_s8(x + 48)), z); }
                    continue;
                }
                for (int t = 0; t < nt; t++) {
                    const int8_t *x = a[t].x + b * 512 + k * 64; const int32x4_t o = vdupq_n_s32(0);
                    int32x4_t u = vusmmlaq_s32(vusmmlaq_s32(o, c0, vld1q_s8(x)), c1, vld1q_s8(x + 16));
                    if (q6) s[t][r] = vmlaq_s32(vmlaq_s32(s[t][r], u, z), vusmmlaq_s32(vusmmlaq_s32(o, c2, vld1q_s8(x + 32)), c3, vld1q_s8(x + 48)), z2);
                    else s[t][r] = vmlaq_s32(s[t][r], vusmmlaq_s32(vusmmlaq_s32(u, c2, vld1q_s8(x + 32)), c3, vld1q_s8(x + 48)), z);
                }
            }
            w += q6 ? 192 : q5 ? 160 : 128;
        }
        for (int t = 0; t < nt; t++) for (int h = 0; h < 2; h++) {
            const int32x4_t *u = s[t] + 2 * h; float32x4_t v = vfmaq_n_f32(vcvtq_f32_s32(vuzp2q_s32(u[0], u[1])), vcvtq_f32_s32(vuzp1q_s32(u[0], u[1])), 128.0f);
            if (q6) v = vfmsq_n_f32(v, vcvtq_f32_s32(mm[t][h]), 32.0f);
            f[t][h] = vfmaq_n_f32(f[t][h], vmulq_f32(v, h ? d1 : d0), a[t].d[b]);
            if (q4) f[t][h] = vfmsq_n_f32(f[t][h], vmulq_f32(vcvtq_f32_s32(mm[t][h]), h ? e1 : e0), a[t].d[b]);
        }
    }
    for (int t = 0; t < nt; t++) { vst1q_f32(out + 8 * t, f[t][0]); vst1q_f32(out + 8 * t + 4, f[t][1]); }
}

/* ---- int8 activations, 1 to 8 tokens in a single pass over weights ---- */
static const uint8_t p8_dup1[4][16] = {
    { 0, 255, 255, 255, 0, 255, 255, 255, 1, 255, 255, 255, 1, 255, 255, 255 },
    { 2, 255, 255, 255, 2, 255, 255, 255, 3, 255, 255, 255, 3, 255, 255, 255 },
    { 4, 255, 255, 255, 4, 255, 255, 255, 5, 255, 255, 255, 5, 255, 255, 255 },
    { 6, 255, 255, 255, 6, 255, 255, 255, 7, 255, 255, 255, 7, 255, 255, 255 } };
static inline __attribute__((always_inline)) void p8_run_i8(uint32_t type, const uint8_t *w, const p8_i8_batch *a, int t0, int nt, int n, float *out) {
    const int q6 = type == Q4_T_Q6_K, q5 = type == Q4_T_Q5_K, q4 = type == Q4_T_Q4_K || q5;
    const uint8x16_t m4 = vdupq_n_u8(15), m6 = vdupq_n_u8(63), b4 = vdupq_n_u8(16); const int8x16_t nl = vld1q_s8(p8_nl);
    const uint8x16_t dup[4] = { vld1q_u8(p8_dup1[0]), vld1q_u8(p8_dup1[1]), vld1q_u8(p8_dup1[2]), vld1q_u8(p8_dup1[3]) };
    const int nb = n / 256, np = (nt + 1) / 2;
    const int8_t *xq1 = nt == 1 ? a->q + (size_t)t0 * n : NULL;
    const int8_t *xqp = nt >= 2 ? a->qp + (size_t)(t0 / 2) * 2 * n : NULL;
    const float *dp = a->d + (size_t)t0 * a->d_stride;
    const int32_t *b16p = a->b16 ? a->b16 + (size_t)t0 * a->b16_stride : NULL;
    const int32_t *b32p = a->b32 ? a->b32 + (size_t)t0 * a->b32_stride : NULL;
    float f[8][8];
    float32x4_t f1_0 = vdupq_n_f32(0), f1_1 = vdupq_n_f32(0);
    if (nt > 1) memset(f, 0, sizeof(float) * (size_t)nt * 8);
    for (int b = 0; b < nb; b++) {
        float32x4_t d0 = vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)w)), d1 = vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)(w + 8))), e0 = d0, e1 = d1;
        if (q4) { e0 = vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)(w + 16))); e1 = vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)(w + 24))); }
        w += q4 ? 32 : 16;
        int32x4_t s[4][4], mm[8][2];
        for (int p = 0; p < np; p++) for (int r = 0; r < 4; r++) s[p][r] = vdupq_n_s32(0);
        if (q4 || q6) for (int t = 0; t < nt; t++) mm[t][0] = mm[t][1] = vdupq_n_s32(0);
        for (int k = 0; k < 8; k++) {
            uint8x8_t sc = vld1_u8(w), sc2 = sc; w += 8;
            if (q6) { sc2 = vld1_u8(w); w += 8; }
            if (q4) {
                uint16x8_t mn = vmovl_u8(vld1_u8(w)); w += 8;
                int32x4_t a0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(mn))), a1 = vreinterpretq_s32_u32(vmovl_high_u16(mn));
                for (int t = 0; t < nt; t++) { const int32_t bs = b32p[(size_t)t * a->b32_stride + b * 8 + k]; mm[t][0] = vmlaq_n_s32(mm[t][0], a0, bs); mm[t][1] = vmlaq_n_s32(mm[t][1], a1, bs); }
            }
            int32x4_t q6u[4], q6v[4];
            if (q6) {
                int16x8_t u = vmovl_s8(vreinterpret_s8_u8(sc)), v = vmovl_s8(vreinterpret_s8_u8(sc2));
                int32x4_t u0 = vmovl_s16(vget_low_s16(u)), u1 = vmovl_s16(vget_high_s16(u)), v0 = vmovl_s16(vget_low_s16(v)), v1 = vmovl_s16(vget_high_s16(v));
                q6u[0] = vzip1q_s32(u0, u0); q6u[1] = vzip2q_s32(u0, u0); q6u[2] = vzip1q_s32(u1, u1); q6u[3] = vzip2q_s32(u1, u1);
                q6v[0] = vzip1q_s32(v0, v0); q6v[1] = vzip2q_s32(v0, v0); q6v[2] = vzip1q_s32(v1, v1); q6v[3] = vzip2q_s32(v1, v1);
                for (int t = 0; t < nt; t++) { const int32_t x0 = b16p[(size_t)t * a->b16_stride + b * 16 + 2 * k], x1 = b16p[(size_t)t * a->b16_stride + b * 16 + 2 * k + 1];
                    mm[t][0] = vmlaq_n_s32(vmlaq_n_s32(mm[t][0], u0, x0), v0, x1); mm[t][1] = vmlaq_n_s32(vmlaq_n_s32(mm[t][1], u1, x0), v1, x1); }
            }
            const uint8x16_t scq = vcombine_u8(sc, sc);
            if (nt == 1) {
                const int8_t *x = xq1 + b * 256 + k * 32;
                int8x8_t xa = vld1_s8(x), xb = vld1_s8(x + 8), xc = vld1_s8(x + 16), xd = vld1_s8(x + 24);
                int8x16_t x0 = vcombine_s8(xa, xa), x1 = vcombine_s8(xb, xb), x2 = vcombine_s8(xc, xc), x3 = vcombine_s8(xd, xd);
                for (int r = 0; r < 4; r++) {
                    uint8x16_t p = vld1q_u8(w + r * 32), q = vld1q_u8(w + r * 32 + 16), c0, c1, c2, c3;
                    if (q6) {
                        uint8x16_t h = vld1q_u8(w + 128 + r * 16);
                        c0 = vandq_u8(vsliq_n_u8(p, h, 4), m6); c1 = vandq_u8(vsriq_n_u8(vshlq_n_u8(h, 2), p, 4), m6);
                        c2 = vandq_u8(vsliq_n_u8(q, vshrq_n_u8(h, 4), 4), m6); c3 = vandq_u8(vsriq_n_u8(vshrq_n_u8(h, 2), q, 4), m6);
                    } else if (q5) {
                        uint8x8_t hh = vld1_u8(w + 128 + r * 8); uint8x16_t h = vcombine_u8(hh, vshr_n_u8(hh, 4));
                        c0 = vorrq_u8(vandq_u8(p, m4), vandq_u8(vshlq_n_u8(h, 4), b4));
                        c1 = vorrq_u8(vshrq_n_u8(p, 4), vandq_u8(vshlq_n_u8(h, 3), b4));
                        c2 = vorrq_u8(vandq_u8(q, m4), vandq_u8(vshlq_n_u8(h, 2), b4));
                        c3 = vorrq_u8(vshrq_n_u8(q, 4), vandq_u8(vshlq_n_u8(h, 1), b4));
                    } else { c0 = vandq_u8(p, m4); c1 = vshrq_n_u8(p, 4); c2 = vandq_u8(q, m4); c3 = vshrq_n_u8(q, 4); }
                    const int32x4_t o = vdupq_n_s32(0);
                    if (q6) {
                        int32x4_t u = vusdotq_s32(vusdotq_s32(o, c0, x0), c1, x1);
                        int32x4_t v = vusdotq_s32(vusdotq_s32(o, c2, x2), c3, x3);
                        s[0][r] = vmlaq_s32(vmlaq_s32(s[0][r], u, q6u[r]), v, q6v[r]);
                    } else if (!q4) {
                        int32x4_t z = vshrq_n_s32(vshlq_n_s32(vreinterpretq_s32_u8(vqtbl1q_u8(scq, dup[r])), 24), 24);
                        int32x4_t u = vaddq_s32(vdotq_s32(vdotq_s32(o, vqtbl1q_s8(nl, c0), x0), vqtbl1q_s8(nl, c1), x1),
                                                vdotq_s32(vdotq_s32(o, vqtbl1q_s8(nl, c2), x2), vqtbl1q_s8(nl, c3), x3));
                        s[0][r] = vmlaq_s32(s[0][r], u, z);
                    } else {
                        int32x4_t z = vreinterpretq_s32_u8(vqtbl1q_u8(scq, dup[r]));
                        int32x4_t u = vaddq_s32(vusdotq_s32(vusdotq_s32(o, c0, x0), c1, x1),
                                                vusdotq_s32(vusdotq_s32(o, c2, x2), c3, x3));
                        s[0][r] = vmlaq_s32(s[0][r], u, z);
                    }
                }
            } else {
                for (int r = 0; r < 4; r++) {
                    uint8x16_t p = vld1q_u8(w + r * 32), q = vld1q_u8(w + r * 32 + 16), c0, c1, c2, c3;
                    if (q6) {
                        uint8x16_t h = vld1q_u8(w + 128 + r * 16);
                        c0 = vandq_u8(vsliq_n_u8(p, h, 4), m6); c1 = vandq_u8(vsriq_n_u8(vshlq_n_u8(h, 2), p, 4), m6);
                        c2 = vandq_u8(vsliq_n_u8(q, vshrq_n_u8(h, 4), 4), m6); c3 = vandq_u8(vsriq_n_u8(vshrq_n_u8(h, 2), q, 4), m6);
                    } else if (q5) {
                        uint8x8_t hh = vld1_u8(w + 128 + r * 8); uint8x16_t h = vcombine_u8(hh, vshr_n_u8(hh, 4));
                        c0 = vorrq_u8(vandq_u8(p, m4), vandq_u8(vshlq_n_u8(h, 4), b4));
                        c1 = vorrq_u8(vshrq_n_u8(p, 4), vandq_u8(vshlq_n_u8(h, 3), b4));
                        c2 = vorrq_u8(vandq_u8(q, m4), vandq_u8(vshlq_n_u8(h, 2), b4));
                        c3 = vorrq_u8(vshrq_n_u8(q, 4), vandq_u8(vshlq_n_u8(h, 1), b4));
                    } else { c0 = vandq_u8(p, m4); c1 = vshrq_n_u8(p, 4); c2 = vandq_u8(q, m4); c3 = vshrq_n_u8(q, 4); }
                    if (q6) {
                        for (int pr = 0; pr < np; pr++) {
                            const int8_t *x = xqp + (size_t)pr * 2 * n + b * 512 + k * 64; const int32x4_t o = vdupq_n_s32(0);
                            int32x4_t u = vusmmlaq_s32(vusmmlaq_s32(o, c0, vld1q_s8(x)), c1, vld1q_s8(x + 16));
                            int32x4_t v = vusmmlaq_s32(vusmmlaq_s32(o, c2, vld1q_s8(x + 32)), c3, vld1q_s8(x + 48));
                            s[pr][r] = vmlaq_s32(vmlaq_s32(s[pr][r], u, q6u[r]), v, q6v[r]);
                        }
                        continue;
                    }
                    int32x4_t z = vreinterpretq_s32_u8(vqtbl1q_u8(scq, dup[r]));
                    if (!q4) {
                        z = vshrq_n_s32(vshlq_n_s32(z, 24), 24);
                        const int8x16_t g0 = vqtbl1q_s8(nl, c0), g1 = vqtbl1q_s8(nl, c1), g2 = vqtbl1q_s8(nl, c2), g3 = vqtbl1q_s8(nl, c3);
                        for (int pr = 0; pr < np; pr++) {
                            const int8_t *x = xqp + (size_t)pr * 2 * n + b * 512 + k * 64;
                            int32x4_t u = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), g0, vld1q_s8(x)), g1, vld1q_s8(x + 16)), g2, vld1q_s8(x + 32)), g3, vld1q_s8(x + 48));
                            s[pr][r] = vmlaq_s32(s[pr][r], u, z);
                        }
                        continue;
                    }
                    for (int pr = 0; pr < np; pr++) {
                        const int8_t *x = xqp + (size_t)pr * 2 * n + b * 512 + k * 64; const int32x4_t o = vdupq_n_s32(0);
                        int32x4_t u = vusmmlaq_s32(vusmmlaq_s32(o, c0, vld1q_s8(x)), c1, vld1q_s8(x + 16));
                        s[pr][r] = vmlaq_s32(s[pr][r], vusmmlaq_s32(vusmmlaq_s32(u, c2, vld1q_s8(x + 32)), c3, vld1q_s8(x + 48)), z);
                    }
                }
            }
            w += q6 ? 192 : q5 ? 160 : 128;
        }
        if (nt == 1) {
            const float dx = dp[b];
            float32x4_t v0 = vcvtq_f32_s32(vpaddq_s32(s[0][0], s[0][1]));
            float32x4_t v1 = vcvtq_f32_s32(vpaddq_s32(s[0][2], s[0][3]));
            if (q6) { v0 = vfmsq_n_f32(v0, vcvtq_f32_s32(mm[0][0]), 32.0f); v1 = vfmsq_n_f32(v1, vcvtq_f32_s32(mm[0][1]), 32.0f); }
            f1_0 = vfmaq_n_f32(f1_0, vmulq_f32(v0, d0), dx);
            f1_1 = vfmaq_n_f32(f1_1, vmulq_f32(v1, d1), dx);
            if (q4) {
                f1_0 = vfmsq_n_f32(f1_0, vmulq_f32(vcvtq_f32_s32(mm[0][0]), e0), dx);
                f1_1 = vfmsq_n_f32(f1_1, vmulq_f32(vcvtq_f32_s32(mm[0][1]), e1), dx);
            }
        } else {
            for (int pr = 0; pr < np; pr++) {
                const int tc = 2 * pr + 1 < nt ? 2 : 1;
                for (int tt = 0; tt < tc; tt++) {
                    const int t = 2 * pr + tt; const float dx = dp[(size_t)t * a->d_stride + b];
                    for (int h = 0; h < 2; h++) {
                        int32x4_t vi = tt ? vuzp2q_s32(s[pr][2 * h], s[pr][2 * h + 1]) : vuzp1q_s32(s[pr][2 * h], s[pr][2 * h + 1]);
                        float32x4_t v = vcvtq_f32_s32(vi);
                        if (q6) v = vfmsq_n_f32(v, vcvtq_f32_s32(mm[t][h]), 32.0f);
                        float32x4_t acc = vfmaq_n_f32(vld1q_f32(f[t] + 4 * h), vmulq_f32(v, h ? d1 : d0), dx);
                        if (q4) acc = vfmsq_n_f32(acc, vmulq_f32(vcvtq_f32_s32(mm[t][h]), h ? e1 : e0), dx);
                        vst1q_f32(f[t] + 4 * h, acc);
                    }
                }
            }
        }
    }
    if (nt == 1) { vst1q_f32(out, f1_0); vst1q_f32(out + 4, f1_1); }
    else memcpy(out, f, sizeof(float) * (size_t)nt * 8);
}

/* NEON-vectorized dequantize of 8 packed rows [8][n] for SME prefill */
static __attribute__((unused)) void p8_dequant8(uint32_t type, const uint8_t *w, int n, float *out8) {
    const int q6 = type == Q4_T_Q6_K, q5 = type == Q4_T_Q5_K, q4 = type == Q4_T_Q4_K || q5;
    const uint8x8_t m4 = vdup_n_u8(15), m3 = vdup_n_u8(3), m1 = vdup_n_u8(1);
    const int8x16_t nl = vld1q_s8(p8_nl);
    const int16x8_t c32 = vdupq_n_s16(32);
    for (int b = 0; b < n / 256; b++) {
        float d[8], dm[8] = { 0 };
        vst1q_f32(d, vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)w)));
        vst1q_f32(d + 4, vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)(w + 8))));
        if (q4) {
            vst1q_f32(dm, vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)(w + 16))));
            vst1q_f32(dm + 4, vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)(w + 24))));
        }
        w += q4 ? 32 : 16;
        for (int k = 0; k < 8; k++) {
            uint8_t sc[8], sc2[8] = { 0 }, mn[8] = { 0 };
            memcpy(sc, w, 8); w += 8;
            if (q6) { memcpy(sc2, w, 8); w += 8; }
            if (q4) { memcpy(mn, w, 8); w += 8; }
            for (int r = 0; r < 8; r++) {
                float *dst = out8 + (size_t)r * n + b * 256 + k * 32;
                const uint8_t *p = w + (r / 2) * 32 + (r & 1) * 8;
                const uint8x8_t p0 = vld1_u8(p), p1 = vld1_u8(p + 16);
                uint8x8_t c0 = vand_u8(p0, m4), c1 = vshr_n_u8(p0, 4);
                uint8x8_t c2 = vand_u8(p1, m4), c3 = vshr_n_u8(p1, 4);
                if (q6) {
                    const uint8x8_t h = vld1_u8(w + 128 + (r / 2) * 16 + (r & 1) * 8);
                    const int16x8_t q0 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vorr_u8(c0, vshl_n_u8(vand_u8(h, m3), 4)))), c32);
                    const int16x8_t q1 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vorr_u8(c1, vshl_n_u8(vand_u8(vshr_n_u8(h, 2), m3), 4)))), c32);
                    const int16x8_t q2 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vorr_u8(c2, vshl_n_u8(vand_u8(vshr_n_u8(h, 4), m3), 4)))), c32);
                    const int16x8_t q3 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vorr_u8(c3, vshl_n_u8(vshr_n_u8(h, 6), 4)))), c32);
                    const float s0 = d[r] * (int8_t)sc[r], s1 = d[r] * (int8_t)sc2[r];
                    vst1q_f32(dst,      vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0))),  s0));
                    vst1q_f32(dst + 4,  vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(q0)),           s0));
                    vst1q_f32(dst + 8,  vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1))),  s0));
                    vst1q_f32(dst + 12, vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(q1)),           s0));
                    vst1q_f32(dst + 16, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q2))),  s1));
                    vst1q_f32(dst + 20, vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(q2)),           s1));
                    vst1q_f32(dst + 24, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q3))),  s1));
                    vst1q_f32(dst + 28, vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(q3)),           s1));
                } else if (q4) {
                    if (q5) {
                        uint8x8_t hh = vld1_u8(w + 128 + (r / 2) * 8);
                        if (r & 1) hh = vshr_n_u8(hh, 4);
                        c0 = vorr_u8(c0, vshl_n_u8(vand_u8(hh, m1), 4));
                        c1 = vorr_u8(c1, vshl_n_u8(vand_u8(vshr_n_u8(hh, 1), m1), 4));
                        c2 = vorr_u8(c2, vshl_n_u8(vand_u8(vshr_n_u8(hh, 2), m1), 4));
                        c3 = vorr_u8(c3, vshl_n_u8(vand_u8(vshr_n_u8(hh, 3), m1), 4));
                    }
                    const float s0 = d[r] * sc[r];
                    const float32x4_t nm = vdupq_n_f32(-(dm[r] * mn[r]));
                    const uint16x8_t q0 = vmovl_u8(c0), q1 = vmovl_u8(c1), q2 = vmovl_u8(c2), q3 = vmovl_u8(c3);
                    vst1q_f32(dst,      vfmaq_n_f32(nm, vcvtq_f32_u32(vmovl_u16(vget_low_u16(q0))),  s0));
                    vst1q_f32(dst + 4,  vfmaq_n_f32(nm, vcvtq_f32_u32(vmovl_high_u16(q0)),           s0));
                    vst1q_f32(dst + 8,  vfmaq_n_f32(nm, vcvtq_f32_u32(vmovl_u16(vget_low_u16(q1))),  s0));
                    vst1q_f32(dst + 12, vfmaq_n_f32(nm, vcvtq_f32_u32(vmovl_high_u16(q1)),           s0));
                    vst1q_f32(dst + 16, vfmaq_n_f32(nm, vcvtq_f32_u32(vmovl_u16(vget_low_u16(q2))),  s0));
                    vst1q_f32(dst + 20, vfmaq_n_f32(nm, vcvtq_f32_u32(vmovl_high_u16(q2)),           s0));
                    vst1q_f32(dst + 24, vfmaq_n_f32(nm, vcvtq_f32_u32(vmovl_u16(vget_low_u16(q3))),  s0));
                    vst1q_f32(dst + 28, vfmaq_n_f32(nm, vcvtq_f32_u32(vmovl_high_u16(q3)),           s0));
                } else {
                    const float s0 = d[r] * (int8_t)sc[r];
                    const int16x8_t q0 = vmovl_s8(vqtbl1_s8(nl, c0)), q1 = vmovl_s8(vqtbl1_s8(nl, c1));
                    const int16x8_t q2 = vmovl_s8(vqtbl1_s8(nl, c2)), q3 = vmovl_s8(vqtbl1_s8(nl, c3));
                    vst1q_f32(dst,      vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0))),  s0));
                    vst1q_f32(dst + 4,  vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(q0)),           s0));
                    vst1q_f32(dst + 8,  vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1))),  s0));
                    vst1q_f32(dst + 12, vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(q1)),           s0));
                    vst1q_f32(dst + 16, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q2))),  s0));
                    vst1q_f32(dst + 20, vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(q2)),           s0));
                    vst1q_f32(dst + 24, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q3))),  s0));
                    vst1q_f32(dst + 28, vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(q3)),           s0));
                }
            }
            w += q6 ? 192 : q5 ? 160 : 128;
        }
    }
}

#define P8_FN(NAME, TYPE) static void NAME(const uint8_t *w, const p8_act *a, int nt, int n, float *out) { \
    if (nt == 1) p8_run(TYPE, w, a, 1, n, out); else if (nt == 2) p8_run(TYPE, w, a, 2, n, out); else if (nt == 3) p8_run(TYPE, w, a, 3, n, out); else p8_run(TYPE, w, a, 4, n, out); }
#define P8_I8_FN(NAME, TYPE) static void NAME(const uint8_t *w, const p8_i8_batch *a, int t0, int nt, int n, float *out) { \
    switch (nt) { \
    case 1: p8_run_i8(TYPE, w, a, t0, 1, n, out); break; case 2: p8_run_i8(TYPE, w, a, t0, 2, n, out); break; \
    case 3: p8_run_i8(TYPE, w, a, t0, 3, n, out); break; case 4: p8_run_i8(TYPE, w, a, t0, 4, n, out); break; \
    case 5: p8_run_i8(TYPE, w, a, t0, 5, n, out); break; case 6: p8_run_i8(TYPE, w, a, t0, 6, n, out); break; \
    case 7: p8_run_i8(TYPE, w, a, t0, 7, n, out); break; default: p8_run_i8(TYPE, w, a, t0, 8, n, out); break; } }
P8_FN(p8_q4_k, Q4_T_Q4_K)
P8_FN(p8_q5_k, Q4_T_Q5_K)
P8_FN(p8_q6_k, Q4_T_Q6_K)
P8_FN(p8_iq4_xs, Q4_T_IQ4_XS)
P8_I8_FN(p8_i8_q4_k, Q4_T_Q4_K)
P8_I8_FN(p8_i8_q5_k, Q4_T_Q5_K)
P8_I8_FN(p8_i8_q6_k, Q4_T_Q6_K)
P8_I8_FN(p8_i8_iq4_xs, Q4_T_IQ4_XS)
static __attribute__((unused)) p8_fn p8_for(uint32_t type) { return type == Q4_T_Q4_K ? p8_q4_k : type == Q4_T_Q5_K ? p8_q5_k : type == Q4_T_Q6_K ? p8_q6_k : type == Q4_T_IQ4_XS ? p8_iq4_xs : NULL; }
static __attribute__((unused)) p8_i8_fn p8_i8_for(uint32_t type) { return type == Q4_T_Q4_K ? p8_i8_q4_k : type == Q4_T_Q5_K ? p8_i8_q5_k : type == Q4_T_Q6_K ? p8_i8_q6_k : type == Q4_T_IQ4_XS ? p8_i8_iq4_xs : NULL; }
