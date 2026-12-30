/* More GGUF weight formats: IQ4_XS, IQ4_NL, IQ2_S, Q2_0, Q6_K, Q8_0
 * (included at the end of quant.c, 2026-12-26, for Inkling 2 and Dory 2).
 *
 * One decoder per format turns 32 weights of two rows into four SMMLA
 * operands [w0 x8 | w1 x8] plus two scales per row (elements 0-15, 16-31);
 * the dot body is shared. Activations use the engine's int16 hi/lo split
 * (q4_quant_row_q8k_hl), so n only has to be a multiple of 32. */
#include "quant_iq2s.h"
#include "quant_iq3.h"

typedef struct { int8x16_t w[4]; float s[4]; } q4x_dec;   /* s: r0a r1a r0b r1b */

static const int8_t iq4_lut[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

static inline __attribute__((always_inline)) void q4x_zip(int8x16_t a0, int8x16_t a1, int8x16_t b0, int8x16_t b1, q4x_dec *o) {
    /* a: elements 0-15, b: 16-31; suffix = row */
    o->w[0] = vcombine_s8(vget_low_s8(a0), vget_low_s8(a1));
    o->w[1] = vcombine_s8(vget_high_s8(a0), vget_high_s8(a1));
    o->w[2] = vcombine_s8(vget_low_s8(b0), vget_low_s8(b1));
    o->w[3] = vcombine_s8(vget_high_s8(b0), vget_high_s8(b1));
}
static inline __attribute__((always_inline)) void q4x_dec_iq4nib(const uint8_t *q0, const uint8_t *q1, q4x_dec *o) {
    const int8x16_t lut = vld1q_s8(iq4_lut);
    const uint8x16_t m = vdupq_n_u8(15), v0 = vld1q_u8(q0), v1 = vld1q_u8(q1);
    q4x_zip(vqtbl1q_s8(lut, vandq_u8(v0, m)), vqtbl1q_s8(lut, vandq_u8(v1, m)),
            vqtbl1q_s8(lut, vshrq_n_u8(v0, 4)), vqtbl1q_s8(lut, vshrq_n_u8(v1, 4)), o);
}
static inline __attribute__((always_inline)) void q4x_dec_iq4_xs(const uint8_t *w0, const uint8_t *w1, int ib, q4x_dec *o) {
    q4x_dec_iq4nib(w0 + 8 + 16 * ib, w1 + 8 + 16 * ib, o);
    int l0 = ((w0[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((ld16(w0 + 2) >> (2 * ib)) & 3) << 4);
    int l1 = ((w1[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((ld16(w1 + 2) >> (2 * ib)) & 3) << 4);
    o->s[0] = o->s[2] = fp16_to_f32(ld16(w0)) * (float)(l0 - 32);
    o->s[1] = o->s[3] = fp16_to_f32(ld16(w1)) * (float)(l1 - 32);
}
static inline __attribute__((always_inline)) void q4x_dec_iq4_nl(const uint8_t *w0, const uint8_t *w1, int ib, q4x_dec *o) {
    (void) ib;
    q4x_dec_iq4nib(w0 + 2, w1 + 2, o);
    o->s[0] = o->s[2] = fp16_to_f32(ld16(w0));
    o->s[1] = o->s[3] = fp16_to_f32(ld16(w1));
}
static inline __attribute__((always_inline)) int8x16_t q4x_iq2s16(const uint8_t *q0, const uint8_t *q1, unsigned h0, unsigned h1, int l) {
    /* group l of a 32-element block of both rows: magnitudes from the grid, one sign bit each */
    static const uint8_t bit[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
    uint64x2_t g = vcombine_u64(vcreate_u64(iq2s_grid_u64[q0[l] | ((h0 << (8 - 2 * l)) & 0x300)]),
                                vcreate_u64(iq2s_grid_u64[q1[l] | ((h1 << (8 - 2 * l)) & 0x300)]));
    uint8x16_t s = vcombine_u8(vdup_n_u8(q0[32 + l]), vdup_n_u8(q1[32 + l]));
    int8x16_t m = vreinterpretq_s8_u8(vtstq_u8(s, vcombine_u8(vld1_u8(bit), vld1_u8(bit))));
    return vsubq_s8(veorq_s8(vreinterpretq_s8_u64(g), m), m);
}
static inline __attribute__((always_inline)) void q4x_dec_iq2_s(const uint8_t *w0, const uint8_t *w1, int ib, q4x_dec *o) {
    const uint8_t *q0 = w0 + 2 + 4 * ib, *q1 = w1 + 2 + 4 * ib;
    unsigned h0 = w0[66 + ib], h1 = w1[66 + ib], s0 = w0[74 + ib], s1 = w1[74 + ib];
    for (int l = 0; l < 4; l++) o->w[l] = q4x_iq2s16(q0, q1, h0, h1, l);
    float d0 = fp16_to_f32(ld16(w0)), d1 = fp16_to_f32(ld16(w1));
    o->s[0] = d0 * iq2_sc16[s0 & 15]; o->s[2] = d0 * iq2_sc16[s0 >> 4];
    o->s[1] = d1 * iq2_sc16[s1 & 15]; o->s[3] = d1 * iq2_sc16[s1 >> 4];
}
static inline __attribute__((always_inline)) int8x16_t q4x_sign8x2(uint64_t g0, uint64_t g1, uint8_t s0, uint8_t s1) {
    static const uint8_t bit[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
    uint64x2_t g = vcombine_u64(vcreate_u64(g0), vcreate_u64(g1));
    uint8x16_t s = vcombine_u8(vdup_n_u8(s0), vdup_n_u8(s1));
    int8x16_t m = vreinterpretq_s8_u8(vtstq_u8(s, vcombine_u8(vld1_u8(bit), vld1_u8(bit))));
    return vsubq_s8(veorq_s8(vreinterpretq_s8_u64(g), m), m);
}
static inline __attribute__((always_inline)) void q4x_dec_iq3_xxs(const uint8_t *w0, const uint8_t *w1, int ib, q4x_dec *o) {
    const uint8_t *q0 = w0 + 2 + 8 * ib, *q1 = w1 + 2 + 8 * ib;
    const uint32_t a0 = ld32(w0 + 66 + 4 * ib), a1 = ld32(w1 + 66 + 4 * ib);
    for (int l = 0; l < 4; l++) {
        uint64_t g0 = (uint64_t)iq3xxs_grid_u32[q0[2 * l]] | ((uint64_t)iq3xxs_grid_u32[q0[2 * l + 1]] << 32);
        uint64_t g1 = (uint64_t)iq3xxs_grid_u32[q1[2 * l]] | ((uint64_t)iq3xxs_grid_u32[q1[2 * l + 1]] << 32);
        o->w[l] = q4x_sign8x2(g0, g1, ksigns_iq2xs[(a0 >> (7 * l)) & 127], ksigns_iq2xs[(a1 >> (7 * l)) & 127]);
    }
    o->s[0] = o->s[2] = fp16_to_f32(ld16(w0)) * (0.5f + (float)(a0 >> 28)) * 0.5f;
    o->s[1] = o->s[3] = fp16_to_f32(ld16(w1)) * (0.5f + (float)(a1 >> 28)) * 0.5f;
}
static inline __attribute__((always_inline)) void q4x_dec_iq3_s(const uint8_t *w0, const uint8_t *w1, int ib, q4x_dec *o) {
    const uint8_t *q0 = w0 + 2 + 8 * ib, *q1 = w1 + 2 + 8 * ib;
    const uint8_t *sg0 = w0 + 74 + 4 * ib, *sg1 = w1 + 74 + 4 * ib;
    const unsigned h0 = w0[66 + ib], h1 = w1[66 + ib];
    for (int l = 0; l < 4; l++) {
        uint64_t g0 = (uint64_t)iq3s_grid_u32[q0[2 * l] | ((h0 << (8 - 2 * l)) & 256)] |
                      ((uint64_t)iq3s_grid_u32[q0[2 * l + 1] | ((h0 << (7 - 2 * l)) & 256)] << 32);
        uint64_t g1 = (uint64_t)iq3s_grid_u32[q1[2 * l] | ((h1 << (8 - 2 * l)) & 256)] |
                      ((uint64_t)iq3s_grid_u32[q1[2 * l + 1] | ((h1 << (7 - 2 * l)) & 256)] << 32);
        o->w[l] = q4x_sign8x2(g0, g1, sg0[l], sg1[l]);
    }
    const unsigned s0 = (w0[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15;
    const unsigned s1 = (w1[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15;
    o->s[0] = o->s[2] = fp16_to_f32(ld16(w0)) * (float)(1 + 2 * s0);
    o->s[1] = o->s[3] = fp16_to_f32(ld16(w1)) * (float)(1 + 2 * s1);
}
static inline __attribute__((always_inline)) void q4x_unp2(const uint8_t *q, int8x16_t *a, int8x16_t *b) {
    static const uint8_t ia[16] = { 0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3 };
    static const int8_t sh[16] = { 0,-2,-4,-6,0,-2,-4,-6,0,-2,-4,-6,0,-2,-4,-6 };
    uint8x16_t v = vcombine_u8(vld1_u8(q), vdup_n_u8(0)), i = vld1q_u8(ia);
    int8x16_t s = vld1q_s8(sh), one = vdupq_n_s8(1);
    uint8x16_t m = vdupq_n_u8(3);
    *a = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshlq_u8(vqtbl1q_u8(v, i), s), m)), one);
    *b = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshlq_u8(vqtbl1q_u8(v, vaddq_u8(i, vdupq_n_u8(4))), s), m)), one);
}
static inline __attribute__((always_inline)) void q4x_dec_q2_0(const uint8_t *w0, const uint8_t *w1, int ib, q4x_dec *o) {
    int8x16_t a0, b0, a1, b1;
    q4x_unp2(w0 + 2 + 8 * ib, &a0, &b0);
    q4x_unp2(w1 + 2 + 8 * ib, &a1, &b1);
    q4x_zip(a0, a1, b0, b1, o);
    o->s[0] = o->s[2] = fp16_to_f32(ld16(w0));
    o->s[1] = o->s[3] = fp16_to_f32(ld16(w1));
}
static inline __attribute__((always_inline)) void q4x_unp6(const uint8_t *w, int ib, int8x16_t *a, int8x16_t *b) {
    const int g = ib & 3;
    const uint8_t *ql = w + 64 * (ib >> 2) + 32 * (g & 1), *qh = w + 128 + 32 * (ib >> 2);
    const int8x16_t ls = vdupq_n_s8(g >= 2 ? -4 : 0), hs = vdupq_n_s8((int8_t)(-2 * g));
    const uint8x16_t m4 = vdupq_n_u8(15), m2 = vdupq_n_u8(3);
    const int8x16_t c32 = vdupq_n_s8(32);
    uint8x16_t l0 = vandq_u8(vshlq_u8(vld1q_u8(ql), ls), m4), l1 = vandq_u8(vshlq_u8(vld1q_u8(ql + 16), ls), m4);
    uint8x16_t h0 = vandq_u8(vshlq_u8(vld1q_u8(qh), hs), m2), h1 = vandq_u8(vshlq_u8(vld1q_u8(qh + 16), hs), m2);
    *a = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(l0, vshlq_n_u8(h0, 4))), c32);
    *b = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(l1, vshlq_n_u8(h1, 4))), c32);
}
static inline __attribute__((always_inline)) void q4x_dec_q6_k(const uint8_t *w0, const uint8_t *w1, int ib, q4x_dec *o) {
    int8x16_t a0, b0, a1, b1;
    q4x_unp6(w0, ib, &a0, &b0);
    q4x_unp6(w1, ib, &a1, &b1);
    q4x_zip(a0, a1, b0, b1, o);
    float d0 = fp16_to_f32(ld16(w0 + 208)), d1 = fp16_to_f32(ld16(w1 + 208));
    const int8_t *s0 = (const int8_t *)w0 + 192 + 2 * ib, *s1 = (const int8_t *)w1 + 192 + 2 * ib;
    o->s[0] = d0 * s0[0]; o->s[2] = d0 * s0[1];
    o->s[1] = d1 * s1[0]; o->s[3] = d1 * s1[1];
}
static inline __attribute__((always_inline)) void q4x_dec_q8_0(const uint8_t *w0, const uint8_t *w1, int ib, q4x_dec *o) {
    (void) ib;
    const int8_t *q0 = (const int8_t *)w0 + 2, *q1 = (const int8_t *)w1 + 2;
    q4x_zip(vld1q_s8(q0), vld1q_s8(q1), vld1q_s8(q0 + 16), vld1q_s8(q1 + 16), o);
    o->s[0] = o->s[2] = fp16_to_f32(ld16(w0));
    o->s[1] = o->s[3] = fp16_to_f32(ld16(w1));
}

#define Q4X_BODY(NAME, DEC, NIB, BYTES)                                                             \
static inline __attribute__((always_inline)) void NAME(const int NT, const uint8_t *w0,             \
        const uint8_t *w1, const int8_t *const *xs, const float *const *dys, uint64_t n, float *out) { \
    float32x4_t sv[4];                                                                              \
    for (int t = 0; t < NT; t++) sv[t] = vdupq_n_f32(0);                                            \
    const uint64_t n32 = n / 32;                                                                    \
    for (uint64_t k = 0; k < n32; w0 += BYTES, w1 += BYTES)                                         \
        for (int ib = 0; ib < NIB && k < n32; ib++, k++) {                                          \
            q4x_dec d;                                                                              \
            DEC(w0, w1, ib, &d);                                                                    \
            const float32x4_t vs = vld1q_f32(d.s);                                                  \
            for (int t = 0; t < NT; t++) {                                                          \
                const int8_t *xa = xs[t] + 64 * k;                                                  \
                int32x4_t a = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), vld1q_s8(xa), d.w[0]),          \
                                         vld1q_s8(xa + 16), d.w[1]);                                \
                int32x4_t b = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), vld1q_s8(xa + 32), d.w[2]),     \
                                         vld1q_s8(xa + 48), d.w[3]);                                \
                int32x4_t hi = vcombine_s32(vget_low_s32(a), vget_low_s32(b));                      \
                int32x4_t lo = vcombine_s32(vget_high_s32(a), vget_high_s32(b));                    \
                sv[t] = vfmaq_f32(sv[t], vcvtq_f32_s32(vaddq_s32(vshlq_n_s32(hi, 7), lo)),          \
                                  vmulq_n_f32(vs, dys[t][k]));                                      \
            }                                                                                       \
        }                                                                                           \
    for (int t = 0; t < NT; t++) {                                                                  \
        out[2 * t]     = vgetq_lane_f32(sv[t], 0) + vgetq_lane_f32(sv[t], 2);                       \
        out[2 * t + 1] = vgetq_lane_f32(sv[t], 1) + vgetq_lane_f32(sv[t], 3);                       \
    }                                                                                               \
}                                                                                                   \
static void NAME##_mt(const uint8_t *w0, const uint8_t *w1, const int8_t *const *xs,                \
        const float *const *dys, const float *const *bss, uint64_t n, int nt, float *out) {         \
    (void) bss;                                                                                     \
    switch (nt) {                                                                                   \
    case 4: NAME(4, w0, w1, xs, dys, n, out); break;                                                \
    case 3: NAME(3, w0, w1, xs, dys, n, out); break;                                                \
    case 2: NAME(2, w0, w1, xs, dys, n, out); break;                                                \
    default: NAME(1, w0, w1, xs, dys, n, out); break;                                               \
    }                                                                                               \
}
Q4X_BODY(q4x_iq4_xs, q4x_dec_iq4_xs, 8, 136)
Q4X_BODY(q4x_iq4_nl, q4x_dec_iq4_nl, 1, 18)
Q4X_BODY(q4x_iq2_s,   q4x_dec_iq2_s,   8, 82)
Q4X_BODY(q4x_iq3_xxs, q4x_dec_iq3_xxs, 8, 98)
Q4X_BODY(q4x_iq3_s,   q4x_dec_iq3_s,   8, 110)
Q4X_BODY(q4x_q2_0,   q4x_dec_q2_0,   2, 18)
Q4X_BODY(q4x_q6_k,   q4x_dec_q6_k,   8, 210)
Q4X_BODY(q4x_q8_0,   q4x_dec_q8_0,   1, 34)

static void q4x_kq(uint32_t type, const uint8_t *w0, const uint8_t *w1, const int8_t *const *xs,
                   const float *const *dys, const float *const *bss, uint64_t n, int nt, float *out) {
    for (int t = 0; t < nt; t++)
        q4_dot_2row_kq8_hl(type, w0, w1, xs[t], dys[t], bss[t], n, out + 2 * t);
}
static void q4x_q4_k_mt(const uint8_t *w0, const uint8_t *w1, const int8_t *const *xs, const float *const *dys,
                        const float *const *bss, uint64_t n, int nt, float *out) {
    q4x_kq(Q4_T_Q4_K, w0, w1, xs, dys, bss, n, nt, out);
}
static void q4x_q5_k_mt(const uint8_t *w0, const uint8_t *w1, const int8_t *const *xs, const float *const *dys,
                        const float *const *bss, uint64_t n, int nt, float *out) {
    q4x_kq(Q4_T_Q5_K, w0, w1, xs, dys, bss, n, nt, out);
}

q4_hl_mt_fn q4_hl_mt_for(uint32_t type) {
    switch (type) {
    case Q4_T_IQ4_XS:  return q4x_iq4_xs_mt;
    case Q4_T_IQ4_NL:  return q4x_iq4_nl_mt;
    case Q4_T_IQ2_S:   return q4x_iq2_s_mt;
    case Q4_T_IQ3_XXS: return q4x_iq3_xxs_mt;
    case Q4_T_IQ3_S:   return q4x_iq3_s_mt;
    case Q4_T_Q2_0:    return q4x_q2_0_mt;
    case Q4_T_Q6_K:    return q4x_q6_k_mt;
    case Q4_T_Q8_0:    return q4x_q8_0_mt;
    case Q4_T_Q4_K:    return q4x_q4_k_mt;
    case Q4_T_Q5_K:    return q4x_q5_k_mt;
    case Q4_T_IQ1_S:   return q4_dot_2row_iq1_s_hl_mt;
    case Q4_T_IQ1_M:   return q4_dot_2row_iq1_m_hl_mt;
    case Q4_T_IQ2_XXS: return q4_dot_2row_iq2_xxs_hl_mt;
    case Q4_T_IQ2_XS:  return q4_dot_2row_iq2_xs_hl_mt;
    default:           return NULL;
    }
}

/* dequantize through the same decoders (row paired with itself) */
#define Q4X_DEQ(NAME, DEC, NIB, BYTES)                                               \
static void NAME(const uint8_t *p, float *y, uint64_t n) {                           \
    for (uint64_t k = 0; k < n / 32; p += BYTES)                                     \
        for (int ib = 0; ib < NIB && k < n / 32; ib++, k++, y += 32) {               \
            q4x_dec d;                                                               \
            DEC(p, p, ib, &d);                                                       \
            for (int l = 0; l < 4; l++) {                                            \
                int8_t v[16];                                                        \
                vst1q_s8(v, d.w[l]);                                                 \
                for (int j = 0; j < 8; j++) y[8 * l + j] = d.s[l & 2] * (float)v[j]; \
            }                                                                        \
        }                                                                            \
}
Q4X_DEQ(deq_iq4_xs, q4x_dec_iq4_xs, 8, 136)
Q4X_DEQ(deq_iq2_s,   q4x_dec_iq2_s,   8, 82)
Q4X_DEQ(deq_iq3_xxs, q4x_dec_iq3_xxs, 8, 98)
Q4X_DEQ(deq_iq3_s,   q4x_dec_iq3_s,   8, 110)
Q4X_DEQ(deq_q2_0,    q4x_dec_q2_0,    2, 18)
Q4X_DEQ(deq_q6_k,    q4x_dec_q6_k,    8, 210)
static void deq_more(uint32_t type, const uint8_t *p, float *y, uint64_t n) {
    switch (type) {
    case Q4_T_IQ4_XS:  deq_iq4_xs(p, y, n); break;
    case Q4_T_IQ2_S:   deq_iq2_s(p, y, n); break;
    case Q4_T_IQ3_XXS: deq_iq3_xxs(p, y, n); break;
    case Q4_T_IQ3_S:   deq_iq3_s(p, y, n); break;
    case Q4_T_Q2_0:    deq_q2_0(p, y, n); break;
    case Q4_T_Q6_K:    deq_q6_k(p, y, n); break;
    default: break;
    }
}
void q4_quant_row_q8_0(const float *x, uint8_t *o, uint64_t n) {
    for (uint64_t b = 0; b < n / 32; b++, x += 32, o += 34) {
        float m = 0;
        for (int i = 0; i < 32; i++) m = fmaxf(m, fabsf(x[i]));
        float d = m / 127.0f, id = d > 0 ? 1.0f / d : 0.0f;
        float16x4_t h = vcvt_f16_f32(vdupq_n_f32(d));
        vst1_lane_u16((uint16_t *)(void *)o, vreinterpret_u16_f16(h), 0);
        for (int i = 0; i < 32; i++) ((int8_t *)o)[2 + i] = (int8_t)lrintf(x[i] * id);
    }
}

/* ---- one row, one token (plain decode) ----
 * No two-row zip: whole registers of one row go straight into SDOT against
 * the planar hi/lo activation ([h0-15][l0-15][h16-31][l16-31] per 32
 * elements, q4_hl_to_planar), block scales decoded as vectors. IQ4_XS gains
 * 45%. Tried the same for IQ4_NL, Q2_0, Q8_0, IQ2_XS, IQ2_S, IQ2_XXS, IQ1_S
 * (2026-12-26): equal or slower than two rows, the grid lookups are the limit. */
void q4_hl_to_planar(int8_t *x, uint64_t n) {
    for (uint64_t k = 0; k < n / 16; k++, x += 32) {
        int64x2_t a = vreinterpretq_s64_s8(vld1q_s8(x)), b = vreinterpretq_s64_s8(vld1q_s8(x + 16));
        vst1q_s8(x, vreinterpretq_s8_s64(vuzp1q_s64(a, b))); vst1q_s8(x + 16, vreinterpretq_s8_s64(vuzp2q_s64(a, b)));
    }
}
#define Q1_INL static inline __attribute__((always_inline))
Q1_INL int32x4_t q1_dot2(int8x16_t a, int8x16_t b, const int8_t *x) {
    const int32x4_t z = vdupq_n_s32(0);
    return vaddq_s32(vshlq_n_s32(vdotq_s32(vdotq_s32(z, a, vld1q_s8(x)), b, vld1q_s8(x + 32)), 7),
                     vdotq_s32(vdotq_s32(z, a, vld1q_s8(x + 16)), b, vld1q_s8(x + 48)));
}
Q1_INL int32x4_t q1_red(int32x4_t a, int32x4_t b, int32x4_t c, int32x4_t d) { return vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d)); }

static float q1_iq4_xs(const uint8_t *w, const int8_t *x, const float *dy, const float *bs, uint64_t n) {
    (void) bs;
    static const int16_t sh[8] = { 0, -2, -4, -6, -8, -10, -12, -14 };
    const int8x16_t lut = vld1q_s8(iq4_lut); const uint8x16_t m = vdupq_n_u8(15);
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0;
    for (uint64_t i = 0; i < n / 256; i++, w += 136, x += 512, dy += 8) {
        uint8x8_t l = vreinterpret_u8_u32(vdup_n_u32(ld32(w + 4)));
        uint16x8_t ls = vmovl_u8(vzip1_u8(vand_u8(l, vdup_n_u8(15)), vshr_n_u8(l, 4)));
        uint16x8_t hs = vandq_u16(vshlq_u16(vdupq_n_u16(ld16(w + 2)), vld1q_s16(sh)), vdupq_n_u16(3));
        int16x8_t sc = vsubq_s16(vreinterpretq_s16_u16(vorrq_u16(ls, vshlq_n_u16(hs, 4))), vdupq_n_s16(32));
        const float d = fp16_to_f32(ld16(w));
        int32x4_t c[8];
        for (int ib = 0; ib < 8; ib++) {
            uint8x16_t v = vld1q_u8(w + 8 + 16 * ib);
            c[ib] = q1_dot2(vqtbl1q_s8(lut, vandq_u8(v, m)), vqtbl1q_s8(lut, vshrq_n_u8(v, 4)), x + 64 * ib);
        }
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(q1_red(c[0], c[1], c[2], c[3])), vmulq_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(sc))), d), vld1q_f32(dy)));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(q1_red(c[4], c[5], c[6], c[7])), vmulq_f32(vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(sc)), d), vld1q_f32(dy + 4)));
    }
    return vaddvq_f32(vaddq_f32(s0, s1));
}
q4_row1_fn q4_row1_for(uint32_t type) { return type == Q4_T_IQ4_XS ? q1_iq4_xs : NULL; }
