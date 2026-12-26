/* bench_hl.c - single-token Q4_K/Q5_K SMMLA hl kernel A/B: engine kernel
 * (kq8_hl_body) vs a candidate with vectorized scale/min decode.
 * Build: clang -O3 -march=armv8.2-a+fp16+dotprod+i8mm -funroll-loops -Isrc \
 *            tools/bench_hl.c -lm -o tools/bench_hl
 * Usage: bench_hl [rows] [n_in] [iters]
 */
#include "../src/quant.c"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint8_t g_pre[64 * 1024];
static int g_pre_use;

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static uint32_t rng = 0x5d07cafeu;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return (rng >> 8) & 0xffffffu; }

static inline int32x4_t kq8_mm4(int32x4_t acc, const int8_t *a,
                                int8x16_t q0r0, int8x16_t q1r0,
                                int8x16_t q0r1, int8x16_t q1r1) {
    int64x2_t A0 = vreinterpretq_s64_s8(q0r0), B0 = vreinterpretq_s64_s8(q0r1);
    int64x2_t A1 = vreinterpretq_s64_s8(q1r0), B1 = vreinterpretq_s64_s8(q1r1);
    acc = vmmlaq_s32(acc, vld1q_s8(a),      vreinterpretq_s8_s64(vzip1q_s64(A0, B0)));
    acc = vmmlaq_s32(acc, vld1q_s8(a + 16), vreinterpretq_s8_s64(vzip2q_s64(A0, B0)));
    acc = vmmlaq_s32(acc, vld1q_s8(a + 32), vreinterpretq_s8_s64(vzip1q_s64(A1, B1)));
    acc = vmmlaq_s32(acc, vld1q_s8(a + 48), vreinterpretq_s8_s64(vzip2q_s64(A1, B1)));
    return acc;
}

static inline __attribute__((always_inline)) void
kq8_hl_old(const int q5, const uint8_t *w0, const uint8_t *w1,
            const int8_t *xhl, const float *dy, const float *bs,
            uint64_t n, float *out) {
    const uint8x16_t m15 = vdupq_n_u8(15);
    const size_t sbb = q5 ? 176 : 144;
    float32x4_t sv = vdupq_n_f32(0);
    float smin0 = 0.0f, smin1 = 0.0f;
    uint64_t nsb = n / QK_K;
    for (uint64_t i = 0; i < nsb; i++, xhl += 2 * QK_K, dy += 8, bs += 8) {
        float d0 = fp16_to_f32(ld16(w0)), dm0 = fp16_to_f32(ld16(w0 + 2));
        float d1 = fp16_to_f32(ld16(w1)), dm1 = fp16_to_f32(ld16(w1 + 2));
        uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
        for (int g = 0; g < 8; g++) {
            km_scale_min(g, w0 + 4, &sc0[g], &mn0[g]);
            km_scale_min(g, w1 + 4, &sc1[g], &mn1[g]);
        }
        float a0 = 0.0f, a1 = 0.0f;
        for (int g = 0; g < 8; g++) {
            a0 += (float)mn0[g] * bs[g];
            a1 += (float)mn1[g] * bs[g];
        }
        smin0 += dm0 * a0; smin1 += dm1 * a1;
        const uint8_t *q0 = w0 + (q5 ? 48 : 16), *q1 = w1 + (q5 ? 48 : 16);
        uint8x16_t h0a = vdupq_n_u8(0), h0b = h0a, h1a = h0a, h1b = h0a;
        if (q5) {
            h0a = vld1q_u8(w0 + 16); h0b = vld1q_u8(w0 + 32);
            h1a = vld1q_u8(w1 + 16); h1b = vld1q_u8(w1 + 32);
        }
        w0 += sbb; w1 += sbb;
        for (int j = 0; j < 4; j++) {
            int g0 = 2 * j, g1 = g0 + 1;
            uint8x16_t r0a = vld1q_u8(q0 + 32 * j), r0b = vld1q_u8(q0 + 32 * j + 16);
            uint8x16_t r1a = vld1q_u8(q1 + 32 * j), r1b = vld1q_u8(q1 + 32 * j + 16);
            uint8x16_t l0a = vandq_u8(r0a, m15), l0b = vandq_u8(r0b, m15);
            uint8x16_t l1a = vandq_u8(r1a, m15), l1b = vandq_u8(r1b, m15);
            uint8x16_t u0a = vshrq_n_u8(r0a, 4), u0b = vshrq_n_u8(r0b, 4);
            uint8x16_t u1a = vshrq_n_u8(r1a, 4), u1b = vshrq_n_u8(r1b, 4);
            if (q5) {
                l0a = vorrq_u8(l0a, q5_hi16(h0a, g0)); l0b = vorrq_u8(l0b, q5_hi16(h0b, g0));
                l1a = vorrq_u8(l1a, q5_hi16(h1a, g0)); l1b = vorrq_u8(l1b, q5_hi16(h1b, g0));
                u0a = vorrq_u8(u0a, q5_hi16(h0a, g1)); u0b = vorrq_u8(u0b, q5_hi16(h0b, g1));
                u1a = vorrq_u8(u1a, q5_hi16(h1a, g1)); u1b = vorrq_u8(u1b, q5_hi16(h1b, g1));
            }
            const int8_t *xa = xhl + 128 * j;
            int32x4_t accL = kq8_mm4(vdupq_n_s32(0), xa,
                vreinterpretq_s8_u8(l0a), vreinterpretq_s8_u8(l0b),
                vreinterpretq_s8_u8(l1a), vreinterpretq_s8_u8(l1b));
            int32x4_t accH = kq8_mm4(vdupq_n_s32(0), xa + 64,
                vreinterpretq_s8_u8(u0a), vreinterpretq_s8_u8(u0b),
                vreinterpretq_s8_u8(u1a), vreinterpretq_s8_u8(u1b));
            int32x4_t t = vcombine_s32(vget_low_s32(accL), vget_low_s32(accH));
            int32x4_t u = vcombine_s32(vget_high_s32(accL), vget_high_s32(accH));
            int32x4_t c = vaddq_s32(vshlq_n_s32(t, 7), u);
            float sc4[4] = { d0 * (float)sc0[g0] * dy[g0], d1 * (float)sc1[g0] * dy[g0],
                             d0 * (float)sc0[g1] * dy[g1], d1 * (float)sc1[g1] * dy[g1] };
            sv = vfmaq_f32(sv, vcvtq_f32_s32(c), vld1q_f32(sc4));
        }
    }
    out[0] = (vgetq_lane_f32(sv, 0) + vgetq_lane_f32(sv, 2)) - smin0;
    out[1] = (vgetq_lane_f32(sv, 1) + vgetq_lane_f32(sv, 3)) - smin1;
}


static inline __attribute__((always_inline)) void
hl_v2(const int q5, const uint8_t *w0, const uint8_t *w1,
      const int8_t *xhl, const float *dy, const float *bs,
      uint64_t n, float *out) {
    const uint8x16_t m15 = vdupq_n_u8(15);
    const size_t sbb = q5 ? 176 : 144;
    float32x4_t sv = vdupq_n_f32(0);
    float32x4_t mv0 = vdupq_n_f32(0), mv1 = vdupq_n_f32(0);
    uint64_t nsb = n / QK_K;
    for (uint64_t i = 0; i < nsb; i++, xhl += 2 * QK_K, dy += 8, bs += 8) {
        float d0 = fp16_to_f32(ld16(w0)), dm0 = fp16_to_f32(ld16(w0 + 2));
        float d1 = fp16_to_f32(ld16(w1)), dm1 = fp16_to_f32(ld16(w1 + 2));
        uint8x16_t U0, U1;
        if (g_pre_use) {
            /* pre-decoded scale/min vectors (repack experiment) */
            U0 = vld1q_u8(g_pre + 32 * i);
            U1 = vld1q_u8(g_pre + 32 * i + 16);
        } else {
            uint8_t u0[16], u1[16];
            km_unpack16(w0 + 4, u0);
            km_unpack16(w1 + 4, u1);
            U0 = vld1q_u8(u0); U1 = vld1q_u8(u1);
        }
        uint16x8_t s0w = vmovl_u8(vget_low_u8(U0)), m0w = vmovl_u8(vget_high_u8(U0));
        uint16x8_t s1w = vmovl_u8(vget_low_u8(U1)), m1w = vmovl_u8(vget_high_u8(U1));
        float32x4_t dyl = vld1q_f32(dy), dyh = vld1q_f32(dy + 4);
        float32x4_t bsl = vld1q_f32(bs), bsh = vld1q_f32(bs + 4);
        /* mins: dm * mn[g] * bs[g], per-lane accumulation */
        mv0 = vfmaq_f32(mv0, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(m0w))), dm0), bsl);
        mv0 = vfmaq_f32(mv0, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(m0w))), dm0), bsh);
        mv1 = vfmaq_f32(mv1, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(m1w))), dm1), bsl);
        mv1 = vfmaq_f32(mv1, vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(m1w))), dm1), bsh);
        /* scales: (d * sc[g]) * dy[g] */
        float32x4_t S0l = vmulq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(s0w))), d0), dyl);
        float32x4_t S0h = vmulq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(s0w))), d0), dyh);
        float32x4_t S1l = vmulq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(s1w))), d1), dyl);
        float32x4_t S1h = vmulq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(s1w))), d1), dyh);
        float32x4_t sc4v[4] = { vzip1q_f32(S0l, S1l), vzip2q_f32(S0l, S1l),
                                vzip1q_f32(S0h, S1h), vzip2q_f32(S0h, S1h) };
        const uint8_t *q0 = w0 + (q5 ? 48 : 16), *q1 = w1 + (q5 ? 48 : 16);
        uint8x16_t h0a = vdupq_n_u8(0), h0b = h0a, h1a = h0a, h1b = h0a;
        if (q5) {
            h0a = vld1q_u8(w0 + 16); h0b = vld1q_u8(w0 + 32);
            h1a = vld1q_u8(w1 + 16); h1b = vld1q_u8(w1 + 32);
        }
        w0 += sbb; w1 += sbb;
        /* zip the row pair on raw bytes (nibble masks are elementwise) */
        uint8x16_t hz[4] = { h0a, h0a, h0a, h0a };
        if (q5) {
#undef Z1
#define Z1(a, b) vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(a), vreinterpretq_u64_u8(b)))
#undef Z2
#define Z2(a, b) vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(a), vreinterpretq_u64_u8(b)))
            hz[0] = Z1(h0a, h1a); hz[1] = Z2(h0a, h1a); hz[2] = Z1(h0b, h1b); hz[3] = Z2(h0b, h1b);
        }
        for (int j = 0; j < 4; j++) {
            int g0 = 2 * j, g1 = g0 + 1;
            uint8x16_t r0a = vld1q_u8(q0 + 32 * j), r0b = vld1q_u8(q0 + 32 * j + 16);
            uint8x16_t r1a = vld1q_u8(q1 + 32 * j), r1b = vld1q_u8(q1 + 32 * j + 16);
            uint8x16_t z[4] = { Z1(r0a, r1a), Z2(r0a, r1a), Z1(r0b, r1b), Z2(r0b, r1b) };
            const int8_t *xa = xhl + 128 * j;
            int32x4_t accL = vdupq_n_s32(0), accH = vdupq_n_s32(0);
            for (int k = 0; k < 4; k++) {
                uint8x16_t lo = vandq_u8(z[k], m15), hi = vshrq_n_u8(z[k], 4);
                if (q5) { lo = vorrq_u8(lo, q5_hi16(hz[k], g0)); hi = vorrq_u8(hi, q5_hi16(hz[k], g1)); }
                accL = vmmlaq_s32(accL, vld1q_s8(xa + 16 * k), vreinterpretq_s8_u8(lo));
                accH = vmmlaq_s32(accH, vld1q_s8(xa + 64 + 16 * k), vreinterpretq_s8_u8(hi));
            }
            int32x4_t t = vcombine_s32(vget_low_s32(accL), vget_low_s32(accH));
            int32x4_t u = vcombine_s32(vget_high_s32(accL), vget_high_s32(accH));
            int32x4_t c = vaddq_s32(vshlq_n_s32(t, 7), u);
            sv = vfmaq_f32(sv, vcvtq_f32_s32(c), sc4v[j]);
        }
    }
    out[0] = (vgetq_lane_f32(sv, 0) + vgetq_lane_f32(sv, 2)) - vaddvq_f32(mv0);
    out[1] = (vgetq_lane_f32(sv, 1) + vgetq_lane_f32(sv, 3)) - vaddvq_f32(mv1);
}



static inline void km_unpack16_pair_bench(const uint8_t *q0, const uint8_t *q1,
                                    uint8x16_t *o0, uint8x16_t *o1) {
    uint32x4_t V0 = vreinterpretq_u32_u8(vld1q_u8(q0));
    uint32x4_t V1 = vreinterpretq_u32_u8(vld1q_u8(q1));
    const uint32x4_t k1 = vdupq_n_u32(0x3f3f3f3f);
    const uint32x4_t k2 = vdupq_n_u32(0x0f0f0f0f);
    const uint32x4_t k3 = vdupq_n_u32(0x03030303);
    uint32x4_t X = vtrn1q_u32(V0, V1);
    uint32x4_t Y = vtrn2q_u32(V0, V1);
    uint32x4_t P = vandq_u32(X, k1);
    uint32x4_t R = vandq_u32(Y, k1);
    uint32x4_t SH = vshlq_n_u32(vandq_u32(vshrq_n_u32(X, 6), k3), 4);
    uint32x4_t MH = vshlq_n_u32(vandq_u32(vshrq_n_u32(Y, 6), k3), 4);
    uint32x4_t T = vandq_u32(X, k2);
    uint32x4_t U = vandq_u32(vshrq_n_u32(X, 4), k2);
    uint32x4_t W1 = vorrq_u32(SH, vextq_u32(T, T, 2));
    uint32x4_t W3 = vorrq_u32(MH, vextq_u32(U, U, 2));
    uint32x4_t Z1 = vzip1q_u32(P, W1);
    uint32x4_t Z2 = vzip1q_u32(R, W3);
    *o0 = vreinterpretq_u8_u32(vcombine_u32(vget_low_u32(Z1), vget_low_u32(Z2)));
    *o1 = vreinterpretq_u8_u32(vcombine_u32(vget_high_u32(Z1), vget_high_u32(Z2)));
}

static inline __attribute__((always_inline)) void
kq8_hl_v3(const int q5, const uint8_t *w0, const uint8_t *w1,
          const int8_t *xhl, const float *dy, const float *bs,
          uint64_t n, float *out) {
    const uint8x16_t m15 = vdupq_n_u8(15);
    const size_t sbb = q5 ? 176 : 144;
    float32x4_t sv = vdupq_n_f32(0);
    float32x4_t mv0 = vdupq_n_f32(0), mv1 = vdupq_n_f32(0);
    uint64_t nsb = n / QK_K;
    for (uint64_t i = 0; i < nsb; i++, xhl += 2 * QK_K, dy += 8, bs += 8) {
        float d0 = fp16_to_f32(ld16(w0)), dm0 = fp16_to_f32(ld16(w0 + 2));
        float d1 = fp16_to_f32(ld16(w1)), dm1 = fp16_to_f32(ld16(w1 + 2));
        uint8x16_t U0, U1;
        km_unpack16_pair_bench(w0 + 4, w1 + 4, &U0, &U1);
        uint16x8_t s0w = vmovl_u8(vget_low_u8(U0)), m0w = vmovl_u8(vget_high_u8(U0));
        uint16x8_t s1w = vmovl_u8(vget_low_u8(U1)), m1w = vmovl_u8(vget_high_u8(U1));
        float32x4_t D0l = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(s0w))), d0);
        float32x4_t D0h = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(s0w))), d0);
        float32x4_t D1l = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(s1w))), d1);
        float32x4_t D1h = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(s1w))), d1);
        float32x4_t M0l = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(m0w))), dm0);
        float32x4_t M0h = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(m0w))), dm0);
        float32x4_t M1l = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(m1w))), dm1);
        float32x4_t M1h = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(m1w))), dm1);
        float32x4_t bl = vld1q_f32(bs), bh = vld1q_f32(bs + 4);
        mv0 = vfmaq_f32(vfmaq_f32(mv0, M0l, bl), M0h, bh);
        mv1 = vfmaq_f32(vfmaq_f32(mv1, M1l, bl), M1h, bh);
        float32x4_t yl = vld1q_f32(dy), yh = vld1q_f32(dy + 4);
        float32x4_t S0l = vmulq_f32(D0l, yl), S0h = vmulq_f32(D0h, yh);
        float32x4_t S1l = vmulq_f32(D1l, yl), S1h = vmulq_f32(D1h, yh);
        float32x4_t sc4v[4] = { vzip1q_f32(S0l, S1l), vzip2q_f32(S0l, S1l),
                                vzip1q_f32(S0h, S1h), vzip2q_f32(S0h, S1h) };
        const uint8_t *q0 = w0 + (q5 ? 48 : 16), *q1 = w1 + (q5 ? 48 : 16);
        uint8x16_t hz[4] = { m15, m15, m15, m15 };
        if (q5) {
            uint8x16_t h0a = vld1q_u8(w0 + 16), h0b = vld1q_u8(w0 + 32);
            uint8x16_t h1a = vld1q_u8(w1 + 16), h1b = vld1q_u8(w1 + 32);
            hz[0] = KZ1(h0a, h1a); hz[1] = KZ2(h0a, h1a);
            hz[2] = KZ1(h0b, h1b); hz[3] = KZ2(h0b, h1b);
        }
        w0 += sbb; w1 += sbb;
        for (int j = 0; j < 4; j++) {
            int g0 = 2 * j, g1 = g0 + 1;
            uint8x16_t r0a = vld1q_u8(q0 + 32 * j), r0b = vld1q_u8(q0 + 32 * j + 16);
            uint8x16_t r1a = vld1q_u8(q1 + 32 * j), r1b = vld1q_u8(q1 + 32 * j + 16);
            uint8x16_t z[4] = { KZ1(r0a, r1a), KZ2(r0a, r1a), KZ1(r0b, r1b), KZ2(r0b, r1b) };
            int8x16_t L[4], H[4];
            for (int k = 0; k < 4; k++) {
                uint8x16_t lo = vandq_u8(z[k], m15), hi = vshrq_n_u8(z[k], 4);
                if (q5) { lo = vorrq_u8(lo, q5_hi16(hz[k], g0)); hi = vorrq_u8(hi, q5_hi16(hz[k], g1)); }
                L[k] = vreinterpretq_s8_u8(lo); H[k] = vreinterpretq_s8_u8(hi);
            }
            const int8_t *xa = xhl + 128 * j;
            int32x4_t accL = vdupq_n_s32(0), accH = vdupq_n_s32(0);
            for (int k = 0; k < 4; k++) {
                accL = vmmlaq_s32(accL, vld1q_s8(xa + 16 * k), L[k]);
                accH = vmmlaq_s32(accH, vld1q_s8(xa + 64 + 16 * k), H[k]);
            }
            int32x4_t tt = vcombine_s32(vget_low_s32(accL), vget_low_s32(accH));
            int32x4_t uu = vcombine_s32(vget_high_s32(accL), vget_high_s32(accH));
            int32x4_t c = vaddq_s32(vshlq_n_s32(tt, 7), uu);
            sv = vfmaq_f32(sv, vcvtq_f32_s32(c), sc4v[j]);
        }
    }
    out[0] = (vgetq_lane_f32(sv, 0) + vgetq_lane_f32(sv, 2)) - vaddvq_f32(mv0);
    out[1] = (vgetq_lane_f32(sv, 1) + vgetq_lane_f32(sv, 3)) - vaddvq_f32(mv1);
}

/* 4-row candidate: same per-row arithmetic/order as kq8_hl_body (NT=1),
 * two row pairs share the xhl loads. */
static inline __attribute__((always_inline)) void
kq8_hl_v4(const int q5, const uint8_t *w0, const uint8_t *w1,
          const uint8_t *w2, const uint8_t *w3,
          const int8_t *xhl, const float *dy, const float *bs,
          uint64_t n, float *out) {
    const uint8x16_t m15 = vdupq_n_u8(15);
    const size_t sbb = q5 ? 176 : 144;
    float32x4_t sv0 = vdupq_n_f32(0), sv1 = vdupq_n_f32(0);
    float32x4_t mv00 = vdupq_n_f32(0), mv01 = vdupq_n_f32(0);
    float32x4_t mv10 = vdupq_n_f32(0), mv11 = vdupq_n_f32(0);
    uint64_t nsb = n / QK_K;
    for (uint64_t i = 0; i < nsb; i++, xhl += 2 * QK_K, dy += 8, bs += 8) {
        float d0 = fp16_to_f32(ld16(w0)), dm0 = fp16_to_f32(ld16(w0 + 2));
        float d1 = fp16_to_f32(ld16(w1)), dm1 = fp16_to_f32(ld16(w1 + 2));
        float d2 = fp16_to_f32(ld16(w2)), dm2 = fp16_to_f32(ld16(w2 + 2));
        float d3 = fp16_to_f32(ld16(w3)), dm3 = fp16_to_f32(ld16(w3 + 2));
        uint8_t u0[16], u1[16], u2[16], u3[16];
        km_unpack16(w0 + 4, u0); km_unpack16(w1 + 4, u1);
        km_unpack16(w2 + 4, u2); km_unpack16(w3 + 4, u3);
        uint8x16_t U0 = vld1q_u8(u0), U1 = vld1q_u8(u1);
        uint8x16_t U2 = vld1q_u8(u2), U3 = vld1q_u8(u3);
        uint16x8_t s0w = vmovl_u8(vget_low_u8(U0)), m0w = vmovl_u8(vget_high_u8(U0));
        uint16x8_t s1w = vmovl_u8(vget_low_u8(U1)), m1w = vmovl_u8(vget_high_u8(U1));
        uint16x8_t s2w = vmovl_u8(vget_low_u8(U2)), m2w = vmovl_u8(vget_high_u8(U2));
        uint16x8_t s3w = vmovl_u8(vget_low_u8(U3)), m3w = vmovl_u8(vget_high_u8(U3));
        float32x4_t D0l = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(s0w))), d0);
        float32x4_t D0h = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(s0w))), d0);
        float32x4_t D1l = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(s1w))), d1);
        float32x4_t D1h = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(s1w))), d1);
        float32x4_t D2l = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(s2w))), d2);
        float32x4_t D2h = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(s2w))), d2);
        float32x4_t D3l = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(s3w))), d3);
        float32x4_t D3h = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(s3w))), d3);
        float32x4_t M0l = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(m0w))), dm0);
        float32x4_t M0h = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(m0w))), dm0);
        float32x4_t M1l = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(m1w))), dm1);
        float32x4_t M1h = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(m1w))), dm1);
        float32x4_t M2l = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(m2w))), dm2);
        float32x4_t M2h = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(m2w))), dm2);
        float32x4_t M3l = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(m3w))), dm3);
        float32x4_t M3h = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(m3w))), dm3);
        float32x4_t bl = vld1q_f32(bs), bh = vld1q_f32(bs + 4);
        mv00 = vfmaq_f32(vfmaq_f32(mv00, M0l, bl), M0h, bh);
        mv01 = vfmaq_f32(vfmaq_f32(mv01, M1l, bl), M1h, bh);
        mv10 = vfmaq_f32(vfmaq_f32(mv10, M2l, bl), M2h, bh);
        mv11 = vfmaq_f32(vfmaq_f32(mv11, M3l, bl), M3h, bh);
        float32x4_t yl = vld1q_f32(dy), yh = vld1q_f32(dy + 4);
        float32x4_t S0l = vmulq_f32(D0l, yl), S0h = vmulq_f32(D0h, yh);
        float32x4_t S1l = vmulq_f32(D1l, yl), S1h = vmulq_f32(D1h, yh);
        float32x4_t S2l = vmulq_f32(D2l, yl), S2h = vmulq_f32(D2h, yh);
        float32x4_t S3l = vmulq_f32(D3l, yl), S3h = vmulq_f32(D3h, yh);
        float32x4_t sc0[4] = { vzip1q_f32(S0l, S1l), vzip2q_f32(S0l, S1l),
                               vzip1q_f32(S0h, S1h), vzip2q_f32(S0h, S1h) };
        float32x4_t sc1[4] = { vzip1q_f32(S2l, S3l), vzip2q_f32(S2l, S3l),
                               vzip1q_f32(S2h, S3h), vzip2q_f32(S2h, S3h) };
        const uint8_t *q0 = w0 + (q5 ? 48 : 16), *q1 = w1 + (q5 ? 48 : 16);
        const uint8_t *q2 = w2 + (q5 ? 48 : 16), *q3 = w3 + (q5 ? 48 : 16);
        uint8x16_t hz0[4] = { m15, m15, m15, m15 };
        uint8x16_t hz1[4] = { m15, m15, m15, m15 };
        if (q5) {
            uint8x16_t h0a = vld1q_u8(w0 + 16), h0b = vld1q_u8(w0 + 32);
            uint8x16_t h1a = vld1q_u8(w1 + 16), h1b = vld1q_u8(w1 + 32);
            uint8x16_t h2a = vld1q_u8(w2 + 16), h2b = vld1q_u8(w2 + 32);
            uint8x16_t h3a = vld1q_u8(w3 + 16), h3b = vld1q_u8(w3 + 32);
            hz0[0] = KZ1(h0a, h1a); hz0[1] = KZ2(h0a, h1a);
            hz0[2] = KZ1(h0b, h1b); hz0[3] = KZ2(h0b, h1b);
            hz1[0] = KZ1(h2a, h3a); hz1[1] = KZ2(h2a, h3a);
            hz1[2] = KZ1(h2b, h3b); hz1[3] = KZ2(h2b, h3b);
        }
        w0 += sbb; w1 += sbb; w2 += sbb; w3 += sbb;
        for (int j = 0; j < 4; j++) {
            int g0 = 2 * j, g1 = g0 + 1;
            uint8x16_t r0a = vld1q_u8(q0 + 32 * j), r0b = vld1q_u8(q0 + 32 * j + 16);
            uint8x16_t r1a = vld1q_u8(q1 + 32 * j), r1b = vld1q_u8(q1 + 32 * j + 16);
            uint8x16_t r2a = vld1q_u8(q2 + 32 * j), r2b = vld1q_u8(q2 + 32 * j + 16);
            uint8x16_t r3a = vld1q_u8(q3 + 32 * j), r3b = vld1q_u8(q3 + 32 * j + 16);
            uint8x16_t z0[4] = { KZ1(r0a, r1a), KZ2(r0a, r1a), KZ1(r0b, r1b), KZ2(r0b, r1b) };
            uint8x16_t z1[4] = { KZ1(r2a, r3a), KZ2(r2a, r3a), KZ1(r2b, r3b), KZ2(r2b, r3b) };
            const int8_t *xa = xhl + 128 * j;
            int32x4_t accL0 = vdupq_n_s32(0), accH0 = vdupq_n_s32(0);
            int32x4_t accL1 = vdupq_n_s32(0), accH1 = vdupq_n_s32(0);
            for (int k = 0; k < 4; k++) {
                uint8x16_t lo0 = vandq_u8(z0[k], m15), lo1 = vandq_u8(z1[k], m15);
                if (q5) {
                    lo0 = vorrq_u8(lo0, q5_hi16(hz0[k], g0));
                    lo1 = vorrq_u8(lo1, q5_hi16(hz1[k], g0));
                }
                int8x16_t xl = vld1q_s8(xa + 16 * k);
                accL0 = vmmlaq_s32(accL0, xl, vreinterpretq_s8_u8(lo0));
                accL1 = vmmlaq_s32(accL1, xl, vreinterpretq_s8_u8(lo1));
            }
            for (int k = 0; k < 4; k++) {
                uint8x16_t hi0 = vshrq_n_u8(z0[k], 4), hi1 = vshrq_n_u8(z1[k], 4);
                if (q5) {
                    hi0 = vorrq_u8(hi0, q5_hi16(hz0[k], g1));
                    hi1 = vorrq_u8(hi1, q5_hi16(hz1[k], g1));
                }
                int8x16_t xh = vld1q_s8(xa + 64 + 16 * k);
                accH0 = vmmlaq_s32(accH0, xh, vreinterpretq_s8_u8(hi0));
                accH1 = vmmlaq_s32(accH1, xh, vreinterpretq_s8_u8(hi1));
            }
            int32x4_t t0 = vcombine_s32(vget_low_s32(accL0), vget_low_s32(accH0));
            int32x4_t u0 = vcombine_s32(vget_high_s32(accL0), vget_high_s32(accH0));
            int32x4_t c0 = vaddq_s32(vshlq_n_s32(t0, 7), u0);
            sv0 = vfmaq_f32(sv0, vcvtq_f32_s32(c0), sc0[j]);
            int32x4_t t1 = vcombine_s32(vget_low_s32(accL1), vget_low_s32(accH1));
            int32x4_t u1 = vcombine_s32(vget_high_s32(accL1), vget_high_s32(accH1));
            int32x4_t c1 = vaddq_s32(vshlq_n_s32(t1, 7), u1);
            sv1 = vfmaq_f32(sv1, vcvtq_f32_s32(c1), sc1[j]);
        }
    }
    out[0] = (vgetq_lane_f32(sv0, 0) + vgetq_lane_f32(sv0, 2)) - vaddvq_f32(mv00);
    out[1] = (vgetq_lane_f32(sv0, 1) + vgetq_lane_f32(sv0, 3)) - vaddvq_f32(mv01);
    out[2] = (vgetq_lane_f32(sv1, 0) + vgetq_lane_f32(sv1, 2)) - vaddvq_f32(mv10);
    out[3] = (vgetq_lane_f32(sv1, 1) + vgetq_lane_f32(sv1, 3)) - vaddvq_f32(mv11);
}

static void fill_k(uint8_t *w, size_t bytes, int q5, uint64_t nsb_total) {
    for (size_t i = 0; i < bytes; i++) w[i] = (uint8_t) rnd();
    size_t sbb = q5 ? 176 : 144;
    for (uint64_t s = 0; s < nsb_total; s++) {
        uint8_t *p = w + s * sbb;
        uint16_t d = 0x2000 | (rnd() & 0x3ff), dm = 0x1c00 | (rnd() & 0x3ff); /* small positive halves */
        memcpy(p, &d, 2); memcpy(p + 2, &dm, 2);
    }
}

int main(int argc, char **argv) {
    uint64_t rows = argc > 1 ? strtoull(argv[1], 0, 10) : 1024;
    uint64_t n = argc > 2 ? strtoull(argv[2], 0, 10) : 2048;
    int iters = argc > 3 ? atoi(argv[3]) : 200;
    float *x = malloc(n * 4);
    for (uint64_t i = 0; i < n; i++) x[i] = ((float) rnd() / 16777216.0f - 0.5f) * 4.0f;
    int8_t *xhl = malloc(2 * n);
    float *dy = malloc(n / 32 * 4), *bs = malloc(n / 32 * 4);
    q4_quant_row_q8k_hl(x, xhl, dy, bs, n);
    for (int q5 = 0; q5 < 2; q5++) {
        size_t rb = (n / 256) * (q5 ? 176 : 144);
        uint8_t *w = malloc(rb * rows);
        fill_k(w, rb * rows, q5, rows * (n / 256));
        float *o1 = malloc(rows * 4), *o2 = malloc(rows * 4), *o4 = malloc(rows * 4);
        float *o0 = malloc(rows * 4);
        double best0 = 1e9, best1 = 1e9, best2 = 1e9, best4 = 1e9;
        for (int rep = 0; rep < 40; rep++) {
            double t0 = now();
            for (int it = 0; it < iters; it++)
                for (uint64_t r = 0; r < rows; r += 2)
                    kq8_hl_old(q5, w + r * rb, w + (r + 1) * rb, xhl, dy, bs, n, o0 + r);
            double ta = now();
            for (int it = 0; it < iters; it++)
                for (uint64_t r = 0; r < rows; r += 2)
                    q4_dot_2row_kq8_hl(q5 ? Q4_T_Q5_K : Q4_T_Q4_K, w + r * rb, w + (r + 1) * rb, xhl, dy, bs, n, o1 + r);
            double t1 = now();
            for (int it = 0; it < iters; it++)
                for (uint64_t r = 0; r < rows; r += 2)
                    hl_v2(q5, w + r * rb, w + (r + 1) * rb, xhl, dy, bs, n, o2 + r);
            double t2 = now();
            for (int it = 0; it < iters; it++)
                for (uint64_t r = 0; r + 1 < rows; r += 2)
                    kq8_hl_v3(q5, w + r * rb, w + (r + 1) * rb,
                              xhl, dy, bs, n, o4 + r);
            double t4 = now();
            if (ta - t0 < best0) best0 = ta - t0;
            if (t1 - ta < best1) best1 = t1 - ta;
            if (t2 - t1 < best2) best2 = t2 - t1;
            if (t4 - t2 < best4) best4 = t4 - t2;
        }
        double od = 0;
        for (uint64_t r = 0; r < rows; r++) { double q = fabs((double)o0[r] - o1[r]); if (q > od) od = q; }
        double maxrel = 0, maxabs = 0, ref = 0;
        for (uint64_t r = 0; r < rows; r++) {
            double dlt = fabs((double) o1[r] - o2[r]);
            if (dlt > maxabs) maxabs = dlt;
            if (fabs(o1[r]) > ref) ref = fabs(o1[r]);
        }
        maxrel = maxabs / (ref > 0 ? ref : 1);
        double v4max = 0;
        for (uint64_t r = 0; r + 1 < rows; r += 2)
            for (int k = 0; k < 2; k++) { double d = fabs((double)o4[r+k] - o1[r+k]); if (d > v4max) v4max = d; }
        /* pre-decoded scales: same body, U0/U1 loaded instead of unpacked */
        for (uint64_t i = 0; i < n / 256 && 32 * i + 32 <= sizeof g_pre; i++) {
            uint8_t a[16], b[16];
            km_unpack16(w + 4 + i * (q5 ? 176 : 144), a);
            km_unpack16(w + rb + 4 + i * (q5 ? 176 : 144), b);
            memcpy(g_pre + 32 * i, a, 16);
            memcpy(g_pre + 32 * i + 16, b, 16);
        }
        g_pre_use = 1;
        double best5 = 1e9;
        for (int rep = 0; rep < 40; rep++) {
            double tp = now();
            for (int it = 0; it < iters; it++)
                for (uint64_t r = 0; r + 1 < rows; r += 2)
                    hl_v2(q5, w + r * rb, w + (r + 1) * rb, xhl, dy, bs, n, o2 + r);
            double t5 = now() - tp;
            if (t5 < best5) best5 = t5;
        }
        g_pre_use = 0;
        double gb = (double) rb * rows * iters / 1e9;
        printf("%s rows=%llu n=%llu: old %.2f  engine %.2f (x%.2f)  benchv2 %.2f  v4 %.2f (x%.2f)  pre %.2f (x%.2f) GB/s | eng-v2 %.1e old-eng %.1e v4-eng %.1e\n",
               q5 ? "Q5_K" : "Q4_K", (unsigned long long) rows, (unsigned long long) n,
               gb / best0, gb / best1, best0 / best1, gb / best2, gb / best4, best2 / best4,
               gb / best5, best2 / best5, maxrel, od / (ref > 0 ? ref : 1), v4max);
        free(w); free(o1); free(o2); free(o4);
    }
    return 0;
}
