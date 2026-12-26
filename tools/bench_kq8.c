/* bench_kq8.c - kernel A/B for the Q4_K x int16 hi/lo (KQ8 int16) matvec
 * dot, isolated from model/session noise. Variants:
 *   f32   q4_dot_row (engine default)
 *   int8  q4_dot_row_kq8
 *   i16   q4_dot_row_kq8_i16 (current)
 *   i16c  integer-combined hi/lo (128*hi+lo in int32): one horizontal
 *         reduction per group instead of two; bit-identical to i16
 *   i16v  i16c + per-lane float accumulation, one reduction per row,
 *         scales unpacked once per superblock (summation order differs)
 * Build: clang -O3 -march=armv8.2-a+fp16+dotprod+i8mm -funroll-loops -Isrc \
 *            tools/bench_kq8.c -lm -o tools/bench_kq8
 * Usage: bench_kq8 [rows] [iters]
 */
#include "../src/quant.c"
#define HAVE_ENGINE_HL 1
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static uint32_t rng = 0x5d07cafeu;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return (rng >> 8) & 0xffffffu; }

/* i16c: bit-identical to q4_dot_row_kq8_i16 for Q4_K (|128*A+B| < 2^24, so
 * both the int32 combine and its single f32 conversion are exact). */
static float dot_i16c(const uint8_t *w, const int8_t *xh, const int8_t *xl,
                      const float *dy, const float *bs, uint64_t n) {
    const uint8_t m15 = 15;
    float s = 0.0f;
    uint64_t nsb = n / QK_K;
    for (uint64_t i = 0; i < nsb; i++, xh += QK_K, xl += QK_K, dy += 8, bs += 8) {
        float d = fp16_to_f32(ld16(w));
        float dmin = fp16_to_f32(ld16(w + 2));
        const uint8_t *scales = w + 4;
        const uint8_t *q = w + 16;
        w += 144;
        for (int j = 0; j < 4; j++) {
            const uint8_t *qb = q + 32 * j;
            uint8x16_t a0 = vld1q_u8(qb), a1 = vld1q_u8(qb + 16);
            for (int half = 0; half < 2; half++) {
                int g = 2 * j + half;
                uint8_t sc, mn;
                km_scale_min(g, scales, &sc, &mn);
                uint8x16_t q0, q1;
                if (half) { q0 = vshrq_n_u8(a0, 4); q1 = vshrq_n_u8(a1, 4); }
                else { q0 = vandq_u8(a0, vdupq_n_u8(m15)); q1 = vandq_u8(a1, vdupq_n_u8(m15)); }
                const int8_t *xg = xh + g * 32, *xgl = xl + g * 32;
                int32x4_t ah = vdotq_s32(vdotq_s32(vdupq_n_s32(0),
                        vreinterpretq_s8_u8(q0), vld1q_s8(xg)),
                        vreinterpretq_s8_u8(q1), vld1q_s8(xg + 16));
                int32x4_t al = vdotq_s32(vdotq_s32(vdupq_n_s32(0),
                        vreinterpretq_s8_u8(q0), vld1q_s8(xgl)),
                        vreinterpretq_s8_u8(q1), vld1q_s8(xgl + 16));
                float acc = (float)vaddvq_s32(vaddq_s32(vshlq_n_s32(ah, 7), al));
                s += (d * (float)sc * dy[g]) * acc - (dmin * (float)mn) * bs[g];
            }
        }
    }
    return s;
}

/* i16v: lo accumulates into the hi chain's accumulator after a 7-bit shift
 * per group; per-lane float accumulation, one reduction per row. */
static float dot_i16v(const uint8_t *w, const int8_t *xh, const int8_t *xl,
                      const float *dy, const float *bs, uint64_t n) {
    const uint8x16_t m15 = vdupq_n_u8(15);
    float32x4_t sv = vdupq_n_f32(0);
    float smin = 0.0f;
    uint64_t nsb = n / QK_K;
    for (uint64_t i = 0; i < nsb; i++, xh += QK_K, xl += QK_K, dy += 8, bs += 8) {
        float d = fp16_to_f32(ld16(w));
        float dmin = fp16_to_f32(ld16(w + 2));
        const uint8_t *scales = w + 4;
        const uint8_t *q = w + 16;
        w += 144;
        uint8_t sc[8], mn[8];
        for (int g = 0; g < 8; g++) km_scale_min(g, scales, &sc[g], &mn[g]);
        float mins = 0.0f;
        for (int g = 0; g < 8; g++) mins += (float)mn[g] * bs[g];
        smin += dmin * mins;
        for (int j = 0; j < 4; j++) {
            const uint8_t *qb = q + 32 * j;
            uint8x16_t a0 = vld1q_u8(qb), a1 = vld1q_u8(qb + 16);
            int8x16_t lo0 = vreinterpretq_s8_u8(vandq_u8(a0, m15));
            int8x16_t lo1 = vreinterpretq_s8_u8(vandq_u8(a1, m15));
            int8x16_t hi0 = vreinterpretq_s8_u8(vshrq_n_u8(a0, 4));
            int8x16_t hi1 = vreinterpretq_s8_u8(vshrq_n_u8(a1, 4));
            const int8_t *x0 = xh + 64 * j, *l0 = xl + 64 * j;
            int32x4_t h0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(x0)), lo1, vld1q_s8(x0 + 16));
            int32x4_t e0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo0, vld1q_s8(l0)), lo1, vld1q_s8(l0 + 16));
            int32x4_t h1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(x0 + 32)), hi1, vld1q_s8(x0 + 48));
            int32x4_t e1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), hi0, vld1q_s8(l0 + 32)), hi1, vld1q_s8(l0 + 48));
            int32x4_t c0 = vaddq_s32(vshlq_n_s32(h0, 7), e0);
            int32x4_t c1 = vaddq_s32(vshlq_n_s32(h1, 7), e1);
            int g0 = 2 * j, g1 = 2 * j + 1;
            sv = vfmaq_n_f32(sv, vcvtq_f32_s32(c0), d * (float)sc[g0] * dy[g0]);
            sv = vfmaq_n_f32(sv, vcvtq_f32_s32(c1), d * (float)sc[g1] * dy[g1]);
        }
    }
    return vaddvq_f32(sv) - smin;
}


/* i16mm: two weight rows per call via SMMLA. A = [xh(8) | xl(8)] rows,
 * B = [w0(8) | w1(8)] rows; one smmla = {xh.w0, xh.w1, xl.w0, xl.w1}. */
static void interleave_hl(const int8_t *xh, const int8_t *xl, int8_t *xhl, uint64_t n) {
    for (uint64_t c = 0; c < n / 8; c++) {
        memcpy(xhl + 16 * c, xh + 8 * c, 8);
        memcpy(xhl + 16 * c + 8, xl + 8 * c, 8);
    }
}
static inline int32x4_t mm4(int32x4_t acc, const int8_t *a, int8x16_t q0r0, int8x16_t q1r0,
                            int8x16_t q0r1, int8x16_t q1r1) {
    int64x2_t A0 = vreinterpretq_s64_s8(q0r0), B0 = vreinterpretq_s64_s8(q0r1);
    int64x2_t A1 = vreinterpretq_s64_s8(q1r0), B1 = vreinterpretq_s64_s8(q1r1);
    acc = vmmlaq_s32(acc, vld1q_s8(a),      vreinterpretq_s8_s64(vzip1q_s64(A0, B0)));
    acc = vmmlaq_s32(acc, vld1q_s8(a + 16), vreinterpretq_s8_s64(vzip2q_s64(A0, B0)));
    acc = vmmlaq_s32(acc, vld1q_s8(a + 32), vreinterpretq_s8_s64(vzip1q_s64(A1, B1)));
    acc = vmmlaq_s32(acc, vld1q_s8(a + 48), vreinterpretq_s8_s64(vzip2q_s64(A1, B1)));
    return acc;
}
static void dot_i16mm(const uint8_t *w0, const uint8_t *w1, const int8_t *xhl,
                      const float *dy, const float *bs, uint64_t n, float *out) {
    const uint8x16_t m15 = vdupq_n_u8(15);
    float32x4_t sv = vdupq_n_f32(0);
    float smin0 = 0.0f, smin1 = 0.0f;
    uint64_t nsb = n / QK_K;
    for (uint64_t i = 0; i < nsb; i++, xhl += 2 * QK_K, dy += 8, bs += 8) {
        float d0 = fp16_to_f32(ld16(w0)), dm0 = fp16_to_f32(ld16(w0 + 2));
        float d1 = fp16_to_f32(ld16(w1)), dm1 = fp16_to_f32(ld16(w1 + 2));
        uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
        for (int g = 0; g < 8; g++) { km_scale_min(g, w0 + 4, &sc0[g], &mn0[g]);
                                      km_scale_min(g, w1 + 4, &sc1[g], &mn1[g]); }
        float a0 = 0, a1 = 0;
        for (int g = 0; g < 8; g++) { a0 += (float)mn0[g] * bs[g]; a1 += (float)mn1[g] * bs[g]; }
        smin0 += dm0 * a0; smin1 += dm1 * a1;
        const uint8_t *q0 = w0 + 16, *q1 = w1 + 16;
        w0 += 144; w1 += 144;
        for (int j = 0; j < 4; j++) {
            uint8x16_t r0a = vld1q_u8(q0 + 32 * j), r0b = vld1q_u8(q0 + 32 * j + 16);
            uint8x16_t r1a = vld1q_u8(q1 + 32 * j), r1b = vld1q_u8(q1 + 32 * j + 16);
            const int8_t *xa = xhl + 128 * j;
            int32x4_t accL = mm4(vdupq_n_s32(0), xa,
                vreinterpretq_s8_u8(vandq_u8(r0a, m15)), vreinterpretq_s8_u8(vandq_u8(r0b, m15)),
                vreinterpretq_s8_u8(vandq_u8(r1a, m15)), vreinterpretq_s8_u8(vandq_u8(r1b, m15)));
            int32x4_t accH = mm4(vdupq_n_s32(0), xa + 64,
                vreinterpretq_s8_u8(vshrq_n_u8(r0a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(r0b, 4)),
                vreinterpretq_s8_u8(vshrq_n_u8(r1a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(r1b, 4)));
            int32x4_t t = vcombine_s32(vget_low_s32(accL), vget_low_s32(accH));
            int32x4_t u = vcombine_s32(vget_high_s32(accL), vget_high_s32(accH));
            int32x4_t c = vaddq_s32(vshlq_n_s32(t, 7), u);
            int g0 = 2 * j, g1 = g0 + 1;
            float sc4[4] = { d0 * (float)sc0[g0] * dy[g0], d1 * (float)sc1[g0] * dy[g0],
                             d0 * (float)sc0[g1] * dy[g1], d1 * (float)sc1[g1] * dy[g1] };
            sv = vfmaq_f32(sv, vcvtq_f32_s32(c), vld1q_f32(sc4));
        }
    }
    out[0] = vgetq_lane_f32(sv, 0) + vgetq_lane_f32(sv, 2) - smin0;
    out[1] = vgetq_lane_f32(sv, 1) + vgetq_lane_f32(sv, 3) - smin1;
}


/* engine kernel, 4 rows per call: two pairs share every xhl load */
static void dot_4row(const uint8_t *w, size_t rb, const int8_t *xhl, const float *dy,
                     const float *bs, uint64_t n, float *out) {
    q4_dot_2row_kq8_hl(Q4_T_Q4_K, w, w + rb, xhl, dy, bs, n, out);
    q4_dot_2row_kq8_hl(Q4_T_Q4_K, w + 2 * rb, w + 3 * rb, xhl, dy, bs, n, out + 2);
}


/* i16mm with register-built scale vectors (no stack round trip) and
 * scales unpacked once per superblock into float lanes */
static void dot_i16mm_r(const uint8_t *w0, const uint8_t *w1, const int8_t *xhl,
                        const float *dy, const float *bs, uint64_t n, float *out) {
    const uint8x16_t m15 = vdupq_n_u8(15);
    float32x4_t sv = vdupq_n_f32(0);
    float32x2_t smin = vdup_n_f32(0);
    uint64_t nsb = n / QK_K;
    for (uint64_t i = 0; i < nsb; i++, xhl += 2 * QK_K, dy += 8, bs += 8) {
        float d0 = fp16_to_f32(ld16(w0)), dm0 = fp16_to_f32(ld16(w0 + 2));
        float d1 = fp16_to_f32(ld16(w1)), dm1 = fp16_to_f32(ld16(w1 + 2));
        uint8_t sc0[8], mn0[8], sc1[8], mn1[8];
        for (int g = 0; g < 8; g++) { km_scale_min(g, w0 + 4, &sc0[g], &mn0[g]);
                                      km_scale_min(g, w1 + 4, &sc1[g], &mn1[g]); }
        /* mins: dot(mn, bs) per row via NEON on 8 lanes */
        float32x4_t b0 = vld1q_f32(bs), b1 = vld1q_f32(bs + 4);
        uint16x8_t m0v = vmovl_u8(vld1_u8(mn0)), m1v = vmovl_u8(vld1_u8(mn1));
        float a0 = vaddvq_f32(vfmaq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(m0v))), b0),
                                        vcvtq_f32_u32(vmovl_u16(vget_high_u16(m0v))), b1));
        float a1 = vaddvq_f32(vfmaq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(m1v))), b0),
                                        vcvtq_f32_u32(vmovl_u16(vget_high_u16(m1v))), b1));
        smin = vadd_f32(smin, (float32x2_t){ dm0 * a0, dm1 * a1 });
        /* interleave scales: [s0g, s1g] pairs for g = 0..7 -> 16 u8 */
        uint8x8x2_t z = vzip_u8(vld1_u8(sc0), vld1_u8(sc1));
        uint16x8_t zl = vmovl_u8(z.val[0]), zh = vmovl_u8(z.val[1]);
        float32x4_t dd = (float32x4_t){ d0, d1, d0, d1 };
        float32x4_t dyv0 = vld1q_f32(dy), dyv1 = vld1q_f32(dy + 4);
        /* per j: lanes {g0r0, g0r1, g1r0, g1r1} */
        float32x4_t S[4];
        S[0] = vmulq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(zl))), dd),
                         vzip1q_f32(vdupq_laneq_f32(dyv0, 0), vdupq_laneq_f32(dyv0, 1)));
        S[1] = vmulq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(zl))), dd),
                         vzip1q_f32(vdupq_laneq_f32(dyv0, 2), vdupq_laneq_f32(dyv0, 3)));
        S[2] = vmulq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(zh))), dd),
                         vzip1q_f32(vdupq_laneq_f32(dyv1, 0), vdupq_laneq_f32(dyv1, 1)));
        S[3] = vmulq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(zh))), dd),
                         vzip1q_f32(vdupq_laneq_f32(dyv1, 2), vdupq_laneq_f32(dyv1, 3)));
        const uint8_t *q0 = w0 + 16, *q1 = w1 + 16;
        w0 += 144; w1 += 144;
        for (int j = 0; j < 4; j++) {
            uint8x16_t r0a = vld1q_u8(q0 + 32 * j), r0b = vld1q_u8(q0 + 32 * j + 16);
            uint8x16_t r1a = vld1q_u8(q1 + 32 * j), r1b = vld1q_u8(q1 + 32 * j + 16);
            const int8_t *xa = xhl + 128 * j;
            int32x4_t accL = mm4(vdupq_n_s32(0), xa,
                vreinterpretq_s8_u8(vandq_u8(r0a, m15)), vreinterpretq_s8_u8(vandq_u8(r0b, m15)),
                vreinterpretq_s8_u8(vandq_u8(r1a, m15)), vreinterpretq_s8_u8(vandq_u8(r1b, m15)));
            int32x4_t accH = mm4(vdupq_n_s32(0), xa + 64,
                vreinterpretq_s8_u8(vshrq_n_u8(r0a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(r0b, 4)),
                vreinterpretq_s8_u8(vshrq_n_u8(r1a, 4)), vreinterpretq_s8_u8(vshrq_n_u8(r1b, 4)));
            int32x4_t t = vcombine_s32(vget_low_s32(accL), vget_low_s32(accH));
            int32x4_t u = vcombine_s32(vget_high_s32(accL), vget_high_s32(accH));
            int32x4_t c = vaddq_s32(vshlq_n_s32(t, 7), u);
            sv = vfmaq_f32(sv, vcvtq_f32_s32(c), S[j]);
        }
    }
    out[0] = vgetq_lane_f32(sv, 0) + vgetq_lane_f32(sv, 2) - vget_lane_f32(smin, 0);
    out[1] = vgetq_lane_f32(sv, 1) + vgetq_lane_f32(sv, 3) - vget_lane_f32(smin, 1);
}

static void fill_q4k(uint8_t *w, uint64_t rows, uint64_t n) {
    static const uint16_t pats[] = { 0x2000, 0x2400, 0x1C00, 0x2200 };
    size_t rb = q4_row_bytes(Q4_T_Q4_K, n);
    for (uint64_t r = 0; r < rows; r++) {
        uint8_t *p = w + r * rb;
        for (uint64_t b = 0; b < n / QK_K; b++, p += 144) {
            for (int i = 0; i < 144; i++) p[i] = (uint8_t)rnd();
            uint16_t d = pats[rnd() % 4], dm = pats[rnd() % 4];
            memcpy(p, &d, 2); memcpy(p + 2, &dm, 2);
        }
    }
}

int main(int argc, char **argv) {
    uint64_t n = 2048;
    uint64_t rows = argc > 1 ? strtoull(argv[1], 0, 10) : 4096;
    int iters = argc > 2 ? atoi(argv[2]) : 20;
    size_t rb = q4_row_bytes(Q4_T_Q4_K, n);
    uint8_t *w = (uint8_t *)malloc(rb * rows);
    fill_q4k(w, rows, n);
    float *x = (float *)malloc(4 * n);
    for (uint64_t i = 0; i < n; i++) x[i] = ((float)rnd() / 16777216.0f - 0.5f) * ((i % 61) ? 1.0f : 8.0f);
    int8_t *xq = malloc(n), *xh = malloc(n), *xl = malloc(n);
    float *dy = malloc(4 * (n / 32)), *bs = malloc(4 * (n / 32));
    float *dy8 = malloc(4 * (n / 32)), *bs8 = malloc(4 * (n / 32));
    float *y[8];
    for (int k = 0; k < 8; k++) y[k] = malloc(4 * rows);
    q4_quant_row_q8k(x, xq, dy8, bs8, n);
    q4_quant_row_q8k_i16(x, xh, xl, dy, bs, n);
    const char *nm[8] = { "f32", "int8", "i16", "i16c", "i16v", "i16mm", "engine", "mm_r" };
    double best[8] = { 1e9, 1e9, 1e9, 1e9, 1e9, 1e9, 1e9, 1e9 };
    int8_t *xhl = malloc(2 * n); interleave_hl(xh, xl, xhl, n);
    for (int it = 0; it < iters; it++) {
        for (int k = 0; k < 8; k++) {
            double t0 = now();
            if (k == 7) {
                for (uint64_t r = 0; r + 1 < rows; r += 2)
                    dot_i16mm_r(w + r * rb, w + (r + 1) * rb, xhl, dy, bs, n, &y[7][r]);
                double dt = now() - t0; if (dt < best[k]) best[k] = dt; continue;
            }
            if (k == 6) {
                for (uint64_t r = 0; r + 1 < rows; r += 2)
                    q4_dot_2row_kq8_hl(Q4_T_Q4_K, w + r * rb, w + (r + 1) * rb, xhl, dy, bs, n, &y[6][r]);
                double dt = now() - t0; if (dt < best[k]) best[k] = dt; continue;
            }
            if (k == 5) {
                for (uint64_t r = 0; r + 1 < rows; r += 2)
                    dot_i16mm(w + r * rb, w + (r + 1) * rb, xhl, dy, bs, n, &y[5][r]);
                double dt = now() - t0; if (dt < best[k]) best[k] = dt; continue;
            }
            for (uint64_t r = 0; r < rows; r++) {
                const uint8_t *p = w + r * rb;
                float v;
                switch (k) {
                case 0: v = q4_dot_row(Q4_T_Q4_K, p, x, n); break;
                case 1: v = q4_dot_row_kq8(Q4_T_Q4_K, p, xq, dy8, bs8, n); break;
                case 2: v = q4_dot_row_kq8_i16(Q4_T_Q4_K, p, xh, xl, dy, bs, n); break;
                case 3: v = dot_i16c(p, xh, xl, dy, bs, n); break;
                default: v = dot_i16v(p, xh, xl, dy, bs, n); break;
                }
                y[k][r] = v;
            }
            double dt = now() - t0;
            if (dt < best[k]) best[k] = dt;
        }
    }
    double mb = rb * rows / 1e6;
    for (int k = 0; k < 8; k++) {
        double e = 0, s = 0, mx = 0; int ident = 1;
        for (uint64_t r = 0; r < rows; r++) {
            double dd = (double)y[k][r] - y[0][r];
            e += dd * dd; s += (double)y[0][r] * y[0][r];
            if (fabs(dd) > mx) mx = fabs(dd);
            if (y[k][r] != y[2][r]) ident = 0;
        }
        printf("%-5s %8.3f ms  %6.2f GB/s  rel-rms vs f32 %.2e  %s\n", nm[k],
               best[k] * 1e3, mb / best[k] / 1e3, sqrt(e / s),
               ident ? "(== i16 bitwise)" : "");
    }
    return 0;
}
