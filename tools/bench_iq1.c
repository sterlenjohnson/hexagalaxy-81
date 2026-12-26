/* bench_iq1.c - IQ1_S SMMLA hl kernel A/B: engine q4_dot_2row_iq1_s_hl vs a
 * candidate that builds the 32 grid indices of a superblock with NEON.
 * Build: clang -O3 -march=armv8.2-a+fp16+dotprod+i8mm -funroll-loops -Isrc \
 *            tools/bench_iq1.c -lm -o tools/bench_iq1
 * Usage: bench_iq1 [rows] [n_in] [iters]
 */
#include "../src/quant.c"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* 32 grid indices of one IQ1_S superblock: qs[k] | ((qh[k/4] >> 3*(k%4)) & 7) << 8 */
static inline void iq1_idx32(const uint8_t *qs, const uint8_t *qh, uint16_t *idx) {
    static const int16_t shv[8] = { 0, -3, -6, -9, 0, -3, -6, -9 };
    const int16x8_t sh = vld1q_s16(shv);
    const uint16x8_t m7 = vdupq_n_u16(7);
    uint16x8_t hq = vld1q_u16((const uint16_t *)qh);           /* qh[0..7] */
    for (int v = 0; v < 4; v++) {                                /* blocks 2v, 2v+1 */
        uint16x8_t h = vcombine_u16(vdup_n_u16(vgetq_lane_u16(hq, 0)), vdup_n_u16(0));
        switch (v) {
        case 0: h = vcombine_u16(vdup_laneq_u16(hq, 0), vdup_laneq_u16(hq, 1)); break;
        case 1: h = vcombine_u16(vdup_laneq_u16(hq, 2), vdup_laneq_u16(hq, 3)); break;
        case 2: h = vcombine_u16(vdup_laneq_u16(hq, 4), vdup_laneq_u16(hq, 5)); break;
        default: h = vcombine_u16(vdup_laneq_u16(hq, 6), vdup_laneq_u16(hq, 7)); break;
        }
        uint16x8_t hi = vshlq_n_u16(vandq_u16(vshlq_u16(h, sh), m7), 8);
        uint16x8_t lo = vmovl_u8(vld1_u8(qs + 8 * v));
        vst1q_u16(idx + 8 * v, vorrq_u16(lo, hi));
    }
}

static void iq1_v2(const uint8_t *w0, const uint8_t *w1,
                   const int8_t *xhl, const float *dy, const float *bs,
                   uint64_t n, float *out) {
    uint64_t nb = n / QK_K;
    float32x4_t sv = vdupq_n_f32(0);
    float sd0 = 0.0f, sd1 = 0.0f;
    for (uint64_t i = 0; i < nb; i++, w0 += 50, w1 += 50, xhl += 2 * QK_K,
             dy += 8, bs += 8) {
        float d0 = fp16_to_f32(ld16(w0)), d1 = fp16_to_f32(ld16(w1));
        const uint8_t *qh0 = w0 + 34, *qh1 = w1 + 34;
        uint16_t ix0[32], ix1[32];
        iq1_idx32(w0 + 2, qh0, ix0);
        iq1_idx32(w1 + 2, qh1, ix1);
        for (int ib = 0; ib < 8; ib += 2) {
            int32x4_t acc[2];
            float dl0[2], dl1[2];
            for (int u = 0; u < 2; u++) {
                int b = ib + u;
                uint16_t h0 = ld16(qh0 + 2 * b), h1 = ld16(qh1 + 2 * b);
                dl0[u] = d0 * (float)(2 * ((h0 >> 12) & 7) + 1);
                dl1[u] = d1 * (float)(2 * ((h1 >> 12) & 7) + 1);
                sd0 += dl0[u] * ((h0 & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA) * bs[b];
                sd1 += dl1[u] * ((h1 & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA) * bs[b];
                int32x4_t a = vdupq_n_s32(0);
                const int8_t *xa = xhl + 64 * b;
                for (int l = 0; l < 4; l++) {
                    int8x16_t wv = vcombine_s8(vld1_s8(iq1s_grid_bytes[ix0[4 * b + l]]),
                                               vld1_s8(iq1s_grid_bytes[ix1[4 * b + l]]));
                    a = vmmlaq_s32(a, vld1q_s8(xa + 16 * l), wv);
                }
                acc[u] = a;
            }
            int32x4_t t = vcombine_s32(vget_low_s32(acc[0]), vget_low_s32(acc[1]));
            int32x4_t v = vcombine_s32(vget_high_s32(acc[0]), vget_high_s32(acc[1]));
            int32x4_t c = vaddq_s32(vshlq_n_s32(t, 7), v);
            float s4[4] = { dl0[0] * dy[ib], dl1[0] * dy[ib],
                            dl0[1] * dy[ib + 1], dl1[1] * dy[ib + 1] };
            sv = vfmaq_f32(sv, vcvtq_f32_s32(c), vld1q_f32(s4));
        }
    }
    out[0] = (vgetq_lane_f32(sv, 0) + vgetq_lane_f32(sv, 2)) + sd0;
    out[1] = (vgetq_lane_f32(sv, 1) + vgetq_lane_f32(sv, 3)) + sd1;
}


static inline uint16x8_t iq1_idx8(const uint8_t *qs8, uint16x8_t hq, int v) {
    static const int16_t shv[8] = { 0, -3, -6, -9, 0, -3, -6, -9 };
    uint16x8_t h;
    switch (v) {
    case 0: h = vcombine_u16(vdup_laneq_u16(hq, 0), vdup_laneq_u16(hq, 1)); break;
    case 1: h = vcombine_u16(vdup_laneq_u16(hq, 2), vdup_laneq_u16(hq, 3)); break;
    case 2: h = vcombine_u16(vdup_laneq_u16(hq, 4), vdup_laneq_u16(hq, 5)); break;
    default: h = vcombine_u16(vdup_laneq_u16(hq, 6), vdup_laneq_u16(hq, 7)); break;
    }
    uint16x8_t hi = vshlq_n_u16(vandq_u16(vshlq_u16(h, vld1q_s16(shv)), vdupq_n_u16(7)), 8);
    return vorrq_u16(vmovl_u8(vld1_u8(qs8)), hi);
}
#define G1(ix, k) vld1_s8(iq1s_grid_bytes[vgetq_lane_u16(ix, k)])
static void iq1_v3(const uint8_t *w0, const uint8_t *w1,
                   const int8_t *xhl, const float *dy, const float *bs,
                   uint64_t n, float *out) {
    uint64_t nb = n / QK_K;
    float32x4_t sv = vdupq_n_f32(0);
    float sd0 = 0.0f, sd1 = 0.0f;
    for (uint64_t i = 0; i < nb; i++, w0 += 50, w1 += 50, xhl += 2 * QK_K,
             dy += 8, bs += 8) {
        float d0 = fp16_to_f32(ld16(w0)), d1 = fp16_to_f32(ld16(w1));
        const uint8_t *qh0 = w0 + 34, *qh1 = w1 + 34;
        uint16x8_t hq0 = vld1q_u16((const uint16_t *)qh0), hq1 = vld1q_u16((const uint16_t *)qh1);
        for (int v = 0; v < 4; v++) {
            int ib = 2 * v;
            uint16x8_t i0 = iq1_idx8(w0 + 2 + 8 * v, hq0, v);
            uint16x8_t i1 = iq1_idx8(w1 + 2 + 8 * v, hq1, v);
            float dl0[2], dl1[2];
            for (int u = 0; u < 2; u++) {
                int b = ib + u;
                uint16_t h0 = ld16(qh0 + 2 * b), h1 = ld16(qh1 + 2 * b);
                dl0[u] = d0 * (float)(2 * ((h0 >> 12) & 7) + 1);
                dl1[u] = d1 * (float)(2 * ((h1 >> 12) & 7) + 1);
                sd0 += dl0[u] * ((h0 & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA) * bs[b];
                sd1 += dl1[u] * ((h1 & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA) * bs[b];
            }
            const int8_t *xa = xhl + 64 * ib;
            int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
            a0 = vmmlaq_s32(a0, vld1q_s8(xa),       vcombine_s8(G1(i0, 0), G1(i1, 0)));
            a1 = vmmlaq_s32(a1, vld1q_s8(xa + 64),  vcombine_s8(G1(i0, 4), G1(i1, 4)));
            a0 = vmmlaq_s32(a0, vld1q_s8(xa + 16),  vcombine_s8(G1(i0, 1), G1(i1, 1)));
            a1 = vmmlaq_s32(a1, vld1q_s8(xa + 80),  vcombine_s8(G1(i0, 5), G1(i1, 5)));
            a0 = vmmlaq_s32(a0, vld1q_s8(xa + 32),  vcombine_s8(G1(i0, 2), G1(i1, 2)));
            a1 = vmmlaq_s32(a1, vld1q_s8(xa + 96),  vcombine_s8(G1(i0, 6), G1(i1, 6)));
            a0 = vmmlaq_s32(a0, vld1q_s8(xa + 48),  vcombine_s8(G1(i0, 3), G1(i1, 3)));
            a1 = vmmlaq_s32(a1, vld1q_s8(xa + 112), vcombine_s8(G1(i0, 7), G1(i1, 7)));
            int32x4_t t = vcombine_s32(vget_low_s32(a0), vget_low_s32(a1));
            int32x4_t vv = vcombine_s32(vget_high_s32(a0), vget_high_s32(a1));
            int32x4_t c = vaddq_s32(vshlq_n_s32(t, 7), vv);
            float s4[4] = { dl0[0] * dy[ib], dl1[0] * dy[ib],
                            dl0[1] * dy[ib + 1], dl1[1] * dy[ib + 1] };
            sv = vfmaq_f32(sv, vcvtq_f32_s32(c), vld1q_f32(s4));
        }
    }
    out[0] = (vgetq_lane_f32(sv, 0) + vgetq_lane_f32(sv, 2)) + sd0;
    out[1] = (vgetq_lane_f32(sv, 1) + vgetq_lane_f32(sv, 3)) + sd1;
}

int main(int argc, char **argv) {
    uint64_t rows = argc > 1 ? strtoull(argv[1], 0, 10) : 512;
    uint64_t n = argc > 2 ? strtoull(argv[2], 0, 10) : 2048;
    int iters = argc > 3 ? atoi(argv[3]) : 50;
    srand(7);
    float *x = malloc(n * 4);
    for (uint64_t i = 0; i < n; i++) x[i] = ((float) rand() / RAND_MAX - 0.5f) * 4.0f;
    int8_t *xhl = malloc(2 * n);
    float *dy = malloc(n / 32 * 4), *bs = malloc(n / 32 * 4);
    q4_quant_row_q8k_hl(x, xhl, dy, bs, n);
    size_t rb = (n / 256) * 50;
    uint8_t *w = malloc(rb * rows);
    for (size_t i = 0; i < rb * rows; i++) w[i] = (uint8_t) rand();
    for (uint64_t r = 0; r < rows; r++) for (uint64_t sb = 0; sb < n / 256; sb++) {
        uint16_t d = 0x2000 | (rand() & 0x3ff); memcpy(w + r * rb + sb * 50, &d, 2);
    }
    float *o1 = malloc(rows * 4), *o2 = malloc(rows * 4);
    double b1 = 1e9, b2 = 1e9;
    for (int rep = 0; rep < 30; rep++) {
        double t0 = now();
        for (int it = 0; it < iters; it++)
            for (uint64_t r = 0; r < rows; r += 2)
                q4_dot_2row_iq1_s_hl(w + r * rb, w + (r + 1) * rb, xhl, dy, bs, n, o1 + r);
        double t1 = now();
        for (int it = 0; it < iters; it++)
            for (uint64_t r = 0; r < rows; r += 2)
                iq1_v3(w + r * rb, w + (r + 1) * rb, xhl, dy, bs, n, o2 + r);
        double t2 = now();
        if (t1 - t0 < b1) b1 = t1 - t0;
        if (t2 - t1 < b2) b2 = t2 - t1;
    }
    double md = 0;
    for (uint64_t r = 0; r < rows; r++) { double q = fabs((double) o1[r] - o2[r]); if (q > md) md = q; }
    double gw = (double) rows * n * iters / 1e9;
    printf("IQ1_S rows=%llu n=%llu: engine %.2f Gw/s  v2 %.2f Gw/s (x%.2f) maxdiff %.1e\n",
           (unsigned long long) rows, (unsigned long long) n, gw / b1, gw / b2, b1 / b2, md);
    return 0;
}
