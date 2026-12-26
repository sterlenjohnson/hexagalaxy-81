/* bench_tern.c - IQ1_S experts repacked to ternary codes (grid values are
 * exactly {-1,0,+1}) so the SMMLA kernel needs no grid gathers.
 * Layout "t2" per row per 256-superblock: d (f16, 2B) | qh (16B, kept for
 * scale/delta bits) | 64B codes c = w+1 in 2 bits: chunk i (16B), byte b,
 * bits 2k hold weight 64i + 16k + b.
 * Compares engine q4_dot_2row_iq1_s_hl (must be bit-identical) and speed.
 * Build: clang -O3 -march=armv8.2-a+fp16+dotprod+i8mm -funroll-loops -Isrc \
 *            tools/bench_tern.c -lm -o tools/bench_tern
 */
#include "../src/quant.c"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

#define T2_SB 82
static void repack_t2(const uint8_t *src, uint8_t *dst, uint64_t n) {
    for (uint64_t s = 0; s < n / 256; s++, src += 50, dst += T2_SB) {
        memcpy(dst, src, 2);
        memcpy(dst + 2, src + 34, 16);
        uint8_t *c = dst + 18;
        memset(c, 0, 64);
        int8_t w[256];
        for (int ib = 0; ib < 8; ib++) {
            uint16_t h = ld16(src + 34 + 2 * ib);
            for (int l = 0; l < 4; l++) {
                unsigned idx = src[2 + 4 * ib + l] | (((h >> (3 * l)) & 7) << 8);
                memcpy(w + 32 * ib + 8 * l, iq1s_grid_bytes[idx], 8);
            }
        }
        for (int p = 0; p < 256; p++) {
            int i = p / 64, k = (p % 64) / 16, b = p % 16;
            c[16 * i + b] |= (uint8_t)((w[p] + 1) << (2 * k));
        }
    }
}

static void t2_2row(const uint8_t *w0, const uint8_t *w1, const int8_t *xhl,
                    const float *dy, const float *bs, uint64_t n, float *out) {
    const uint8x16_t m3 = vdupq_n_u8(3);
    const int8x16_t one = vdupq_n_s8(1);
    uint64_t nb = n / QK_K;
    float32x4_t sv = vdupq_n_f32(0);
    float sd0 = 0.0f, sd1 = 0.0f;
    for (uint64_t i = 0; i < nb; i++, w0 += T2_SB, w1 += T2_SB, xhl += 2 * QK_K,
             dy += 8, bs += 8) {
        float d0 = fp16_to_f32(ld16(w0)), d1 = fp16_to_f32(ld16(w1));
        const uint8_t *qh0 = w0 + 2, *qh1 = w1 + 2;
        const uint8_t *c0 = w0 + 18, *c1 = w1 + 18;
        for (int ci = 0; ci < 4; ci++) {
            int ib = 2 * ci;
            uint8x16_t r0 = vld1q_u8(c0 + 16 * ci), r1 = vld1q_u8(c1 + 16 * ci);
            uint8x16_t z0 = KZ1(r0, r1), z1 = KZ2(r0, r1);
            const int8_t *xa = xhl + 128 * ci;   /* element 64*ci -> byte 2*64*ci */
            int32x4_t aA = vdupq_n_s32(0), aB = vdupq_n_s32(0);
            uint8x16_t ua[4] = { vandq_u8(z0, m3), vandq_u8(vshrq_n_u8(z0, 2), m3),
                                 vandq_u8(vshrq_n_u8(z0, 4), m3), vshrq_n_u8(z0, 6) };
            uint8x16_t ub[4] = { vandq_u8(z1, m3), vandq_u8(vshrq_n_u8(z1, 2), m3),
                                 vandq_u8(vshrq_n_u8(z1, 4), m3), vshrq_n_u8(z1, 6) };
            for (int k = 0; k < 4; k++) {
                int8x16_t wa = vsubq_s8(vreinterpretq_s8_u8(ua[k]), one);
                int8x16_t wb = vsubq_s8(vreinterpretq_s8_u8(ub[k]), one);
                /* positions 64ci+16k+0..7 and +8..15 */
                const int8_t *xk = xa + 32 * k;
                if (k < 2) {
                    aA = vmmlaq_s32(aA, vld1q_s8(xk), wa);
                    aA = vmmlaq_s32(aA, vld1q_s8(xk + 16), wb);
                } else {
                    aB = vmmlaq_s32(aB, vld1q_s8(xk), wa);
                    aB = vmmlaq_s32(aB, vld1q_s8(xk + 16), wb);
                }
            }
            float dl0[2], dl1[2];
            for (int u = 0; u < 2; u++) {
                int b = ib + u;
                uint16_t h0 = ld16(qh0 + 2 * b), h1 = ld16(qh1 + 2 * b);
                dl0[u] = d0 * (float)(2 * ((h0 >> 12) & 7) + 1);
                dl1[u] = d1 * (float)(2 * ((h1 >> 12) & 7) + 1);
                sd0 += dl0[u] * ((h0 & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA) * bs[b];
                sd1 += dl1[u] * ((h1 & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA) * bs[b];
            }
            int32x4_t t = vcombine_s32(vget_low_s32(aA), vget_low_s32(aB));
            int32x4_t v = vcombine_s32(vget_high_s32(aA), vget_high_s32(aB));
            int32x4_t c = vaddq_s32(vshlq_n_s32(t, 7), v);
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
    size_t rb = (n / 256) * 50, rt = (n / 256) * T2_SB;
    uint8_t *w = malloc(rb * rows), *wt = malloc(rt * rows);
    for (size_t i = 0; i < rb * rows; i++) w[i] = (uint8_t) rand();
    for (uint64_t r = 0; r < rows; r++) for (uint64_t sb = 0; sb < n / 256; sb++) {
        uint16_t d = 0x2000 | (rand() & 0x3ff); memcpy(w + r * rb + sb * 50, &d, 2);
    }
    for (uint64_t r = 0; r < rows; r++) repack_t2(w + r * rb, wt + r * rt, n);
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
                t2_2row(wt + r * rt, wt + (r + 1) * rt, xhl, dy, bs, n, o2 + r);
        double t2 = now();
        if (t1 - t0 < b1) b1 = t1 - t0;
        if (t2 - t1 < b2) b2 = t2 - t1;
    }
    double md = 0;
    for (uint64_t r = 0; r < rows; r++) { double q = fabs((double) o1[r] - o2[r]); if (q > md) md = q; }
    double gw = (double) rows * n * iters / 1e9;
    printf("rows=%llu n=%llu: IQ1_S %.2f Gw/s  t2 %.2f Gw/s (x%.2f) maxdiff %.1e  bytes/sb %d -> %d\n",
           (unsigned long long) rows, (unsigned long long) n, gw / b1, gw / b2, b1 / b2, md, 50, T2_SB);
    return 0;
}
