/* bench_iq2_signlut.c - IQ2_XXS signed-grid lookup A/B.
 *
 * The engine forms each signed weight group from a 2 KiB grid plus a sign
 * mask.  This benchmark precomputes the 256 KiB [grid][sign][8] table and
 * loads the signed group directly.  It is deliberately a benchmark first:
 * the larger table may lose to the smaller L1-resident tables.
 *
 * Build: clang -O3 -march=armv8.2-a+fp16+dotprod+i8mm -funroll-loops -Isrc \
 *          tools/bench_iq2_signlut.c -lm -o tools/bench_iq2_signlut
 * Usage: bench_iq2_signlut [rows] [n_in] [iters]
 */
#include "../src/quant.c"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int8_t iq2xxs_signed_lut[256][128][8];

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void iq2xxs_hl_lut(const uint8_t *w0, const uint8_t *w1,
                          const int8_t *xhl, const float *dy, const float *bs,
                          uint64_t n, float *out) {
    (void) bs;
    const uint8x16_t bp = vld1q_u8(iq2_bitpat);
    (void) bp;
    uint64_t nb = n / QK_K;
    float32x4_t sv = vdupq_n_f32(0);
    for (uint64_t i = 0; i < nb; i++, w0 += 66, w1 += 66, xhl += 2 * QK_K,
             dy += 8) {
        float d0 = fp16_to_f32(ld16(w0)), d1 = fp16_to_f32(ld16(w1));
        const uint8_t *q0 = w0 + 2, *q1 = w1 + 2;
        for (int ib = 0; ib < 8; ib += 2) {
            int32x4_t acc[2];
            float db0[2], db1[2];
            for (int u = 0; u < 2; u++) {
                int b = ib + u;
                const uint8_t *a0 = q0 + 8 * b, *a1 = q1 + 8 * b;
                uint32_t x0 = ld32(a0 + 4), x1 = ld32(a1 + 4);
                db0[u] = d0 * (0.5f + (float)(x0 >> 28)) * 0.25f;
                db1[u] = d1 * (0.5f + (float)(x1 >> 28)) * 0.25f;
                int32x4_t a = vdupq_n_s32(0);
                const int8_t *xa = xhl + 64 * b;
                for (int l = 0; l < 4; l++) {
                    unsigned s0 = (x0 >> (7 * l)) & 127;
                    unsigned s1 = (x1 >> (7 * l)) & 127;
                    int8x16_t wv = vcombine_s8(
                        vld1_s8(iq2xxs_signed_lut[a0[l]][s0]),
                        vld1_s8(iq2xxs_signed_lut[a1[l]][s1]));
                    a = vmmlaq_s32(a, vld1q_s8(xa + 16 * l), wv);
                }
                acc[u] = a;
            }
            int32x4_t t = vcombine_s32(vget_low_s32(acc[0]), vget_low_s32(acc[1]));
            int32x4_t v = vcombine_s32(vget_high_s32(acc[0]), vget_high_s32(acc[1]));
            int32x4_t c = vaddq_s32(vshlq_n_s32(t, 7), v);
            float s4[4] = { db0[0] * dy[ib], db1[0] * dy[ib],
                            db0[1] * dy[ib + 1], db1[1] * dy[ib + 1] };
            sv = vfmaq_f32(sv, vcvtq_f32_s32(c), vld1q_f32(s4));
        }
    }
    out[0] = vgetq_lane_f32(sv, 0) + vgetq_lane_f32(sv, 2);
    out[1] = vgetq_lane_f32(sv, 1) + vgetq_lane_f32(sv, 3);
}

int main(int argc, char **argv) {
    uint64_t rows = argc > 1 ? strtoull(argv[1], 0, 10) : 512;
    uint64_t n = argc > 2 ? strtoull(argv[2], 0, 10) : 2048;
    int iters = argc > 3 ? atoi(argv[3]) : 50;
    if (rows < 2 || (rows & 1) || n % 256) return 2;
    for (int g = 0; g < 256; g++)
        for (int s = 0; s < 128; s++)
            for (int j = 0; j < 8; j++) {
                int v = iq2xxs_grid_bytes[g][j];
                iq2xxs_signed_lut[g][s][j] = (ksigns_iq2xs[s] & (1u << j)) ? -v : v;
            }
    srand(7);
    float *x = malloc(n * 4);
    for (uint64_t i = 0; i < n; i++) x[i] = ((float)rand() / (float)RAND_MAX - 0.5f) * 4.0f;
    int8_t *xhl = malloc(2 * n);
    float *dy = malloc(n / 32 * 4), *bs = malloc(n / 32 * 4);
    q4_quant_row_q8k_hl(x, xhl, dy, bs, n);
    size_t rb = (n / 256) * 66;
    uint8_t *w = malloc(rb * rows);
    for (size_t i = 0; i < rb * rows; i++) w[i] = (uint8_t)rand();
    for (uint64_t r = 0; r < rows; r++)
        for (uint64_t sb = 0; sb < n / 256; sb++) {
            uint16_t d = 0x2000 | (rand() & 0x3ff);
            memcpy(w + r * rb + sb * 66, &d, 2);
        }
    float *o1 = malloc(rows * 4), *o2 = malloc(rows * 4);
    double b1 = 1e9, b2 = 1e9;
    for (int rep = 0; rep < 30; rep++) {
        double t0 = now();
        for (int it = 0; it < iters; it++)
            for (uint64_t r = 0; r < rows; r += 2)
                q4_dot_2row_iq2_xxs_hl(w + r * rb, w + (r + 1) * rb,
                                       xhl, dy, bs, n, o1 + r);
        double t1 = now();
        for (int it = 0; it < iters; it++)
            for (uint64_t r = 0; r < rows; r += 2)
                iq2xxs_hl_lut(w + r * rb, w + (r + 1) * rb,
                              xhl, dy, bs, n, o2 + r);
        double t2 = now();
        if (t1 - t0 < b1) b1 = t1 - t0;
        if (t2 - t1 < b2) b2 = t2 - t1;
    }
    size_t bad = 0;
    double md = 0;
    for (uint64_t r = 0; r < rows; r++) {
        for (int k = 0; k < 2; k++) {
            float a = o1[r + k], b = o2[r + k];
            if (memcmp(&a, &b, sizeof a) != 0) bad++;
            double q = fabs((double)a - (double)b);
            if (q > md) md = q;
        }
    }
    double gw = (double)rows * n * iters / 1e9;
    printf("IQ2_XXS rows=%llu n=%llu: engine %.2f Gw/s  signed-LUT %.2f Gw/s (x%.2f) maxdiff %.1e bad %zu\n",
           (unsigned long long)rows, (unsigned long long)n, gw / b1, gw / b2,
           b1 / b2, md, bad);
    free(o2); free(o1); free(w); free(bs); free(dy); free(xhl); free(x);
    return bad != 0;
}
