/* cost of per-32-block ZA readout for an int8 SMOPA K-quant kernel:
 * per block: 32 SMOPA (hi/lo x 2 row tiles, 8 k-steps) + 64 MOVA + combine,
 * convert, scale, accumulate. Compares against SMOPA-only. */
#include <arm_sme.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

__arm_locally_streaming __arm_new("za")
static float run(const int8_t *a, const int8_t *w, const float *sc, long nblk, int readout, float *acc) {
    svbool_t pb = svptrue_b8(), pw = svptrue_b32();
    for (long b = 0; b < nblk; b++) {
        const int8_t *ab = a + (b & 63) * 1024, *wb = w + (b & 63) * 2048;
        for (int k = 0; k < 8; k++) {
            svint8_t ah = svld1_s8(pb, ab + k * 128), al = svld1_s8(pb, ab + k * 128 + 64);
            svint8_t w0 = svld1_s8(pb, wb + k * 256), w1 = svld1_s8(pb, wb + k * 256 + 64);
            svmopa_za32_s8_m(0, pb, pb, ah, w0); svmopa_za32_s8_m(1, pb, pb, al, w0);
            svmopa_za32_s8_m(2, pb, pb, ah, w1); svmopa_za32_s8_m(3, pb, pb, al, w1);
        }
        if (readout == 1) {
            svfloat32_t s0 = svld1_f32(pw, sc + (b & 63) * 32), s1 = svld1_f32(pw, sc + (b & 63) * 32 + 16);
            for (int h = 0; h < 16; h++) {
                svint32_t hh = svread_hor_za32_s32_m(svdup_s32(0), pw, 0, h);
                svint32_t ll = svread_hor_za32_s32_m(svdup_s32(0), pw, 1, h);
                svint32_t c = svadd_s32_x(pw, svlsl_n_s32_x(pw, hh, 7), ll);
                svfloat32_t f = svcvt_f32_s32_x(pw, c);
                svfloat32_t x = svld1_f32(pw, acc + h * 32);
                svst1_f32(pw, acc + h * 32, svmla_f32_x(pw, x, f, s0));
                hh = svread_hor_za32_s32_m(svdup_s32(0), pw, 2, h);
                ll = svread_hor_za32_s32_m(svdup_s32(0), pw, 3, h);
                c = svadd_s32_x(pw, svlsl_n_s32_x(pw, hh, 7), ll);
                f = svcvt_f32_s32_x(pw, c);
                x = svld1_f32(pw, acc + h * 32 + 16);
                svst1_f32(pw, acc + h * 32 + 16, svmla_f32_x(pw, x, f, s1));
            }
            svzero_za();
        } else if (readout == 2) {
            svfloat32_t s0 = svld1_f32(pw, sc + (b & 63) * 32);
            svfloat32_t r0 = svdup_f32(0), r1 = svdup_f32(0);
            for (int h = 0; h < 16; h++) {
                svint32_t hh = svread_hor_za32_s32_m(svdup_s32(0), pw, 0, h);
                svint32_t ll = svread_hor_za32_s32_m(svdup_s32(0), pw, 1, h);
                r0 = svmla_f32_x(pw, r0, svcvt_f32_s32_x(pw, svadd_s32_x(pw, svlsl_n_s32_x(pw, hh, 7), ll)), s0);
                hh = svread_hor_za32_s32_m(svdup_s32(0), pw, 2, h);
                ll = svread_hor_za32_s32_m(svdup_s32(0), pw, 3, h);
                r1 = svmla_f32_x(pw, r1, svcvt_f32_s32_x(pw, svadd_s32_x(pw, svlsl_n_s32_x(pw, hh, 7), ll)), s0);
            }
            svst1_f32(pw, acc, svadd_f32_x(pw, svld1_f32(pw, acc), svadd_f32_x(pw, r0, r1)));
            svzero_za();
        } else if (readout == 3) {
            svzero_za();
        }
    }
    svint32_t r = svread_hor_za32_s32_m(svdup_s32(0), pw, 0, 0);
    return (float)svaddv_s32(pw, r) + acc[5];
}
int main(void) {
    int8_t *a = malloc(64 * 1024), *w = malloc(64 * 2048); float *sc = malloc(64 * 32 * 4), acc[512] = {0};
    for (int i = 0; i < 64 * 1024; i++) a[i] = (int8_t)(i * 7);
    for (int i = 0; i < 64 * 2048; i++) w[i] = (int8_t)(i % 31);
    for (int i = 0; i < 64 * 32; i++) sc[i] = 1e-6f * i;
    long n = 2000000;
    for (int ro = 0; ro < 4; ro++) {
        double t0 = now(); float r = run(a, w, sc, n, ro, acc); double dt = now() - t0;
        printf("readout=%d: %.1f ns/block, effective %.0f GMAC/s (16 tok x 32 rows x 32 k per block) chk %g\n",
               ro, dt / n * 1e9, 16.0 * 32 * 32 * n / dt / 1e9, r);
    }
    return 0;
}
