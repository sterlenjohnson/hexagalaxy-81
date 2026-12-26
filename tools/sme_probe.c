/* sme_probe.c - SME1 streaming vector length and outer-product throughput.
 * Build: clang -O3 -march=armv9-a+sme+sve2+i8mm tools/sme_probe.c -o tools/sme_probe
 * usage: sme_probe [i8|f16|f32|bf16] */
#include <arm_sme.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

__arm_locally_streaming
static uint64_t svl_bytes(void) { return svcntsb(); }

__arm_locally_streaming __arm_new("za")
static float loop(int mode, const void *a, const void *b, long iters) {
    svbool_t pg = svptrue_b8();
    float r = 0;
    svzero_za();
    if (mode == 0) {
        svint8_t va = svld1_s8(pg, a), vb = svld1_s8(pg, b), vc = svld1_s8(pg, (const int8_t *)a + 64), vd = svld1_s8(pg, (const int8_t *)b + 64);
        for (long i = 0; i < iters; i++) {
            svmopa_za32_s8_m(0, pg, pg, va, vb); svmopa_za32_s8_m(1, pg, pg, vc, vb);
            svmopa_za32_s8_m(2, pg, pg, va, vd); svmopa_za32_s8_m(3, pg, pg, vc, vd);
        }
    } else if (mode == 1) {
        svfloat16_t va = svld1_f16(pg, a), vb = svld1_f16(pg, b), vc = svld1_f16(pg, (const float16_t *)a + 32), vd = svld1_f16(pg, (const float16_t *)b + 32);
        for (long i = 0; i < iters; i++) {
            svmopa_za32_f16_m(0, pg, pg, va, vb); svmopa_za32_f16_m(1, pg, pg, vc, vb);
            svmopa_za32_f16_m(2, pg, pg, va, vd); svmopa_za32_f16_m(3, pg, pg, vc, vd);
        }
    } else if (mode == 2) {
        svbool_t p = svptrue_b32();
        svfloat32_t va = svld1_f32(p, a), vb = svld1_f32(p, b), vc = svld1_f32(p, (const float *)a + 16), vd = svld1_f32(p, (const float *)b + 16);
        for (long i = 0; i < iters; i++) {
            svmopa_za32_f32_m(0, p, p, va, vb); svmopa_za32_f32_m(1, p, p, vc, vb);
            svmopa_za32_f32_m(2, p, p, va, vd); svmopa_za32_f32_m(3, p, p, vc, vd);
        }
    } else {
        svbfloat16_t va = svld1_bf16(pg, a), vb = svld1_bf16(pg, b), vc = svld1_bf16(pg, (const bfloat16_t *)a + 32), vd = svld1_bf16(pg, (const bfloat16_t *)b + 32);
        for (long i = 0; i < iters; i++) {
            svmopa_za32_bf16_m(0, pg, pg, va, vb); svmopa_za32_bf16_m(1, pg, pg, vc, vb);
            svmopa_za32_bf16_m(2, pg, pg, va, vd); svmopa_za32_bf16_m(3, pg, pg, vc, vd);
        }
    }
    svfloat32_t z = svread_hor_za32_f32_m(svdup_f32(0), svptrue_b32(), 0, 0);
    r = svaddv_f32(svptrue_b32(), z);
    return r;
}

int main(int argc, char **argv) {
    static uint8_t a[512], b[512];
    for (int i = 0; i < 512; i++) { a[i] = (uint8_t)(i * 7 % 61); b[i] = (uint8_t)(i * 13 % 53); }
    const char *ms = argc > 1 ? argv[1] : "i8";
    int mode = !strcmp(ms, "f16") ? 1 : !strcmp(ms, "f32") ? 2 : !strcmp(ms, "bf16") ? 3 : 0;
    uint64_t svl = svl_bytes();
    long it = 10000000;
    double t0 = now();
    float r = loop(mode, a, b, it);
    double dt = now() - t0;
    double lanes = (svl / 4.0) * (svl / 4.0);
    double kper = mode == 0 ? 4 : mode == 2 ? 1 : 2;
    printf("%-4s SVL %llu bit: %.2f G MOPA/s, %.0f GMAC/s (chk %g)\n", ms,
           (unsigned long long)svl * 8, it * 4 / dt / 1e9, it * 4 * lanes * kper / dt / 1e9, r);
    return 0;
}
