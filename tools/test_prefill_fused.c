/*
 * test_prefill_fused.c - 2026-12-18 prefill-path speedups must be bit-exact:
 *  1. NEON deq_q4_k / deq_q5_k == the original scalar loops (reference copy
 *     below, compiled with the same flags, so the same fma contraction).
 *  2. q4_dot_f32_canon_x4 == 4x q4_dot_f32_canon, incl. n % 16 != 0.
 *  3. timing: T=34 batched rows, per-token canon vs x4 tiles.
 *
 *   clang -O3 -march=armv8.2-a+fp16+dotprod+i8mm -fno-math-errno \
 *       -fno-trapping-math -funroll-loops -Isrc -o tools/test_prefill_fused \
 *       tools/test_prefill_fused.c -lm
 */
#include "../src/quant.c"
#include <stdio.h>
#include <time.h>

/* scalar references: deq_q4_k_ref / deq_q5_k_ref in quant.c */
#define ref_deq_q4_k deq_q4_k_ref
#define ref_deq_q5_k deq_q5_k_ref

static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t) rs; }
static float frnd(void) { return (rnd() & 0xffffff) / (float) 0x800000 - 1.0f; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(void) {
    int fail = 0;
    enum { NB = 64, N = NB * QK_K };
    static uint8_t blk[NB * 176];
    static float a[N], b[N];
    for (int kind = 0; kind < 2; kind++) {
        int bb = kind ? 176 : 144;
        uint64_t bad = 0;
        for (int rep = 0; rep < 200; rep++) {
            for (int i = 0; i < NB * bb; i++) blk[i] = (uint8_t) rnd();
            for (int k = 0; k < NB; k++) {   /* fp16 d/dmin: normals, subnormals, some 0 */
                uint16_t h0 = (uint16_t) (rnd() & 0x7bff), h1 = (uint16_t) (rnd() & 0x7bff);
                if (rep % 3 == 0) { h0 &= 0x3fff; h1 &= 0x3fff; }
                memcpy(blk + k * bb, &h0, 2); memcpy(blk + k * bb + 2, &h1, 2);
            }
            if (kind) { ref_deq_q5_k(blk, a, N); deq_q5_k(blk, b, N); }
            else      { ref_deq_q4_k(blk, a, N); deq_q4_k(blk, b, N); }
            for (int i = 0; i < N; i++) {
                uint32_t ua, ub; memcpy(&ua, &a[i], 4); memcpy(&ub, &b[i], 4);
                bad += ua != ub;
            }
        }
        printf("%s NEON dequant vs scalar: %s (%llu mismatches / %d)\n", kind ? "Q5_K" : "Q4_K",
               bad ? "FAIL" : "BIT-IDENTICAL", (unsigned long long) bad, 200 * N);
        fail |= bad != 0;
    }
    {
        const uint64_t ns[] = { 2048, 512, 1000, 17, 4096, 2051 };
        static float w[8192], xs[4][8192];
        uint64_t bad = 0;
        for (int rep = 0; rep < 600; rep++) {
            uint64_t n = ns[rep % 6];
            for (uint64_t i = 0; i < n; i++) { w[i] = frnd(); for (int k = 0; k < 4; k++) xs[k][i] = frnd(); }
            const float *xp[4] = { xs[0], xs[1], xs[2], xs[3] };
            float o[4]; q4_dot_f32_canon_x4(w, xp, n, o);
            for (int k = 0; k < 4; k++) {
                float r = q4_dot_f32_canon(w, xs[k], n);
                uint32_t ua, ub; memcpy(&ua, &r, 4); memcpy(&ub, &o[k], 4);
                if (ua != ub && bad < 6) printf("  n=%llu k=%d canon=%.9g x4=%.9g\n", (unsigned long long) n, k, r, o[k]);
                bad += ua != ub;
            }
        }
        printf("canon_x4 vs 4x canon: %s (%llu mismatches / 2400)\n", bad ? "FAIL" : "BIT-IDENTICAL",
               (unsigned long long) bad);
        fail |= bad != 0;
    }
    {   /* one Q4_K 2048x2048 projection, T = 34 tokens, single thread */
        enum { K = 2048, R = 2048, T = 34 };
        size_t rb = (K / QK_K) * 144;
        uint8_t *W = malloc(rb * R); float *X = malloc(sizeof(float) * K * T), *ws = malloc(sizeof(float) * K);
        float *C1 = malloc(sizeof(float) * R * T), *C2 = malloc(sizeof(float) * R * T);
        for (size_t i = 0; i < rb * R; i++) W[i] = (uint8_t) rnd();
        for (int r = 0; r < R; r++) { uint16_t h = 0x2000, g = 0x1c00; memcpy(W + r * rb, &h, 2); memcpy(W + r * rb + 2, &g, 2); }
        for (int i = 0; i < K * T; i++) X[i] = frnd();
        double t0 = now();
        for (int r = 0; r < R; r++) {
            ref_deq_q4_k(W + r * rb, ws, K);
            for (int t = 0; t < T; t++) C1[t * R + r] = q4_dot_f32_canon(ws, X + t * K, K);
        }
        double t1 = now();
        for (int r = 0; r < R; r++) {
            deq_q4_k(W + r * rb, ws, K);
            int t = 0;
            for (; t + 4 <= T; t += 4) {
                const float *xp[4] = { X + t * K, X + (t + 1) * K, X + (t + 2) * K, X + (t + 3) * K };
                float o[4]; q4_dot_f32_canon_x4(ws, xp, K, o);
                for (int k = 0; k < 4; k++) C2[(t + k) * R + r] = o[k];
            }
            for (; t < T; t++) C2[t * R + r] = q4_dot_f32_canon(ws, X + t * K, K);
        }
        double t2 = now();
        int same = memcmp(C1, C2, sizeof(float) * R * T) == 0;
        printf("Q4_K 2048x2048 T=34, 1 thread: old %.1f ms -> new %.1f ms (%.2fx) | outputs %s\n",
               (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t1 - t0) / (t2 - t1), same ? "BIT-IDENTICAL" : "DIFFER");
        fail |= !same;
    }
    puts(fail ? "FAIL" : "PASS");
    return fail;
}
