/* Streamed raw weights must not be packed past the final partial eight-row group. */
#include "rt.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define K 32
#define M 11
#define NT 2

static uint8_t *guarded_weights(size_t bytes, size_t page, uint8_t **mapping) {
    uint8_t *base = mmap(NULL, page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) return NULL;
    if (mprotect(base + page, page, PROT_NONE)) { munmap(base, page * 2); return NULL; }
    if (bytes > page) { munmap(base, page * 2); return NULL; }
    *mapping = base;
    return base + page - bytes;
}

int main(void) {
    const size_t rb = q4_row_bytes(Q4_T_Q4_0, K);
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    uint8_t *mapping = NULL;
    uint8_t *w = guarded_weights(rb * M, page, &mapping);
    if (!w) { fprintf(stderr, "guard-page allocation failed\n"); return 1; }

    for (int r = 0; r < M; r++) {
        uint8_t *row = w + (size_t)r * rb;
        const float16_t d = 0.001f + 0.0001f * r;
        memcpy(row, &d, 2);
        for (size_t i = 2; i < rb; i++) row[i] = (uint8_t)(37 * r + 11 * i + 3);
    }

    float x[NT][K], y16[NT * M], y8[NT * M], row[K];
    for (int t = 0; t < NT; t++) for (int i = 0; i < K; i++)
        x[t][i] = (float)((i * 13 + t * 7) % 19) / 19.0f - 0.45f;

    int8_t q16[NT][2 * K], q8[NT][K], qp[2 * K];
    float d16[NT][1], d8[NT][K / 32];
    int32_t b16[NT][K / 16], b32[NT][K / 32], b8[NT][K / 8], s32[NT][K / 32];
    p8_act pa[NT];
    for (int t = 0; t < NT; t++) {
        p8_quant(x[t], q16[t], d16[t], b16[t], b32[t], b8[t], K);
        pa[t] = (p8_act){ q16[t], d16[t], b16[t], b32[t], b8[t] };
        p8_quant_i8_32(x[t], q8[t], d8[t], s32[t], K);
    }
    p8_pair_i8(q8[0], q8[1], qp, K);
    p8_i8_batch ia = { q8[0], qp, d8[0], NULL, s32[0], K / 32, 0, K / 32 };
    float *ys16[NT], *ys8[NT];
    for (int t = 0; t < NT; t++) { ys16[t] = y16 + t * M; ys8[t] = y8 + t * M; }

    task k = {0};
    k.w = w; k.rb = rb; k.n_in = K; k.n_out = M; k.nt = NT; k.type = Q4_T_Q4_0;
    k.raw = 1; k.p8 = xp_for(Q4_T_Q4_0); k.pa = pa; k.ys = ys16;
    run_rows(&k, 0, M);
    k.p8 = NULL; k.pa = NULL; k.p8i8 = xp_i8_for(Q4_T_Q4_0); k.ia = ia; k.ys = ys8;
    run_rows(&k, 0, M);

    int fail = 0;
    for (int t = 0; t < NT; t++) for (int r = 0; r < M; r++) {
        q4_dequant_row(Q4_T_Q4_0, w + (size_t)r * rb, row, K);
        double ref = 0;
        for (int i = 0; i < K; i++) ref += (double)row[i] * x[t][i];
        const float tol = 0.01f * fmaxf(1.0f, (float)fabs(ref));
        if (fabsf(y16[t * M + r] - (float)ref) > tol || fabsf(y8[t * M + r] - (float)ref) > tol) {
            fprintf(stderr, "mismatch at token %d row %d: ref %.6f, i16 %.6f, i8 %.6f\n",
                    t, r, ref, y16[t * M + r], y8[t * M + r]);
            fail = 1;
        }
    }
    munmap(mapping, page * 2);
    if (!fail) puts("PASS");
    return fail;
}
