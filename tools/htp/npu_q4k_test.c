/* npu_q4k_test.c - NPU Q4_K matmul (src/npu_mb.c + f8npu_skel) vs the CPU
 * hi/lo kernel on a real Qwen4 tensor, plus timing alone and concurrent.
 * usage: npu_q4k_test model.gguf [tensor] [npu_frac] [T] */
#include "gguf.h"
#include "npu_mb.h"
#include "quant.h"
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static const uint8_t *W; static uint64_t NIN, ROWS; static int T;
static int8_t *XHL; static float *DY, *BS, *REF;
static void cpu_rows(uint64_t r0, uint64_t r1, float *C) {
    size_t rb = q4_row_bytes(Q4_T_Q4_K, NIN); uint64_t nb = NIN / 32;
    for (uint64_t r = r0; r < r1; r += 2) {
        const uint8_t *w0 = W + r * rb, *w1 = r + 1 < r1 ? w0 + rb : w0; float o[8];
        q4_dot_2row_kq8_hl_mt(Q4_T_Q4_K, w0, w1, XHL, 2 * NIN, DY, BS, nb, NIN, T, o);
        for (int t = 0; t < T; t++) { C[t * ROWS + r] = o[2 * t]; if (r + 1 < r1) C[t * ROWS + r + 1] = o[2 * t + 1]; }
    }
}
typedef struct { uint64_t r0, r1; float *C; } cj;
static void *cpu_th(void *a) { cj *j = a; cpu_rows(j->r0, j->r1, j->C); return NULL; }
static void cpu_par(uint64_t r0, uint64_t r1, float *C, int nt) {
    pthread_t th[8]; cj j[8];
    for (int i = 0; i < nt; i++) { j[i].r0 = r0 + (r1 - r0) * i / nt & ~1ull; j[i].r1 = i == nt - 1 ? r1 : (r0 + (r1 - r0) * (i + 1) / nt & ~1ull); j[i].C = C; pthread_create(&th[i], 0, cpu_th, &j[i]); }
    for (int i = 0; i < nt; i++) pthread_join(th[i], 0);
}

int main(int argc, char **argv) {
    const char *tn = argc > 2 ? argv[2] : "blk.0.attn_qkv_gate.weight";
    double frac = argc > 3 ? atof(argv[3]) : 1.0;
    T = argc > 4 ? atoi(argv[4]) : 2;
    gguf_file g; if (gguf_open(&g, argv[1])) { fprintf(stderr, "open failed\n"); return 1; }
    gguf_tensor *t = gguf_find(&g, tn);
    if (!t || t->type != Q4_T_Q4_K) { fprintf(stderr, "%s not found / not Q4_K\n", tn); return 1; }
    W = t->data; NIN = t->dims[0]; ROWS = t->dims[1];
    size_t rb = q4_row_bytes(Q4_T_Q4_K, NIN);
    printf("%s: %llu x %llu, %.1f MB, T=%d\n", tn, (unsigned long long)NIN, (unsigned long long)ROWS, rb * ROWS / 1e6, T);
    float *A = malloc(4 * NIN * T); srand(11);
    for (uint64_t i = 0; i < NIN * T; i++) A[i] = ((float)rand() / RAND_MAX * 2 - 1) * (i % 97 == 0 ? 8.0f : 1.0f);
    uint64_t nb = NIN / 32; XHL = malloc(2 * NIN * T); DY = malloc(4 * nb * T); BS = malloc(4 * nb * T);
    for (int k = 0; k < T; k++) q4_quant_row_q8k_hl(A + k * NIN, XHL + k * 2 * NIN, DY + k * nb, BS + k * nb, NIN);
    REF = malloc(4 * ROWS * T); cpu_par(0, ROWS, REF, 6);
    /* f32 reference via dequant for an absolute error scale */
    if (npu_mb_init(rb * ROWS * 1.1 + (64u << 20))) { fprintf(stderr, "npu init failed\n"); return 1; }
    uint64_t split = (uint64_t)(ROWS * (1.0 - frac)) & ~31ull;
    double t0 = now();
    npu_q4k *h = npu_q4k_register(W, NIN, split, ROWS);
    printf("registered rows [%llu, %llu) in %.0f ms, arena %.1f MB\n", (unsigned long long)split, (unsigned long long)ROWS, (now() - t0) * 1e3, npu_mb_used() / 1e6);
    float *C = malloc(4 * ROWS * T);
    memset(C, 0, 4 * ROWS * T);
    npu_q4k_submit(h, A, NULL, T, C, ROWS); npu_q4k_wait();
    double e2 = 0, n2 = 0, mx = 0;
    for (int k = 0; k < T; k++) for (uint64_t r = split; r < ROWS; r++) {
        double d = C[k * ROWS + r] - REF[k * ROWS + r]; e2 += d * d; n2 += (double)REF[k * ROWS + r] * REF[k * ROWS + r];
        if (fabs(d) > mx) mx = fabs(d);
    }
    printf("NPU vs CPU hl: rel rms %.2e, max abs %.3g (ref rms %.3g)\n", sqrt(e2 / n2), mx, sqrt(n2 / ((ROWS - split) * T)));
    if (getenv("STRESS_S")) {   /* back-to-back NPU jobs (optionally with idle gaps) until failure */
        double lim = atof(getenv("STRESS_S")), gap = getenv("STRESS_GAP_US") ? atof(getenv("STRESS_GAP_US")) : 0;
        double t0 = now(); long n = 0;
        while (now() - t0 < lim) {
            if (npu_q4k_submit(h, A, NULL, T, C, ROWS) || npu_q4k_wait()) { printf("STRESS FAIL after %ld jobs, %.1f s\n", n, now() - t0); return 2; }
            n++; if (gap > 0) { double g0 = now(); while ((now() - g0) * 1e6 < gap) ; }
        }
        printf("STRESS ok: %ld jobs in %.1f s\n", n, now() - t0); return 0;
    }
    /* timing: NPU alone, CPU alone (its share), concurrent */
    double bn = 1e9, bc = 1e9, bb = 1e9, dsp = 0;
    for (int it = 0; it < 30; it++) {
        double a = now(); npu_q4k_submit(h, A, NULL, T, C, ROWS); npu_q4k_wait(); double b = now();
        if (b - a < bn) { bn = b - a; dsp = npu_mb_last_us(); }
        a = now(); cpu_par(0, split ? split : ROWS, C, 6); b = now(); if (b - a < bc) bc = b - a;
        a = now(); npu_q4k_submit(h, A, NULL, T, C, ROWS); if (split) cpu_par(0, split, C, 6); npu_q4k_wait(); b = now(); if (b - a < bb) bb = b - a;
    }
    double nbytes = rb * (ROWS - split), cbytes = rb * (split ? split : ROWS);
    printf("NPU alone %.0f us (dsp %.0f us, %.1f GB/s)   CPU 6thr %s %.0f us (%.1f GB/s)   both %.0f us\n",
           bn * 1e6, dsp, nbytes / bn / 1e9, split ? "share" : "all", bc * 1e6, cbytes / bc / 1e9, bb * 1e6);
    double ball = 1e9; for (int it = 0; it < 30; it++) { double a = now(); cpu_par(0, ROWS, C, 6); double b = now(); if (b - a < ball) ball = b - a; }
    printf("CPU 6thr whole matrix %.0f us (%.1f GB/s)\n", ball * 1e6, rb * ROWS / ball / 1e9);
    npu_mb_shutdown();
    return 0;
}
