/* gpu_rt_bench.c - GPU matvec round-trip latency vs size (Q4_K, random
 * weights): separates the per-dispatch sync cost from kernel bandwidth.
 * Build: clang -O2 -Isrc tools/gpu/gpu_rt_bench.c src/gpu.c src/quant.c -ldl -lm
 * Run with OCL_ICD_VENDORS/LD_LIBRARY_PATH = tools/gpu/out/icd */
#include "gpu.h"
#include "quant.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
int main(void) {
    int shapes[][2] = { {2048, 256}, {2048, 1024}, {2048, 4096}, {2048, 8192}, {2048, 32768}, {2048, 131072} };
    for (int s = 0; s < 6; s++) {
        uint64_t n_in = shapes[s][0], n_out = shapes[s][1];
        size_t rb = n_in / 256 * 144, sz = rb * n_out;
        uint8_t *w = malloc(sz);
        for (size_t i = 0; i < sz; i++) w[i] = (uint8_t)rand();
        for (uint64_t r = 0; r < n_out * (n_in / 256); r++) { uint16_t h = 0x2000; memcpy(w + r * 144, &h, 2); memcpy(w + r * 144 + 2, &h, 2); }
        float *x = malloc(4 * n_in), *y = malloc(4 * n_out);
        for (uint64_t i = 0; i < n_in; i++) x[i] = (float)rand() / RAND_MAX - 0.5f;
        gpu_tensor *g = gpu_tensor_create(w, Q4_T_Q4_K, n_in, n_out);
        if (!g) { printf("create failed\n"); return 1; }
        for (int i = 0; i < 5; i++) gpu_tensor_matvec(g, x, y);
        int reps = 50;
        double t0 = now();
        for (int i = 0; i < reps; i++) gpu_tensor_matvec(g, x, y);
        double dt = (now() - t0) / reps;
        printf("Q4_K %5llux%-6llu %7.1f MB  %8.3f ms/call  %6.1f GB/s\n",
               (unsigned long long)n_in, (unsigned long long)n_out, sz / 1e6, dt * 1e3, sz / dt / 1e9);
        gpu_tensor_free(g); free(w); free(x); free(y);
    }
    return 0;
}
