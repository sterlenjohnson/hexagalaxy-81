#define _GNU_SOURCE
#include "../src/gguf.h"
#include "../src/qmat.h"
#include "../src/pool.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s model tensor T [iters] [threads]\n", argv[0]); return 1; }
    gguf_file g; if (gguf_open(&g, argv[1])) return 1;
    gguf_tensor *w = gguf_find(&g, argv[2]); if (!w) return 1;
    int k = (int)w->dims[0], n = (int)w->dims[1];
    int T = atoi(argv[3]);
    int iters = argc > 4 ? atoi(argv[4]) : 5;
    int nt = argc > 5 ? atoi(argv[5]) : 4;
    pool_t *p = pool_create(nt);
    float *A = malloc(sizeof(float)*(size_t)T*k);
    for (int i = 0; i < T*k; i++) A[i] = (float)((i % 97) - 48) * 0.01f;
    float *C = malloc(sizeof(float)*(size_t)T*n);
    q8_0_gemm(w->data, n, k, A, T, C, p);
    double t0 = now();
    for (int it = 0; it < iters; it++) q8_0_gemm(w->data, n, k, A, T, C, p);
    double sec = (now() - t0) / iters;
    double wbytes = (double)n * (k/32) * 34.0;
    double flops = 2.0 * n * k * T;
    printf("%s T=%d nt=%d: %.3f ms  %.1f tok/s(mat)  wBW %.1f GB/s  %.1f GFLOP/s\n",
           argv[2], T, nt, sec*1e3, T/sec, wbytes/sec/1e9, flops/sec/1e9);
    return 0;
}
