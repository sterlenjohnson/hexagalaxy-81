#include "../src/gguf.h"
#include "../src/qmat.h"
#include "../src/pool.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model.gguf tensor.name\n", argv[0]); return 1; }
    gguf_file g;
    if (gguf_open(&g, argv[1]) != 0) return 1;
    gguf_tensor *w = gguf_find(&g, argv[2]);
    if (!w) { fprintf(stderr, "no tensor %s\n", argv[2]); return 1; }
    int k = (int)w->dims[0], n = (int)w->dims[1];
    printf("%s: k=%d n=%d type=%u\n", w->name, k, n, w->type);
    pool_t *pool = pool_create(4);
    int T = 3;
    float *A = (float *)malloc(sizeof(float) * (size_t)T * k);
    for (int i = 0; i < T * k; i++)
        A[i] = ((float)((unsigned)(i * 2654435761u) % 1000u) / 500.0f - 1.0f) * 0.5f;
    float *C = (float *)malloc(sizeof(float) * (size_t)T * n);
    q8_0_gemm(w->data, n, k, A, T, C, pool);
    float *row = (float *)malloc(sizeof(float) * (size_t)k);
    double maxdiff = 0.0, worst = 0.0;
    int bad = 0, checked = 0;
    int step = n / 16; if (step < 1) step = 1;
    for (int r = 0; r < n; r += step) {
        q8_0_dequant_row(w->data, r, k, row);
        for (int t = 0; t < T; t++) {
            double ref = 0.0, l1 = 0.0;
            for (int i = 0; i < k; i++) { double p = (double)A[(size_t)t * k + i] * (double)row[i]; ref += p; l1 += fabs(p); }
            double d = fabs(ref - (double)C[(size_t)t * n + r]);
            if (d > maxdiff) maxdiff = d;
            if (r < 2) printf("row %d t %d: gemm %.6f ref %.6f\n", r, t, C[(size_t)t * n + r], ref);
            if (!(d <= 0.01 * l1)) bad++;   /* same measure and limit as test_sdot */
            if (l1 > 0 && d / l1 > worst) worst = d / l1;
            checked++;
        }
    }
    printf("checked %d values, maxdiff %.6f, worst %.2e of L1, bad %d\n", checked, maxdiff, worst, bad);
    pool_destroy(pool);
    free(A); free(C); free(row);
    gguf_close(&g);
    return bad ? 2 : 0;
}
