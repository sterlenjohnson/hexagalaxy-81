#include "../src/model.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s model [prompt] [--notok]\n", argv[0]); return 1; }
    qwen_model m;
    if (qwen_load(&m, argv[1], 512, 8, 128) != 0) return 1;
    const char *prompt = argc > 2 ? argv[2] : "The capital of France is";
    int ids[512];
    int n = 0;
    if (argc > 3 && !strcmp(argv[3], "--notok")) {
        n = atoi(prompt);
        for (int i = 0; i < n; i++) ids[i] = atoi(argv[2 + i]);
    } else {
        n = tok_encode(&m.tok, prompt, ids, 512, 0);
        printf("tokens (%d):", n);
        for (int i = 0; i < n; i++) printf(" %d", ids[i]);
        printf("\n");
    }
    int V = m.c.n_vocab;
    float *la = qwen_eval(&m, ids, n, 0);
    float *a = (float *)malloc(sizeof(float) * V);
    memcpy(a, la, sizeof(float) * V);

    float *lb = NULL;
    for (int i = 0; i < n; i++) lb = qwen_eval(&m, ids + i, 1, i);
    double maxd = 0.0;
    int amA = 0, amB = 0;
    double sA = 0, sB = 0;
    for (int v = 0; v < V; v++) {
        double d = fabs((double)a[v] - (double)lb[v]);
        if (d > maxd) maxd = d;
        if (a[v] > a[amA]) amA = v;
        if (lb[v] > lb[amB]) amB = v;
        sA += a[v] * a[v]; sB += lb[v] * lb[v];
    }
    printf("batch vs sequential: maxdiff %.6f  argmaxA %d argmaxB %d  l2A %.2f l2B %.2f\n",
           maxd, amA, amB, sqrt(sA), sqrt(sB));
    printf("top-10 (batched):\n");
    int idx[16];
    for (int k = 0; k < 10; k++) {
        int bi = 0; float bv = -1e30f;
        for (int v = 0; v < V; v++) {
            int skip = 0;
            for (int j = 0; j < k; j++) if (idx[j] == v) skip = 1;
            if (skip) continue;
            if (a[v] > bv) { bv = a[v]; bi = v; }
        }
        idx[k] = bi;
        char buf[64];
        int bl = tok_decode(&m.tok, bi, buf, sizeof(buf) - 1);
        buf[bl] = 0;
        printf("  %6d  %9.4f  '%s'\n", bi, bv, buf);
    }
    free(a);
    qwen_free(&m);
    return 0;
}
