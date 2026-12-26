#include "../src/model.h"
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    qwen_model m;
    if (qwen_load(&m, argv[1], 512, 4, 128) != 0) return 1;
    int ids[16], n = argc - 2;
    for (int i = 0; i < n; i++) ids[i] = atoi(argv[2 + i]);
    float *l = qwen_eval(&m, ids, n, 0);
    int V = m.c.n_vocab;
    int best[12];
    for (int k = 0; k < 12; k++) {
        int bi = -1; float bv = -1e30f;
        for (int v = 0; v < V; v++) {
            int skip = 0;
            for (int j = 0; j < k; j++) if (best[j] == v) skip = 1;
            if (!skip && l[v] > bv) { bv = l[v]; bi = v; }
        }
        best[k] = bi;
        char buf[64]; int bl = tok_decode(&m.tok, bi, buf, sizeof buf); buf[bl] = 0;
        printf("%6d %10.5f '%s'\n", bi, bv, buf);
    }
    printf("id2130=%.5f id9=%.5f id12095=%.5f\n", l[2130], l[9], l[12095]);
    qwen_free(&m);
    return 0;
}
