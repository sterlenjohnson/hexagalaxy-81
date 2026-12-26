/* gguf_budget: architecture keys + bytes per tensor type and per role (from
 * tensor offsets, so unknown quant types such as Prism Q1_0/Q2_0 still count). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gguf.h"
typedef struct { const char *k; double b; } acc;
static void add(acc *a, int *n, const char *k, double b) {
    for (int i = 0; i < *n; i++) if (!strcmp(a[i].k, k)) { a[i].b += b; return; }
    a[*n].k = strdup(k); a[*n].b = b; (*n)++;
}
static int cmpb(const void *x, const void *y) { double d = ((acc *)y)->b - ((acc *)x)->b; return d > 0 ? 1 : d < 0 ? -1 : 0; }
static gguf_tensor **srt; static int cmpo(const void *x, const void *y) {
    uint64_t a = (*(gguf_tensor **)x)->offset, b = (*(gguf_tensor **)y)->offset; return a < b ? -1 : a > b; }
int main(int argc, char **argv) {
    for (int f = 1; f < argc; f++) {
        gguf_file g; if (gguf_open(&g, argv[f])) { printf("open fail %s\n", argv[f]); continue; }
        const char *arch = gguf_str(&g, "general.architecture", "?");
        printf("== %s  arch %s\n  ", strrchr(argv[f], '/') + 1, arch);
        size_t al = strlen(arch);
        for (uint64_t i = 0; i < g.n_kv; i++) {
            gguf_kv *kv = &g.kvs[i];
            if (strncmp(kv->key, arch, al) || kv->key[al] != '.') continue;
            if (kv->type == 9) printf("%s=[%llu] ", kv->key + al + 1, (unsigned long long) kv->n);
            else if (kv->type == 8) printf("%s=%s ", kv->key + al + 1, kv->str);
            else if (kv->type == 6 || kv->type == 12) printf("%s=%g ", kv->key + al + 1, kv->f64);
            else printf("%s=%llu ", kv->key + al + 1, (unsigned long long) kv->u64);
        }
        printf("\n");
        srt = malloc(sizeof *srt * g.n_tensors);
        for (uint64_t i = 0; i < g.n_tensors; i++) srt[i] = &g.tensors[i];
        qsort(srt, g.n_tensors, sizeof *srt, cmpo);
        acc ty[64], ro[256]; int nt = 0, nr = 0; double tot = 0;
        uint64_t end = g.size - g.data_off;
        for (uint64_t i = 0; i < g.n_tensors; i++) {
            uint64_t nx = i + 1 < g.n_tensors ? srt[i + 1]->offset : end;
            double b = (double)(nx - srt[i]->offset); tot += b;
            char tn[16]; snprintf(tn, sizeof tn, "t%u", srt[i]->type); add(ty, &nt, tn, b);
            const char *nm = srt[i]->name; char role[96];
            if (!strncmp(nm, "blk.", 4)) { const char *p = strchr(nm + 4, '.'); snprintf(role, sizeof role, "%s", p + 1); }
            else snprintf(role, sizeof role, "%s", nm);
            char *dot = strrchr(role, '.'); if (dot && (!strcmp(dot, ".weight") || !strcmp(dot, ".bias"))) *dot = 0;
            add(ro, &nr, role, b);
        }
        qsort(ty, nt, sizeof *ty, cmpb); qsort(ro, nr, sizeof *ro, cmpb);
        printf("  total %.2f GB | types:", tot / 1e9); for (int i = 0; i < nt; i++) printf(" %s %.2f", ty[i].k, ty[i].b / 1e9);
        printf("\n  roles:"); for (int i = 0; i < nr && i < 16; i++) printf(" %s %.3f", ro[i].k, ro[i].b / 1e9);
        printf("\n");
        gguf_close(&g);
    }
    return 0;
}
