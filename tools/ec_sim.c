/* ec_sim: replay FOLD8_EC_TRACE files against expert-cache policies.
 * ec_sim BUDGET_MB HOTFILE trace...   (traces are played back to back)
 * Misses are counted per batch and layer (duplicates inside a batch once). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#define MAXK 16384
typedef struct { int k, pre, tok, batch; } acc;
static acc *A; static long nA; static int nl, ne, K, sz[128]; static double hot[MAXK];
static int32_t *nextu;   /* per use: index of the next use of the same expert */
static int32_t nxt[MAXK];
enum { CUR, CURSEED, LRU, DLFU, HYST, OPT, LRFU, LRFUG };
typedef struct { const char *name; int pol; double hl, seed, ratio, add; } cfg;
static void run(cfg p, size_t budget) {
    static uint8_t in[MAXK]; static double ls[MAXK]; static double cnt[MAXK]; static uint32_t hits[MAXK]; static uint64_t last[MAXK];
    static long lb[MAXK]; static struct { int k; uint32_t s; uint64_t t; } gh[1024];
    memset(in, 0, sizeof in); memset(cnt, 0, sizeof cnt); memset(hits, 0, sizeof hits); memset(last, 0, sizeof last);
    memset(gh, 0, sizeof gh); for (int i = 0; i < 1024; i++) gh[i].k = -1;
    for (int i = 0; i < MAXK; i++) ls[i] = -1e30;
    size_t used = 0; uint64_t tick = 0; double hs = 0;
    for (int i = 0; i < K; i++) nxt[i] = 0x7ffffff0;
    for (long i = nA - 1; i >= 0; i--) nxt[A[i].k] = (int32_t)i;
    static int ord[MAXK]; int n = 0; for (int i = 0; i < K; i++) { lb[i] = -1; hs += hot[i]; if (hot[i] > 0) ord[n++] = i; }
    for (int i = 1; i < n; i++) { int x = ord[i], j = i; while (j > 0 && hot[ord[j-1]] < hot[x]) { ord[j] = ord[j-1]; j--; } ord[j] = x; }
    double toks = hs / (nl * 8.0);          /* tokens behind the profile */
    /* seeds are the expected decayed count of each expert under the profile */
    double cap = p.hl > 0 ? p.hl / log(2) : 400;
    if (p.seed > 0) for (int i = 0; i < K; i++) cnt[i] = p.seed * hot[i] / toks * cap;
    for (int i = 0; i < n && used < budget * 9 / 10; i++) { int k = ord[i]; in[k] = 1; used += sz[k / ne]; last[k] = ++tick; ls[k] = p.hl > 0 ? tick / p.hl : 0; if (p.pol == CURSEED) hits[k] = (uint32_t)cnt[k]; }
    if (p.pol >= LRFU && p.seed > 0) for (int i = 0; i < n; i++) if (in[ord[i]]) ls[ord[i]] = (tick - i) / p.hl;   /* hottest = newest */
    long dm = 0, da = 0, pm = 0, pa = 0, late = 0, lateA = 0, ins = 0; double inc = 1; int ltok = 0, ntok = A[nA-1].tok;
    for (long i = 0; i < nA; i++) {
        int k = A[i].k;
        if (A[i].tok != ltok) { if (p.hl > 0) { inc *= pow(2, (A[i].tok - ltok) / p.hl); if (inc > 1e200) { for (int q = 0; q < K; q++) cnt[q] /= inc; inc = 1; } } ltok = A[i].tok; }
        if (lb[k] == A[i].batch) continue;   /* one access per batch */
        lb[k] = A[i].batch; cnt[k] += inc; nxt[k] = nextu[i];
        if (A[i].pre) pa++; else { da++; if (A[i].tok > ntok / 2) lateA++; }
        if (p.pol >= LRFU) {
            double t = (tick + 1) / p.hl, d = (in[k] || p.pol == LRFUG) && ls[k] > -1e29 ? ls[k] - t : -1e9;
            ls[k] = t + (d > -60 ? log2(1 + exp2(d)) : 0);
        }
        if (in[k]) { hits[k]++; last[k] = ++tick; continue; }
        if (A[i].pre) pm++; else { dm++; if (A[i].tok > ntok / 2) late++; }
        uint32_t credit = 0; uint32_t h = (uint32_t)(k * 2654435761u) >> 22;
        if (p.pol == CUR || p.pol == CURSEED) {
            uint64_t age = tick - gh[h].t; uint32_t s = 0;
            if (gh[h].k == k) s = age <= 1024 ? gh[h].s : age / 1024 > 31 ? 0 : gh[h].s >> (age / 1024);
            credit = s + 1;
        }
        int ok = 1;
        while (used + sz[k / ne] > budget) {
            int v = -1; double bs = 0;
            for (int q = 0; q < K; q++) if (in[q] && lb[q] != A[i].batch) {
                double s;
                if (p.pol == CUR || p.pol == CURSEED) { uint64_t a = tick - last[q]; s = hits[q] * 1024.0 + (a < 1024 ? 1024 - a : 0) + last[q] * 1e-9; }
                else if (p.pol >= LRFU) s = ls[q];
                else if (p.pol == LRU) s = (double)last[q];
                else if (p.pol == OPT) { s = -1e18; }
                else s = cnt[q] + last[q] * 1e-12 * inc;
                if (p.pol == OPT) s = -(double)nxt[q];
                if (v < 0 || s < bs) { bs = s; v = q; }
            }
            if (v < 0) { ok = 0; break; }
            if (p.pol == HYST && cnt[k] <= p.ratio * cnt[v] + p.add * inc) { ok = 0; break; }
            in[v] = 0; used -= sz[v / ne];
            uint32_t g = (uint32_t)(v * 2654435761u) >> 22;
            if (gh[g].k != v) { gh[g].k = v; gh[g].s = 0; }
            gh[g].s += hits[v] + 1; gh[g].t = tick;
        }
        if (ok) { in[k] = 1; used += sz[k / ne]; hits[k] = credit; last[k] = ++tick; ins++; }
    }
    printf("%-34s decode hit %6.2f%%  (2nd half %6.2f%%)  misses/tok %5.1f  prefill hit %5.1f%%  inserts %ld\n", p.name,
           100.0 * (da - dm) / da, 100.0 * (lateA - late) / (lateA ? lateA : 1), (double)dm / ntok, pa ? 100.0 * (pa - pm) / pa : 0, ins);
}
int main(int c, char **v) {
    size_t budget = (size_t)atoi(v[1]) << 20; long capA = 0; int tok = 0, batch = 0;
    for (int f = 3; f < c; f++) {
        FILE *F = fopen(v[f], "rb"); int32_t h[2]; if (!F || fread(h, 4, 2, F) != 2) return 1;
        nl = h[0]; ne = h[1]; K = nl * ne; for (int l = 0; l < nl; l++) { int32_t b; if (fread(&b, 4, 1, F) != 1) return 1; sz[l] = b + 8192; }
        int16_t r[3]; int pl = -1;
        while (fread(r, 2, 3, F) == 3) {
            if (r[0] != pl) { batch++; if (r[0] == 0) tok++; pl = r[0]; }
            if (nA == capA) { capA = capA ? capA * 2 : 1 << 16; A = realloc(A, capA * sizeof *A); }
            A[nA++] = (acc){ r[0] * ne + r[1], r[2], tok, batch };
        }
        fclose(F);
    }
    FILE *H = fopen(v[2], "r"); char ln[256];
    while (H && fgets(ln, sizeof ln, H)) { int l, e; double d, q = 0; if (sscanf(ln, "%d %d %lf %lf", &l, &e, &d, &q) >= 3 && l >= 0 && l < nl && e >= 0 && e < ne) hot[l * ne + e] = d + q; }
    nextu = malloc(nA * sizeof *nextu); for (int i = 0; i < K; i++) nxt[i] = 0x7ffffff0;
    for (long i = nA - 1; i >= 0; i--) { int k = A[i].k; long j = i; nextu[i] = nxt[k];
        /* skip duplicates inside this batch */ while (j < nA && nextu[i] < 0x7ffffff0 && A[nextu[i]].batch == A[i].batch) nextu[i] = nextu[nextu[i]];
        nxt[k] = (int32_t)i; }
    printf("%ld uses, %d batches, budget %s MB\n", nA, tok, v[1]);
    cfg C[] = { {"current (LFU, no decay)", CUR,0,0,0,0}, {"LRU", LRU,0,0,0,0}, {"LocalMaxxer rule", HYST,139,0,1.5,.5},
        {"LRFU hl=5k hot-newest", LRFU,5000,1,0,0}, {"LRFU hl=2k", LRFU,2000,0,0,0}, {"LRFU hl=5k", LRFU,5000,0,0,0}, {"LRFU hl=10k", LRFU,10000,0,0,0}, {"LRFU hl=20k", LRFU,20000,0,0,0}, {"LRFU hl=40k", LRFU,40000,0,0,0},
        {"LRFU+memory hl=2k", LRFUG,2000,0,0,0}, {"LRFU+memory hl=5k", LRFUG,5000,0,0,0}, {"LRFU+memory hl=10k", LRFUG,10000,0,0,0}, {"LRFU+memory hl=20k", LRFUG,20000,0,0,0},
        {"perfect foresight (limit)", OPT,0,0,0,0} };
    for (unsigned i = 0; i < sizeof C / sizeof *C; i++) run(C[i], budget);
    return 0;
}
