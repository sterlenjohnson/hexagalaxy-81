/* test_sme_attn.c - SME prefill attention against a double reference: 4 tokens x 8 heads,
 * random sparse masks, several chunks, one missing token. */
#include "sme.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static float rnd(void) { return (float)rand() / RAND_MAX * 2 - 1; }

int main(void) {
    if (!sme_available()) { puts("no SME"); return 77; }
    int bad = 0;
    for (int hd = 64; hd <= 256; hd *= 2) for (int c = 0; c < 4; c++) {
        const int keys = (int[]){ 37, 512, 1500, 4096 }[c], np = (keys + 31) / 32;
        float *q = malloc(sizeof(float) * 32 * hd), *k = malloc(sizeof(float) * keys * hd), *v = malloc(sizeof(float) * keys * hd);
        for (int i = 0; i < 32 * hd; i++) q[i] = rnd() * 3;
        for (int i = 0; i < keys * hd; i++) { k[i] = rnd() * 3; v[i] = rnd() * (i % 97 ? 1 : 20); }
        for (int i = 0; i < keys; i += 50)           /* a few strong matches, late ones too */
            for (int d = 0; d < hd; d++) k[(size_t)i * hd + d] += 0.4f * q[(size_t)(i % 32) * hd + d];
        uint8_t *mask = calloc(np * 32, 1);
        for (int i = 0; i < keys; i++) mask[i] = (uint8_t)((rand() % 3 == 0 ? 0 : rand() & 15) & (c == 1 ? 7 : 15));
        if (keys > 1000) memset(mask + 640, 0, 200);  /* panels nobody attends to */
        mask[3] |= 15 & (c == 1 ? 7 : 15);
        uint16_t *kp = malloc(64 + np * SA_PANEL_ELEMS(hd) * 2), *vp = malloc(64 + np * SA_PANEL_ELEMS(hd) * 2);
        float *ks = malloc(sizeof(float) * np * 32);
        for (int p = 0; p < np; p++) {
            const float *kr[32], *vr[32];
            for (int i = 0; i < 32; i++) { int n = p * 32 + i; kr[i] = n < keys ? k + (size_t)n * hd : NULL; vr[i] = n < keys ? v + (size_t)n * hd : NULL; }
            sme_attn_pack_k(kr, hd, kp + p * SA_PANEL_ELEMS(hd), ks + p * 32);
            sme_attn_pack_v(vr, hd, 512.0f, vp + p * SA_PANEL_ELEMS(hd));
        }
        static sme_attn_state s;
        const float *qr[32];
        for (int i = 0; i < 32; i++) qr[i] = c == 1 && i >= 24 ? NULL : q + (size_t)i * hd;
        const float scale = 1.0f / sqrtf((float)hd);
        double t0 = now();
        sme_attn_begin(&s, qr, hd);
        for (int p0 = 0; p0 < np; p0 += SA_CHUNK) {
            int pan[SA_CHUNK], n = 0; uint8_t mk[SA_CHUNK * 32];
            for (int p = p0; p < np && p < p0 + SA_CHUNK; p++) {
                int any = 0;
                for (int i = 0; i < 32; i++) any |= mask[p * 32 + i];
                if (any) { memcpy(mk + n * 32, mask + p * 32, 32); pan[n++] = p; }
            }
            if (n) sme_attn_chunk(&s, hd, kp, ks, vp, pan, n, mk, scale, 1.0f / 512);
        }
        double dt = now() - t0, worst = 0;
        for (int r = 0; r < 32; r++) {
            if (!qr[r]) { if (s.sum[r] != 0) { puts("missing token has weight"); bad = 1; } continue; }
            double *sc = malloc(sizeof(double) * keys), mx = -1e300, L = 0, *o = calloc(hd, sizeof(double));
            for (int i = 0; i < keys; i++) {
                sc[i] = -1e300;
                if (!(mask[i] >> (r / 8) & 1)) continue;
                double d = 0; for (int j = 0; j < hd; j++) d += (double)q[(size_t)r * hd + j] * k[(size_t)i * hd + j];
                sc[i] = d * scale; if (sc[i] > mx) mx = sc[i];
            }
            for (int i = 0; i < keys; i++) if (sc[i] > -1e299) {
                double w = exp(sc[i] - mx); L += w;
                for (int j = 0; j < hd; j++) o[j] += w * v[(size_t)i * hd + j];
            }
            double e = 0, a = 0;
            for (int j = 0; j < hd; j++) { double d = s.acc[(size_t)r * hd + j] / s.sum[r] - o[j] / L; e += d * d; a += o[j] / L * o[j] / L; }
            if (sqrt(e / a) > worst) worst = sqrt(e / a);
            free(sc); free(o);
        }
        printf("hd %3d keys %4d: worst rel err %.2e, %.0f GMAC/s\n", hd, keys, worst, 2.0 * 32 * keys * hd / dt * 1e-9);
        if (!(worst < 3e-3)) bad = 1;
        free(q); free(k); free(v); free(mask); free(kp); free(vp); free(ks);
    }
    puts(bad ? "FAIL" : "ok");
    return bad;
}
