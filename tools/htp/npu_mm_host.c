/* npu_mm_host MODEL.gguf : check and time the DSP expert unpackers (npu_mm.h)
 * on real experts. Build and run with tools/htp/build_npu_mm.sh. */
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "../../src/gguf.h"
#include "../../src/quant.h"

typedef struct { void *pv; size_t nLen; } rbuf;
typedef union { rbuf buf; uint64_t h64; } rarg;
struct rpc_unsigned_module { int domain; int enable; };
#define MAKE_SC(m, i, o) (((uint32_t)(m) << 24) | ((uint32_t)(i) << 16) | ((uint32_t)(o) << 8))
typedef struct { uint32_t off, type, rows, cols; } mm_mat;
static float h2f(uint16_t u) { _Float16 h; memcpy(&h, &u, 2); return (float)h; }

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

static float dotf(const float *a, const float *b, int n) {
#pragma clang fp reassociate(on) contract(fast)
    float s = 0;
    for (int k = 0; k < n; k++) s += a[k] * b[k];
    return s;
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    void *lib = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!lib) { fprintf(stderr, "no libcdsprpc\n"); return 77; }
    int (*rsc)(uint32_t, void *, uint32_t) = dlsym(lib, "remote_session_control");
    int (*ropen)(const char *, uint64_t *) = dlsym(lib, "remote_handle64_open");
    int (*rinv)(uint64_t, uint32_t, rarg *) = dlsym(lib, "remote_handle64_invoke");
    int (*rclose)(uint64_t) = dlsym(lib, "remote_handle64_close");
    void *(*ralloc)(int, uint32_t, int) = dlsym(lib, "rpcmem_alloc");
    struct rpc_unsigned_module um = { 3, 1 };
    if (rsc(2, &um, sizeof um)) return 1;
    uint64_t h = 0;
    int rc = ropen("file://libhmxgdn_skel.so?hmxgdn_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0", &h);
    if (rc || !h) { fprintf(stderr, "open rc=%d\n", rc); return 1; }
    uint32_t in[5] = { 0, 0, 0, 0, 0x484d5803u }, out[7] = { 0 };
    rarg a[4];
    a[0].buf.pv = in; a[0].buf.nLen = sizeof in; a[1].buf.pv = out; a[1].buf.nLen = sizeof out;
    rc = rinv(h, MAKE_SC(2, 1, 1), a);
    printf("init rc=%d threads=%u vtcm=%u hmx=%#x\n", rc, out[0], out[1], out[5]);
    if (rc) return 1;

    gguf_file g;
    if (gguf_open(&g, argv[1])) return 1;
    enum { NE = 48 };
    const size_t cap = 48u << 20, chk = 32;   /* chk: units returned for the check */
    uint8_t *ar = ralloc(25, 1, (int)cap), *ot = ralloc(25, 1, (int)(chk * 131072));
    float *ref = malloc(65536 * 4);
    if (!ar || !ot || !ref) return 1;
    static const int types[4] = { 19, 29, 16, 17 };
    static const char *kinds[3] = { "gate", "up", "down" };
    double us_layer[41] = { 0 }; int bad = 0, reps = 20;
    double tw[64][2]; memset(tw, 0, sizeof tw);     /* us per expert matrix, by type and shape */
    for (int ti = 0; ti < 4; ti++) for (int shape = 0; shape < 2; shape++) {
        gguf_tensor *t = NULL;
        for (int l = 0; l < 41 && !t; l++) { char nm[64]; snprintf(nm, sizeof nm, "blk.%d.ffn_%s_exps.weight", l, shape ? "down" : "gate"); t = gguf_find(&g, nm); if (t && (int)t->type != types[ti]) t = NULL; }
        if (!t) continue;
        uint32_t cols = shape ? 512 : 2048, rows = shape ? 2048 : 512;
        size_t one = q4_row_bytes(t->type, cols) * rows;
        struct { uint32_t h[4]; mm_mat m[NE]; } cmd;
        size_t used = 0; float dmin = 1e9f, dmax = 0;
        for (int e = 0; e < NE; e++) {
            cmd.m[e] = (mm_mat){ (uint32_t)used, t->type, rows, cols };
            memcpy(ar + used, (const uint8_t *)t->data + (size_t)(e * 5) * one, one);
            if (types[ti] != 29) for (size_t b = 0; b < one; b += q4_row_bytes(t->type, 256)) { uint16_t u; memcpy(&u, ar + used + b, 2); float d = h2f(u); if (d < dmin) dmin = d; if (d > dmax) dmax = d; }
            used += (one + 127) & ~(size_t)127;
        }
        /* check two matrices */
        uint32_t resp[4] = { 0 };
        cmd.h[0] = 2; cmd.h[1] = 6; cmd.h[2] = 1; cmd.h[3] = 1;
        a[0].buf.pv = &cmd; a[0].buf.nLen = sizeof cmd; a[1].buf.pv = ar; a[1].buf.nLen = cap;
        a[2].buf.pv = resp; a[2].buf.nLen = sizeof resp; a[3].buf.pv = ot; a[3].buf.nLen = chk * 131072;
        memset(ot, 0xff, chk * 131072);
        rc = rinv(h, MAKE_SC(10, 2, 2), a);
        double e2 = 0, r2 = 0, emax = 0;
        uint32_t rp = 65536 / cols;
        for (uint32_t u = 0; u < 32; u++) {
            const uint16_t *w = (const uint16_t *)ot + (size_t)u * 65536;
            q4_dequant_row(t->type, ar + cmd.m[u / 16].off + (size_t)(u % 16) * rp * q4_row_bytes(t->type, cols), ref, 65536);
            for (uint32_t r = 0; r < rp; r++) for (uint32_t c = 0; c < cols; c++) {
                float v = h2f(w[(size_t)(r / 32) * 32 * cols + (c / 2) * 64 + (r % 32) * 2 + (c & 1)]), f = ref[(size_t)r * cols + c], d = v - f;
                e2 += d * d; r2 += (double)f * f; if (fabsf(d) > emax * 1.0) emax = fabsf(d);
            }
        }
        double rel = sqrt(e2 / r2);
        int ok = !rc && !resp[0] && rel < 1e-3;
        bad += !ok;
        printf("%-8s %-4s d %.2e..%.2e  check rc=%d/%d rel err %.2e max %.2e %s\n", q4_type_name(t->type), shape ? "down" : "gate", dmin, dmax, rc, (int)resp[0], rel, emax, ok ? "ok" : "BAD");
        cmd.h[0] = NE; cmd.h[2] = 4; cmd.h[3] = 0;
        for (int th = 1; th <= 6; th += th == 1 ? 1 : 2) {
            cmd.h[1] = (uint32_t)th;
            rc = rinv(h, MAKE_SC(10, 2, 1), a);
            double us = resp[1] / 4.0 / NE;
            printf("    %d threads: %.1f us per matrix, %.1f GB/s packed, %.1f G weights/s\n", th, us, one / us / 1e3, rows * cols / us / 1e3);
            if (th == 6) tw[t->type][shape] = us;
        }
    }
    double tot = 0;
    for (int l = 0; l < 40; l++) for (int k = 0; k < 3; k++) {
        char nm[64]; snprintf(nm, sizeof nm, "blk.%d.ffn_%s_exps.weight", l, kinds[k]);
        gguf_tensor *t = gguf_find(&g, nm);
        if (!t) continue;
        if (t->type > 63 || tw[t->type][k == 2] == 0) { printf("layer %d %s: type %u not covered\n", l, kinds[k], t->type); continue; }
        us_layer[l] += 256 * tw[t->type][k == 2]; tot += 256 * tw[t->type][k == 2];
    }
    printf("all experts of 40 layers: %.2f s (gate: 1.5 s or less)\n", tot / 1e6);
    if (argc > 2) reps = atoi(argv[2]);
    static const char *dn[] = { "blk.4.attn_qkv_gate.weight", "blk.4.ssm_out.weight", "blk.4.hc_attn_down_inject.weight", "blk.4.hc_attn_up.weight", "output_hc_up.weight",
                                "blk.3.attn_q.weight", "blk.3.attn_output.weight", "blk.4.ffn_gate_shexp.weight", "blk.4.ffn_down_shexp.weight", "blk.4.ssm_beta_alpha.weight" };
    uint16_t *X = ralloc(25, 1, 2 << 20), *Y = ralloc(25, 1, 12288 * 256 * 2);
    uint8_t *W = ralloc(25, 1, 32 << 20);
    float *xf = malloc((2 << 20) * 2), *rw = malloc(8192 * 4);
    double dtot = 0;
    {   /* sigmoid (mm_sigmoid4) */
        float *sx = (float *)X, *sy = (float *)Y; const int n = 65536; double mx = 0; float at = 0;
        for (int i = 0; i < n; i++) sx[i] = -20.0f + 40.0f * (float)i / (float)(n - 1);
        uint32_t cmd[5] = { 255, (uint32_t)n, 0, 0, 0 }, resp[4] = { 1 };
        rarg b[5];
        b[0].buf.pv = cmd; b[0].buf.nLen = sizeof cmd; b[1].buf.pv = W; b[1].buf.nLen = 128; b[2].buf.pv = X; b[2].buf.nLen = (size_t)n * 4;
        b[3].buf.pv = resp; b[3].buf.nLen = sizeof resp; b[4].buf.pv = Y; b[4].buf.nLen = (size_t)n * 4;
        rc = rinv(h, MAKE_SC(11, 3, 2), b);
        for (int i = 0; i < n; i++) { double want = 1 / (1 + exp(-(double)sx[i])), e = fabs(sy[i] - want) / want; if (!(e <= mx)) { mx = e; at = sx[i]; } }
        printf("sigmoid: rc %d/%u, largest relative error %.1e at %g %s\n", rc, resp[0], mx, at, mx < 1e-5 ? "ok" : "BAD");
        bad += !(mx < 1e-5);
    }
    for (unsigned i = 0; i < sizeof dn / sizeof *dn; i++) {
        gguf_tensor *t = gguf_find(&g, dn[i]);
        if (!t) continue;
        int K = (int)t->dims[0], M = (int)t->dims[1], Tm = (1 << 20) / K; if (Tm > 256) Tm = 256;
        size_t rb = q4_row_bytes(t->type, K);
        memcpy(W, t->data, rb * M);
        for (int T0 = 0; T0 < 4; T0++) {
            int T = T0 == 0 ? Tm : T0 == 1 ? 33 : T0 == 2 ? 32 : 1;
            unsigned seed = 1;
            for (int j = 0; j < T * K; j++) { float v = 0; for (int q = 0; q < 6; q++) v += (float)rand_r(&seed) / (float)RAND_MAX - 0.5f; _Float16 hv = v; memcpy(&X[j], &hv, 2); xf[j] = hv; }
            uint32_t cmd[5] = { t->type, K, M, T, T0 ? 1 : reps }, resp[4] = { 0 };
            rarg b[5];
            b[0].buf.pv = cmd; b[0].buf.nLen = sizeof cmd; b[1].buf.pv = W; b[1].buf.nLen = rb * M; b[2].buf.pv = X; b[2].buf.nLen = (size_t)T * K * 2;
            b[3].buf.pv = resp; b[3].buf.nLen = sizeof resp; b[4].buf.pv = Y; b[4].buf.nLen = (size_t)((M + 31) / 32) * 32 * ((T + 1) & ~1) * 2;
            memset(Y, 0xff, b[4].buf.nLen);
            rc = rinv(h, MAKE_SC(11, 3, 2), b);
            double e2 = 0, r2 = 0, emax = 0;
            for (int r = 0; r < M; r++) {
                if (r >= 160 && r < M - 100) continue;
                q4_dequant_row(t->type, (const uint8_t *)t->data + rb * r, rw, K);
                for (int tt = 0; tt < T; tt++) {
                    float s = dotf(rw, xf + (size_t)tt * K, K);
                    float d = h2f(Y[(size_t)(r / 32) * ((T + 1) & ~1) * 32 + tt * 32 + r % 32]) - s;
                    e2 += d * d; r2 += (double)s * s; if (fabsf(d) > emax) emax = fabsf(d);
                }
            }
            double rel = sqrt(e2 / r2), us = resp[1] / (double)cmd[4];
            int ok = !rc && !resp[0] && rel < 2e-3;
            bad += !ok;
            printf("%-34s %-5s %5dx%-5d T=%-3d rc %d/%d rel err %.2e %8.0f us %7.0f GMAC/s %s\n", dn[i], q4_type_name(t->type), K, M, T, rc, (int)resp[0], rel, us, (double)K * M * T / us / 1e3, ok ? "ok" : "BAD");
            if (!T0) dtot += us;
        }
    }
    /* Q8_0 at K=512 (UD 3.5 ffn_down_shexp shape), using real Q8_0 weight blocks */
    {
        gguf_tensor *t = gguf_find(&g, "blk.4.hc_attn_down_inject.weight");
        if (t && t->type == Q4_T_Q8_0) {
            const int K = 512, M = 2048, T = 256;
            const size_t rb = q4_row_bytes(Q4_T_Q8_0, K);
            memcpy(W, t->data, rb * M);
            unsigned seed = 3;
            for (int j = 0; j < T * K; j++) { float v = 0; for (int q = 0; q < 6; q++) v += (float)rand_r(&seed) / (float)RAND_MAX - 0.5f; _Float16 hv = v; memcpy(&X[j], &hv, 2); xf[j] = hv; }
            uint32_t cmd[5] = { Q4_T_Q8_0, K, M, T, reps }, resp[4] = { 0 };
            rarg b[5];
            b[0].buf.pv = cmd; b[0].buf.nLen = sizeof cmd; b[1].buf.pv = W; b[1].buf.nLen = rb * M; b[2].buf.pv = X; b[2].buf.nLen = (size_t)T * K * 2;
            b[3].buf.pv = resp; b[3].buf.nLen = sizeof resp; b[4].buf.pv = Y; b[4].buf.nLen = (size_t)((M + 31) / 32) * 32 * ((T + 1) & ~1) * 2;
            memset(Y, 0xff, b[4].buf.nLen);
            rc = rinv(h, MAKE_SC(11, 3, 2), b);
            double e2 = 0, r2 = 0;
            for (int r = 0; r < M; r++) {
                if (r >= 160 && r < M - 100) continue;
                q4_dequant_row(Q4_T_Q8_0, W + rb * r, rw, K);
                for (int tt = 0; tt < T; tt++) {
                    float s = dotf(rw, xf + (size_t)tt * K, K);
                    float d = h2f(Y[(size_t)(r / 32) * ((T + 1) & ~1) * 32 + tt * 32 + r % 32]) - s;
                    e2 += d * d; r2 += (double)s * s;
                }
            }
            double rel = sqrt(e2 / r2), us = resp[1] / (double)cmd[4];
            int ok = !rc && !resp[0] && rel < 2e-3;
            bad += !ok;
            printf("%-34s %-5s %5dx%-5d T=%-3d rc %d/%d rel err %.2e %8.0f us %7.0f GMAC/s %s\n", "q8_0_k512_shexp_shape", "Q8_0", K, M, T, rc, (int)resp[0], rel, us, (double)K * M * T / us / 1e3, ok ? "ok" : "BAD");
        }
    }
    /* Synthetic tests for UD 3.5 formats: Q6_K (dense) and IQ2_S / IQ3_XXS / IQ3_S (experts) */
    {
        static const struct { uint32_t type; int K, M, T; const char *label; } syn[] = {
            { Q4_T_Q4_K,    3072, 3072, 256, "synth_q4_k_k3072_dory" },
            { Q4_T_Q4_0,    2560, 2560, 256, "synth_q4_0_k2560_gemma" },
            { Q4_T_Q4_0,    3840, 3840, 128, "synth_q4_0_k3840_gemma12b" },
            { Q4_T_Q6_K,    2048, 4096, 256, "synth_q6_k_dense" },
            { Q4_T_Q6_K,    2048, 4096,  33, "synth_q6_k_t33" },
            { Q4_T_IQ2_S,   2048,  512, 128, "synth_iq2_s_exp" },
            { Q4_T_IQ3_XXS, 2048,  512, 128, "synth_iq3_xxs_exp" },
            { Q4_T_IQ3_S,   2048,  512, 128, "synth_iq3_s_exp" },
        };
        for (size_t si = 0; si < sizeof syn / sizeof syn[0]; si++) {
            const uint32_t ty = syn[si].type;
            const int K = syn[si].K, M = syn[si].M, T = syn[si].T;
            const size_t rb = q4_row_bytes(ty, K);
            const size_t blk = q4_row_bytes(ty, 256);
            unsigned seed = (unsigned)(101 + si * 37);
            for (size_t k = 0; k < rb * (size_t)M; k++) W[k] = (uint8_t)(rand_r(&seed) & 255);
            /* set valid non-overflowing FP16 block scales (~0.005..0.02) matching real model weights */
            const uint16_t d_pool[4] = { 0x1e00, 0x2000, 0x2200, 0x2400 };
            if (ty == Q4_T_Q4_0) {
                for (int r = 0; r < M; r++)
                    for (int b32 = 0; b32 < K / 32; b32++) {
                        uint16_t dv = d_pool[rand_r(&seed) & 3];
                        memcpy(W + (size_t)r * rb + (size_t)b32 * 18, &dv, 2);
                    }
            } else {
                const size_t d_off = ty == Q4_T_Q6_K ? 208 : 0;
                for (int r = 0; r < M; r++)
                    for (int sb = 0; sb < K / 256; sb++) {
                        uint16_t dv = d_pool[rand_r(&seed) & 3];
                        memcpy(W + (size_t)r * rb + (size_t)sb * blk + d_off, &dv, 2);
                        if (ty == Q4_T_Q4_K) { uint16_t dm = d_pool[rand_r(&seed) & 3]; memcpy(W + (size_t)r * rb + (size_t)sb * blk + 2, &dm, 2); }
                    }
            }
            for (int j = 0; j < T * K; j++) { float v = 0; for (int q = 0; q < 6; q++) v += (float)rand_r(&seed) / (float)RAND_MAX - 0.5f; _Float16 hv = v; memcpy(&X[j], &hv, 2); xf[j] = hv; }
            uint32_t cmd[5] = { ty, (uint32_t)K, (uint32_t)M, (uint32_t)T, (uint32_t)reps }, resp[4] = { 0 };
            rarg b[5];
            b[0].buf.pv = cmd; b[0].buf.nLen = sizeof cmd; b[1].buf.pv = W; b[1].buf.nLen = rb * (size_t)M; b[2].buf.pv = X; b[2].buf.nLen = (size_t)T * K * 2;
            b[3].buf.pv = resp; b[3].buf.nLen = sizeof resp; b[4].buf.pv = Y; b[4].buf.nLen = (size_t)((M + 31) / 32) * 32 * ((T + 1) & ~1) * 2;
            memset(Y, 0xff, b[4].buf.nLen);
            rc = rinv(h, MAKE_SC(11, 3, 2), b);
            double e2 = 0, r2 = 0;
            for (int r = 0; r < M; r++) {
                if (r >= 96 && r < M - 64) continue;
                q4_dequant_row(ty, W + rb * (size_t)r, rw, K);
                for (int tt = 0; tt < T; tt++) {
                    float s = dotf(rw, xf + (size_t)tt * K, K);
                    float d = h2f(Y[(size_t)(r / 32) * ((T + 1) & ~1) * 32 + (size_t)tt * 32 + (size_t)(r % 32)]) - s;
                    e2 += d * d; r2 += (double)s * s;
                }
            }
            double rel = r2 > 0 ? sqrt(e2 / r2) : 1.0, us = resp[1] / (double)cmd[4];
            int ok = !rc && !resp[0] && rel < 2e-3;
            bad += !ok;
            printf("%-34s %-7s %5dx%-5d T=%-3d rc %d/%d rel err %.2e %8.0f us %7.0f GMAC/s %s\n",
                   syn[si].label, q4_type_name(ty), K, M, T, rc, (int)resp[0], rel, us, (double)K * M * T / us / 1e3, ok ? "ok" : "BAD");
        }
    }
    if (argc > 3) {      /* stress: random T, every answer must equal the first one for that T */
        double t0 = now_s(), secs = atof(argv[3]); long n = 0, diff = 0;
        gguf_tensor *t = gguf_find(&g, "blk.4.ssm_out.weight");
        int K = (int)t->dims[0], M = (int)t->dims[1]; size_t rb = q4_row_bytes(t->type, K);
        memcpy(W, t->data, rb * M);
        uint16_t *first = malloc((size_t)M * 128 * 2);
        unsigned seed = 7;
        uint32_t cmd[5] = { t->type, K, M, 128, 1 }, resp[4];
        for (int pass = 0; now_s() - t0 < secs; pass++) {
            int T = pass ? 1 + (int)(rand_r(&seed) % 128) : 128, T2 = (T + 1) & ~1;
            rarg b[5];
            cmd[3] = T;
            b[0].buf.pv = cmd; b[0].buf.nLen = sizeof cmd; b[1].buf.pv = W; b[1].buf.nLen = rb * M; b[2].buf.pv = X; b[2].buf.nLen = (size_t)T * K * 2;
            b[3].buf.pv = resp; b[3].buf.nLen = sizeof resp; b[4].buf.pv = Y; b[4].buf.nLen = (size_t)M * T2 * 2;
            memset(Y, 0xff, b[4].buf.nLen);
            rc = rinv(h, MAKE_SC(11, 3, 2), b);
            if (rc || resp[0]) { printf("stress: rc %d/%d after %ld runs\n", rc, (int)resp[0], n); bad++; break; }
            if (!pass) memcpy(first, Y, (size_t)M * 128 * 2);
            for (int c = 0; c < M / 32; c++) diff += memcmp(Y + (size_t)c * T2 * 32, first + (size_t)c * 128 * 32, (size_t)T * 64) != 0;
            n++;
        }
        printf("stress: %ld runs in %.0f s, %ld columns differ %s\n", n, now_s() - t0, diff, diff ? "BAD" : "ok");
        bad += diff != 0;
        free(first);
    }
    a[0].buf.pv = NULL; a[0].buf.nLen = 0;
    rinv(h, MAKE_SC(1, 0, 0), a);
    rclose(h);
    return bad != 0;
}
