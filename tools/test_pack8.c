/* pack8.h / xpack.h correctness and speed test (int16 hi/lo, int8 T1..T8, SME unpack) */
#include "../src/pack8.h"
#include "../src/sme.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(void) {
    enum { N = 3072, R = 512, MT = 8 };
    const uint32_t ty[] = { Q4_T_Q4_K, Q4_T_Q5_K, Q4_T_Q6_K, Q4_T_IQ4_XS, Q4_T_Q4_0, Q4_T_Q8_0, Q4_T_Q2_0, Q4_T_IQ4_NL };
    const char *nm[] = { "Q4_K", "Q5_K", "Q6_K", "IQ4_XS", "Q4_0", "Q8_0", "Q2_0", "IQ4_NL" };
    const int is_d256[] = { 1, 1, 1, 1, 0, 0, 0, 0 };
    const int nt_list = 8;

    static float x[MT][N], y[N], d16[MT][N / 256];
    static int8_t q16[MT][2 * N];
    static int32_t b16_16[MT][N / 16], b32_16[MT][N / 32], b8_16[MT][N / 8];
    static int8_t q32[MT][N], q32p[(MT / 2) * 2 * N], q256[MT][N], q256p[(MT / 2) * 2 * N];
    static float d32[MT][N / 32], d256[MT][N / 256];
    static int32_t s32[MT][N / 32], b16[MT][N / 16], b32[MT][N / 32];
    p8_act a[MT];
    float o[MT * 8], o1[8], sink = 0;

    for (int t = 0; t < MT; t++) {
        for (int i = 0; i < N; i++) x[t][i] = ((rand() % 2001) * 1e-3f - 1.0f) * (i % 97 ? 1.0f : 5.0f);
        p8_quant(x[t], q16[t], d16[t], b16_16[t], b32_16[t], b8_16[t], N);
        p8_quant_i8_32(x[t], q32[t], d32[t], s32[t], N);
        p8_quant_i8_256(x[t], q256[t], d256[t], b16[t], b32[t], N);
        a[t] = (p8_act){ q16[t], d16[t], b16_16[t], b32_16[t], b8_16[t] };
    }
    for (int pr = 0; pr < MT / 2; pr++) {
        p8_pair_i8(q32[2 * pr], q32[2 * pr + 1], q32p + (size_t)pr * 2 * N, N);
        p8_pair_i8(q256[2 * pr], q256[2 * pr + 1], q256p + (size_t)pr * 2 * N, N);
    }
    p8_i8_batch ia32  = { q32[0],  q32p,  d32[0],  NULL,   s32[0], N / 32,  0,      N / 32 };
    p8_i8_batch ia256 = { q256[0], q256p, d256[0], b16[0], b32[0], N / 256, N / 16, N / 32 };

    int fail = 0;
    for (int k = 0; k < nt_list; k++) {
        const int is_p8 = k < 4;
        size_t rb = q4_row_bytes(ty[k], N), pb = is_p8 ? p8_bytes(ty[k], N) : xp_bytes(ty[k], N);
        uint8_t *w = malloc(rb * R), *p = malloc(pb * (R / 8));
        for (size_t i = 0; i < rb * R; i++) w[i] = (uint8_t)rand();
        q4_type_info ti; q4_type_get(ty[k], &ti);
        const int bl = (int)ti.block_bytes, nb = (int)(rb / ti.block_bytes);
        for (int r = 0; r < R; r++) for (int b = 0; b < nb; b++) {
            uint8_t *z = w + r * rb + b * bl;
            float16_t f = 1e-3f * (1 + rand() % 9);
            memcpy(z + (ty[k] == Q4_T_Q6_K ? 208 : 0), &f, 2);
            if (ty[k] == Q4_T_Q4_K || ty[k] == Q4_T_Q5_K) memcpy(z + 2, &f, 2);
        }
        double tp = now();
        for (int r = 0; r < R; r += 8) {
            if (is_p8) p8_pack(ty[k], w + r * rb, rb, N, p + (r / 8) * pb);
            else       xp_pack(ty[k], w + r * rb, rb, N, p + (r / 8) * pb);
        }
        tp = now() - tp;

        p8_fn f16 = is_p8 ? p8_for(ty[k]) : xp_for(ty[k]);
        p8_i8_fn fi8 = is_p8 ? p8_i8_for(ty[k]) : xp_i8_for(ty[k]);
        const p8_i8_batch *ia = is_d256[k] ? &ia256 : &ia32;

        /* Check int16 error */
        double e16 = 0, nn = 0;
        for (int r = 0; r < 64; r += 8) {
            f16(p + (r / 8) * pb, a, 4, N, o);
            for (int j = 0; j < 8; j++) {
                q4_dequant_row(ty[k], w + (r + j) * rb, y, N);
                for (int t = 0; t < 4; t++) {
                    double s = 0; for (int i = 0; i < N; i++) s += (double)y[i] * x[t][i];
                    e16 += (s - o[8 * t + j]) * (s - o[8 * t + j]); nn += s * s;
                }
            }
        }
        /* Check int8 error & T=1 == T=2..8 bit-exactness */
        double e8 = 0, nn8 = 0; float max_tdiff = 0.0f;
        for (int r = 0; r < 64; r += 8) {
            float ref[MT][8];
            for (int t = 0; t < MT; t++) { fi8(p + (r / 8) * pb, ia, t, 1, N, ref[t]); }
            for (int nt = 2; nt <= MT; nt++) {
                fi8(p + (r / 8) * pb, ia, 0, nt, N, o);
                for (int t = 0; t < nt; t++) for (int j = 0; j < 8; j++) {
                    float df = fabsf(o[8 * t + j] - ref[t][j]);
                    if (df > max_tdiff) max_tdiff = df;
                }
            }
            for (int j = 0; j < 8; j++) {
                q4_dequant_row(ty[k], w + (r + j) * rb, y, N);
                for (int t = 0; t < MT; t++) {
                    double s = 0; for (int i = 0; i < N; i++) s += (double)y[i] * x[t][i];
                    e8 += (s - ref[t][j]) * (s - ref[t][j]); nn8 += s * s;
                }
            }
        }
        double err16 = sqrt(e16 / nn), err8 = sqrt(e8 / nn8);
        if (err16 > 1e-2 || err8 > 3e-2 || max_tdiff > 0.0f) fail = 1;
        printf("%-7s sz x%.2f pack %.2f ns/w | err i16 %.1e i8 %.1e | T1==T2..8 diff %.1e | i8/i16 GMAC/s:",
               nm[k], (double)pb / (8 * rb), tp * 1e9 / N / R, err16, err8, max_tdiff);
        int ts[] = { 1, 2, 4, 8 };
        for (int ti_i = 0; ti_i < 4; ti_i++) {
            int nt = ts[ti_i];
            double t0 = now(); int it = 0;
            do { for (int r = 0; r < R; r += 8) { fi8(p + (r / 8) * pb, ia, 0, nt, N, o); sink += o[0]; } it++; } while (now() - t0 < 0.12);
            double v8 = it * (double)R * N * nt / (now() - t0) * 1e-9;
            double v16 = 0;
            if (nt <= 4) {
                t0 = now(); it = 0;
                do { for (int r = 0; r < R; r += 8) { f16(p + (r / 8) * pb, a, nt, N, o); sink += o[0]; } it++; } while (now() - t0 < 0.12);
                v16 = it * (double)R * N * nt / (now() - t0) * 1e-9;
                printf(" T%d %.1f/%.1f", nt, v8, v16);
            } else {
                printf(" T%d %.1f/-", nt, v8);
            }
        }
        puts("");

        /* Check SME unpack accuracy for Q4_0, Q8_0, and p8 types */
        if (sme_available() && (ty[k] == Q4_T_Q4_0 || ty[k] == Q4_T_Q8_0 || is_p8)) {
            uint16_t *ap = malloc(sme_ap_elems(MT, N) * 2); float sa[MT + 32];
            sme_pack_a(&x[0][0], NULL, MT, N, ap, sa);
            uint16_t *wp = malloc((size_t)32 * N * 2); float sw[32];
            float C[MT * 32], wbuf[32 * N];
            if (ty[k] == Q4_T_Q4_0) {
                xp_q4_0_to_sme16(p, 16, N, (uint32_t *)wp, sw);
                xp_q4_0_to_sme16(p + 2 * pb, 16, N, (uint32_t *)wp + (size_t)(N / 2) * 16, sw + 16);
            } else if (ty[k] == Q4_T_Q8_0) {
                xp_q8_0_to_sme16(p, 16, N, (uint32_t *)wp, sw);
                xp_q8_0_to_sme16(p + 2 * pb, 16, N, (uint32_t *)wp + (size_t)(N / 2) * 16, sw + 16);
            } else {
                for (int blk = 0; blk < 4; blk++) p8_dequant8(ty[k], p + blk * pb, N, wbuf + (size_t)blk * 8 * N);
                sme_pack_w(wbuf, 32, N, wp, sw);
            }
            sme_gemm_panel(ap, sa, MT, N, wp, sw, 32, C, 32, 0);
            double es = 0, nns = 0;
            for (int r = 0; r < 32; r++) {
                q4_dequant_row(ty[k], w + r * rb, y, N);
                for (int t = 0; t < MT; t++) {
                    double s = 0; for (int i = 0; i < N; i++) s += (double)y[i] * x[t][i];
                    es += (s - C[t * 32 + r]) * (s - C[t * 32 + r]); nns += s * s;
                }
            }
            double errs = sqrt(es / nns);
            if (errs > 3e-3) fail = 1;
            printf("   SME f16 rel err: %.1e%s\n", errs, errs > 3e-3 ? " [FAIL]" : "");
            free(ap); free(wp);
        }
        (void)o1;
        free(w); free(p);
    }
    return fail || sink == 1.234567e30f;
}
