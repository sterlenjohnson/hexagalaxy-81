#pragma once
/* Column-stored Q4_K / Q6_K matrix for products with mostly-zero inputs (the output
 * matrix of a ReLU MLP): only the columns of non-zero inputs are read. Weights are
 * exactly those of the GGUF blocks. Rows are cut into chunks of R = COLS_CR; per chunk
 * and 256 columns:  d f16[R] (dmin f16[R]) | scale[groups][R] (min[groups][R]) |
 * per column: R / 64 strips of 64 rows, each low nibbles[32] (high two bits[16]). */
#include "rt.h"
typedef struct { uint32_t type; uint8_t *w; int n_in, n_out; size_t bb; long long file_off; } colmat;   /* bb: bytes per chunk and 256 columns */
#ifndef COLS_CR
#define COLS_CR 64                                             /* rows per chunk, multiple of 64 */
#endif
#ifndef COLS_PF
#define COLS_PF 3                                              /* columns fetched ahead */
#endif
static size_t cols_bb(uint32_t type) { return type == Q4_T_Q6_K ? 210 * COLS_CR : type == Q4_T_Q4_K ? 148 * COLS_CR : 0; }
static __attribute__((unused)) int cols_ok(const gguf_tensor *t) { return cols_bb(t->type) && t->dims[0] % 256 == 0 && t->dims[1] % COLS_CR == 0; }
typedef struct { const uint8_t *raw; uint8_t *out; uint32_t type; size_t rb; int nb; atomic_int next; } cpjob;
static void cols_pack_worker(void *a, int tid, int nt, int n) {
    (void)tid; (void)nt; (void)n; cpjob *J = a; int b; const int q6 = J->type == Q4_T_Q6_K, G = q6 ? 16 : 8, cs = q6 ? 48 : 32; const size_t bl = J->rb / (size_t)J->nb;
    uint8_t *c = malloc(256 * COLS_CR);
    while ((b = atomic_fetch_add(&J->next, 1)) < J->nb) {
        uint8_t *o = J->out + (size_t)b * cols_bb(J->type), sc[16], mn[8], dm[2], *so = o + (q6 ? 2 : 4) * COLS_CR, *q = so + 16 * COLS_CR; memset(q, 0, (size_t)4 * COLS_CR * cs);
        for (int r = 0; r < COLS_CR; r++) {
            p8_decode(J->type, J->raw + (size_t)r * J->rb + (size_t)b * bl, c + r * 256, sc, mn, o + 2 * r, dm); if (!q6) memcpy(o + 2 * COLS_CR + 2 * r, dm, 2);
            for (int g = 0; g < G; g++) { so[g * COLS_CR + r] = sc[g]; if (!q6) so[(8 + g) * COLS_CR + r] = mn[g]; }
        }
        for (int i = 0; i < 256; i++) for (int s = 0; s < COLS_CR / 64; s++) {
            uint8_t *u = q + ((size_t)i * (COLS_CR / 64) + s) * cs;
            for (int j = 0; j < 16; j++) {
                const int e[4] = { c[(s * 64 + j) * 256 + i], c[(s * 64 + 16 + j) * 256 + i], c[(s * 64 + 32 + j) * 256 + i], c[(s * 64 + 48 + j) * 256 + i] };
                u[j] = (uint8_t)((e[0] & 15) | (e[1] & 15) << 4); u[16 + j] = (uint8_t)((e[2] & 15) | (e[3] & 15) << 4);
                if (q6) u[32 + j] = (uint8_t)((e[0] >> 4) | (e[1] >> 4) << 2 | (e[2] >> 4) << 4 | (e[3] >> 4) << 6);
            }
        }
    }
    free(c);
}
static __attribute__((unused)) colmat cols_load(rt *m, const gguf_tensor *t) {
    const long long foff = (long long)((const uint8_t *)t->data - (const uint8_t *)m->g.maps[0]);
    colmat c = { t->type, NULL, (int)t->dims[0], (int)t->dims[1], cols_bb(t->type), foff }; const size_t rb = q4_row_bytes(t->type, t->dims[0]), cb = c.bb * (size_t)(c.n_in / 256);
    c.w = dalloc(cb * (size_t)(c.n_out / COLS_CR)); uint8_t *raw = malloc(rb * COLS_CR);
    for (int r = 0; r < c.n_out; r += COLS_CR) {
        gguf_tensor part = *t; part.data = (uint8_t *)(uintptr_t)t->data + (size_t)r * rb; rt_readw(m, &part, raw, rb * COLS_CR);
        cpjob J = { raw, c.w + (size_t)(r / COLS_CR) * cb, t->type, rb, c.n_in / 256, 0 }; pool_run(m->pool, cols_pack_worker, &J, m->nth);
    }
    free(raw); return c;
}

/* ---- y [T][n_out] = W x, x >= 0 and mostly 0 ---- */
typedef struct { int *first, *cnt; uint16_t *idx; int16_t *v; float *s; int32_t *gs; int n_in, nb; } colact;
typedef struct { const colmat *c; const float *x; colact *a; float lim; } cijob;
static void cols_in_worker(void *a, int tid, int nt, int n_) {
    cijob *J = a; colact *A = J->a; const int nb = A->nb, n_in = A->n_in;
    const int need_gs = J->c->type != Q4_T_Q6_K;
    for (int t = n_ * tid / nt; t < n_ * (tid + 1) / nt; t++) {
        uint16_t *ix = A->idx + (size_t)t * n_in; int16_t *vv = A->v + (size_t)t * n_in; int pos = 0;
        for (int b = 0; b < nb; b++) {
            const float *p = J->x + (size_t)t * n_in + b * 256;
            float32x4_t mx = vdupq_n_f32(0), sm = mx;
            for (int i = 0; i < 256; i += 4) { float32x4_t q = vld1q_f32(p + i); mx = vmaxq_f32(mx, q); sm = vaddq_f32(sm, q); }
            const float s = fmaxf(vmaxvq_f32(mx) / 16256.0f, vaddvq_f32(sm) / J->lim), iv = s > 0 ? 1.0f / s : 0;
            const int f0 = t * n_in + pos;
            A->first[t * nb + b] = f0; A->s[t * nb + b] = s;
            int32_t *gs = need_gs ? A->gs + ((size_t)t * nb + b) * 8 : NULL;
            if (gs) memset(gs, 0, sizeof(int32_t) * 8);
            if (s > 0) for (int i = 0; i < 256; i += 4) {
                if (vmaxvq_f32(vld1q_f32(p + i)) <= 0) continue;
                for (int j = i; j < i + 4; j++) if (p[j] > 0) {
                    const int v = (int)(p[j] * iv + 0.5f);
                    if (v) { ix[pos] = (uint16_t)j; vv[pos++] = (int16_t)v; if (gs) gs[j >> 5] += v; }
                }
            }
            A->cnt[t * nb + b] = (t * n_in + pos) - f0;
        }
    }
}
static __attribute__((unused)) colact cols_inputs(rt *m, const colmat *c, const float *x, int T, uint64_t *on) {
    const int nb = c->n_in / 256; const float lim = c->type == Q4_T_Q6_K ? 520000.0f : 2200000.0f;   /* keeps every int32 sum in range */
    colact a = {
        rt_sget(m, sizeof(int) * (size_t)(T * nb)),
        rt_sget(m, sizeof(int) * (size_t)(T * nb)),
        rt_sget(m, 2 * (size_t)T * c->n_in),
        rt_sget(m, 2 * (size_t)T * c->n_in),
        rt_sgetf(m, (size_t)T * nb),
        c->type != Q4_T_Q6_K ? rt_sget(m, sizeof(int32_t) * 8 * (size_t)T * nb) : NULL,
        c->n_in, nb
    };
    cijob J = { c, x, &a, lim };
    if (T >= 4) pool_run(m->pool, cols_in_worker, &J, T); else cols_in_worker(&J, 0, 1, T);
    if (on) { uint64_t tot = 0; for (int i = 0; i < T * nb; i++) tot += (uint64_t)a.cnt[i]; *on += tot; }
    return a;
}
typedef struct { const colmat *c; const colact *a; float *y; int T; atomic_int next; } cjob;
static inline __attribute__((always_inline)) void cols_strip(int q6, const uint8_t *sc, const uint8_t *q, const uint16_t *idx, const int16_t *v, int n, int s, int32_t *out) {
    const int cs = q6 ? 48 : 32, sh = q6 ? 4 : 5; const uint8x16_t m4 = vdupq_n_u8(15), m6 = vdupq_n_u8(63), c32 = vdupq_n_u8(32);
    int32x4_t a[16]; for (int i = 0; i < 16; i++) a[i] = vdupq_n_s32(0);
    int last_g = -1; int8x16_t z[4];
    for (int u = 0; u < n; u++) {
        const uint16_t col = idx[u]; const int g = col >> sh;
        const uint8_t *p = q + ((size_t)col * (COLS_CR / 64) + s) * cs; const int16_t x = v[u];
        if (!s && u + COLS_PF < n) { const uint8_t *f = q + (size_t)idx[u + COLS_PF] * (COLS_CR / 64) * cs; for (int i = 0; i < COLS_CR / 64 * cs; i += 64) __builtin_prefetch(f + i); }
        if (g != last_g) {
            const int8_t *gp = (const int8_t *)(sc + g * COLS_CR + s * 64);
            z[0] = vld1q_s8(gp); z[1] = vld1q_s8(gp + 16); z[2] = vld1q_s8(gp + 32); z[3] = vld1q_s8(gp + 48);
            last_g = g;
        }
        const uint8x16_t l0 = vld1q_u8(p), l1 = vld1q_u8(p + 16); uint8x16_t c[4];
        if (q6) {
            const uint8x16_t h = vld1q_u8(p + 32);
            c[0] = vandq_u8(vsliq_n_u8(l0, h, 4), m6); c[1] = vandq_u8(vsriq_n_u8(vshlq_n_u8(h, 2), l0, 4), m6); c[2] = vandq_u8(vsliq_n_u8(l1, vshrq_n_u8(h, 4), 4), m6); c[3] = vandq_u8(vsriq_n_u8(vshrq_n_u8(h, 2), l1, 4), m6);
            for (int i = 0; i < 4; i++) c[i] = vsubq_u8(c[i], c32);
        } else { c[0] = vandq_u8(l0, m4); c[1] = vshrq_n_u8(l0, 4); c[2] = vandq_u8(l1, m4); c[3] = vshrq_n_u8(l1, 4); }
        for (int i = 0; i < 4; i++) {
            const int8x16_t w = vreinterpretq_s8_u8(c[i]); const int16x8_t lo = vmull_s8(vget_low_s8(w), vget_low_s8(z[i])), hi = vmull_high_s8(w, z[i]);
            a[4 * i] = vmlal_n_s16(a[4 * i], vget_low_s16(lo), x); a[4 * i + 1] = vmlal_high_n_s16(a[4 * i + 1], lo, x); a[4 * i + 2] = vmlal_n_s16(a[4 * i + 2], vget_low_s16(hi), x); a[4 * i + 3] = vmlal_high_n_s16(a[4 * i + 3], hi, x);
        }
    }
    for (int i = 0; i < 16; i++) vst1q_s32(out + 4 * i, a[i]);
}
/* merge-walk up to 4 tokens in ascending column order so each active column is unpacked once */
static inline __attribute__((always_inline)) void cols_strip_mt(int q6, const uint8_t *sc, const uint8_t *q,
        const uint16_t *const ix[4], const int16_t *const vv[4], const int nn[4], int nt, int s, int32_t out[4][64]) {
    const int cs = q6 ? 48 : 32, sh = q6 ? 4 : 5; const uint8x16_t m4 = vdupq_n_u8(15), m6 = vdupq_n_u8(63), c32 = vdupq_n_u8(32);
    int p_[4] = { 0 }; memset(out, 0, sizeof(int32_t) * (size_t)nt * 64);
    int last_g = -1; int8x16_t z[4];
    for (;;) {
        int col = 256;
        for (int t = 0; t < nt; t++) if (p_[t] < nn[t] && ix[t][p_[t]] < col) col = ix[t][p_[t]];
        if (col == 256) break;
        const int g = col >> sh;
        if (g != last_g) {
            const int8_t *gp = (const int8_t *)(sc + g * COLS_CR + s * 64);
            z[0] = vld1q_s8(gp); z[1] = vld1q_s8(gp + 16); z[2] = vld1q_s8(gp + 32); z[3] = vld1q_s8(gp + 48);
            last_g = g;
        }
        const uint8_t *ptr = q + ((size_t)col * (COLS_CR / 64) + s) * cs;
        const uint8x16_t l0 = vld1q_u8(ptr), l1 = vld1q_u8(ptr + 16); uint8x16_t c[4];
        if (q6) {
            const uint8x16_t h = vld1q_u8(ptr + 32);
            c[0] = vandq_u8(vsliq_n_u8(l0, h, 4), m6); c[1] = vandq_u8(vsriq_n_u8(vshlq_n_u8(h, 2), l0, 4), m6); c[2] = vandq_u8(vsliq_n_u8(l1, vshrq_n_u8(h, 4), 4), m6); c[3] = vandq_u8(vsriq_n_u8(vshrq_n_u8(h, 2), l1, 4), m6);
            for (int i = 0; i < 4; i++) c[i] = vsubq_u8(c[i], c32);
        } else { c[0] = vandq_u8(l0, m4); c[1] = vshrq_n_u8(l0, 4); c[2] = vandq_u8(l1, m4); c[3] = vshrq_n_u8(l1, 4); }
        int16x8_t wlo[4], whi[4];
        for (int i = 0; i < 4; i++) { const int8x16_t w = vreinterpretq_s8_u8(c[i]); wlo[i] = vmull_s8(vget_low_s8(w), vget_low_s8(z[i])); whi[i] = vmull_high_s8(w, z[i]); }
        for (int t = 0; t < nt; t++) {
            if (p_[t] >= nn[t] || ix[t][p_[t]] != col) continue;
            const int16_t x = vv[t][p_[t]++]; int32_t *o = out[t];
            if (!s && p_[t] + 1 < nn[t]) __builtin_prefetch(q + (size_t)ix[t][p_[t] + 1] * (COLS_CR / 64) * cs);
            for (int i = 0; i < 4; i++) {
                vst1q_s32(o + 16 * i,      vmlal_n_s16(vld1q_s32(o + 16 * i),      vget_low_s16(wlo[i]), x));
                vst1q_s32(o + 16 * i + 4,  vmlal_high_n_s16(vld1q_s32(o + 16 * i + 4),  wlo[i], x));
                vst1q_s32(o + 16 * i + 8,  vmlal_n_s16(vld1q_s32(o + 16 * i + 8),  vget_low_s16(whi[i]), x));
                vst1q_s32(o + 16 * i + 12, vmlal_high_n_s16(vld1q_s32(o + 16 * i + 12), whi[i], x));
            }
        }
    }
}
static void cols_worker(void *a, int tid, int nt_, int n_) {
    (void)tid; (void)nt_; (void)n_; cjob *J = a; const colmat *c = J->c; const colact *A = J->a; const int nb = c->n_in / 256, q6 = c->type == Q4_T_Q6_K; int k;
    while ((k = atomic_fetch_add_explicit(&J->next, 1, memory_order_relaxed)) < c->n_out / COLS_CR) {
        const uint8_t *w = c->w + (size_t)k * nb * c->bb;
        for (int t = 0; t < J->T; t++) memset(J->y + (size_t)t * c->n_out + k * COLS_CR, 0, 4 * COLS_CR);
        for (int b = 0; b < nb; b++, w += c->bb) {
            const float16_t *d = (const float16_t *)(const void *)w, *dm = d + COLS_CR; const uint8_t *sc = w + (q6 ? 2 : 4) * COLS_CR, *q = sc + 16 * COLS_CR;
            for (int t0 = 0; t0 < J->T; t0 += 4) {
                const int nt = J->T - t0 < 4 ? J->T - t0 : 4;
                const uint16_t *ix[4]; const int16_t *vv[4]; int nn[4], any = 0;
                for (int j = 0; j < nt; j++) {
                    const int t = t0 + j, f = A->first[t * nb + b], n = A->cnt[t * nb + b];
                    ix[j] = A->idx + f; vv[j] = A->v + f; nn[j] = n; any += n > 0;
                }
                if (!any) continue;
                int32_t s[4][COLS_CR];
                if (nt == 1 || any == 1) {
                    for (int j = 0; j < nt; j++) if (nn[j]) {
                        for (int h = 0; h < COLS_CR / 64; h++) if (q6) cols_strip(1, sc, q, ix[j], vv[j], nn[j], h, s[j] + 64 * h); else cols_strip(0, sc, q, ix[j], vv[j], nn[j], h, s[j] + 64 * h);
                    }
                } else if (COLS_CR == 64) {
                    if (q6) cols_strip_mt(1, sc, q, ix, vv, nn, nt, 0, s); else cols_strip_mt(0, sc, q, ix, vv, nn, nt, 0, s);
                } else {
                    for (int h = 0; h < COLS_CR / 64; h++) {
                        int32_t st[4][64];
                        if (q6) cols_strip_mt(1, sc, q, ix, vv, nn, nt, h, st); else cols_strip_mt(0, sc, q, ix, vv, nn, nt, h, st);
                        for (int j = 0; j < nt; j++) memcpy(s[j] + 64 * h, st[j], 4 * 64);
                    }
                }
                for (int j = 0; j < nt; j++) if (nn[j]) {
                    const int t = t0 + j; float *y = J->y + (size_t)t * c->n_out + k * COLS_CR; const float sx = A->s[t * nb + b];
                    int32_t mm[COLS_CR];
                    if (!q6) {
                        const int32_t *gs = A->gs + ((size_t)t * nb + b) * 8;
                        memset(mm, 0, sizeof mm);
                        for (int g = 0; g < 8; g++) if (gs[g]) {
                            const uint8_t *mn = sc + (8 + g) * COLS_CR;
                            for (int r = 0; r < COLS_CR; r += 8) {
                                uint16x8_t z = vmovl_u8(vld1_u8(mn + r));
                                vst1q_s32(mm + r, vmlaq_n_s32(vld1q_s32(mm + r), vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(z))), gs[g]));
                                vst1q_s32(mm + r + 4, vmlaq_n_s32(vld1q_s32(mm + r + 4), vreinterpretq_s32_u32(vmovl_high_u16(z)), gs[g]));
                            }
                        }
                    }
                    for (int r = 0; r < COLS_CR; r += 4) {
                        float32x4_t z = vmulq_f32(vcvtq_f32_s32(vld1q_s32(s[j] + r)), vcvt_f32_f16(vld1_f16(d + r)));
                        if (!q6) z = vfmsq_f32(z, vcvtq_f32_s32(vld1q_s32(mm + r)), vcvt_f32_f16(vld1_f16(dm + r)));
                        vst1q_f32(y + r, vfmaq_n_f32(vld1q_f32(y + r), z, sx));
                    }
                }
            }
        }
    }
}
static __attribute__((unused)) void cols_mul(rt *m, const colmat *c, const float *x, float *y, int T, uint64_t *on) {
    colact a = cols_inputs(m, c, x, T, on); cjob J = { c, &a, y, T, 0 }; pool_run(m->pool, cols_worker, &J, m->nth);
}
