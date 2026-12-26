#pragma once
/* Shared by the picture and sound encoders (vision.c, audio.c): transformer pieces that
 * work on [T][E] float rows. Large products run on the matrix unit (SME, f16 with a power
 * of two scale per row); weights stay in the mapped file and are converted panel by panel,
 * so an encoder needs no memory of its own beyond the activations. */
#include "gguf.h"
#include "pool.h"
#include "quant.h"
#include "rt.h"
#include "sme.h"
#define ENC_BUF 10
typedef struct { pool_t *pool; int nth, sme; double t[3]; void *b[17][ENC_BUF]; size_t bn[17][ENC_BUF]; } enc;      /* t: seconds in products, attention, per-row work */
typedef struct { uint32_t type; const uint8_t *w; int n_in, n_out; const float *bias; } emat;

float *aud_mel_gemma(enc *e, const float *x, size_t n, int mel, int *T);      /* audio.c: log mel spectrum [T][mel], 100 rows per second */
static inline void enc_init(enc *e, int nth) { e->nth = nth; e->pool = pool_create(nth); e->sme = envi("FOLD8_SME", 1) && sme_available(); }
static inline void *enc_alloc(size_t n) { void *p = NULL; if (posix_memalign(&p, 64, n + 64)) { fprintf(stderr, "out of memory\n"); abort(); } return p; }
static inline float *enc_f(size_t n) { return (float *)enc_alloc(n * 4); }

/* reusable buffers, one row per thread (row 16: shared): fresh pages for every product cost more than the arithmetic of small ones */
static inline void *enc_buf(enc *e, int tid, int k, size_t n) { if (e->bn[tid][k] < n) { free(e->b[tid][k]); e->b[tid][k] = enc_alloc(n); e->bn[tid][k] = n; } return e->b[tid][k]; }
static inline void enc_free(enc *e) { pool_destroy(e->pool); for (int t = 0; t < 17; t++) for (int k = 0; k < ENC_BUF; k++) free(e->b[t][k]); }

/* y [T][ldy] at column c0 = x [T][n_in] * W^T + bias */
typedef struct { enc *e; const emat *m; const float *x; int T; float *y; size_t ldy; uint16_t *ap; float *sa; atomic_int next; int stage; } emul;
static __attribute__((unused)) void enc_mul_worker(void *a, int tid, int nt, int n) {
    emul *j = a; const emat *m = j->m; const int K = m->n_in; (void)n; const size_t rb = q4_row_bytes(m->type, (uint64_t)K);
    if (j->stage == 0) { const int tb = (j->T + 31) / 32 * 2; sme_pack_a_range(j->x, NULL, j->T, K, j->ap, j->sa, tb * tid / nt, tb * (tid + 1) / nt); return; }
    float *wf = enc_buf(j->e, tid, 0, (size_t)128 * K), sw[32]; uint16_t *wp = j->ap ? enc_buf(j->e, tid, 1, (size_t)64 * K) : NULL; int r0;
    while ((r0 = atomic_fetch_add(&j->next, 32)) < m->n_out) {
        const int nr = m->n_out - r0 < 32 ? m->n_out - r0 : 32;
        for (int r = 0; r < nr; r++) q4_dequant_row(m->type, m->w + (size_t)(r0 + r) * rb, wf + (size_t)r * K, (uint64_t)K);
        if (j->ap) { sme_pack_w(wf, nr, K, wp, sw); sme_gemm_panel(j->ap, j->sa, j->T, K, wp, sw, nr, j->y, j->ldy, (size_t)r0); }
        else for (int t = 0; t < j->T; t++) for (int r = 0; r < nr; r++) j->y[(size_t)t * j->ldy + (size_t)(r0 + r)] = dotf(wf + (size_t)r * K, j->x + (size_t)t * K, K);
        if (m->bias) for (int t = 0; t < j->T; t++) { float *y = j->y + (size_t)t * j->ldy + r0; for (int r = 0; r < nr; r++) y[r] += m->bias[r0 + r]; }
    }
}
static __attribute__((unused)) void enc_mul(enc *e, const emat *m, const float *x, int T, float *y, size_t ldy) {
    const double t0 = now(); emul j = { .e = e, .m = m, .x = x, .T = T, .y = y, .ldy = ldy };
    if (e->sme && T >= 8 && m->n_in % 8 == 0) {
        j.ap = enc_buf(e, 16, 0, sme_ap_elems(T, m->n_in) * 2); j.sa = enc_buf(e, 16, 1, 4 * ((size_t)T + 32));
        pool_run(e->pool, enc_mul_worker, &j, e->nth);
    }
    j.stage = 1; pool_run(e->pool, enc_mul_worker, &j, e->nth); e->t[0] += now() - t0;
}

/* rotary position: cos/sin [T][hd/2]; pair i is (i, i + hd/2), or (2i, 2i + 1) when adjacent */
typedef struct { const float *c, *s; int adjacent; } erope;
/* out [T][H*hd] = attention of q [T][H*hd] over k, v [S][H*hd]; all rows see all S (or only 0..t when causal) */
typedef struct { enc *e; const float *q, *k, *v; int T, S, H, hd, causal, sme; const erope *ro; float *out; atomic_int next; } eattn;
static inline void enc_rot(float *x, const erope *r, int t, int hd) {
    const int h = hd / 2; const float *c = r->c + (size_t)t * h, *s = r->s + (size_t)t * h;
    for (int i = 0; i < h; i++) { const int a = r->adjacent ? 2 * i : i, b = r->adjacent ? 2 * i + 1 : i + h; const float u = x[a], w = x[b]; x[a] = u * c[i] - w * s[i]; x[b] = u * s[i] + w * c[i]; }
}
static inline void enc_softmax(float *x, int n) {
    float mx = -INFINITY; for (int i = 0; i < n; i++) if (x[i] > mx) mx = x[i];
    float32x4_t m = vdupq_n_f32(mx), sum = vdupq_n_f32(0); int i = 0; float s = 0;
    for (; i + 4 <= n; i += 4) { float32x4_t e = vexp(vsubq_f32(vld1q_f32(x + i), m)); vst1q_f32(x + i, e); sum = vaddq_f32(sum, e); }
    for (; i < n; i++) { x[i] = expf(x[i] - mx); s += x[i]; }
    s = 1.0f / (s + vaddvq_f32(sum)); for (i = 0; i < n; i++) x[i] *= s;
}
#define ENC_QB 64
static int enc_prof; static double enc_pt[6];
static __attribute__((unused)) void enc_attn_worker(void *a, int tid, int nt, int n) {
    eattn *j = a; const int hd = j->hd, S = j->S, T = j->T, S8 = (S + 7) & ~7; const size_t E = (size_t)j->H * hd; int h; (void)nt; (void)n;
#define BF(k, n) enc_buf(j->e, tid, k, 4 * (size_t)(n))
    float *kb = BF(0, (size_t)(S + 32) * hd), *vt = BF(1, (size_t)S8 * (size_t)(hd + 32)), *sc = BF(2, (size_t)ENC_QB * (size_t)(S + 64)), *qb = BF(3, (size_t)ENC_QB * hd);
    const int kp = (S + 31) / 32, vp = (hd + 31) / 32; uint16_t *wk = NULL, *wv = NULL, *ap = NULL; float *sk = NULL, *sv = NULL, sa[ENC_QB + 32];
    if (j->sme) { wk = BF(4, (size_t)kp * 16 * hd); wv = BF(5, (size_t)vp * 16 * S8); sk = BF(6, (size_t)kp * 32); sv = BF(7, (size_t)vp * 32); ap = BF(8, sme_ap_elems(ENC_QB, S8 > hd ? S8 : hd) / 2 + 16); }
    const float scale = 1.0f / sqrtf((float)hd); double *pt = enc_pt; (void)pt;
#define TK(i) if (enc_prof && !tid) { const double q = now(); pt[i] += q - tt; tt = q; }
    double tt = enc_prof ? now() : 0;
    while ((h = atomic_fetch_add(&j->next, 1)) < j->H) {
        for (int s = 0; s < S; s++) {
            float *k = kb + (size_t)s * hd; memcpy(k, j->k + (size_t)s * E + (size_t)h * hd, 4 * (size_t)hd); if (j->ro) enc_rot(k, j->ro, s, hd);
            const float *v = j->v + (size_t)s * E + (size_t)h * hd; for (int d = 0; d < hd; d++) vt[(size_t)d * S8 + s] = v[d];
        }
        for (int s = S; s < S8; s++) for (int d = 0; d < hd; d++) vt[(size_t)d * S8 + s] = 0;
        if (j->sme) {
            for (int p = 0; p < kp; p++) sme_pack_w(kb + (size_t)p * 32 * hd, S - 32 * p < 32 ? S - 32 * p : 32, hd, wk + (size_t)p * 32 * hd, sk + 32 * p);
            for (int p = 0; p < vp; p++) sme_pack_w(vt + (size_t)p * 32 * S8, hd - 32 * p < 32 ? hd - 32 * p : 32, S8, wv + (size_t)p * 32 * S8, sv + 32 * p);
        }
        TK(0)
        const size_t ls = (size_t)S + 64;
        for (int t0 = 0; t0 < T; t0 += ENC_QB) {
            const int n1 = T - t0 < ENC_QB ? T - t0 : ENC_QB; float *o = j->out + (size_t)t0 * E;
            for (int t = 0; t < n1; t++) { float *q = qb + (size_t)t * hd; memcpy(q, j->q + (size_t)(t0 + t) * E + (size_t)h * hd, 4 * (size_t)hd); if (j->ro) enc_rot(q, j->ro, t0 + t, hd); for (int d = 0; d < hd; d++) q[d] *= scale; }
            if (j->sme) { sme_pack_a(qb, NULL, n1, hd, ap, sa); for (int p = 0; p < kp; p++) sme_gemm_panel(ap, sa, n1, hd, wk + (size_t)p * 32 * hd, sk + 32 * p, S - 32 * p < 32 ? S - 32 * p : 32, sc, ls, (size_t)p * 32); }
            else for (int t = 0; t < n1; t++) for (int s = 0; s < S; s++) sc[(size_t)t * ls + (size_t)s] = dotf(qb + (size_t)t * hd, kb + (size_t)s * hd, hd);
            TK(1)
            for (int t = 0; t < n1; t++) { float *x = sc + (size_t)t * ls; const int m = j->causal ? t0 + t + 1 : S; enc_softmax(x, m); for (int s = m; s < S8; s++) x[s] = 0; }
            TK(2)
            if (j->sme) {
                /* rows of sc are ls apart: close the gap for packing */
                for (int t = 1; t < n1; t++) memmove(sc + (size_t)t * S8, sc + (size_t)t * ls, 4 * (size_t)S8);
                sme_pack_a(sc, NULL, n1, S8, ap, sa); TK(3) for (int p = 0; p < vp; p++) sme_gemm_panel(ap, sa, n1, S8, wv + (size_t)p * 32 * S8, sv + 32 * p, hd - 32 * p < 32 ? hd - 32 * p : 32, o, E, (size_t)h * hd + (size_t)p * 32);
            } else for (int t = 0; t < n1; t++) for (int d = 0; d < hd; d++) o[(size_t)t * E + (size_t)h * hd + (size_t)d] = dotf(sc + (size_t)t * ls, vt + (size_t)d * S8, S8);
            TK(4)
        }
    }
}
static __attribute__((unused)) void enc_attn(enc *e, const float *q, const float *k, const float *v, int T, int S, int H, int hd, int causal, const erope *ro, float *out) {
    eattn j = { e, q, k, v, T, S, H, hd, causal, e->sme && T >= 4 && hd % 8 == 0, ro, out, 0 }; const double t0 = now(); pool_run(e->pool, enc_attn_worker, &j, e->nth); e->t[1] += now() - t0;
}

/* per-row work: layer norm, GELU, additions */
typedef struct { float *y; const float *x, *w, *b; int E; float eps; int op; } erow;
enum { ENC_NORM, ENC_GELU, ENC_GELU_ERF, ENC_ADD };
static inline float32x4_t vgelu_tanh(float32x4_t x) { /* 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))) */
    float32x4_t u = vmulq_n_f32(vfmaq_f32(x, vmulq_n_f32(x, 0.044715f), vmulq_f32(x, x)), 0.79788456080286535588f);
    return vmulq_f32(x, vsigm(vaddq_f32(u, u)));
}
static inline float32x4_t vgelu_erf(float32x4_t x) { /* erf by Abramowitz & Stegun 7.1.26, error 1.5e-7 */
    const float32x4_t one = vdupq_n_f32(1), a = vmulq_n_f32(vabsq_f32(x), 0.70710678118654752f), t = vdivq_f32(one, vfmaq_n_f32(one, a, 0.3275911f));
    float32x4_t p = vfmaq_f32(vdupq_n_f32(-1.453152027f), vdupq_n_f32(1.061405429f), t); p = vfmaq_f32(vdupq_n_f32(1.421413741f), p, t); p = vfmaq_f32(vdupq_n_f32(-0.284496736f), p, t); p = vfmaq_f32(vdupq_n_f32(0.254829592f), p, t);
    const float32x4_t q = vmulq_n_f32(vmulq_f32(vmulq_f32(p, t), vexp(vnegq_f32(vmulq_f32(a, a)))), 0.5f);     /* half of 1 - erf(|x|) */
    return vmulq_f32(x, vbslq_f32(vcltzq_f32(x), q, vsubq_f32(one, q)));
}
static __attribute__((unused)) void enc_row_worker(void *a, int tid, int nt, int n) {
    erow *j = a; const int E = j->E;
    for (int t = (int)((long)n * tid / nt); t < (int)((long)n * (tid + 1) / nt); t++) {
        const float *x = j->x + (size_t)t * E; float *y = j->y + (size_t)t * E; int i = 0;
        if (j->op == ENC_NORM) {
            double s = 0; for (i = 0; i < E; i++) s += x[i]; const float mu = (float)(s / E); float32x4_t q = vdupq_n_f32(0), m = vdupq_n_f32(mu);
            for (i = 0; i + 4 <= E; i += 4) { float32x4_t d = vsubq_f32(vld1q_f32(x + i), m); q = vfmaq_f32(q, d, d); }
            const float k = 1.0f / sqrtf(vaddvq_f32(q) / (float)E + j->eps); for (i = 0; i < E; i++) y[i] = (x[i] - mu) * k * j->w[i] + (j->b ? j->b[i] : 0);
        } else if (j->op == ENC_GELU) { for (; i + 4 <= E; i += 4) vst1q_f32(y + i, vgelu_tanh(vld1q_f32(x + i))); for (; i < E; i++) y[i] = 0.5f * x[i] * (1 + tanhf(0.79788456f * (x[i] + 0.044715f * x[i] * x[i] * x[i]))); }
        else if (j->op == ENC_GELU_ERF) { for (; i + 4 <= E; i += 4) vst1q_f32(y + i, vgelu_erf(vld1q_f32(x + i))); for (; i < E; i++) y[i] = 0.5f * x[i] * (1 + erff(x[i] * 0.70710678f)); }
        else if (j->w) for (; i < E; i++) y[i] += x[i] * j->w[i];
        else for (; i < E; i++) y[i] += x[i];
    }
}
static inline void enc_rows(enc *e, int op, float *y, const float *x, const float *w, const float *b, int T, int E, float eps) { erow j = { y, x, w, b, E, eps, op }; const double t0 = now(); pool_run(e->pool, enc_row_worker, &j, T); e->t[2] += now() - t0; }
