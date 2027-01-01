/* Dory 2.0 forward pass, written from the published model definition
 * (llama.cpp PR 32766, src/models/dory2.cpp).
 * Recurrent state: every slot (layer visit) keeps its committed state at position
 * `cpos` and the update inputs of the last positions in a ring. An evaluation
 * replays the uncommitted positions on the fly, so taking back up to
 * DORY_ROLLBACK tokens needs no copies of the 786 KB states. */
#define _GNU_SOURCE
#include "dory.h"
#include "state.h"
#include "rt.h"
#include "cols.h"
enum { MAXL = 96, MAXSLOT = 256, MAXLOOP = 4, PR = 16, DC = 3 };
typedef struct {
    char kind; const float *norm; mat down, up;               /* loop adapter */
    const float *cw[4][2]; int cn[4];                         /* gamma, beta, gate, adapter gate: weight and bias */
    mat fu, fd; colmat fc;                                          /* MLP */
    mat q, k, v, o;                                           /* attention / GDP */
    mat gate, alpha, betaw; const float *a, *dt, *conv, *onorm;
    struct { float *scale, *shift, *gate, *agate; } c[MAXLOOP][MAXLOOP];   /* [loops-1][loop] */
} layer;
typedef struct {
    float16_t *K, *V;                                         /* attention: [kv head][n_ctx][hd] */
    float *S; int cpos;                                       /* GDP state [hv][sv][sk] after cpos tokens */
    float *mix;                                               /* convolution inputs, ring [PR][conv channels] */
    float *ups;                                               /* update inputs, ring [PR][m*vd + (m+1)*kd + hv + m*hv] */
} slot_t;
enum { P_NORM, P_PROJ, P_GDP, P_ATTN, P_OUT, P_MLP, P_ACT, P_DOWN, P_LOOP, P_HEAD, P_TOTAL, P_N };
static const char *pname[P_N] = { "norm+cond", "projections", "gdp", "attention", "gdp/attn out", "mlp up", "relu", "mlp down", "loop mix", "head", "total" };
struct dory {
    union { struct { RT_FIELDS; }; rt rt_; };
    tokenizer tok;
    int E, nin, nrec, nout, n_phys, loops, last_loop, n_ctx, batch, H, KV, hd, hv, hk, sk, sv, m, kd, vd, cd, n_vocab, eos, nc, maxl, mixing, ulen;
    float eps; char *pat;
    layer L[MAXL]; slot_t S[MAXSLOT];
    mat upd, head; const uint8_t *embd; uint32_t embd_t;
    gpu_tensor *ghead;
    const float *entry_norm, *out_norm, *cu[2], *cdn[2], *eg[2], *eb[2], *xg[2], *im[2]; float *alpha;
    struct { float *es, *eb, *xg, *im; } c[MAXLOOP][MAXLOOP];
    float *hin; int *hid, *hpos, hr;                           /* cached input-block outputs, ring */
    double t[P_N]; uint64_t relu_on, relu_n;
};

/* ---- loop conditioning: constants of (loops, loop index), computed once ---- */
static float *lin(const float *const w[2], const float *x, int n, int out, float add) {
    float *y = malloc(sizeof(float) * (size_t)out);
    for (int r = 0; r < out; r++) y[r] = dotf(w[0] + (size_t)r * n, x, n) + w[1][r] + add;
    return y;
}
static void conditions(dory *m, int K) {
    if (m->c[K - 1][0].es) return;
    const int C = m->nc, h = C / 2; float *x = malloc(sizeof(float) * (size_t)C * 2);
    for (int k = 0; k < K; k++) {
        float val[2] = { (float)(k + 1) / (float)K, (float)(K < m->maxl ? K : m->maxl) / (float)m->maxl };
        for (int j = 0; j < 2; j++) for (int i = 0; i < h; i++) { float a = expf((float)i * -logf(100.0f) / (float)h) * 100.0f * val[j]; x[j * C + i] = cosf(a); x[j * C + h + i] = sinf(a); }
        float *y = lin(m->cu, x, 2 * C, C, 0); for (int i = 0; i < C; i++) y[i] /= 1.0f + expf(-y[i]);
        float *c = lin(m->cdn, y, C, C, 0); free(y);
        m->c[K - 1][k].es = lin(m->eg, c, C, m->E, 1); m->c[K - 1][k].eb = lin(m->eb, c, C, m->E, 0);
        m->c[K - 1][k].xg = lin(m->xg, c, C, m->E, k == 0 ? 1 : 0); if (m->mixing) m->c[K - 1][k].im = lin(m->im, c, C, m->E, 0);
        for (int p = m->nin; p < m->n_phys; p++) {
            layer *L = &m->L[p]; if (p >= m->nin + m->nrec && k != K - 1) continue;
            L->c[K - 1][k].scale = lin(L->cw[0], c, C, m->E, 1); L->c[K - 1][k].shift = lin(L->cw[1], c, C, m->E, 0);
            L->c[K - 1][k].gate = lin(L->cw[2], c, C, m->E, 1); L->c[K - 1][k].agate = lin(L->cw[3], c, C, L->down.n_out, 0);
        }
        free(c);
    }
    free(x);
}

/* ---- Gated DeltaProduct ---- */
typedef struct { dory *m; const layer *L; slot_t *S; const float *vkq, *al, *be, *z; float *out; int pos, T, final, nu, base; const float **up; atomic_int next; } gjob;
/* per update: v [m][hv][sv] | k [m][hk][sk] | q [hk][sk] | decay [hv] | beta [m][hv] */
static inline float32x4_t vsoftplus(float32x4_t x) {           /* log(1 + e^x), scalar log: only 96 values per token */
    float a[4]; vst1q_f32(a, x); for (int i = 0; i < 4; i++) a[i] = a[i] > 20 ? a[i] : log1pf(expf(a[i])); return vld1q_f32(a);
}
static void conv_range(const dory *m, const layer *L, const slot_t *S, const float *in, int pos, int t, int c0, int c1, float *y) {
    const float *x[4];
    for (int j = 0; j < 4; j++) { int p = pos + t - 3 + j; x[j] = p < 0 ? NULL : p >= pos ? in + (size_t)(p - pos) * m->cd : S->mix + (size_t)(p % PR) * m->cd; }
    for (int i = c0; i < c1; i += 4) {
        float32x4x4_t w = vld4q_f32(L->conv + 4 * i); float32x4_t s = vmulq_f32(vld1q_f32(x[3] + i), w.val[3]);
        for (int j = 0; j < 3; j++) if (x[j]) s = vfmaq_f32(s, vld1q_f32(x[j] + i), w.val[j]);
        vst1q_f32(y + i, vmulq_f32(s, vsigm(s)));
    }
}
static void gdp_keys(void *a, int tid, int nt, int n) {         /* k and q: convolution, activation, unit norm; decay and beta */
    gjob *J = a; dory *m = J->m; const int c0 = m->m * m->vd, sk = m->sk;
    for (int t = n * tid / nt; t < n * (tid + 1) / nt; t++) {
        float *u = (float *)(uintptr_t)J->up[J->pos - J->base + t];
        conv_range(m, J->L, J->S, J->vkq, J->pos, t, c0, m->cd, u);
        for (int h = c0; h < m->cd; h += sk) { float s = 1.0f / sqrtf(dotf(u + h, u + h, sk) + 1e-6f); for (int i = 0; i < sk; i++) u[h + i] *= s; }
        float *g = u + m->cd, *b = g + m->hv; const float *al = J->al + (size_t)t * m->hv, *be = J->be + (size_t)t * m->m * m->hv;
        for (int h = 0; h < m->hv; h += 4) vst1q_f32(g + h, vexp(vmulq_f32(vsoftplus(vaddq_f32(vld1q_f32(al + h), vld1q_f32(J->L->dt + h))), vld1q_f32(J->L->a + h))));
        for (int h = 0; h < m->m * m->hv; h += 4) vst1q_f32(b + h, vsigm(vld1q_f32(be + h)));
    }
}
static void gdp_mat_dot4(const float *W, int sv, int sk, const float *X, int nx, float *Y) {
    /* Y[nx][sv] = X[nx][sk] * W[sv][sk]^T using 4x4 NEON register blocking. */
    int a = 0;
    for (; a + 4 <= nx; a += 4) {
        const float *x0 = X + (size_t)a * sk, *x1 = x0 + sk, *x2 = x1 + sk, *x3 = x2 + sk;
        float *y0 = Y + (size_t)a * sv, *y1 = y0 + sv, *y2 = y1 + sv, *y3 = y2 + sv;
        for (int j = 0; j < sv; j += 4) {
            const float *w0 = W + (size_t)j * sk, *w1 = w0 + sk, *w2 = w1 + sk, *w3 = w2 + sk;
            float32x4_t c00 = vdupq_n_f32(0), c01 = c00, c02 = c00, c03 = c00;
            float32x4_t c10 = c00, c11 = c00, c12 = c00, c13 = c00;
            float32x4_t c20 = c00, c21 = c00, c22 = c00, c23 = c00;
            float32x4_t c30 = c00, c31 = c00, c32 = c00, c33 = c00;
            for (int k = 0; k < sk; k += 4) {
                float32x4_t vx0 = vld1q_f32(x0 + k), vx1 = vld1q_f32(x1 + k);
                float32x4_t vx2 = vld1q_f32(x2 + k), vx3 = vld1q_f32(x3 + k);
                float32x4_t vw0 = vld1q_f32(w0 + k), vw1 = vld1q_f32(w1 + k);
                float32x4_t vw2 = vld1q_f32(w2 + k), vw3 = vld1q_f32(w3 + k);
                c00 = vfmaq_f32(c00, vx0, vw0); c01 = vfmaq_f32(c01, vx0, vw1); c02 = vfmaq_f32(c02, vx0, vw2); c03 = vfmaq_f32(c03, vx0, vw3);
                c10 = vfmaq_f32(c10, vx1, vw0); c11 = vfmaq_f32(c11, vx1, vw1); c12 = vfmaq_f32(c12, vx1, vw2); c13 = vfmaq_f32(c13, vx1, vw3);
                c20 = vfmaq_f32(c20, vx2, vw0); c21 = vfmaq_f32(c21, vx2, vw1); c22 = vfmaq_f32(c22, vx2, vw2); c23 = vfmaq_f32(c23, vx2, vw3);
                c30 = vfmaq_f32(c30, vx3, vw0); c31 = vfmaq_f32(c31, vx3, vw1); c32 = vfmaq_f32(c32, vx3, vw2); c33 = vfmaq_f32(c33, vx3, vw3);
            }
            float32x4_t r0 = vpaddq_f32(vpaddq_f32(c00, c01), vpaddq_f32(c02, c03));
            float32x4_t r1 = vpaddq_f32(vpaddq_f32(c10, c11), vpaddq_f32(c12, c13));
            float32x4_t r2 = vpaddq_f32(vpaddq_f32(c20, c21), vpaddq_f32(c22, c23));
            float32x4_t r3 = vpaddq_f32(vpaddq_f32(c30, c31), vpaddq_f32(c32, c33));
            vst1q_f32(y0 + j, r0); vst1q_f32(y1 + j, r1); vst1q_f32(y2 + j, r2); vst1q_f32(y3 + j, r3);
        }
    }
    for (; a < nx; a++) {
        const float *xa = X + (size_t)a * sk;
        float *ya = Y + (size_t)a * sv;
        for (int j = 0; j < sv; j += 4) {
            const float *w0 = W + (size_t)j * sk, *w1 = w0 + sk, *w2 = w1 + sk, *w3 = w2 + sk;
            float32x4_t c0 = vdupq_n_f32(0), c1 = c0, c2 = c0, c3 = c0;
            for (int k = 0; k < sk; k += 4) {
                float32x4_t vx = vld1q_f32(xa + k);
                c0 = vfmaq_f32(c0, vx, vld1q_f32(w0 + k)); c1 = vfmaq_f32(c1, vx, vld1q_f32(w1 + k));
                c2 = vfmaq_f32(c2, vx, vld1q_f32(w2 + k)); c3 = vfmaq_f32(c3, vx, vld1q_f32(w3 + k));
            }
            vst1q_f32(ya + j, vpaddq_f32(vpaddq_f32(c0, c1), vpaddq_f32(c2, c3)));
        }
    }
}
static void gdp_heads(void *a, int tid, int nt, int n_) {
    (void)tid; (void)nt; (void)n_;
    gjob *J = a; dory *m = J->m; const int M = m->m, sk = m->sk, sv = m->sv, hv = m->hv, per = hv / m->hk, nu = J->nu, first = J->pos - J->base, keep = J->final - J->base; int h;
    const float sc = 1.0f / sqrtf((float)sk); float gr[8][8];
    const int chunk_ok = (M == 3 && nu >= 8 && (sv % 4) == 0 && sv <= 64 && (sk % 8) == 0 && sk <= 128);
    while ((h = atomic_fetch_add_explicit(&J->next, 1, memory_order_relaxed)) < hv) {
        for (int mm = 0; mm < M; mm++) for (int t = 0; t < J->T; t++) conv_range(m, J->L, J->S, J->vkq, J->pos, t, mm * m->vd + h * sv, mm * m->vd + (h + 1) * sv, (float *)(uintptr_t)J->up[first + t]);
        float *S = J->S->S + (size_t)h * sv * sk; const int kh = h / per;
        /* updates below `keep` go into the committed state, the rest into a local copy */
        float loc[4096], *W = keep > 0 ? S : memcpy(loc, S, sizeof(float) * (size_t)sv * sk);
        if (chunk_ok) {
            /* Chunked WY-form Gated DeltaProduct (C=8 tokens -> L=24 steps per chunk):
             * 8x fewer passes over state W, 4x4 NEON register-blocked GEMMs, exact log-decay ratios. */
            enum { CMAX = 8, LMAX = 24 };
            float Kbuf[LMAX * 128], Qbuf[CMAX * 128], WK[LMAX * 64], WQ[CMAX * 64], D[LMAX * 64];
            float KK[LMAX][LMAX], QK[CMAX][LMAX], logp[CMAX], pexp[CMAX], bb[LMAX];
            const float *vv[LMAX];
            for (int u0 = 0; u0 < nu; ) {
                if (u0 == keep && u0) W = memcpy(loc, S, sizeof(float) * (size_t)sv * sk);
                int ch = nu - u0 < CMAX ? nu - u0 : CMAX;
                if (u0 < keep && u0 + ch > keep) ch = keep - u0;
                const int L = 3 * ch;
                for (int t = 0; t < ch; t++) {
                    const float *U = J->up[u0 + t], *k = U + 3 * m->vd, *q = k + 3 * m->kd + kh * sk, *b = U + m->cd + hv;
                    float g = U[m->cd + h];
                    float lg = logf(g > 1e-30f ? g : 1e-30f);
                    logp[t] = (t == 0) ? lg : logp[t - 1] + lg;
                    pexp[t] = expf(logp[t]);
                    memcpy(Qbuf + (size_t)t * sk, q, (size_t)sk * sizeof(float));
                    for (int i = 0; i < 3; i++) {
                        int idx = 3 * t + i;
                        memcpy(Kbuf + (size_t)idx * sk, k + i * m->kd + kh * sk, (size_t)sk * sizeof(float));
                        vv[idx] = U + i * m->vd + h * sv;
                        bb[idx] = b[i * hv + h];
                    }
                }
                gdp_mat_dot4(W, sv, sk, Kbuf, L, WK);
                gdp_mat_dot4(W, sv, sk, Qbuf, ch, WQ);
                /* Precompute lower-triangular K*K^T and Q*K^T Gram matrices */
                for (int a = 0; a < L; a++) {
                    const float *ka = Kbuf + (size_t)a * sk;
                    const int ta = a / 3;
                    for (int r = 0; r < a; r++) {
                        const int tr = r / 3;
                        float dec = (tr == ta) ? 1.0f : expf(logp[ta] - logp[tr]);
                        KK[a][r] = dotf(ka, Kbuf + (size_t)r * sk, sk) * dec;
                    }
                }
                for (int t = 0; t < ch; t++) {
                    if (u0 + t < first) continue;
                    const float *qt = Qbuf + (size_t)t * sk;
                    const int lim = 3 * (t + 1);
                    for (int r = 0; r < lim; r++) {
                        const int tr = r / 3;
                        float dec = (tr == t) ? 1.0f : expf(logp[t] - logp[tr]);
                        QK[t][r] = dotf(qt, Kbuf + (size_t)r * sk, sk) * dec;
                    }
                }
                /* Forward triangular solve for D[a][0..sv-1] (vectorized across sv) */
                for (int a = 0; a < L; a++) {
                    float *da = D + (size_t)a * sv;
                    const float *wka = WK + (size_t)a * sv;
                    const float *va = vv[a];
                    const float pa = pexp[a / 3], ba = bb[a];
                    for (int j = 0; j < sv; j += 4) {
                        float32x4_t acc = vmulq_n_f32(vld1q_f32(wka + j), pa);
                        for (int r = 0; r < a; r++) acc = vfmaq_n_f32(acc, vld1q_f32(D + (size_t)r * sv + j), KK[a][r]);
                        vst1q_f32(da + j, vmulq_n_f32(vsubq_f32(vld1q_f32(va + j), acc), ba));
                    }
                }
                /* Emit outputs for tokens >= first */
                for (int t = 0; t < ch; t++) {
                    if (u0 + t < first) continue;
                    float *outp = J->out + (size_t)(u0 + t - first) * m->vd + h * sv;
                    const float *wqt = WQ + (size_t)t * sv;
                    const float pt = pexp[t];
                    const int lim = 3 * (t + 1);
                    for (int j = 0; j < sv; j += 4) {
                        float32x4_t acc = vmulq_n_f32(vld1q_f32(wqt + j), pt);
                        for (int r = 0; r < lim; r++) acc = vfmaq_n_f32(acc, vld1q_f32(D + (size_t)r * sv + j), QK[t][r]);
                        vst1q_f32(outp + j, vmulq_n_f32(acc, sc));
                    }
                }
                /* Scale D by decay to chunk end and apply single register-blocked W update */
                const float pend = pexp[ch - 1], lg_end = logp[ch - 1];
                for (int r = 0; r < L; r++) {
                    const int tr = r / 3;
                    if (tr == ch - 1) continue;
                    const float dec = expf(lg_end - logp[tr]);
                    float *dr = D + (size_t)r * sv;
                    for (int j = 0; j < sv; j += 4) vst1q_f32(dr + j, vmulq_n_f32(vld1q_f32(dr + j), dec));
                }
                for (int j = 0; j < sv; j += 4) {
                    float *w0 = W + (size_t)j * sk, *w1 = w0 + sk, *w2 = w1 + sk, *w3 = w2 + sk;
                    for (int k = 0; k < sk; k += 8) {
                        float32x4_t r00 = vmulq_n_f32(vld1q_f32(w0 + k), pend), r01 = vmulq_n_f32(vld1q_f32(w0 + k + 4), pend);
                        float32x4_t r10 = vmulq_n_f32(vld1q_f32(w1 + k), pend), r11 = vmulq_n_f32(vld1q_f32(w1 + k + 4), pend);
                        float32x4_t r20 = vmulq_n_f32(vld1q_f32(w2 + k), pend), r21 = vmulq_n_f32(vld1q_f32(w2 + k + 4), pend);
                        float32x4_t r30 = vmulq_n_f32(vld1q_f32(w3 + k), pend), r31 = vmulq_n_f32(vld1q_f32(w3 + k + 4), pend);
                        for (int r = 0; r < L; r++) {
                            const float *dr = D + (size_t)r * sv + j;
                            const float *kr = Kbuf + (size_t)r * sk + k;
                            float32x4_t k0 = vld1q_f32(kr), k1 = vld1q_f32(kr + 4);
                            r00 = vfmaq_n_f32(r00, k0, dr[0]); r01 = vfmaq_n_f32(r01, k1, dr[0]);
                            r10 = vfmaq_n_f32(r10, k0, dr[1]); r11 = vfmaq_n_f32(r11, k1, dr[1]);
                            r20 = vfmaq_n_f32(r20, k0, dr[2]); r21 = vfmaq_n_f32(r21, k1, dr[2]);
                            r30 = vfmaq_n_f32(r30, k0, dr[3]); r31 = vfmaq_n_f32(r31, k1, dr[3]);
                        }
                        vst1q_f32(w0 + k, r00); vst1q_f32(w0 + k + 4, r01);
                        vst1q_f32(w1 + k, r10); vst1q_f32(w1 + k + 4, r11);
                        vst1q_f32(w2 + k, r20); vst1q_f32(w2 + k + 4, r21);
                        vst1q_f32(w3 + k, r30); vst1q_f32(w3 + k + 4, r31);
                    }
                }
                u0 += ch;
            }
            continue;
        }
        for (int u = 0; u < nu; u++) {
            if (u == keep && u) W = memcpy(loc, S, sizeof(float) * (size_t)sv * sk);
            const float *U = J->up[u], *k = U + M * m->vd, *q = k + M * m->kd + kh * sk, *b = U + m->cd + hv; const float g = U[m->cd + h];
            const float *kk[8]; float bb[8]; for (int i = 0; i < M; i++) { kk[i] = k + i * m->kd + kh * sk; bb[i] = b[i * hv + h]; }
            /* one pass over each row: dots with all keys against the decayed row, then the updates in closed form */
            for (int i = 0; i < M; i++) { for (int l = 0; l < i; l++) gr[i][l] = dotf(kk[i], kk[l], sk); gr[M][i] = u >= first ? dotf(q, kk[i], sk) : 0; }
            for (int j = 0; j < sv; j++) {
                float *r = W + j * sk, d[8], s[8]; float32x4_t a0[4], a1[4];
                const float *kq[4] = { kk[0], kk[1 % M], kk[2 % M], q };
                if (M == 3) {
                    /* Pass 1: read-only dot against r (factor scalar decay g out of dot),
                     * avoiding an extra write pass over the recurrent state. */
                    for (int i = 0; i < 4; i++) a0[i] = a1[i] = vdupq_n_f32(0);
                    for (int i = 0; i < sk; i += 8) {
                        float32x4_t x = vld1q_f32(r + i), y = vld1q_f32(r + i + 4);
                        for (int l = 0; l < 4; l++) { a0[l] = vfmaq_f32(a0[l], x, vld1q_f32(kq[l] + i)); a1[l] = vfmaq_f32(a1[l], y, vld1q_f32(kq[l] + i + 4)); }
                    }
                    for (int l = 0; l < 4; l++) s[l] = vaddvq_f32(vaddq_f32(a0[l], a1[l])) * g;
                } else { for (int i = 0; i < sk; i++) r[i] *= g; for (int l = 0; l < M; l++) s[l] = dotf(r, kk[l], sk); s[M] = dotf(r, q, sk); }
                for (int i = 0; i < M; i++) { float p = s[i]; for (int l = 0; l < i; l++) p += d[l] * gr[i][l]; d[i] = (U[i * m->vd + h * sv + j] - p) * bb[i]; }
                if (M == 3) {
                    const float d0 = d[0], d1 = d[1], d2 = d[2];
                    for (int i = 0; i < sk; i += 8) {
                        float32x4_t r0 = vmulq_n_f32(vld1q_f32(r + i), g);
                        float32x4_t r1 = vmulq_n_f32(vld1q_f32(r + i + 4), g);
                        r0 = vfmaq_n_f32(vfmaq_n_f32(vfmaq_n_f32(r0, vld1q_f32(kk[0] + i), d0), vld1q_f32(kk[1] + i), d1), vld1q_f32(kk[2] + i), d2);
                        r1 = vfmaq_n_f32(vfmaq_n_f32(vfmaq_n_f32(r1, vld1q_f32(kk[0] + i + 4), d0), vld1q_f32(kk[1] + i + 4), d1), vld1q_f32(kk[2] + i + 4), d2);
                        vst1q_f32(r + i, r0); vst1q_f32(r + i + 4, r1);
                    }
                } else for (int l = 0; l < M; l++) for (int i = 0; i < sk; i++) r[i] += d[l] * kk[l][i];
                if (u >= first) { float o = s[M]; for (int l = 0; l < M; l++) o += d[l] * gr[M][l]; J->out[(size_t)(u - first) * m->vd + h * sv + j] = o * sc; }
            }
        }
    }
}
static void gdp_onorm_worker(void *a, int tid, int nt, int n) {
    gjob *J = a; dory *m = J->m; const int vd = m->vd, gs = vd / m->hk;
    for (int t = n * tid / nt; t < n * (tid + 1) / nt; t++) {
        for (int g = 0; g < m->hk; g++) {
            float *p = J->out + (size_t)t * vd + g * gs;
            const float *w = J->L->onorm + g * gs, *zz = J->z + (size_t)t * vd + g * gs;
            float32x4_t s = vdupq_n_f32(0);
            for (int i = 0; i < gs; i += 4) {
                float32x4_t c = vld1q_f32(zz + i), v = vmulq_f32(vld1q_f32(p + i), vmulq_f32(c, vsigm(c)));
                vst1q_f32(p + i, v); s = vfmaq_f32(s, v, v);
            }
            const float32x4_t vk = vdupq_n_f32(1.0f / sqrtf(vaddvq_f32(s) / (float)gs + m->eps));
            for (int i = 0; i < gs; i += 4) vst1q_f32(p + i, vmulq_f32(vmulq_f32(vld1q_f32(p + i), vk), vld1q_f32(w + i)));
        }
    }
}
static void gdp_alloc(const dory *m, slot_t *S) { if (!S->S) { S->S = calloc((size_t)m->hv * m->sv * m->sk, 4); S->mix = calloc((size_t)PR * m->cd, 4); S->ups = malloc(sizeof(float) * (size_t)PR * m->ulen); } }
static void att_alloc(const dory *m, slot_t *S) { const size_t b = 2 * (size_t)m->KV * m->n_ctx * m->hd; if (!S->K) { S->K = malloc(b); S->V = malloc(b); } }
typedef struct {
    dory *m; const layer *L; slot_t *S; const float *vkq, *al, *be;
    float *KQ, *V, *GB, *GR; int pos, T;
} gpack_job;
static void gdp_pack_worker(void *a, int tid, int nt, int n) {
    gpack_job *P = a; dory *m = P->m;
    const int hv = m->hv, hk = m->hk, vd = m->vd, kd = m->kd, c0 = 3 * vd;
    float ubuf[16384];
    float *u = (size_t)m->cd <= 16384 ? ubuf : malloc(sizeof(float) * (size_t)m->cd);
    for (int t = n * tid / nt; t < n * (tid + 1) / nt; t++) {
        conv_range(m, P->L, P->S, P->vkq, P->pos, t, 0, m->cd, u);
        for (int h = c0; h < m->cd; h += 64) {
            float s = 1.0f / sqrtf(dotf(u + h, u + h, 64) + 1e-6f);
            const float32x4_t vs = vdupq_n_f32(s);
            for (int i = 0; i < 64; i += 4) vst1q_f32(u + h + i, vmulq_f32(vld1q_f32(u + h + i), vs));
        }
        /* Pack KQ: [T][hk][4][64] = k0, k1, k2, q + precompute GR: [T][hk][6] */
        const float *kbase = u + c0, *qbase = kbase + 3 * kd;
        for (int kh = 0; kh < hk; kh++) {
            const float *k0 = kbase + 0 * kd + kh * 64;
            const float *k1 = kbase + 1 * kd + kh * 64;
            const float *k2 = kbase + 2 * kd + kh * 64;
            const float *qq = qbase + kh * 64;
            float *dst = P->KQ + ((size_t)t * hk + kh) * 256u;
            memcpy(dst + 0,   k0, 64 * sizeof(float));
            memcpy(dst + 64,  k1, 64 * sizeof(float));
            memcpy(dst + 128, k2, 64 * sizeof(float));
            memcpy(dst + 192, qq, 64 * sizeof(float));
            float *gr = P->GR + ((size_t)t * hk + kh) * 6u;
            gr[0] = dotf(k1, k0, 64);
            gr[1] = dotf(k2, k0, 64);
            gr[2] = dotf(k2, k1, 64);
            gr[3] = dotf(qq, k0, 64);
            gr[4] = dotf(qq, k1, 64);
            gr[5] = dotf(qq, k2, 64);
        }
        /* Pack V: [T][hv][3][32] = v0, v1, v2 */
        for (int h = 0; h < hv; h++) {
            float *dst = P->V + ((size_t)t * hv + h) * 96u;
            memcpy(dst + 0,  u + 0 * vd + h * 32, 32 * sizeof(float));
            memcpy(dst + 32, u + 1 * vd + h * 32, 32 * sizeof(float));
            memcpy(dst + 64, u + 2 * vd + h * 32, 32 * sizeof(float));
        }
        /* Pack GB: [T][hv][4] = g, b0, b1, b2 */
        const float *al = P->al + (size_t)t * hv, *be = P->be + (size_t)t * 3 * hv;
        float gtmp[256], btmp[768];
        for (int h = 0; h < hv; h += 4)
            vst1q_f32(gtmp + h, vexp(vmulq_f32(vsoftplus(vaddq_f32(vld1q_f32(al + h), vld1q_f32(P->L->dt + h))), vld1q_f32(P->L->a + h))));
        for (int h = 0; h < 3 * hv; h += 4)
            vst1q_f32(btmp + h, vsigm(vld1q_f32(be + h)));
        float *gbd = P->GB + (size_t)t * hv * 4u;
        for (int h = 0; h < hv; h++) {
            gbd[h * 4 + 0] = gtmp[h];
            gbd[h * 4 + 1] = btmp[0 * hv + h];
            gbd[h * 4 + 2] = btmp[1 * hv + h];
            gbd[h * 4 + 3] = btmp[2 * hv + h];
        }
    }
    if (u != ubuf) free(u);
}
static void gdp(dory *m, const layer *L, slot_t *S, const act *a, float *y, int pos, int T, int final) {
    const int cd = m->cd, vd = m->vd, hv = m->hv, c1 = m->m * vd, c2 = c1 + m->m * m->kd; double t0 = now();
    gdp_alloc(m, S);
    if (pos < S->cpos || pos - S->cpos > DORY_ROLLBACK) { fprintf(stderr, "dory: cannot go back to position %d (state is at %d)\n", pos, S->cpos); abort(); }
    /* projections go straight into the [v|k|q] layout of the convolution */
    float *x = sgetf(m, (size_t)T * cd), *z = sgetf(m, (size_t)T * vd), *al = sgetf(m, (size_t)T * hv), *be = sgetf(m, (size_t)T * m->m * hv), *o = sgetf(m, (size_t)T * vd);
    task tk[6] = { mk(m, &L->v, a, x), mk(m, &L->k, a, x), mk(m, &L->q, a, x), mk(m, &L->gate, a, z), mk(m, &L->alpha, a, al), mk(m, &L->betaw, a, be) };
    tk[0].y_base = x; tk[1].y_base = x + c1; tk[2].y_base = x + c2; tk[0].y_ldc = tk[1].y_ldc = tk[2].y_ldc = (size_t)cd;
    for (int t = 0; t < T; t++) { tk[0].ys[t] = x + (size_t)t * cd; tk[1].ys[t] = x + (size_t)t * cd + c1; tk[2].ys[t] = x + (size_t)t * cd + c2; }
    run_tasks(m, tk, 6);
    double t1 = now(); m->t[P_PROJ] += t1 - t0;
    const int base = S->cpos, np = pos - base, nu = np + T, end = pos + T; if (final > end) final = end;
    int gpu_done = 0;
    if (gpu_requested(0) && !exact_mode && envi("FOLD8_GPU_GDP", 0) && m->m == 3 && m->sv == 32 && m->sk == 64 &&
        np == 0 && final == end && T >= 32) {
        const int gm = gpu_mode();
        if (gm == GPU_MODE_ALL || gm == GPU_MODE_ATTN || gm == GPU_MODE_PREFILL) {
            size_t gmark = m->sused;
            float *KQ = sgetf(m, (size_t)T * m->hk * 256u);
            float *V  = sgetf(m, (size_t)T * hv * 96u);
            float *GB = sgetf(m, (size_t)T * hv * 4u);
            float *GR = sgetf(m, (size_t)T * m->hk * 6u);
            gpack_job PJ = { m, L, S, x, al, be, KQ, V, GB, GR, pos, T };
            pool_run(m->pool, gdp_pack_worker, &PJ, T);
            gpu_done = gpu_dory_gdp(S->S, KQ, V, GB, GR, o, T, hv, m->hk, 1.0f / sqrtf(64.0f));
            m->sused = gmark;
        }
    }
    gjob J = { m, L, S, x, al, be, z, o, pos, T, final, nu, base, NULL, 0 };
    if (!gpu_done) {
        const float **up = sget(m, sizeof(void *) * (size_t)nu);
        for (int u = 0; u < nu; u++) up[u] = u < np ? S->ups + (size_t)((base + u) % PR) * m->ulen : base + u >= final && nu - u <= PR ? S->ups + (size_t)((base + u) % PR) * m->ulen : sgetf(m, m->ulen);
        J.up = up;
        if (T >= 4) pool_run(m->pool, gdp_keys, &J, T); else gdp_keys(&J, 0, 1, T);
        pool_run(m->pool, gdp_heads, &J, m->nth);
    }
    if (final > base) S->cpos = final;
    for (int t = T > PR ? T - PR : 0; t < T; t++) memcpy(S->mix + (size_t)((pos + t) % PR) * cd, x + (size_t)t * cd, sizeof(float) * (size_t)cd);
    if (T >= 4) pool_run(m->pool, gdp_onorm_worker, &J, T); else gdp_onorm_worker(&J, 0, 1, T);
    double t2 = now(); m->t[P_GDP] += t2 - t1;
    act oa = quantize(m, o, NULL, T, vd); task to = mk(m, &L->o, &oa, y); run_tasks(m, &to, 1); m->t[P_OUT] += now() - t2;
}

/* ---- attention (no position encoding) ---- */
typedef struct { dory *m; slot_t *S; const float *q; float *o; int pos, T; atomic_int next; } ajob;
__attribute__((target("fp16fml"))) static void attn_worker(void *a, int tid, int nt, int n) {
    (void)tid; (void)nt; (void)n;
    ajob *J = a; dory *m = J->m; const int D = m->hd, G = m->H / m->KV, C = m->n_ctx; const float sc = 1.0f / sqrtf((float)D);
    float sbuf[4096];
    const size_t sneed = (size_t)(J->pos + J->T + 8);
    float *s = sneed <= 4096 ? sbuf : malloc(sizeof(float) * sneed); int g;
    while ((g = atomic_fetch_add(&J->next, 1)) < m->KV * J->T) {
        const int t = g / m->KV, kh = g % m->KV, cnt = J->pos + t + 1; const float16_t *K = J->S->K + (size_t)kh * C * D, *V = J->S->V + (size_t)kh * C * D;
        for (int h = 0; h < G; h++) {
            const float *q = J->q + ((size_t)t * m->H + kh * G + h) * D; float *o = J->o + ((size_t)t * m->H + kh * G + h) * D; float16_t qh[256]; float mx = -1e30f;
            for (int i = 0; i < D; i += 8) vst1q_f16(qh + i, vcombine_f16(vcvt_f16_f32(vld1q_f32(q + i)), vcvt_f16_f32(vld1q_f32(q + i + 4))));
            for (int c = 0; c < cnt; c++) {
                const float16_t *k = K + (size_t)c * D; float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
                for (int i = 0; i < D; i += 16) {
                    float16x8_t k0 = vld1q_f16(k + i), k1 = vld1q_f16(k + i + 8), q0 = vld1q_f16(qh + i), q1 = vld1q_f16(qh + i + 8);
                    s0 = vfmlalq_low_f16(s0, k0, q0); s1 = vfmlalq_high_f16(s1, k0, q0); s2 = vfmlalq_low_f16(s2, k1, q1); s3 = vfmlalq_high_f16(s3, k1, q1);
                }
                float z = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3))) * sc; s[c] = z; if (z > mx) mx = z;
            }
            float32x4_t sum = vdupq_n_f32(0), vm = vdupq_n_f32(mx), acc[64]; for (int i = cnt; i < cnt + 4; i++) s[i] = -1e30f;
            for (int i = 0; i < cnt; i += 4) { float32x4_t e = vsubq_f32(vld1q_f32(s + i), vm); e = vbslq_f32(vcltq_f32(e, vdupq_n_f32(-80)), vdupq_n_f32(0), vexp(e)); vst1q_f32(s + i, e); sum = vaddq_f32(sum, e); }
            const float inv = 1.0f / vaddvq_f32(sum); for (int i = 0; i < D / 4; i++) acc[i] = vdupq_n_f32(0);
            for (int c = 0; c < cnt; c++) {
                const float w = s[c] * inv; if (w < 1e-9f) continue;
                const float16_t *v = V + (size_t)c * D;
                for (int i = 0; i < D / 4; i += 2) { float16x8_t x = vld1q_f16(v + 4 * i); acc[i] = vfmaq_n_f32(acc[i], vcvt_f32_f16(vget_low_f16(x)), w); acc[i + 1] = vfmaq_n_f32(acc[i + 1], vcvt_high_f32_f16(x), w); }
            }
            for (int i = 0; i < D / 4; i++) vst1q_f32(o + 4 * i, acc[i]);
        }
    }
    if (s != sbuf) free(s);
}
static void attention(dory *m, const layer *L, slot_t *S, const act *a, float *y, int pos, int T) {
    const int D = m->hd, H = m->H, KV = m->KV, C = m->n_ctx; double t0 = now();
    att_alloc(m, S);
    float *q = sgetf(m, (size_t)T * H * D), *k = sgetf(m, (size_t)T * KV * D), *v = sgetf(m, (size_t)T * KV * D), *o = sgetf(m, (size_t)T * H * D);
    task tk[3] = { mk(m, &L->q, a, q), mk(m, &L->k, a, k), mk(m, &L->v, a, v) }; run_tasks(m, tk, 3);
    double t1 = now(); m->t[P_PROJ] += t1 - t0;
    for (int t = 0; t < T; t++) for (int h = 0; h < KV; h++) {
        const float *kh = k + ((size_t)t * KV + h) * D, *vh = v + ((size_t)t * KV + h) * D; const size_t c = ((size_t)h * C + (size_t)(pos + t)) * D;
        for (int i = 0; i < D; i += 4) { vst1_f16(S->K + c + i, vcvt_f16_f32(vld1q_f32(kh + i))); vst1_f16(S->V + c + i, vcvt_f16_f32(vld1q_f32(vh + i))); }
    }
    int gpu_done = 0;
    if (gpu_requested(0) && !exact_mode && (D == 64 || D == 128 || D == 256 || D == 512)) {
        const int gm = gpu_mode();
        static int attn_mint = -1;
        if (attn_mint < 0) attn_mint = envi("FOLD8_GPU_ATTN_MINT", 32);
        if ((gm == GPU_MODE_ALL || gm == GPU_MODE_ATTN || gm == GPU_MODE_PREFILL) && T >= attn_mint) {
            size_t amark = m->sused;
            int *lo = (int *)sget(m, sizeof(int) * (size_t)T);
            int *cnt = (int *)sget(m, sizeof(int) * (size_t)T);
            for (int t = 0; t < T; t++) { lo[t] = 0; cnt[t] = pos + t + 1; }
            if (gpu_attn_prefill_start(q, (const uint16_t *)S->K, (const uint16_t *)S->V,
                                       T, H, KV, D, C, lo, cnt, 1.0f / sqrtf((float)D))) {
                if (m->npu_on && rt_npu_ok(&m->rt_, L->o.type, L->o.n_in, L->o.n_out, T, L->o.file_off)) {
                    npu_mm_prestage(m->pool, L->o.type,
                                    (L->o.raw && L->o.w) ? -1 : m->fd_g,
                                    (L->o.raw && L->o.w) ? -1 : L->o.file_off,
                                    (L->o.raw && L->o.w) ? L->o.w : NULL,
                                    L->o.n_in, L->o.n_out);
                }
                gpu_done = gpu_attn_prefill_wait(o, T, H, D);
            }
            m->sused = amark;
            if (!gpu_done && gpu_strict()) { fprintf(stderr, "gpu-strict: Dory FlashAttention prefill failed\n"); abort(); }
        }
    }
    if (!gpu_done) { ajob J = { m, S, q, o, pos, T, 0 }; pool_run(m->pool, attn_worker, &J, m->nth); }
    double t2 = now(); m->t[P_ATTN] += t2 - t1;
    act oa = quantize(m, o, NULL, T, H * D); task to = mk(m, &L->o, &oa, y); run_tasks(m, &to, 1); m->t[P_OUT] += now() - t2;
}

typedef struct {
    const float *x, *norm, *sc, *sh, *y, *gate;
    float *out, *f;
    int E, F, op;
    float eps;
    atomic_uint_fast64_t on;
} dvjob;
static void dory_vec_worker(void *a, int tid, int nt, int n) {
    dvjob *V = a;
    const int t0 = n * tid / nt, t1 = n * (tid + 1) / nt;
    if (V->op == 0) {
        const int E = V->E;
        for (int t = t0; t < t1; t++) {
            float *dst = V->out + (size_t)t * E;
            rmsnorm(V->x + (size_t)t * E, V->norm, dst, E, V->eps);
            if (V->sc) {
                int i = 0;
                for (; i + 4 <= E; i += 4)
                    vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(V->sh + i), vld1q_f32(dst + i), vld1q_f32(V->sc + i)));
                for (; i < E; i++) dst[i] = dst[i] * V->sc[i] + V->sh[i];
            }
        }
    } else if (V->op == 1) {
        const int E = V->E;
        for (int t = t0; t < t1; t++) {
            float *dst = V->out + (size_t)t * E;
            const float *src = V->y + (size_t)t * E;
            int i = 0;
            if (V->gate) {
                for (; i + 8 <= E; i += 8) {
                    vst1q_f32(dst + i,     vfmaq_f32(vld1q_f32(dst + i),     vld1q_f32(src + i),     vld1q_f32(V->gate + i)));
                    vst1q_f32(dst + i + 4, vfmaq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4), vld1q_f32(V->gate + i + 4)));
                }
                for (; i < E; i++) dst[i] += src[i] * V->gate[i];
            } else {
                for (; i + 8 <= E; i += 8) {
                    vst1q_f32(dst + i,     vaddq_f32(vld1q_f32(dst + i),     vld1q_f32(src + i)));
                    vst1q_f32(dst + i + 4, vaddq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4)));
                }
                for (; i < E; i++) dst[i] += src[i];
            }
        }
    } else {
        const int F = V->F;
        const float32x4_t zero = vdupq_n_f32(0.0f);
        uint64_t loc_on = 0;
        for (int t = t0; t < t1; t++) {
            float *fp = V->f + (size_t)t * F;
            uint32x4_t cnt = vdupq_n_u32(0);
            int i = 0;
            for (; i + 4 <= F; i += 4) {
                float32x4_t v = vld1q_f32(fp + i);
                uint32x4_t gt = vcgtq_f32(v, zero);
                cnt = vsubq_u32(cnt, gt);
                float32x4_t p = vmaxq_f32(v, zero);
                vst1q_f32(fp + i, vmulq_f32(p, p));
            }
            loc_on += (uint64_t)vaddvq_u32(cnt);
            for (; i < F; i++) { float v = fp[i] > 0 ? fp[i] : 0; loc_on += v > 0; fp[i] = v * v; }
        }
        atomic_fetch_add_explicit(&V->on, loc_on, memory_order_relaxed);
    }
}

/* x += gate * layer(norm(x) * scale + shift + adapter); K = 0: input block, no conditioning */
static void visit(dory *m, int p, slot_t *S, float *x, int K, int k, int pos, int T, int final) {
    layer *L = &m->L[p]; const int E = m->E; size_t mark = m->sused; double t0 = now();
    float *n = sgetf(m, (size_t)T * E), *y = sgetf(m, (size_t)T * E); const float *gate = NULL;
    const float *sc = K ? L->c[K - 1][k].scale : NULL, *sh = K ? L->c[K - 1][k].shift : NULL;
    if (K) gate = L->c[K - 1][k].gate;
    if (T >= 16) {
        dvjob V = { .x = x, .norm = L->norm, .sc = sc, .sh = sh, .out = n, .E = E, .op = 0, .eps = m->eps };
        pool_run(m->pool, dory_vec_worker, &V, T);
    } else {
        for (int t = 0; t < T; t++) {
            float *v = n + (size_t)t * E;
            rmsnorm(x + (size_t)t * E, L->norm, v, E, m->eps);
            if (sc) {
                int i = 0;
                for (; i + 4 <= E; i += 4) vst1q_f32(v + i, vfmaq_f32(vld1q_f32(sh + i), vld1q_f32(v + i), vld1q_f32(sc + i)));
                for (; i < E; i++) v[i] = v[i] * sc[i] + sh[i];
            }
        }
    }
    if (K) {
        const float *ag = L->c[K - 1][k].agate;
        const int R = L->down.n_out; float *d = sgetf(m, (size_t)T * R);
        act a = quantize(m, n, NULL, T, E); task tk = mk(m, &L->down, &a, d); run_tasks(m, &tk, 1);
        for (int t = 0; t < T; t++) for (int i = 0; i < R; i++) d[(size_t)t * R + i] *= ag[i];
        act b = quantize(m, d, NULL, T, R); tk = mk(m, &L->up, &b, y); run_tasks(m, &tk, 1);
        if (T >= 16) {
            dvjob V = { .y = y, .gate = NULL, .out = n, .E = E, .op = 1 };
            pool_run(m->pool, dory_vec_worker, &V, T);
        } else {
            for (size_t i = 0; i < (size_t)T * E; i++) n[i] += y[i];
        }
    }
    m->t[P_NORM] += now() - t0;
    act a = quantize(m, n, NULL, T, E);
    if (L->kind == 'M') gdp(m, L, S, &a, y, pos, T, final);
    else if (L->kind == '*') attention(m, L, S, &a, y, pos, T);
    else {
        double t1 = now(); const int F = L->fu.n_out; float *f = sgetf(m, (size_t)T * F); task tk = mk(m, &L->fu, &a, f); run_tasks(m, &tk, 1); double t2 = now(); m->t[P_MLP] += t2 - t1;
        if (T >= 8) {
            dvjob V = { .f = f, .F = F, .op = 2 };
            atomic_init(&V.on, 0);
            pool_run(m->pool, dory_vec_worker, &V, T);
            m->relu_on += (uint64_t)atomic_load_explicit(&V.on, memory_order_relaxed);
        } else {
            uint64_t on = 0;
            const float32x4_t zero = vdupq_n_f32(0.0f);
            size_t tot = (size_t)T * F, i = 0;
            uint32x4_t cnt = vdupq_n_u32(0);
            for (; i + 4 <= tot; i += 4) {
                float32x4_t v = vld1q_f32(f + i);
                cnt = vsubq_u32(cnt, vcgtq_f32(v, zero));
                float32x4_t p = vmaxq_f32(v, zero);
                vst1q_f32(f + i, vmulq_f32(p, p));
            }
            on += (uint64_t)vaddvq_u32(cnt);
            for (; i < tot; i++) { float v = f[i] > 0 ? f[i] : 0; on += v > 0; f[i] = v * v; }
            m->relu_on += on;
        }
        m->relu_n += (uint64_t)T * (uint64_t)F;
        t1 = now(); m->t[P_ACT] += t1 - t2;
        if (L->fc.w) {
            if (rt_npu_ok(&m->rt_, L->fc.type, L->fc.n_in, L->fc.n_out, T, L->fc.file_off) &&
                npu_mm_run_fd(m->pool, L->fc.type, m->fd_g, L->fc.file_off, L->fc.n_in, L->fc.n_out, f, L->fc.n_in, T, y, L->fc.n_out)) {
                /* done on NPU */
            } else if (rt_gpu_mm_ok(&m->rt_, L->fc.type, L->fc.n_in, L->fc.n_out, T, L->fc.file_off)) {
                gpu_mm_item gi = { L->fc.type, m->fd_g, L->fc.file_off, NULL,
                                   L->fc.n_in, L->fc.n_out, T, L->fc.n_in, L->fc.n_out, f, y };
                if (!gpu_mm_run_batch(&gi, 1)) {
                    uint64_t used = 0; cols_mul(&m->rt_, &L->fc, f, y, T, &used);
                }
            } else {
                if (!npu_mm_ready()) m->npu_on = 0;
                uint64_t used = 0; cols_mul(&m->rt_, &L->fc, f, y, T, &used);
            }
        } else { act b = quantize(m, f, NULL, T, F); tk = mk(m, &L->fd, &b, y); run_tasks(m, &tk, 1); }
        m->t[P_DOWN] += now() - t1;
    }
    if (T >= 16) {
        dvjob V = { .y = y, .gate = gate, .out = x, .E = E, .op = 1 };
        pool_run(m->pool, dory_vec_worker, &V, T);
    } else {
        for (int t = 0; t < T; t++) {
            float *v = x + (size_t)t * E; const float *w = y + (size_t)t * E; int i = 0;
            if (gate) {
                for (; i + 4 <= E; i += 4) vst1q_f32(v + i, vfmaq_f32(vld1q_f32(v + i), vld1q_f32(w + i), vld1q_f32(gate + i)));
                for (; i < E; i++) v[i] += w[i] * gate[i];
            } else {
                for (; i + 4 <= E; i += 4) vst1q_f32(v + i, vaddq_f32(vld1q_f32(v + i), vld1q_f32(w + i)));
                for (; i < E; i++) v[i] += w[i];
            }
        }
    }
    m->sused = mark;
}
static FILE *dump_f;
static void dump(dory *m, const char *nm, const float *x, int T) {
    static int on = -1; if (on < 0) { const char *s = getenv("DORY_DUMP"); on = s && *s; if (on) dump_f = fopen(s, "wb"); }
    if (!on || !dump_f) return;
    int32_t h[2] = { (int32_t)strlen(nm), m->E }; fwrite(h, 4, 2, dump_f); fwrite(nm, 1, (size_t)h[0], dump_f); fwrite(x + (size_t)(T - 1) * m->E, 4, (size_t)m->E, dump_f); fflush(dump_f);
}

/* slots: [input][main: loops x recurrent][main output][draft recurrent][draft output] */
int dory_eval(dory *m, int stream, const int *ids, int T, int pos, int final, int rows, float *logits) {
    if (T < 1 || T > m->batch || pos + T > m->n_ctx) return -1;
    const int E = m->E, K = stream ? 1 : m->loops; double t0 = now(); m->sused = 0; char nm[32];
    if (final > pos + T) final = pos + T;
    if (final < pos + T && T > PR - DC - 1) return -1;
    slot_t *Sm = m->S + m->nin + (stream ? m->nrec * m->loops + m->nout : 0);
    /* the input block is the same for both streams: reuse what the draft already computed */
    float *h = sgetf(m, (size_t)T * E); int have = 0;
    while (have < T && m->hpos[(pos + have) % m->hr] == pos + have && m->hid[(pos + have) % m->hr] == ids[have]) { memcpy(h + (size_t)have * E, m->hin + (size_t)((pos + have) % m->hr) * E, sizeof(float) * (size_t)E); have++; }
    if (have < T) {
        float *x = h + (size_t)have * E; const int n = T - have; const size_t erb = q4_row_bytes(m->embd_t, (uint64_t)E);
        for (int t = 0; t < n; t++) q4_dequant_row(m->embd_t, m->embd + (size_t)ids[have + t] * erb, x + (size_t)t * E, (uint64_t)E);
        for (int p = 0; p < m->nin; p++) { visit(m, p, &m->S[p], x, 0, 0, pos + have, n, final); snprintf(nm, sizeof nm, "in-%d", p); dump(m, nm, x, n); }
        for (int i = 0; i < m->hr; i++) if (m->hpos[i] >= pos + have) m->hpos[i] = -1;
        for (int t = 0; t < n; t++) { int q = pos + have + t, r = q % m->hr; m->hpos[r] = q; m->hid[r] = ids[have + t]; memcpy(m->hin + (size_t)r * E, x + (size_t)t * E, sizeof(float) * (size_t)E); }
    }
    float *st = sgetf(m, (size_t)T * E), *li = sgetf(m, (size_t)T * E), *cur = sgetf(m, (size_t)T * E), *b = sgetf(m, (size_t)T * E); memcpy(st, h, sizeof(float) * (size_t)T * E);
    for (int k = 0; k < K; k++) {
        double t1 = now(); const float *es = m->c[K - 1][k].es, *eb = m->c[K - 1][k].eb, *im = m->c[K - 1][k].im, *xg = m->c[K - 1][k].xg;
        for (size_t i = 0; i < (size_t)T * E; i++) li[i] = st[i] + h[i];
        if (!k) memcpy(cur, li, sizeof(float) * (size_t)T * E);
        else for (int t = 0; t < T; t++) {
            float *c = cur + (size_t)t * E; const float *hh = h + (size_t)t * E; rmsnorm(li + (size_t)t * E, m->entry_norm, c, E, m->eps);
            for (int i = 0; i < E; i++) c[i] = c[i] * es[i] + eb[i];
            if (im) for (int i = 0; i < E; i++) c[i] += hh[i] * im[i];
        }
        m->t[P_LOOP] += now() - t1;
        for (int i = 0; i < m->nrec; i++) {
            /* last-loop mode: the loops of one attention layer share the first loop's KV */
            slot_t *S = &Sm[(m->last_loop && m->L[m->nin + i].kind == '*' ? 0 : k) * m->nrec + i];
            visit(m, m->nin + i, S, cur, K, k, pos, T, final); snprintf(nm, sizeof nm, "loop%d-%d", k, i); dump(m, nm, cur, T);
        }
        t1 = now(); size_t mark = m->sused; act a = quantize(m, li, NULL, T, E); task tk = mk(m, &m->upd, &a, b); run_tasks(m, &tk, 1); m->sused = mark;
        for (int t = 0; t < T; t++) { float *s = st + (size_t)t * E; const float *c = cur + (size_t)t * E, *q = b + (size_t)t * E;
            for (int i = 0; i < E; i += 4) {
                float32x4_t v = vld1q_f32(s + i), be = vmulq_f32(vsigm(vaddq_f32(vld1q_f32(q + i), vld1q_f32(m->alpha + E + i))), vld1q_f32(m->alpha + i));
                vst1q_f32(s + i, vfmaq_f32(v, vmulq_f32(be, vsubq_f32(vld1q_f32(c + i), v)), vld1q_f32(xg + i)));
            } }
        m->t[P_LOOP] += now() - t1;
    }
    for (int i = 0; i < m->nout; i++) { visit(m, m->nin + m->nrec + i, &Sm[K * m->nrec + i], st, K, K - 1, pos, T, final); snprintf(nm, sizeof nm, "out-%d", i); dump(m, nm, st, T); }
    if (rows > 0 && logits) {
        double t1 = now(); if (rows > T) rows = T;
        float *x = st + (size_t)(T - rows) * E; for (int t = 0; t < rows; t++) rmsnorm(x + (size_t)t * E, m->out_norm, x + (size_t)t * E, E, m->eps);
        if (rows == 1 && m->ghead && gpu_tensor_matvec(m->ghead, x, logits) == 0) {
            /* done on Adreno GPU */
        } else {
            act a = quantize(m, x, NULL, rows, E); task k = mk(m, &m->head, &a, logits); run_tasks(m, &k, 1);
        }
        m->t[P_HEAD] += now() - t1;
    }
    m->t[P_TOTAL] += now() - t0;
    return 0;
}

int dory_is_model(const char *path) { char a[64]; return !gguf_peek_arch(path, a, sizeof a) && !strcmp(a, "dory2"); }
static void pair(dory *m, int il, const char *n, const float **w) { char b[96]; snprintf(b, sizeof b, "%s.weight", n); w[0] = vecf(m, il, b, 1); snprintf(b, sizeof b, "%s.bias", n); w[1] = vecf(m, il, b, 1); }
dory *dory_load(const char *path, int n_ctx, int threads, int batch, int loops, int last_loop) {
    dory *m = calloc(1, sizeof *m); double t0 = now(); if (gguf_open(&m->g, path)) { free(m); return NULL; }
    gguf_file *g = &m->g;
#define U(k) (int)gguf_u64(g, "dory2." k, 0)
    m->E = U("embedding_length"); m->nin = U("input_layer_count"); m->nrec = U("recurrent_layer_count"); m->nout = U("output_layer_count"); m->n_phys = m->nin + m->nrec + m->nout;
    m->H = U("attention.head_count"); m->KV = U("attention.head_count_kv"); m->hd = U("attention.key_length"); m->eps = gguf_f32(g, "dory2.attention.layer_norm_rms_epsilon", 1e-5f);
    m->hv = U("ssm.time_step_rank"); m->hk = U("ssm.group_count"); m->sk = U("ssm.state_size"); m->vd = U("ssm.inner_size"); m->m = U("ssm.householder_count"); m->nc = U("loop_conditioning.hidden_size"); m->maxl = U("loop_conditioning.max_loops");
    m->loops = loops ? loops : 2;              /* the file says 4; 2 scored the same on 40 questions (35) and is recommended by the makers */ m->last_loop = last_loop; m->pat = strdup(gguf_str(g, "dory2.layer_pattern", ""));
    if (U("ssm.conv_kernel") != DC + 1 || m->E <= 0 || m->H <= 0 || m->KV <= 0 || m->H % m->KV || m->m < 1 || m->m > 7 || m->sk <= 0 || m->sk % 8 || m->hd <= 0 || m->hd > 256 || m->hd % 16 || m->hk <= 0 || m->hv <= 0 || m->hv % m->hk || m->nc <= 0 || m->nin < 0 || m->nrec < 0 || m->nout < 0 || (int)strlen(m->pat) != m->n_phys || m->n_phys > MAXL || m->maxl != MAXLOOP) { fprintf(stderr, "dory: unsupported model dimensions\n"); return NULL; }
    if (m->loops < 1 || m->loops > MAXLOOP) { fprintf(stderr, "dory: loops must be 1 to %d\n", MAXLOOP); return NULL; }
    if (m->nin + (m->loops + 1) * m->nrec + 2 * m->nout > MAXSLOT) { fprintf(stderr, "dory: too many layer slots\n"); return NULL; }
    m->sv = m->vd / m->hv; m->kd = m->hk * m->sk; m->cd = m->m * m->vd + (m->m + 1) * m->kd; m->ulen = m->cd + m->hv + m->m * m->hv;
    if (m->sv * m->sk > 4096) { fprintf(stderr, "dory: unsupported state size\n"); return NULL; }
    gguf_kv *mx = gguf_find_kv(g, "dory2.loop_input_mixing"); m->mixing = !mx || gguf_u64(g, "dory2.loop_input_mixing", 1) != 0;
    m->eos = (int)gguf_u64(g, "tokenizer.ggml.eos_token_id", 11); if (tok_load(&m->tok, g)) return NULL;
    m->nth = threads; m->n_ctx = n_ctx; m->batch = batch > n_ctx ? n_ctx : batch; m->pool = pool_create(threads); m->fd_g = open(path, O_RDONLY | O_CLOEXEC); exact_mode = getenv("DORY_EXACT") != NULL; m->pk = envi("FOLD8_PACK8", 1) && !exact_mode ? 2 : 0;
    if (!exact_mode && envi("FOLD8_NPU_MM", 1) && envi("FOLD8_DORY_NPU", 1)) {
        /* Multi-loop Dory reuses its 24-layer shared block on every loop and batch;
         * auto-enable a 512 MB NPU weight cache when RAM is plentiful and unset. */
        if (m->loops > 1 && !getenv("FOLD8_NPU_CACHE_MB")) {
            FILE *mf = fopen("/proc/meminfo", "r");
            if (mf) {
                char lb[128]; long akb = 0;
                while (fgets(lb, sizeof lb, mf)) if (sscanf(lb, "MemAvailable: %ld", &akb) == 1) break;
                fclose(mf);
                if (akb >= 4500L * 1024L) setenv("FOLD8_NPU_CACHE_MB", "512", 0);
                else if (akb >= 3500L * 1024L) setenv("FOLD8_NPU_CACHE_MB", "256", 0);
            }
        }
        if (npu_mm_init_staged() == 0) {
            m->npu_on = 1;
            m->npu_mint = envi("FOLD8_NPU_MM_MINT", 16);
            if (m->batch == 256 && n_ctx >= 512) m->batch = 512;
        }
    }
    if (!exact_mode && gpu_requested(0)) {
        if (!gpu_init() && gpu_strict()) { fprintf(stderr, "gpu-strict: Adreno GPU unavailable\n"); return NULL; }
    }
    for (int p = 0; p < m->n_phys; p++) {
        layer *L = &m->L[p]; L->kind = m->pat[p]; L->norm = vecf(m, p, "attn_norm.weight", 1);
        if (p >= m->nin) { static const char *cn[4] = { "loop_gamma", "loop_beta", "loop_gate", "loop_adapter_gate" }; for (int c = 0; c < 4; c++) pair(m, p, cn[c], L->cw[c]); L->down = matf(m, p, "loop_adapter_down.weight", 0); L->up = matf(m, p, "loop_adapter_up.weight", 0); }
        if (L->kind == '-') { L->fu = matf(m, p, "ffn_up.weight", 0); gguf_tensor *t = ten(m, p, "ffn_down.weight", 1); if (m->pk && cols_ok(t)) L->fc = cols_load(&m->rt_, t); else L->fd = matf(m, p, "ffn_down.weight", 0); continue; }
        L->q = matf(m, p, "attn_q.weight", 0); L->k = matf(m, p, "attn_k.weight", 0); L->v = matf(m, p, "attn_v.weight", 0); L->o = matf(m, p, L->kind == 'M' ? "ssm_out.weight" : "attn_output.weight", 0);
        if (L->kind == 'M') { L->gate = matf(m, p, "attn_gate.weight", 0); L->alpha = matf(m, p, "ssm_alpha.weight", 0); L->betaw = matf(m, p, "ssm_beta.weight", 0); L->a = vecf(m, p, "ssm_a", 1); L->dt = vecf(m, p, "ssm_dt.bias", 1); L->conv = vecf(m, p, "ssm_conv1d.weight", 1); L->onorm = vecf(m, p, "ssm_norm.weight", 1); }
    }
    pair(m, -1, "loop_cond_up", m->cu); pair(m, -1, "loop_cond_down", m->cdn); pair(m, -1, "loop_entry_gamma", m->eg); pair(m, -1, "loop_entry_beta", m->eb); pair(m, -1, "loop_exit_gate", m->xg); if (m->mixing) pair(m, -1, "loop_input_mix", m->im);
    m->entry_norm = vecf(m, -1, "loop_entry_norm.weight", 1); m->out_norm = vecf(m, -1, "output_norm.weight", 1); m->upd = matf(m, -1, "state_update.weight", 0);
    { const float *a = vecf(m, -1, "state_alpha.weight", 1), *ub = vecf(m, -1, "state_update.bias", 1); m->alpha = malloc(sizeof(float) * 2 * (size_t)m->E); for (int i = 0; i < m->E; i++) { m->alpha[i] = a[i] > 20 ? a[i] : log1pf(expf(a[i])); m->alpha[m->E + i] = ub[i]; } }
    gguf_tensor *te = ten(m, -1, "token_embd.weight", 1); m->embd = te->data; m->embd_t = te->type;
    const char *hname = gguf_find(g, "output.weight") ? "output.weight" : "token_embd.weight";
    m->head = matf(m, -1, hname, 0); m->n_vocab = m->head.n_out;
    if (!exact_mode && gpu_requested(0) && gpu_ready()) {
        const int gm = gpu_mode();
        if (gm == GPU_MODE_HEAD || envi("FOLD8_GPU_HEAD", 0)) {
            gguf_tensor *th = ten(m, -1, hname, 1);
            if (gpu_tensor_supported(th->type))
                m->ghead = gpu_tensor_create(th->data, th->type, th->dims[0], th->dims[1]);
        }
    }
    conditions(m, m->loops); conditions(m, 1);
    m->hr = m->batch > 2 * PR ? m->batch : 2 * PR; m->hin = malloc(sizeof(float) * (size_t)m->hr * (size_t)m->E); m->hid = calloc((size_t)m->hr, 4); m->hpos = malloc(4 * (size_t)m->hr); for (int i = 0; i < m->hr; i++) m->hpos[i] = -1;
    m->scap = ((size_t)m->ulen * 4 + (size_t)m->cd * 6 + (size_t)m->E * 200 + 12288 * 16) * (size_t)m->batch + (32u << 20);
    m->sbuf = mmap(NULL, m->scap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m->sbuf == MAP_FAILED) { m->sbuf = NULL; fprintf(stderr, "dory: out of memory allocating scratch buffer\n"); return NULL; }
    int nm = 0, na = 0; for (int p = 0; p < m->n_phys; p++) { int v = p >= m->nin && p < m->nin + m->nrec ? m->loops : 1; nm += m->pat[p] == 'M' ? v : 0; na += m->pat[p] == '*' ? (m->last_loop ? 1 : v) : 0; }
    fprintf(stderr, "loaded %s: dory2 %d+%d+%d layers, %d loop%s (%s KV), embd %d | %d threads, ctx %d, batch %d\n  weights %.2f GB pinned, states %.0f MB, KV up to %.0f MB, %.1f s\n", path, m->nin, m->nrec, m->nout, m->loops, m->loops > 1 ? "s" : "", m->last_loop ? "last-loop" : "per-loop", m->E, threads, n_ctx, m->batch,
            pinned * 1e-9, nm * (double)m->hv * m->sv * m->sk * 4e-6, na * 4e-6 * m->KV * m->hd * n_ctx, now() - t0);
    return m;
}
/* slots in use: input block, shared block once per loop, output block; then the same for the draft stream */
static int slots(const dory *m, int draft, int *kind) {
    int n = 0; for (int i = 0; i < m->nin; i++) kind[n++] = m->L[i].kind;
    for (int st = 0; st <= draft; st++) {
        for (int k = 0; k < (st ? 1 : m->loops); k++) for (int i = 0; i < m->nrec; i++) { const char c = m->L[m->nin + i].kind; kind[n++] = c == '*' && k && m->last_loop ? 0 : c; }
        for (int i = 0; i < m->nout; i++) kind[n++] = m->L[m->nin + m->nrec + i].kind;
    }
    return n;
}
size_t dory_state(dory *m, int dir, int pos, int draft, void *buf) {
    int kind[MAXSLOT]; const int n = slots(m, draft, kind); st_io o = { dir, buf, 0 };
    for (int i = 0; i < n; i++) if (kind[i] && kind[i] != '*' && kind[i] != '-') {
        slot_t *S = &m->S[i]; gdp_alloc(m, S);
        if (dir == ST_SAVE && S->cpos != pos) return 0;                       /* tokens that may still be taken back */
        st_copy(&o, S->S, 4 * (size_t)m->hv * m->sv * m->sk); st_copy(&o, S->mix, 4 * (size_t)PR * m->cd); if (dir == ST_LOAD) S->cpos = pos;
    }
    if (dir == ST_LOAD) for (int i = 0; i < m->hr; i++) m->hpos[i] = -1;
    return o.n;
}
size_t dory_rows(dory *m, int dir, int from, int to, int draft, void *buf) {
    int kind[MAXSLOT]; const int n = slots(m, draft, kind); st_io o = { dir, buf, 0 };
    for (int i = 0; i < n; i++) if (kind[i] == '*') {
        slot_t *S = &m->S[i]; att_alloc(m, S);
        for (int h = 0; h < m->KV; h++) { const size_t at = ((size_t)h * m->n_ctx + (size_t)from) * m->hd, b = 2 * (size_t)(to - from) * m->hd; st_copy(&o, S->K + at, b); st_copy(&o, S->V + at, b); }
    }
    return o.n;
}
size_t dory_kv_bytes(const dory *m) {
    size_t n = 0; for (int i = 0; i < m->nin + m->nrec + m->nout; i++) if (m->L[i].kind == '*') n += i >= m->nin && i < m->nin + m->nrec && !m->last_loop ? (size_t)m->loops : 1;
    return n * 4 * (size_t)m->KV * (size_t)m->n_ctx * (size_t)m->hd;
}
void dory_reset(dory *m) { for (int i = 0; i < MAXSLOT; i++) { slot_t *s = &m->S[i]; s->cpos = 0; if (s->S) memset(s->S, 0, sizeof(float) * (size_t)m->hv * m->sv * m->sk); } for (int i = 0; i < m->hr; i++) m->hpos[i] = -1; }
void dory_free(dory *m) { if (!m) return; if (m->ghead) gpu_tensor_free(m->ghead); pool_destroy(m->pool); free(m); }
int dory_n_vocab(const dory *m) { return m->n_vocab; }
int dory_batch(const dory *m) { return m->batch; }
int dory_loops(const dory *m) { return m->loops; }
int dory_eos(const dory *m) { return m->eos; }
const tokenizer *dory_tokenizer(const dory *m) { return &m->tok; }
struct pool *dory_pool(dory *m) { return m ? m->pool : NULL; }
void dory_stats(dory *m, int tokens) {
    if (envi("DORY_PROF", 0) && tokens > 0) { fprintf(stderr, "ms per token:"); for (int i = 0; i < P_N; i++) fprintf(stderr, " %s %.2f%s", pname[i], 1e3 * m->t[i] / tokens, i + 1 < P_N ? "," : "\n"); fprintf(stderr, "mlp units on: %.1f%%\n", m->relu_n ? 100.0 * (double)m->relu_on / (double)m->relu_n : 0); }
    memset(m->t, 0, sizeof m->t); m->relu_on = m->relu_n = 0;
}
