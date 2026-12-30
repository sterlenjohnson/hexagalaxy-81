/* Inkling 2 Mini forward pass. Reference: llama.cpp src/models/inkling2.cpp and
 * inkling2-loop.cpp. 24 stored layers; layers [6,18) run 3 times, each visit with
 * its own KV and convolution state ("slot"), so 48 layer visits per token. */
#define _GNU_SOURCE
#include "ink2.h"
#include "state.h"
#include "media.h"
#include "rt.h"
#include "expert_cache.h"
#include "prefetch.h"
#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

enum { MAXL = 64, MAXSLOT = 96, NCONV = 4, CTL_Q = 0, CTL_K, CTL_V, CTL_F, NCTL, HIST = 32 };
typedef struct {
    int swa;
    mat q, k, v, gate, out, rel, sink, kdyn, vdyn, router;
    mat gu, down;                       /* one expert's shape; w = expert 0 in the file mapping */
    p8_fn xgu, xdown; size_t xgu_b, xdown_b;   /* fast expert layout (xpack.h): kernels, bytes per 8 rows */
    size_t gu_bytes, down_bytes; uint64_t gu_off, down_off;
    const float *norm, *qn, *kn, *vn, *ffn_norm, *attn_res, *ffn_res, *q_clip, *rel_clip, *rel_bias, *probs_b;
    const float *kconv, *vconv, *pconv, *fconv;
    int n_attn_res, extent;
    mat cd[NCTL], cg[NCTL], cf[NCTL]; const float *msgq;
} layer;
typedef struct {                        /* per layer visit */
    float *hk, *hv, *hp, *hf;           /* convolution inputs, ring of HIST positions */
    float16_t *K, *V;                   /* [n_kv][ring][head_dim] */
} slot_t;
enum { P_MIX, P_CTL, P_QKV, P_ATTN, P_OUT, P_ROUTE, P_IO, P_EXP, P_ACT, P_HEAD, P_TOTAL, P_N };
static const char *pname[P_N] = { "mix+norm", "loop ctrl", "qkv+gate", "attention", "attn out", "router", "expert io", "experts", "activation", "head", "total" };

struct ink2 {
    union { struct { RT_FIELDS; }; rt rt_; };
    tokenizer tok;
    int n_layer, n_embd, n_head, n_kv, hd, n_exp, n_used, n_ff, n_vocab, n_vpad, n_ctx, batch, eos;
    int block, lstart, lend, lcount, passes, ring, n_rel, n_slot, looped;
    float eps, qk_clip, rel_clip, wscale, beta, lbeta, cap, la, lfloor;
    layer L[MAXL]; slot_t S[MAXSLOT];
    mat head; const uint8_t *embd; uint32_t embd_t;
    const float *tok_norm, *out_norm, *out_res;
    expert_cache *ec; pfq *io;
    double t[P_N]; uint64_t uses, miss, miss_b, evals, overlap, overlap_n, skipped; float skip;
    struct ink2_draft *dr; float *feat; /* DSpark draft and its taps [4][batch][n_embd] */
    uint8_t *lastsel;                   /* [n_layer][n_exp] experts of the previous visit */
};

/* ---- attention over the depth ---- */
typedef struct { float *x, *n; } state;          /* block output and its normalized copy, [T][n_embd] */
static void norm_state(ink2 *m, state *s, int T) {
    s->n = sgetf(m, (size_t)T * m->n_embd);
    for (int t = 0; t < T; t++) rmsnorm(s->x + (size_t)t * m->n_embd, NULL, s->n + (size_t)t * m->n_embd, m->n_embd, 1e-6f);
}
/* out[q] [T][n_embd]: softmax-weighted mix of normalized blocks and cur */
static void mix(ink2 *m, state *b, int nb, const float *cur, const float *query, int nq, float **out, int T) {
    const int E = m->n_embd; const float sc = 1.0f / sqrtf((float)E);
    for (int i = 0; i < nb; i++) if (!b[i].n) norm_state(m, &b[i], T);
    float *cn = sgetf(m, E);
    for (int t = 0; t < T; t++) {
        const float *src[16]; float w[16];
        rmsnorm(cur + (size_t)t * E, NULL, cn, E, 1e-6f);
        for (int i = 0; i < nb; i++) src[i] = b[nb - 1 - i].n + (size_t)t * E;
        src[nb] = cn;
        for (int q = 0; q < nq; q++) {
            float mx = -1e30f, s = 0, *o = out[q] + (size_t)t * E;
            for (int i = 0; i <= nb; i++) { w[i] = dotf(src[i], query + (size_t)q * E, E) * sc; if (w[i] > mx) mx = w[i]; }
            for (int i = 0; i <= nb; i++) s += w[i] = expf(w[i] - mx);
            for (int i = 0; i <= nb; i++) w[i] /= s;
            for (int j = 0; j < E; j++) o[j] = src[0][j] * w[0];
            for (int i = 1; i <= nb; i++) { const float *p = src[i], c = w[i]; for (int j = 0; j < E; j++) o[j] += p[j] * c; }
        }
    }
}
/* x[i] = (1 - tanh(F g)) x[i] + tanh(G g) msg[i], g = D [norm(x); norm(msg)], for several controllers at once */
static void control(ink2 *m, const layer *L, const int *which, int nc, float **x, float **msg, int T) {
    const int E = m->n_embd; double t0 = now(); size_t mark = m->sused;
    task tk[2 * NCTL]; float *g[NCTL], *gn[NCTL], *fg[NCTL];
    for (int c = 0; c < nc; c++) {
        float *in = sgetf(m, (size_t)T * 2 * E); int R = L->cd[which[c]].n_out;
        for (int t = 0; t < T; t++) {
            rmsnorm(x[c] + (size_t)t * E, NULL, in + (size_t)t * 2 * E, E, 1e-6f);
            rmsnorm(msg[c] + (size_t)t * E, NULL, in + (size_t)t * 2 * E + E, E, 1e-6f);
        }
        act a = L->cd[which[c]].type == Q4_T_F32 ? (act){ .T = T, .x = in, .n = 2 * E } : quantize(m, in, NULL, T, 2 * E);
        g[c] = sgetf(m, (size_t)T * R); tk[c] = mk(m, &L->cd[which[c]], &a, g[c]);
    }
    run_tasks(m, tk, nc);
    for (int c = 0; c < nc; c++) {
        int R = L->cd[which[c]].n_out;
        act a = L->cg[which[c]].type == Q4_T_F32 ? (act){ .T = T, .x = g[c], .n = R } : quantize(m, g[c], NULL, T, R);
        gn[c] = sgetf(m, (size_t)T * E); fg[c] = sgetf(m, (size_t)T * E);
        tk[2 * c] = mk(m, &L->cg[which[c]], &a, gn[c]); tk[2 * c + 1] = mk(m, &L->cf[which[c]], &a, fg[c]);
    }
    run_tasks(m, tk, 2 * nc);
    for (int c = 0; c < nc; c++)
        for (size_t i = 0; i < (size_t)T * E; i += 4) {
            float32x4_t v = vld1q_f32(x[c] + i);
            v = vfmsq_f32(v, vtanh_(vld1q_f32(fg[c] + i)), v);
            vst1q_f32(x[c] + i, vfmaq_f32(v, vtanh_(vld1q_f32(gn[c] + i)), vld1q_f32(msg[c] + i)));
        }
    m->sused = mark; m->t[P_CTL] += now() - t0;
}
/* causal length-4 convolution with residual; h = ring of past inputs, dyn = extra taps [T][heads][4] */
static void convolve(ink2 *m, float *x, int n, const float *w, const float *dyn, int heads, float *h, int pos, int T) {
    size_t mark = m->sused; float *in = sgetf(m, (size_t)(T + 3) * n);
    for (int k = 0; k < 3; k++) {
        int p = pos - 3 + k;
        if (p < 0) memset(in + (size_t)k * n, 0, sizeof(float) * n); else memcpy(in + (size_t)k * n, h + (size_t)(p % HIST) * n, sizeof(float) * n);
    }
    memcpy(in + (size_t)3 * n, x, sizeof(float) * (size_t)T * n);
    for (int t = T > HIST ? T - HIST : 0; t < T; t++) memcpy(h + (size_t)((pos + t) % HIST) * n, x + (size_t)t * n, sizeof(float) * n);
    const float sc = 1.0f / sqrtf((dyn ? 2 : 1) * (float)NCONV + 1.0f);
    for (int t = 0; t < T; t++) {
        const float *a = in + (size_t)t * n, *b = a + n, *c = b + n, *d = c + n; float *y = x + (size_t)t * n;
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            float32x4x4_t W = vld4q_f32(w + 4 * i);
            float32x4_t vd = vld1q_f32(d + i), s = vfmaq_f32(vd, vd, W.val[3]);
            s = vfmaq_f32(s, vld1q_f32(a + i), W.val[0]); s = vfmaq_f32(s, vld1q_f32(b + i), W.val[1]); s = vfmaq_f32(s, vld1q_f32(c + i), W.val[2]);
            if (dyn) {
                const float *q = dyn + ((size_t)t * heads + i / (n / heads)) * 4;
                s = vfmaq_n_f32(s, vd, q[0]); s = vfmaq_n_f32(s, vld1q_f32(c + i), q[1]); s = vfmaq_n_f32(s, vld1q_f32(b + i), q[2]); s = vfmaq_n_f32(s, vld1q_f32(a + i), q[3]);
            }
            vst1q_f32(y + i, vmulq_n_f32(s, sc));
        }
    }
    m->sused = mark;
}

/* ---- attention ---- */
typedef struct { ink2 *m; const layer *L; slot_t *S; const float *q, *k, *v, *r, *sink; float *o; int pos, T, ring; atomic_int next; } ajob;
__attribute__((target("fp16fml"))) static void attn_worker(void *a, int tid, int nt, int n) {
    (void)tid; (void)nt; (void)n;
    ajob *J = a; ink2 *m = J->m; const int D = m->hd, G = m->n_head / m->n_kv, NR = m->n_rel, ring = J->ring;
    const float sc = 1.0f / sqrtf((float)D);
    float *s = malloc(sizeof(float) * (size_t)(J->pos + J->T + 8)); int g;
    while ((g = atomic_fetch_add(&J->next, 1)) < m->n_kv * J->T) {
        const int t = g / m->n_kv, kh = g % m->n_kv, p = J->pos + t, win = J->L->swa ? J->L->extent : p + 1;
        const int lo = p + 1 > win ? p + 1 - win : 0;
        const float16_t *K = J->S->K + (size_t)kh * ring * D, *V = J->S->V + (size_t)kh * ring * D;
        for (int h = 0; h < G; h++) {
            const int hd = kh * G + h;
            const float *q = J->q + ((size_t)t * m->n_head + hd) * D, *r = J->r + ((size_t)t * m->n_head + hd) * NR;
            const float sk = J->sink[(size_t)t * m->n_head + hd]; float *o = J->o + ((size_t)t * m->n_head + hd) * D;
            float16_t qh[256]; float mx = 0.0f;                /* the sink's own score is 0 */
            for (int i = 0; i < D; i += 8) vst1q_f16(qh + i, vcombine_f16(vcvt_f16_f32(vld1q_f32(q + i)), vcvt_f16_f32(vld1q_f32(q + i + 4))));
            for (int c = lo; c <= p; c++) {
                const float16_t *k = K + (size_t)(c % ring) * D; const int d = p - c;
                float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
                for (int i = 0; i < D; i += 16) {
                    float16x8_t k0 = vld1q_f16(k + i), k1 = vld1q_f16(k + i + 8), q0 = vld1q_f16(qh + i), q1 = vld1q_f16(qh + i + 8);
                    s0 = vfmlalq_low_f16(s0, k0, q0); s1 = vfmlalq_high_f16(s1, k0, q0); s2 = vfmlalq_low_f16(s2, k1, q1); s3 = vfmlalq_high_f16(s3, k1, q1);
                }
                float z = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3))) * sc - sk;
                if (d < J->L->extent) z += dotf(J->L->rel_bias + (size_t)d * NR, r, NR);
                s[c - lo] = z; if (z > mx) mx = z;
            }
            const int cnt = p + 1 - lo; float32x4_t sum = vdupq_n_f32(0), vm = vdupq_n_f32(mx);
            for (int i = cnt; i < cnt + 4; i++) s[i] = -1e30f;
            for (int i = 0; i < cnt; i += 4) { float32x4_t e = vsubq_f32(vld1q_f32(s + i), vm); e = vbslq_f32(vcltq_f32(e, vdupq_n_f32(-80)), vdupq_n_f32(0), vexp(e)); vst1q_f32(s + i, e); sum = vaddq_f32(sum, e); }
            const float inv = 1.0f / (expf(-mx) + vaddvq_f32(sum));
            float32x4_t acc[64]; for (int i = 0; i < D / 4; i++) acc[i] = vdupq_n_f32(0);
            for (int c = 0; c < cnt; c++) {
                const float w = s[c] * inv; if (w < 1e-9f) continue;
                const float16_t *v = V + (size_t)((lo + c) % ring) * D;
                for (int i = 0; i < D / 4; i += 2) { float16x8_t x = vld1q_f16(v + 4 * i); acc[i] = vfmaq_n_f32(acc[i], vcvt_f32_f16(vget_low_f16(x)), w); acc[i + 1] = vfmaq_n_f32(acc[i + 1], vcvt_high_f32_f16(x), w); }
            }
            for (int i = 0; i < D / 4; i++) vst1q_f32(o + 4 * i, acc[i]);
        }
    }
    free(s);
}

/* ---- experts ---- */
typedef struct { uint32_t type; int n, rows; size_t rb, xb; uint8_t *out; } xconv;
static void convert(void *a, const void *data) { const xconv *c = a; for (int r = 0; r < c->rows; r += 8) xp_pack(c->type, (const uint8_t *)data + (size_t)r * c->rb, c->rb, c->n, c->out + (size_t)(r / 8) * c->xb); }
static int fetch_expert(ink2 *m, const layer *L, int il, int e, int *tick) {
    uint64_t offs[2] = { L->gu_off + (uint64_t)e * L->gu_bytes, L->down_off + (uint64_t)e * L->down_bytes };
    size_t lens[2] = { L->gu_bytes, L->down_bytes }; expert_slot s[2]; const mat *w[2] = { &L->gu, &L->down };
    const size_t xb[2] = { L->xgu ? L->xgu_b : 0, L->xdown ? L->xdown_b : 0 }; uint64_t so[2] = { xb[0] ? 0 : offs[0], xb[1] ? 0 : offs[1] }; size_t sl[2]; for (int k = 0; k < 2; k++) sl[k] = xb[k] ? xb[k] * (size_t)(w[k]->n_out / 8) : lens[k];
    if (expert_cache_reserve_nr(m->ec, il, e, so, sl, 2, s)) return -1;
    for (int k = 0; k < 2; k++) if ((tick[k] = xb[k] ? pfq_submit_conv(m->io, offs[k], lens[k], convert, &(xconv){ w[k]->type, w[k]->n_in, w[k]->n_out, w[k]->rb, xb[k], (uint8_t *)s[k].base }, sizeof(xconv)) : pfq_submit(m->io, offs[k], lens[k], s[k].base)) < 0) { fprintf(stderr, "ink2: read queue full\n"); abort(); }
    m->miss++; m->miss_b += lens[0] + lens[1];
    return 0;
}
typedef struct { ink2 *m; float **gu, **h; int n; atomic_int next; act *a; } sjob;
static void situ_worker(void *a, int tid, int nt, int n) {
    (void)tid; (void)nt; (void)n;
    sjob *J = a; ink2 *m = J->m; int u; const int F = m->n_ff;
    const float ib = 1.0f / m->beta, il = 1.0f / m->lbeta, k = m->beta * m->lbeta;
    while ((u = atomic_fetch_add(&J->next, 1)) < J->n) {
        const float *g = J->gu[u], *up = g + F; float *h = J->h[u];
        for (int i = 0; i < F; i += 4) {
            float32x4_t x = vld1q_f32(g + i);
            float32x4_t y = vmulq_f32(vtanh_(vmulq_n_f32(x, ib)), vsigm(x));
            vst1q_f32(h + i, vmulq_n_f32(vmulq_f32(y, vtanh_(vmulq_n_f32(vld1q_f32(up + i), il))), k));
        }
        if (J->a->px) p8_quant(h, J->a->px + (size_t)u * 2 * F, J->a->pd + (size_t)u * ((F + 255) / 256), J->a->p16 + (size_t)u * (F / 16), J->a->p32 + (size_t)u * (F / 32), NULL, F);
        else q4_quant_row_q8k_hl(h, J->a->hl + (size_t)u * 2 * F, J->a->dy + (size_t)u * (F / 32), J->a->bs + (size_t)u * (F / 32), (uint64_t)F);
    }
}
static void moe(ink2 *m, const layer *L, int il, float *x, int T) {
    const int E = m->n_embd, NE = m->n_exp, U = m->n_used, F = m->n_ff; double t0 = now();
    act a = quantize(m, x, NULL, T, E);
    float *lg = sgetf(m, (size_t)T * NE); task tr = mk(m, &L->router, &a, lg);
    run_tasks(m, &tr, 1);
    int *sel = sget(m, sizeof(int) * (size_t)T * U), cnt[256] = { 0 }, first[257], fill[256]; float *w = sgetf(m, (size_t)T * U);
    for (int t = 0; t < T; t++) {
        float *l = lg + (size_t)t * NE, p[256], b[256], s = 1e-20f;
        for (int e = 0; e < NE; e++) { p[e] = 1.0f / (1.0f + expf(-l[e])); b[e] = p[e] + (L->probs_b ? L->probs_b[e] : 0); }
        for (int u = 0; u < U; u++) {
            int bi = 0; for (int e = 1; e < NE; e++) if (b[e] > b[bi]) bi = e;
            b[bi] = -1e30f; sel[t * U + u] = bi; w[t * U + u] = p[bi]; s += p[bi];
        }
        /* expert skip: experts whose share is below skip/U are not evaluated */
        for (int u = 0; u < U; u++) {
            float *q = &w[t * U + u];
            if (*q * U < m->skip * s) { sel[t * U + u] = -1; m->skipped++; continue; }
            *q *= m->wscale / s; cnt[sel[t * U + u]]++;
        }
    }
    double t1 = now(); m->t[P_ROUTE] += t1 - t0;
    if (T == 1) {                                             /* statistics: experts repeated from the layer's previous visit */
        uint8_t *ls = m->lastsel + il * NE; for (int u = 0; u < U; u++) if (sel[u] >= 0) m->overlap += ls[sel[u]];
        m->overlap_n += U; memset(ls, 0, NE); for (int u = 0; u < U; u++) if (sel[u] >= 0) ls[sel[u]] = 1;
    }
    /* uses grouped by expert */
    first[0] = 0; for (int e = 0; e < NE; e++) { first[e + 1] = first[e] + cnt[e]; fill[e] = first[e]; }
    const int N = first[NE]; int *ut = sget(m, sizeof(int) * (size_t)N); float *uw = sgetf(m, N);
    for (int i = 0; i < T * U; i++) if (sel[i] >= 0) { int k = fill[sel[i]]++; ut[k] = i / U; uw[k] = w[i]; }
    m->uses += N;
    int tick[256][2]; uint8_t pend[256] = { 0 }; struct { const uint8_t *gu, *down; } ew[256];   /* copied: the table moves on insert, the data does not */
    for (int e = 0; e < NE; e++) if (cnt[e]) { const expert_weights *q = expert_cache_lookup_pin(m->ec, il, e); if (q) { ew[e].gu = q->gate; ew[e].down = q->up; } else pend[e] = 1; }
    for (int e = 0; e < NE; e++) if (pend[e]) { if (fetch_expert(m, L, il, e, tick[e])) { fprintf(stderr, "ink2: expert cache too small for this batch\n"); abort(); } }
    float **gu = sget(m, sizeof(float *) * (size_t)N), **h = sget(m, sizeof(float *) * (size_t)N), **y = sget(m, sizeof(float *) * (size_t)N);
    float *gb = sgetf(m, (size_t)N * 2 * F), *hb = sgetf(m, (size_t)N * F), *yb = sgetf(m, (size_t)N * E);
    for (int k = 0; k < N; k++) { gu[k] = gb + (size_t)k * 2 * F; h[k] = hb + (size_t)k * F; y[k] = yb + (size_t)k * E; }
    const int8_t **xs = sget(m, sizeof(void *) * (size_t)N), **hs = sget(m, sizeof(void *) * (size_t)N);
    const float **dy = sget(m, sizeof(void *) * (size_t)N), **bs = sget(m, sizeof(void *) * (size_t)N), **hd = sget(m, sizeof(void *) * (size_t)N), **hbs = sget(m, sizeof(void *) * (size_t)N);
    const float **xf = sget(m, sizeof(void *) * (size_t)N); for (int k = 0; k < N; k++) xf[k] = x + (size_t)ut[k] * E;
    act ha = { .T = N, .n = F, .hl = sget(m, (size_t)N * 2 * F), .dy = sgetf(m, (size_t)N * (F / 32)), .bs = sgetf(m, (size_t)N * (F / 32)) };
    for (int k = 0; k < N; k++) {
        if (a.hl) { xs[k] = a.hl + (size_t)ut[k] * 2 * E; dy[k] = a.dy + (size_t)ut[k] * (E / 32); bs[k] = a.bs + (size_t)ut[k] * (E / 32); }
        hs[k] = ha.hl + (size_t)k * 2 * F; hd[k] = ha.dy + (size_t)k * (F / 32); hbs[k] = ha.bs + (size_t)k * (F / 32);
    }
    p8_act *pg = NULL, *ph = NULL; const int nb = (F + 255) / 256;
    if (L->xgu) {
        if (!a.px) {
            a.px = sget(m, (size_t)T * 2 * E); a.pd = sgetf(m, (size_t)T * ((E + 255) / 256));
            a.p16 = sget(m, (size_t)T * (E / 16) * 4); a.p32 = sget(m, (size_t)T * (E / 32) * 4);
            if (L->gu.type == Q4_T_IQ1_M) a.pb8 = sget(m, (size_t)T * (E / 8) * 4);
            for (int t = 0; t < T; t++) p8_quant(x + (size_t)t * E, a.px + (size_t)t * 2 * E, a.pd + (size_t)t * ((E + 255) / 256), a.p16 + (size_t)t * (E / 16), a.p32 + (size_t)t * (E / 32), a.pb8 ? a.pb8 + (size_t)t * (E / 8) : NULL, E);
        }
        int32_t *b8 = NULL;
        if (L->gu.type == Q4_T_IQ1_M) {
            if (a.pb8) b8 = a.pb8;
            else {
                b8 = sget(m, (size_t)T * (E / 8) * 4);
                for (int t = 0; t < T; t++) for (int i = 0; i < E / 8; i++) b8[t * (E / 8) + i] = 128 * vaddlvq_s16(vmovl_s8(vld1_s8(a.px + (size_t)t * 2 * E + 16 * i))) + vaddlvq_s16(vmovl_s8(vld1_s8(a.px + (size_t)t * 2 * E + 16 * i + 8)));
            }
        }
        pg = sget(m, sizeof(p8_act) * (size_t)N);
        for (int k = 0; k < N; k++) { const size_t t = (size_t)ut[k]; pg[k] = (p8_act){ a.px + t * 2 * E, a.pd + t * (E / 256), a.p16 + t * (E / 16), a.p32 + t * (E / 32), b8 ? b8 + t * (E / 8) : NULL }; }
    } else if (!a.hl) {
        a.hl = sget(m, (size_t)T * 2 * E); a.dy = sgetf(m, (size_t)T * (E / 32)); a.bs = sgetf(m, (size_t)T * (E / 32));
        for (int t = 0; t < T; t++) q4_quant_row_q8k_hl(x + (size_t)t * E, a.hl + (size_t)t * 2 * E, a.dy + (size_t)t * (E / 32), a.bs + (size_t)t * (E / 32), (uint64_t)E);
        for (int k = 0; k < N; k++) { xs[k] = a.hl + (size_t)ut[k] * 2 * E; dy[k] = a.dy + (size_t)ut[k] * (E / 32); bs[k] = a.bs + (size_t)ut[k] * (E / 32); }
    }
    if (L->xdown) {
        ha.px = (int8_t *)ha.hl; ha.pd = sgetf(m, (size_t)N * nb); ha.p16 = sget(m, (size_t)N * (F / 16) * 4); ha.p32 = sget(m, (size_t)N * (F / 32) * 4); ph = sget(m, sizeof(p8_act) * (size_t)N);
        for (int k = 0; k < N; k++) ph[k] = (p8_act){ ha.px + (size_t)k * 2 * F, ha.pd + (size_t)k * nb, ha.p16 + (size_t)k * (F / 16), ha.p32 + (size_t)k * (F / 32), NULL };
    }
    task tk[256]; const q4_hl_mt_fn fg = q4_hl_mt_for(L->gu.type), fd = q4_hl_mt_for(L->down.type);
    /* first the experts already in memory, then those whose reads ran meanwhile */
    for (int phase = 0; phase < 2; phase++) {
        int n = 0; double t2 = now();
        for (int e = 0; e < NE; e++) if (cnt[e] && pend[e] == phase) {
            if (phase) {
                if (pfq_wait(m->io, tick[e][0]) || pfq_wait(m->io, tick[e][1])) { fprintf(stderr, "ink2: expert read failed\n"); abort(); }
                expert_cache_commit(m->ec, il, e); const expert_weights *q = expert_cache_peek_pin(m->ec, il, e); ew[e].gu = q->gate; ew[e].down = q->up;
            }
            tk[n++] = (task){ .fn = fg, .w = ew[e].gu, .rb = L->xgu ? L->xgu_b / 8 : L->gu.rb, .n_in = E, .n_out = 2 * F, .nt = cnt[e], .xs = xs + first[e], .dys = dy + first[e], .bss = bs + first[e], .xf = exact_mode ? xf + first[e] : NULL, .ys = gu + first[e], .type = L->gu.type, .p8 = L->xgu, .pa = L->xgu ? pg + first[e] : NULL };
        }
        double t3 = now(); m->t[P_IO] += t3 - t2;
        run_tasks(m, tk, n); m->t[P_EXP] += now() - t3;
        if (!phase && !memchr(pend, 1, NE)) break;
    }
    double t4 = now(); sjob sj = { m, gu, h, N, 0, &ha };
    pool_run(m->pool, situ_worker, &sj, m->nth);
    double t5 = now(); m->t[P_ACT] += t5 - t4;
    int n = 0;
    for (int e = 0; e < NE; e++) if (cnt[e]) {
        tk[n++] = (task){ .fn = fd, .w = ew[e].down, .rb = L->xdown ? L->xdown_b / 8 : L->down.rb, .n_in = F, .n_out = E, .nt = cnt[e], .xs = hs + first[e], .dys = hd + first[e], .bss = hbs + first[e], .xf = exact_mode ? (const float **)(void *)(h + first[e]) : NULL, .ys = y + first[e], .type = L->down.type, .p8 = L->xdown, .pa = L->xdown ? ph + first[e] : NULL };
    }
    run_tasks(m, tk, n);
    memset(x, 0, sizeof(float) * (size_t)T * E);
    for (int k = 0; k < N; k++) { float *o = x + (size_t)ut[k] * E; const float *s = y[k], c = uw[k]; for (int i = 0; i < E; i++) o[i] += s[i] * c; }
    for (int e = 0; e < NE; e++) if (cnt[e]) expert_cache_unpin(m->ec, il, e);
    m->t[P_EXP] += now() - t5;
}

/* one layer visit; cur [T][n_embd] is replaced by a new buffer */
static float *visit(ink2 *m, int slot, int ip, float *cur, state *blk, int *nb, float **msg, int pos, int T) {
    const layer *L = &m->L[ip]; slot_t *S = &m->S[slot]; const int E = m->n_embd, H = m->n_head, KV = m->n_kv, D = m->hd; const size_t TE = (size_t)T * E;
    float *out = sgetf(m, TE), *in[3]; size_t mark = m->sused; double t0 = now();
    for (int j = 0; j < 3; j++) in[j] = sgetf(m, TE);
    const int three = !L->swa;
    if (L->attn_res) mix(m, blk, *nb, cur, L->attn_res, three ? 3 : 1, in, T); else memcpy(in[0], cur, TE * 4);
    if (!three || !L->attn_res) { if (msg) { memcpy(in[1], in[0], TE * 4); memcpy(in[2], in[0], TE * 4); } else in[1] = in[2] = in[0]; }
    m->t[P_MIX] += now() - t0;
    if (msg) { int w[3] = { CTL_Q, CTL_K, CTL_V }; control(m, L, w, 3, in, msg, T); }
    t0 = now();
    const float *nw[3] = { three ? L->qn : L->norm, three ? L->kn : L->norm, three ? L->vn : L->norm };
    for (int j = 0; j < (in[1] == in[0] ? 1 : 3); j++) for (int t = 0; t < T; t++) rmsnorm(in[j] + (size_t)t * E, nw[j], in[j] + (size_t)t * E, E, m->eps);
    act a[3]; a[0] = quantize(m, in[0], NULL, T, E);
    if (in[1] == in[0]) a[1] = a[2] = a[0]; else { a[1] = quantize(m, in[1], NULL, T, E); a[2] = quantize(m, in[2], NULL, T, E); }
    float *q = sgetf(m, (size_t)T * H * D), *gt = sgetf(m, (size_t)T * H * D), *k = sgetf(m, (size_t)T * KV * D), *v = sgetf(m, (size_t)T * KV * D);
    float *r = sgetf(m, (size_t)T * H * m->n_rel), *sk = sgetf(m, (size_t)T * H), *kd = NULL, *vd = NULL;
    task tk[8]; int n = 0;
    tk[n++] = mk(m, &L->q, &a[0], q); tk[n++] = mk(m, &L->gate, &a[0], gt); tk[n++] = mk(m, &L->k, &a[1], k); tk[n++] = mk(m, &L->v, &a[2], v);
    tk[n++] = mk(m, &L->rel, &a[0], r); tk[n++] = mk(m, &L->sink, &a[0], sk);
    if (three) { kd = sgetf(m, (size_t)T * L->kdyn.n_out); vd = sgetf(m, (size_t)T * L->vdyn.n_out); tk[n++] = mk(m, &L->kdyn, &a[1], kd); tk[n++] = mk(m, &L->vdyn, &a[2], vd); }
    run_tasks(m, tk, n);
    double t1 = now(); m->t[P_QKV] += t1 - t0;
    convolve(m, k, KV * D, L->kconv, kd, KV, S->hk, pos, T);
    convolve(m, v, KV * D, L->vconv, vd, KV, S->hv, pos, T);
    const int ring = L->swa ? m->ring : m->n_ctx;
    for (int t = 0; t < T; t++) {
        const float tau = three ? 1.0f + m->la * logf(fmaxf(1.0f, (float)(pos + t + 1) / m->lfloor)) : 1.0f;
        for (int h = 0; h < H; h++) {
            float *qh = q + ((size_t)t * H + h) * D, *rh = r + ((size_t)t * H + h) * m->n_rel;
            clip(qh, L->q_clip + (size_t)h * D, D, m->qk_clip); clip(rh, L->rel_clip + (size_t)h * m->n_rel, m->n_rel, m->rel_clip);
            if (tau != 1.0f) { for (int i = 0; i < D; i++) qh[i] *= tau; for (int i = 0; i < m->n_rel; i++) rh[i] *= tau; }
        }
        for (int h = 0; h < KV; h++) {
            float *kh = k + ((size_t)t * KV + h) * D, *vh = v + ((size_t)t * KV + h) * D;
            clip(kh, NULL, D, m->qk_clip); rmsnorm(vh, NULL, vh, D, m->eps);
            const size_t o = ((size_t)h * ring + (size_t)((pos + t) % ring)) * D;
            for (int i = 0; i < D; i += 4) { vst1_f16(S->K + o + i, vcvt_f16_f32(vld1q_f32(kh + i))); vst1_f16(S->V + o + i, vcvt_f16_f32(vld1q_f32(vh + i))); }
        }
    }
    float *o = sgetf(m, (size_t)T * H * D);
    ajob aj = { m, L, S, q, k, v, r, sk, o, pos, T, ring, 0 };
    pool_run(m->pool, attn_worker, &aj, m->nth);
    for (size_t i = 0; i < (size_t)T * H * D; i += 4) vst1q_f32(o + i, vmulq_f32(vld1q_f32(o + i), vsigm(vld1q_f32(gt + i))));
    double t2 = now(); m->t[P_ATTN] += t2 - t1;
    act oa = quantize(m, o, NULL, T, H * D); task to = mk(m, &L->out, &oa, out); run_tasks(m, &to, 1);
    convolve(m, out, E, L->pconv, NULL, 0, S->hp, pos, T);
    double t3 = now(); m->t[P_OUT] += t3 - t2;
    if (ip % m->block == 0) blk[(*nb)++] = (state){ cur, NULL };
    else for (size_t i = 0; i < TE; i++) out[i] += cur[i];
    /* the new block's normalized copy must outlive this visit: place it at the arena mark */
    m->sused = mark;
    if (!blk[*nb - 1].n) norm_state(m, &blk[*nb - 1], T);   /* so every block has one from here on */
    mark = m->sused;
    float *f = sgetf(m, TE); mix(m, blk, *nb, out, L->ffn_res, 1, &f, T);
    m->t[P_MIX] += now() - t3;
    if (msg) { int w = CTL_F; control(m, L, &w, 1, &f, msg + 3, T); }
    for (int t = 0; t < T; t++) rmsnorm(f + (size_t)t * E, L->ffn_norm, f + (size_t)t * E, E, m->eps);
    moe(m, L, ip, f, T);
    convolve(m, f, E, L->fconv, NULL, 0, S->hf, pos, T);
    for (size_t i = 0; i < TE; i++) out[i] += f[i];
    m->sused = mark;
    return out;
}

static void draft_tap(ink2 *m, int visit, const float *x, int T);
static FILE *dump_f;
static void dump(ink2 *m, int slot, const float *x, int T) {
    static int on = -1;
    if (on < 0) { const char *s = getenv("INK2_DUMP"); on = s && *s; if (on) dump_f = fopen(s, "wb"); }
    if (!on || !dump_f) return;
    char nm[32]; int32_t h[2] = { snprintf(nm, sizeof nm, "l_out-%d", slot), m->n_embd };
    fwrite(h, 4, 2, dump_f); fwrite(nm, 1, (size_t)h[0], dump_f); fwrite(x + (size_t)(T - 1) * m->n_embd, 4, (size_t)m->n_embd, dump_f); fflush(dump_f);
}

int ink2_eval(ink2 *m, const int *ids, int T, int pos, int rows, float *logits) {
    if (T < 1 || T > m->batch || pos + T > m->n_ctx) return -1;
    const int E = m->n_embd; double t0 = now(); m->sused = 0; m->evals++;
    float *cur = sgetf(m, (size_t)T * E);
    const size_t erb = q4_row_bytes(m->embd_t, (uint64_t)E);
    for (int t = 0; t < T; t++) { float *x = cur + (size_t)t * E; if (ids[t] >= MEDIA_ID) { memcpy(x, media_row(ids[t] - MEDIA_ID), 4 * (size_t)E); continue; } q4_dequant_row(m->embd_t, m->embd + (size_t)ids[t] * erb, x, (uint64_t)E); rmsnorm(x, m->tok_norm, x, E, m->eps); }
    state blk[16]; int nb = 0, vis = 0;
    const int ls = m->looped ? m->lstart : m->n_layer, le = m->looped ? m->lend : m->n_layer;
    for (int il = 0; il < ls; il++) { draft_tap(m, vis++, cur, T); cur = visit(m, il, il, cur, blk, &nb, NULL, pos, T); dump(m, il, cur, T); }
    if (m->looped) {
        float *prelude = cur; const int nb0 = nb; const int np = m->passes;
        for (int p = 0; p < np; p++) {
            state bank[16]; int nbank = 0; float *bout = NULL;
            if (p) { for (int i = nb0 + 1; i < nb; i++) bank[nbank++] = blk[i]; bout = cur; cur = prelude; nb = nb0; }
            for (int ip = ls; ip < le; ip++) {
                const int slot = p ? m->n_layer + (p - 1) * (le - ls) + ip - ls : ip;
                float *msg[NCTL], **mp = NULL;
                if (p) { for (int c = 0; c < NCTL; c++) msg[c] = sgetf(m, (size_t)T * E); mix(m, bank, nbank, bout, m->L[ip].msgq, NCTL, msg, T); mp = msg; }
                draft_tap(m, vis++, cur, T); cur = visit(m, slot, ip, cur, blk, &nb, mp, pos, T); dump(m, slot, cur, T);
            }
        }
        for (int il = le; il < m->n_layer; il++) { draft_tap(m, vis++, cur, T); cur = visit(m, il, il, cur, blk, &nb, NULL, pos, T); dump(m, il, cur, T); }
    }
    if ((rows > 0 && logits) || m->dr) {
        double t1 = now(); if (rows > T) rows = T;
        float *x = sgetf(m, (size_t)T * E); mix(m, blk, nb, cur, m->out_res, 1, &x, T);
        for (int t = 0; t < T; t++) rmsnorm(x + (size_t)t * E, m->out_norm, x + (size_t)t * E, E, m->eps);
        draft_tap(m, m->n_slot, x, T); if (rows < 1 || !logits) goto done;
        x += (size_t)(T - rows) * E;
        act a = quantize(m, x, NULL, rows, E); task k = mk(m, &m->head, &a, logits);
        k.n_out = m->n_vocab; k.y_ldc = (size_t)m->n_vocab; for (int t = 0; t < rows; t++) k.ys[t] = logits + (size_t)t * m->n_vocab;
        run_tasks(m, &k, 1);
        if (m->cap > 0) {
            const size_t tot = (size_t)rows * m->n_vocab; const float32x4_t c = vdupq_n_f32(m->cap), ic = vdupq_n_f32(1.0f / m->cap);
            size_t i = 0;
            for (; i + 4 <= tot; i += 4) vst1q_f32(logits + i, vmulq_f32(vtanh_(vmulq_f32(vld1q_f32(logits + i), ic)), c));
            for (; i < tot; i++) logits[i] = m->cap * tanhf(logits[i] / m->cap);
        }
        m->t[P_HEAD] += now() - t1;
    }
done:
    m->t[P_TOTAL] += now() - t0;
    return 0;
}

/* ---- loading ---- */
static mat expm(ink2 *m, int il, const char *n, size_t *bytes, uint64_t *off) {
    gguf_tensor *t = ten(m, il, n, 1); mat w = { t->type, t->data, (int)t->dims[0], (int)t->dims[1], q4_row_bytes(t->type, t->dims[0]), NULL, NULL, 0, 0, -1 };
    if (!q4_hl_mt_for(t->type)) { fprintf(stderr, "ink2: unsupported expert type %u\n", t->type); exit(1); }
    *bytes = w.rb * (size_t)w.n_out; *off = (uint64_t)((const uint8_t *)t->data - (const uint8_t *)m->g.maps[0]); return w;
}
#include "ink2_draft.h"
int ink2_is_model(const char *path) { char a[64]; return !gguf_peek_arch(path, a, sizeof a) && !strncmp(a, "inkling2", 8); }
static long mem_avail_mb(void) { FILE *f = fopen("/proc/meminfo", "r"); char l[128]; long k = 0; while (f && fgets(l, sizeof l, f)) if (sscanf(l, "MemAvailable: %ld", &k) == 1) break; if (f) fclose(f); return k / 1024; }

ink2 *ink2_load(const char *path, int n_ctx, int threads, int batch) {
    ink2 *m = calloc(1, sizeof *m); double t0 = now();
    if (gguf_open(&m->g, path)) { free(m); return NULL; }
    gguf_file *g = &m->g; const char *A = gguf_str(g, "general.architecture", ""); char k[128];
#define KEY(n) (snprintf(k, sizeof k, "%s.%s", A, n), k)
    m->n_layer = (int)gguf_u64(g, KEY("block_count"), 0); m->n_embd = (int)gguf_u64(g, KEY("embedding_length"), 0);
    m->hd = (int)gguf_u64(g, KEY("attention.key_length"), 128); m->n_exp = (int)gguf_u64(g, KEY("expert_count"), 0); m->n_used = (int)gguf_u64(g, KEY("expert_used_count"), 0);
    m->n_vpad = (int)gguf_u64(g, KEY("vocab_size"), 0); m->n_vocab = (int)gguf_u64(g, KEY("vocab_size_unpadded"), 0); m->n_rel = (int)gguf_u64(g, KEY("attention.relative_length"), 16);
    m->block = (int)gguf_u64(g, KEY("attn_res.block_size"), 6); m->eps = gguf_f32(g, KEY("attention.layer_norm_rms_epsilon"), 1e-6f);
    m->qk_clip = gguf_f32(g, KEY("attention.qk_clip"), 0); m->rel_clip = gguf_f32(g, KEY("attention.relative_clip"), 0); m->wscale = gguf_f32(g, KEY("expert_weights_scale"), 1);
    m->beta = gguf_f32(g, KEY("activation.situ_beta"), 4); m->lbeta = gguf_f32(g, KEY("activation.situ_linear_beta"), 25); m->cap = gguf_f32(g, KEY("final_logit_softcapping"), 0);
    m->la = gguf_f32(g, KEY("attention.log_scale_alpha"), 0); m->lfloor = (float)gguf_u64(g, KEY("attention.log_scale_floor"), 8192);
    const int swa = (int)gguf_u64(g, KEY("attention.sliding_window"), 1024), ext = (int)gguf_u64(g, KEY("attention.relative_extent"), 1024);
    m->looped = !strcmp(A, "inkling2_loop");
    if (m->looped) { m->lstart = (int)gguf_u64(g, KEY("loop.start"), 0); m->lend = (int)gguf_u64(g, KEY("loop.end"), 0); m->lcount = (int)gguf_u64(g, KEY("loop.count"), 1); }
    m->passes = envi("INK2_PASSES", m->lcount); if (m->passes < 1 || m->passes > m->lcount) m->passes = m->lcount; m->n_slot = m->n_layer + (m->looped ? (m->lcount - 1) * (m->lend - m->lstart) : 0);
    m->eos = (int)gguf_u64(g, "tokenizer.ggml.eos_token_id", 200006);
    if (m->n_layer <= 0 || m->n_layer > MAXL || m->n_embd <= 0 || m->block <= 0 ||
        (m->n_layer + m->block - 1) / m->block >= 16 || m->n_slot <= 0 || m->n_slot > MAXSLOT ||
        m->n_exp <= 0 || m->n_exp > 256 || m->n_used <= 0 || m->n_used > m->n_exp ||
        m->hd <= 0 || m->hd > 256 ||
        (m->looped && (m->lstart < 0 || m->lend <= m->lstart || m->lend > m->n_layer || m->lcount < 1))) {
        fprintf(stderr, "ink2: unsupported size\n"); return NULL;
    }
    if (tok_load(&m->tok, g)) return NULL;
    m->nth = threads; m->n_ctx = n_ctx; m->batch = batch > n_ctx ? n_ctx : batch; m->pool = pool_create(threads);
    m->fd_g = open(path, O_RDONLY | O_CLOEXEC);
    { const char *e = getenv("INK2_SKIP"); m->skip = e && *e ? (float)atof(e) : 0.0f; }
    exact_mode = envi("INK2_EXACT", 0); m->pk = envi("FOLD8_PACK8", 1) && !exact_mode ? 2 : 0; m->pk_i8_off = 1;
    const int q8 = envi("INK2_Q8", 1), rq8 = envi("INK2_ROUTER_Q8", 0);
    for (int il = 0; il < m->n_layer; il++) {
        layer *L = &m->L[il];
        L->norm = vecf(m, il, "attn_norm.weight", 0); L->swa = L->norm != NULL; L->extent = L->swa ? swa : ext;
        L->q = matf(m, il, "attn_q.weight", 0); L->k = matf(m, il, "attn_k.weight", 0); L->v = matf(m, il, "attn_v.weight", 0); L->out = matf(m, il, "attn_output.weight", 0); L->gate = matf(m, il, "attn_gate.weight", 0);
        L->rel = matf(m, il, "attn_rel.weight", q8); L->sink = matf(m, il, "attn_sink_proj.weight", q8); L->router = matf(m, il, "ffn_gate_inp.weight", rq8);
        m->n_head = L->sink.n_out; m->n_kv = L->k.n_out / m->hd;
        L->q_clip = vecf(m, il, "attn_q_clip.weight", 1); L->rel_clip = vecf(m, il, "attn_rel_clip.weight", 1); L->rel_bias = vecf(m, il, "attn_rel_bias.weight", 1);
        L->kconv = vecf(m, il, "attn_k_conv.weight", 1); L->vconv = vecf(m, il, "attn_v_conv.weight", 1); L->pconv = vecf(m, il, "attn_post_conv.weight", 1); L->fconv = vecf(m, il, "ffn_post_conv.weight", 1);
        if (!L->swa) { L->qn = vecf(m, il, "attn_q_inp_norm.weight", 1); L->kn = vecf(m, il, "attn_k_inp_norm.weight", 1); L->vn = vecf(m, il, "attn_v_inp_norm.weight", 1); L->kdyn = matf(m, il, "attn_k_conv_proj.weight", q8); L->vdyn = matf(m, il, "attn_v_conv_proj.weight", q8); }
        L->attn_res = vecf(m, il, "attn_res_query.weight", il > 0); L->ffn_res = vecf(m, il, "ffn_res_query.weight", 1); L->ffn_norm = vecf(m, il, "ffn_norm.weight", 1); L->probs_b = vecf(m, il, "exp_probs_b.bias", 0);
        L->gu = expm(m, il, "ffn_gate_up_exps.weight", &L->gu_bytes, &L->gu_off); L->down = expm(m, il, "ffn_down_exps.weight", &L->down_bytes, &L->down_off); m->n_ff = L->down.n_in;
        const int xm = m->pk ? envi("INK2_XPACK", 1) : 0;   /* 1: only layouts of the same size (others cost cache hits), 2: all */
        if (xm) { L->xgu_b = xp_bytes(L->gu.type, L->gu.n_in); L->xdown_b = xp_bytes(L->down.type, L->down.n_in); if (xm < 2 && L->xgu_b > L->gu.rb * 8) L->xgu_b = 0; if (xm < 2 && L->xdown_b > L->down.rb * 8) L->xdown_b = 0; if (L->xgu_b) L->xgu = xp_for(L->gu.type); if (L->xdown_b) L->xdown = xp_for(L->down.type); }
        if (m->looped && il >= m->lstart && il < m->lend) {
            static const char *cn[NCTL] = { "q", "k", "v", "ffn" };
            L->msgq = vecf(m, il, "loop_msg_query.weight", 1);
            for (int c = 0; c < NCTL; c++) { char b[64]; snprintf(b, sizeof b, "loop_%s_ctrl_down.weight", cn[c]); L->cd[c] = matf(m, il, b, q8); snprintf(b, sizeof b, "loop_%s_ctrl_gain.weight", cn[c]); L->cg[c] = matf(m, il, b, q8); snprintf(b, sizeof b, "loop_%s_ctrl_forget.weight", cn[c]); L->cf[c] = matf(m, il, b, q8); }
        }
    }
    m->head = matf(m, -1, "output.weight", 0); gguf_tensor *te = ten(m, -1, "token_embd.weight", 1); m->embd = te->data; m->embd_t = te->type;
    m->tok_norm = vecf(m, -1, "token_embd_norm.weight", 1); m->out_norm = vecf(m, -1, "output_norm.weight", 1); m->out_res = vecf(m, -1, "output_res_query.weight", 1);
    m->ring = swa + m->batch + INK2_ROLLBACK; if (m->ring > n_ctx) m->ring = n_ctx;
    size_t kvb = 0;
    for (int s = 0; s < m->n_slot; s++) {
        const layer *L = &m->L[s < m->n_layer ? s : m->lstart + (s - m->n_layer) % (m->lend - m->lstart)]; size_t kv = (size_t)m->n_kv * m->hd, r = (size_t)(L->swa ? m->ring : n_ctx);
        m->S[s] = (slot_t){ calloc(HIST * kv, 4), calloc(HIST * kv, 4), calloc((size_t)HIST * m->n_embd, 4), calloc((size_t)HIST * m->n_embd, 4), malloc(r * kv * 2), malloc(r * kv * 2) }; kvb += r * kv * 4;
    }
    m->lastsel = calloc((size_t)m->n_layer * m->n_exp, 1);
    const size_t B = (size_t)m->batch, E = (size_t)m->n_embd;
    m->scap = ((size_t)(m->n_slot * 2 + 40 + m->n_slot * 6) * E * 4 + (size_t)m->n_used * ((size_t)m->n_ff * 20 + E * 6) + 400000) * B + (96u << 20);
    m->sbuf = mmap(NULL, m->scap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m->sbuf == MAP_FAILED) { m->sbuf = NULL; fprintf(stderr, "ink2: out of memory allocating scratch buffer\n"); return NULL; }
    long av = mem_avail_mb(), cap = av - 2300; cap = cap < 1024 ? 1024 : cap > 3600 ? 3600 : cap;   /* more got Termux killed */
    int ec = envi("FOLD8_EXPERT_CACHE_MB", (int)cap);
    if (ec <= 0 || (uint64_t)ec > (SIZE_MAX >> 20)) {
        fprintf(stderr, "ink2: invalid FOLD8_EXPERT_CACHE_MB=%d\n", ec);
        return NULL;
    }
    m->ec = expert_cache_create((size_t)ec << 20);
    m->io = pfq_open(path, envi("INK2_IO_THREADS", 8));
    if (!m->ec || !m->io) return NULL;
    fprintf(stderr, "loaded %s: %s %d layers (%d visits, %d passes), embd %d, %d heads / %d KV, %d experts top-%d | %d threads, ctx %d, batch %d\n"
            "  dense %.2f GB pinned, KV up to %.0f MB, expert cache %d MB (%ld MB was available), %.1f s\n",
            path, A, m->n_layer, m->n_slot, m->lcount, m->n_embd, m->n_head, m->n_kv, m->n_exp, m->n_used, threads, n_ctx, m->batch, pinned * 1e-9, kvb * 1e-6, ec, av, now() - t0);
    return m;
}
void ink2_free(ink2 *m) { if (!m) return; pfq_close(m->io); expert_cache_free(m->ec); pool_destroy(m->pool); free(m); }
void ink2_set_passes(ink2 *m, int p) { m->passes = p < 1 || p > m->lcount ? m->lcount : p; }
int ink2_n_vocab(const ink2 *m) { return m->n_vocab; }
int ink2_n_embd(const ink2 *m) { return m->n_embd; }
int ink2_n_ctx(const ink2 *m) { return m->n_ctx; }
int ink2_batch(const ink2 *m) { return m->batch; }
static const layer *slot_layer(const ink2 *m, int i) { return &m->L[i < m->n_layer ? i : m->lstart + (i - m->n_layer) % (m->lend - m->lstart)]; }
size_t ink2_state(ink2 *m, int dir, int pos, void *buf) {                  /* convolution inputs and the window of the sliding layers */
    st_io o = { dir, buf, 0 }; const size_t kv = (size_t)m->n_kv * m->hd, r = 2 * (size_t)m->hd;
    for (int i = 0; i < m->n_slot; i++) {
        const layer *L = slot_layer(m, i); slot_t *S = &m->S[i];
        st_copy(&o, S->hk, 4 * HIST * kv); st_copy(&o, S->hv, 4 * HIST * kv); st_copy(&o, S->hp, 4 * (size_t)HIST * m->n_embd); st_copy(&o, S->hf, 4 * (size_t)HIST * m->n_embd);
        if (L->swa) for (int h = 0; h < m->n_kv; h++) for (int p = pos > L->extent ? pos - L->extent : 0; p < pos; p++) {
            const size_t at = ((size_t)h * m->ring + (size_t)(p % m->ring)) * m->hd; st_copy(&o, S->K + at, r); st_copy(&o, S->V + at, r);
        }
    }
    struct ink2_draft *d = m->dr; if (d) { st_copy(&o, d->frnn, 4 * (size_t)HIST * m->n_embd); st_copy(&o, d->frnn_pos, sizeof d->frnn_pos); if (dir == ST_LOAD) d->inj = pos; }
    return o.n;
}
size_t ink2_rows(ink2 *m, int dir, int from, int to, void *buf) {
    st_io o = { dir, buf, 0 }; const size_t b = 2 * (size_t)(to - from) * m->hd; struct ink2_draft *d = m->dr;
    for (int i = 0; i < m->n_slot; i++) if (!slot_layer(m, i)->swa) for (int h = 0; h < m->n_kv; h++) { const size_t at = ((size_t)h * m->n_ctx + (size_t)from) * m->hd; st_copy(&o, m->S[i].K + at, b); st_copy(&o, m->S[i].V + at, b); }
    for (int i = 0; d && i < d->nl; i++) for (int h = 0; h < m->n_kv; h++) { const size_t at = ((size_t)h * m->n_ctx + (size_t)from) * m->hd; st_copy(&o, d->L[i].K + at, b); st_copy(&o, d->L[i].V + at, b); }
    return o.n;
}
size_t ink2_kv_bytes(const ink2 *m) {
    size_t b = 0; for (int i = 0; i < m->n_slot; i++) { const layer *L = slot_layer(m, i); b += 4 * (size_t)m->n_kv * m->hd * (size_t)(L->swa ? m->ring : m->n_ctx); }
    return b;
}
size_t ink2_cache_shrink(ink2 *m, size_t release_bytes) {
    if (!m || !m->ec) return 0;
    expert_cache_stats st;
    expert_cache_stats_get(m->ec, &st);
    const size_t floor_b = 256ULL << 20;
    size_t target = st.budget;
    if (release_bytes && target > floor_b)
        target = target - floor_b > release_bytes ? target - release_bytes : floor_b;
    size_t freed = expert_cache_shrink(m->ec, target);
    if (freed) fprintf(stderr, "ink2: memory pressure, shrank expert cache to %.0f MB (released %.0f MB)\n",
                       (double)target / 1048576.0, (double)freed / 1048576.0);
    return freed;
}
int ink2_eos(const ink2 *m) { return m->eos; }
const tokenizer *ink2_tokenizer(const ink2 *m) { return &m->tok; }
/* print and reset the counters */
struct pool *ink2_pool(ink2 *m) { return m ? m->pool : NULL; }
void ink2_stats(ink2 *m, int tokens) {
    if (envi("INK2_PROF", 0) && tokens > 0) {
        fprintf(stderr, "ms per token:"); for (int i = 0; i < P_N; i++) fprintf(stderr, " %s %.2f%s", pname[i], 1e3 * m->t[i] / tokens, i + 1 < P_N ? "," : "\n");
        fprintf(stderr, "experts: %.1f%% from memory, %.1f MB read per token; %.1f%% of a layer's experts repeat from its previous visit, %.1f%% skipped\n",
                m->uses ? 100.0 * (1.0 - (double)m->miss / (double)m->uses) : 0, m->miss_b * 1e-6 / tokens, m->overlap_n ? 100.0 * (double)m->overlap / (double)m->overlap_n : 0, 100.0 * (double)m->skipped / (double)(m->uses + m->skipped + 1));
    }
    if (envi("INK2_PROF", 0) && tokens > 0 && m->dr) fprintf(stderr, "draft ms per token: context %.2f, block %.2f, head %.2f\n", 1e3 * m->dr->t_inj / tokens, 1e3 * m->dr->t_blk / tokens, 1e3 * m->dr->t_head / tokens);
    if (m->dr) m->dr->t_inj = m->dr->t_blk = m->dr->t_head = 0;
    memset(m->t, 0, sizeof m->t); m->uses = m->miss = m->miss_b = m->evals = m->overlap = m->overlap_n = m->skipped = 0;
}
