/* Gemma 4 forward pass, written from the published model definition
 * (llama.cpp src/models/gemma4.cpp and gemma4-assistant.cpp).
 * Sliding layers keep their KV in a ring of window + batch + GEMMA_BACK positions. */
#define _GNU_SOURCE
#include "gemma.h"
#include "state.h"
#include "media.h"
#include "rt.h"
#include <pthread.h>
enum { MAXL = 64, NBUF = 3 };
/* Models larger than the free memory: the MLP weights of some layers stay on flash and are read
 * ahead in layer order, round and round, into NBUF buffers (12B: about 100 MB per layer). */
typedef struct {
    int n, fd, order[MAXL]; struct { off_t off; size_t len, head; } part[MAXL][3]; size_t cap; uint8_t *buf[NBUF]; size_t at[NBUF][3];
    long want, done, freed; int stop, nth; pthread_t th[4]; pthread_mutex_t mu; pthread_cond_t cv; double wait; int chunk, nchunk, left;
} stream;
typedef struct {
    int swa, D, H, KV, src, cap;                             /* src: layer whose KV is read */
    const float *an, *qn, *kn, *pan, *fn, *pfn, *ppn; float scale;
    mat q, k, v, o, g, u, d, ig, pj; int has_v;
    float16_t *K, *V;                                        /* [KV][cap][D] */
} layer;
enum { P_INPUT, P_PROJ, P_ATTN, P_OUT, P_MLP, P_DOWN, P_PLE, P_VEC, P_HEAD, P_TOTAL, P_N };
static const char *pname[P_N] = { "inputs", "qkv", "attention", "attn out", "mlp up", "mlp down", "per-layer in", "norms etc", "head", "total" };
struct gemma {
    union { struct { RT_FIELDS; }; rt rt_; };
    tokenizer tok;
    int E, nl, nown, win, P, n_ctx, batch, V; float eps, cap;
    layer L[MAXL]; const float *onorm, *plnorm; mat plproj, head;
    gpu_tensor *ghead;
    const uint8_t *embd, *ple; uint32_t embd_t, ple_t;
    float *frq[2]; int rD[2];                                /* rotation per position: full, sliding */
    float *hs, *hk; int hrows;                               /* output states of the last evaluation; the draft's start */
    struct { int on, E, nl; gguf_file g; layer L[8]; mat pre, post, head; const float *onorm; } a;
    double t[P_N]; stream S; int thought, sl[MAXL];                   /* sl: place of a layer in the stream, -1 when it is in memory */
};

/* ---- weights from flash ---- */
enum { CH = 4 << 20 };
/* the job list of one layer: its three matrices in chunks of CH bytes */
static int st_chunk(const stream *S, int l, int c, int *part, size_t *o) { for (int p = 0; p < 3; p++) { const int n = (int)((S->part[l][p].len + CH - 1) / CH); if (c < n) { *part = p; *o = (size_t)c * CH; return 1; } c -= n; } return 0; }
static void *st_reader(void *a) {
    stream *S = a; pthread_mutex_lock(&S->mu);
    for (;;) {
        while (!S->stop && (S->chunk >= S->nchunk) && !(S->left == 0 && S->done - S->freed < NBUF)) pthread_cond_wait(&S->cv, &S->mu);
        if (S->stop) break;
        if (S->chunk >= S->nchunk) {                         /* start the next layer */
            const int l = S->order[S->done % S->n], b = (int)(S->done % NBUF); int p; size_t o; S->chunk = S->nchunk = 0; while (st_chunk(S, l, S->nchunk, &p, &o)) S->nchunk++; S->left = S->nchunk;
            size_t at = 0; for (p = 0; p < 3; p++) { S->at[b][p] = at; at += (S->part[l][p].len + 4095) & ~(size_t)4095; }
            pthread_cond_broadcast(&S->cv);
        }
        const int l = S->order[S->done % S->n], b = (int)(S->done % NBUF), c = S->chunk++; int p = 0; size_t o = 0; st_chunk(S, l, c, &p, &o); pthread_mutex_unlock(&S->mu);
        const size_t n = S->part[l][p].len - o < CH ? S->part[l][p].len - o : CH; size_t d = 0;
        while (d < n) { const ssize_t k = pread(S->fd, S->buf[b] + S->at[b][p] + o + d, (n - d + 4095) & ~(size_t)4095, S->part[l][p].off + (off_t)(o + d)); if (k <= 0) { fprintf(stderr, "read error\n"); abort(); } d += (size_t)k; }
        pthread_mutex_lock(&S->mu); if (--S->left == 0) { S->done++; pthread_cond_broadcast(&S->cv); }
    }
    pthread_mutex_unlock(&S->mu); return NULL;
}
/* wait for the next streamed layer; returns its buffer */
static int st_get(stream *S, int slot) {
    const double t0 = now(); pthread_mutex_lock(&S->mu);
    while (S->want % S->n != slot) { while (S->done <= S->want) pthread_cond_wait(&S->cv, &S->mu); S->want++; S->freed++; pthread_cond_broadcast(&S->cv); }      /* a pass that stopped early */
    while (S->done <= S->want) pthread_cond_wait(&S->cv, &S->mu);
    const int b = (int)(S->want % NBUF); pthread_mutex_unlock(&S->mu); S->wait += now() - t0; return b;
}
static void st_put(stream *S) { pthread_mutex_lock(&S->mu); S->want++; S->freed++; pthread_cond_broadcast(&S->cv); pthread_mutex_unlock(&S->mu); }

/* ---- attention ---- */
typedef struct { const layer *S; const float *q; float *o; const int *pos, *hi; int D, H, T, win, nch, ng, G; float16_t *qh; float *s, *mx, *part, *sum; int smax, phase; atomic_int next; } ajob;
static inline int ringrun(int p, int cap, int left) { int r = cap - p; return r < left ? r : left; }
/* scores of nq queries against positions p0..p0+n-1 of one KV head; returns the maxima */
__attribute__((target("fp16fml"))) static inline __attribute__((always_inline)) void score_n(int nq, const float16_t *q, const float16_t *K, int D, int n, float **s, float32x4_t *mx) {
    for (int c = 0; c < n; c++, K += D) {
        float32x4_t a[4][4]; for (int h = 0; h < nq; h++) for (int j = 0; j < 4; j++) a[h][j] = vdupq_n_f32(0);
        for (int i = 0; i < D; i += 16) {
            const float16x8_t k0 = vld1q_f16(K + i), k1 = vld1q_f16(K + i + 8);
            for (int h = 0; h < nq; h++) {
                const float16x8_t q0 = vld1q_f16(q + h * D + i), q1 = vld1q_f16(q + h * D + i + 8);
                a[h][0] = vfmlalq_low_f16(a[h][0], k0, q0); a[h][1] = vfmlalq_high_f16(a[h][1], k0, q0); a[h][2] = vfmlalq_low_f16(a[h][2], k1, q1); a[h][3] = vfmlalq_high_f16(a[h][3], k1, q1);
            }
        }
        for (int h = 0; h < nq; h++) { const float z = vaddvq_f32(vaddq_f32(vaddq_f32(a[h][0], a[h][1]), vaddq_f32(a[h][2], a[h][3]))); s[h][c] = z; mx[h] = vmaxq_f32(mx[h], vdupq_n_f32(z)); }
    }
}
__attribute__((target("fp16fml"))) static void score(int nq, const float16_t *q, const layer *S, int kh, int p0, int n, float *const *s, float *mx) {
    float32x4_t m[4]; float *w[4]; for (int h = 0; h < nq; h++) { m[h] = vdupq_n_f32(mx[h]); w[h] = s[h]; }
    for (int i = 0; i < n;) {
        const int p = (p0 + i) % S->cap, r = ringrun(p, S->cap, n - i); const float16_t *K = S->K + ((size_t)kh * S->cap + (size_t)p) * S->D;
        if (nq == 4) score_n(4, q, K, S->D, r, w, m); else for (int h = 0; h < nq; h++) score_n(1, q + h * S->D, K, S->D, r, w + h, m + h);
        for (int h = 0; h < nq; h++) w[h] += r;
        i += r;
    }
    for (int h = 0; h < nq; h++) mx[h] = vgetq_lane_f32(m[h], 0);
}
/* s := exp(s - mx); returns the sum */
static float expsum(float *s, int n, float mx) {
    float32x4_t sum = vdupq_n_f32(0), m = vdupq_n_f32(mx); int i = 0;
    for (; i + 4 <= n; i += 4) { const float32x4_t e = vexp(vsubq_f32(vld1q_f32(s + i), m)); vst1q_f32(s + i, e); sum = vaddq_f32(sum, e); }
    float r = vaddvq_f32(sum); for (; i < n; i++) { s[i] = expf(s[i] - mx); r += s[i]; }
    return r;
}
static inline __attribute__((always_inline)) void mix_n(int nq, const float16_t *V, int D, int n, float *const *s, float *o) {
    for (int c = 0; c < n; c++, V += D) {
        float w[4]; for (int h = 0; h < nq; h++) w[h] = s[h][c];
        float any = 0; for (int h = 0; h < nq; h++) any = w[h] > any ? w[h] : any;
        if (any < 1e-9f) continue;
        for (int i = 0; i < D; i += 8) {
            const float16x8_t x = vld1q_f16(V + i); const float32x4_t x0 = vcvt_f32_f16(vget_low_f16(x)), x1 = vcvt_high_f32_f16(x);
            for (int h = 0; h < nq; h++) { float *y = o + h * D + i; vst1q_f32(y, vfmaq_n_f32(vld1q_f32(y), x0, w[h])); vst1q_f32(y + 4, vfmaq_n_f32(vld1q_f32(y + 4), x1, w[h])); }
        }
    }
}
static void mix(int nq, const layer *S, int kh, int p0, int n, float *const *s, float *o) {
    float *w[4]; for (int h = 0; h < nq; h++) w[h] = s[h];
    for (int i = 0; i < n;) {
        const int p = (p0 + i) % S->cap, r = ringrun(p, S->cap, n - i); const float16_t *V = S->V + ((size_t)kh * S->cap + (size_t)p) * S->D;
        if (nq == 4) mix_n(4, V, S->D, r, w, o); else for (int h = 0; h < nq; h++) mix_n(1, V, S->D, r, w + h, o + h * S->D);
        for (int h = 0; h < nq; h++) w[h] += r;
        i += r;
    }
}
static inline int first_pos(const ajob *J, int t) { const int p = J->pos[t] - J->win + 1; return J->win && p > 0 ? p : 0; }
/* group g = up to four queries of one token that share a KV head */
static inline int grp(const ajob *J, int g, int *t, int *h0, int *kh) { *t = g / J->ng; const int per = J->H / J->S->KV, k = (per + 3) / 4, r = g % J->ng; *kh = r / k; *h0 = *kh * per + 4 * (r % k); const int left = per - 4 * (r % k); return left < 4 ? left : 4; }
static void attn_whole(void *a, int tid, int nt, int n) {
    (void)tid; (void)nt; (void)n; ajob *J = a; const int D = J->D;
    float sbuf[4096]; const size_t need = 4 * (size_t)J->smax;
    float *buf = need <= 4096 ? sbuf : malloc(sizeof(float) * need); int g;
    while ((g = atomic_fetch_add_explicit(&J->next, 1, memory_order_relaxed)) < J->ng * J->T) {
        int t, h0, kh; const int nq = grp(J, g, &t, &h0, &kh), lo = first_pos(J, t), cnt = (J->hi ? J->hi[t] : J->pos[t]) - lo + 1 + J->G; float *s[4], mx[4]; for (int h = 0; h < nq; h++) { s[h] = buf + (size_t)h * J->smax; mx[h] = -1e30f; }
        float *o = J->o + ((size_t)t * J->H + h0) * D; memset(o, 0, sizeof(float) * (size_t)nq * D);
        score(nq, J->qh + ((size_t)t * J->H + h0) * D, J->S, kh, lo, cnt, s, mx);
        for (int h = 0; h < nq; h++) { const float k = 1.0f / expsum(s[h], cnt, mx[h]); for (int c = 0; c < cnt; c++) s[h][c] *= k; }
        mix(nq, J->S, kh, lo, cnt, s, o);
    }
    if (buf != sbuf) free(buf);
}
/* few tokens, long context: split the positions as well */
static void attn_chunk(void *a, int tid, int nt, int n) {
    (void)tid; (void)nt; (void)n; ajob *J = a; const int D = J->D, phase = J->phase; int u;
    while ((u = atomic_fetch_add_explicit(&J->next, 1, memory_order_relaxed)) < J->ng * J->T * J->nch) {
        const int g = u / J->nch, c = u % J->nch; int t, h0, kh; const int nq = grp(J, g, &t, &h0, &kh), lo = first_pos(J, t), cnt = J->pos[t] - lo + 1 + J->G, c0 = (int)((long)cnt * c / J->nch), c1 = (int)((long)cnt * (c + 1) / J->nch);
        float *s[4]; for (int h = 0; h < nq; h++) s[h] = J->s + ((size_t)g * 4 + h) * J->smax + c0;
        if (phase == 1) { float *mx = J->mx + (size_t)u * 4; for (int h = 0; h < nq; h++) mx[h] = -1e30f; score(nq, J->qh + ((size_t)t * J->H + h0) * D, J->S, kh, lo + c0, c1 - c0, s, mx); }
        else { float *o = J->part + (size_t)u * 4 * D; memset(o, 0, sizeof(float) * (size_t)nq * D); for (int h = 0; h < nq; h++) J->sum[(size_t)u * 4 + h] = expsum(s[h], c1 - c0, J->mx[(size_t)g * J->nch * 4 + h]); mix(nq, J->S, kh, lo + c0, c1 - c0, s, o); }
    }
}
/* self: 1 = the token at pos sees its own KV entry, 0 = draft model (earlier positions only)
 * pre_o: optional next NPU matrix (L->o) to pre-stage while GPU FlashAttention-2 executes! */
static void attend(gemma *m, const layer *L, const layer *S, const float *q, float *o, const int *pos, const int *hi, int T, int self, const mat *pre_o) {
    const size_t mark = m->sused; const int D = L->D, H = L->H; ajob J = { .S = S, .q = q, .o = o, .pos = pos, .D = D, .H = H, .T = T, .win = L->swa ? m->win : 0, .G = self ? 0 : -1 };
    J.ng = S->KV * ((H / S->KV + 3) / 4); J.smax = (L->swa ? m->win + (hi ? m->batch : 0) : pos[T - 1] + 1) + 8; if (L->swa) J.hi = hi;
    if (gpu_requested(0) && !exact_mode && (D == 64 || D == 128 || D == 256 || D == 512)) {
        const int gm = gpu_mode();
        static int attn_mint = -1;
        if (attn_mint < 0) attn_mint = envi("FOLD8_GPU_ATTN_MINT", 32);
        if ((gm == GPU_MODE_ALL || gm == GPU_MODE_ATTN || gm == GPU_MODE_PREFILL) && T >= attn_mint) {
            int *lo = (int *)sget(m, sizeof(int) * (size_t)T);
            int *cnt = (int *)sget(m, sizeof(int) * (size_t)T);
            for (int t = 0; t < T; t++) {
                lo[t] = first_pos(&J, t);
                cnt[t] = (J.hi ? J.hi[t] : J.pos[t]) - lo[t] + 1 + J.G;
            }
            if (gpu_attn_prefill_start(q, (const uint16_t *)S->K, (const uint16_t *)S->V,
                                       T, H, S->KV, D, S->cap, lo, cnt, 1.0f)) {
                /* True 3-processor overlap: while Adreno 840 executes FlashAttention-2,
                 * Oryon CPU pre-stages L->o into the Hexagon NPU dma-buf! */
                if (pre_o && m->npu_on && rt_npu_ok(&m->rt_, pre_o->type, pre_o->n_in, pre_o->n_out, T, pre_o->file_off)) {
                    npu_mm_prestage(m->pool, pre_o->type,
                                    (pre_o->raw && pre_o->w) ? -1 : m->fd_g,
                                    (pre_o->raw && pre_o->w) ? -1 : pre_o->file_off,
                                    (pre_o->raw && pre_o->w) ? pre_o->w : NULL,
                                    pre_o->n_in, pre_o->n_out);
                }
                if (gpu_attn_prefill_wait(o, T, H, D)) {
                    m->sused = mark;
                    return;
                }
            }
            if (gpu_strict()) { fprintf(stderr, "gpu-strict: Gemma FlashAttention prefill failed\n"); abort(); }
        }
    }
    J.qh = sget(m, (size_t)T * H * D * 2); for (size_t i = 0; i < (size_t)T * H * D; i += 8) vst1q_f16(J.qh + i, vcombine_f16(vcvt_f16_f32(vld1q_f32(q + i)), vcvt_f16_f32(vld1q_f32(q + i + 4))));
    if (hi || J.ng * T >= 3 * m->nth || pos[T - 1] < 24) { atomic_store(&J.next, 0); pool_run(m->pool, attn_whole, &J, m->nth); m->sused = mark; return; }
    J.nch = (2 * m->nth + J.ng * T - 1) / (J.ng * T); const int nu = J.ng * T * J.nch;
    J.s = sgetf(m, (size_t)J.ng * T * 4 * J.smax); J.mx = sgetf(m, (size_t)nu * 4); J.sum = sgetf(m, (size_t)nu * 4); J.part = sgetf(m, (size_t)nu * 4 * D);
    J.phase = 1; atomic_store(&J.next, 0); pool_run(m->pool, attn_chunk, &J, m->nth);
    for (int g = 0; g < J.ng * T; g++) for (int h = 0; h < 4; h++) { float *x = J.mx + (size_t)g * J.nch * 4 + h; for (int c = 1; c < J.nch; c++) if (x[4 * c] > x[0]) x[0] = x[4 * c]; }
    J.phase = 2; atomic_store(&J.next, 0); pool_run(m->pool, attn_chunk, &J, m->nth);
    for (int g = 0; g < J.ng * T; g++) {
        int t, h0, kh; const int nq = grp(&J, g, &t, &h0, &kh);
        for (int h = 0; h < nq; h++) {
            float s = 0; for (int c = 0; c < J.nch; c++) s += J.sum[((size_t)g * J.nch + c) * 4 + h];
            float *y = o + ((size_t)t * H + h0 + h) * D; memset(y, 0, sizeof(float) * (size_t)D);
            for (int c = 0; c < J.nch; c++) { const float *p = J.part + (((size_t)g * J.nch + c) * 4 + h) * D; for (int i = 0; i < D; i++) y[i] += p[i]; }
            s = 1.0f / s; for (int i = 0; i < D; i++) y[i] *= s;
        }
    }
    m->sused = mark;
}

/* ---- element-wise work, one token per item ---- */
typedef struct { gemma *m; const layer *L, *S; int op, E, F; const int *ids, *pos; float *x, *y, *n, *g, *u, *q, *k, *v, *ple; const float *w1, *w2, *cs; } vjob;
static inline float32x4_t vgelu(float32x4_t x) {              /* tanh form */
    const float32x4_t c = vmulq_f32(vmulq_n_f32(x, 0.79788456080286535588f), vfmaq_n_f32(vdupq_n_f32(1), vmulq_f32(x, x), 0.044715f));
    return vmulq_f32(vmulq_n_f32(x, 0.5f), vaddq_f32(vdupq_n_f32(1), vtanh_(c)));
}
static void gelu_mul(float *g, const float *u, int n) { for (int i = 0; i < n; i += 4) vst1q_f32(g + i, vmulq_f32(vgelu(vld1q_f32(g + i)), vld1q_f32(u + i))); }
static void rotate(float *x, const float *cs, int D) {
    const int h = D / 2; for (int i = 0; i < h; i += 4) { const float32x4_t a = vld1q_f32(x + i), b = vld1q_f32(x + h + i), c = vld1q_f32(cs + i), s = vld1q_f32(cs + h + i); vst1q_f32(x + i, vfmsq_f32(vmulq_f32(a, c), b, s)); vst1q_f32(x + h + i, vfmaq_f32(vmulq_f32(a, s), b, c)); }
}
static void rope_table(const float *f, int pos, float *cs, int D) { const int h = D / 2; for (int i = 0; i < h; i++) { const float a = (float)pos * f[i]; cs[i] = cosf(a); cs[h + i] = sinf(a); } }
enum { V_INPUT, V_PLE, V_NORM, V_QKV, V_ATT, V_GELU, V_FFN, V_PGATE, V_PADD };
static void vec_worker(void *a, int tid, int nt, int n_) {
    vjob *J = a; gemma *m = J->m; const layer *L = J->L; const int E = J->E, F = J->F, P = m->P;
    for (int t = n_ * tid / nt; t < n_ * (tid + 1) / nt; t++) {
        float *x = J->x + (size_t)t * E, *y = J->y ? J->y + (size_t)t * E : NULL, *n = J->n ? J->n + (size_t)t * E : NULL;
        switch (J->op) {
        case V_INPUT: {
            const int id = J->ids[t];
            if (id >= MEDIA_ID) memcpy(x, media_row(id - MEDIA_ID), sizeof(float) * (size_t)E);
            else { q4_dequant_row(m->embd_t, m->embd + (size_t)id * q4_row_bytes(m->embd_t, (uint64_t)E), x, (uint64_t)E); const float s = sqrtf((float)E); for (int i = 0; i < E; i++) x[i] *= s; }
            break; }
        case V_PLE: {
            float *p = J->ple + (size_t)t * P * m->nl, *b = J->u + (size_t)t * P * m->nl; const int id = J->ids[t] >= MEDIA_ID ? 0 : J->ids[t]; const float s = sqrtf((float)P) / sqrtf(2.0f);
            q4_dequant_row(m->ple_t, m->ple + (size_t)id * q4_row_bytes(m->ple_t, (uint64_t)P * m->nl), b, (uint64_t)P * m->nl);
            for (int l = 0; l < m->nl; l++) { float *z = p + l * P; const float *r = b + l * P; rmsnorm(z, m->plnorm, z, P, m->eps * (float)E); for (int i = 0; i < P; i++) z[i] = z[i] * (1.0f / sqrtf(2.0f)) + r[i] * s; }
            break; }
        case V_NORM: rmsnorm(x, J->w1, n, E, m->eps); break;
        case V_QKV: {
            float csbuf[512]; const int D = L->D; const float *cs = J->cs ? J->cs + (size_t)t * D : (rope_table(m->frq[L->swa], J->pos[t], csbuf, D), csbuf);
            for (int h = 0; h < L->H; h++) { float *q = J->q + ((size_t)t * L->H + h) * D; rmsnorm(q, L->qn, q, D, m->eps); rotate(q, cs, D); }
            if (J->k) for (int h = 0; h < L->KV; h++) {
                float *k = J->k + ((size_t)t * L->KV + h) * D, *v = J->v + ((size_t)t * L->KV + h) * D; const size_t c = ((size_t)h * L->cap + (size_t)(J->pos[t] % L->cap)) * D;
                float tmp[512]; rmsnorm(v, NULL, tmp, D, m->eps); for (int i = 0; i < D; i += 4) vst1_f16(L->V + c + i, vcvt_f16_f32(vld1q_f32(tmp + i)));
                rmsnorm(k, L->kn, tmp, D, m->eps); rotate(tmp, cs, D); for (int i = 0; i < D; i += 4) vst1_f16(L->K + c + i, vcvt_f16_f32(vld1q_f32(tmp + i)));
            }
            break; }
        case V_ATT: {
            /* Fused NEON: rmsnorm(y, pan) -> x += y (tracking sum(x^2)) -> n = x * k_fn * fn */
            const float ky = 1.0f / sqrtf(dotf(y, y, E) / (float)E + m->eps);
            const float32x4_t vky = vdupq_n_f32(ky);
            float32x4_t s0 = vdupq_n_f32(0), s1 = s0;
            const float *pan = L->pan, *fn = L->fn;
            int i = 0;
            for (; i + 8 <= E; i += 8) {
                float32x4_t y0 = vmulq_f32(vmulq_f32(vld1q_f32(y + i), vky), vld1q_f32(pan + i));
                float32x4_t y1 = vmulq_f32(vmulq_f32(vld1q_f32(y + i + 4), vky), vld1q_f32(pan + i + 4));
                float32x4_t x0 = vaddq_f32(vld1q_f32(x + i), y0);
                float32x4_t x1 = vaddq_f32(vld1q_f32(x + i + 4), y1);
                vst1q_f32(x + i, x0); vst1q_f32(x + i + 4, x1);
                s0 = vfmaq_f32(s0, x0, x0); s1 = vfmaq_f32(s1, x1, x1);
            }
            float ss = vaddvq_f32(vaddq_f32(s0, s1));
            for (; i < E; i++) { x[i] += y[i] * ky * pan[i]; ss += x[i] * x[i]; }
            const float kx = 1.0f / sqrtf(ss / (float)E + m->eps);
            const float32x4_t vkx = vdupq_n_f32(kx);
            i = 0;
            for (; i + 8 <= E; i += 8) {
                vst1q_f32(n + i,     vmulq_f32(vmulq_f32(vld1q_f32(x + i),     vkx), vld1q_f32(fn + i)));
                vst1q_f32(n + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vkx), vld1q_f32(fn + i + 4)));
            }
            for (; i < E; i++) n[i] = x[i] * kx * fn[i];
            break; }
        case V_GELU: gelu_mul(J->g + (size_t)t * F, J->u + (size_t)t * F, F); break;
        case V_FFN: {
            const float ky = 1.0f / sqrtf(dotf(y, y, E) / (float)E + m->eps);
            const float32x4_t vky = vdupq_n_f32(ky);
            const float *pfn = L->pfn;
            if (!J->ple) {
                const float32x4_t vsc = vdupq_n_f32(L->scale);
                int i = 0;
                for (; i + 8 <= E; i += 8) {
                    float32x4_t x0 = vfmaq_f32(vld1q_f32(x + i),     vmulq_f32(vld1q_f32(y + i),     vky), vld1q_f32(pfn + i));
                    float32x4_t x1 = vfmaq_f32(vld1q_f32(x + i + 4), vmulq_f32(vld1q_f32(y + i + 4), vky), vld1q_f32(pfn + i + 4));
                    vst1q_f32(x + i, vmulq_f32(x0, vsc)); vst1q_f32(x + i + 4, vmulq_f32(x1, vsc));
                }
                for (; i < E; i++) x[i] = (x[i] + y[i] * ky * pfn[i]) * L->scale;
            } else {
                int i = 0;
                for (; i + 8 <= E; i += 8) {
                    vst1q_f32(x + i,     vfmaq_f32(vld1q_f32(x + i),     vmulq_f32(vld1q_f32(y + i),     vky), vld1q_f32(pfn + i)));
                    vst1q_f32(x + i + 4, vfmaq_f32(vld1q_f32(x + i + 4), vmulq_f32(vld1q_f32(y + i + 4), vky), vld1q_f32(pfn + i + 4)));
                }
                for (; i < E; i++) x[i] += y[i] * ky * pfn[i];
            }
            break; }
        case V_PGATE: gelu_mul(J->g + (size_t)t * P, J->ple + (size_t)t * P * m->nl, P); break;
        case V_PADD: {
            const float ky = 1.0f / sqrtf(dotf(y, y, E) / (float)E + m->eps);
            const float32x4_t vky = vdupq_n_f32(ky), vsc = vdupq_n_f32(L->scale);
            const float *ppn = L->ppn;
            int i = 0;
            for (; i + 8 <= E; i += 8) {
                float32x4_t x0 = vfmaq_f32(vld1q_f32(x + i),     vmulq_f32(vld1q_f32(y + i),     vky), vld1q_f32(ppn + i));
                float32x4_t x1 = vfmaq_f32(vld1q_f32(x + i + 4), vmulq_f32(vld1q_f32(y + i + 4), vky), vld1q_f32(ppn + i + 4));
                vst1q_f32(x + i, vmulq_f32(x0, vsc)); vst1q_f32(x + i + 4, vmulq_f32(x1, vsc));
            }
            for (; i < E; i++) x[i] = (x[i] + y[i] * ky * ppn[i]) * L->scale;
            break; }
        }
    }
}
static void vec(gemma *m, vjob *J, int op, int T) {
    J->op = op; double t0 = now();
    const int thr = (op == V_GELU || op == V_QKV || op == V_PLE) ? 2 : 4;
    if (T >= thr) pool_run(m->pool, vec_worker, J, T); else vec_worker(J, 0, 1, T);
    m->t[P_VEC] += now() - t0;
}

typedef struct { float *out; size_t n; float cap, icap; } capjob;
static void cap_worker(void *a, int tid, int nt, int n_) {
    (void)n_; capjob *j = a;
    size_t i0 = (j->n * (size_t)tid / (size_t)nt) & ~(size_t)3;
    size_t i1 = tid + 1 == nt ? j->n : (j->n * (size_t)(tid + 1) / (size_t)nt) & ~(size_t)3;
    const float32x4_t c = vdupq_n_f32(j->cap), ic = vdupq_n_f32(j->icap);
    for (size_t i = i0; i + 4 <= i1; i += 4) vst1q_f32(j->out + i, vmulq_f32(vtanh_(vmulq_f32(vld1q_f32(j->out + i), ic)), c));
    if (tid + 1 == nt) for (size_t i = i1 & ~(size_t)3; i < j->n; i++) j->out[i] = j->cap * tanhf(j->out[i] * j->icap);
}

typedef struct {
    task tg, tu;
    size_t b8g, b8u;
    int E, d256;
    act *ad;
    atomic_int next;
} mlp_fused_job;

static void mlp_fused_worker(void *a, int tid, int nt, int n) {
    (void)tid; (void)nt;
    mlp_fused_job *M = a;
    const int E = M->E;
    float gb[256], ub[256];
    int b;
    while ((b = atomic_fetch_add_explicit(&M->next, 1, memory_order_relaxed)) < n) {
        const int r0 = b * 256;
        for (int r = 0; r < 256; r += 8) {
            const size_t idx = (size_t)((r0 + r) >> 3);
            M->tg.p8i8(M->tg.w + idx * M->b8g, &M->tg.ia, 0, 1, E, gb + r);
            M->tu.p8i8(M->tu.w + idx * M->b8u, &M->tu.ia, 0, 1, E, ub + r);
        }
        gelu_mul(gb, ub, 256);
        if (M->d256)
            p8_quant_i8_256(gb, M->ad->q256 + r0, M->ad->d256 + b, M->ad->b16 + b * 16, M->ad->b32 + b * 8, 256);
        else
            p8_quant_i8_32(gb, M->ad->q32 + r0, M->ad->d32 + b * 8, M->ad->s32 + b * 8, 256);
    }
}

/* one layer; S = layer whose KV is used, own = write this layer's KV, ple [T][nl][P] already at this layer or NULL */
static void run_layer(gemma *m, const layer *L, const layer *S, int E, float *x, const int *pos, const int *hi, int T, int own, float *ple, int self, const float *cs) {
    const size_t mark = m->sused; const int D = L->D, H = L->H, F = L->g.n_out; double t0;
#define STEP(id, ...) do { t0 = now(); __VA_ARGS__; m->t[id] += now() - t0; } while (0)
    float *n = sgetf(m, (size_t)T * E), *y = sgetf(m, (size_t)T * E), *q = sgetf(m, (size_t)T * H * D), *o = sgetf(m, (size_t)T * H * D);
    vjob J = { .m = m, .L = L, .S = S, .E = E, .F = F, .pos = pos, .x = x, .y = y, .n = n, .q = q, .ple = ple, .w1 = L->an, .cs = cs };
    vec(m, &J, V_NORM, T);
    STEP(P_PROJ, { act a = quantize(m, n, NULL, T, E); task tk[3] = { mk(m, &L->q, &a, q) }; int nk = 1;
        if (own) { J.k = J.v = sgetf(m, (size_t)T * L->KV * D); tk[nk++] = mk(m, &L->k, &a, J.k); if (L->has_v) { J.v = sgetf(m, (size_t)T * L->KV * D); tk[nk++] = mk(m, &L->v, &a, J.v); } }
        run_tasks(m, tk, nk); });
    vec(m, &J, V_QKV, T);
    STEP(P_ATTN, attend(m, L, S, q, o, pos, hi, T, self, &L->o));
    STEP(P_OUT, { act a = quantize(m, o, NULL, T, H * D); task tk = mk(m, &L->o, &a, y); run_tasks(m, &tk, 1); });
    vec(m, &J, V_ATT, T);
    if (T == 1 && !exact_mode && (F % 256) == 0 && L->g.p8i8 && L->u.p8i8 && L->d.p8i8 &&
        !L->g.raw && !L->u.raw && !L->d.raw &&
        !rt_npu_ok(&m->rt_, L->g.type, E, F, 1, L->g.file_off) &&
        !rt_gpu_mm_ok(&m->rt_, L->g.type, E, F, 1, L->g.file_off)) {
        /* Fused T=1 decode: compute gate+up, apply gelu_mul, and quantize for down
         * in 256-row L1 stack tiles across all threads (0 J.g/J.u RAM traffic!). */
        act ad = { .T = 1, .x = NULL, .n = F };
        if (L->d.d256) {
            ad.q256 = sget(m, (size_t)F); ad.d256 = sgetf(m, (size_t)(F / 256));
            ad.b16 = sget(m, (size_t)(F / 16) * 4); ad.b32 = sget(m, (size_t)(F / 32) * 4);
        } else {
            ad.q32 = sget(m, (size_t)F); ad.d32 = sgetf(m, (size_t)(F / 32));
            ad.s32 = sget(m, (size_t)(F / 32) * 4);
        }
        STEP(P_MLP, {
            act a = quantize(m, n, NULL, 1, E);
            task tg = mk(m, &L->g, &a, NULL), tu = mk(m, &L->u, &a, NULL);
            mlp_fused_job MJ = { tg, tu, L->g.rb * 8, L->u.rb * 8, E, L->d.d256, &ad, 0 };
            pool_run(m->pool, mlp_fused_worker, &MJ, F / 256);
        });
        STEP(P_DOWN, { task tk = mk(m, &L->d, &ad, y); run_tasks(m, &tk, 1); });
    } else {
        J.g = sgetf(m, (size_t)T * F); J.u = sgetf(m, (size_t)T * F);
        STEP(P_MLP, { act a = quantize(m, n, NULL, T, E); task tk[2] = { mk(m, &L->g, &a, J.g), mk(m, &L->u, &a, J.u) }; run_tasks(m, tk, 2); });
        vec(m, &J, V_GELU, T);
        STEP(P_DOWN, { act a = quantize(m, J.g, NULL, T, F); task tk = mk(m, &L->d, &a, y); run_tasks(m, &tk, 1); });
    }
    vec(m, &J, V_FFN, T);
    if (ple) {
        if (!J.g) J.g = sgetf(m, (size_t)T * m->P);
        STEP(P_PLE, { act a = quantize(m, x, NULL, T, E); task tk = mk(m, &L->ig, &a, J.g); run_tasks(m, &tk, 1); });
        vec(m, &J, V_PGATE, T);
        STEP(P_PLE, { act a = quantize(m, J.g, NULL, T, m->P); task tk = mk(m, &L->pj, &a, y); run_tasks(m, &tk, 1); });
        vec(m, &J, V_PADD, T);
    }
    m->sused = mark;
}
static void dump(const char *nm, int il, const float *x, int T, int E) {
    static FILE *f; static int on = -1; if (on < 0) { const char *s = getenv("GEMMA_DUMP"); on = s && *s; if (on) f = fopen(s, "wb"); }
    if (!on || !f || T < 1) return;
    char b[32]; snprintf(b, sizeof b, "%s-%d", nm, il); int32_t h[2] = { (int32_t)strlen(b), E }; fwrite(h, 4, 2, f); fwrite(b, 1, (size_t)h[0], f); fwrite(x + (size_t)(T - 1) * E, 4, (size_t)E, f); fflush(f);
}
int gemma_eval(gemma *m, const int *ids, int T, int pos, int rows, float *out) {
    if (T < 1 || T > m->batch || pos < 0 || pos + T > m->n_ctx) return -1;
    if (rows > T) rows = T;
    const int E = m->E; double t0 = now(), t1; m->sused = 0;
    float *x = sgetf(m, (size_t)T * E), *ple = NULL; int *ps = sget(m, sizeof(int) * (size_t)T); for (int t = 0; t < T; t++) ps[t] = pos + t;
    /* the models without per-layer inputs were trained to see a picture as a whole: in the sliding layers its tokens look ahead to its end */
    int *hi = NULL;
    if (!m->P) for (int t = 0, w, h; t < T; t++) if (ids[t] >= MEDIA_ID) {
        if (!media_is_picture(ids[t] - MEDIA_ID)) continue;       /* sound is not a picture */
        const int k = media_place(ids[t] - MEDIA_ID, &w, &h);
        if (!hi) { hi = sget(m, sizeof(int) * (size_t)T); for (int i = 0; i < T; i++) hi[i] = pos + i; }
        const int e = t + w * h - 1 - k; hi[t] = pos + (e < T ? e : T - 1);
    }
    vjob J = { .m = m, .E = E, .ids = ids, .x = x };
    vec(m, &J, V_INPUT, T);
    if (m->P) {
        const int W = m->P * m->nl; ple = sgetf(m, (size_t)T * W); const size_t mark = m->sused;
        t1 = now(); act a = quantize(m, x, NULL, T, E); task tk = mk(m, &m->plproj, &a, ple); run_tasks(m, &tk, 1);
        J.ple = ple; J.u = sgetf(m, (size_t)T * W); vec(m, &J, V_PLE, T); m->t[P_INPUT] += now() - t1; m->sused = mark;
    }
    float *cs[2] = { sgetf(m, (size_t)T * m->rD[0]), sgetf(m, (size_t)T * m->rD[1]) };
    for (int s = 0; s < 2; s++) for (int t = 0; t < T; t++) rope_table(m->frq[s], pos + t, cs[s] + (size_t)t * m->rD[s], m->rD[s]);
    for (int l = 0; l < m->nl; l++) {
        if (l == m->nown && rows < T) {                      /* the upper layers write no KV: only tokens with an output are needed */
            if (!rows) break;
            const int s = T - rows; memmove(x, x + (size_t)s * E, sizeof(float) * (size_t)rows * E); if (ple) ple += (size_t)s * m->P * m->nl;
            ps += s; if (hi) hi += s; cs[0] += (size_t)s * m->rD[0]; cs[1] += (size_t)s * m->rD[1]; T = rows;
        }
        layer *L = &m->L[l]; int b = -1;
        if (m->S.n && m->sl[l] >= 0) { b = st_get(&m->S, m->sl[l]); mat *w[3] = { &L->g, &L->u, &L->d }; for (int p = 0; p < 3; p++) w[p]->w = m->S.buf[b] + m->S.at[b][p] + m->S.part[l][p].head; }
        run_layer(m, L, &m->L[L->src], E, x, ps, hi, T, l < m->nown, ple ? ple + l * m->P : NULL, 1, cs[L->swa]); dump("l_out", l, x, T, E);
        if (b >= 0) st_put(&m->S);
    }
    if (rows > 0 && out) {
        t1 = now(); float *h = x + (size_t)(T - rows) * E; m->hrows = rows; if (rows > GEMMA_BACK) m->hrows = 0;
        for (int t = 0; t < rows; t++) { float *v = h + (size_t)t * E; rmsnorm(v, m->onorm, v, E, m->eps); }
        const int k = rows < GEMMA_BACK ? rows : GEMMA_BACK; memcpy(m->hs, h + (size_t)(rows - k) * E, sizeof(float) * (size_t)k * E); memcpy(m->hk, h + (size_t)(rows - 1) * E, sizeof(float) * (size_t)E);
        if (rows == 1 && m->ghead && gpu_tensor_matvec(m->ghead, h, out) == 0) {
            /* done on Adreno GPU */
        } else {
            act a = quantize(m, h, NULL, rows, E); task tk = mk(m, &m->head, &a, out); run_tasks(m, &tk, 1);
        }
        if (m->cap > 0) {
            const size_t tot = (size_t)rows * m->V;
            capjob cj = { out, tot, m->cap, 1.0f / m->cap };
            if (tot >= 131072) pool_run(m->pool, cap_worker, &cj, m->nth);
            else cap_worker(&cj, 0, 1, 1);
        }
        m->t[P_HEAD] += now() - t1;
    }
    m->t[P_TOTAL] += now() - t0; return 0;
}
void gemma_keep(gemma *m, int r) { if (r >= 0 && r < m->hrows) memcpy(m->hk, m->hs + (size_t)r * m->E, sizeof(float) * (size_t)m->E); }
int gemma_can_draft(const gemma *m) { return m->a.on; }
size_t gemma_state(gemma *m, int dir, int pos, void *buf) {                /* the window of the sliding layers, the draft's start */
    st_io o = { dir, buf, 0 }; st_copy(&o, m->hk, sizeof(float) * (size_t)m->E); if (dir == ST_LOAD) m->hrows = 0;
    for (int l = 0; l < m->nown; l++) if (m->L[l].swa) for (int h = 0; h < m->L[l].KV; h++) for (int p = pos > m->win ? pos - m->win : 0; p < pos; p++) {
        const layer *L = &m->L[l]; const size_t at = ((size_t)h * L->cap + (size_t)(p % L->cap)) * L->D;
        st_copy(&o, L->K + at, 2 * (size_t)L->D); st_copy(&o, L->V + at, 2 * (size_t)L->D);
    }
    return o.n;
}
size_t gemma_rows(gemma *m, int dir, int from, int to, void *buf) {
    st_io o = { dir, buf, 0 };
    for (int l = 0; l < m->nown; l++) if (!m->L[l].swa) for (int h = 0; h < m->L[l].KV; h++) {
        const layer *L = &m->L[l]; const size_t at = ((size_t)h * L->cap + (size_t)from) * L->D, n = 2 * (size_t)(to - from) * L->D;
        st_copy(&o, L->K + at, n); st_copy(&o, L->V + at, n);
    }
    return o.n;
}
size_t gemma_kv_bytes(const gemma *m) { size_t b = 0; for (int l = 0; l < m->nown; l++) b += 4 * (size_t)m->L[l].KV * (size_t)m->L[l].cap * (size_t)m->L[l].D; return b; }
int gemma_from_flash(const gemma *m) { return m->S.n; }
int gemma_opens_thought(const gemma *m) { return m->thought; }
/* every guess is made at the same position, from the token, the last state and the target's KV */
int gemma_draft(gemma *m, int id, int pos, int n, float pmin, int *out) {
    if (!m->a.on || pos < 1) return 0;
    const int E = m->E, e = m->a.E; double save[P_N]; memcpy(save, m->t, sizeof save); m->sused = 0; int k = 0; float *h = sgetf(m, E); memcpy(h, m->hk, sizeof(float) * (size_t)E);
    float *xh = sgetf(m, 2 * E), *x = sgetf(m, e), *lg = sgetf(m, m->V);
    for (; k < n; k++) {
        const size_t mark = m->sused; q4_dequant_row(m->embd_t, m->embd + (size_t)id * q4_row_bytes(m->embd_t, (uint64_t)E), xh, (uint64_t)E); const float s = sqrtf((float)E); for (int i = 0; i < E; i++) xh[i] *= s;
        memcpy(xh + E, h, sizeof(float) * (size_t)E); act a = quantize(m, xh, NULL, 1, 2 * E); task tk = mk(m, &m->a.pre, &a, x); run_tasks(m, &tk, 1);
        for (int l = 0; l < m->a.nl; l++) run_layer(m, &m->a.L[l], &m->L[m->a.L[l].src], e, x, &pos, NULL, 1, 0, NULL, 0, NULL);
        rmsnorm(x, m->a.onorm, x, e, m->eps); a = quantize(m, x, NULL, 1, e); task t2[2] = { mk(m, &m->a.head, &a, lg), mk(m, &m->a.post, &a, h) }; run_tasks(m, t2, 2); m->sused = mark;
        int b = 0; for (int i = 1; i < m->V; i++) if (lg[i] > lg[b]) b = i;
        if (pmin > 0) {
            float32x4_t z = vdupq_n_f32(0), mx = vdupq_n_f32(lg[b]);
            int i = 0;
            for (; i + 4 <= m->V; i += 4) z = vaddq_f32(z, vexp(vsubq_f32(vld1q_f32(lg + i), mx)));
            float sum = vaddvq_f32(z);
            for (; i < m->V; i++) sum += expf(lg[i] - lg[b]);
            if (1.0f / sum < pmin) break;
        }
        out[k] = id = b;
    }
    memcpy(m->t, save, sizeof save); return k;
}

/* ---- loading ---- */
int gemma_is_model(const char *path) { char a[64]; return !gguf_peek_arch(path, a, sizeof a) && !strcmp(a, "gemma4"); }
static int arr(gguf_file *g, const char *k, int i, int d) {      /* integer or bool, scalar or per layer */
    gguf_kv *v = gguf_find_kv(g, k); if (!v) return d;
    if (v->type != 9) return (int)gguf_u64(g, k, (uint64_t)d);
    if (i >= (int)v->n) return d;
    return v->etype == 7 ? ((const uint8_t *)v->data)[i] : ((const int32_t *)v->data)[i];
}
/* a matrix that stays on flash: rows as in the file, address filled in when its layer has been read */
static mat lazy(rt *r, int il, const char *n) {
    gguf_tensor *t = rt_ten(r, il, n, 1);
    const int i8 = rt_p8_i8_on();
    const long long foff = (long long)((const uint8_t *)t->data - (const uint8_t *)r->g.maps[0]);
    mat w = { t->type, NULL, (int)t->dims[0], (int)t->dims[1], q4_row_bytes(t->type, t->dims[0]), xp_for(t->type), i8 ? xp_i8_for(t->type) : NULL, 1, 0, foff };
    if (i8 && w.p8i8) r->pk_h32 = 1; else r->pk_h16 = 1;
    return w;
}
static void load_layer(rt *r, gguf_file *g, const char *ar, int il, layer *L, int own, int ple, int flash) {
    char k[96];
#define AK(s) (snprintf(k, sizeof k, "%s." s, ar), k)
    L->swa = arr(g, AK("attention.sliding_window_pattern"), il, 0); L->H = arr(g, AK("attention.head_count"), il, 0); L->KV = arr(g, AK("attention.head_count_kv"), il, 0);
    L->D = (int)gguf_u64(g, L->swa ? AK("attention.key_length_swa") : AK("attention.key_length"), 0);
    L->an = rt_vecf(r, il, "attn_norm.weight", 1); L->qn = rt_vecf(r, il, "attn_q_norm.weight", 1); L->pan = rt_vecf(r, il, "post_attention_norm.weight", 1); L->fn = rt_vecf(r, il, "ffn_norm.weight", 1); L->pfn = rt_vecf(r, il, "post_ffw_norm.weight", 1);
    const float *s = rt_vecf(r, il, "layer_output_scale.weight", 0); L->scale = s ? s[0] : 1;
    L->q = rt_matf(r, il, "attn_q.weight", 0); L->o = rt_matf(r, il, "attn_output.weight", 0); 
    if (flash) { L->g = lazy(r, il, "ffn_gate.weight"); L->u = lazy(r, il, "ffn_up.weight"); L->d = lazy(r, il, "ffn_down.weight"); }
    else { L->g = rt_matf(r, il, "ffn_gate.weight", 0); L->u = rt_matf(r, il, "ffn_up.weight", 0); L->d = rt_matf(r, il, "ffn_down.weight", 0); }
    if (own) { L->kn = rt_vecf(r, il, "attn_k_norm.weight", 1); L->k = rt_matf(r, il, "attn_k.weight", 0); L->has_v = rt_ten(r, il, "attn_v.weight", 0) != NULL; if (L->has_v) L->v = rt_matf(r, il, "attn_v.weight", 0); }
    if (ple) { L->ig = rt_matf(r, il, "inp_gate.weight", 0); L->pj = rt_matf(r, il, "proj.weight", 0); L->ppn = rt_vecf(r, il, "post_norm.weight", 1); }
}
gemma *gemma_load(const char *path, const char *draft, int n_ctx, int threads, int batch) {
    gemma *m = calloc(1, sizeof *m); double t0 = now(); if (gguf_open(&m->g, path)) { free(m); return NULL; }
    gguf_file *g = &m->g;
#define U(k) (int)gguf_u64(g, "gemma4." k, 0)
    m->E = U("embedding_length"); m->nl = U("block_count"); m->nown = m->nl - U("attention.shared_kv_layers"); m->win = U("attention.sliding_window"); m->P = U("embedding_length_per_layer_input");
    m->eps = gguf_f32(g, "gemma4.attention.layer_norm_rms_epsilon", 1e-6f); m->cap = gguf_f32(g, "gemma4.final_logit_softcapping", 0);
    if (m->nl > MAXL || m->nl < 2 || m->nown < 2 || U("expert_count") || m->E % 256) { fprintf(stderr, "gemma: unsupported model dimensions\n"); return NULL; }
    if (tok_load(&m->tok, g)) return NULL;
    { const char *ct = gguf_str(g, "tokenizer.chat_template", ""), *q = strstr(ct, "add_generation_prompt -%}"); m->thought = q && strstr(q, "thought\\n<channel|>") != NULL; }
    m->nth = threads; m->n_ctx = n_ctx; m->batch = batch > n_ctx ? n_ctx : batch; m->pool = pool_create(threads); m->fd_g = open(path, O_RDONLY | O_CLOEXEC); m->pk = 2;
    if (envi("FOLD8_NPU_MM", 1) && envi("FOLD8_GEMMA_NPU", 1) && npu_mm_init_staged() == 0) {
        m->npu_on = 1;
        m->npu_mint = envi("FOLD8_NPU_MM_MINT", 16);
        if (m->batch == 256 && n_ctx >= 512) m->batch = 512;
    }
    if (gpu_requested(0)) {
        if (!gpu_init() && gpu_strict()) { fprintf(stderr, "gpu-strict: Adreno GPU unavailable\n"); return NULL; }
    }
    int FF = 0, HD = 0; double kv = 0;
    /* what fits: free memory less a reserve for Android, buffers and the conversation; the rest is read from flash in every pass */
    {
        static const char *const nm[3] = { "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight" }; double all = 0, avail = 0, lay = 0; char b[96]; FILE *f = fopen("/proc/meminfo", "r"); long kb;
        while (f && fgets(b, sizeof b, f)) if (sscanf(b, "MemAvailable: %ld", &kb) == 1) avail = kb * 1024.0;
        if (f) fclose(f);
        for (uint64_t i = 0; i < g->n_tensors; i++) { const gguf_tensor *t = &g->tensors[i]; if (strncmp(t->name, "per_layer_token", 15)) { double c = 1; for (uint32_t k = 0; k < t->ndim; k++) c *= (double)t->dims[k]; all += c * (double)q4_row_bytes(t->type, 256) / 256; } }
        for (int p = 0; p < 3; p++) { const gguf_tensor *t = ten(m, 0, nm[p], 1); lay += (double)q4_row_bytes(t->type, t->dims[0]) * (double)t->dims[1]; }
        const double keep = envi("GEMMA_RESERVE_MB", 2000) * 1e6 + (draft && *draft ? 0.3e9 : 0) + 4.0 * (m->win + m->batch + GEMMA_BACK) * arr(g, "gemma4.attention.head_count_kv", 0, 8) * U("attention.key_length_swa") * m->nown; int n = all + keep > avail ? (int)ceil((all + keep + NBUF * lay - avail) / lay) : 0; n = envi("GEMMA_FLASH", n);
        if (n > m->nl) { fprintf(stderr, "gemma: not enough free memory (%.1f GB free); close some apps\n", avail * 1e-9); return NULL; }
        stream *S = &m->S; for (int l = 0; l < m->nl; l++) { m->sl[l] = -1; if (n > 0 && (l + 1) * n / m->nl > l * n / m->nl) { m->sl[l] = S->n; S->order[S->n++] = l; } }
        if (S->n) {
            S->fd = open(path, O_RDONLY | O_CLOEXEC | O_DIRECT); if (S->fd < 0) S->fd = open(path, O_RDONLY | O_CLOEXEC);
            for (int i = 0; i < S->n; i++) { size_t c = 0; for (int p = 0; p < 3; p++) { const gguf_tensor *t = ten(m, S->order[i], nm[p], 1); const size_t o = (size_t)((const uint8_t *)t->data - (const uint8_t *)g->maps[0]), h = o & 4095; S->part[S->order[i]][p].off = (off_t)(o - h); S->part[S->order[i]][p].head = h; S->part[S->order[i]][p].len = h + q4_row_bytes(t->type, t->dims[0]) * t->dims[1]; c += (S->part[S->order[i]][p].len + 4095) & ~(size_t)4095; } if (c > S->cap) S->cap = c; }
            for (int b2 = 0; b2 < NBUF; b2++) {
                S->buf[b2] = mmap(NULL, S->cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (S->buf[b2] == MAP_FAILED) { S->buf[b2] = NULL; fprintf(stderr, "gemma: out of memory allocating stream buffer\n"); return NULL; }
            }
            pthread_mutex_init(&S->mu, NULL); pthread_cond_init(&S->cv, NULL);
            fprintf(stderr, "gemma: %.1f GB of weights, %.1f GB free: the MLPs of %d of %d layers are read from flash in every pass (%.1f GB)\n", all * 1e-9, avail * 1e-9, S->n, m->nl, S->n * lay * 1e-9);
        }
    }
    for (int l = 0; l < m->nl; l++) {
        layer *L = &m->L[l]; load_layer(&m->rt_, g, "gemma4", l, L, l < m->nown, m->P > 0, m->sl[l] >= 0); L->src = l < m->nown ? l : m->nown - (L->swa ? 2 : 1);
        if (L->D > 512 || L->D % 16 || !L->KV || L->H % L->KV) { fprintf(stderr, "gemma: unsupported attention\n"); return NULL; }
        if (l < m->nown) { L->cap = L->swa && m->win + m->batch + GEMMA_BACK < n_ctx ? m->win + m->batch + GEMMA_BACK : n_ctx; const size_t b = (size_t)L->KV * L->cap * L->D * 2; L->K = malloc(b); L->V = malloc(b); kv += 2.0 * b; }
        FF = L->g.n_out > FF ? L->g.n_out : FF; HD = L->H * L->D > HD ? L->H * L->D : HD;
    }
    m->onorm = vecf(m, -1, "output_norm.weight", 1); gguf_tensor *te = ten(m, -1, "token_embd.weight", 1); m->embd = te->data; m->embd_t = te->type;
    const char *hname = gguf_find(g, "output.weight") ? "output.weight" : "token_embd.weight";
    m->head = matf(m, -1, hname, 0); m->V = m->head.n_out;
    if (!exact_mode && gpu_requested(0) && gpu_ready()) {
        const int gm = gpu_mode();
        if (gm == GPU_MODE_HEAD || envi("FOLD8_GPU_HEAD", 0)) {
            gguf_tensor *th = ten(m, -1, hname, 1);
            if (gpu_tensor_supported(th->type))
                m->ghead = gpu_tensor_create(th->data, th->type, th->dims[0], th->dims[1]);
        }
    }
    if (m->P) { gguf_tensor *tp = ten(m, -1, "per_layer_token_embd.weight", 1); m->ple = tp->data; m->ple_t = tp->type; madvise((void *)((uintptr_t)tp->data & ~(uintptr_t)4095), q4_row_bytes(tp->type, tp->dims[0]) * tp->dims[1], MADV_RANDOM); m->plproj = matf(m, -1, "per_layer_model_proj.weight", 0); m->plnorm = vecf(m, -1, "per_layer_proj_norm.weight", 1); }
    for (int s = 0; s < 2; s++) {
        const int D = s ? U("attention.key_length_swa") : U("attention.key_length"); const float b = gguf_f32(g, s ? "gemma4.rope.freq_base_swa" : "gemma4.rope.freq_base", 10000); m->rD[s] = D; m->frq[s] = malloc(sizeof(float) * (size_t)D / 2);
        const float *f = s ? NULL : vecf(m, -1, "rope_freqs.weight", 0); for (int i = 0; i < D / 2; i++) m->frq[s][i] = powf(b, -2.0f * (float)i / (float)D) / (f ? f[i] : 1);
    }
    m->hs = malloc(sizeof(float) * GEMMA_BACK * (size_t)m->E); m->hk = calloc((size_t)m->E, 4);
    if (draft && *draft && !gguf_open(&m->a.g, draft)) {
        gguf_file *d = &m->a.g; rt r = m->rt_; r.g = *d; r.fd_g = open(draft, O_RDONLY | O_CLOEXEC); r.npu_on = 0; m->a.nl = (int)gguf_u64(d, "gemma4-assistant.block_count", 0); m->a.E = (int)gguf_u64(d, "gemma4-assistant.embedding_length", 0);
        if (m->a.nl < 1 || m->a.nl > 8 || (int)gguf_u64(d, "gemma4-assistant.embedding_length_out", 0) != m->E) fprintf(stderr, "gemma: draft model does not fit, not used\n");
        else {
            for (int l = 0; l < m->a.nl; l++) { load_layer(&r, d, "gemma4-assistant", l, &m->a.L[l], 0, 0, 0); int s = m->nown - 1; while (s > 0 && m->L[s].swa != m->a.L[l].swa) s--; m->a.L[l].src = s; }
            m->a.pre = rt_matf(&r, rt_ten(&r, 0, "nextn.pre_projection.weight", 0) ? 0 : -1, "nextn.pre_projection.weight", 0); m->a.post = rt_matf(&r, -1, "nextn.post_projection.weight", 0); m->a.head = rt_matf(&r, -1, "token_embd.weight", 0); m->a.onorm = rt_vecf(&r, -1, "output_norm.weight", 1); m->a.on = m->a.head.n_out == m->V;
        }
        close(r.fd_g);
    }
    m->scap = ((size_t)m->E * 48 + (size_t)HD * 24 + (size_t)FF * 24 + (size_t)m->P * m->nl * 12) * (size_t)m->batch + (size_t)n_ctx * 4 * 16 * 24 + (96u << 20);
    m->sbuf = mmap(NULL, m->scap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (m->sbuf == MAP_FAILED) { m->sbuf = NULL; fprintf(stderr, "gemma: out of memory allocating scratch buffer\n"); return NULL; }
    if (m->S.n) {
        int io = envi("GEMMA_IO_THREADS", 2); if (io < 1) io = 1; if (io > 4) io = 4; m->S.nth = io;
        for (int i = 0; i < m->S.nth; i++) pthread_create(&m->S.th[i], NULL, st_reader, &m->S);
    }
    fprintf(stderr, "loaded %s: gemma4 %d layers (%d with own KV), embd %d, window %d%s | %d threads, ctx %d, batch %d\n  weights %.2f GB pinned, KV %.0f MB, %.1f s\n", path, m->nl, m->nown, m->E, m->win, m->a.on ? ", draft model" : "", threads, n_ctx, m->batch, pinned * 1e-9, kv * 1e-6, now() - t0);
    return m;
}
void gemma_free(gemma *m) { if (!m) return; if (m->ghead) gpu_tensor_free(m->ghead); if (m->S.n) { pthread_mutex_lock(&m->S.mu); m->S.stop = 1; pthread_cond_broadcast(&m->S.cv); pthread_mutex_unlock(&m->S.mu); for (int i = 0; i < m->S.nth; i++) pthread_join(m->S.th[i], NULL); } pool_destroy(m->pool); free(m); }
int gemma_n_vocab(const gemma *m) { return m->V; }
int gemma_n_embd(const gemma *m) { return m->E; }
int gemma_batch(const gemma *m) { return m->batch; }
const tokenizer *gemma_tokenizer(const gemma *m) { return &m->tok; }
struct pool *gemma_pool(gemma *m) { return m ? m->pool : NULL; }
void gemma_stats(gemma *m, int tokens) {
    if (envi("GEMMA_PROF", 0) && tokens > 0) { fprintf(stderr, "ms per token:"); for (int i = 0; i < P_N; i++) fprintf(stderr, " %s %.2f%s", pname[i], 1e3 * m->t[i] / tokens, i + 1 < P_N ? "," : "\n"); if (m->S.n) fprintf(stderr, "waiting for flash: %.2f ms per token\n", 1e3 * m->S.wait / tokens); }
    m->S.wait = 0;
    memset(m->t, 0, sizeof m->t);
}
