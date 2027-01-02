#define _GNU_SOURCE
#include "model.h"
#include "gq3.h"
#include "qmat.h"
#include <arm_neon.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <time.h>

/* ---------- math helpers ---------- */

/* exp(x) for x <= 0, via 2^(x*log2e), polynomial on [-0.5, 0.5] */
static inline float fexp(float x) {
    float z = x * 1.4426950408889634f;
    if (z < -126.0f) return 0.0f;
    if (z > 127.0f) return 3.4028235e38f;
    float t = z + 12582912.0f;
    int i = (int)(t - 12582912.0f);
    float f = z - (float)i;
    float p = 1.0f + f * (0.6931471805599453f + f * (0.2402265069591007f +
              f * (0.05550410866482158f + f * 0.009618129107628477f)));
    union { float f; uint32_t u; } u;
    u.u = (uint32_t)(i + 127) << 23;
    return p * u.f;
}

static inline float32x4_t fexp4(float32x4_t x) {
    float32x4_t z = vmulq_f32(x, vdupq_n_f32(1.4426950408889634f));
    z = vmaxq_f32(z, vdupq_n_f32(-126.0f));
    z = vminq_f32(z, vdupq_n_f32(127.0f));
    float32x4_t t = vaddq_f32(z, vdupq_n_f32(12582912.0f));
    int32x4_t ti = vreinterpretq_s32_f32(t);
    int32x4_t iv = vsubq_s32(vandq_s32(ti, vdupq_n_s32(0x7FFFFF)), vdupq_n_s32(0x400000));
    float32x4_t f = vsubq_f32(z, vcvtq_f32_s32(iv));
    float32x4_t p = vdupq_n_f32(0.009618129107628477f);
    p = vfmaq_f32(vdupq_n_f32(0.05550410866482158f), f, p);
    p = vfmaq_f32(vdupq_n_f32(0.2402265069591007f), f, p);
    p = vfmaq_f32(vdupq_n_f32(0.6931471805599453f), f, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f), f, p);
    int32x4_t e = vshlq_n_s32(vaddq_s32(iv, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(e));
}

static inline float32x4_t silu4(float32x4_t x) {
    /* only clamp the negative side (silu(-20) ~ -4e-8); for large positive x,
       exp(-x) underflows to ~0 in fexp4 and the result is x. */
    float32x4_t xc = vmaxq_f32(x, vdupq_n_f32(-20.0f));
    float32x4_t e = fexp4(vnegq_f32(xc));
    return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0f), e));
}

static void rmsnorm(const float *x, const float *w, float *y, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float s = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) y[i] = x[i] * s * w[i];
}

static void head_rmsnorm(float *x, const float *w, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float s = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) x[i] = x[i] * s * w[i];
}

static inline void rope_one(float *vec, int D, int pos, const float *cos_tab, const float *sin_tab) {
    int half = D / 2;
    const float *cs = cos_tab + (size_t)pos * half;
    const float *sn = sin_tab + (size_t)pos * half;
    for (int i = 0; i < half; i++) {
        float x1 = vec[i], x2 = vec[i + half];
        vec[i] = x1 * cs[i] - x2 * sn[i];
        vec[i + half] = x2 * cs[i] + x1 * sn[i];
    }
}

static inline float dot_f32_f16(const float *a, const float16_t *b, int n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0);
    for (int i = 0; i < n; i += 8) {
        float16x8_t bh = vld1q_f16(b + i);
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vcvt_f32_f16(vget_low_f16(bh)));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vcvt_f32_f16(vget_high_f16(bh)));
    }
    return vaddvq_f32(vaddq_f32(s0, s1));
}

static inline void axpy_f16(float *acc, float w, const float16_t *v, int n) {
    float32x4_t wv = vdupq_n_f32(w);
    for (int i = 0; i < n; i += 8) {
        float16x8_t vh = vld1q_f16(v + i);
        float32x4_t a0 = vld1q_f32(acc + i);
        float32x4_t a1 = vld1q_f32(acc + i + 4);
        a0 = vfmaq_f32(a0, wv, vcvt_f32_f16(vget_low_f16(vh)));
        a1 = vfmaq_f32(a1, wv, vcvt_f32_f16(vget_high_f16(vh)));
        vst1q_f32(acc + i, a0);
        vst1q_f32(acc + i + 4, a1);
    }
}

static inline void scale_f32(float *a, float s, int n) {
    float32x4_t sv = vdupq_n_f32(s);
    for (int i = 0; i < n; i += 4) vst1q_f32(a + i, vmulq_f32(vld1q_f32(a + i), sv));
}

static inline void store_f16(float16_t *dst, const float *src, int n) {
    for (int i = 0; i < n; i += 8) {
        float16x8_t h = vcombine_f16(vcvt_f16_f32(vld1q_f32(src + i)),
                                     vcvt_f16_f32(vld1q_f32(src + i + 4)));
        vst1q_f16(dst + i, h);
    }
}

/* ---------- parallel elementwise helpers ---------- */

static void par_or_serial(pool_t *pool, pool_fn fn, void *arg, int n) {
    if (n > 1 && pool && pool_size(pool) > 1) pool_run(pool, fn, arg, n);
    else fn(arg, 0, 1, n);
}

typedef struct { const float *x; const float *w; float *y; int H; float eps; } norm_job;
static void norm_range(void *arg, int tid, int nt, int n) {
    norm_job *j = (norm_job *)arg;
    int a = (int)((long long)n * tid / nt), b = (int)((long long)n * (tid + 1) / nt);
    for (int t = a; t < b; t++)
        rmsnorm(j->x + (size_t)t * j->H, j->w, j->y + (size_t)t * j->H, j->H, j->eps);
}

typedef struct { const float *gate, *up; float *out; } swiglu_job;
static void swiglu_range(void *arg, int tid, int nt, int n) {
    swiglu_job *j = (swiglu_job *)arg;
    int a = (int)((long long)n * tid / nt), b = (int)((long long)n * (tid + 1) / nt);
    for (int i = a; i < b; i++) {
        size_t idx = (size_t)i * 4;
        float32x4_t g = vld1q_f32(j->gate + idx);
        float32x4_t u = vld1q_f32(j->up + idx);
        vst1q_f32(j->out + idx, vmulq_f32(silu4(g), u));
    }
}

typedef struct { float *x; const float *y; } add_job;
static void add_range(void *arg, int tid, int nt, int n) {
    add_job *j = (add_job *)arg;
    int a = (int)((long long)n * tid / nt), b = (int)((long long)n * (tid + 1) / nt);
    for (int i = a; i < b; i++) {
        size_t idx = (size_t)i * 4;
        vst1q_f32(j->x + idx, vaddq_f32(vld1q_f32(j->x + idx), vld1q_f32(j->y + idx)));
    }
}

typedef struct { const void *data; const int *tokens; float *x; int H; } emb_job;
static void emb_range(void *arg, int tid, int nt, int n) {
    emb_job *j = (emb_job *)arg;
    int a = (int)((long long)n * tid / nt), b = (int)((long long)n * (tid + 1) / nt);
    for (int t = a; t < b; t++)
        q8_0_dequant_row(j->data, j->tokens[t], j->H, j->x + (size_t)t * j->H);
}

typedef struct {
    float *q, *k, *v;
    const float *wq, *wk;
    const float *cos_tab, *sin_tab;
    float16_t *kcache, *vcache;
    int pos0, nh, nkv, D, Q, KV, n_ctx, layer;
    float eps;
} rope_job;
static void rope_range(void *arg, int tid, int nt, int n) {
    rope_job *j = (rope_job *)arg;
    int a = (int)((long long)n * tid / nt), b = (int)((long long)n * (tid + 1) / nt);
    for (int t = a; t < b; t++) {
        int pos = j->pos0 + t;
        float *qt = j->q + (size_t)t * j->Q;
        for (int h = 0; h < j->nh; h++) {
            float *qh = qt + (size_t)h * j->D;
            head_rmsnorm(qh, j->wq, j->D, j->eps);
            rope_one(qh, j->D, pos, j->cos_tab, j->sin_tab);
        }
        float *kt = j->k + (size_t)t * j->KV;
        for (int h = 0; h < j->nkv; h++) {
            float *kh = kt + (size_t)h * j->D;
            head_rmsnorm(kh, j->wk, j->D, j->eps);
            rope_one(kh, j->D, pos, j->cos_tab, j->sin_tab);
        }
        size_t coff = ((size_t)j->layer * (size_t)j->n_ctx + (size_t)pos) * (size_t)j->KV;
        store_f16(j->kcache + coff, kt, j->KV);
        store_f16(j->vcache + coff, j->v + (size_t)t * j->KV, j->KV);
    }
}

/* ---------- attention ---------- */

typedef struct {
    qwen_model *m;
    int layer, T, pos0, nh, nkv, D, Q;
    float scale;
} att_job;

static inline void att_one(att_job *j, int item) {
    qwen_model *m = j->m;
    const int nh = j->nh, D = j->D, Q = j->Q, nkv = j->nkv;
    int t = item / nh, h = item % nh;
    int kvh = h / (nh / nkv);
    int end = j->pos0 + t;
    size_t kv_stride = (size_t)(nkv * D);
    const float *qv = m->q + (size_t)t * Q + (size_t)h * D;
    const float16_t *kc = m->k_cache + ((size_t)j->layer * (size_t)m->c.n_ctx) * kv_stride + (size_t)kvh * D;
    const float16_t *vc = m->v_cache + ((size_t)j->layer * (size_t)m->c.n_ctx) * kv_stride + (size_t)kvh * D;

    float acc[256];
    for (int d = 0; d < D; d++) acc[d] = 0.0f;
    float mmax = -INFINITY, l = 0.0f;
    for (int pos = 0; pos <= end; pos++) {
        const float16_t *kp = kc + (size_t)pos * kv_stride;
        const float16_t *vp = vc + (size_t)pos * kv_stride;
        float s = dot_f32_f16(qv, kp, D) * j->scale;
        if (s > mmax) {
            float corr = (mmax == -INFINITY) ? 0.0f : fexp(mmax - s);
            l = l * corr + 1.0f;
            if (corr != 0.0f) scale_f32(acc, corr, D);
            else for (int d = 0; d < D; d++) acc[d] = 0.0f;
            mmax = s;
            axpy_f16(acc, 1.0f, vp, D);
        } else {
            float w = fexp(s - mmax);
            l += w;
            axpy_f16(acc, w, vp, D);
        }
    }
    float inv = 1.0f / l;
    float *out = m->att + (size_t)t * Q + (size_t)h * D;
    for (int d = 0; d < D; d++) out[d] = acc[d] * inv;
}

static void att_range(void *arg, int tid, int nt, int nitems) {
    att_job *j = (att_job *)arg;
    int a = (int)((long long)nitems * tid / nt);
    int b = (int)((long long)nitems * (tid + 1) / nt);
    for (int it = a; it < b; it++) att_one(j, it);
}

/* ---------- load / free ---------- */

static gguf_tensor *need(gguf_file *g, const char *name, uint32_t type) {
    gguf_tensor *t = gguf_find(g, name);
    if (!t) { fprintf(stderr, "missing tensor: %s\n", name); return NULL; }
    if (t->type != type) {
        fprintf(stderr, "tensor %s: type %u, expected %u\n", name, t->type, type);
        return NULL;
    }
    return t;
}

int qwen_load(qwen_model *m, const char *path, int n_ctx, int n_threads, int max_batch) {
    memset(m, 0, sizeof(*m));
    if (gguf_open(&m->gguf, path) != 0) return -1;
    gguf_file *g = &m->gguf;
    if (tok_load(&m->tok, g) != 0) return -1;

    const char *arch = gguf_str(g, "general.architecture", "");
    if (strcmp(arch, "qwen3") != 0) { fprintf(stderr, "unsupported architecture '%s'\n", arch); return -1; }

    qwen_cfg *c = &m->c;
    c->n_vocab = m->tok.n_vocab;
    c->n_embd = (int)gguf_u64(g, "qwen3.embedding_length", 0);
    c->n_layer = (int)gguf_u64(g, "qwen3.block_count", 0);
    c->n_head = (int)gguf_u64(g, "qwen3.attention.head_count", 0);
    c->n_head_kv = (int)gguf_u64(g, "qwen3.attention.head_count_kv", 0);
    c->head_dim = (int)gguf_u64(g, "qwen3.attention.key_length", 0);
    if (!c->head_dim && c->n_head) c->head_dim = c->n_embd / c->n_head;
    c->n_ff = (int)gguf_u64(g, "qwen3.feed_forward_length", 0);
    c->rms_eps = gguf_f32(g, "qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
    c->rope_theta = gguf_f32(g, "qwen3.rope.freq_base", 10000.0f);
    int max_ctx = (int)gguf_u64(g, "qwen3.context_length", 40960);
    c->q_dim = c->n_head * c->head_dim;
    c->kv_dim = c->n_head_kv * c->head_dim;
    c->n_ctx = n_ctx > 0 ? n_ctx : 2048;
    if (c->n_ctx > max_ctx) c->n_ctx = max_ctx;

    if (!c->n_embd || !c->n_layer || !c->n_head || !c->n_head_kv || !c->head_dim || !c->n_ff) {
        fprintf(stderr, "bad model config\n"); return -1;
    }
    if (c->head_dim > 256 || c->head_dim % 8) { fprintf(stderr, "head_dim %d unsupported\n", c->head_dim); return -1; }
    if (c->n_head % c->n_head_kv != 0) { fprintf(stderr, "bad GQA ratio\n"); return -1; }
    if (c->n_embd % QK8_0 || c->q_dim % QK8_0 || c->kv_dim % QK8_0 || c->n_ff % QK8_0) {
        fprintf(stderr, "dims not multiple of 32\n"); return -1;
    }

    m->tok_embd = need(g, "token_embd.weight", 8);
    m->out_norm = need(g, "output_norm.weight", 0);
    if (!m->tok_embd || !m->out_norm) return -1;
    if ((int)m->tok_embd->dims[1] != c->n_vocab || (int)m->tok_embd->dims[0] != c->n_embd) {
        fprintf(stderr, "token_embd shape mismatch\n"); return -1;
    }

    m->L = (qwen_layer *)calloc((size_t)c->n_layer, sizeof(qwen_layer));
    if (!m->L) { fprintf(stderr, "out of memory\n"); return -1; }
    char name[128];
    for (int l = 0; l < c->n_layer; l++) {
        qwen_layer *ly = &m->L[l];
#define GET(field, suffix, typ) do { \
            snprintf(name, sizeof(name), "blk.%d.%s", l, suffix); \
            ly->field = need(g, name, typ); \
            if (!ly->field) return -1; \
        } while (0)
        GET(attn_norm, "attn_norm.weight", 0);
        GET(attn_q, "attn_q.weight", 8);
        GET(attn_k, "attn_k.weight", 8);
        GET(attn_v, "attn_v.weight", 8);
        GET(attn_o, "attn_output.weight", 8);
        GET(attn_q_norm, "attn_q_norm.weight", 0);
        GET(attn_k_norm, "attn_k_norm.weight", 0);
        GET(ffn_norm, "ffn_norm.weight", 0);
        GET(ffn_gate, "ffn_gate.weight", 8);
        GET(ffn_up, "ffn_up.weight", 8);
        GET(ffn_down, "ffn_down.weight", 8);
#undef GET
    }

    if (max_batch <= 0) max_batch = 128;
    if (max_batch > 1024) max_batch = 1024;
    if (max_batch > c->n_ctx) max_batch = c->n_ctx;
    m->max_batch = max_batch;

    m->pool = pool_create(n_threads);

    size_t kb = (size_t)c->n_layer * (size_t)c->n_ctx * (size_t)c->kv_dim;
    m->k_cache = (float16_t *)calloc(kb, sizeof(float16_t));
    m->v_cache = (float16_t *)calloc(kb, sizeof(float16_t));

    int H = c->n_embd, Q = c->q_dim, KV = c->kv_dim, FF = c->n_ff, T = max_batch;
    m->x = (float *)malloc(sizeof(float) * (size_t)T * H);
    m->xb = (float *)malloc(sizeof(float) * (size_t)T * H);
    m->q = (float *)malloc(sizeof(float) * (size_t)T * Q);
    m->k = (float *)malloc(sizeof(float) * (size_t)T * KV);
    m->v = (float *)malloc(sizeof(float) * (size_t)T * KV);
    m->att = (float *)malloc(sizeof(float) * (size_t)T * Q);
    m->gate = (float *)malloc(sizeof(float) * (size_t)T * FF);
    m->up = (float *)malloc(sizeof(float) * (size_t)T * FF);
    m->ff = (float *)malloc(sizeof(float) * (size_t)T * FF);
    m->logits = (float *)malloc(sizeof(float) * (size_t)c->n_vocab);

    int half = c->head_dim / 2;
    m->cos_tab = (float *)malloc(sizeof(float) * (size_t)c->n_ctx * half);
    m->sin_tab = (float *)malloc(sizeof(float) * (size_t)c->n_ctx * half);
    float *inv = (float *)malloc(sizeof(float) * (size_t)half);
    if (!m->k_cache || !m->v_cache || !m->x || !m->xb || !m->q || !m->k || !m->v ||
        !m->att || !m->gate || !m->up || !m->ff || !m->logits || !m->cos_tab || !m->sin_tab || !inv) {
        free(inv); fprintf(stderr, "out of memory\n"); return -1;
    }
    for (int i = 0; i < half; i++)
        inv[i] = powf(c->rope_theta, -(float)(2 * i) / (float)c->head_dim);
    for (int p = 0; p < c->n_ctx; p++) {
        for (int i = 0; i < half; i++) {
            float a = (float)p * inv[i];
            m->cos_tab[(size_t)p * half + i] = cosf(a);
            m->sin_tab[(size_t)p * half + i] = sinf(a);
        }
    }
    free(inv);
    return 0;
}

void qwen_free(qwen_model *m) {
    if (m->pool) pool_destroy(m->pool);
    free(m->L); free(m->k_cache); free(m->v_cache);
    free(m->x); free(m->xb); free(m->q); free(m->k); free(m->v); free(m->att);
    free(m->gate); free(m->up); free(m->ff); free(m->logits);
    free(m->cos_tab); free(m->sin_tab);
    tok_free(&m->tok);
    gguf_close(&m->gguf);
    memset(m, 0, sizeof(*m));
}


static int dbg_on(void) { static int v = -1; if (v < 0) v = getenv("FOLD8_DUMP") ? 1 : 0; return v; }
static void dbg_tensor(const char *name, const float *p, int T, int stride) {
    size_t n = (size_t)T * stride;
    double ss = 0; for (size_t i = 0; i < n; i++) ss += (double)p[i] * p[i];
    printf("OURS %-16s ne=[%d,%d] l2=%.5f first:", name, stride, T, sqrt(ss));
    for (int i = 0; i < 8; i++) printf(" %.5f", p[i]);
    printf(" | tokLast:");
    const float *last = p + (size_t)(T - 1) * stride;
    for (int i = 0; i < 8; i++) printf(" %.5f", last[i]);
    printf("\n");
}

/* ---------- forward ---------- */

float *qwen_eval(qwen_model *m, const int *tokens, int T, int pos0) {
    qwen_cfg *c = &m->c;
    const int H = c->n_embd, Q = c->q_dim, KV = c->kv_dim, FF = c->n_ff;
    const int NH = c->n_head, NKV = c->n_head_kv, D = c->head_dim;
    if (T <= 0 || T > m->max_batch || pos0 < 0 || pos0 + T > c->n_ctx) {
        fprintf(stderr, "qwen_eval: bad args T=%d pos0=%d ctx=%d\n", T, pos0, c->n_ctx);
        exit(1);
    }
    static float *gq3_chk = NULL;   /* FOLD8_GQ3_CHECK=1: GPU logits kept for comparison */
    if (T == 1 && gq3_enabled(m)) {
        float *lg = gq3_decode(m, tokens[0], pos0);
        if (lg && !getenv("FOLD8_GQ3_CHECK")) return lg;
        if (lg) {
            if (!gq3_chk) gq3_chk = (float *)malloc(sizeof(float) * (size_t)c->n_vocab);
            memcpy(gq3_chk, lg, sizeof(float) * (size_t)c->n_vocab);
        }
    }
    gq3_before_cpu_eval(m, pos0);
    float *x = m->x, *xb = m->xb, *q = m->q, *k = m->k, *v = m->v, *att = m->att;
    float *gate = m->gate, *up = m->up, *ff = m->ff;
    extern double qmat_t_quant, qmat_t_gemm;
    static double att_sec = 0, total_sec = 0;
    struct timespec p_ts; clock_gettime(CLOCK_MONOTONIC, &p_ts);
    emb_job ej;
    ej.data = m->tok_embd->data; ej.tokens = tokens; ej.x = x; ej.H = H;
    par_or_serial(m->pool, emb_range, &ej, T);

    for (int l = 0; l < c->n_layer; l++) {
        qwen_layer *ly = &m->L[l];
        const float *w_attn_norm = (const float *)ly->attn_norm->data;
        const float *w_q_norm = (const float *)ly->attn_q_norm->data;
        const float *w_k_norm = (const float *)ly->attn_k_norm->data;
        const float *w_ffn_norm = (const float *)ly->ffn_norm->data;

        norm_job nj;
        nj.x = x; nj.w = w_attn_norm; nj.y = xb; nj.H = H; nj.eps = c->rms_eps;
        par_or_serial(m->pool, norm_range, &nj, T);
        if (dbg_on()) { char nm[32]; snprintf(nm, sizeof(nm), "attn_norm-%d", l); dbg_tensor(nm, xb, T, H); }

        q8_0_gemm(ly->attn_q->data, Q, H, xb, T, q, m->pool);
        q8_0_gemm(ly->attn_k->data, KV, H, xb, T, k, m->pool);
        q8_0_gemm(ly->attn_v->data, KV, H, xb, T, v, m->pool);

        rope_job rj;
        rj.q = q; rj.k = k; rj.v = v;
        rj.wq = w_q_norm; rj.wk = w_k_norm;
        rj.cos_tab = m->cos_tab; rj.sin_tab = m->sin_tab;
        rj.kcache = m->k_cache; rj.vcache = m->v_cache;
        rj.pos0 = pos0; rj.nh = NH; rj.nkv = NKV; rj.D = D; rj.Q = Q; rj.KV = KV;
        rj.n_ctx = c->n_ctx; rj.layer = l; rj.eps = c->rms_eps;
        par_or_serial(m->pool, rope_range, &rj, T);

        if (dbg_on()) { char nm[32]; snprintf(nm, sizeof(nm), "Qcur-%d", l); dbg_tensor(nm, q, T, Q); snprintf(nm, sizeof(nm), "Kcur-%d", l); dbg_tensor(nm, k, T, KV); snprintf(nm, sizeof(nm), "Vcur-%d", l); dbg_tensor(nm, v, T, KV); }

        att_job aj;
        aj.m = m; aj.layer = l; aj.T = T; aj.pos0 = pos0;
        aj.nh = NH; aj.nkv = NKV; aj.D = D; aj.Q = Q;
        aj.scale = 1.0f / sqrtf((float)D);
        { struct timespec a_ts, b_ts; clock_gettime(CLOCK_MONOTONIC, &a_ts);
          pool_run(m->pool, att_range, &aj, T * NH);
          clock_gettime(CLOCK_MONOTONIC, &b_ts);
          att_sec += (b_ts.tv_sec - a_ts.tv_sec) + (b_ts.tv_nsec - a_ts.tv_nsec) * 1e-9; }

        q8_0_gemm(ly->attn_o->data, H, Q, att, T, xb, m->pool);
        add_job adj;
        adj.x = x; adj.y = xb;
        par_or_serial(m->pool, add_range, &adj, (int)(((size_t)T * H) / 4));
        if (dbg_on()) { char nm[32]; snprintf(nm, sizeof(nm), "ffn_inp-%d", l); dbg_tensor(nm, x, T, H); }

        norm_job nj2;
        nj2.x = x; nj2.w = w_ffn_norm; nj2.y = xb; nj2.H = H; nj2.eps = c->rms_eps;
        par_or_serial(m->pool, norm_range, &nj2, T);
        if (dbg_on()) { char nm[32]; snprintf(nm, sizeof(nm), "ffn_norm-%d", l); dbg_tensor(nm, xb, T, H); }

        q8_0_gemm(ly->ffn_gate->data, FF, H, xb, T, gate, m->pool);
        q8_0_gemm(ly->ffn_up->data, FF, H, xb, T, up, m->pool);
        swiglu_job sj;
        sj.gate = gate; sj.up = up; sj.out = ff;
        par_or_serial(m->pool, swiglu_range, &sj, (int)(((size_t)T * FF) / 4));
        q8_0_gemm(ly->ffn_down->data, H, FF, ff, T, xb, m->pool);
        if (dbg_on()) { char nm[32]; snprintf(nm, sizeof(nm), "ffn_out-%d", l); dbg_tensor(nm, xb, T, H); }
        par_or_serial(m->pool, add_range, &adj, (int)(((size_t)T * H) / 4));
        if (dbg_on()) { char nm[32]; snprintf(nm, sizeof(nm), "l_out-%d", l); dbg_tensor(nm, x, T, H); }
    }

    rmsnorm(x + (size_t)(T - 1) * H, (const float *)m->out_norm->data, xb, H, c->rms_eps);
    if (dbg_on()) dbg_tensor("result_norm", xb, 1, H);
    q8_0_gemm(m->tok_embd->data, c->n_vocab, H, xb, 1, m->logits, m->pool);
    { struct timespec q_ts; clock_gettime(CLOCK_MONOTONIC, &q_ts);
      total_sec += (q_ts.tv_sec - p_ts.tv_sec) + (q_ts.tv_nsec - p_ts.tv_nsec) * 1e-9; }
    gq3_after_cpu_eval(m, pos0 + T);
    if (T == 1 && gq3_chk && getenv("FOLD8_GQ3_CHECK")) {
        static double s_cos = 0, s_kl = 0; static int n_chk = 0, n_top = 0;
        double dot = 0, na = 0, nb = 0, ma = -1e30, mb = -1e30, za = 0, zb = 0, kl = 0;
        int ta = 0, tb = 0, V = c->n_vocab; float *a = m->logits, *b = gq3_chk;
        for (int i = 0; i < V; i++) {
            dot += (double)a[i] * b[i]; na += (double)a[i] * a[i]; nb += (double)b[i] * b[i];
            if (a[i] > ma) { ma = a[i]; ta = i; }
            if (b[i] > mb) { mb = b[i]; tb = i; }
        }
        for (int i = 0; i < V; i++) { za += exp(a[i] - ma); zb += exp(b[i] - mb); }
        for (int i = 0; i < V; i++) {
            double pa = exp(a[i] - ma) / za;
            if (pa > 1e-12) kl += pa * ((a[i] - ma - log(za)) - (b[i] - mb - log(zb)));
        }
        s_cos += dot / sqrt(na * nb); s_kl += kl; n_top += ta == tb; n_chk++;
        if (n_chk % 32 == 0)
            fprintf(stderr, "gq3 check: %d steps, top-1 agree %.1f%%, mean cos %.6f, mean KL(cpu||gpu) %.2e\n",
                    n_chk, 100.0 * n_top / n_chk, s_cos / n_chk, s_kl / n_chk);
    }
    if (getenv("FOLD8_PROF")) {
        double tot = total_sec, att = att_sec, gemm = qmat_t_gemm, quant = qmat_t_quant;
        fprintf(stderr, "prof T=%d pos=%d: total %.2fms | gemm %.2fms (quant %.2f) | att %.2fms | other %.2fms\n",
                T, pos0, tot * 1e3, gemm * 1e3, quant * 1e3, att * 1e3, (tot - gemm - quant - att) * 1e3);
        total_sec = att_sec = 0; qmat_t_gemm = qmat_t_quant = 0;
    }
    return m->logits;
}

/* ---------- sampler ---------- */

static inline uint64_t rng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ULL;
}

int qwen_sample(qwen_model *m, float *logits, sampler *s, const int *recent, int n_recent) {
    int V = m->c.n_vocab;
    if (s->rep_pen != 1.0f) {
        for (int i = 0; i < n_recent; i++) {
            int id = recent[i];
            if (id < 0 || id >= V) continue;
            if (logits[id] > 0) logits[id] /= s->rep_pen;
            else logits[id] *= s->rep_pen;
        }
    }
    if (s->temp <= 0.0f) {
        int best = 0;
        float bv = logits[0];
        for (int i = 1; i < V; i++) if (logits[i] > bv) { bv = logits[i]; best = i; }
        return best;
    }
    float mx = -FLT_MAX;
    for (int i = 0; i < V; i++) if (logits[i] > mx) mx = logits[i];
    float invt = 1.0f / s->temp;
    float sum = 0.0f;
    for (int i = 0; i < V; i++) {
        float e = fexp((logits[i] - mx) * invt);
        logits[i] = e;
        sum += e;
    }
    int k = s->top_k;
    if (k <= 0 || k > V) k = V;
    if (k > 256) k = 256;
    static float hv[256];
    static int hi[256];
    int hs = 0;
    for (int v = 0; v < V; v++) {
        float val = logits[v];
        if (hs < k) {
            int i = hs++;
            hv[i] = val; hi[i] = v;
            while (i > 0) {
                int p = (i - 1) / 2;
                if (hv[p] <= hv[i]) break;
                float tv = hv[p]; hv[p] = hv[i]; hv[i] = tv;
                int ti = hi[p]; hi[p] = hi[i]; hi[i] = ti;
                i = p;
            }
        } else if (val > hv[0]) {
            hv[0] = val; hi[0] = v;
            int i = 0;
            for (;;) {
                int l = 2 * i + 1, r = l + 1, mn = i;
                if (l < hs && hv[l] < hv[mn]) mn = l;
                if (r < hs && hv[r] < hv[mn]) mn = r;
                if (mn == i) break;
                float tv = hv[mn]; hv[mn] = hv[i]; hv[i] = tv;
                int ti = hi[mn]; hi[mn] = hi[i]; hi[i] = ti;
                i = mn;
            }
        }
    }
    for (int i = 0; i < hs; i++) {
        int bi = i;
        for (int j = i + 1; j < hs; j++) if (hv[j] > hv[bi]) bi = j;
        if (bi != i) {
            float tv = hv[i]; hv[i] = hv[bi]; hv[bi] = tv;
            int ti = hi[i]; hi[i] = hi[bi]; hi[bi] = ti;
        }
    }
    float cum = 0.0f;
    int last = hs;
    for (int i = 0; i < hs; i++) {
        cum += hv[i];
        if (cum / sum >= s->top_p) { last = i + 1; break; }
    }
    float r = (float)((rng_next(&s->rng) >> 11) * (1.0 / 9007199254740992.0)) * cum;
    for (int i = 0; i < last; i++) {
        if (r < hv[i]) return hi[i];
        r -= hv[i];
    }
    return hi[last - 1];
}
