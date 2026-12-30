/* Gemma 4 picture and sound encoders, written from the published definitions
 * (llama.cpp tools/mtmd/models/gemma4v.cpp, gemma4a.cpp, gemma4uv.cpp, gemma4ua.cpp). */
#include "gemma_enc.h"
#include "enc.h"
typedef struct { emat m; float ilo, ihi, olo, ohi; int clamp; } cmat;     /* product with clamped input and output */
typedef struct { const float *ln1, *ln2, *pan, *pfn, *qn, *kn; cmat q, k, v, o, up, gate, down; } vlay;
typedef struct { const float *fn[2], *fp[2], *an, *ap, *pds, *cn, *cm, *dw, *ln; cmat up[2], down[2], q, k, v, o, pw1, pw2; emat rel; } alay;
struct gemma_enc {
    gguf_file g; enc e; int uni_v, uni_a, E, H, L, ps, dim, npos, AE, AH, AL, mel;
    vlay *v; alay *a; const float *pos, *sb, *ss, *pn[3], *pnb[3]; emat patch, c0, c1, ainp; const float *cn0, *cn1; cmat aout, amm, vmm;
};
int gme_is(const char *path) {
    gguf_file g; if (gguf_open(&g, path)) return 0;
    const int r = !strncmp(gguf_str(&g, "clip.vision.projector_type", ""), "gemma4", 6) || !strncmp(gguf_str(&g, "clip.audio.projector_type", ""), "gemma4", 6); gguf_close(&g); return r;
}
static gguf_tensor *gt(gemma_enc *G, const char *n, int need) { gguf_tensor *t = gguf_find(&G->g, n); if (!t && need) { fprintf(stderr, "Gemma encoder: missing %s\n", n); exit(1); } return t; }
static const float *gf(gemma_enc *G, const char *n, int need) { gguf_tensor *t = gt(G, n, need); if (t && t->type != Q4_T_F32) { fprintf(stderr, "Gemma encoder: %s is not F32\n", n); exit(1); } return t ? t->data : NULL; }
static emat gm(gemma_enc *G, const char *p) { char b[128]; snprintf(b, sizeof b, "%s.weight", p); gguf_tensor *t = gt(G, b, 1); snprintf(b, sizeof b, "%s.bias", p); return (emat){ t->type, t->data, (int)t->dims[0], (int)t->dims[1], gf(G, b, 0) }; }
static cmat gc(gemma_enc *G, const char *p) {
    cmat c = { gm(G, p), -INFINITY, INFINITY, -INFINITY, INFINITY, 0 }; char b[128]; static const char *const s[4] = { "input_min", "input_max", "output_min", "output_max" }; float *d[4] = { &c.ilo, &c.ihi, &c.olo, &c.ohi };
    for (int i = 0; i < 4; i++) { snprintf(b, sizeof b, "%s.%s", p, s[i]); const float *f = gf(G, b, 0); if (f) { *d[i] = f[0]; c.clamp = 1; } }
    return c;
}
gemma_enc *gme_load(const char *path, int threads) {
    gemma_enc *G = calloc(1, sizeof *G); gguf_file *g = &G->g; if (gguf_open(g, path)) { fprintf(stderr, "cannot open %s\n", path); free(G); return NULL; }
    G->uni_v = !strcmp(gguf_str(g, "clip.vision.projector_type", ""), "gemma4uv"); G->uni_a = !strcmp(gguf_str(g, "clip.audio.projector_type", ""), "gemma4ua");
#define UV(k) (int)gguf_u64(g, "clip.vision." k, 0)
#define UA(k) (int)gguf_u64(g, "clip.audio." k, 0)
    G->E = UV("embedding_length"); G->H = UV("attention.head_count"); G->L = UV("block_count"); G->ps = UV("patch_size"); G->dim = UV("projection_dim"); G->AE = UA("embedding_length"); G->AH = UA("attention.head_count"); G->AL = UA("block_count"); G->mel = UA("num_mel_bins");
    if (G->E <= 0 || G->ps <= 0 || G->dim <= 0 ||
        (!G->uni_v && (G->L <= 0 || G->L > 128 || G->H <= 0 || G->E % G->H != 0 || G->E / G->H > 256)) ||
        (!G->uni_a && (G->AL <= 0 || G->AL > 128 || G->AE <= 0 || G->AH <= 0 || G->AE % G->AH != 0 || G->AE / G->AH > 256 || G->mel <= 0))) {
        fprintf(stderr, "Gemma encoder: invalid dimensions in %s\n", path);
        gguf_close(g); free(G); return NULL;
    }
    enc_init(&G->e, threads); char b[96];
#define N(s) (snprintf(b, sizeof b, "%s.blk.%d." s, w, i), b)
    if (G->uni_v) for (int i = 0; i < 3; i++) { snprintf(b, sizeof b, "v.patch_norm.%d.weight", i + 1); G->pn[i] = gf(G, b, 1); snprintf(b, sizeof b, "v.patch_norm.%d.bias", i + 1); G->pnb[i] = gf(G, b, 1); }
    else { const char *w = "v"; G->v = calloc((size_t)G->L, sizeof *G->v);
        for (int i = 0; i < G->L; i++) { vlay *l = &G->v[i]; l->ln1 = gf(G, N("ln1.weight"), 1); l->ln2 = gf(G, N("ln2.weight"), 1); l->pan = gf(G, N("attn_post_norm.weight"), 1); l->pfn = gf(G, N("ffn_post_norm.weight"), 1); l->qn = gf(G, N("attn_q_norm.weight"), 1); l->kn = gf(G, N("attn_k_norm.weight"), 1);
            l->q = gc(G, N("attn_q")); l->k = gc(G, N("attn_k")); l->v = gc(G, N("attn_v")); l->o = gc(G, N("attn_out")); l->up = gc(G, N("ffn_up")); l->gate = gc(G, N("ffn_gate")); l->down = gc(G, N("ffn_down")); } }
    gguf_tensor *t = gt(G, "v.position_embd.weight", 1); G->pos = t->data; G->npos = (int)t->dims[1]; G->sb = gf(G, "v.std_bias", 0); G->ss = gf(G, "v.std_scale", 0);
    const int P = G->uni_v ? 3 * G->ps : G->ps; G->patch = (emat){ Q4_T_F32, (const uint8_t *)gf(G, "v.patch_embd.weight", 1), P * P * 3, G->E, gf(G, "v.patch_embd.bias", 0) }; G->vmm = gc(G, "mm.input_projection"); G->amm = gc(G, "mm.a.input_projection");
    if (!G->uni_a) { const char *w = "a"; G->a = calloc((size_t)G->AL, sizeof *G->a);
        for (int k = 0; k < 2; k++) { snprintf(b, sizeof b, "a.conv1d.%d.weight", k); gguf_tensor *c = gt(G, b, 1); snprintf(b, sizeof b, "a.conv1d.%d.bias", k); emat m = { Q4_T_F32, c->data, (int)(9 * c->dims[2]), (int)c->dims[3], gf(G, b, 0) }; snprintf(b, sizeof b, "a.conv1d.%d.norm.weight", k); if (k) { G->c1 = m; G->cn1 = gf(G, b, 1); } else { G->c0 = m; G->cn0 = gf(G, b, 1); } }
        G->ainp = gm(G, "a.input_projection"); G->aout = gc(G, "a.pre_encode.out");
        for (int i = 0; i < G->AL; i++) { alay *l = &G->a[i];
            l->fn[0] = gf(G, N("ffn_norm.weight"), 1); l->fp[0] = gf(G, N("ffn_post_norm.weight"), 1); l->up[0] = gc(G, N("ffn_up")); l->down[0] = gc(G, N("ffn_down")); l->fn[1] = gf(G, N("ffn_norm_1.weight"), 1); l->fp[1] = gf(G, N("ffn_post_norm_1.weight"), 1); l->up[1] = gc(G, N("ffn_up_1")); l->down[1] = gc(G, N("ffn_down_1"));
            l->an = gf(G, N("attn_pre_norm.weight"), 1); l->ap = gf(G, N("attn_post_norm.weight"), 1); l->pds = gf(G, N("per_dim_scale.weight"), 1); l->q = gc(G, N("attn_q")); l->k = gc(G, N("attn_k")); l->v = gc(G, N("attn_v")); l->o = gc(G, N("attn_out")); l->rel = gm(G, N("attn_k_rel"));
            l->cn = gf(G, N("conv_norm.weight"), 1); l->cm = gf(G, N("norm_conv.weight"), 1); l->dw = gf(G, N("conv_dw.weight"), 1); l->pw1 = gc(G, N("conv_pw1")); l->pw2 = gc(G, N("conv_pw2")); l->ln = gf(G, N("ln2.weight"), 1); } }
    return G;
}
void gme_free(gemma_enc *G) { if (!G) return; enc_free(&G->e); free(G->v); free(G->a); gguf_close(&G->g); free(G); }
int gme_dim(const gemma_enc *G) { return G->dim; }

/* ---- per-row work ---- */
enum { R_RMS, R_CLAMP, R_GEGLU, R_SILU, R_ADD, R_HEADS, R_CONV, R_GLU, R_ATT };
typedef struct { int op, E, H, T; float *y; const float *x, *w, *z, *u; float a, b; const float *cs, *sn; const alay *l; const float *rel; } rjob;
static inline float32x4_t vsilu(float32x4_t x) { return vmulq_f32(x, vsigm(x)); }
static void row_worker(void *p, int tid, int nt, int T) {
    rjob *J = p; const int E = J->E;
    for (int t = T * tid / nt; t < T * (tid + 1) / nt; t++) {
        float *y = J->y + (size_t)t * E; const float *x = J->x + (size_t)t * E;
        switch (J->op) {
        case R_RMS: rmsnorm(x, J->w, y, E, 1e-6f); break;
        case R_CLAMP: { const float32x4_t lo = vdupq_n_f32(J->a), hi = vdupq_n_f32(J->b); for (int i = 0; i < E; i += 4) vst1q_f32(y + i, vminq_f32(vmaxq_f32(vld1q_f32(x + i), lo), hi)); break; }
        case R_GEGLU: { const float *z = J->z + (size_t)t * E; for (int i = 0; i < E; i += 4) vst1q_f32(y + i, vmulq_f32(vgelu_tanh(vld1q_f32(x + i)), vld1q_f32(z + i))); break; }
        case R_SILU: for (int i = 0; i < E; i += 4) vst1q_f32(y + i, vsilu(vld1q_f32(x + i))); break;
        case R_ADD: rmsnorm(x, J->w, (float *)(uintptr_t)x, E, 1e-6f); for (int i = 0; i < E; i++) y[i] += J->a * x[i]; break;      /* y += a * norm(x) */
        case R_HEADS: {                                      /* per head: norm, then x in the first half and y in the second half are turned */
            const int hd = E / J->H, q = hd / 4;
            for (int h = 0; h < J->H; h++) {
                float *v = y + h * hd; rmsnorm(x + h * hd, J->w, v, hd, 1e-6f); if (!J->cs) continue;
                for (int s = 0; s < 2; s++) { const float *c = J->cs + ((size_t)t * 2 + s) * q, *n = J->sn + ((size_t)t * 2 + s) * q; float *r = v + s * 2 * q; for (int i = 0; i < q; i++) { const float a = r[i], b = r[i + q]; r[i] = a * c[i] - b * n[i]; r[i + q] = a * n[i] + b * c[i]; } }
                for (int i = 0; i < hd; i++) v[i] *= J->a;
            }
            break; }
        case R_GLU: { const float *z = J->x + (size_t)t * 2 * E; for (int i = 0; i < E; i += 4) vst1q_f32(y + i, vmulq_f32(vld1q_f32(z + i), vsigm(vld1q_f32(z + E + i)))); break; }
        case R_CONV: {                                       /* causal, five wide, then norm and SiLU */
            memset(y, 0, 4 * (size_t)E); for (int k = 0; k < 5; k++) { const int s = t - 4 + k; if (s < 0) continue; const float *z = J->x + (size_t)s * E; for (int i = 0; i < E; i++) y[i] += z[i] * J->z[5 * i + k]; }
            rmsnorm(y, J->w, y, E, 1e-6f); for (int i = 0; i < E; i += 4) vst1q_f32(y + i, vsilu(vld1q_f32(y + i))); break; }
        case R_ATT: {                                        /* each frame looks at itself and the 11 before it, with relative positions */
            const int hd = E / J->H, S = t + 1 < 12 ? t + 1 : 12; const float qs = 1.0f / sqrtf((float)hd) / logf(2.0f), ks = logf(1.0f + expf(1.0f)) / logf(2.0f);
            for (int h = 0; h < J->H; h++) {
                float q[256], s[12]; for (int i = 0; i < hd; i++) q[i] = x[h * hd + i] * qs * J->w[i];
                for (int d = 0; d < S; d++) s[d] = 50.0f * tanhf((dotf(q, J->z + (size_t)(t - d) * E + h * hd, hd) * ks + dotf(q, J->rel + (size_t)d * E + h * hd, hd)) / 50.0f);
                enc_softmax(s, S); float *o = y + h * hd; memset(o, 0, 4 * (size_t)hd);
                for (int d = 0; d < S; d++) { const float *v = J->u + (size_t)(t - d) * E + h * hd; for (int i = 0; i < hd; i++) o[i] += s[d] * v[i]; }
            }
            break; }
        }
    }
}
static void rows(enc *e, rjob J, int T) { const double t0 = now(); J.T = T; pool_run(e->pool, row_worker, &J, T); e->t[2] += now() - t0; }
#define ROW(OP, Y, X, E_, ...) rows(e, (rjob){ .op = OP, .y = Y, .x = X, .E = E_, __VA_ARGS__ }, T)
static void cmul(enc *e, const cmat *c, const float *x, int T, float *y, float *tmp) {
    if (c->clamp) { ROW(R_CLAMP, tmp, x, c->m.n_in, .a = c->ilo, .b = c->ihi); x = tmp; }
    enc_mul(e, &c->m, x, T, y, (size_t)c->m.n_out); if (c->clamp) ROW(R_CLAMP, y, y, c->m.n_out, .a = c->olo, .b = c->ohi);
}

/* ---- pictures ---- */
int gme_picture(gemma_enc *G, const unsigned char *data, size_t len, int max_tokens, vis_embd *out) {
    enc *e = &G->e; const int P = G->uni_v ? 3 * G->ps : G->ps, al = 3 * G->ps, E = G->E, K = P * P * 3; double t0 = now(); int W, H, w0, h0;
    if (max_tokens <= 0) max_tokens = 280;
    max_tokens = max_tokens < 70 ? 70 : max_tokens > 1120 ? 1120 : max_tokens;
    unsigned char *im = vis_pixels(data, len, al, 70l * al * al, (long)max_tokens * al * al, &W, &H, &w0, &h0); if (!im) return -1;
    const int gw = W / P, gh = H / P; int T = gw * gh; if (gw > G->npos || gh > G->npos) { free(im); fprintf(stderr, "picture is too long and narrow\n"); return -1; }
    float *pt = enc_f((size_t)T * K), *x = enc_f((size_t)T * E); const float sc = G->uni_v ? 1 / 255.0f : 2 / 255.0f, of = G->uni_v ? 0 : -1;
    for (int t = 0; t < T; t++) for (int c = 0; c < 3; c++) for (int y = 0; y < P; y++) for (int i = 0; i < P; i++) pt[(size_t)t * K + (size_t)((c * P + y) * P + i)] = im[((size_t)(t / gw * P + y) * W + (size_t)(t % gw * P + i)) * 3 + c] * sc + of;
    free(im);
    if (G->uni_v) enc_rows(e, ENC_NORM, pt, pt, G->pn[0], G->pnb[0], T, K, 1e-5f);
    enc_mul(e, &G->patch, pt, T, x, (size_t)E); free(pt);
    if (G->uni_v) enc_rows(e, ENC_NORM, x, x, G->pn[1], G->pnb[1], T, E, 1e-5f);
    for (int t = 0; t < T; t++) { const float *a = G->pos + (size_t)(t % gw) * E, *b = G->pos + (size_t)(G->npos + t / gw) * E; float *r = x + (size_t)t * E; for (int i = 0; i < E; i++) r[i] += a[i] + b[i]; }
    int M = T; float *z = x;
    if (G->uni_v) enc_rows(e, ENC_NORM, x, x, G->pn[2], G->pnb[2], T, E, 1e-5f);
    else {
        const int hd = E / G->H, q4 = hd / 4, F = G->v[0].up.m.n_out; const size_t TE = (size_t)T * E; float *cs = enc_f((size_t)T * 2 * q4), *sn = enc_f((size_t)T * 2 * q4);
        for (int t = 0; t < T; t++) for (int s = 0; s < 2; s++) for (int i = 0; i < q4; i++) { const float a = (float)(s ? t / gw : t % gw) * powf(100.0f, -(float)i / (float)q4); cs[((size_t)t * 2 + s) * q4 + i] = cosf(a); sn[((size_t)t * 2 + s) * q4 + i] = sinf(a); }
        float *y = enc_f(TE), *tm = enc_f((size_t)T * F), *q = enc_f(3 * TE), *o = enc_f(TE), *f = enc_f((size_t)T * F), *u = enc_f((size_t)T * F); float one[256]; for (int i = 0; i < 256; i++) one[i] = 1;
        for (int l = 0; l < G->L; l++) {
            const vlay *L = &G->v[l]; ROW(R_RMS, y, x, E, .w = L->ln1); cmul(e, &L->q, y, T, q, tm); cmul(e, &L->k, y, T, q + TE, tm); cmul(e, &L->v, y, T, q + 2 * TE, tm);
            /* enc_attn divides by sqrt(head size), this model does not */
            ROW(R_HEADS, q, q, E, .H = G->H, .w = L->qn, .cs = cs, .sn = sn, .a = sqrtf((float)hd)); ROW(R_HEADS, q + TE, q + TE, E, .H = G->H, .w = L->kn, .cs = cs, .sn = sn, .a = 1); ROW(R_HEADS, q + 2 * TE, q + 2 * TE, E, .H = G->H, .w = one, .a = 1);
            enc_attn(e, q, q + TE, q + 2 * TE, T, T, G->H, hd, 0, NULL, o); cmul(e, &L->o, o, T, y, tm); ROW(R_ADD, x, y, E, .w = L->pan, .a = 1);
            ROW(R_RMS, y, x, E, .w = L->ln2); cmul(e, &L->up, y, T, u, tm); cmul(e, &L->gate, y, T, f, tm); ROW(R_GEGLU, f, f, F, .z = u); cmul(e, &L->down, f, T, y, tm); ROW(R_ADD, x, y, E, .w = L->pfn, .a = 1);
        }
        free(y); free(tm); free(q); free(o); free(f); free(u); free(cs); free(sn);
        const int ow = gw / 3, oh = gh / 3; M = ow * oh; z = enc_f((size_t)M * E); memset(z, 0, 4 * (size_t)M * E); const float k = sqrtf((float)E) / 9;
        for (int t = 0; t < T; t++) { float *r = z + (size_t)(t / gw / 3 * ow + t % gw / 3) * E; for (int i = 0; i < E; i++) r[i] += x[(size_t)t * E + i] * k; }
        if (G->sb && G->ss) for (int t = 0; t < M; t++) for (int i = 0; i < E; i++) z[(size_t)t * E + i] = (z[(size_t)t * E + i] - G->sb[i]) * G->ss[i];
        out->w = ow; out->h = oh; free(x);
    }
    if (G->uni_v) { out->w = gw; out->h = gh; }
    out->E = G->dim; out->rows = enc_f((size_t)M * G->dim); float *tm = enc_f((size_t)M * E); T = M; ROW(R_RMS, z, z, E, .w = NULL); cmul(e, &G->vmm, z, M, out->rows, tm); free(tm); free(z);
    madvise(G->g.map, G->g.size, MADV_DONTNEED); fprintf(stderr, "[picture %dx%d -> %dx%d, %d tokens, %.2f s]\n", w0, h0, W, H, M, now() - t0); return 0;
}

/* ---- sound ---- */
/* 3 x 3 convolution with stride 2 over x [T][F][C]; result [T2][F2][out], channel norm, ReLU */
static float *sub(enc *e, const emat *m, const float *nw, const float *x, int T, int F, int C, int *T2, int *F2) {
    const int t2 = (T - 1) / 2 + 1, f2 = (F - 1) / 2 + 1, O = m->n_out, n = t2 * f2; float *a = enc_f((size_t)n * 9 * C), *y = enc_f((size_t)n * O);
    for (int t = 0; t < t2; t++) for (int f = 0; f < f2; f++) for (int c = 0; c < C; c++) for (int j = 0; j < 3; j++) for (int i = 0; i < 3; i++) { const int s = 2 * t + j - 1, q = 2 * f + i - 1; a[(size_t)(t * f2 + f) * 9 * C + (size_t)((c * 3 + j) * 3 + i)] = s >= 0 && s < T && q >= 0 && q < F ? x[((size_t)s * F + q) * C + c] : 0; }
    enc_mul(e, m, a, n, y, (size_t)O); free(a); enc_rows(e, ENC_NORM, y, y, nw, NULL, n, O, 1e-6f); for (size_t i = 0; i < (size_t)n * O; i++) if (y[i] < 0) y[i] = 0;
    *T2 = t2; *F2 = f2; return y;
}
float *gme_sound(gemma_enc *G, const float *s, size_t n, int *Tout) {
    enc *e = &G->e; double t0 = now(); int T = 0; float *x; const int D = G->dim;
    if (!n) return NULL;
    if (G->uni_a) {                                          /* 40 ms of samples per row */
        const int K = G->amm.m.n_in; T = (int)((n + (size_t)K - 1) / (size_t)K); x = enc_f((size_t)T * K); memset(x, 0, 4 * (size_t)T * K); memcpy(x, s, 4 * n);
        float *o = enc_f((size_t)T * D), *tm = enc_f((size_t)T * K); ROW(R_RMS, x, x, K, .w = NULL); cmul(e, &G->amm, x, T, o, tm); free(tm); free(x); *Tout = T; return o;
    }
    int F; float *m = aud_mel_gemma(e, s, n, G->mel, &T); if (!m) return NULL;
    float *c = sub(e, &G->c0, G->cn0, m, T, G->mel, 1, &T, &F); free(m); m = sub(e, &G->c1, G->cn1, c, T, F, G->c0.n_out, &T, &F); free(c);
    const int E = G->AE, H = G->AH, FF = G->a[0].up[0].m.n_out; const size_t TE = (size_t)T * E; x = enc_f(TE); enc_mul(e, &G->ainp, m, T, x, (size_t)E); free(m);
    float *y = enc_f(2 * TE), *f = enc_f((size_t)T * FF), *tm = enc_f((size_t)T * FF), *q = enc_f(3 * TE), *o = enc_f(TE), *rel = enc_f((size_t)13 * E), *pe = enc_f((size_t)13 * E);
    for (int d = 0; d < 13; d++) for (int i = 0; i < E / 2; i++) { const float a = (float)d * expf(-(float)i * logf(10000.0f) / (float)(E / 2 - 1)); pe[(size_t)d * E + i] = sinf(a); pe[(size_t)d * E + E / 2 + i] = cosf(a); }
    for (int l = 0; l < G->AL; l++) {
        const alay *L = &G->a[l];
        for (int k = 0; k < 2; k++) {
            ROW(R_RMS, y, x, E, .w = L->fn[k]); cmul(e, &L->up[k], y, T, f, tm); ROW(R_SILU, f, f, FF, .a = 0); cmul(e, &L->down[k], f, T, y, tm); ROW(R_ADD, x, y, E, .w = L->fp[k], .a = 0.5f);
            if (k) break;
            ROW(R_RMS, y, x, E, .w = L->an); cmul(e, &L->q, y, T, q, tm); cmul(e, &L->k, y, T, q + TE, tm); cmul(e, &L->v, y, T, q + 2 * TE, tm); enc_mul(e, &L->rel, pe, 13, rel, (size_t)E);
            ROW(R_ATT, o, q, E, .H = H, .w = L->pds, .z = q + TE, .u = q + 2 * TE, .rel = rel); cmul(e, &L->o, o, T, y, tm); ROW(R_ADD, x, y, E, .w = L->ap, .a = 1);
            ROW(R_RMS, o, x, E, .w = L->cn); cmul(e, &L->pw1, o, T, y, tm); ROW(R_GLU, o, y, E, .a = 0); ROW(R_CONV, q, o, E, .w = L->cm, .z = L->dw); cmul(e, &L->pw2, q, T, y, tm); for (size_t i = 0; i < TE; i++) x[i] += y[i];
        }
        ROW(R_RMS, x, x, E, .w = L->ln);
    }
    const int O = G->aout.m.n_out; float *u = enc_f((size_t)T * O), *r = enc_f((size_t)T * D); cmul(e, &G->aout, x, T, u, tm); ROW(R_RMS, u, u, O, .w = NULL); cmul(e, &G->amm, u, T, r, tm);
    free(x); free(y); free(f); free(tm); free(q); free(o); free(rel); free(pe); free(u); madvise(G->g.map, G->g.size, MADV_DONTNEED);
    fprintf(stderr, "[sound %.1f s -> %d tokens, %.2f s]\n", (double)n / 16000, T, now() - t0); *Tout = T; return r;
}
#ifdef GME_TEST
#include "audio.h"
int main(int c, char **a) {   /* mmproj, picture or sound file, out, [threads] */
    gemma_enc *g = gme_load(a[1], c > 4 ? atoi(a[4]) : 6); if (!g) return 1; const char *x = strrchr(a[2], '.'); vis_embd v = { 0 };
    if (x && (!strcmp(x, ".wav") || !strcmp(x, ".mp3") || !strcmp(x, ".flac"))) { size_t n; float *s = aud_load(a[2], &n); if (!s) return 1; if (n > 480000) n = 480000; v.h = 1; v.E = g->dim; v.rows = gme_sound(g, s, n, &v.w); }
    else { FILE *f = fopen(a[2], "rb"); static unsigned char b[1 << 25]; const size_t n = f ? fread(b, 1, sizeof b, f) : 0; if (!n || gme_picture(g, b, n, 0, &v)) return 1; }
    FILE *f = fopen(a[3], "wb"); fwrite(v.rows, 4, (size_t)v.w * v.h * v.E, f); fclose(f); printf("%d %d %d\n", v.w, v.h, v.E); fprintf(stderr, "products %.2f, attention %.2f, rows %.2f s\n", g->e.t[0], g->e.t[1], g->e.t[2]); return 0;
}
#endif
