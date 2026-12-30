/* Picture encoders. Both are vision transformers whose 2 x 2 neighbouring patches are joined
 * into one token for the language model, so the patches are kept in that order from the start. */
#include "vision.h"
#include "enc.h"
#include "third_party/wuffs/wuffs-image.h"
typedef struct { emat q, k, v, qkv, o, up, down; const float *ln1, *ln1b, *ln2, *ln2b, *ls1, *ls2; } vlayer;
struct vision { gguf_file g; enc e; int qwen, E, H, F, L, ps, dim, npos; float eps, mean[3], std[3]; vlayer *l; const float *pos, *pre, *preb, *post, *postb, *cls, *clspos; emat patch, m1, m2; float *pw; };

static const float *fv(vision *v, const char *n, int need) {
    gguf_tensor *t = gguf_find(&v->g, n); if (!t) { if (need) { fprintf(stderr, "picture encoder: missing %s\n", n); exit(1); } return NULL; }
    if (t->type != Q4_T_F32) { fprintf(stderr, "picture encoder: %s is not F32\n", n); exit(1); } return t->data;
}
static emat em(vision *v, const char *p) {
    char b[96]; snprintf(b, sizeof b, "%s.weight", p); gguf_tensor *t = gguf_find(&v->g, b); if (!t) { fprintf(stderr, "picture encoder: missing %s\n", b); exit(1); }
    snprintf(b, sizeof b, "%s.bias", p); return (emat){ t->type, t->data, (int)t->dims[0], (int)t->dims[1], fv(v, b, 0) };
}
vision *vis_load(const char *path, int threads) {
    vision *v = calloc(1, sizeof *v); if (gguf_open(&v->g, path)) { fprintf(stderr, "cannot open %s\n", path); free(v); return NULL; }
    gguf_file *g = &v->g; const char *p = gguf_str(g, "clip.projector_type", NULL); if (!p) p = gguf_str(g, "clip.vision.projector_type", "?");
    if (!strcmp(p, "qwen3vl_merger")) v->qwen = 1; else if (strcmp(p, "inkling2v")) { fprintf(stderr, "%s: unsupported picture encoder '%s'\n", path, p); gguf_close(g); free(v); return NULL; }
    v->E = (int)gguf_u64(g, "clip.vision.embedding_length", 0); v->H = (int)gguf_u64(g, "clip.vision.attention.head_count", 1); v->F = (int)gguf_u64(g, "clip.vision.feed_forward_length", 0); v->L = (int)gguf_u64(g, "clip.vision.block_count", 0);
    v->ps = (int)gguf_u64(g, "clip.vision.patch_size", 16); v->dim = (int)gguf_u64(g, "clip.vision.projection_dim", 0); v->eps = gguf_f32(g, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    for (int c = 0; c < 3; c++) v->mean[c] = v->std[c] = 0.5f;
    gguf_kv *ds = gguf_find_kv(g, "clip.vision.is_deepstack_layers"); if (ds && ds->data) for (uint64_t i = 0; i < ds->n; i++) if (((uint8_t *)ds->data)[i]) { fprintf(stderr, "%s: deepstack layers are not supported\n", path); gguf_close(g); free(v); return NULL; }
    enc_init(&v->e, threads); v->l = calloc((size_t)v->L, sizeof *v->l); char b[96];
    for (int i = 0; i < v->L; i++) {
        vlayer *l = &v->l[i];
#define N(s) (snprintf(b, sizeof b, "v.blk.%d." s, i), b)
        if (v->qwen) l->qkv = em(v, N("attn_qkv")); else { l->q = em(v, N("attn_q")); l->k = em(v, N("attn_k")); l->v = em(v, N("attn_v")); }
        l->o = em(v, N("attn_out")); l->up = em(v, N("ffn_up")); l->down = em(v, N("ffn_down")); l->ln1 = fv(v, N("ln1.weight"), 1); l->ln1b = fv(v, N("ln1.bias"), 0); l->ln2 = fv(v, N("ln2.weight"), 1); l->ln2b = fv(v, N("ln2.bias"), 0); l->ls1 = fv(v, N("ls1.weight"), 0); l->ls2 = fv(v, N("ls2.weight"), 0);
    }
    v->pre = fv(v, "v.pre_ln.weight", 0); v->preb = fv(v, "v.pre_ln.bias", 0); v->post = fv(v, "v.post_ln.weight", 0); v->postb = fv(v, "v.post_ln.bias", 0); v->pos = fv(v, "v.position_embd.weight", 1); v->npos = (int)lround(sqrt((double)gguf_find(g, "v.position_embd.weight")->dims[1]));
    if (!v->qwen) { v->cls = fv(v, "v.class_embd", 1); v->clspos = fv(v, "v.class_position_embd.weight", 1); }
    v->m1 = em(v, v->qwen ? "mm.0" : "mm.1"); v->m2 = em(v, "mm.2");
    /* a still picture is two equal frames: the two frame kernels add up */
    const int K = v->ps * v->ps * 3; const float *p0 = fv(v, "v.patch_embd.weight", 1), *p1 = v->qwen ? fv(v, "v.patch_embd.weight.1", 1) : NULL; v->pw = enc_f((size_t)K * v->E);
    for (size_t i = 0; i < (size_t)K * v->E; i++) v->pw[i] = p0[i] + (p1 ? p1[i] : 0);
    v->patch = (emat){ Q4_T_F32, (const uint8_t *)v->pw, K, v->E, fv(v, "v.patch_embd.bias", 0) }; return v;
}
void vis_free(vision *v) { if (!v) return; enc_free(&v->e); free(v->pw); free(v->l); gguf_close(&v->g); free(v); }
int vis_dim(const vision *v) { return v->dim; }

/* ---- pixels ---- */
/* orientation tag of a JPEG (1..8), 1 when there is none: phones store photos sideways */
static int exif_orient(const unsigned char *d, size_t n) {
    if (n < 4 || d[0] != 0xFF || d[1] != 0xD8) return 1;
    for (size_t p = 2; p + 4 <= n && d[p] == 0xFF && d[p + 1] != 0xDA;) {
        size_t l = (size_t)d[p + 2] << 8 | d[p + 3]; if (l < 2 || p + 2 + l > n) return 1;
        if (d[p + 1] == 0xE1 && l >= 16 && !memcmp(d + p + 4, "Exif\0\0", 6)) {
            const unsigned char *t = d + p + 10; const size_t m = l - 8; const int le = t[0] == 'I';
#define U16(o) (le ? (unsigned)t[o] | (unsigned)t[(o) + 1] << 8 : (unsigned)t[o] << 8 | (unsigned)t[(o) + 1])
            const size_t i = le ? (size_t)t[4] | (size_t)t[5] << 8 | (size_t)t[6] << 16 | (size_t)t[7] << 24 : (size_t)t[4] << 24 | (size_t)t[5] << 16 | (size_t)t[6] << 8 | t[7];
            if (i + 2 > m) return 1;
            for (size_t k = 0, c = U16(i); k < c && i + 2 + 12 * (k + 1) <= m; k++) { const size_t o = i + 2 + 12 * k; if (U16(o) == 0x112) { const unsigned r = U16(o + 8); return r >= 1 && r <= 8 ? (int)r : 1; } }
            return 1;
        }
        p += 2 + l;
    }
    return 1;
}
static unsigned char *turn(unsigned char *s, int *w, int *h, int o) {
    if (o < 2) return s;
    const int W = *w, H = *h, sw = o >= 5, nw = sw ? H : W, nh = sw ? W : H; unsigned char *d = enc_alloc((size_t)nw * nh * 3);
    for (int y = 0; y < nh; y++) for (int x = 0; x < nw; x++) {
        int sx = x, sy = y;
        switch (o) { case 2: sx = W - 1 - x; break; case 3: sx = W - 1 - x; sy = H - 1 - y; break; case 4: sy = H - 1 - y; break; case 5: sx = y; sy = x; break; case 6: sx = y; sy = H - 1 - x; break; case 7: sx = W - 1 - y; sy = H - 1 - x; break; case 8: sx = W - 1 - y; sy = x; break; }
        memcpy(d + ((size_t)y * nw + x) * 3, s + ((size_t)sy * W + sx) * 3, 3);
    }
    *w = nw; *h = nh; return d;
}
/* bicubic (a = -0.5) with the filter widened when shrinking, 8-bit between the two passes: as Pillow */
static double cubic(double x) { x = fabs(x); return x < 1 ? (1.5 * x - 2.5) * x * x + 1 : x < 2 ? (((x - 5) * x + 8) * x - 4) * -0.5 : 0; }
static unsigned char *resize1(const unsigned char *s, int w, int h, int nw) {   /* horizontal pass; result transposed: [nw][h] */
    unsigned char *d = enc_alloc((size_t)nw * h * 3); const double sc = (double)w / nw, f = sc < 1 ? 1 : sc, sup = 2 * f; float *k = enc_f((size_t)(2 * ceil(sup) + 3));
    for (int x = 0; x < nw; x++) {
        const double c = (x + 0.5) * sc; int a = (int)(c - sup + 0.5), b = (int)(c + sup + 0.5); if (a < 0) a = 0; if (b > w) b = w; double sum = 0;
        for (int i = a; i < b; i++) sum += cubic((i - c + 0.5) / f);
        for (int i = a; i < b; i++) k[i - a] = (float)(cubic((i - c + 0.5) / f) / sum);
        for (int y = 0; y < h; y++) for (int q = 0; q < 3; q++) { float t = 0.5f; const unsigned char *p = s + ((size_t)y * w + a) * 3 + q; for (int i = 0; i < b - a; i++) t += k[i] * p[3 * i]; d[((size_t)x * h + y) * 3 + q] = t < 0 ? 0 : t > 255 ? 255 : (unsigned char)t; }
    }
    free(k); return d;
}
static unsigned char *resize(const unsigned char *s, int w, int h, int nw, int nh) { unsigned char *a = resize1(s, w, h, nw), *b = resize1(a, h, nw, nh); free(a); return b; }
static int up(int n, int a) { return (n + a - 1) / a * a; }
static void fit(int w, int h, int al, long minp, long maxp, int even, int *W, int *H) {
    if (al < 1) al = 1;
    if (w < 1) w = 1;
    if (h < 1) h = 1;
    *W = (int)(even ? nearbyint((double)w / al) : round((double)w / al)) * al;
    *H = (int)(even ? nearbyint((double)h / al) : round((double)h / al)) * al;
    if (*W < al) *W = al;
    if (*H < al) *H = al;
    if ((long)*W * *H > maxp) {
        /* Compute shrink factor from the clamped dimensions so extreme aspect
         * ratios (e.g. 1x25000) cannot yield b < 1 and expand instead of shrinking. */
        const double b = sqrt(((double)*W * (double)*H) / (double)maxp);
        *H = (int)floor((double)*H / b / al) * al;
        *W = (int)floor((double)*W / b / al) * al;
        if (*W < al) *W = al;
        if (*H < al) *H = al;
        /* If clamping one side to `al` still exceeds `maxp`, clamp the other side. */
        if ((long)*W * *H > maxp) {
            if (*W >= *H) { *W = (int)(maxp / *H / al) * al; if (*W < al) *W = al; }
            else { *H = (int)(maxp / *W / al) * al; if (*H < al) *H = al; }
        }
    } else if (minp > 0 && (long)*W * *H < minp) {
        const double b = sqrt((double)minp / ((double)*W * (double)*H));
        *H = (int)ceil((double)*H * b / al) * al;
        *W = (int)ceil((double)*W * b / al) * al;
        if ((long)*W * *H > maxp) {
            if (*W >= *H) { *W = (int)(maxp / *H / al) * al; if (*W < al) *W = al; }
            else { *H = (int)(maxp / *W / al) * al; if (*H < al) *H = al; }
        }
    }
}

/* ---- encoder ---- */
static int encode(vision *v, unsigned char *px, int w, int h, int max_tokens, vis_embd *out) {
    if (w <= 0 || h <= 0 || w > 32768 || h > 32768) return -1;
    const int al = 2 * v->ps, E = v->E, K = v->ps * v->ps * 3, hd = E / v->H; const long area = (long)al * al; int W, H; unsigned char *rs = NULL; double t0 = now();
    if (max_tokens <= 0) max_tokens = 576;
    if (max_tokens > 4096) max_tokens = 4096;
    if (v->qwen) { fit(w, h, al, 8 * area, max_tokens * area, 1, &W, &H); if (W != w || H != h) rs = resize(px, w, h, W, H); }
    else { W = w; H = h; if ((long)up(w, al) * up(h, al) > max_tokens * area) { fit(w, h, al, 0, max_tokens * area, 0, &W, &H); rs = resize(px, w, h, W, H); } }
    const unsigned char *im = rs ? rs : px; const int iw = W, ih = H; W = up(W, al); H = up(H, al);       /* Inkling pads instead of resizing small pictures */
    const int gw = W / v->ps, gh = H / v->ps, np = gw * gh, c0 = v->qwen ? 0 : 1, T = np + c0; if (gw / 2 > 4096 || gh / 2 > 4096) return -1;
    int *gx = malloc(sizeof(int) * (size_t)np), *gy = malloc(sizeof(int) * (size_t)np), n = 0;
    for (int y = 0; y < gh; y += 2) for (int x = 0; x < gw; x += 2) for (int d = 0; d < 4; d++) { gx[n] = x + (d & 1); gy[n++] = y + (d >> 1); }
    float *pt = enc_f((size_t)np * K), *x = enc_f((size_t)T * E);
    for (int i = 0; i < np; i++) for (int c = 0; c < 3; c++) for (int yy = 0; yy < v->ps; yy++) for (int xx = 0; xx < v->ps; xx++) {
        const int X = gx[i] * v->ps + xx, Y = gy[i] * v->ps + yy; const float q = X < iw && Y < ih ? im[((size_t)Y * iw + X) * 3 + c] : -1.0f;
        pt[(size_t)i * K + (size_t)((c * v->ps + yy) * v->ps + xx)] = (q / 255.0f - v->mean[c]) / v->std[c];
    }
    free(rs); enc_mul(&v->e, &v->patch, pt, np, x + (size_t)c0 * E, (size_t)E); free(pt);
    if (c0) for (int i = 0; i < E; i++) x[i] = v->cls[i] + v->clspos[i];
    /* learned positions of an N x N grid, interpolated */
    const int N = v->npos;
    for (int i = 0; i < np; i++) {
        float fx, fy; if (gw == N && gh == N) { fx = gx[i]; fy = gy[i]; } else if (v->qwen) { fx = gw > 1 ? (float)gx[i] * (N - 1) / (gw - 1) : 0; fy = gh > 1 ? (float)gy[i] * (N - 1) / (gh - 1) : 0; } else { fx = (gx[i] + 0.5f) * N / gw - 0.5f; fy = (gy[i] + 0.5f) * N / gh - 0.5f; }
        int x0 = (int)floorf(fx), y0 = (int)floorf(fy), x1 = x0 + 1, y1 = y0 + 1; float dx = fx - x0, dy = fy - y0;
#define CL(a) ((a) < 0 ? 0 : (a) > N - 1 ? N - 1 : (a))
        x0 = CL(x0); x1 = CL(x1); y0 = CL(y0); y1 = CL(y1); const float *a = v->pos + (size_t)(y0 * N + x0) * E, *b = v->pos + (size_t)(y0 * N + x1) * E, *c = v->pos + (size_t)(y1 * N + x0) * E, *d = v->pos + (size_t)(y1 * N + x1) * E; float *o = x + (size_t)(i + c0) * E;
        for (int k = 0; k < E; k++) o[k] += (1 - dy) * ((1 - dx) * a[k] + dx * b[k]) + dy * ((1 - dx) * c[k] + dx * d[k]);
    }
    /* rotary positions: half of the pairs turn with one coordinate, half with the other */
    const int h2 = hd / 2, q4 = hd / 4; float *rc = enc_f((size_t)T * h2), *rsn = enc_f((size_t)T * h2);
    for (int t = 0; t < T; t++) for (int k = 0; k < q4; k++) {
        const float f = powf(10000.0f, -(float)k / q4); const int i = t - c0; const float a = v->qwen ? gy[i] : i < 0 ? 0 : gx[i] + 1, b = v->qwen ? gx[i] : i < 0 ? 0 : gy[i] + 1;
        rc[(size_t)t * h2 + k] = cosf(a * f); rsn[(size_t)t * h2 + k] = sinf(a * f); rc[(size_t)t * h2 + k + q4] = cosf(b * f); rsn[(size_t)t * h2 + k + q4] = sinf(b * f);
    }
    free(gx); free(gy); erope ro = { rc, rsn, !v->qwen };
    float *y = enc_f((size_t)T * E), *q = enc_f((size_t)T * 3 * E), *o = enc_f((size_t)T * E), *f = enc_f((size_t)T * v->F); double t1 = now();
    if (v->pre) enc_rows(&v->e, ENC_NORM, x, x, v->pre, v->preb, T, E, v->eps);
    const int act = v->qwen ? ENC_GELU : ENC_GELU_ERF; const size_t TE = (size_t)T * E;
    for (int i = 0; i < v->L; i++) {
        vlayer *l = &v->l[i]; enc_rows(&v->e, ENC_NORM, y, x, l->ln1, l->ln1b, T, E, v->eps);
        if (v->qwen) { enc_mul(&v->e, &l->qkv, y, T, f, (size_t)3 * E); for (int t = 0; t < T; t++) for (int k = 0; k < 3; k++) memcpy(q + (size_t)k * TE + (size_t)t * E, f + ((size_t)t * 3 + k) * E, 4 * (size_t)E); }
        else { enc_mul(&v->e, &l->q, y, T, q, (size_t)E); enc_mul(&v->e, &l->k, y, T, q + TE, (size_t)E); enc_mul(&v->e, &l->v, y, T, q + 2 * TE, (size_t)E); }
        enc_attn(&v->e, q, q + TE, q + 2 * TE, T, T, v->H, hd, 0, &ro, o); enc_mul(&v->e, &l->o, o, T, y, (size_t)E); enc_rows(&v->e, ENC_ADD, x, y, l->ls1, NULL, T, E, 0);
        enc_rows(&v->e, ENC_NORM, y, x, l->ln2, l->ln2b, T, E, v->eps); enc_mul(&v->e, &l->up, y, T, f, (size_t)v->F); enc_rows(&v->e, act, f, f, NULL, NULL, T, v->F, 0); enc_mul(&v->e, &l->down, f, T, y, (size_t)E); enc_rows(&v->e, ENC_ADD, x, y, l->ls2, NULL, T, E, 0);
    }
    if (v->post) enc_rows(&v->e, ENC_NORM, x, x, v->post, v->postb, T, E, v->eps);
    free(f); free(q); free(o); free(y); free(rc); free(rsn);
    out->w = gw / 2; out->h = gh / 2; out->E = v->dim; const int M = np / 4; float *u = enc_f((size_t)M * v->m1.n_out); out->rows = enc_f((size_t)M * v->dim);
    enc_mul(&v->e, &v->m1, x + (size_t)c0 * E, M, u, (size_t)v->m1.n_out); enc_rows(&v->e, act, u, u, NULL, NULL, M, v->m1.n_out, 0); enc_mul(&v->e, &v->m2, u, M, out->rows, (size_t)v->dim); free(u); free(x);
    madvise(v->g.map, v->g.size, MADV_DONTNEED);
    fprintf(stderr, "[picture %dx%d -> %dx%d, %d tokens, %.2f s (%.2f s prepare)]\n", w, h, iw, ih, M, now() - t0, t1 - t0); return 0;
}
int vis_encode_mem(vision *v, const unsigned char *d, size_t len, int max_tokens, vis_embd *out) {
    int w, h; unsigned char *p = wuffs_image_load_rgb_from_memory(d, len, &w, &h); if (!p) { fprintf(stderr, "cannot decode the picture (JPEG, PNG, GIF, BMP and PPM work)\n"); return -1; }
    unsigned char *t = turn(p, &w, &h, exif_orient(d, len)); int r = encode(v, t, w, h, max_tokens, out); if (t != p) free(t); wuffs_image_free(p); return r;
}
unsigned char *vis_pixels(const unsigned char *d, size_t len, int al, long minp, long maxp, int *W, int *H, int *w0, int *h0) {
    int w, h; unsigned char *p = wuffs_image_load_rgb_from_memory(d, len, &w, &h); if (!p) { fprintf(stderr, "cannot decode the picture (JPEG, PNG, GIF, BMP and PPM work)\n"); return NULL; }
    if (w <= 0 || h <= 0 || w > 32768 || h > 32768) { wuffs_image_free(p); return NULL; }
    unsigned char *t = turn(p, &w, &h, exif_orient(d, len)); fit(w, h, al, minp, maxp, 0, W, H); *w0 = w; *h0 = h; unsigned char *r = resize(t, w, h, *W, *H); if (t != p) free(t); wuffs_image_free(p); return r;
}
int vis_encode_file(vision *v, const char *path, int max_tokens, vis_embd *out) {
    FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", path); return -1; }
    fseek(f, 0, SEEK_END); long n = ftell(f); rewind(f);
    if (n <= 0 || n > (256L << 20)) { fclose(f); return -1; }
    unsigned char *b = malloc((size_t)n); if (!b) { fclose(f); return -1; }
    int r = fread(b, 1, (size_t)n, f) == (size_t)n ? vis_encode_mem(v, b, (size_t)n, max_tokens, out) : -1;
    fclose(f); free(b); return r;
}
#ifdef VIS_TEST
int main(int c, char **a) { vision *v = vis_load(a[1], c > 5 ? atoi(a[5]) : 6); vis_embd e; if (!v || vis_encode_file(v, a[2], c > 4 ? atoi(a[4]) : 0, &e)) return 1; if (c > 4) (void)0; FILE *f = fopen(a[3], "wb"); fwrite(e.rows, 4, (size_t)e.w * e.h * e.E, f); fclose(f); printf("%d %d %d\n", e.w, e.h, e.E); return 0; }
#endif
