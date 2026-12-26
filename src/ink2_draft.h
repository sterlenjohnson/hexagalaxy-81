/* DSpark draft for Inkling 2 (included by ink2.c). Three dense layers read the
 * target's hidden states (inputs of visits 5, 23, 41 and the final norm) through
 * per-layer K/V projections and predict a whole block of masked positions at
 * once; a small gated head then adds a bias that depends on the previous drafted
 * token. prob[i] = the draft's own probability of its pick. Reference: llama.cpp src/models/dflash.cpp (Inkling2 path) and
 * build_dspark_markov_head in dspark.cpp. Proposals are greedy. */
typedef struct { mat q, k, v, out, kc, vc, gate, up, down; const float *cmix, *cnorm, *norm, *fnorm, *qn, *kn, *kcn; int swa; float16_t *K, *V; } dlayer;
typedef struct ink2_draft {
    gguf_file g; int nl, ff, block, win; dlayer L[8]; int tap[4];
    const float *mmix, *mnorm, *jb, *mask, *onorm, *tnorm, *w2b; mat joint, w1, w2; int rank;
    float *frnn; int frnn_pos[HIST]; float *cs; int inj;     /* positions < inj have context K/V */
    double t_inj, t_blk, t_head;
} ink2_draft;

static void rope(float *x, const float *cs, int D) {          /* pairs (i, i + D/2) */
    const int h = D / 2;
    for (int i = 0; i < h; i += 4) {
        float32x4x2_t r = vld2q_f32(cs + 2 * i); float32x4_t a = vld1q_f32(x + i), b = vld1q_f32(x + h + i);
        vst1q_f32(x + i, vfmsq_f32(vmulq_f32(a, r.val[0]), b, r.val[1])); vst1q_f32(x + h + i, vfmaq_f32(vmulq_f32(b, r.val[0]), a, r.val[1]));
    }
}
static void put_f16(float16_t *d, const float *s, int n) { for (int i = 0; i < n; i += 4) vst1_f16(d + i, vcvt_f16_f32(vld1q_f32(s + i))); }

int ink2_draft_load(ink2 *m, const char *path) {
    ink2 *t = calloc(1, sizeof *t); ink2_draft *d = calloc(1, sizeof *d);
    if (gguf_open(&t->g, path)) { free(t); free(d); return -1; }
    t->fd_g = open(path, O_RDONLY | O_CLOEXEC); gguf_file *g = &t->g;
    t->pk = m->pk; t->pool = m->pool; t->nth = m->nth;
    d->nl = (int)gguf_u64(g, "dflash.block_count", 0); d->block = (int)gguf_u64(g, "dflash.block_size", 8); d->win = (int)gguf_u64(g, "dflash.attention.sliding_window", 0);
    gguf_kv *tl = gguf_find_kv(g, "dflash.target_layers"), *pt = gguf_find_kv(g, "dflash.attention.sliding_window_pattern");
    if (!tl || tl->n != 4 || d->nl > 8 || (int)gguf_u64(g, "dflash.embedding_length", 0) != m->n_embd || !gguf_find(g, "joint_proj.weight")) { fprintf(stderr, "ink2: %s is not a matching DSpark draft\n", path); return -1; }
    for (int i = 0; i < 4; i++) d->tap[i] = ((const int32_t *)tl->data)[i];
    const double base = gguf_f32(g, "dflash.rope.freq_base", 1e6f);
    for (int i = 0; i < d->nl; i++) {
        dlayer *L = &d->L[i]; L->swa = pt && pt->data ? ((const uint8_t *)pt->data)[i] : 0;
        L->q = matf(t, i, "attn_q.weight", 0); L->k = matf(t, i, "attn_k.weight", 0); L->v = matf(t, i, "attn_v.weight", 0); L->out = matf(t, i, "attn_output.weight", 0); L->kc = matf(t, i, "attn_k_ctx.weight", 0); L->vc = matf(t, i, "attn_v_ctx.weight", 0);
        L->gate = matf(t, i, "ffn_gate.weight", 0); L->up = matf(t, i, "ffn_up.weight", 0); L->down = matf(t, i, "ffn_down.weight", 0); d->ff = L->up.n_out;
        L->cmix = vecf(t, i, "ctx_mix.weight", 1); L->cnorm = vecf(t, i, "ctx_norm.weight", 1); L->norm = vecf(t, i, "attn_norm.weight", 1); L->fnorm = vecf(t, i, "ffn_norm.weight", 1);
        L->qn = vecf(t, i, "attn_q_norm.weight", 1); L->kn = vecf(t, i, "attn_k_norm.weight", 1); L->kcn = vecf(t, i, "attn_k_ctx_norm.weight", 1);
        size_t kv = (size_t)m->n_ctx * m->n_kv * m->hd * 2; L->K = malloc(kv); L->V = malloc(kv);
    }
    d->mmix = vecf(t, -1, "markov_ctx_mix.weight", 1); d->mnorm = vecf(t, -1, "markov_ctx_norm.weight", 1); d->jb = vecf(t, -1, "joint_proj.bias", 1); d->mask = vecf(t, -1, "mask_embd.weight", 1);
    d->onorm = vecf(t, -1, "output_norm.weight", 1); d->tnorm = vecf(t, -1, "token_embd_norm.weight", 1); d->w2b = vecf(t, -1, "markov_w2.bias", 1);
    d->joint = matf(t, -1, "joint_proj.weight", 0);
    { const int spk = t->pk; t->pk = 0; d->w1 = matf(t, -1, "markov_w1.weight", 0); t->pk = spk; }
    d->w2 = matf(t, -1, "markov_w2.weight", 0); d->rank = d->w1.n_in;
    const int h = m->hd / 2; d->cs = malloc(sizeof(float) * (size_t)m->n_ctx * m->hd); d->frnn = calloc((size_t)HIST * m->n_embd, 4); for (int i = 0; i < HIST; i++) d->frnn_pos[i] = -1;
    for (int p = 0; p < m->n_ctx; p++) for (int i = 0; i < h; i++) { double a = p * pow(base, -2.0 * i / m->hd); d->cs[(size_t)p * m->hd + 2 * i] = (float)cos(a); d->cs[(size_t)p * m->hd + 2 * i + 1] = (float)sin(a); }
    close(t->fd_g); gguf_close(&t->g); free(t); m->dr = d; m->feat = malloc(sizeof(float) * 4 * (size_t)m->batch * m->n_embd);
    fprintf(stderr, "draft: %d layers, blocks of up to %d tokens\n", d->nl, d->block - 1);
    return 0;
}
/* called by ink2_eval with the input of every visit (visit n_slot = final norm) */
static void draft_tap(ink2 *m, int visit, const float *x, int T) {
    if (m->dr) for (int i = 0; i < 4; i++) if (m->dr->tap[i] == visit) memcpy(m->feat + (size_t)i * m->batch * m->n_embd, x, sizeof(float) * (size_t)T * m->n_embd);
}
/* store the context K/V of the first n tokens of the last ink2_eval call (the accepted ones) */
void ink2_draft_inject(ink2 *m, int pos, int n) {
    ink2_draft *d = m->dr; if (!d || n < 1) return;
    const int s32 = m->pk_h32, s16 = m->pk_h16, s256 = m->pk_h256;
    if (d->L[0].kc.p8i8) { m->pk_h32 = 1; m->pk_h16 = 0; m->pk_h256 = 0; }
    const int E = m->n_embd, D = m->hd, KV = m->n_kv; double t0 = now(); m->sused = 0;
    float *x = sgetf(m, (size_t)n * E), *k = sgetf(m, (size_t)n * KV * D), *v = sgetf(m, (size_t)n * KV * D); const size_t mark = m->sused;
    for (int il = -1; il < d->nl; il++) {
        const float *mx = il < 0 ? d->mmix : d->L[il].cmix, *nw = il < 0 ? d->mnorm : d->L[il].cnorm;
        for (int t = il < 0 && n > HIST ? n - HIST : 0; t < n; t++) {
            float *o = x + (size_t)t * E; const float *f = m->feat + (size_t)t * E; const size_t s = (size_t)m->batch * E;
            for (int j = 0; j < E; j++) o[j] = f[j] * mx[0] + f[j + s] * mx[1] + f[j + 2 * s] * mx[2] + f[j + 3 * s] * mx[3];
            rmsnorm(o, nw, o, E, m->eps);
            if (il < 0) { memcpy(d->frnn + (size_t)((pos + t) % HIST) * E, o, sizeof(float) * E); d->frnn_pos[(pos + t) % HIST] = pos + t; }
        }
        if (il < 0) continue;
        dlayer *L = &d->L[il]; m->sused = mark; act a = quantize(m, x, NULL, n, E); task tk[2] = { mk(m, &L->kc, &a, k), mk(m, &L->vc, &a, v) }; run_tasks(m, tk, 2);
        for (int t = 0; t < n; t++) for (int h = 0; h < KV; h++) {
            float *kh = k + ((size_t)t * KV + h) * D; const size_t o = ((size_t)h * m->n_ctx + pos + t) * D;
            rmsnorm(kh, L->kcn, kh, D, m->eps); rope(kh, d->cs + (size_t)(pos + t) * D, D); put_f16(L->K + o, kh, D); put_f16(L->V + o, v + ((size_t)t * KV + h) * D, D);
        }
    }
    d->inj = pos + n; d->t_inj += now() - t0;
    m->pk_h32 = s32; m->pk_h16 = s16; m->pk_h256 = s256;
}
typedef struct { ink2 *m; const dlayer *L; const float *q; float *o; int lo, hi, T; atomic_int next; } dajob;
__attribute__((target("fp16fml"))) static void datt_worker(void *a, int tid, int nt, int n) {
    (void)tid; (void)nt; (void)n;
    dajob *J = a; ink2 *m = J->m; const int D = m->hd, G = m->n_head / m->n_kv, cnt = J->hi - J->lo; int g; float *s = malloc(sizeof(float) * (size_t)(cnt + 4));
    while ((g = atomic_fetch_add(&J->next, 1)) < m->n_kv * J->T) {
        const int t = g / m->n_kv, kh = g % m->n_kv; const float16_t *K = J->L->K + ((size_t)kh * m->n_ctx + J->lo) * D, *V = J->L->V + ((size_t)kh * m->n_ctx + J->lo) * D;
        for (int h = kh * G; h < kh * G + G; h++) {
            const float *q = J->q + ((size_t)t * m->n_head + h) * D; float *o = J->o + ((size_t)t * m->n_head + h) * D, mx = -1e30f, sum = 0; float16_t qh[256]; put_f16(qh, q, D);
            for (int c = 0; c < cnt; c++) {
                const float16_t *k = K + (size_t)c * D; float32x4_t s0 = vdupq_n_f32(0), s1 = s0;
                for (int i = 0; i < D; i += 8) { float16x8_t kk = vld1q_f16(k + i), qq = vld1q_f16(qh + i); s0 = vfmlalq_low_f16(s0, kk, qq); s1 = vfmlalq_high_f16(s1, kk, qq); }
                s[c] = vaddvq_f32(vaddq_f32(s0, s1)) / sqrtf((float)D); if (s[c] > mx) mx = s[c];
            }
            for (int c = 0; c < cnt; c++) sum += s[c] = expf(s[c] - mx);
            memset(o, 0, sizeof(float) * D);
            for (int c = 0; c < cnt; c++) { const float w = s[c] / sum; if (w < 1e-7f) continue; const float16_t *v = V + (size_t)c * D; for (int i = 0; i < D; i += 4) vst1q_f32(o + i, vfmaq_n_f32(vld1q_f32(o + i), vcvt_f32_f16(vld1_f16(v + i)), w)); }
        }
    }
    free(s);
}
/* propose n tokens after `last`, which sits at position pos (not evaluated by the target yet) */
int ink2_draft_propose(ink2 *m, int last, int pos, int n, int *out, float *prob) {
    ink2_draft *d = m->dr; const int E = m->n_embd, D = m->hd, H = m->n_head, KV = m->n_kv;
    if (!d || pos < 1 || d->frnn_pos[(pos - 1) % HIST] != pos - 1 || d->inj < pos) return 0;
    if (n > d->block - 1) n = d->block - 1;
    if (pos + n + 1 > m->n_ctx) n = m->n_ctx - pos - 1;
    if (n < 1) return 0;
    double t0 = now(); const int T = n + 1; m->sused = 0; float *x = sgetf(m, (size_t)T * E);
    const int s32 = m->pk_h32, s16 = m->pk_h16, s256 = m->pk_h256;
    if (d->L[0].q.p8i8) { m->pk_h32 = 1; m->pk_h16 = 0; m->pk_h256 = 0; }
    q4_dequant_row(m->embd_t, m->embd + (size_t)last * q4_row_bytes(m->embd_t, (uint64_t)E), x, (uint64_t)E); rmsnorm(x, d->tnorm, x, E, m->eps);
    memcpy(x + E, d->mask, sizeof(float) * (size_t)n * E);
    const size_t mark = m->sused;
    for (int il = 0; il < d->nl; il++) {
        dlayer *L = &d->L[il]; m->sused = mark;
        float *y = sgetf(m, (size_t)T * E), *q = sgetf(m, (size_t)T * H * D), *k = sgetf(m, (size_t)T * KV * D), *v = sgetf(m, (size_t)T * KV * D), *o = sgetf(m, (size_t)T * H * D), *g = sgetf(m, (size_t)T * d->ff), *u = sgetf(m, (size_t)T * d->ff);
        for (int t = 0; t < T; t++) rmsnorm(x + (size_t)t * E, L->norm, y + (size_t)t * E, E, m->eps);
        act a = quantize(m, y, NULL, T, E); task tk[3] = { mk(m, &L->q, &a, q), mk(m, &L->k, &a, k), mk(m, &L->v, &a, v) }; run_tasks(m, tk, 3);
        for (int t = 0; t < T; t++) {
            const float *cs = d->cs + (size_t)(pos + t) * D;
            for (int h = 0; h < H; h++) { float *qh = q + ((size_t)t * H + h) * D; rmsnorm(qh, L->qn, qh, D, m->eps); rope(qh, cs, D); }
            for (int h = 0; h < KV; h++) { float *kh = k + ((size_t)t * KV + h) * D; const size_t p = ((size_t)h * m->n_ctx + pos + t) * D; rmsnorm(kh, L->kn, kh, D, m->eps); rope(kh, cs, D); put_f16(L->K + p, kh, D); put_f16(L->V + p, v + ((size_t)t * KV + h) * D, D); }
        }
        dajob j = { m, L, q, o, L->swa && pos >= d->win ? pos - d->win + 1 : 0, pos + T, T, 0 }; pool_run(m->pool, datt_worker, &j, m->nth);
        a = quantize(m, o, NULL, T, H * D); tk[0] = mk(m, &L->out, &a, y); run_tasks(m, tk, 1);
        for (size_t i = 0; i < (size_t)T * E; i++) x[i] += y[i];
        for (int t = 0; t < T; t++) rmsnorm(x + (size_t)t * E, L->fnorm, y + (size_t)t * E, E, m->eps);
        a = quantize(m, y, NULL, T, E); tk[0] = mk(m, &L->gate, &a, g); tk[1] = mk(m, &L->up, &a, u); run_tasks(m, tk, 2);
        for (size_t i = 0; i < (size_t)T * d->ff; i += 4) { float32x4_t z = vld1q_f32(g + i); vst1q_f32(g + i, vmulq_f32(vmulq_f32(z, vsigm(z)), vld1q_f32(u + i))); }
        a = quantize(m, g, NULL, T, d->ff); tk[0] = mk(m, &L->down, &a, y); run_tasks(m, tk, 1);
        for (size_t i = 0; i < (size_t)T * E; i++) x[i] += y[i];
    }
    double t1 = now(); d->t_blk += t1 - t0;
    m->sused = mark; const int R = d->rank, V = m->n_vocab;
    float *h = sgetf(m, (size_t)n * E), *base = sgetf(m, (size_t)n * V), *bias = sgetf(m, V), *in = sgetf(m, 2 * R + 2 * E), *jo = sgetf(m, 3 * R), *mk_ = sgetf(m, R), *st = sgetf(m, R);
    for (int i = 0; i < n; i++) rmsnorm(x + (size_t)(i + 1) * E, d->onorm, h + (size_t)i * E, E, m->eps);
    m->pk_h32 = s32; m->pk_h16 = s16; m->pk_h256 = s256;
    act a = quantize(m, h, NULL, n, E); task tb = mk(m, &m->head, &a, base); tb.n_out = V; tb.y_ldc = (size_t)V; for (int i = 0; i < n; i++) tb.ys[i] = base + (size_t)i * V;
    run_tasks(m, &tb, 1); memset(st, 0, sizeof(float) * R);
    if (d->joint.p8i8) { m->pk_h32 = 1; m->pk_h16 = 0; m->pk_h256 = 0; }
    const size_t mk2 = m->sused; int prev = last;
    for (int i = 0; i < n; i++) {
        m->sused = mk2; memcpy(in, st, sizeof(float) * R); q4_dequant_row(d->w1.type, d->w1.w + (size_t)prev * d->w1.rb, in + R, (uint64_t)R);
        memcpy(in + 2 * R, h + (size_t)i * E, sizeof(float) * E); memcpy(in + 2 * R + E, d->frnn + (size_t)((pos - 1) % HIST) * E, sizeof(float) * E);
        a = quantize(m, in, NULL, 1, 2 * R + 2 * E); tb = mk(m, &d->joint, &a, jo); run_tasks(m, &tb, 1);
        for (int j = 0; j < R; j++) { float gt = 1.0f / (1.0f + expf(-(jo[j] + d->jb[j]))), c = tanhf(jo[R + j] + d->jb[R + j]); st[j] = c + gt * (st[j] - c); mk_[j] = tanhf(jo[2 * R + j] + d->jb[2 * R + j]); }
        if (d->w2.p8 || d->w2.p8i8) a = quantize(m, mk_, NULL, 1, R);
        else { const int spk = m->pk; m->pk = 1; m->pk_h32 = 0; m->pk_h16 = 0; a = quantize(m, mk_, NULL, 1, R); m->pk = spk; if (d->joint.p8i8) m->pk_h32 = 1; else m->pk_h16 = 1; }
        tb = mk(m, &d->w2, &a, bias); run_tasks(m, &tb, 1);
        const float *b = base + (size_t)i * V; int bi = 0; float bv = -1e30f;
        int j = 0; float32x4_t vmax = vdupq_n_f32(-1e30f);
        for (; j + 4 <= V; j += 4) vmax = vmaxq_f32(vmax, vaddq_f32(vaddq_f32(vld1q_f32(b + j), vld1q_f32(bias + j)), vld1q_f32(d->w2b + j)));
        float mx4 = vmaxvq_f32(vmax);
        for (int k = 0; k < j; k += 4) {
            float32x4_t v = vaddq_f32(vaddq_f32(vld1q_f32(b + k), vld1q_f32(bias + k)), vld1q_f32(d->w2b + k));
            if (vmaxvq_f32(v) >= mx4) {
                for (int l = 0; l < 4; l++) { float z = b[k + l] + bias[k + l] + d->w2b[k + l]; if (z > bv) { bv = z; bi = k + l; } }
                break;
            }
        }
        for (; j < V; j++) { float z = b[j] + bias[j] + d->w2b[j]; if (z > bv) { bv = z; bi = j; } }
        out[i] = prev = bi;
        if (prob) {                                           /* softmax of the soft-capped logits; terms below e^-20 dropped */
            const float cap = m->cap > 0 ? m->cap : 1e9f, top = cap * tanhf(bv / cap), thr = bv - 24.0f; float sum = 0;
            int k = 0;
            for (; k + 4 <= V; k += 4) {
                float32x4_t z = vaddq_f32(vaddq_f32(vld1q_f32(b + k), vld1q_f32(bias + k)), vld1q_f32(d->w2b + k));
                if (vmaxvq_f32(z) <= thr) continue;
                float z4[4]; vst1q_f32(z4, z);
                for (int l = 0; l < 4; l++) if (z4[l] > thr) { float y = cap * tanhf(z4[l] / cap) - top; if (y > -20.0f) sum += expf(y); }
            }
            for (; k < V; k++) { float z = b[k] + bias[k] + d->w2b[k]; if (z > thr) { z = cap * tanhf(z / cap) - top; if (z > -20.0f) sum += expf(z); } }
            prob[i] = 1.0f / sum;
        }
    }
    m->pk_h32 = s32; m->pk_h16 = s16; m->pk_h256 = s256;
    d->t_head += now() - t1; return n;
}
