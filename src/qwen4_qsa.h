/*
 * qwen4_qsa.h - QSA sparse attention (2026-12-25), included by qwen4.c.
 *
 * The full-attention layers were trained to attend to at most top_k = 2048
 * keys plus a short tail. Keys are grouped in blocks of kpool = 4 consecutive
 * positions. Per layer a small indexer (reference: llama.cpp
 * models/qwen4exp.cpp build_qsa_sel / build_qsa_mask) picks the blocks:
 *   block key  = rope(rmsnorm(mean of the 4 raw k_idx rows), first position)
 *   token query= rope(rmsnorm(q_idx)) for 4 heads of 128
 *   score      = sum over heads of max(0, q.k) / sqrt(128)
 * A token at position p sees the complete blocks (p+1)/4, keeps the best 512,
 * and always keeps the (p+1)%4 cells of the incomplete tail. Up to p = 2050
 * every block is kept, so the dense paths are exact there and stay in use.
 *
 * Attention over the kept cells runs in fixed 16-block chunks whose partial
 * sums are merged in order (as attn_split_worker), so a token's result does
 * not depend on the batch it is evaluated in: decode, MTP verify and prefill
 * agree. FOLD8_QSA_SPARSE=0 keeps dense attention at any length.
 */
#define QS_KP 4
#define QS_RING 4096             /* raw rows kept per layer; >= batch cap + KP */
#define QS_CB 16                 /* blocks per chunk */
#define QS_SUB 16                /* tokens per sub-batch */
#define QS_SCB 1024              /* blocks per scoring task */

static int qs_first_sparse(const qwen4_model *m) {   /* first position that drops a block */
    return m->idx_on ? (m->idx_topb + 1) * QS_KP - 1 : INT32_MAX;
}

static void qs_init(qwen4_model *m) {
    q4_cfg *c = &m->c;
    gguf_file *g = &m->g;
    m->idx_on = 0;
    m->idx_h = (int)gguf_u64(g, "qwen4exp.attention.indexer.head_count", 0);
    m->idx_d = (int)gguf_u64(g, "qwen4exp.attention.indexer.key_length", 0);
    int topk = (int)gguf_u64(g, "qwen4exp.attention.indexer.top_k", 0);
    if (c->n_ctx <= 2048 || !q4_env_flag("FOLD8_QSA_SPARSE", 1)) return;
    const char *why = NULL;
    gguf_kv *cr = gguf_find_kv(g, "qwen4exp.attention.compress_ratios");
    if (m->idx_h < 1 || m->idx_h > 8 || m->idx_d < c->n_rot || m->idx_d > 256 || (m->idx_d & 15) ||
        topk < QS_KP || topk % QS_KP || c->head_dim > 256 || (c->head_dim & 15) ||
        c->n_head / c->n_head_kv > 16 || m->batch_cap + QS_KP > QS_RING || !m->B.res || !cr)
        why = "unsupported indexer shape";
    for (int il = 0; !why && il < Q4_MAX_LAYERS && il <= c->n_layer; il++) {
        q4_layer *L = &m->L[il];
        if (L->is_recr || L->full_slot < 0 || !L->attn_q) continue;
        int64_t r = 0;
        char nm[96];
        const char *part[4] = { "q_proj", "k_proj", "q_norm", "k_norm" };
        gguf_tensor **dst[4] = { &L->idx_q, &L->idx_k, &L->idx_qn, &L->idx_kn };
        if (kv_i64(cr, (uint64_t)il, &r) != 0 || r != QS_KP) { why = "compress ratio is not 4"; break; }
        for (int i = 0; i < 4; i++) {
            snprintf(nm, sizeof(nm), "blk.%d.indexer.%s.weight", il, part[i]);
            *dst[i] = gguf_find(g, nm);
            if (!*dst[i]) why = "indexer tensors missing";
        }
    }
    if (why) {
        fprintf(stderr, "qwen4: ctx %d: no sparse attention (%s), dense over the full context\n", c->n_ctx, why);
        return;
    }
    m->idx_topb = topk / QS_KP;
    m->idx_raw = (float *)xcalloc((size_t)m->n_full * QS_RING * m->idx_d, 4);
    m->idx_pool = (float *)xcalloc((size_t)m->n_full * (c->n_ctx / QS_KP + 1) * m->idx_d, 4);
    m->idx_on = m->idx_raw && m->idx_pool;
    fprintf(stderr, "qwen4: QSA sparse attention past %d tokens (best %d blocks of %d keys, index %.1f MiB)\n",
            qs_first_sparse(m), m->idx_topb, QS_KP,
            (double)m->n_full * (QS_RING + (double)c->n_ctx / QS_KP) * m->idx_d * 4 / 1048576.0);
}

static float *qs_buf(float **p, size_t *cap, size_t need) {
    if (*cap < need) {
        free(*p);
        *p = (float *)malloc(need * sizeof(float));
        if (!*p) abort();
        *cap = need;
    }
    return *p;
}

/* store the raw index keys of T rows and pool the blocks they complete */
static void qs_store_keys(qwen4_model *m, q4_layer *L, const int *pos, int T, const float *x) {
    static float *kr; static size_t kr_cap;
    const int d = m->idx_d;
    qs_buf(&kr, &kr_cap, (size_t)T * d);
    matmul(m, L->idx_k->type, L->idx_k->data, m->c.n_embd, (uint64_t)d, x, NULL, T, kr);
    float *raw = m->idx_raw + (size_t)L->full_slot * QS_RING * d;
    float *pool = m->idx_pool + (size_t)L->full_slot * (m->c.n_ctx / QS_KP + 1) * d;
    for (int t = 0; t < T; t++) {
        int p = pos[t];
        memcpy(raw + (size_t)(p % QS_RING) * d, kr + (size_t)t * d, (size_t)d * sizeof(float));
        if (p % QS_KP != QS_KP - 1) continue;
        int b = p / QS_KP;
        float *o = pool + (size_t)b * d;
        for (int i = 0; i < d; i++) {
            float s = 0;
            for (int k = 0; k < QS_KP; k++) s += raw[(size_t)((b * QS_KP + k) % QS_RING) * d + i];
            o[i] = s * (1.0f / QS_KP);
        }
        rmsnorm_f(o, (const float *)L->idx_kn->data, o, d, m->c.rms_eps);
        rope_vec(m, o, b * QS_KP);
    }
}

typedef struct {
    qwen4_model *m;
    q4_layer *L;
    int T, pos0, mode;
    const float *iq;             /* [T][idx_h][idx_d] */
    float *score; int nbmax;     /* [T][nbmax] */
    int *sel;                    /* [T][topb] kept blocks, ascending */
    const float *q, *gate;       /* [T][n_head][head_dim] */
    float *out, *part;           /* part: [T][n_head][ns][hd+2] */
    int ns, nst;
    _Atomic int next;
} qs_job;

/* k-th largest of a[0..n) (k >= 1), a is reordered */
static float qs_kth(float *a, int n, int k) {
    int lo = 0, hi = n - 1, t = k - 1;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        float x = a[lo], y = a[mid], z = a[hi];
        float pv = x > y ? (y > z ? y : (x > z ? z : x)) : (x > z ? x : (y > z ? z : y));
        int i = lo, j = hi;
        while (i <= j) {
            while (a[i] > pv) i++;
            while (a[j] < pv) j--;
            if (i <= j) { float s = a[i]; a[i] = a[j]; a[j] = s; i++; j--; }
        }
        if (t <= j) hi = j; else if (t >= i) lo = i; else break;
    }
    return a[t];
}

static void qs_score(qs_job *j, int t, int b0, int b1) {
    qwen4_model *m = j->m;
    const int d = m->idx_d, H = m->idx_h;
    const float *pool = m->idx_pool + (size_t)j->L->full_slot * (m->c.n_ctx / QS_KP + 1) * d;
    const float *q = j->iq + (size_t)t * H * d;
    float *s = j->score + (size_t)t * j->nbmax;
    const float32x4_t z = vdupq_n_f32(0);
    for (int b = b0; b < b1; b++) {
        const float *k = pool + (size_t)b * d;
        float tot = 0;
        for (int h = 0; h < H; h++) {
            const float *qh = q + (size_t)h * d;
            float32x4_t a0 = z, a1 = z, a2 = z, a3 = z;
            for (int i = 0; i < d; i += 16) {
                a0 = vfmaq_f32(a0, vld1q_f32(qh + i), vld1q_f32(k + i));
                a1 = vfmaq_f32(a1, vld1q_f32(qh + i + 4), vld1q_f32(k + i + 4));
                a2 = vfmaq_f32(a2, vld1q_f32(qh + i + 8), vld1q_f32(k + i + 8));
                a3 = vfmaq_f32(a3, vld1q_f32(qh + i + 12), vld1q_f32(k + i + 12));
            }
            float v = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
            if (v > 0) tot += v;
        }
        s[b] = tot;   /* the 1/sqrt(d) factor does not change the order */
    }
}

/* the topb best of the token's nb blocks; equal scores keep the latest */
static void qs_select(qs_job *j, int t) {
    static __thread float *tmp; static __thread size_t cap;
    const int nb = (j->pos0 + t + 1) / QS_KP, k = j->m->idx_topb;
    const float *s = j->score + (size_t)t * j->nbmax;
    int *sel = j->sel + (size_t)t * k;
    qs_buf(&tmp, &cap, (size_t)nb);
    memcpy(tmp, s, (size_t)nb * sizeof(float));
    float th = qs_kth(tmp, nb, k);
    int above = 0;
    for (int b = 0; b < nb; b++) above += s[b] > th;
    int ties = k - above, n = k;
    for (int b = nb - 1; b >= 0; b--) {
        if (s[b] > th) sel[--n] = b;
        else if (s[b] == th && ties > 0) { ties--; sel[--n] = b; }
    }
}

/* one chunk of one kv head: per query head [max, sum, unnormalized PV] */
static void qs_attend(qs_job *j, int t, int kvh, int ci) {
    qwen4_model *m = j->m;
    q4_cfg *c = &m->c;
    const int hd = c->head_dim, ps = hd + 2, group = c->n_head / c->n_head_kv;
    const float scale = 1.0f / sqrtf((float)hd);
    const size_t rb = m->kv_row_bytes, pstr = (size_t)c->n_head_kv * rb;
    const size_t base = (size_t)j->L->full_slot * c->n_ctx * pstr + (size_t)kvh * rb;
    const int pos = j->pos0 + t;
    float *pp = j->part + ((size_t)(t * c->n_head + kvh * group) * j->ns + ci) * ps;
    int cell[QS_CB * QS_KP], n = 0;
    if (ci < j->ns - 1) {
        const int *sel = j->sel + (size_t)t * m->idx_topb;
        int b1 = (ci + 1) * QS_CB < m->idx_topb ? (ci + 1) * QS_CB : m->idx_topb;
        for (int b = ci * QS_CB; b < b1; b++)
            for (int k = 0; k < QS_KP; k++) cell[n++] = sel[b] * QS_KP + k;
    } else {
        for (int p = (pos + 1) / QS_KP * QS_KP; p <= pos; p++) cell[n++] = p;
    }
    if (!n) {
        for (int a = 0; a < group; a++) { float *q = pp + (size_t)a * j->ns * ps; q[0] = -FLT_MAX; q[1] = 0; }
        return;
    }
    const float *qs[16];
    for (int a = 0; a < group; a++) qs[a] = j->q + ((size_t)t * c->n_head + kvh * group + a) * hd;
    float sc[16][QS_CB * QS_KP];
    float kt[QS_KP][256];
    int v = 0;
    for (; v + QS_KP <= n; v += QS_KP) {     /* a block is 4 consecutive rows */
        const uint8_t *kb = m->kv_k + base + (size_t)cell[v] * pstr;
        if (m->kv_type != Q4_KV_F32 && m->kv_type != Q4_KV_F16)
            for (int k = 0; k < QS_KP; k++) q4_kv_dequant_vec(m->kv_type, kb + (size_t)k * pstr, kt[k], hd);
        for (int a0 = 0; a0 < group; a0 += 4) {
            int nq = group - a0 < 4 ? group - a0 : 4;
            float o[16];
            if (m->kv_type == Q4_KV_F32) attn_dots_4k_fma((const float *)kb, pstr / 4, qs + a0, nq, hd, o);
            else if (m->kv_type == Q4_KV_F16) attn_dots_4k_f16((const float16_t *)kb, pstr / 2, qs + a0, nq, hd, o);
            else attn_dots_4k_fma(kt[0], 256, qs + a0, nq, hd, o);
            for (int a = 0; a < nq; a++)
                for (int k = 0; k < 4; k++) sc[a0 + a][v + k] = o[a * 4 + k] * scale;
        }
    }
    for (; v < n; v++) {
        q4_kv_dequant_vec(m->kv_type, m->kv_k + base + (size_t)cell[v] * pstr, kt[0], hd);
        for (int a = 0; a < group; a++) sc[a][v] = attn_dot1(kt[0], qs[a], hd) * scale;
    }
    for (int a = 0; a < group; a++) {
        float mx = -FLT_MAX, sum = 0;
        for (int i = 0; i < n; i++) if (sc[a][i] > mx) mx = sc[a][i];
        for (int i = n; i & 3; i++) sc[a][i] = -FLT_MAX;     /* pad the last vector */
        float32x4_t vs = vdupq_n_f32(0), vm = vdupq_n_f32(mx);
        for (int i = 0; i < n; i += 4) {
            float32x4_t e = vexpf4(vmaxq_f32(vsubq_f32(vld1q_f32(sc[a] + i), vm), vdupq_n_f32(-80.0f)));
            vst1q_f32(sc[a] + i, e);
        }
        int i = 0;
        for (; i + 4 <= n; i += 4) vs = vaddq_f32(vs, vld1q_f32(sc[a] + i));
        sum = vaddvq_f32(vs);
        for (; i < n; i++) sum += sc[a][i];
        float *q = pp + (size_t)a * j->ns * ps;
        q[0] = mx; q[1] = sum;
        memset(q + 2, 0, (size_t)hd * sizeof(float));
    }
    /* PV: 4 rows at a time into the 256-float accumulators (all in L1) */
    float vt[QS_KP][256];
    for (v = 0; v < n; v += QS_KP) {
        int nr = n - v < QS_KP ? n - v : QS_KP;
        const float *r[QS_KP];
        for (int k = 0; k < QS_KP; k++) {
            if (k >= nr) { memset(vt[k], 0, (size_t)hd * sizeof(float)); r[k] = vt[k]; continue; }
            const uint8_t *vb = m->kv_v + base + (size_t)cell[v + k] * pstr;
            if (m->kv_type == Q4_KV_F32) r[k] = (const float *)vb;
            else { q4_kv_dequant_vec(m->kv_type, vb, vt[k], hd); r[k] = vt[k]; }
        }
        for (int a = 0; a < group; a++) {
            float *o = pp + (size_t)a * j->ns * ps + 2;
            float w0 = sc[a][v], w1 = nr > 1 ? sc[a][v + 1] : 0, w2 = nr > 2 ? sc[a][v + 2] : 0, w3 = nr > 3 ? sc[a][v + 3] : 0;
            for (int i = 0; i < hd; i += 8) {
                float32x4_t x = vld1q_f32(o + i), y = vld1q_f32(o + i + 4);
                x = vfmaq_n_f32(x, vld1q_f32(r[0] + i), w0); y = vfmaq_n_f32(y, vld1q_f32(r[0] + i + 4), w0);
                x = vfmaq_n_f32(x, vld1q_f32(r[1] + i), w1); y = vfmaq_n_f32(y, vld1q_f32(r[1] + i + 4), w1);
                x = vfmaq_n_f32(x, vld1q_f32(r[2] + i), w2); y = vfmaq_n_f32(y, vld1q_f32(r[2] + i + 4), w2);
                x = vfmaq_n_f32(x, vld1q_f32(r[3] + i), w3); y = vfmaq_n_f32(y, vld1q_f32(r[3] + i + 4), w3);
                vst1q_f32(o + i, x); vst1q_f32(o + i + 4, y);
            }
        }
    }
}

static void qs_worker(void *arg, int tid, int nt, int n) {
    (void)tid; (void)nt;
    qs_job *j = (qs_job *)arg;
    q4_cfg *c = &j->m->c;
    for (;;) {
        int k = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed);
        if (k >= n) break;
        if (j->mode == 0) {
            int t = k / j->nst, b0 = k % j->nst * QS_SCB, nb = (j->pos0 + t + 1) / QS_KP;
            if (b0 < nb) qs_score(j, t, b0, b0 + QS_SCB < nb ? b0 + QS_SCB : nb);
        } else if (j->mode == 1) {
            qs_select(j, k);
        } else if (j->mode == 2) {
            int r = k % (c->n_head_kv * j->ns);
            qs_attend(j, k / (c->n_head_kv * j->ns), r / j->ns, r % j->ns);
        } else {
            attn_batch_job bj = { j->m, j->L, 1, 0, j->q, j->gate + (size_t)k * c->n_head * c->head_dim,
                                  j->out + (size_t)k * c->n_head * c->head_dim, NULL };
            attn_split_job sg = { &bj, 0, 0, j->ns, 0,
                                  j->part + (size_t)k * c->n_head * j->ns * (c->head_dim + 2) };
            attn_split_merge(&sg);
        }
    }
}
static void qs_run(qs_job *j, int mode, int n) {
    j->mode = mode;
    atomic_store_explicit(&j->next, 0, memory_order_relaxed);
    if (j->m->pool && pool_size(j->m->pool) > 1 && n > 1) pool_run(j->m->pool, qs_worker, j, n);
    else qs_worker(j, 0, 1, n);
}

static FILE *qs_dump_f(void) {
    static FILE *f; static int init;
    if (!init) { const char *p = getenv("FOLD8_QSA_DUMP"); init = 1; f = p && *p ? fopen(p, "wb") : NULL; }
    return f;
}

/* ---- prefill attention on SME (2026-12-28) ----
 * The kept cells of neighbouring tokens overlap, so 32 tokens x 8 heads go
 * through one 512-key chunk of packed keys and values at a time (it stays in
 * the L2) instead of every token fetching its own 2048 rows. Panels of 32 keys
 * that none of 4 tokens attends to are skipped. Dense causal attention is the
 * same with every key up to the token's position. f16 operands, f32 sums.
 * FOLD8_SME_ATTN=<min T> (default 32, 0 = off). */
#define SA_TG 8                  /* tiles of 4 tokens per task */
typedef struct {
    qwen4_model *m; q4_layer *L;
    int T, pos0, keys, np, mode;
    const int *sel;              /* [T][topb] kept blocks, ascending; NULL = dense */
    const float *q, *gate; float *out;
    uint16_t *kp, *vp; float *ks, *vmax; sme_attn_state *st;
    float vscale;
    _Atomic int next;
} sa_job;

static int sa_on(const qwen4_model *m, int T) {
    static int mt = -1;
    if (mt < 0) mt = q4_env_int("FOLD8_SME_ATTN", 32);
    int smt; uint32_t sty;
    const q4_cfg *c = &m->c;
    return mt > 0 && T >= mt && !q4_in_verify && c->n_head == 8 * c->n_head_kv && c->head_dim % 32 == 0 &&
           c->head_dim <= SA_HD && sme_cfg(&smt, &sty);
}

static void sa_rows(sa_job *j, const uint8_t *cache, int kvh, int pan, float (*tmp)[SA_HD], const float **r) {
    qwen4_model *m = j->m;
    const size_t rb = m->kv_row_bytes, pstr = (size_t)m->c.n_head_kv * rb;
    const uint8_t *base = cache + (size_t)j->L->full_slot * m->c.n_ctx * pstr + (size_t)kvh * rb;
    for (int i = 0; i < SA_PAN; i++) {
        int k = pan * SA_PAN + i;
        const uint8_t *b = base + (size_t)k * pstr;
        if (k >= j->keys) r[i] = NULL;
        else if (m->kv_type == Q4_KV_F32) r[i] = (const float *)b;
        else { q4_kv_dequant_vec(m->kv_type, b, tmp[i], m->c.head_dim); r[i] = tmp[i]; }
    }
}

static void sa_group(sa_job *j, sme_attn_state *st, int g, int kvh) {
    qwen4_model *m = j->m;
    const int hd = m->c.head_dim, H = m->c.n_head, topb = m->idx_topb, t0 = g * SA_TG * 4;
    const int nt = j->T - t0 < SA_TG * 4 ? j->T - t0 : SA_TG * 4, tiles = (nt + 3) / 4;
    const size_t pe = SA_PANEL_ELEMS(hd);
    const uint16_t *kp = j->kp + (size_t)kvh * j->np * pe, *vp = j->vp + (size_t)kvh * j->np * pe;
    const float *ks = j->ks + (size_t)kvh * j->np * SA_PAN, scale = 1.0f / sqrtf((float)hd);
    int cur[SA_TG * 4] = {0};
    for (int i = 0; i < tiles; i++) {
        const float *r[SA_ROWS];
        for (int a = 0; a < SA_ROWS; a++)
            r[a] = i * 4 + a / 8 < nt ? j->q + ((size_t)(t0 + i * 4 + a / 8) * H + kvh * 8 + a % 8) * hd : NULL;
        sme_attn_begin(&st[i], r, hd);
    }
    for (int p0 = 0; p0 < j->np; p0 += SA_CHUNK) {
        const int k0 = p0 * SA_PAN, k1 = k0 + SA_CHUNK * SA_PAN;
        for (int i = 0; i < tiles; i++) {
            uint8_t mk[SA_CHUNK * SA_PAN] = {0};
            for (int a = 0; a < 4 && i * 4 + a < nt; a++) {
                const int t = t0 + i * 4 + a, end = j->pos0 + t + 1;   /* cells 0..end-1 exist */
                const uint8_t bit = (uint8_t)(1 << a);
                int from = 0;
                if (j->sel) {
                    const int *sel = j->sel + (size_t)t * topb;
                    int *c = &cur[i * 4 + a];
                    for (; *c < topb && sel[*c] * QS_KP < k1; ++*c)
                        for (int k = 0; k < QS_KP; k++) mk[sel[*c] * QS_KP + k - k0] |= bit;
                    from = end / QS_KP * QS_KP;                        /* the incomplete tail */
                }
                for (int k = from > k0 ? from : k0; k < end && k < k1; k++) mk[k - k0] |= bit;
            }
            int pan[SA_CHUNK], n = 0;
            for (int p = 0; p < SA_CHUNK && p0 + p < j->np; p++) {
                if (!vmaxvq_u8(vorrq_u8(vld1q_u8(mk + p * SA_PAN), vld1q_u8(mk + p * SA_PAN + 16)))) continue;
                if (n != p) memcpy(mk + n * SA_PAN, mk + p * SA_PAN, SA_PAN);
                pan[n++] = p0 + p;
            }
            if (n) sme_attn_chunk(&st[i], hd, kp, ks, vp, pan, n, mk, scale, 1.0f / j->vscale);
        }
    }
    for (int t = 0; t < nt; t++)
        for (int a = 0; a < 8; a++) {
            const sme_attn_state *s = &st[t / 4];
            const int r = t % 4 * 8 + a;
            const size_t o = ((size_t)(t0 + t) * H + kvh * 8 + a) * hd;
            const float inv = 1.0f / s->sum[r];
            for (int d = 0; d < hd; d += 4)
                vst1q_f32(j->out + o + d, vmulq_f32(vmulq_n_f32(vld1q_f32(s->acc + (size_t)r * hd + d), inv),
                                                    vsigmoid4(vld1q_f32(j->gate + o + d))));
        }
}

static void sa_worker(void *arg, int tid, int nt, int n) {
    (void)nt;
    sa_job *j = (sa_job *)arg;
    const int hd = j->m->c.head_dim, kv = j->m->c.n_head_kv;
    const size_t pe = SA_PANEL_ELEMS(hd);
    for (;;) {
        int k = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed);
        if (k >= n) break;
        if (j->mode == 2) { sa_group(j, j->st + (size_t)tid * SA_TG, k / kv, k % kv); continue; }
        const int h = k / j->np, p = k % j->np;
        float tmp[SA_PAN][SA_HD]; const float *r[SA_PAN];
        if (j->mode == 0) {
            sa_rows(j, j->m->kv_k, h, p, tmp, r);
            sme_attn_pack_k(r, hd, j->kp + (size_t)k * pe, j->ks + (size_t)k * SA_PAN);
        }
        sa_rows(j, j->m->kv_v, h, p, tmp, r);
        if (j->mode == 0) {
            float32x4_t x = vdupq_n_f32(0);
            for (int i = 0; i < SA_PAN; i++) for (int d = 0; r[i] && d < hd; d += 4) x = vmaxq_f32(x, vabsq_f32(vld1q_f32(r[i] + d)));
            j->vmax[k] = vmaxvq_f32(x);
        } else sme_attn_pack_v(r, hd, j->vscale, j->vp + (size_t)k * pe);
    }
}

static void sa_attention(qwen4_model *m, q4_layer *L, int pos0, int T, const int *sel,
                         const float *q, const float *gate, float *out) {
    static float *kb, *vb, *ks, *vm; static size_t kc, vc, sc, mc;
    static sme_attn_state *st; static int st_cap;
    const int kv = m->c.n_head_kv, keys = pos0 + T, np = (keys + SA_PAN - 1) / SA_PAN;
    const int nth = m->pool ? pool_size(m->pool) : 1;
    const int need_th = m->pool ? pool_max_size(m->pool) : 1;
    const int want = need_th > nth ? need_th : nth;
    const size_t pan = (size_t)kv * np;
    if (want > st_cap) {
        sme_attn_state *nst = (sme_attn_state *)realloc(st, (size_t)want * SA_TG * sizeof(*st));
        if (!nst) abort();
        st = nst; st_cap = want;
    }
    sa_job j = { .m = m, .L = L, .T = T, .pos0 = pos0, .keys = keys, .np = np, .sel = sel, .q = q, .gate = gate,
                 .out = out, .st = st };
    j.kp = (uint16_t *)qs_buf(&kb, &kc, pan * SA_PANEL_ELEMS(m->c.head_dim) / 2);
    j.vp = (uint16_t *)qs_buf(&vb, &vc, pan * SA_PANEL_ELEMS(m->c.head_dim) / 2);
    j.ks = qs_buf(&ks, &sc, pan * SA_PAN);
    j.vmax = qs_buf(&vm, &mc, pan);
    const int tasks[3] = { (int)pan, (int)pan, (T + SA_TG * 4 - 1) / (SA_TG * 4) * kv };
    for (j.mode = 0; j.mode < 3; j.mode++) {
        if (j.mode == 1) {
            float x = 0;
            for (size_t i = 0; i < pan; i++) if (j.vmax[i] > x) x = j.vmax[i];
            j.vscale = x > 0 && isfinite(x) ? ldexpf(1.0f, 13 - ilogbf(x)) : 1.0f;
        }
        atomic_store_explicit(&j.next, 0, memory_order_relaxed);
        if (nth > 1 && tasks[j.mode] > 1) pool_run(m->pool, sa_worker, &j, tasks[j.mode]);
        else sa_worker(&j, 0, 1, tasks[j.mode]);
    }
}

/* sparse attention for T tokens at pos0.. (all >= qs_first_sparse); x is the
 * layer input, q/gate the normed and rotated queries and the output gates */
static void qs_attention(qwen4_model *m, q4_layer *L, int pos0, int T, const float *x,
                         const float *q, const float *gate, float *out) {
    static float *iq, *score, *part; static size_t iq_cap, sc_cap, pt_cap;
    static int *sel;
    q4_cfg *c = &m->c;
    const int d = m->idx_d, H = m->idx_h;
    const size_t nd = (size_t)c->n_head * c->head_dim;
    const int ns = (m->idx_topb + QS_CB - 1) / QS_CB + 1;
    qs_buf(&iq, &iq_cap, (size_t)T * H * d);
    matmul(m, L->idx_q->type, L->idx_q->data, c->n_embd, (uint64_t)H * d, x, NULL, T, iq);
    for (int t = 0; t < T; t++)
        for (int h = 0; h < H; h++) {
            float *v = iq + ((size_t)t * H + h) * d;
            rmsnorm_f(v, (const float *)L->idx_qn->data, v, d, c->rms_eps);
            rope_vec(m, v, pos0 + t);
        }
    const int sme = sa_on(m, T);
    if (sme || !sel) {   /* SME keeps the choices of all T tokens, else one sub-batch at a time */
        static int cap;
        const int want = sme ? T : QS_SUB;
        if (want > cap) { free(sel); sel = (int *)malloc((size_t)want * m->idx_topb * sizeof(int)); if (!sel) abort(); cap = want; }
    }
    for (int o = 0; o < T; o += QS_SUB) {
        int n = T - o < QS_SUB ? T - o : QS_SUB;
        int nb = (pos0 + o + n) / QS_KP;
        qs_job j = { .m = m, .L = L, .T = n, .pos0 = pos0 + o, .iq = iq + (size_t)o * H * d, .nbmax = nb,
                     .sel = sel + (sme ? (size_t)o * m->idx_topb : 0), .q = q + (size_t)o * nd, .gate = gate + (size_t)o * nd,
                     .out = out + (size_t)o * nd, .ns = ns, .nst = (nb + QS_SCB - 1) / QS_SCB };
        j.score = qs_buf(&score, &sc_cap, (size_t)n * nb);
        if (!sme) j.part = qs_buf(&part, &pt_cap, (size_t)n * c->n_head * ns * (c->head_dim + 2));
        qs_run(&j, 0, n * j.nst);
        qs_run(&j, 1, n);
        if (qs_dump_f()) {   /* FOLD8_QSA_DUMP=<file>: layer slot, position, nb, scores, kept blocks */
            const int t = n - 1, hdr[4] = { L->full_slot, pos0 + o + t, (pos0 + o + n) / QS_KP, m->idx_topb };
            fwrite(hdr, 4, 4, qs_dump_f());
            fwrite(j.score + (size_t)t * nb, 4, (size_t)hdr[2], qs_dump_f());
            fwrite(j.sel + (size_t)t * m->idx_topb, 4, (size_t)m->idx_topb, qs_dump_f());
        }
        if (sme) continue;
        qs_run(&j, 2, n * c->n_head_kv * ns);
        qs_run(&j, 3, n);
    }
    PF_LAP(PFS_QSA_SEL);
    if (sme) sa_attention(m, L, pos0, T, sel, q, gate, out);
}
