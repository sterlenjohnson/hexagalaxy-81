/* The models behind the interface of engine.h */
#include "engine.h"
#include "gemma.h"
#include "media.h"
#include "qwen4.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int argmax(const float *l, int n) { int b = 0; for (int i = 1; i < n; i++) if (l[i] > l[b]) b = i; return b; }

/* ---------- Qwen4: recurrent state, so going back needs a checkpoint ---------- */
typedef struct { qwen4_model *m; float *row0; } q4e;
static int q4_read(engine *e, const int *ids, int n, int pos) {
    q4e *q = e->m; if (!pos) qwen4_reset(q->m);
    qwen4_mtp_context(q->m, e->spec);
    return qwen4_eval(q->m, ids, n, pos) ? 0 : -1;
}
static int q4_sample(engine *e, sampler *s, const int *hist, int pos) { qwen4_model *m = ((q4e *)e->m)->m; return qwen4_sample(m, qwen4_logits(m), s, hist, pos); }
/* Guessing is exact for sampling too: every token is drawn from its own row of the check (one
 * random number per token, as without guesses), and the guess is kept only when the draw equals it. */
static int q4_step(engine *e, sampler *s, int *hist, int pos, int room, int *done) {
    q4e *q = e->m; qwen4_model *m = q->m;
    if (e->spec && room > 1 && pos + 2 < e->n_ctx) {
        float *dl = qwen4_mtp_draft(m, hist[pos], qwen4_mtp_h(m), pos);
        if (dl) {
            const int guess = argmax(dl, e->n_vocab);
            hist[pos + 1] = guess;
            qwen4_spec_snapshot(m);
            qwen4_eval_verify(m, hist + pos, 2, pos, q->row0);
            const int a = qwen4_sample(m, q->row0, s, hist, pos + 1);
            if (a != guess) { qwen4_spec_reject(m, hist[pos]); hist[pos + 1] = a; *done = pos + 1; return 1; }
            *done = pos + 2;
            if (engine_stops(e, a)) return 1;
            hist[pos + 2] = qwen4_sample(m, qwen4_logits(m), s, hist, pos + 2);
            return 2;
        }
        e->spec = 0;
    }
    float *l = qwen4_eval(m, hist + pos, 1, pos); if (!l) return -1;
    *done = pos + 1; hist[pos + 1] = qwen4_sample(m, l, s, hist, pos + 1);
    return 1;
}
static int q4_back(engine *e, int from, int to) { (void)e; return from == to; }
static int q4_save(engine *e, void **ck, int pos) { return qwen4_ckpt_save(((q4e *)e->m)->m, (qwen4_ckpt **)ck, pos); }
static int q4_load(engine *e, void *ck) { return qwen4_ckpt_load(((q4e *)e->m)->m, ck) < 0 ? -1 : 0; }
static void q4_drop(void *ck) { qwen4_ckpt_free(ck); }
void engine_qwen4(engine *e, qwen4_model *m, int spec) {
    static q4e q; const tokenizer *t = qwen4_tokenizer(m);
    q.m = m; q.row0 = malloc(sizeof(float) * (size_t)qwen4_n_vocab(m));
    *e = (engine){ .m = &q, .fmt = { .kind = CHAT_QWEN, .tok = t }, .arch = "qwen4exp", .kv_type = qwen4_kv_type_name(m), .kv_bytes = qwen4_kv_bytes(m),
        .n_ctx = qwen4_n_ctx(m), .n_vocab = qwen4_n_vocab(m), .spec = spec && qwen4_spec_ok(m), .eos = { t->id_im_end, t->id_eot }, .n_eos = 2,
        .read = q4_read, .sample = q4_sample, .step = q4_step, .back = q4_back, .save = q4_save, .load = q4_load, .drop = q4_drop };
}

/* ---------- models whose state is addressed by position: guesses of any length are checked in one pass ---------- */
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int env_n(const char *k, int d) { const char *v = getenv(k); return v && *v ? atoi(v) : d; }
static int token_named(const tokenizer *t, const char *w) { for (int i = 0; i < t->n_vocab; i++) if (!strcmp(t->tokens[i], w)) return i; return -1; }
/* repetition is judged on the last 64 tokens */
static int pick(engine *e, float *logits, sampler *s, const int *hist, int pos) {
    static qwen_model vm; vm.c.n_vocab = e->n_vocab;          /* qwen_sample reads only the vocabulary size */
    const int n = pos < 64 ? pos : 64; return qwen_sample(&vm, logits, s, hist + pos - n, n);
}
static void fresh_counts(engine *e) { e->steps = e->guessed = 0; e->draft_s = 0; memset(e->accepted, 0, sizeof e->accepted); }
/* ch[0..T) was evaluated at pos, ch[1..] are guesses: choose from every row as long as the guesses hold */
static int choose(engine *e, sampler *s, int *hist, int pos, const int *ch, int T, float *rows, int *done) {
    int n = 0;
    for (;;) {
        const int id = pick(e, rows + (size_t)n * (size_t)e->n_vocab, s, hist, pos + n + 1); hist[pos + ++n] = id;
        if (n >= T || id != ch[n] || engine_stops(e, id)) break;
    }
    e->steps++; e->guessed += T - 1; e->accepted[n - 1]++; *done = pos + n;
    return n;
}

/* ---------- Gemma 4 ---------- */
typedef struct { gemma *m; float *rows, *last, pmin; int nd; } gme;
static int gm_read(engine *e, const int *ids, int n, int pos) {
    gme *g = e->m; const int B = gemma_batch(g->m);
    for (int i = 0, T; i < n; i += T) {
        T = n - i < B ? n - i : B;
        if (i + T < n && ids[i + T] >= MEDIA_ID) { int w, h, k = media_place(ids[i + T] - MEDIA_ID, &w, &h); if (h > 1 && k > 0 && k < T) T -= k; }   /* a picture stays in one piece */
        if (gemma_eval(g->m, ids + i, T, pos + i, i + T == n, g->last)) return -1;
    }
    return 0;
}
static int gm_sample(engine *e, sampler *s, const int *hist, int pos) {
    gme *g = e->m; fresh_counts(e); memcpy(g->rows, g->last, sizeof(float) * (size_t)e->n_vocab); return pick(e, g->rows, s, hist, pos);
}
static int gm_step(engine *e, sampler *s, int *hist, int pos, int room, int *done) {
    gme *g = e->m; int ch[ENGINE_STEP] = { hist[pos] }, T = 1, nd = g->nd < room - 1 ? g->nd : room - 1;
    if (e->spec && nd > 0 && pos + g->nd + 2 < e->n_ctx) { const double t = now(); T += gemma_draft(g->m, ch[0], pos, nd, g->pmin, ch + 1); e->draft_s += now() - t; }
    if (gemma_eval(g->m, ch, T, pos, T, g->rows)) return -1;
    const int n = choose(e, s, hist, pos, ch, T, g->rows, done); gemma_keep(g->m, n - 1); return n;
}
/* the sliding layers keep a window and one batch */
static int gm_back(engine *e, int from, int to) { return from - to <= gemma_batch(((gme *)e->m)->m); }
static void gm_stats(engine *e, int n) { gemma_stats(((gme *)e->m)->m, n); }
void engine_gemma(engine *e, gemma *m, int n_ctx, int spec) {
    static gme g; const tokenizer *t = gemma_tokenizer(m); const char *pm = getenv("GEMMA_PMIN"); const int V = gemma_n_vocab(m);
    g.m = m; g.rows = malloc(sizeof(float) * (size_t)V * ENGINE_STEP); g.last = malloc(sizeof(float) * (size_t)V);
    g.nd = env_n("GEMMA_DRAFT", gemma_from_flash(m) ? 7 : 4); if (g.nd > 7) g.nd = 7;         /* a pass that reads flash costs the same for eight tokens */
    g.pmin = pm && *pm ? (float)atof(pm) : gemma_from_flash(m) ? 0.4f : 0.8f;
    *e = (engine){ .m = &g, .fmt = { .kind = CHAT_GEMMA, .tok = t, .empty_thought = gemma_opens_thought(m) }, .arch = "gemma4", .kv_type = "f16", .kv_bytes = gemma_kv_bytes(m),
        .n_ctx = n_ctx, .n_vocab = V, .spec = spec && g.nd > 0 && gemma_can_draft(m), .eos = { 1, 106 }, .n_eos = 2,              /* <eos>, <turn|> */
        .read = gm_read, .sample = gm_sample, .step = gm_step, .back = gm_back, .stats = gm_stats };
    const int tr = token_named(t, "<|tool_response>"); if (tr >= 0) e->eos[e->n_eos++] = tr;       /* after a call the model waits for the result */
}
