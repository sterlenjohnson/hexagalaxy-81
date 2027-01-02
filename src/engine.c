#define _GNU_SOURCE
/* The models behind the interface of engine.h */
#include "engine.h"
#include "dory.h"
#include "gemma.h"
#include "ink2.h"
#include "jrule.h"
#include "prompt_draft.h"
#include "thermal.h"
#include "cpu_gov.h"
#include "media.h"
#include "qwen4.h"
#include "state.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int argmax(const float *l, int n) { int b = 0; for (int i = 1; i < n; i++) if (l[i] > l[b]) b = i; return b; }

static float *row_buf(size_t n) {       /* logit rows, kept for the life of the process */
    float *p = malloc(n * sizeof *p);
    if (!p) { fprintf(stderr, "out of memory\n"); abort(); }
    return p;
}

/* ---------- JSON rules: the usual choice is checked first, everything else only when it does not fit ---------- */
typedef int (*draw_fn)(engine *e, float *logits, sampler *s, const int *hist, int pos);
static int fits(engine *e, int id) {
    const tokenizer *t = e->fmt.tok; char b[512];
    if (engine_stops(e, id)) return jrule_complete(e->rule);
    if (!t || id < 0 || id >= t->n_vocab || (t->types && t->types[id] != 1 && t->types[id] != 6)) return 0; /* plain text and single bytes */
    const int n = tok_decode((tokenizer *)t, id, b, sizeof b); return n > 0 && n < (int)sizeof b && jrule_fits(e->rule, b, (size_t)n);
}
static int take(engine *e, int id) {
    char b[512];
    if (engine_stops(e, id)) return jrule_complete(e->rule) ? id : -1;
    const tokenizer *t = e->fmt.tok;
    if (!t || id < 0 || id >= t->n_vocab) return -1;
    const int n = tok_decode((tokenizer *)t, id, b, sizeof b);
    if (n <= 0 || n >= (int)sizeof b) return -1;
    jrule_take(e->rule, b, (size_t)n);
    return id;
}
static int ruled(engine *e, draw_fn draw, float *l, sampler *s, const int *hist, int pos) {
    if (!draw || !l || e->n_vocab <= 0) return -1;
    if (!e->rule) return draw(e, l, s, hist, pos);
    const size_t nb = sizeof(float) * (size_t)e->n_vocab; const int gemma = e->fmt.kind == CHAT_GEMMA;
    if (!e->spare && !(e->spare = malloc(nb))) return -1;
    memcpy(e->spare, l, nb);
    /* An over rule cannot be salvaged by thinking tokens.  In particular,
     * jrule_over() also reports an invalid automaton, which is not complete. */
    if (jrule_over(e->rule)) {
        if (!jrule_complete(e->rule) || !engine_stops(e, e->eos[0])) return -1;
        return e->eos[0];
    }
    if (e->rule_wait) {                                        /* thinking is free text; Gemma may also answer without any */
        const int first = e->rule_wait == 2, id = draw(e, l, s, hist, pos);
        if (id < 0 || id >= e->n_vocab || !e->fmt.tok || id >= e->fmt.tok->n_vocab) return -1;
        /* EOS is a valid reply only after the JSON document is complete. */
        if (engine_stops(e, id)) return jrule_complete(e->rule) ? id : -1;
        const char *w = e->fmt.tok && e->fmt.tok->tokens ? e->fmt.tok->tokens[id] : NULL;
        e->rule_wait = 1;
        const int starts = gemma && first && (!w || strcmp(w, "<|channel>"));
        if (w && !strcmp(w, gemma ? "<channel|>" : e->fmt.kind == CHAT_INKLING ? "<|content_text|>" : "</think>")) e->rule_wait = 0;
        if (!starts) return id;
        e->rule_wait = 0; memcpy(l, e->spare, nb);
    }
    int out[48], n = 0;
    for (; n < 48; n++) {                                      /* leaving out a token that does not fit and drawing again = drawing among those that fit */
        const int id = draw(e, l, s, hist, pos);
        if (id < 0 || id >= e->n_vocab) return -1;
        if (fits(e, id)) return take(e, id);
        out[n] = id; memcpy(l, e->spare, nb); for (int i = 0; i <= n; i++) l[out[i]] = -1e30f;
    }
    int any = 0; for (int i = 0; i < e->n_vocab; i++) if (l[i] > -1e29f) { if (fits(e, i)) any = 1; else l[i] = -1e30f; }
    if (!any) return -1;
    const int id = draw(e, l, s, hist, pos);
    if (id < 0 || id >= e->n_vocab || !fits(e, id)) return -1;
    return take(e, id);
}

/* ---------- Qwen4: recurrent state, so going back needs a checkpoint ---------- */
typedef struct { qwen4_model *m; float *row0; uint16_t acc_mask; int acc_n, mtp_pause; } q4e;
static int q4_read(engine *e, const int *ids, int n, int pos) {
    if (e->gov) cpu_gov_update(e->gov, CPU_PHASE_PREFILL, pos + n, 1);
    q4e *q = e->m; if (!pos) qwen4_reset(q->m);
    qwen4_mtp_context(q->m, e->spec);
    return qwen4_eval(q->m, ids, n, pos) ? 0 : -1;
}
static int q4_draw(engine *e, float *l, sampler *s, const int *hist, int pos) { return qwen4_sample(((q4e *)e->m)->m, l, s, hist, pos); }
static int q4_sample(engine *e, sampler *s, const int *hist, int pos) {
    q4e *q = e->m; q->acc_mask = 0; q->acc_n = 0; q->mtp_pause = 0;
    if (e->gov) cpu_gov_update(e->gov, CPU_PHASE_DECODE, pos, 1);
    return ruled(e, q4_draw, qwen4_logits(q->m), s, hist, pos);
}
/* Guessing is exact for sampling too: every token is drawn from its own row of the check (one
 * random number per token, as without guesses), and the guess is kept only when the draw equals it. */
static int q4_step(engine *e, sampler *s, int *hist, int pos, int room, int *done) {
    if (room <= 0) return -1;
    q4e *q = e->m; qwen4_model *m = q->m;
    if (e->spec && room > 1 && pos + 2 < e->n_ctx) {
        int guess = -1, from_plook = 0;
        if (prompt_draft_on() && prompt_draft_propose(hist, pos, 1, &guess) == 1) {
            from_plook = 1;
        } else if (q->mtp_pause > 0) {
            q->mtp_pause--;
        } else {
            float *dl = qwen4_mtp_draft(m, hist[pos], qwen4_mtp_h(m), pos);
            if (dl) guess = argmax(dl, e->n_vocab);
            else e->spec = 0;
        }
        if (guess >= 0) {
            hist[pos + 1] = guess;
            if (qwen4_spec_snapshot(m) != 0) return -1;
            qwen4_eval_verify(m, hist + pos, 2, pos, q->row0);
            const int a = ruled(e, q4_draw, q->row0, s, hist, pos + 1);
            if (a < 0) { qwen4_spec_reject(m, hist[pos]); return -1; }
            const int ok = (a == guess);
            if (!from_plook) {
                q->acc_mask = (uint16_t)((q->acc_mask << 1) | (uint16_t)ok);
                if (q->acc_n < 16) q->acc_n++;
                if (q->acc_n >= 16 && thermal_level() >= 2 && __builtin_popcount((unsigned)q->acc_mask) < 6)
                    q->mtp_pause = 8;
            }
            if (!ok) { qwen4_spec_reject(m, hist[pos]); hist[pos + 1] = a; *done = pos + 1; if (e->gov) cpu_gov_pace_token(e->gov, *done); return 1; }
            if (engine_stops(e, a)) { *done = pos + 2; if (e->gov) cpu_gov_pace_token(e->gov, *done); return 1; }
            const int b = ruled(e, q4_draw, qwen4_logits(m), s, hist, pos + 2);
            if (b < 0) { qwen4_spec_reject(m, hist[pos]); return -1; }   /* both rows are in the recurrent state */
            *done = pos + 2;
            hist[pos + 2] = b;
            if (e->gov) cpu_gov_pace_token(e->gov, *done);
            return 2;
        }
    }
    float *l = qwen4_eval(m, hist + pos, 1, pos); if (!l) return -1;
    const int a = ruled(e, q4_draw, l, s, hist, pos + 1);
    if (a < 0) return -1;
    *done = pos + 1; hist[pos + 1] = a;
    if (e->gov) cpu_gov_pace_token(e->gov, *done);
    return 1;
}
static int q4_back(engine *e, int from, int to) { (void)e; return from == to; }
static size_t q4_state(engine *e, int dir, int pos, void *b) { return qwen4_state(((q4e *)e->m)->m, dir, pos, b); }
static size_t q4_rows(engine *e, int dir, int from, int to, void *b) { return qwen4_rows(((q4e *)e->m)->m, dir, from, to, b); }
static size_t q4_trim(engine *e, size_t bytes) { return qwen4_cache_shrink(((q4e *)e->m)->m, bytes); }
void engine_qwen4(engine *e, qwen4_model *m, int spec) {
    static q4e q; const tokenizer *t = qwen4_tokenizer(m);
    q.m = m; q.row0 = row_buf((size_t)qwen4_n_vocab(m));
    *e = (engine){ .m = &q, .fmt = { .kind = CHAT_QWEN, .tok = t }, .arch = "qwen4exp", .kv_type = qwen4_kv_type_name(m), .kv_bytes = qwen4_kv_bytes(m),
        .n_ctx = qwen4_n_ctx(m), .n_vocab = qwen4_n_vocab(m), .spec = spec && qwen4_spec_ok(m), .eos = { t->id_im_end, t->id_eot }, .n_eos = 2,
        .read = q4_read, .sample = q4_sample, .step = q4_step, .back = q4_back, .state = q4_state, .rows = q4_rows, .trim = q4_trim, .pool = qwen4_pool(m) };
}

/* ---------- models whose state is addressed by position: guesses of any length are checked in one pass ---------- */
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int env_n(const char *k, int d) { const char *v = getenv(k); return v && *v ? atoi(v) : d; }
static int token_named(const tokenizer *t, const char *w) { for (int i = 0; i < t->n_vocab; i++) if (!strcmp(t->tokens[i], w)) return i; return -1; }
/* repetition is judged on the last 64 tokens */
static int plain_draw(engine *e, float *logits, sampler *s, const int *hist, int pos) {
    static qwen_model vm; vm.c.n_vocab = e->n_vocab;          /* qwen_sample reads only the vocabulary size */
    const int n = pos < 64 ? pos : 64; return qwen_sample(&vm, logits, s, hist + pos - n, n);
}
static int pick(engine *e, float *logits, sampler *s, const int *hist, int pos) { return ruled(e, plain_draw, logits, s, hist, pos); }
static void fresh_counts(engine *e) { e->steps = e->guessed = 0; e->draft_s = 0; memset(e->accepted, 0, sizeof e->accepted); }
/* ch[0..T) was evaluated at pos, ch[1..] are guesses: choose from every row as long as the guesses hold */
static int choose(engine *e, sampler *s, int *hist, int pos, const int *ch, int T, float *rows, int *done) {
    int n = 0;
    for (;;) {
        const int id = pick(e, rows + (size_t)n * (size_t)e->n_vocab, s, hist, pos + n + 1);
        if (id < 0) return -1;
        hist[pos + ++n] = id;
        if (n >= T || id != ch[n] || engine_stops(e, id)) break;
    }
    e->steps++; e->guessed += T - 1; e->accepted[n - 1]++; *done = pos + n;
    return n;
}

/* a model's own state with the output of the last token behind it */
static size_t with_output(engine *e, float *last, int dir, void *buf, size_t n) {
    if (n) { st_io o = { dir, buf, n }; st_copy(&o, last, sizeof(float) * (size_t)e->n_vocab); n = o.n; } return n;
}

/* ---------- Gemma 4 ---------- */
typedef struct { gemma *m; float *rows, *last, pmin; int nd, plook, flash; } gme;
static int gm_read(engine *e, const int *ids, int n, int pos) {
    if (e->gov) cpu_gov_update(e->gov, CPU_PHASE_PREFILL, pos + n, 1);
    gme *g = e->m; const int B = gemma_batch(g->m);
    for (int i = 0, T; i < n; i += T) {
        T = n - i < B ? n - i : B;
        if (i + T < n && ids[i + T] >= MEDIA_ID && media_is_picture(ids[i + T] - MEDIA_ID)) { int w, h, k = media_place(ids[i + T] - MEDIA_ID, &w, &h); if (k > 0 && k < T) T -= k; }   /* a picture stays in one piece */
        if (gemma_eval(g->m, ids + i, T, pos + i, i + T == n, g->last)) return -1;
    }
    return 0;
}
static int gm_sample(engine *e, sampler *s, const int *hist, int pos) {
    if (e->gov) cpu_gov_update(e->gov, CPU_PHASE_DECODE, pos, 1);
    gme *g = e->m; fresh_counts(e); memcpy(g->rows, g->last, sizeof(float) * (size_t)e->n_vocab); return pick(e, g->rows, s, hist, pos);
}
static int gm_step(engine *e, sampler *s, int *hist, int pos, int room, int *done) {
    if (room <= 0) return -1;
    gme *g = e->m; int ch[ENGINE_STEP] = { hist[pos] }, T = 1, nd = g->nd < room - 1 ? g->nd : room - 1;
    if (nd > 0 && pos + nd + 2 < e->n_ctx) {
        int got = (g->plook || e->spec) && prompt_draft_on() ? prompt_draft_propose(hist, pos, nd, ch + 1) : 0;
        if (got > 0) T += got;
        else if (e->spec) {
            int dnd = nd; float dpmin = g->pmin;
            if (!g->flash) {
                const int tl = thermal_level();
                if (tl >= 2) {
                    int cap = tl >= 3 ? 2 : 3;
                    if (dnd > cap) dnd = cap;
                    dpmin += tl >= 3 ? 0.15f : 0.10f;
                    if (dpmin > 0.95f) dpmin = 0.95f;
                }
            }
            const double t = now(); T += gemma_draft(g->m, ch[0], pos, dnd, dpmin, ch + 1); e->draft_s += now() - t;
        }
    }
    if (gemma_eval(g->m, ch, T, pos, T, g->rows)) return -1;
    const int n = choose(e, s, hist, pos, ch, T, g->rows, done);
    if (n < 1) return -1;
    gemma_keep(g->m, n - 1);
    if (e->gov) cpu_gov_pace_token(e->gov, *done);
    return n;
}
/* the sliding layers keep a window and one batch */
static int gm_back(engine *e, int from, int to) { return from - to <= gemma_batch(((gme *)e->m)->m); }
static size_t gm_state(engine *e, int dir, int pos, void *b) { gme *g = e->m; return with_output(e, g->last, dir, b, gemma_state(g->m, dir, pos, b)); }
static size_t gm_rows(engine *e, int dir, int from, int to, void *b) { return gemma_rows(((gme *)e->m)->m, dir, from, to, b); }
static void gm_stats(engine *e, int n) { gemma_stats(((gme *)e->m)->m, n); }
void engine_gemma(engine *e, gemma *m, int n_ctx, int spec) {
    static gme g; const tokenizer *t = gemma_tokenizer(m); const char *pm = getenv("GEMMA_PMIN"); const int V = gemma_n_vocab(m);
    g.m = m; g.rows = row_buf((size_t)V * ENGINE_STEP); g.last = row_buf((size_t)V);
    g.nd = env_n("GEMMA_DRAFT", gemma_from_flash(m) ? 7 : 4); if (g.nd > 7) g.nd = 7;         /* a pass that reads flash costs the same for eight tokens */
    g.plook = spec && g.nd > 0;
    g.flash = gemma_from_flash(m);
    g.pmin = pm && *pm ? (float)atof(pm) : gemma_from_flash(m) ? 0.4f : 0.8f;
    *e = (engine){ .m = &g, .fmt = { .kind = CHAT_GEMMA, .tok = t, .empty_thought = gemma_opens_thought(m) }, .arch = "gemma4", .kv_type = "f16", .kv_bytes = gemma_kv_bytes(m),
        .n_ctx = n_ctx, .n_vocab = V, .spec = spec && g.nd > 0 && gemma_can_draft(m), .eos = { 1, 106 }, .n_eos = 2,              /* <eos>, <turn|> */
        .read = gm_read, .sample = gm_sample, .step = gm_step, .back = gm_back, .state = gm_state, .rows = gm_rows, .stats = gm_stats, .pool = gemma_pool(m) };
    const int tr = token_named(t, "<|tool_response>"); if (tr >= 0) e->eos[e->n_eos++] = tr;       /* after a call the model waits for the result */
}

/* ---------- Dory 2.0: recurrent, but the last DORY_ROLLBACK tokens stay open until `final` ---------- */
typedef struct { dory *m; float *rows, *last, pmin; int nd, fin, dpos, plook; } dre;       /* fin: tokens that cannot be taken back; dpos: tokens the draft has read */
static int dr_read(engine *e, const int *ids, int n, int pos) {
    if (e->gov) cpu_gov_update(e->gov, CPU_PHASE_PREFILL, pos + n, 1);
    dre *d = e->m; const int B = dory_batch(d->m); if (!pos) dory_reset(d->m);
    for (int o = 0, T; o < n; o += T) {
        T = n - o < B ? n - o : B;
        if (dory_eval(d->m, DORY_MAIN, ids + o, T, pos + o, pos + o + T, o + T == n, d->last)) return -1;
        if (e->spec && dory_eval(d->m, DORY_DRAFT, ids + o, T, pos + o, pos + o + T, 0, NULL)) return -1;
    }
    d->fin = d->dpos = pos + n; return 0;
}
static int dr_sample(engine *e, sampler *s, const int *hist, int pos) {
    if (e->gov) cpu_gov_update(e->gov, CPU_PHASE_DECODE, pos, 1);
    dre *d = e->m; fresh_counts(e); memcpy(d->rows, d->last, sizeof(float) * (size_t)e->n_vocab); return pick(e, d->rows, s, hist, pos);
}
static int dr_step(engine *e, sampler *s, int *hist, int pos, int room, int *done) {
    if (room <= 0) return -1;
    dre *d = e->m; const int V = e->n_vocab; int ch[ENGINE_STEP] = { hist[pos] }, T = 1;
    const int nd = d->nd < room - 1 ? d->nd : room - 1;
    const int pnd = (d->nd > 0 ? d->nd : 7) < room - 1 ? (d->nd > 0 ? d->nd : 7) : room - 1;
    if ((d->plook || e->spec) && pnd > 0 && pos + pnd + 2 < e->n_ctx && prompt_draft_on()) {
        T += prompt_draft_propose(hist, pos, pnd, ch + 1);
    }
    if (T == 1 && e->spec && nd > 0 && pos + nd + 2 < e->n_ctx) {                                    /* the model itself with one loop is the draft */
        int dnd = nd;
        const int tl = thermal_level();
        if (tl >= 2) { int cap = tl >= 3 ? 2 : 3; if (dnd > cap) dnd = cap; }
        const double t = now(); const int at = d->dpos;
        for (int i = 0; i < dnd; i++) {
            if (dory_eval(d->m, DORY_DRAFT, i ? ch + i : hist + at, i ? 1 : pos - at + 1, i ? pos + i : at, pos + 1, 1, d->rows)) return -1;
            d->dpos = pos + i + 1; const int b = argmax(d->rows, V);
            if (d->pmin > 0) { float z = 0, mx = d->rows[b]; for (int j = 0; j < V; j++) if (d->rows[j] > mx - 20.0f) z += expf(d->rows[j] - mx); if (1.0f / z < d->pmin) break; }
            ch[T++] = b;
        }
        e->draft_s += now() - t;
    }
    d->fin = T > 1 ? pos + 1 : pos + T;
    if (dory_eval(d->m, DORY_MAIN, ch, T, pos, d->fin, T, d->rows)) return -1;
    const int n = choose(e, s, hist, pos, ch, T, d->rows, done);
    if (n < 1) return -1;
    if (d->dpos > *done) d->dpos = *done;
    if (e->gov) cpu_gov_pace_token(e->gov, *done);
    return n;
}
static int dr_back(engine *e, int from, int to) { (void)from; dre *d = e->m; if (to < d->fin) return 0; if (d->dpos > to) d->dpos = to; return !e->spec || d->dpos == to; }
static size_t dr_state(engine *e, int dir, int pos, void *b) {
    dre *d = e->m; const size_t n = with_output(e, d->last, dir, b, dory_state(d->m, dir, pos, e->spec, b));
    if (dir == ST_LOAD) d->fin = d->dpos = pos;
    return n;
}
static size_t dr_rows(engine *e, int dir, int from, int to, void *b) { return dory_rows(((dre *)e->m)->m, dir, from, to, e->spec, b); }
static void dr_stats(engine *e, int n) { dory_stats(((dre *)e->m)->m, n); }
void engine_dory(engine *e, dory *m, int n_ctx, int spec) {
    static dre d; const int V = dory_n_vocab(m); const char *pm = getenv("DORY_PMIN");
    d.m = m; d.rows = row_buf((size_t)V * ENGINE_STEP); d.last = row_buf((size_t)V);
    d.nd = env_n("DORY_DRAFT", 0); if (d.nd > 7) d.nd = 7;
    d.plook = spec;
    d.pmin = pm && *pm ? (float)atof(pm) : 0.0f;
    *e = (engine){ .m = &d, .fmt = { .kind = CHAT_DORY, .tok = dory_tokenizer(m) }, .arch = "dory2", .kv_type = "f16", .kv_bytes = dory_kv_bytes(m),
        .n_ctx = n_ctx, .n_vocab = V, .spec = spec && d.nd > 0 && dory_loops(m) > 1, .eos = { dory_eos(m) }, .n_eos = 1,
        .read = dr_read, .sample = dr_sample, .step = dr_step, .back = dr_back, .state = dr_state, .rows = dr_rows, .stats = dr_stats, .pool = dory_pool(m) };
}

/* ---------- Inkling 2 ---------- */
typedef struct { ink2 *m; float *rows, *last; int fixed, ask, pause, idle; } ike;
/* time of one step that evaluates T tokens, relative to T = 1: interleaved runs on a
 * warm phone, 2026-12-26 (5 and 7 interpolated). Neighbouring tokens share few experts. */
static const double ink2_step_cost[9] = { 0, 1.0, 1.74, 2.07, 2.93, 3.5, 4.1, 4.5, 4.94 };
static int ik_read(engine *e, const int *ids, int n, int pos) {
    if (e->gov) cpu_gov_update(e->gov, CPU_PHASE_PREFILL, pos + n, 1);
    ike *k = e->m; const int B = ink2_batch(k->m);
    for (int o = 0, T; o < n; o += T) {
        T = n - o < B ? n - o : B;
        if (ink2_eval(k->m, ids + o, T, pos + o, o + T == n, k->last)) return -1;
        ink2_draft_inject(k->m, pos + o, T);
    }
    return 0;
}
static int ik_sample(engine *e, sampler *s, const int *hist, int pos) {
    if (e->gov) cpu_gov_update(e->gov, CPU_PHASE_DECODE, pos, 1);
    ike *k = e->m; fresh_counts(e); k->ask = 4; k->pause = k->idle = 0;
    memcpy(k->rows, k->last, sizeof(float) * (size_t)e->n_vocab); return pick(e, k->rows, s, hist, pos);
}
static int ik_step(engine *e, sampler *s, int *hist, int pos, int room, int *done) {
    if (room <= 0) return -1;
    ike *k = e->m; int ch[ENGINE_STEP] = { hist[pos] }, T = 1;
    int nd = k->fixed >= 0 ? k->fixed : 7;
    if (nd > room - 1) nd = room - 1;
    if (e->spec && nd > 0 && pos + nd + 2 < e->n_ctx) {
        int pgot = prompt_draft_on() ? prompt_draft_propose(hist, pos, nd, ch + 1) : 0;
        if (pgot > 0) {
            T += pgot;
            k->idle = k->pause = 0;
        } else if (k->pause > 0) k->pause--;
        else {
            const double t = now(); float pr[7];
            const int ask = k->fixed >= 0 ? nd : (k->ask < nd ? k->ask : nd);
            const int got = ink2_draft_propose(k->m, ch[0], pos, ask, ch + 1, pr); int best = 0;
            /* check as many guesses as give the most expected tokens per unit of time */
            const int tl = thermal_level();
            double sum = 1, c = 1, r = (tl >= 3 ? 1.10 : tl >= 2 ? 1.05 : 1.0) / ink2_step_cost[1];
            for (int i = 0; i < got; i++) { c *= pr[i]; sum += c; if (sum / ink2_step_cost[i + 2] > r) { r = sum / ink2_step_cost[i + 2]; best = i + 1; } }
            T += k->fixed >= 0 ? got : best;
            k->ask = best + 2 > 7 ? 7 : best + 2;                                    /* propose one or two more than were useful last time */
            /* drafting costs ~15% of a step: back off while it is not useful */
            if (best || k->fixed >= 0) k->idle = 0; else { k->idle = k->idle ? (k->idle < 8 ? 2 * k->idle : 8) : 1; k->pause = k->idle; }
            e->draft_s += now() - t;
        }
    }
    if (ink2_eval(k->m, ch, T, pos, T, k->rows)) return -1;
    const int n = choose(e, s, hist, pos, ch, T, k->rows, done);
    if (n < 1) return -1;
    ink2_draft_inject(k->m, pos, n);
    if (e->gov) cpu_gov_pace_token(e->gov, *done);
    return n;
}
static int ik_back(engine *e, int from, int to) { (void)e; return from - to <= INK2_ROLLBACK; }
static size_t ik_state(engine *e, int dir, int pos, void *b) { ike *k = e->m; return with_output(e, k->last, dir, b, ink2_state(k->m, dir, pos, b)); }
static size_t ik_rows(engine *e, int dir, int from, int to, void *b) { return ink2_rows(((ike *)e->m)->m, dir, from, to, b); }
static void ik_stats(engine *e, int n) { ink2_stats(((ike *)e->m)->m, n); }
static size_t ik_trim(engine *e, size_t bytes) { return ink2_cache_shrink(((ike *)e->m)->m, bytes); }
void engine_ink2(engine *e, ink2 *m, int spec) {
    static ike k; const int V = ink2_n_vocab(m);
    k.m = m; k.rows = row_buf((size_t)V * ENGINE_STEP); k.last = row_buf((size_t)V);
    k.fixed = env_n("INK2_DRAFT", -1); if (k.fixed > 7) k.fixed = 7;
    *e = (engine){ .m = &k, .fmt = { .kind = CHAT_INKLING, .tok = ink2_tokenizer(m) }, .arch = "inkling2", .kv_type = "f16", .kv_bytes = ink2_kv_bytes(m),
        .n_ctx = ink2_n_ctx(m), .n_vocab = V, .spec = spec, .eos = { ink2_eos(m) }, .n_eos = 1,
        .read = ik_read, .sample = ik_sample, .step = ik_step, .back = ik_back, .state = ik_state, .rows = ik_rows, .stats = ik_stats, .trim = ik_trim, .pool = ink2_pool(m) };
}
