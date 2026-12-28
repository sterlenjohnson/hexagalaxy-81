/* The models behind the interface of engine.h */
#include "engine.h"
#include "qwen4.h"
#include <stdlib.h>
#include <string.h>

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
