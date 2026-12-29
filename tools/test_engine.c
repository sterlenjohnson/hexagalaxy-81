/* Model-free regression tests for the generation helpers in src/engine.c.
 * The backends are mocked here; including the implementation also lets these
 * tests exercise its file-local drawing and speculative-choice helpers. */
#include "../src/engine.c"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_V 64
#define TEST_EOS 63

static int failures;
static int decode_calls, decode_last;
static int draw_calls;
static int sample_calls, sample_n_recent;
static int sample_recent[128];

static char *test_tokens[TEST_V];
static int32_t test_types[TEST_V];
static tokenizer test_tok;

/* A small tokenizer double.  Control tokens have no textual representation;
 * in particular, they must not be handed to the JSON rule as text. */
int tok_decode(tokenizer *t, int id, char *out, int max_out) {
    decode_calls++;
    decode_last = id;
    if (id < 0 || id >= t->n_vocab || !t->tokens[id] || max_out <= 0) return 0;
    if (t->types && t->types[id] != 1 && t->types[id] != 6) return 0;
    const size_t n = strlen(t->tokens[id]);
    if (n > (size_t)max_out) return 0;
    memcpy(out, t->tokens[id], n);
    return (int)n;
}

static void init_tokens(void) {
    memset(test_types, 0, sizeof test_types);
    for (int i = 0; i < TEST_V; i++) {
        test_tokens[i] = "y";
        test_types[i] = 1;
    }
    test_tokens[48] = "1";
    test_tokens[TEST_EOS] = "<eos>";
    test_types[TEST_EOS] = 3;
    test_tokens[62] = "<control>";
    test_types[62] = 3;
    test_tok = (tokenizer){ .n_vocab = TEST_V, .tokens = test_tokens, .types = test_types };
}

static void init_engine(engine *e, void *m) {
    memset(e, 0, sizeof *e);
    e->m = m;
    e->n_ctx = 128;
    e->n_vocab = TEST_V;
    e->fmt.kind = CHAT_QWEN;
    e->fmt.tok = &test_tok;
    e->eos[0] = TEST_EOS;
    e->n_eos = 1;
}

static int draw_argmax(engine *e, float *logits, sampler *s, const int *hist, int pos) {
    (void)s; (void)hist; (void)pos;
    draw_calls++;
    return argmax(logits, e->n_vocab);
}

static int scripted_ids[64], scripted_n, scripted_at;
static int draw_scripted(engine *e, float *logits, sampler *s, const int *hist, int pos) {
    (void)e; (void)logits; (void)s; (void)hist; (void)pos;
    draw_calls++;
    return scripted_at < scripted_n ? scripted_ids[scripted_at++] : -1;
}
static void script_draw(const int *ids, int n) {
    scripted_n = n;
    scripted_at = 0;
    if (n > 0) memcpy(scripted_ids, ids, (size_t)n * sizeof *ids);
}

/* qwen_sample is the only model sampling routine needed by choose(). */
int qwen_sample(qwen_model *m, float *logits, sampler *s, const int *recent, int n_recent) {
    (void)s;
    sample_calls++;
    sample_n_recent = n_recent;
    for (int i = 0; i < n_recent && i < (int)(sizeof sample_recent / sizeof sample_recent[0]); i++)
        sample_recent[i] = recent[i];
    return argmax(logits, m->c.n_vocab);
}

/* ---- backend doubles -------------------------------------------------- */
struct qwen4_model {
    int n_vocab, eval_fail, eval_calls, draft_calls, snapshot_calls, verify_calls, reject_calls;
    int snapshot_result;
    float *draft, *eval, *verify0, *verify1, *current;
    float h;
};

float *qwen4_mtp_draft(qwen4_model *m, int tok, const float *h_in, int pos) {
    (void)tok; (void)h_in; (void)pos;
    m->draft_calls++;
    return m->draft;
}
const float *qwen4_mtp_h(const qwen4_model *m) { return &m->h; }
int qwen4_spec_snapshot(qwen4_model *m) { m->snapshot_calls++; return m->snapshot_result; }
void qwen4_eval_verify(qwen4_model *m, const int *tokens, int T, int pos0, float *logits_first) {
    (void)tokens; (void)T; (void)pos0;
    m->verify_calls++;
    if (logits_first && m->verify0) memcpy(logits_first, m->verify0, (size_t)m->n_vocab * sizeof(float));
    m->current = m->verify1;
}
void qwen4_spec_reject(qwen4_model *m, int row0_tok) { (void)row0_tok; m->reject_calls++; }
float *qwen4_logits(qwen4_model *m) { return m->current ? m->current : m->eval; }
float *qwen4_eval(qwen4_model *m, const int *tokens, int T, int pos0) {
    (void)tokens; (void)T; (void)pos0;
    m->eval_calls++;
    if (m->eval_fail) return NULL;
    m->current = m->eval;
    return m->eval;
}
int qwen4_sample(qwen4_model *m, float *logits, sampler *s, const int *recent, int n_recent) {
    (void)s; (void)recent; (void)n_recent;
    return argmax(logits, m->n_vocab);
}
pool_t *qwen4_pool(qwen4_model *m) { (void)m; return NULL; }

struct gemma {
    int n_vocab, eval_result, eval_calls, eval_n, keep_calls, draft_calls, draft_n;
    float *eval_rows;
    int draft_ids[ENGINE_STEP];
};

int gemma_eval(gemma *m, const int *ids, int n, int pos, int rows, float *out) {
    (void)ids; (void)pos;
    m->eval_calls++;
    m->eval_n = n;
    if (m->eval_result) return m->eval_result;
    if (m->eval_rows) memcpy(out, m->eval_rows, (size_t)rows * (size_t)m->n_vocab * sizeof(float));
    return 0;
}
void gemma_keep(gemma *m, int r) { (void)r; m->keep_calls++; }
int gemma_draft(gemma *m, int id, int pos, int n, float pmin, int *out) {
    (void)id; (void)pos; (void)pmin;
    m->draft_calls++;
    int got = m->draft_n < n ? m->draft_n : n;
    for (int i = 0; i < got; i++) out[i] = m->draft_ids[i];
    return got;
}
pool_t *gemma_pool(gemma *m) { (void)m; return NULL; }

struct dory {
    int n_vocab, eval_result, draft_result, eval_calls, main_calls, draft_calls, main_n;
    float *main_rows;
    int draft_ids[ENGINE_STEP];
};

int dory_eval(dory *m, int stream, const int *ids, int n, int pos, int final, int rows, float *out) {
    (void)ids; (void)pos; (void)final;
    m->eval_calls++;
    if (stream == DORY_DRAFT) {
        m->draft_calls++;
        if (m->draft_result) return m->draft_result;
        int id = m->draft_calls <= ENGINE_STEP ? m->draft_ids[m->draft_calls - 1] : 10;
        for (int i = 0; i < m->n_vocab; i++) out[i] = -1e30f;
        out[id] = 1;
        return 0;
    }
    m->main_calls++;
    m->main_n = n;
    if (m->eval_result) return m->eval_result;
    if (m->main_rows) memcpy(out, m->main_rows, (size_t)rows * (size_t)m->n_vocab * sizeof(float));
    return 0;
}
pool_t *dory_pool(dory *m) { (void)m; return NULL; }

struct ink2 {
    int n_vocab, eval_result, eval_calls, main_n, propose_calls, inject_calls;
    float *main_rows;
    int propose_n, propose_ids[7];
    float propose_prob[7];
};

int ink2_eval(ink2 *m, const int *ids, int n, int pos, int rows, float *out) {
    (void)ids; (void)pos;
    m->eval_calls++;
    m->main_n = n;
    if (m->eval_result) return m->eval_result;
    if (m->main_rows) memcpy(out, m->main_rows, (size_t)rows * (size_t)m->n_vocab * sizeof(float));
    return 0;
}
void ink2_draft_inject(ink2 *m, int pos, int n) { (void)pos; (void)n; m->inject_calls++; }
int ink2_draft_propose(ink2 *m, int last, int pos, int n, int *out, float *prob) {
    (void)last; (void)pos;
    m->propose_calls++;
    int got = m->propose_n < n ? m->propose_n : n;
    for (int i = 0; i < got; i++) {
        out[i] = m->propose_ids[i];
        prob[i] = m->propose_prob[i] ? m->propose_prob[i] : 1.0f;
    }
    return got;
}
pool_t *ink2_pool(ink2 *m) { (void)m; return NULL; }

/* ---- JSON-rule tests -------------------------------------------------- */
/* A fixed-literal implementation of the small jrule API used by engine.c.
 * Keeping this double here makes the test independent of model files and of
 * the JSON parser's own test suite. */
struct jrule {
    char want[32], got[32];
    size_t n;
    int invalid, over;
};

int jrule_fits(const jrule *r, const char *p, size_t n) {
    const size_t len = strlen(r->want);
    return !r->invalid && n && r->n <= len && n <= len - r->n &&
           !memcmp(r->want + r->n, p, n);
}
void jrule_take(jrule *r, const char *p, size_t n) {
    if (!jrule_fits(r, p, n)) { r->invalid = 1; return; }
    memcpy(r->got + r->n, p, n);
    r->n += n;
}
int jrule_complete(const jrule *r) { return !r->invalid && r->n == strlen(r->want); }
int jrule_over(const jrule *r) { return r->over || jrule_complete(r); }
void jrule_free(jrule *r) { free(r); }

typedef struct {
    engine e;
    jrule *rule;
} rule_fixture;

static void rule_init(rule_fixture *f, const char *want) {
    memset(f, 0, sizeof *f);
    init_engine(&f->e, NULL);
    f->rule = calloc(1, sizeof *f->rule);
    if (!f->rule || strlen(want) >= sizeof f->rule->want) {
        fprintf(stderr, "engine test: cannot create rule %s\n", want);
        failures++;
        free(f->rule);
        f->rule = NULL;
    } else strcpy(f->rule->want, want);
    f->e.rule = f->rule;
}

static void rule_free(rule_fixture *f) {
    free(f->e.spare);
    jrule_free(f->rule);
    memset(f, 0, sizeof *f);
}

static void set_row(float *rows, int r, int id) {
    for (int i = 0; i < TEST_V; i++) rows[(size_t)r * TEST_V + i] = -1e30f;
    rows[(size_t)r * TEST_V + id] = 1;
}

static void set_rows(float *rows, const int *ids, int n) {
    for (int i = 0; i < n; i++) set_row(rows, i, ids[i]);
}

static void test_rules(void) {
    rule_fixture f;
    float logits[TEST_V];
    sampler s = { 0 };
    int hist[128] = { 0 };

    /* EOS is not a way out of an incomplete JSON document.  Once the document
     * is complete it is both allowed and preferred by the rule wrapper. */
    test_tokens[48] = "true";
    rule_init(&f, "true");
    if (!f.rule) return;
    for (int i = 0; i < TEST_V; i++) logits[i] = -1e30f;
    logits[TEST_EOS] = 10;
    logits[48] = 5;
    if (fits(&f.e, TEST_EOS)) {
        printf("FAIL engine: incomplete EOS was considered valid\n");
        failures++;
    }
    draw_calls = 0;
    int id = ruled(&f.e, draw_argmax, logits, &s, hist, 0);
    if (id != 48 || !jrule_complete(f.rule) || !fits(&f.e, TEST_EOS)) {
        printf("FAIL engine: incomplete EOS/control recovery: id=%d complete=%d eos_fit=%d\n",
               id, jrule_complete(f.rule), fits(&f.e, TEST_EOS));
        failures++;
    }
    draw_calls = 0;
    id = ruled(&f.e, draw_argmax, logits, &s, hist, 0);
    if (id != TEST_EOS || draw_calls != 0) {
        printf("FAIL engine: complete EOS was not returned directly: id=%d draws=%d\n", id, draw_calls);
        failures++;
    }
    rule_free(&f);
    test_tokens[48] = "1";

    /* A control token is not a text token for the JSON automaton. */
    rule_init(&f, "1");
    if (!f.rule) return;
    for (int i = 0; i < TEST_V; i++) logits[i] = -1e30f;
    logits[62] = 10;
    logits[48] = 5;
    decode_calls = 0;
    const int control_fit = fits(&f.e, 62);
    if (control_fit || decode_calls != 0) {
        printf("FAIL engine: control token reached text decoding/rule: fit=%d decodes=%d last=%d\n",
               control_fit, decode_calls, decode_last);
        failures++;
    }
    draw_calls = 0;
    id = ruled(&f.e, draw_argmax, logits, &s, hist, 0);
    if (id != 48) {
        printf("FAIL engine: control token was not skipped: id=%d\n", id);
        failures++;
    }
    rule_free(&f);

    /* More than ruled()'s 48 redraws: blacklist every non-fitting token and
     * make the final sampling pass choose the one token that does fit. */
    rule_init(&f, "1");
    if (!f.rule) return;
    for (int i = 0; i < TEST_V; i++) logits[i] = -1e30f;
    for (int i = 0; i < 48; i++) logits[i] = (float)(100 - i);
    logits[48] = 1;
    draw_calls = 0;
    id = ruled(&f.e, draw_argmax, logits, &s, hist, 0);
    if (id != 48 || draw_calls != 49) {
        printf("FAIL engine: no-fit redraw fallback: id=%d draws=%d\n", id, draw_calls);
        failures++;
    }
    rule_free(&f);

    /* If no token can fit, returning EOS is not a valid recovery: the JSON
     * document is still incomplete.  An error (or another non-EOS result) is
     * required instead of silently ending the reply. */
    rule_init(&f, "1");
    if (!f.rule) return;
    for (int i = 0; i < TEST_V; i++) logits[i] = -1e30f;
    logits[0] = 1;                         /* "y" cannot begin this document */
    id = ruled(&f.e, draw_argmax, logits, &s, hist, 0);
    if (id == TEST_EOS && !jrule_complete(f.rule)) {
        printf("FAIL engine: no-fit fallback returned EOS with incomplete JSON\n");
        failures++;
    }
    rule_free(&f);

    /* jrule_over() can also mean that the automaton has no continuation.
     * That is not permission to emit EOS while the document is incomplete. */
    rule_init(&f, "1");
    if (!f.rule) return;
    f.rule->over = 1;
    for (int i = 0; i < TEST_V; i++) logits[i] = -1e30f;
    logits[TEST_EOS] = 10;
    draw_calls = 0;
    id = ruled(&f.e, draw_argmax, logits, &s, hist, 0);
    if (id != -1 || draw_calls != 0) {
        printf("FAIL engine: incomplete over rule returned EOS: id=%d draws=%d\n", id, draw_calls);
        failures++;
    }
    rule_free(&f);

    /* Failures while waiting for thinking to finish must also be errors. */
    rule_init(&f, "1");
    if (!f.rule) return;
    f.e.rule_wait = 1;
    script_draw((const int[]){ -1 }, 1);
    id = ruled(&f.e, draw_scripted, logits, &s, hist, 0);
    if (id != -1) {
        printf("FAIL engine: rule_wait draw error was not propagated: id=%d\n", id);
        failures++;
    }
    rule_free(&f);

    rule_init(&f, "1");
    if (!f.rule) return;
    f.e.rule_wait = 1;
    script_draw((const int[]){ TEST_EOS }, 1);
    id = ruled(&f.e, draw_scripted, logits, &s, hist, 0);
    if (id != -1) {
        printf("FAIL engine: rule_wait returned EOS for incomplete JSON: id=%d\n", id);
        failures++;
    }
    rule_free(&f);

    /* A failed redraw must not be used as an array index. */
    rule_init(&f, "1");
    if (!f.rule) return;
    script_draw((const int[]){ 0, -1 }, 2);
    id = ruled(&f.e, draw_scripted, logits, &s, hist, 0);
    if (id != -1) {
        printf("FAIL engine: redraw error was not propagated: id=%d\n", id);
        failures++;
    }
    rule_free(&f);

    /* The final sampling pass has the same error contract. */
    rule_init(&f, "1");
    if (!f.rule) return;
    int final_ids[49];
    for (int i = 0; i < 48; i++) final_ids[i] = 0;
    final_ids[48] = -1;
    script_draw(final_ids, 49);
    for (int i = 0; i < TEST_V; i++) logits[i] = -1e30f;
    logits[48] = 1;
    id = ruled(&f.e, draw_scripted, logits, &s, hist, 0);
    if (id != -1) {
        printf("FAIL engine: final draw error was not propagated: id=%d\n", id);
        failures++;
    }
    rule_free(&f);
}

/* ---- speculative choice and backend error/room tests ------------------ */
static void test_choose(void) {
    engine e;
    init_engine(&e, NULL);
    sampler s = { 0 };
    float rows[3 * TEST_V];
    int ch[3] = { 7, 8, 9 };
    int hist[128] = { 0 };
    hist[4] = 7;
    set_rows(rows, (const int[]){ 8, 9, 10 }, 3);
    sample_calls = 0;
    int done = -1;
    int n = choose(&e, &s, hist, 4, ch, 3, rows, &done);
    if (n != 3 || hist[5] != 8 || hist[6] != 9 || hist[7] != 10 || done != 7 ||
        e.steps != 1 || e.guessed != 2 || e.accepted[2] != 1 || sample_calls != 3 || sample_n_recent != 7 ||
        sample_recent[4] != 7 || sample_recent[5] != 8 || sample_recent[6] != 9) {
        printf("FAIL engine: speculative choose: n=%d ids=%d,%d,%d done=%d steps=%d guessed=%d accepted=%d samples=%d recent=%d\n",
               n, hist[5], hist[6], hist[7], done, e.steps, e.guessed, e.accepted[2], sample_calls, sample_n_recent);
        failures++;
    }

    /* A rejected first guess falls back to the row-zero draw. */
    init_engine(&e, NULL);
    set_row(rows, 0, 11);
    done = -1;
    n = choose(&e, &s, hist, 4, ch, 3, rows, &done);
    if (n != 1 || hist[5] != 11 || done != 5 || e.accepted[0] != 1) {
        printf("FAIL engine: rejected speculative draw: n=%d id=%d done=%d accepted=%d\n",
               n, hist[5], done, e.accepted[0]);
        failures++;
    }
}

static void test_errors(void) {
    sampler s = { 0 };
    int hist[128] = { 0 };
    float rows[ENGINE_STEP * TEST_V] = { 0 }, last[TEST_V] = { 0 };
    int done;

    /* Each backend must turn its evaluation failure into step()'s -1 and
     * leave the evaluated-position result untouched. */
    struct qwen4_model qm = { .n_vocab = TEST_V, .eval_fail = 1 };
    q4e q = { .m = &qm };
    engine e;
    init_engine(&e, &q);
    hist[3] = 7;
    done = 777;
    if (q4_step(&e, &s, hist, 3, 4, &done) != -1 || done != 777) {
        printf("FAIL engine: Qwen4 eval error was not propagated (done=%d)\n", done);
        failures++;
    }

    struct gemma gm = { .n_vocab = TEST_V, .eval_result = 1 };
    gme g = { .m = &gm, .rows = rows, .last = last };
    init_engine(&e, &g);
    done = 777;
    if (gm_step(&e, &s, hist, 3, 4, &done) != -1 || done != 777 || gm.keep_calls != 0) {
        printf("FAIL engine: Gemma eval error was not propagated (done=%d keeps=%d)\n", done, gm.keep_calls);
        failures++;
    }

    struct dory dm = { .n_vocab = TEST_V, .eval_result = 1 };
    dre d = { .m = &dm, .rows = rows, .last = last, .dpos = 3 };
    init_engine(&e, &d);
    done = 777;
    if (dr_step(&e, &s, hist, 3, 4, &done) != -1 || done != 777) {
        printf("FAIL engine: Dory eval error was not propagated (done=%d)\n", done);
        failures++;
    }

    struct ink2 im = { .n_vocab = TEST_V, .eval_result = 1 };
    ike k = { .m = &im, .rows = rows, .last = last, .fixed = -1 };
    init_engine(&e, &k);
    done = 777;
    if (ik_step(&e, &s, hist, 3, 4, &done) != -1 || done != 777) {
        printf("FAIL engine: Inkling eval error was not propagated (done=%d)\n", done);
        failures++;
    }
}

static void test_zero_room(void) {
    sampler s = { 0 };
    int hist[128] = { 0 }, done;
    float rows[ENGINE_STEP * TEST_V] = { 0 }, last[TEST_V] = { 0 }, eval[TEST_V];
    engine e;
    set_row(eval, 0, 8);
    hist[3] = 7;

    struct qwen4_model qm = { .n_vocab = TEST_V, .eval = eval };
    q4e q = { .m = &qm, .row0 = rows };
    init_engine(&e, &q);
    done = 777;
    if (q4_step(&e, &s, hist, 3, 0, &done) != -1 || done != 777 || qm.eval_calls != 0) {
        printf("FAIL engine: Qwen4 room=0 was not rejected without evaluation\n");
        failures++;
    }

    struct gemma gm = { .n_vocab = TEST_V };
    gme g = { .m = &gm, .rows = rows, .last = last };
    init_engine(&e, &g);
    done = 777;
    if (gm_step(&e, &s, hist, 3, 0, &done) != -1 || done != 777 || gm.eval_calls != 0) {
        printf("FAIL engine: Gemma room=0 was not rejected without evaluation\n");
        failures++;
    }

    struct dory dm = { .n_vocab = TEST_V };
    dre d = { .m = &dm, .rows = rows, .last = last, .dpos = 3 };
    init_engine(&e, &d);
    done = 777;
    if (dr_step(&e, &s, hist, 3, 0, &done) != -1 || done != 777 || dm.eval_calls != 0) {
        printf("FAIL engine: Dory room=0 was not rejected without evaluation\n");
        failures++;
    }

    struct ink2 im = { .n_vocab = TEST_V };
    ike k = { .m = &im, .rows = rows, .last = last, .fixed = -1 };
    init_engine(&e, &k);
    done = 777;
    if (ik_step(&e, &s, hist, 3, 0, &done) != -1 || done != 777 || im.eval_calls != 0) {
        printf("FAIL engine: Inkling room=0 was not rejected without evaluation\n");
        failures++;
    }
}

static void test_qwen4_speculative_and_room(void) {
    float draft[TEST_V], verify0[TEST_V], verify1[TEST_V], eval[TEST_V], row0[TEST_V];
    set_row(draft, 0, 8);
    set_row(verify0, 0, 8);
    set_row(verify1, 0, 10);
    set_row(eval, 0, 11);
    struct qwen4_model qm = {
        .n_vocab = TEST_V, .draft = draft, .eval = eval, .verify0 = verify0, .verify1 = verify1
    };
    q4e q = { .m = &qm, .row0 = row0 };
    engine e;
    init_engine(&e, &q);
    e.spec = 1;
    sampler s = { 0 };
    int hist[128] = { 0 };
    hist[3] = 7;
    int done = -1;
    int n = q4_step(&e, &s, hist, 3, 2, &done);
    if (n != 2 || hist[4] != 8 || hist[5] != 10 || done != 5 ||
        qm.draft_calls != 1 || qm.snapshot_calls != 1 || qm.verify_calls != 1) {
        printf("FAIL engine: Qwen4 speculative step: n=%d ids=%d,%d done=%d draft=%d snapshot=%d verify=%d\n",
               n, hist[4], hist[5], done, qm.draft_calls, qm.snapshot_calls, qm.verify_calls);
        failures++;
    }

    /* room == 1 disables the two-token speculative path. */
    qm.draft_calls = qm.snapshot_calls = qm.verify_calls = 0;
    hist[3] = 7;
    done = -1;
    n = q4_step(&e, &s, hist, 3, 1, &done);
    if (n != 1 || hist[4] != 11 || done != 4 || qm.draft_calls != 0) {
        printf("FAIL engine: Qwen4 room limit: n=%d id=%d done=%d drafts=%d\n",
               n, hist[4], done, qm.draft_calls);
        failures++;
    }

    /* A checkpoint allocation failure must not be hidden by a successful
     * verification draw. */
    qm.snapshot_result = -1;
    qm.draft_calls = qm.snapshot_calls = qm.verify_calls = 0;
    hist[3] = 7;
    done = 777;
    n = q4_step(&e, &s, hist, 3, 2, &done);
    if (n != -1 || done != 777) {
        printf("FAIL engine: Qwen4 snapshot error was ignored: n=%d done=%d\n", n, done);
        failures++;
    }
}

static void test_gemma_room(void) {
    float rows[2 * TEST_V], eval_rows[2 * TEST_V], last[TEST_V] = { 0 };
    set_rows(eval_rows, (const int[]){ 8, 10 }, 2);
    struct gemma gm = { .n_vocab = TEST_V, .eval_rows = eval_rows, .draft_n = 1, .draft_ids = { 8 } };
    gme g = { .m = &gm, .rows = rows, .last = last, .nd = 2 };
    engine e;
    init_engine(&e, &g);
    e.spec = 1;
    sampler s = { 0 };
    int hist[128] = { 0 };
    hist[3] = 7;
    int done = -1;
    int n = gm_step(&e, &s, hist, 3, 2, &done);
    if (n != 2 || hist[4] != 8 || hist[5] != 10 || done != 5 || gm.eval_n != 2 || gm.draft_calls != 1) {
        printf("FAIL engine: Gemma speculative room=2: n=%d ids=%d,%d done=%d eval_n=%d drafts=%d\n",
               n, hist[4], hist[5], done, gm.eval_n, gm.draft_calls);
        failures++;
    }

    set_row(eval_rows, 0, 11);
    gm.eval_n = gm.draft_calls = 0;
    hist[3] = 7;
    done = -1;
    n = gm_step(&e, &s, hist, 3, 1, &done);
    if (n != 1 || hist[4] != 11 || done != 4 || gm.eval_n != 1 || gm.draft_calls != 0) {
        printf("FAIL engine: Gemma room=1: n=%d id=%d done=%d eval_n=%d drafts=%d\n",
               n, hist[4], done, gm.eval_n, gm.draft_calls);
        failures++;
    }
}

static void test_dory_room(void) {
    float rows[3 * TEST_V], main_rows[3 * TEST_V], last[TEST_V] = { 0 };
    set_rows(main_rows, (const int[]){ 8, 9, 10 }, 3);
    struct dory dm = {
        .n_vocab = TEST_V, .main_rows = main_rows, .draft_ids = { 8, 9 }
    };
    dre d = { .m = &dm, .rows = rows, .last = last, .nd = 2, .dpos = 3 };
    engine e;
    init_engine(&e, &d);
    e.spec = 1;
    sampler s = { 0 };
    int hist[128] = { 0 };
    hist[3] = 7;
    int done = -1;
    int n = dr_step(&e, &s, hist, 3, 1, &done);
    /* The public step contract is at most room tokens, including drafts. */
    if (n > 1) {
        printf("FAIL engine: Dory room=1 was exceeded: n=%d evaluated=%d done=%d\n", n, dm.main_n, done);
        failures++;
    }
}

static void test_inkling_room(void) {
    float rows[3 * TEST_V], main_rows[3 * TEST_V], last[TEST_V] = { 0 };
    set_rows(main_rows, (const int[]){ 8, 9, 10 }, 3);
    struct ink2 im = {
        .n_vocab = TEST_V, .main_rows = main_rows, .propose_n = 2, .propose_ids = { 8, 9 }
    };
    ike k = { .m = &im, .rows = rows, .last = last, .fixed = 2 };
    engine e;
    init_engine(&e, &k);
    e.spec = 1;
    sampler s = { 0 };
    int hist[128] = { 0 };
    hist[3] = 7;
    int done = -1;
    int n = ik_step(&e, &s, hist, 3, 1, &done);
    if (n > 1) {
        printf("FAIL engine: Inkling room=1 was exceeded: n=%d evaluated=%d done=%d\n", n, im.main_n, done);
        failures++;
    }
}

int main(void) {
    init_tokens();
    test_rules();
    test_choose();
    test_errors();
    test_zero_room();
    test_qwen4_speculative_and_room();
    test_gemma_room();
    test_dory_room();
    test_inkling_room();
    printf(failures ? "%d FAILED\n" : "engine: ok\n", failures);
    return failures != 0;
}
