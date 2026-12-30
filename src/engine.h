#pragma once
/* One interface to every model, for the server and the chat.
 *
 * A conversation is hist[]: hist[0..pos) has been evaluated, hist[pos] is a token that was
 * chosen but not evaluated yet. read() evaluates a prompt, sample() chooses the first token,
 * and step() evaluates the chosen token, guesses ahead where the model can, and chooses the
 * next one to ENGINE_STEP tokens. */
#include "chat.h"
#include "model.h"
#define ENGINE_STEP 8
typedef struct engine engine;
struct engine {
    void *m;
    chat_fmt fmt;
    const char *arch, *kv_type;
    size_t kv_bytes;
    int n_ctx, n_vocab, spec;             /* spec: guess ahead */
    int eos[4], n_eos;
    /* evaluate ids at pos..pos+n-1; pos 0 starts a new conversation. 0 = ok */
    int (*read)(engine *e, const int *ids, int n, int pos);
    /* choose the token at position pos, after read() or a loaded state(); -1 = failed */
    int (*sample)(engine *e, sampler *s, const int *hist, int pos);
    /* writes the chosen tokens to hist[pos+1..] and returns how many; *done = evaluated tokens
     * from now on. At most `room` tokens are chosen. -1 = failed */
    int (*step)(engine *e, sampler *s, int *hist, int pos, int room, int *done);
    /* can evaluation go on at position `to`, when `from` tokens have been evaluated? */
    int (*back)(engine *e, int from, int to);
    /* see state.h. state: to return to after pos tokens, with the output for sample(); size 0 =
     * the model has none here. rows: what is kept per position */
    size_t (*state)(engine *e, int dir, int pos, void *buf);
    size_t (*rows)(engine *e, int dir, int from, int to, void *buf);
    struct jrule *rule; int rule_wait;    /* replies must follow this JSON rule; wait: not before the thinking has ended (2 = no token yet) */
    float *spare;                         /* the output as it was, for choosing again */
    void (*stats)(engine *e, int tokens); /* prints what the model measured; may be NULL */
    size_t (*trim)(engine *e, size_t release_bytes); /* shrink optional caches under memory pressure; may be NULL */
    struct pool *pool;                    /* worker pool of the model; may be NULL */
    struct cpu_gov *gov;                  /* optional CPU budget/governor; may be NULL */
    int steps, guessed, accepted[ENGINE_STEP]; double draft_s;      /* since the last sample() */
};
static inline int engine_stops(const engine *e, int id) { for (int i = 0; i < e->n_eos; i++) if (e->eos[i] == id) return 1; return 0; }

struct qwen4_model; struct gemma; struct dory; struct ink2;
void engine_qwen4(engine *e, struct qwen4_model *m, int spec);
void engine_gemma(engine *e, struct gemma *m, int n_ctx, int spec);
void engine_dory(engine *e, struct dory *m, int n_ctx, int spec);
void engine_ink2(engine *e, struct ink2 *m, int spec);
