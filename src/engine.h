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
    /* choose the token at position pos, after read() or load() */
    int (*sample)(engine *e, sampler *s, const int *hist, int pos);
    /* writes the chosen tokens to hist[pos+1..] and returns how many; *done = evaluated tokens
     * from now on. At most `room` tokens are chosen. -1 = failed */
    int (*step)(engine *e, sampler *s, int *hist, int pos, int room, int *done);
    /* can evaluation go on at position `to`, when `from` tokens have been evaluated? */
    int (*back)(engine *e, int from, int to);
    /* state after pos tokens, to return to later in the same conversation; *ck is allocated
     * on first use. 0 = ok; NULL where the model has none */
    int (*save)(engine *e, void **ck, int pos);
    int (*load)(engine *e, void *ck);
    void (*drop)(void *ck);
    void (*stats)(engine *e, int tokens); /* prints what the model measured; may be NULL */
    int steps, guessed, accepted[ENGINE_STEP]; double draft_s;      /* since the last sample() */
};
static inline int engine_stops(const engine *e, int id) { for (int i = 0; i < e->n_eos; i++) if (e->eos[i] == id) return 1; return 0; }

struct qwen4_model; struct gemma; struct dory; struct ink2;
void engine_qwen4(engine *e, struct qwen4_model *m, int spec);
void engine_gemma(engine *e, struct gemma *m, int n_ctx, int spec);
