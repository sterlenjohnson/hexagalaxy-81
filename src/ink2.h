#pragma once
/* Inkling 2 Mini (arch inkling2_loop / inkling2): looped MoE transformer.
 * All per-token state (KV, short-convolution inputs) is indexed by position,
 * so evaluating at an earlier position again simply overwrites it: rolling
 * back rejected draft tokens (up to INK2_ROLLBACK) needs no bookkeeping. */
#include <stdint.h>
#include "tok.h"
#include "model.h"
typedef struct ink2 ink2;
#define INK2_ROLLBACK 24
int   ink2_is_model(const char *path);
ink2 *ink2_load(const char *path, int n_ctx, int threads, int batch);
void  ink2_free(ink2 *m);
/* evaluate n tokens at pos..pos+n-1; logits of the last `rows` go to out [rows][n_vocab] */
int   ink2_eval(ink2 *m, const int *ids, int n, int pos, int rows, float *out);
/* loop passes used by later evals (1..max); 0 = all */
void  ink2_set_passes(ink2 *m, int passes);
int   ink2_n_vocab(const ink2 *m);
int   ink2_n_embd(const ink2 *m);
int   ink2_n_ctx(const ink2 *m);
int   ink2_batch(const ink2 *m);
int   ink2_eos(const ink2 *m);
const tokenizer *ink2_tokenizer(const ink2 *m);
void  ink2_stats(ink2 *m, int tokens);
/* optional DSpark draft: propose up to 7 tokens, verify them with ink2_eval, then
 * inject the accepted part of that batch */
int   ink2_draft_load(ink2 *m, const char *path);
void  ink2_draft_inject(ink2 *m, int pos, int n);
int   ink2_draft_propose(ink2 *m, int last, int pos, int n, int *out, float *prob);
size_t ink2_kv_bytes(const ink2 *m);
size_t ink2_cache_shrink(ink2 *m, size_t release_bytes);
size_t ink2_state(ink2 *m, int dir, int pos, void *buf);                 /* see state.h */
size_t ink2_rows(ink2 *m, int dir, int from, int to, void *buf);
struct pool;
struct pool *ink2_pool(ink2 *m);
