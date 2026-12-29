#pragma once
/* Nemotron Labs Dory 2.0 (arch dory2): input block, a shared block run 1..4 times,
 * output block; layers are Gated DeltaProduct (M), attention (*) or MLP (-).
 * Two token streams share the input block: DORY_MAIN at the chosen loop count and
 * DORY_DRAFT at one loop, for self-speculative decoding. */
#include "tok.h"
typedef struct dory dory;
enum { DORY_MAIN = 0, DORY_DRAFT = 1 };
#define DORY_ROLLBACK 12                 /* tokens past `final` that can be taken back */
int   dory_is_model(const char *path);
/* loops 1..4 (0 = 2); last_loop: one KV per attention layer instead of one per loop */
dory *dory_load(const char *path, int n_ctx, int threads, int batch, int loops, int last_loop);
void  dory_free(dory *m);
void  dory_reset(dory *m);
/* evaluate ids at pos..pos+n-1; positions < final will never be evaluated again.
 * logits of the last `rows` tokens go to out [rows][n_vocab] */
int   dory_eval(dory *m, int stream, const int *ids, int n, int pos, int final, int rows, float *out);
int   dory_n_vocab(const dory *m);
int   dory_batch(const dory *m);
int   dory_loops(const dory *m);
int   dory_eos(const dory *m);
const tokenizer *dory_tokenizer(const dory *m);
void  dory_stats(dory *m, int tokens);
size_t dory_kv_bytes(const dory *m);
size_t dory_state(dory *m, int dir, int pos, int draft, void *buf);       /* see state.h; draft: with the draft stream */
size_t dory_rows(dory *m, int dir, int from, int to, int draft, void *buf);
struct pool;
struct pool *dory_pool(dory *m);
