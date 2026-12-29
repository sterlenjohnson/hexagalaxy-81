#pragma once
/* Gemma 4 (E2B, E4B, 12B): sliding-window and full attention layers, shared KV in the
 * upper layers, per-layer inputs, and the small draft model that reads the target's KV. */
#include "tok.h"
typedef struct gemma gemma;
int    gemma_is_model(const char *path);
/* draft: path of the matching mtp-*.gguf or NULL */
gemma *gemma_load(const char *path, const char *draft, int n_ctx, int threads, int batch);
void   gemma_free(gemma *m);
/* ids at pos..pos+n-1; ids >= MEDIA_ID are picture or sound rows. Logits of the last
 * `rows` tokens go to out [rows][n_vocab]. Up to GEMMA_BACK tokens can be taken back by
 * evaluating again at a lower position. */
#define GEMMA_BACK 16
int    gemma_eval(gemma *m, const int *ids, int n, int pos, int rows, float *out);
/* the draft continues from output row r of the last gemma_eval */
void   gemma_keep(gemma *m, int r);
/* guess up to n tokens after `id`, which will be evaluated at `pos`; stops below probability pmin */
int    gemma_draft(gemma *m, int id, int pos, int n, float pmin, int *out);
int    gemma_can_draft(const gemma *m);
int    gemma_from_flash(const gemma *m);      /* number of layers read from flash in every pass */
size_t gemma_kv_bytes(const gemma *m);
int    gemma_opens_thought(const gemma *m);   /* replies without thinking start with an empty thought */
int    gemma_n_vocab(const gemma *m);
int    gemma_n_embd(const gemma *m);
int    gemma_batch(const gemma *m);
const tokenizer *gemma_tokenizer(const gemma *m);
void   gemma_stats(gemma *m, int tokens);
size_t gemma_state(gemma *m, int dir, int pos, void *buf);                 /* see state.h */
size_t gemma_rows(gemma *m, int dir, int from, int to, void *buf);
struct pool;
struct pool *gemma_pool(gemma *m);
