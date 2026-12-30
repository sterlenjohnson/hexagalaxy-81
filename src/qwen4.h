#pragma once
#include <stdint.h>
#include "tok.h"
#include "model.h"

typedef struct qwen4_model qwen4_model;

int q4_is_model(const char *path);
qwen4_model *qwen4_load(const char *main_path, const char *sidecar_path,
                        int n_ctx, int n_threads, int use_gpu);
void qwen4_free(qwen4_model *m);
void qwen4_reset(qwen4_model *m);
/* Diagnostic (FOLD8_DIAG_REF=1): mincore the dense attn/PLE/head tensors and
 * expert slices, aggregated by role (blk.N. prefix stripped). Called before
 * and after a run to identify which tensors refault from UFS. */
void qwen4_diag_refault(qwen4_model *m, const char *phase);
int qwen4_set_kv_type(const char *type_str);
const char *qwen4_kv_type_name(const qwen4_model *m);
size_t qwen4_kv_bytes(const qwen4_model *m);
int qwen4_n_ctx(const qwen4_model *m);
int qwen4_n_vocab(const qwen4_model *m);
int qwen4_n_layer(const qwen4_model *m);
int qwen4_threads(const qwen4_model *m);
const tokenizer *qwen4_tokenizer(const qwen4_model *m);
/* Sequential evaluation: tokens[pos0 .. pos0+T-1]; returns internal logits for last token. */
float *qwen4_eval(qwen4_model *m, const int *tokens, int T, int pos0);
float *qwen4_logits(qwen4_model *m);
int qwen4_sample(qwen4_model *m, float *logits, sampler *s, const int *recent, int n_recent);
#define Q4_DIST_MAX 256
int qwen4_dist(qwen4_model *m, float *logits, const sampler *s, const int *recent, int n_recent,
               int *ids, float *w, float *mass);
/* MTP speculative decoding (draft layer blk.<n_layer>, loaded when the model
   carries nextn_predict_layers >= 1). qwen4_mtp_draft returns the internal
   draft logits for the token after `tok`, given the captured residual h and
   `tok`'s position. qwen4_mtp_h is the residual captured after the last
   eval_seq forward (valid only when qwen4_mtp_ok). */
float *qwen4_mtp_draft(qwen4_model *m, int tok, const float *h_in, int pos);
int qwen4_mtp_ok(const qwen4_model *m);
/* on = keep the draft layer's KV complete for every token evaluated from now
   on (prompt and accepted guesses); call before the prompt when drafting. */
void qwen4_mtp_context(qwen4_model *m, int on);
void qwen4_mtp_fill_report(void);
const float *qwen4_mtp_h(const qwen4_model *m);
float *qwen4_mtp_logits(const qwen4_model *m);
/* Speculative decoding helpers (greedy). qwen4_spec_ok: MTP layer + batch
   workspace available. qwen4_eval_verify: batched eval of [t0, t1] at
   [pos0, pos0+1] producing row-0 logits in logits_first, row-1 logits in
   qwen4_logits, row residuals for both h paths. qwen4_spec_snapshot /
   qwen4_spec_rollback save/restore the GDN+PLE state a verify advances.
   qwen4_mtp_use_h0: after a rejection, make the row-0 residual the draft h. */
/* DFlash2 shadow experiment helpers (2026-12-23) */
void qwen4_set_taps(qwen4_model *m, const int *layers, int n, float *buf);
void qwen4_embed_row(qwen4_model *m, int tok, float *out);
void qwen4_head_logits(qwen4_model *m, const float *x, float *logits);
int qwen4_spec_ok(const qwen4_model *m);
void qwen4_eval_verify(qwen4_model *m, const int *tokens, int T, int pos0,
                       float *logits_first);
void qwen4_mtp_use_h0(qwen4_model *m);
int qwen4_spec_snapshot(qwen4_model *m);
void qwen4_spec_rollback(qwen4_model *m);
void qwen4_spec_reject(qwen4_model *m, int row0_tok);
int qwen4_eval_verify_k(qwen4_model *m, const int *tokens, int T, int pos0, float *out);
void qwen4_spec_reject_k(qwen4_model *m, const int *tokens, int r);
void qwen4_verify_row1_logits(qwen4_model *m, float *out);
void qwen4_spec_reject_row1(qwen4_model *m, int row0_tok, int row1_tok);
void qwen4_spec_reprocess_row0(qwen4_model *m, int tok, int pos);
double qwen4_spec_state_sum(const qwen4_model *m);
/* State after `pos` tokens, to return to later in the same sequence (see
   qwen4.c). The caller must know that the first pos token ids still match. */
size_t qwen4_state(qwen4_model *m, int dir, int pos, void *buf);      /* see state.h; 0 = unavailable */
size_t qwen4_rows(qwen4_model *m, int dir, int from, int to, void *buf);
size_t qwen4_cache_shrink(qwen4_model *m, size_t release_bytes);
struct pool;
struct pool *qwen4_pool(qwen4_model *m);
