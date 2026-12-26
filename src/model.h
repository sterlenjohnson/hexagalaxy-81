#pragma once
#include <arm_fp16.h>
#include "gguf.h"
#include "tok.h"
#include "pool.h"

typedef struct {
    int n_vocab, n_embd, n_layer, n_head, n_head_kv, head_dim, n_ff, n_ctx;
    int q_dim, kv_dim;
    float rms_eps, rope_theta;
} qwen_cfg;

typedef struct {
    gguf_tensor *attn_norm, *attn_q, *attn_k, *attn_v, *attn_o;
    gguf_tensor *attn_q_norm, *attn_k_norm, *ffn_norm, *ffn_gate, *ffn_up, *ffn_down;
} qwen_layer;

typedef struct {
    gguf_file gguf;
    tokenizer tok;
    qwen_cfg c;
    qwen_layer *L;
    gguf_tensor *tok_embd, *out_norm;
    float16_t *k_cache, *v_cache;   /* [n_layer][n_ctx][kv_dim] */
    int max_batch;

    float *x, *xb, *q, *k, *v, *att, *gate, *up, *ff, *logits;
    float *cos_tab, *sin_tab;       /* [n_ctx][head_dim/2] */
    pool_t *pool;
} qwen_model;

typedef struct {
    float temp;
    int top_k;
    float top_p;
    float rep_pen;
    uint64_t rng;
} sampler;

int qwen_load(qwen_model *m, const char *path, int n_ctx, int n_threads, int max_batch);
void qwen_free(qwen_model *m);
float *qwen_eval(qwen_model *m, const int *tokens, int T, int pos0);
int qwen_sample(qwen_model *m, float *logits, sampler *s, const int *recent, int n_recent);
