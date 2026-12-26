#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model id...\n", argv[0]); return 1; }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load fail\n"); return 1; }
    const llama_vocab *vocab = llama_model_get_vocab(model);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 128; cp.n_threads = 8; cp.n_threads_batch = 8;
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx fail\n"); return 1; }
    int n = argc - 2;
    std::vector<llama_token> ids((size_t)n);
    for (int i = 0; i < n; i++) ids[(size_t)i] = (llama_token)atoi(argv[2 + i]);
    llama_batch batch = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) {
        batch.token[i] = ids[(size_t)i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i == n - 1) ? 1 : 0;
    }
    batch.n_tokens = n;
    int rc = llama_decode(ctx, batch);
    if (rc) { printf("decode rc=%d\n", rc); return 1; }
    const float *logits = llama_get_logits_ith(ctx, n - 1);
    int V = llama_vocab_n_tokens(vocab);
    std::vector<int> ord((size_t)V);
    for (int i = 0; i < V; i++) ord[(size_t)i] = i;
    std::partial_sort(ord.begin(), ord.begin() + 10, ord.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    for (int k = 0; k < 10; k++) {
        int id = ord[(size_t)k];
        char buf[64];
        int l = llama_token_to_piece(vocab, id, buf, (int)sizeof(buf), 0, false);
        if (l < 0) l = 0;
        buf[l] = 0;
        printf("%6d %10.5f '%s'\n", id, logits[id], buf);
    }
    return 0;
}
