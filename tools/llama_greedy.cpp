#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s model prompt n_tokens [threads]\n", argv[0]); return 1; }
    const char *prompt = argv[2];
    int ngen = atoi(argv[3]);
    int nt = argc > 4 ? atoi(argv[4]) : 4;
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load fail\n"); return 1; }
    const llama_vocab *vocab = llama_model_get_vocab(model);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 1024; cp.n_batch = 256; cp.n_threads = nt; cp.n_threads_batch = nt;
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx fail\n"); return 1; }
    std::vector<llama_token> ids(4096);
    int n = llama_tokenize(vocab, prompt, (int)strlen(prompt), ids.data(), (int)ids.size(), false, true);
    if (n < 0) { fprintf(stderr, "tokenize fail\n"); return 1; }
    ids.resize((size_t)n);
    printf("prompt_ids(%d):", n);
    for (int i = 0; i < n; i++) printf(" %d", ids[i]);
    printf("\n");
    llama_batch batch = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) {
        batch.token[i] = ids[(size_t)i];
        batch.pos[i] = i; batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0;
        batch.logits[i] = (i == n - 1) ? 1 : 0;
    }
    batch.n_tokens = n;
    if (llama_decode(ctx, batch)) { fprintf(stderr, "prefill decode fail\n"); return 1; }
    int V = llama_vocab_n_tokens(vocab);
    std::string out;
    std::vector<int> gen;
    int pos = n;
    const float *logits = llama_get_logits_ith(ctx, n - 1);
    for (int step = 0; step < ngen; step++) {
        int best = 0;
        for (int v = 1; v < V; v++) if (logits[v] > logits[best]) best = v;
        if (best == 151645 || best == 151643) break;
        gen.push_back(best);
        char buf[64];
        int l = llama_token_to_piece(vocab, best, buf, (int)sizeof(buf), 0, false);
        if (l > 0) out.append(buf, (size_t)l);
        ids.push_back(best);
        if (step + 1 >= ngen) break;
        llama_batch b1 = llama_batch_init(1, 0, 1);
        b1.token[0] = best; b1.pos[0] = pos; b1.n_seq_id[0] = 1; b1.seq_id[0][0] = 0; b1.logits[0] = 1; b1.n_tokens = 1;
        if (llama_decode(ctx, b1)) { fprintf(stderr, "decode fail\n"); return 1; }
        llama_batch_free(b1);
        pos++;
        logits = llama_get_logits_ith(ctx, 0);
    }
    printf("gen_ids(%zu):", gen.size());
    for (int t : gen) printf(" %d", t);
    printf("\ntext: %s\n", out.c_str());
    llama_batch_free(batch);
    return 0;
}
