// External llama.cpp reference helper for Qwen4 validation (not part of fold8).
// usage:
//   q4_ref <main.gguf> <sidecar.gguf> --tokens <text>
//   q4_ref <main.gguf> <sidecar.gguf> --eval <n_ctx> <threads> <dump.bin|-> [--seq] <id>...
#include "llama.h"
#include "ggml.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>

static void log_cb(enum ggml_log_level level, const char *text, void *ud) {
    (void)level; (void)ud;
    fputs(text, stderr);
}

// Q4_REF_SCORES=<file>: write each QSA layer's indexer_score row of the last token (int32 layer, int32 n, floats)
static FILE *g_scores;
static bool eval_cb(struct ggml_tensor *t, bool ask, void *) {
    int il;
    if (sscanf(t->name, "indexer_score-%d", &il) != 1) return false;
    if (ask) return true;
    int32_t h[2] = { il, (int32_t)t->ne[0] };
    fwrite(h, 4, 2, g_scores);
    fwrite((const char *)t->data + (t->ne[1] - 1) * t->nb[1], 4, (size_t)t->ne[0], g_scores);
    return true;
}

static int run_tokens(const char *main_path, const char *sidecar_path, const char *text) {
    llama_log_set(log_cb, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    const char *paths[2] = { main_path, sidecar_path };
    llama_model *model = llama_model_load_from_splits(paths, 2, mp);
    (void)sidecar_path;
    if (!model) { fprintf(stderr, "vocab load fail\n"); return 1; }
    const llama_vocab *vocab = llama_model_get_vocab(model);
    int cap = (int)strlen(text) * 4 + 64;
    std::vector<llama_token> ids((size_t)cap);
    int n = llama_tokenize(vocab, text, (int)strlen(text), ids.data(), cap, false, true);
    if (n < 0) { ids.resize((size_t)(-n)); n = llama_tokenize(vocab, text, (int)strlen(text), ids.data(), -n, false, true); }
    if (n < 0) { fprintf(stderr, "tokenize fail\n"); return 1; }
    printf("%d\n", n);
    for (int i = 0; i < n; i++) printf("%d%c", (int)ids[(size_t)i], i + 1 == n ? '\n' : ' ');
    llama_model_free(model);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s main.gguf sidecar.gguf --tokens text | --eval n_ctx threads dump [--seq] ids...\n", argv[0]);
        return 1;
    }
    const char *main_path = argv[1], *sidecar_path = argv[2];
    if (!strcmp(argv[3], "--tokens")) {
        if (argc < 5) return 1;
        return run_tokens(main_path, sidecar_path, argv[4]);
    }
    if (strcmp(argv[3], "--eval") != 0) { fprintf(stderr, "bad mode\n"); return 1; }
    if (argc < 8) return 1;
    int n_ctx = atoi(argv[4]);
    int threads = atoi(argv[5]);
    const char *dump = argv[6];
    int argi = 7;
    bool seq = false;
    if (argi < argc && !strcmp(argv[argi], "--seq")) { seq = true; argi++; }
    int rows = 1;   // --rows R: dump the logits of the last R tokens (batched mode)
    if (argi + 1 < argc && !strcmp(argv[argi], "--rows")) { rows = atoi(argv[argi + 1]); argi += 2; }
    std::vector<llama_token> ids;
    for (; argi < argc; argi++) ids.push_back((llama_token)atoi(argv[argi]));
    int N = (int)ids.size();
    if (N < 1) return 1;

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    const char *paths[2] = { main_path, sidecar_path };
    llama_model *model = llama_model_load_from_splits(paths, 2, mp);
    if (!model) { fprintf(stderr, "model load fail\n"); return 1; }
    const llama_vocab *vocab = llama_model_get_vocab(model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)n_ctx;
    cp.n_batch = (uint32_t)(N > 64 ? N : 64);
    cp.n_ubatch = cp.n_batch < 512 ? cp.n_batch : 512;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (const char *sf = getenv("Q4_REF_SCORES")) { g_scores = fopen(sf, "wb"); if (g_scores) cp.cb_eval = eval_cb; }
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx fail\n"); return 1; }
    int V = llama_vocab_n_tokens(vocab);

    const float *logits = nullptr;
    if (seq) {
        for (int i = 0; i < N; i++) {
            llama_batch batch = llama_batch_init(1, 0, 1);
            batch.token[0] = ids[(size_t)i];
            batch.pos[0] = i;
            batch.n_seq_id[0] = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0] = 1;
            batch.n_tokens = 1;
            int rc = llama_decode(ctx, batch);
            llama_batch_free(batch);
            if (rc) { fprintf(stderr, "decode rc=%d at %d\n", rc, i); return 1; }
            logits = llama_get_logits_ith(ctx, 0);
        }
    } else {
        llama_batch batch = llama_batch_init(N, 0, 1);
        for (int i = 0; i < N; i++) {
            batch.token[i] = ids[(size_t)i];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (i >= N - rows) ? 1 : 0;
        }
        batch.n_tokens = N;
        int rc = llama_decode(ctx, batch);
        llama_batch_free(batch);
        if (rc) { fprintf(stderr, "decode rc=%d\n", rc); return 1; }
        logits = llama_get_logits_ith(ctx, N - 1);
    }

    if (strcmp(dump, "-") != 0) {
        FILE *f = fopen(dump, "wb");
        if (!f) { perror(dump); return 1; }
        if (seq || rows <= 1) fwrite(logits, sizeof(float), (size_t)V, f);
        else for (int r = N - rows; r < N; r++) fwrite(llama_get_logits_ith(ctx, r), sizeof(float), (size_t)V, f);
        fclose(f);
    }
    std::vector<int> ord((size_t)V);
    for (int i = 0; i < V; i++) ord[(size_t)i] = i;
    int topn = 20 < V ? 20 : V;
    std::partial_sort(ord.begin(), ord.begin() + topn, ord.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    for (int k = 0; k < topn; k++) {
        int id = ord[(size_t)k];
        char buf[128];
        int l = llama_token_to_piece(vocab, id, buf, (int)sizeof(buf), 0, false);
        if (l < 0) l = 0;
        buf[l] = 0;
        fprintf(stderr, "ref top %2d: id=%6d logit=%10.6f tok='%.*s'\n", k + 1, id, logits[id], l, buf);
    }
    if (g_scores) fclose(g_scores);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
