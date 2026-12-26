#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>

static const char *targets[] = {
    "attn_norm-0", "attn_norm-1",
    "Qcur_normed-0", "Qcur-0", "Kcur_normed-0", "Kcur-0", "Vcur-0",
    "ffn_inp-0", "ffn_norm-0", "ffn_out-0", "l_out-0", "l_out-1",
    "result_norm", nullptr
};

static bool name_wanted(const char *n) {
    if (!strncmp(n, "l_out-", 6)) return true;
    if (!strcmp(n, "result_norm")) return true;
    size_t l = strlen(n);
    if ((l > 2 && n[l-2] == '-' && (n[l-1] == '2' || n[l-1] == '7')) || (l > 3 && !strcmp(n + l - 3, "-27"))) {
        if (!strncmp(n, "attn_norm", 9) || !strncmp(n, "Qcur", 4) || !strncmp(n, "Kcur", 4) ||
            !strncmp(n, "Vcur", 4) || !strncmp(n, "ffn_inp", 7) || !strncmp(n, "ffn_norm", 8) ||
            !strncmp(n, "ffn_out", 7)) return true;
    }
    return false;
}

static bool cb(struct ggml_tensor *t, bool ask, void *ud) {
    (void)ud;
    const char *mode = getenv("DUMP_MODE");
    if (mode && !strcmp(mode, "names")) {
        if (ask) printf("NAME %s op=%s\n", t->name, ggml_op_name(t->op));
        return false;
    }
    if (!name_wanted(t->name)) return false;
    if (ask) return true;
    size_t n = (size_t)ggml_nelements(t);
    printf("DUMP %-16s %-10s %-6s ne=[%lld,%lld,%lld,%lld] ", t->name, ggml_op_name(t->op), ggml_type_name(t->type),
           (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3]);
    if (t->type == GGML_TYPE_F32 && n > 0 && n <= 400000) {
        std::vector<float> v(n);
        ggml_backend_tensor_get(t, v.data(), 0, n * sizeof(float));
        double ss = 0.0;
        for (size_t i = 0; i < n; i++) ss += (double)v[i] * v[i];
        printf("l2=%.5f first:", sqrt(ss));
        for (size_t i = 0; i < 8 && i < n; i++) printf(" %.5f", v[i]);
        if (n >= 128) {
            printf(" | tokLast:");
            size_t last = n - (size_t)t->ne[0];
            for (size_t i = 0; i < 8; i++) printf(" %.5f", v[last + i]);
        }
    } else {
        printf("(not f32 or too big)");
    }
    printf("\n");
    return true;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model id...\n", argv[0]); return 1; }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "load fail\n"); return 1; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 128; cp.n_threads = 8; cp.n_threads_batch = 8;
    cp.cb_eval = cb;
    cp.cb_eval_user_data = nullptr;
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
    return 0;
}
