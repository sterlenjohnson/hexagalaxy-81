// llama.cpp reference helper for any single-file GGUF (not part of fold8).
//   any_ref <gguf> --tokens <text-file>            ids of a text (special tokens parsed)
//   any_ref <gguf> --eval <ids-file> <out.bin|-> [rows R] [ctx N] [threads N] [seq]
//        logits of the last R positions; ANY_REF_DUMP=<name-prefix>:<file> also
//        writes the last token's row of every matching tensor (len, name, n, floats)
//   any_ref <gguf> --gen <ids-file> <n> [ctx N] [threads N]   greedy ids and speed
//   any_ref <gguf> --template <text-file> renders one user turn
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
static FILE *g_dump; static std::string g_pre;
static bool cb_eval(ggml_tensor *t, bool ask, void *) {
    if (strncmp(t->name, g_pre.c_str(), g_pre.size())) return false;
    if (ask) return true;
    std::vector<uint8_t> b(ggml_nbytes(t));
    ggml_backend_tensor_get(t, b.data(), 0, b.size());
    // last index of the last non-trivial dim = last token
    int d = 3; while (d > 0 && t->ne[d] == 1) d--;
    int64_t n = 1; for (int k = 0; k < d; k++) n *= t->ne[k];
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return true;
    int32_t h[2] = { (int32_t)strlen(t->name), (int32_t)n };
    fwrite(h, 4, 2, g_dump); fwrite(t->name, 1, h[0], g_dump);
    fwrite((float *)b.data() + (t->ne[d] - 1) * n, 4, n, g_dump);
    return true;
}
static std::string slurp(const char *p) { std::ifstream f(p, std::ios::binary); std::stringstream s; s << f.rdbuf(); return s.str(); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static int opt(int argc, char **argv, const char *k, int def) { for (int i = 3; i + 1 < argc; i++) if (!strcmp(argv[i], k)) return atoi(argv[i + 1]); return def; }
int main(int argc, char **argv) {
    if (argc < 4) return 1;
    std::string mode = argv[2];
    llama_backend_init();
    llama_log_set([](ggml_log_level l, const char *s, void *) { if (l >= GGML_LOG_LEVEL_WARN || getenv("ANY_REF_V")) fputs(s, stderr); }, nullptr);
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = mode == "--tokens" || mode == "--template";
    llama_model *m = llama_model_load_from_file(argv[1], mp);
    if (!m) { fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab *v = llama_model_get_vocab(m);
    if (mode == "--tokens") {
        std::string t = slurp(argv[3]); std::vector<llama_token> id(t.size() + 16);
        int n = llama_tokenize(v, t.data(), t.size(), id.data(), id.size(), false, true);
        for (int i = 0; i < n; i++) printf("%d ", id[i]);
        printf("\n"); return n < 0;
    }
    if (mode == "--template") {
        std::string t = slurp(argv[3]); llama_chat_message c = { "user", t.c_str() }; std::vector<char> o(t.size() * 2 + 4096);
        const char *tm = llama_model_chat_template(m, nullptr);
        int n = llama_chat_apply_template(tm, &c, 1, true, o.data(), o.size());
        fprintf(stderr, "template %d\n", n); if (n > 0) fwrite(o.data(), 1, n, stdout); return n <= 0;
    }
    std::vector<llama_token> ids; { std::istringstream s(slurp(argv[3])); int x; while (s >> x) ids.push_back(x); }
    int N = ids.size(), R = opt(argc, argv, "rows", 1), nt = opt(argc, argv, "threads", 6), nv = llama_vocab_n_tokens(v);
    bool seq = false; for (int i = 4; i < argc; i++) if (!strcmp(argv[i], "seq")) seq = true;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = opt(argc, argv, "ctx", N + 512); cp.n_batch = N + 1; cp.n_ubatch = opt(argc, argv, "ub", 256); cp.n_threads = cp.n_threads_batch = nt;
    if (const char *d = getenv("ANY_REF_DUMP")) { const char *c = strchr(d, ':'); g_pre.assign(d, c - d); g_dump = fopen(c + 1, "wb"); cp.cb_eval = cb_eval; }
    llama_context *ctx = llama_init_from_model(m, cp);
    if (!ctx) return 1;
    bool gen = mode == "--gen"; int ngen = gen ? atoi(argv[4]) : 0; if (gen) R = 1;
    FILE *f = !gen && strcmp(argv[4], "-") ? fopen(argv[4], "wb") : nullptr;
    llama_batch b = llama_batch_init(N + 1, 0, 1);
    double t0 = now();
    for (int s = 0; s < N; s += seq ? 1 : N) {
        b.n_tokens = 0;
        for (int i = s; i < (seq ? s + 1 : N); i++) { int k = b.n_tokens++; b.token[k] = ids[i]; b.pos[k] = i; b.n_seq_id[k] = 1; b.seq_id[k][0] = 0; b.logits[k] = i >= N - R; }
        if (llama_decode(ctx, b)) { fprintf(stderr, "decode failed\n"); return 1; }
        if (f) for (int k = 0; k < b.n_tokens; k++) if (b.logits[k]) fwrite(llama_get_logits_ith(ctx, k), 4, nv, f);
    }
    fprintf(stderr, "prefill %d tok %.2f s = %.2f tok/s\n", N, now() - t0, N / (now() - t0));
    if (f) fclose(f);
    if (gen) {
        std::vector<char> pc(256); t0 = now(); int pos = N, done = 0;
        for (; done < ngen; done++) {
            const float *l = llama_get_logits_ith(ctx, -1); int a = 0; for (int i = 1; i < nv; i++) if (l[i] > l[a]) a = i;
            printf("%d ", a); fflush(stdout);
            if (llama_vocab_is_eog(v, a)) break;
            b.n_tokens = 1; b.token[0] = a; b.pos[0] = pos++; b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1;
            if (llama_decode(ctx, b)) return 1;
        }
        printf("\n"); fprintf(stderr, "decode %d tok %.2f s = %.2f tok/s\n", done, now() - t0, done / (now() - t0));
    }
    if (g_dump) fclose(g_dump);
    return 0;
}
