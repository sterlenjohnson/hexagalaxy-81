// llama.cpp picture encoder reference (not part of fold8):
//   mm_ref <text.gguf> <mmproj.gguf> <image> <out.bin> <max tokens> <threads> <embedding size>
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
int main(int c, char **a) {
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.vocab_only = true;
    llama_model *m = llama_model_load_from_file(a[1], mp); if (!m) return 1;
    auto p = mtmd_context_params_default(); p.use_gpu = false; p.warmup = false; p.n_threads = c > 6 ? atoi(a[6]) : 6; if (c > 5) p.image_max_tokens = atoi(a[5]);
    mtmd_context *x = mtmd_init_from_file(a[2], m, p); if (!x) return 1;
    auto w = mtmd_helper_bitmap_init_from_file(x, a[3], false, mtmd_helper_init_opt_default());
    const mtmd_bitmap *b = w.bitmap; if (!b) return 1;
    std::string s = mtmd_default_marker(); mtmd_input_text t = { s.c_str(), s.size(), false, true };
    mtmd_input_chunks *ch = mtmd_input_chunks_init(); if (mtmd_tokenize(x, ch, &t, &b, 1)) return 1;
    for (size_t i = 0; i < mtmd_input_chunks_size(ch); i++) {
        auto k = mtmd_input_chunks_get(ch, i);
        if (mtmd_input_chunk_get_type(k) == MTMD_INPUT_CHUNK_TYPE_TEXT) { size_t n; auto q = mtmd_input_chunk_get_tokens_text(k, &n); printf("text:"); for (size_t j = 0; j < n; j++) printf(" %d", q[j]); printf("\n"); continue; }
        size_t n = mtmd_input_chunk_get_n_tokens(k); auto t0 = std::chrono::steady_clock::now(); if (mtmd_encode_chunk(x, k)) return 1;
        printf("image: %zu tokens, %d positions, %.2f s\n", n, mtmd_input_chunk_get_n_pos(k), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        FILE *f = fopen(a[4], "wb"); fwrite(mtmd_get_output_embd(x), 4, n * (size_t)atoi(a[7]), f); fclose(f);
    }
    return 0;
}
