#pragma once
#include "gguf.h"

typedef struct {
    int n_vocab;
    char **tokens;
    int32_t *types;
    int id_im_start, id_im_end, id_eot, id_think, id_think_end;
    int id_tool_call, id_tool_call_end, id_tool_resp, id_tool_resp_end;

    int n_merges;
    int *vhash; int vcap;          /* vocab string hash -> token id */
    int *mslot; int mcap;          /* merge hash -> merge index */
    uint64_t *mkey; int *mrank; int *mres;

    char b2u[256][6];              /* byte -> UTF-8 of mapped codepoint */
    int16_t u2b[0x10000];          /* mapped codepoint -> byte */
    int byte_id[256];              /* single-byte token ids */

    int *sym_buf; int sym_cap;     /* reusable BPE buffer */
    int tekken;                    /* o200k variant: no contraction suffix, single digits, named control tokens */
    int gemma;                     /* plain UTF-8 pieces with U+2581 for a space, <0xNN> bytes */
    int o200k;                     /* gpt-4o style pre-tokenizer, whole-word vocab hits first */
} tokenizer;

int tok_load(tokenizer *t, gguf_file *g);
void tok_free(tokenizer *t);
int tok_encode(tokenizer *t, const char *text, int *out, int max_out, int parse_special);
int tok_decode(tokenizer *t, int id, char *out, int max_out);
