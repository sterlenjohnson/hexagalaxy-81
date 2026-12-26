#define _GNU_SOURCE
#include "tok.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <stdint.h>

static uint64_t fnv1a(const char *s) {
    uint64_t h = 1469598103934665603ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h ^= *p;
        h *= 1099511628211ULL;
    }
    return h;
}

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static int vocab_lookup(tokenizer *t, const char *s) {
    uint64_t h = fnv1a(s) & (uint64_t)(t->vcap - 1);
    for (;;) {
        int id = t->vhash[h];
        if (id < 0) return -1;
        if (strcmp(t->tokens[id], s) == 0) return id;
        h = (h + 1) & (uint64_t)(t->vcap - 1);
    }
}

static int utf8_enc(int cp, char *o) {
    if (cp < 0x80) { o[0] = (char)cp; o[1] = 0; return 1; }
    if (cp < 0x800) {
        o[0] = (char)(0xC0 | (cp >> 6)); o[1] = (char)(0x80 | (cp & 63)); o[2] = 0; return 2;
    }
    o[0] = (char)(0xE0 | (cp >> 12)); o[1] = (char)(0x80 | ((cp >> 6) & 63));
    o[2] = (char)(0x80 | (cp & 63)); o[3] = 0; return 3;
}

static int utf8_dec(const char **pp) {
    const unsigned char *p = (const unsigned char *)*pp;
    int c = p[0];
    if (c < 0x80) { *pp += 1; return c; }
    if ((c & 0xE0) == 0xC0) { int v = ((c & 31) << 6) | (p[1] & 63); *pp += 2; return v; }
    if ((c & 0xF0) == 0xE0) { int v = ((c & 15) << 12) | ((p[1] & 63) << 6) | (p[2] & 63); *pp += 3; return v; }
    if ((c & 0xF8) == 0xF0) {
        int v = ((c & 7) << 18) | ((p[1] & 63) << 12) | ((p[2] & 63) << 6) | (p[3] & 63);
        *pp += 4; return v;
    }
    *pp += 1; return 0xFFFD;
}

static void merge_add(tokenizer *t, int idx, uint64_t key) {
    int h = (int)(mix64(key) & (uint64_t)(t->mcap - 1));
    while (t->mslot[h] >= 0) h = (h + 1) & (t->mcap - 1);
    t->mslot[h] = idx;
    t->mkey[idx] = key;
}

static int merge_find(tokenizer *t, int l, int r, int *rank, int *res) {
    uint64_t key = ((uint64_t)(uint32_t)l << 32) | (uint32_t)r;
    int h = (int)(mix64(key) & (uint64_t)(t->mcap - 1));
    for (;;) {
        int idx = t->mslot[h];
        if (idx < 0) return 0;
        if (t->mkey[idx] == key) { *rank = t->mrank[idx]; *res = t->mres[idx]; return 1; }
        h = (h + 1) & (t->mcap - 1);
    }
}

static void build_byte_tables(tokenizer *t) {
    memset(t->u2b, 0xFF, sizeof(t->u2b));
    int bs[256], cs[256], n = 0;
    for (int b = '!'; b <= '~'; b++) { bs[n] = b; cs[n] = b; n++; }
    for (int b = 0xA1; b <= 0xAC; b++) { bs[n] = b; cs[n] = b; n++; }
    for (int b = 0xAE; b <= 0xFF; b++) { bs[n] = b; cs[n] = b; n++; }
    int extra = 0;
    for (int b = 0; b < 256; b++) {
        int in = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        if (!in) { bs[n] = b; cs[n] = 256 + extra; extra++; n++; }
    }
    for (int i = 0; i < n; i++) {
        utf8_enc(cs[i], t->b2u[bs[i]]);
        t->u2b[cs[i] & 0xFFFF] = (int16_t)bs[i];
    }
}

int tok_load(tokenizer *t, gguf_file *g) {
    memset(t, 0, sizeof(*t));
    gguf_kv *tokv = gguf_find_kv(g, "tokenizer.ggml.tokens");
    gguf_kv *typv = gguf_find_kv(g, "tokenizer.ggml.token_type");
    gguf_kv *mrgv = gguf_find_kv(g, "tokenizer.ggml.merges");
    if (!tokv || tokv->type != 9 || tokv->etype != 8) {
        fprintf(stderr, "tokenizer: no tokens array\n"); return -1;
    }
    t->n_vocab = (int)tokv->n;
    t->tokens = (char **)tokv->data;
    if (typv && typv->type == 9) t->types = (int32_t *)typv->data;

    t->vcap = 1;
    while (t->vcap < t->n_vocab * 3) t->vcap <<= 1;
    t->vhash = (int *)malloc((size_t)t->vcap * sizeof(int));
    for (int i = 0; i < t->vcap; i++) t->vhash[i] = -1;
    for (int i = 0; i < t->n_vocab; i++) {
        uint64_t h = fnv1a(t->tokens[i]) & (uint64_t)(t->vcap - 1);
        while (t->vhash[h] >= 0) h = (h + 1) & (uint64_t)(t->vcap - 1);
        t->vhash[h] = i;
    }

    build_byte_tables(t);
    int missing = 0;
    for (int b = 0; b < 256; b++) {
        t->byte_id[b] = vocab_lookup(t, t->b2u[b]);
        if (t->byte_id[b] < 0) missing++;
    }
    if (missing) { fprintf(stderr, "tokenizer: %d byte tokens missing\n", missing); return -1; }

    t->id_im_start = vocab_lookup(t, "<|im_start|>");
    t->id_im_end = vocab_lookup(t, "<|im_end|>");
    t->id_eot = vocab_lookup(t, "<|endoftext|>");
    t->id_think = vocab_lookup(t, "<think>");
    t->id_think_end = vocab_lookup(t, "</think>");
    t->id_tool_call = vocab_lookup(t, "<tool_call>");
    t->id_tool_call_end = vocab_lookup(t, "</tool_call>");
    t->id_tool_resp = vocab_lookup(t, "<tool_response>");
    t->id_tool_resp_end = vocab_lookup(t, "</tool_response>");

    if (mrgv && mrgv->type == 9 && mrgv->etype == 8) {
        t->n_merges = (int)mrgv->n;
        t->mcap = 1;
        while (t->mcap < t->n_merges * 3) t->mcap <<= 1;
        t->mslot = (int *)malloc((size_t)t->mcap * sizeof(int));
        memset(t->mslot, 0xFF, (size_t)t->mcap * sizeof(int));
        t->mkey = (uint64_t *)calloc((size_t)t->n_merges, sizeof(uint64_t));
        t->mrank = (int *)calloc((size_t)t->n_merges, sizeof(int));
        t->mres = (int *)calloc((size_t)t->n_merges, sizeof(int));
        char **mrg = (char **)mrgv->data;
        char joined[1024];
        for (int i = 0; i < t->n_merges; i++) {
            const char *s = mrg[i];
            const char *sp = strchr(s, ' ');
            if (!sp) continue;
            size_t ll = (size_t)(sp - s), rl = strlen(sp + 1);
            if (ll + rl + 1 >= sizeof(joined)) continue;
            char *left = (char *)malloc(ll + 1); memcpy(left, s, ll); left[ll] = 0;
            char *right = (char *)malloc(rl + 1); memcpy(right, sp + 1, rl); right[rl] = 0;
            int li = vocab_lookup(t, left), ri = vocab_lookup(t, right);
            if (li >= 0 && ri >= 0) {
                memcpy(joined, left, ll); memcpy(joined + ll, right, rl); joined[ll + rl] = 0;
                int res = vocab_lookup(t, joined);
                if (res >= 0) {
                    uint64_t key = ((uint64_t)(uint32_t)li << 32) | (uint32_t)ri;
                    t->mrank[i] = i; t->mres[i] = res;
                    merge_add(t, i, key);
                }
            }
            free(left); free(right);
        }
    }
    return 0;
}

void tok_free(tokenizer *t) {
    free(t->vhash); free(t->mslot); free(t->mkey); free(t->mrank); free(t->mres); free(t->sym_buf);
    memset(t, 0, sizeof(*t));
}

static int is_letter(unsigned char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80; }
static int is_digit(unsigned char c) { return c >= '0' && c <= '9'; }
static int is_ws(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }
static int is_nl(unsigned char c) { return c == '\n' || c == '\r'; }

static int contraction_len(const char *s, int n, int i) {
    static const char *c[] = { "s", "t", "re", "ve", "m", "ll", "d", NULL };
    for (int k = 0; c[k]; k++) {
        int l = (int)strlen(c[k]);
        if (i + 1 + l > n) continue;
        int ok = 1;
        for (int q = 0; q < l; q++) {
            char ch = s[i + 1 + q];
            if (ch >= 'A' && ch <= 'Z') ch = (char)(ch + 32);
            if (ch != c[k][q]) { ok = 0; break; }
        }
        if (ok) return 1 + l;
    }
    return 0;
}

static int next_pretoken(const char *s, int n, int i) {
    unsigned char c = (unsigned char)s[i];
    if (c == '\'') { int l = contraction_len(s, n, i); if (l) return i + l; }
    if (is_letter(c)) {
        int j = i + 1; while (j < n && is_letter((unsigned char)s[j])) j++;
        return j;
    }
    if (!is_letter(c) && !is_digit(c) && !is_nl(c) && i + 1 < n && is_letter((unsigned char)s[i + 1])) {
        int j = i + 2; while (j < n && is_letter((unsigned char)s[j])) j++;
        return j;
    }
    if (is_digit(c)) return i + 1;
    int start = -1;
    if (c == ' ' && i + 1 < n) {
        unsigned char d = (unsigned char)s[i + 1];
        if (!is_ws(d) && !is_letter(d) && !is_digit(d)) start = i + 1;
    } else if (!is_ws(c) && !is_letter(c) && !is_digit(c)) {
        start = i;
    }
    if (start >= 0) {
        int p = start;
        while (p < n) {
            unsigned char d = (unsigned char)s[p];
            if (is_ws(d) || is_letter(d) || is_digit(d)) break;
            p++;
        }
        if (p > start) {
            while (p < n && is_nl((unsigned char)s[p])) p++;
            return p;
        }
    }
    if (is_ws(c)) {
        int j = i + 1; while (j < n && is_ws((unsigned char)s[j])) j++;
        int last_nl = -1;
        for (int k = i; k < j; k++) if (is_nl((unsigned char)s[k])) last_nl = k;
        if (last_nl >= 0) return last_nl + 1;
        if (j < n && j - i >= 2) return j - 1;
        return j;
    }
    return i + 1;
}

static int special_match(tokenizer *t, const char *s, int n, int i, int *id_out) {
    static const char *sp[] = {
        "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>",
        "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", NULL
    };
    static const int idf[] = { 0, 1, 2, 3, 4, 5, 6, 7, 8 };
    for (int k = 0; sp[k]; k++) {
        int l = (int)strlen(sp[k]);
        if (i + l <= n && memcmp(s + i, sp[k], (size_t)l) == 0) {
            int id = -1;
            switch (idf[k]) {
            case 0: id = t->id_im_start; break;
            case 1: id = t->id_im_end; break;
            case 2: id = t->id_eot; break;
            case 3: id = t->id_think; break;
            case 4: id = t->id_think_end; break;
            case 5: id = t->id_tool_call; break;
            case 6: id = t->id_tool_call_end; break;
            case 7: id = t->id_tool_resp; break;
            case 8: id = t->id_tool_resp_end; break;
            }
            if (id >= 0) { *id_out = id; return l; }
        }
    }
    return 0;
}

int tok_encode(tokenizer *t, const char *text, int *out, int max_out, int parse_special) {
    int nout = 0, n = (int)strlen(text), i = 0;
    while (i < n) {
        if (parse_special && text[i] == '<') {
            int sid = -1;
            int l = special_match(t, text, n, i, &sid);
            if (l > 0) {
                if (nout < max_out) out[nout++] = sid;
                i += l;
                continue;
            }
        }
        int j = next_pretoken(text, n, i);
        if (parse_special) {
            /* A special token may start right after a leading space or inside
               a punctuation run (e.g. " <think>"); stop the pretoken before it. */
            for (int k = i + 1; k < j; k++) {
                if (text[k] == '<') {
                    int sid2 = -1;
                    if (special_match(t, text, n, k, &sid2) > 0) { j = k; break; }
                }
            }
        }
        int len = j - i;
        if (len > t->sym_cap) {
            t->sym_cap = len + 64;
            t->sym_buf = (int *)realloc(t->sym_buf, (size_t)t->sym_cap * sizeof(int));
        }
        int *syms = t->sym_buf;
        for (int k = 0; k < len; k++) syms[k] = t->byte_id[(unsigned char)text[i + k]];
        while (len >= 2) {
            int best_rank = INT_MAX, best_i = -1;
            for (int k = 0; k + 1 < len; k++) {
                int rk, rs;
                if (merge_find(t, syms[k], syms[k + 1], &rk, &rs) && rk < best_rank) {
                    best_rank = rk; best_i = k;
                }
            }
            if (best_i < 0) break;
            int w = 0;
            for (int k = 0; k < len;) {
                if (k + 1 < len) {
                    int rk, rs;
                    if (merge_find(t, syms[k], syms[k + 1], &rk, &rs) && rk == best_rank) {
                        syms[w++] = rs; k += 2; continue;
                    }
                }
                syms[w++] = syms[k++];
            }
            len = w;
        }
        for (int k = 0; k < len; k++) if (nout < max_out) out[nout++] = syms[k];
        i = j;
    }
    return nout;
}

int tok_decode(tokenizer *t, int id, char *out, int max_out) {
    if (id < 0 || id >= t->n_vocab) return 0;
    const char *s = t->tokens[id];
    int len = 0;
    while (*s) {
        int cp = utf8_dec(&s);
        int b = (cp >= 0 && cp < 0x10000) ? t->u2b[cp] : -1;
        if (b >= 0 && len < max_out) out[len++] = (char)b;
    }
    return len;
}
