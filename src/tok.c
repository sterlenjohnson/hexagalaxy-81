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
    if ((c & 0xE0) == 0xC0) {
        if ((p[1] & 0xC0) != 0x80) { *pp += 1; return 0xFFFD; }
        int v = ((c & 31) << 6) | (p[1] & 63); *pp += 2; return v;
    }
    if ((c & 0xF0) == 0xE0) {
        if ((p[1] & 0xC0) != 0x80 || (p[2] & 0xC0) != 0x80) { *pp += 1; return 0xFFFD; }
        int v = ((c & 15) << 12) | ((p[1] & 63) << 6) | (p[2] & 63); *pp += 3; return v;
    }
    if ((c & 0xF8) == 0xF0) {
        if ((p[1] & 0xC0) != 0x80 || (p[2] & 0xC0) != 0x80 || (p[3] & 0xC0) != 0x80) { *pp += 1; return 0xFFFD; }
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
    if (!tokv || tokv->type != 9 || tokv->etype != 8 || tokv->n == 0 || tokv->n > (1ULL << 24)) {
        fprintf(stderr, "tokenizer: invalid tokens array\n"); return -1;
    }
    t->n_vocab = (int)tokv->n;
    gguf_kv *prev = gguf_find_kv(g, "tokenizer.ggml.pre");
    t->o200k = prev && prev->type == 8 && prev->str && (!strcmp(prev->str, "inkling2") || !strcmp(prev->str, "gpt-4o"));
    t->tekken = prev && prev->type == 8 && prev->str && !strcmp(prev->str, "pixtral");
    if (t->tekken) t->o200k = 1;
    t->tokens = (char **)tokv->data;
    if (typv && typv->type == 9 && (typv->etype == 4 || typv->etype == 5) && typv->n >= tokv->n)
        t->types = (int32_t *)typv->data;

    size_t vcap = 1;
    while (vcap < (size_t)t->n_vocab * 3u) vcap <<= 1;
    t->vcap = (int)vcap;
    t->vhash = (int *)malloc(vcap * sizeof(int));
    if (!t->vhash) return -1;
    for (int i = 0; i < t->vcap; i++) t->vhash[i] = -1;
    for (int i = 0; i < t->n_vocab; i++) {
        uint64_t h = fnv1a(t->tokens[i]) & (uint64_t)(t->vcap - 1);
        while (t->vhash[h] >= 0) h = (h + 1) & (uint64_t)(t->vcap - 1);
        t->vhash[h] = i;
    }

    build_byte_tables(t);
    gguf_kv *mdl = gguf_find_kv(g, "tokenizer.ggml.model"); t->gemma = mdl && mdl->type == 8 && mdl->str && !strcmp(mdl->str, "gemma4");
    int missing = 0;
    for (int b = 0; b < 256; b++) {
        char hx[8]; snprintf(hx, sizeof hx, "<0x%02X>", b);
        t->byte_id[b] = vocab_lookup(t, t->gemma ? hx : t->b2u[b]);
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

    if (mrgv && mrgv->type == 9 && mrgv->etype == 8 && mrgv->n <= (1ULL << 24)) {
        t->n_merges = (int)mrgv->n;
        size_t mcap = 1;
        while (mcap < (size_t)t->n_merges * 3u) mcap <<= 1;
        t->mcap = (int)mcap;
        t->mslot = (int *)malloc(mcap * sizeof(int));
        t->mkey = (uint64_t *)calloc((size_t)t->n_merges, sizeof(uint64_t));
        t->mrank = (int *)calloc((size_t)t->n_merges, sizeof(int));
        t->mres = (int *)calloc((size_t)t->n_merges, sizeof(int));
        if (!t->mslot || !t->mkey || !t->mrank || !t->mres) { tok_free(t); return -1; }
        memset(t->mslot, 0xFF, mcap * sizeof(int));
        char **mrg = (char **)mrgv->data;
        char left[1024], right[1024], joined[1024];
        for (int i = 0; i < t->n_merges; i++) {
            const char *s = mrg[i];
            const char *sp = s[0] ? strchr(s + 1, ' ') : NULL;
            if (!sp) continue;
            size_t ll = (size_t)(sp - s), rl = strlen(sp + 1);
            if (ll + rl + 1 >= sizeof(joined)) continue;
            memcpy(left, s, ll); left[ll] = 0;
            memcpy(right, sp + 1, rl); right[rl] = 0;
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

/* ---- gpt-4o / o200k pre-tokenizer (Inkling 2) ----
 * [^\r\n\p{L}\p{N}]?U*L+(contraction)? | [^\r\n\p{L}\p{N}]?U+L*(contraction)? | \p{N}{1,3}
 * |  ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
 * U = upper or caseless letter, L = lower or caseless letter. Letter classes beyond
 * Latin, Greek and Cyrillic are approximated by block. */
enum { C_OTHER, C_UP, C_LOW, C_CASELESS, C_NUM, C_WS, C_NL };
static int cp_class(int c) {
    if (c < 0x80) {
        if (c >= 'a' && c <= 'z') return C_LOW;
        if (c >= 'A' && c <= 'Z') return C_UP;
        if (c >= '0' && c <= '9') return C_NUM;
        if (c == '\n' || c == '\r') return C_NL;
        return c == ' ' || c == '\t' || c == '\v' || c == '\f' ? C_WS : C_OTHER;
    }
    if (c == 0xA0 || c == 0x85 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000) return C_WS;
    if (c < 0xC0) return c == 0xAA || c == 0xBA ? C_CASELESS : c == 0xB5 ? C_LOW : c == 0xB2 || c == 0xB3 || c == 0xB9 || (c >= 0xBC && c <= 0xBE) ? C_NUM : C_OTHER;
    if (c == 0xD7 || c == 0xF7) return C_OTHER;
    if (c < 0x100) return c <= 0xDE ? C_UP : C_LOW;
    if (c < 0x250) return c == 0x138 || c == 0x149 ? C_LOW : ((c >= 0x139 && c <= 0x148) || (c >= 0x179 && c <= 0x17E)) ? (c & 1 ? C_UP : C_LOW) : (c & 1 ? C_LOW : C_UP);
    if (c < 0x2B0) return C_LOW;
    if (c < 0x370) return C_CASELESS;
    if (c < 0x400) return c == 0x37E || c == 0x387 ? C_OTHER : (c >= 0x386 && c <= 0x3AB && c != 0x390) ? C_UP : C_LOW;
    if (c < 0x530) return c < 0x430 ? C_UP : c < 0x460 ? C_LOW : (c & 1 ? C_LOW : C_UP);
    if (c >= 0x660 && c <= 0x669) return C_NUM;
    if (c < 0x1E00) return C_CASELESS;
    if (c < 0x2000) return c & 1 ? C_LOW : C_UP;
    if (c >= 0x2070 && c <= 0x2089) return c == 0x2071 || c == 0x207F ? C_CASELESS : C_NUM;
    if (c >= 0x2150 && c <= 0x2189) return C_NUM;
    if (c >= 0x2460 && c <= 0x249B) return C_NUM;
    if (c < 0x2C00) return C_OTHER;
    if (c >= 0x3001 && c <= 0x3020 && c != 0x3005 && c != 0x3006) return c == 0x3007 ? C_NUM : C_OTHER;
    if (c == 0x30FB) return C_OTHER;
    if (c >= 0xE000 && c <= 0xF8FF) return C_OTHER;
    if (c >= 0xFE00 && c <= 0xFE0F) return C_CASELESS;             /* variation selectors: \p{M} */
    if (c >= 0xFE10 && c <= 0xFE6F) return C_OTHER;
    if (c >= 0xFF01 && c <= 0xFF20) return c >= 0xFF10 && c <= 0xFF19 ? C_NUM : C_OTHER;
    if (c >= 0x1F000 && c <= 0x1FFFF) return C_OTHER;
    if (c >= 0x2C00 && c < 0x3400) return C_CASELESS;
    return c >= 0xFFF0 && c <= 0xFFFF ? C_OTHER : C_CASELESS;
}
static int cls_at(const char *s, int n, int i, int *next) {
    if (i >= n) { *next = i; return -1; }
    const char *p = s + i; int c = utf8_dec(&p); *next = (int)(p - s) > n ? n : (int)(p - s);
    return cp_class(c);
}
static int o200k_letters(const char *s, int n, int i, int tk) {      /* end of the letter run at i, or -1 */
    int j = i, nx, last_caseless = -1, c;
    while ((c = cls_at(s, n, j, &nx)) == C_UP || c == C_CASELESS) { j = nx; if (c == C_CASELESS) last_caseless = j; }
    int up = j;
    while ((c = cls_at(s, n, j, &nx)) == C_LOW || c == C_CASELESS) j = nx;
    if (j == up && last_caseless >= 0) j = last_caseless;     /* first alternative after backtracking */
    if (j == i) return -1;
    return !tk && j < n && s[j] == '\'' ? j + contraction_len(s, n, j) : j;
}
static int next_pretoken_o200k(const char *s, int n, int i, int tk) {
    int nx, c = cls_at(s, n, i, &nx), e;
    if (c == C_UP || c == C_LOW || c == C_CASELESS) return o200k_letters(s, n, i, tk);
    if (c == C_NUM) { int j = nx, k; for (k = 1; k < (tk ? 1 : 3) && cls_at(s, n, j, &nx) == C_NUM; k++) j = nx; return j; }
    if (c != C_NL && (e = o200k_letters(s, n, nx, tk)) > 0) return e;
    int j = i, c1 = c;
    if (s[i] == ' ') { int n2; c1 = cls_at(s, n, i + 1, &n2); if (c1 == C_OTHER) j = i + 1; }
    if (c1 == C_OTHER) {
        while (cls_at(s, n, j, &nx) == C_OTHER) j = nx;
        while (j < n && (is_nl((unsigned char)s[j]) || s[j] == '/')) j++;
        return j;
    }
    int last_nl = -1, prev = i; j = i;
    while ((c = cls_at(s, n, j, &nx)) == C_WS || c == C_NL) { prev = j; j = nx; if (c == C_NL) last_nl = j; }
    if (last_nl >= 0) return last_nl;
    if (j < n && prev > i) return prev;
    return j > i ? j : nx;
}

static int special_match(tokenizer *t, const char *s, int n, int i, int *id_out) {
    static const char *sp[] = {
        "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>",
        "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", NULL
    };
    static const int idf[] = { 0, 1, 2, 3, 4, 5, 6, 7, 8 };
    if ((t->tekken || t->gemma) && t->types) {                             /* <...>, </...>, [...]: whatever the vocabulary marks as control or user-defined */
        for (int j = i + 1; j < n && j < i + 40 && s[j] != ' ' && s[j] != '\n'; j++) if (s[j] == '>') {
            char b[64]; int l = j + 1 - i; memcpy(b, s + i, (size_t)l); b[l] = 0;
            int id = vocab_lookup(t, b);
            if (id >= 0 && (t->types[id] == 3 || t->types[id] == 4)) { *id_out = id; return l; }
            return 0;
        }
        return 0;
    }
    if (t->o200k) {                                          /* any <|...|> control token */
        if (i + 4 > n || s[i + 1] != '|') return 0;
        for (int j = i + 2; j + 1 < n && j < i + 48; j++) if (s[j] == '|' && s[j + 1] == '>') {
            char b[64]; int l = j + 2 - i; memcpy(b, s + i, (size_t)l); b[l] = 0;
            int id = vocab_lookup(t, b);
            if (id < 0) return 0;
            *id_out = id; return l;
        }
        return 0;
    }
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

/* Gemma: every line is one piece (a run of newlines is another); merges by rank with a heap */
typedef struct { int rank, l, a, b, res; } gm_ent;
static int gm_less(const gm_ent *x, const gm_ent *y) { return x->rank != y->rank ? x->rank < y->rank : x->l < y->l; }
typedef struct { gm_ent *h; int n, cap; } gm_heap;
static void gm_push(tokenizer *t, gm_heap *H, const int *id, int l, int r) {
    gm_ent e = { 0, l, id[l], id[r], 0 }; if (e.a < 0 || e.b < 0 || !merge_find(t, e.a, e.b, &e.rank, &e.res)) return;
    if (H->n == H->cap) { H->cap = H->cap ? 2 * H->cap : 1024; H->h = (gm_ent *)realloc(H->h, sizeof(gm_ent) * (size_t)H->cap); }
    int k = H->n++; while (k && gm_less(&e, &H->h[(k - 1) / 2])) { H->h[k] = H->h[(k - 1) / 2]; k = (k - 1) / 2; } H->h[k] = e;
}
static gm_ent gm_pop(gm_heap *H) {
    gm_ent top = H->h[0], e = H->h[--H->n]; int k = 0;
    for (int c; (c = 2 * k + 1) < H->n; k = c) { if (c + 1 < H->n && gm_less(&H->h[c + 1], &H->h[c])) c++; if (!gm_less(&H->h[c], &e)) break; H->h[k] = H->h[c]; }
    H->h[k] = e; return top;
}
static int gm_piece(tokenizer *t, const char *s, int n, int *out, int nout, int max_out) {
    if (s[0] == '\n' && n < 64) { char b[64]; memcpy(b, s, (size_t)n); b[n] = 0; int id = vocab_lookup(t, b); if (id >= 0) { if (nout < max_out) out[nout++] = id; return nout; } }
    int *id = (int *)malloc(sizeof(int) * 4 * (size_t)n), *at = id + n, *nx = at + n, *pv = nx + n, k = 0;
    for (int i = 0; i < n; k++) {
        const unsigned char c = (unsigned char)s[i]; int l = c < 0x80 ? 1 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4; if (i + l > n) l = 1;
        char b[8]; memcpy(b, s + i, (size_t)l); b[l] = 0; id[k] = vocab_lookup(t, c == ' ' ? "\xe2\x96\x81" : b); at[k] = i; pv[k] = k - 1; nx[k] = k + 1; i += l;
    }
    nx[k - 1] = -1; gm_heap H = { 0 }; char *dead = (char *)calloc((size_t)k, 1);
    for (int i = 0; i + 1 < k; i++) gm_push(t, &H, id, i, i + 1);
    while (H.n) {
        gm_ent e = gm_pop(&H); int r = dead[e.l] ? -1 : nx[e.l]; if (r < 0 || id[e.l] != e.a || id[r] != e.b) continue;
        id[e.l] = e.res; dead[r] = 1; nx[e.l] = nx[r]; if (nx[r] >= 0) pv[nx[r]] = e.l;
        if (pv[e.l] >= 0) gm_push(t, &H, id, pv[e.l], e.l);
        if (nx[e.l] >= 0) gm_push(t, &H, id, e.l, nx[e.l]);
    }
    for (int i = 0; i >= 0; i = nx[i]) {
        if (id[i] >= 0) { if (nout < max_out) out[nout++] = id[i]; continue; }
        for (int j = at[i]; j < (nx[i] >= 0 ? at[nx[i]] : n); j++) if (nout < max_out) out[nout++] = t->byte_id[(unsigned char)s[j]];
    }
    free(H.h); free(dead); free(id); return nout;
}
static int gm_encode(tokenizer *t, const char *s, int *out, int max_out, int special) {
    int nout = 0, n = (int)strlen(s), i = 0, id;
    while (i < n) {
        int l = special && s[i] == '<' ? special_match(t, s, n, i, &id) : 0;
        if (l > 0) { if (nout < max_out) out[nout++] = id; i += l; continue; }
        int j = i + 1; const int nl = s[i] == '\n';
        while (j < n && (s[j] == '\n') == nl && !(special && s[j] == '<' && special_match(t, s, n, j, &id) > 0)) j++;
        nout = gm_piece(t, s + i, j - i, out, nout, max_out); i = j;
    }
    return nout;
}
int tok_encode(tokenizer *t, const char *text, int *out, int max_out, int parse_special) {
    if (t->gemma) return gm_encode(t, text, out, max_out, parse_special);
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
        int j = t->o200k ? next_pretoken_o200k(text, n, i, t->tekken) : next_pretoken(text, n, i);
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
        if (t->o200k && len <= 64) {                          /* a pre-token that is itself in the vocabulary */
            char b[64 * 6 + 1]; int o = 0;
            for (int k = 0; k < len; k++) for (const char *p = t->b2u[(unsigned char)text[i + k]]; *p; p++) b[o++] = *p;
            b[o] = 0; int id = vocab_lookup(t, b);
            if (id >= 0) { if (nout < max_out) out[nout++] = id; i = j; continue; }
        }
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
    if (t->gemma) {
        unsigned b; if (t->types && t->types[id] == 3) return 0;
        if (strlen(s) == 6 && !strncmp(s, "<0x", 3) && sscanf(s, "<0x%2X>", &b) == 1) { if (max_out > 0) out[len++] = (char)b; return len; }
        while (*s && len < max_out) { if (!strncmp(s, "\xe2\x96\x81", 3)) { out[len++] = ' '; s += 3; } else out[len++] = *s++; }
        return len;
    }
    while (*s) {
        int cp = utf8_dec(&s);
        int b = (cp >= 0 && cp < 0x10000) ? t->u2b[cp] : -1;
        if (b >= 0 && len < max_out) out[len++] = (char)b;
    }
    return len;
}
