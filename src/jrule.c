#include "jrule.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The input is first changed to a small, canonical JSON spelling.  In strings
 * every Unicode code point becomes one or two lowercase \u escapes.  Thus a
 * schema name and a generated name have the same bytes even when the input
 * uses raw UTF-8, a different escape, or a surrogate pair. */
enum { N_ANY, N_OBJ, N_ARR, N_STR, N_NUM, N_INT, N_NUMSET, N_LIT, N_OR, N_NEVER, N_ALIAS };
typedef struct {
    char *core;                 /* normalized, nonzero decimal coefficient */
    int64_t exp;                /* core * 10^exp */
    int negative, zero;
} num_key;
typedef struct {
    char *digits;               /* coefficient digits, only for N_NUMSET */
    size_t len, cap;
    int64_t frac, exp, trail;
    int negative, exp_neg, exp_overflow, started;
} num_state;
typedef struct {
    int type, n, min, max;       /* n: names, literals or alternatives */
    char **text;                 /* OBJ names, LIT canonical JSON values */
    int *kid, more;              /* OBJ values/unknown schema; ARR items; OR/ALIAS children */
    uint64_t need;               /* OBJ required names (at most 64) */
    num_key *keys;               /* NUMSET normalized numeric values */
} node;
enum { F_VAL, F_OPEN, F_KEY, F_KEY_UNKNOWN, F_COLON, F_NEXT, F_COMMA, F_AOPEN, F_ANEXT, F_STR, F_NUM, F_LIT };
typedef struct {
    int node;
    uint8_t ph, sub;
    int lo, hi, pos;             /* names/literals: range and byte; arrays: item count */
    uint64_t seen;               /* OBJ: names already present */
    num_state num;
} frame;
typedef struct { int n, cap, done; frame *f; } way;
typedef struct { way *w; int n, cap; } ways;
typedef struct {
    int mode, utf8, lo, hi, digits;
    uint32_t cp, high;
    unsigned char lead;
    int total;
} jcanon;
struct jrule {
    node *v;
    int n;
    const jval_t **from;
    const jval_t *root;
    int obj_any;
    char *err;
    size_t errn;
    ways now;
    jcanon canon;
};

enum { JRULE_MAX_WAYS = 256, JRULE_MAX_DEPTH = 256 };
/* ---------- owned automaton states ---------- */
static void frame_free(frame *f) {
    free(f->num.digits);
    f->num.digits = NULL;
    f->num.len = f->num.cap = 0;
}
static int frame_copy(frame *d, const frame *s) {
    *d = *s;
    d->num.digits = NULL;
    d->num.cap = 0;
    if (s->num.digits) {
        d->num.digits = (char *)malloc(s->num.cap ? s->num.cap : 1);
        if (!d->num.digits) return 0;
        if (s->num.len) memcpy(d->num.digits, s->num.digits, s->num.len);
        d->num.cap = s->num.cap;
    }
    return 1;
}
static void way_free(way *w) {
    for (int i = 0; i < w->n; i++) frame_free(&w->f[i]);
    free(w->f);
    w->f = NULL;
    w->n = w->cap = w->done = 0;
}
static int way_copy(way *d, const way *s) {
    d->n = s->n;
    d->cap = s->n;
    d->done = s->done;
    d->f = NULL;
    if (s->n) {
        d->f = (frame *)malloc((size_t)s->n * sizeof *d->f);
        if (!d->f) { d->n = d->cap = d->done = 0; return 0; }
        for (int i = 0; i < s->n; i++) {
            if (!frame_copy(&d->f[i], &s->f[i])) {
                d->n = i;
                way_free(d);
                return 0;
            }
        }
    }
    return 1;
}
static int frame_equal(const frame *a, const frame *b) {
    if (a->node != b->node || a->ph != b->ph || a->sub != b->sub ||
        a->lo != b->lo || a->hi != b->hi || a->pos != b->pos || a->seen != b->seen ||
        a->num.len != b->num.len || a->num.frac != b->num.frac || a->num.exp != b->num.exp ||
        a->num.trail != b->num.trail || a->num.negative != b->num.negative ||
        a->num.exp_neg != b->num.exp_neg || a->num.exp_overflow != b->num.exp_overflow ||
        a->num.started != b->num.started) return 0;
    return a->num.len == 0 || !memcmp(a->num.digits, b->num.digits, a->num.len);
}
static int way_equal(const way *a, const way *b) {
    if (a->n != b->n || a->done != b->done) return 0;
    for (int i = 0; i < a->n; i++) if (!frame_equal(&a->f[i], &b->f[i])) return 0;
    return 1;
}
static void ways_clear(ways *a) {
    for (int i = 0; i < a->n; i++) way_free(&a->w[i]);
    a->n = 0;
}
static void ways_free(ways *a) {
    ways_clear(a);
    free(a->w);
    a->w = NULL;
    a->cap = 0;
}
static void way_move(ways *o, way *w) {
    for (int i = 0; i < o->n; i++) if (way_equal(&o->w[i], w)) { way_free(w); return; }
    if (o->n >= JRULE_MAX_WAYS) { way_free(w); return; }
    if (o->n == o->cap) {
        int cap = o->cap ? o->cap * 2 : 8;
        if (cap > JRULE_MAX_WAYS) cap = JRULE_MAX_WAYS;
        way *p = (way *)realloc(o->w, (size_t)cap * sizeof *p);
        if (!p) { way_free(w); return; }
        o->w = p;
        o->cap = cap;
    }
    o->w[o->n++] = *w;
    w->f = NULL;
    w->n = w->cap = w->done = 0;
}
static void keep(ways *o, const way *w) {
    way d;
    if (!way_copy(&d, w)) return;
    way_move(o, &d);
}
static int push(way *w, int nd, int ph) {
    if (w->n >= JRULE_MAX_DEPTH) return 0;
    if (w->n == w->cap) {
        int cap = w->cap ? w->cap * 2 : 4;
        if (cap > JRULE_MAX_DEPTH) cap = JRULE_MAX_DEPTH;
        frame *p = (frame *)realloc(w->f, (size_t)cap * sizeof *p);
        if (!p) return 0;
        w->f = p;
        w->cap = cap;
    }
    w->f[w->n++] = (frame){ .node = nd, .ph = (uint8_t)ph };
    return 1;
}
static void pop(way *w) {
    if (w->n <= 0) return;
    frame_free(&w->f[--w->n]);
    if (!w->n) w->done = 1;
}

/* ---------- numbers ---------- */
static int isws(int c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }
static int jx_hex(int c) {
    if (c >= '0' && c <= '9') return c - '0';
    if ((c | 32) >= 'a' && (c | 32) <= 'f') return (c | 32) - 'a' + 10;
    return -1;
}
static void num_digit(frame *f, int d, int save) {
    num_state *n = &f->num;
    if (save) {
        if (n->len == n->cap) {
            size_t cap = n->cap ? n->cap * 2 : 32;
            char *p = (char *)realloc(n->digits, cap);
            if (!p) abort();
            n->digits = p;
            n->cap = cap;
        }
        n->digits[n->len++] = (char)('0' + d);
    }
    if (d && !n->started) { n->started = 1; n->trail = 0; }
    else if (n->started) n->trail = d ? 0 : n->trail + 1;
}
/* sub: 0 start, 1 after -, 2 leading zero, 3 integer digits, 4 dot,
 * 5 fractional digits, 6 exponent, 7 exponent sign, 8 exponent digits. */
static int in_number(frame *f, int c, int whole, int save) {
    (void)whole;               /* integer is a mathematical constraint, not a lexical one */
    const int d = c >= '0' && c <= '9';
    int old = f->sub, s = 0, coefficient = 0, fractional = 0, exponent = 0;
    switch (old) {
    case 0: if (c == '-') { s = 1; f->num.negative = 1; } else if (c == '0') { s = 2; coefficient = 1; } else if (d) { s = 3; coefficient = 1; } break;
    case 1: if (c == '0') { s = 2; coefficient = 1; } else if (d) { s = 3; coefficient = 1; } break;
    case 2:
        if (c == '.') s = 4;
        else if ((c | 32) == 'e') s = 6;
        break;
    case 3:
        if (d) { s = 3; coefficient = 1; }
        else if (c == '.') s = 4;
        else if ((c | 32) == 'e') s = 6;
        break;
    case 4: if (d) { s = 5; coefficient = fractional = 1; } break;
    case 5: if (d) { s = 5; coefficient = fractional = 1; } else if ((c | 32) == 'e') s = 6; break;
    case 6: if (d) { s = 8; exponent = 1; } else if (c == '+' || c == '-') { s = 7; f->num.exp_neg = c == '-'; } break;
    case 7: case 8: if (d) { s = 8; exponent = 1; } break;
    }
    if (!s) return 0;
    if (coefficient) num_digit(f, c - '0', save);
    if (fractional) f->num.frac++;
    if (exponent) {
        int digit = c - '0';
        if (f->num.exp > (INT64_MAX - digit) / 10) f->num.exp_overflow = 1;
        else if (!f->num.exp_overflow) f->num.exp = f->num.exp * 10 + digit;
    }
    f->sub = (uint8_t)s;
    f->pos++;
    return 1;
}
static int number_syntax_done(const frame *f) { return f->sub == 2 || f->sub == 3 || f->sub == 5 || f->sub == 8; }
static int64_t number_exponent(const frame *f) {
    if (f->num.exp_overflow) return 0;
    return f->num.exp_neg ? -f->num.exp : f->num.exp;
}
static int number_integer(const frame *f) {
    if (!number_syntax_done(f)) return 0;
    if (!f->num.started) return 1;                 /* all digits are zero */
    if (f->num.exp_overflow) return !f->num.exp_neg;
    __int128 drop = (__int128)f->num.frac - number_exponent(f);
    return drop <= 0 || drop <= f->num.trail;
}
static int key_from_frame(const frame *f, num_key *key) {
    memset(key, 0, sizeof *key);
    const num_state *n = &f->num;
    size_t first = n->len, last = n->len;
    for (size_t i = 0; i < n->len; i++) if (n->digits[i] != '0') { first = i; break; }
    if (first == n->len) { key->zero = 1; return 0; }
    for (size_t i = n->len; i-- > 0;) if (n->digits[i] != '0') { last = i; break; }
    key->negative = n->negative;
    key->core = (char *)malloc(last - first + 2);
    if (!key->core) abort();
    memcpy(key->core, n->digits + first, last - first + 1);
    key->core[last - first + 1] = 0;
    __int128 e = (__int128)number_exponent(f) - n->frac + (int64_t)(n->len - 1 - last);
    if (n->exp_overflow || e < INT64_MIN || e > INT64_MAX) { free(key->core); key->core = NULL; return -1; }
    key->exp = (int64_t)e;
    return 0;
}
static int frame_matches_key(const frame *f, const num_key *key) {
    const num_state *n = &f->num;
    size_t first = n->len, last = n->len;
    for (size_t i = 0; i < n->len; i++) if (n->digits[i] != '0') { first = i; break; }
    if (first == n->len) return key->zero;
    if (key->zero || n->exp_overflow || n->negative != key->negative) return 0;
    for (size_t i = n->len; i-- > 0;) if (n->digits[i] != '0') { last = i; break; }
    size_t len = last - first + 1;
    if (strlen(key->core) != len || memcmp(key->core, n->digits + first, len)) return 0;
    __int128 e = (__int128)number_exponent(f) - n->frac + (int64_t)(n->len - 1 - last);
    return e == key->exp;
}
/* A numeric set contains exact values, not merely numbers with a valid syntax.
 * Keep a prefix only while at least one key can still be produced by appending
 * a valid suffix.  In particular, do not let an impossible exponent grow for
 * an unbounded amount of input. */
static int number_exponent_prefix(const frame *f, __int128 need) {
    const num_state *n = &f->num;
    if (need < -(__int128)INT64_MAX || need > (__int128)INT64_MAX) return 0;
    if (f->sub == 6) return 1;                 /* sign and digits are still open */
    if (f->sub == 7) return need == 0 || ((need < 0) == (int)n->exp_neg);
    if (f->sub != 8 || n->exp_overflow) return 0;
    if (need == 0) return n->exp == 0;         /* appended digits cannot reduce it */
    if ((need < 0) != (int)n->exp_neg) return 0;
    __int128 magnitude = need < 0 ? -need : need;
    /* Appending k exponent digits to magnitude m gives m*10^k + x,
     * where 0 <= x < 10^k.  Twenty places cover every int64 magnitude. */
    __int128 scale = 1;
    for (int k = 0; k < 20; k++) {
        const __int128 base = (__int128)n->exp * scale;
        if (magnitude < base) return 0;
        if (magnitude < base + scale) return 1;
        scale *= 10;
    }
    return 0;
}
static int number_key_prefix(const num_key *key, const frame *f) {
    const num_state *n = &f->num;
    if (key->zero) {
        for (size_t i = 0; i < n->len; i++) if (n->digits[i] != '0') return 0;
        return 1;                              /* zero ignores sign and exponent */
    }
    if (f->sub == 1) { if (!key->negative) return 0; }
    else if (f->sub != 0 && n->negative != key->negative) return 0;

    size_t first = 0;
    while (first < n->len && n->digits[first] == '0') first++;
    if (first == n->len) return f->sub < 6;     /* no coefficient digits after e */
    const size_t len = strlen(key->core);
    /* A final nonzero coefficient is zero* + key->core + zero*.  The first
     * nonzero digit fixes the number of leading zeroes. */
    for (size_t i = 0; i < n->len; i++) {
        const char want = i < first ? '0' : i - first < len ? key->core[i - first] : '0';
        if (n->digits[i] != want) return 0;
    }
    if (f->sub < 6) return 1;                  /* a decimal point/exponent is still open */
    if (n->len - first < len || n->frac < 0 || (__int128)n->frac > (__int128)n->len) return 0;

    /* With no more coefficient digits, the decimal position and exponent are
     * fixed.  For 0^a core 0^b with q integer digits, the required explicit
     * exponent is key->exp + a + len(core) - q. */
    const __int128 q = (__int128)n->len - n->frac;
    if (q <= 0 || q > (__int128)n->len || (first && q != 1)) return 0;
    const __int128 need = (__int128)key->exp + (__int128)first + (__int128)len - q;
    return number_exponent_prefix(f, need);
}
static int number_prefix(const node *v, const frame *f) {
    if (v->type != N_NUMSET) return 1;
    for (int i = 0; i < v->n; i++) if (number_key_prefix(&v->keys[i], f)) return 1;
    return 0;
}
static int number_valid(const node *v, const frame *f) {
    if (!number_syntax_done(f)) return 0;
    if (v->type == N_INT) return number_integer(f);
    if (v->type == N_NUMSET) {
        for (int i = 0; i < v->n; i++) if (frame_matches_key(f, &v->keys[i])) return 1;
        return 0;
    }
    return 1;
}
static int number_key_from_text(const char *text, num_key *key) {
    frame f = {0};
    f.num.negative = text[0] == '-';
    size_t n = strlen(text), at = f.num.negative ? 1 : 0;
    for (; at < n; at++) if (!in_number(&f, (uint8_t)text[at], 0, 1)) { frame_free(&f); return -1; }
    int rc = number_syntax_done(&f) ? key_from_frame(&f, key) : -1;
    frame_free(&f);
    return rc;
}

/* ---------- schema to nodes ---------- */
static int bad(jrule *r, const char *why, const char *what) {
    if (r->err && r->errn && !r->err[0]) snprintf(r->err, r->errn, "JSON schema: %s%s%s", why, what ? " " : "", what ? what : "");
    return -1;
}
static int annotation(const char *k) {
    static const char *const a[] = { "$defs", "$schema", "$id", "$anchor", "$comment", "title", "description", "default", "examples", "deprecated", "readOnly", "writeOnly", "strict" };
    for (size_t i = 0; i < sizeof a / sizeof *a; i++) if (!strcmp(k, a[i])) return 1;
    return 0;
}
static int supported_keyword(const char *k) {
    static const char *const a[] = { "$ref", "const", "enum", "anyOf", "oneOf", "allOf", "type", "properties", "required", "additionalProperties", "items", "minItems", "maxItems", "minLength", "maxLength" };
    for (size_t i = 0; i < sizeof a / sizeof *a; i++) if (!strcmp(k, a[i])) return 1;
    return annotation(k);
}
static int check_keywords(jrule *r, const jval_t *s) {
    for (size_t i = 0; i < s->count; i++) {
        if (!supported_keyword(s->keys[i])) return bad(r, "unsupported keyword", s->keys[i]);
        for (size_t j = 0; j < i; j++) if (!strcmp(s->keys[j], s->keys[i])) return bad(r, "duplicate keyword", s->keys[i]);
    }
    return 0;
}
static int sibling_keyword(const jval_t *s, const char *keep) {
    for (size_t i = 0; i < s->count; i++) if (strcmp(s->keys[i], keep) && !annotation(s->keys[i])) return 1;
    return 0;
}
#define JRULE_MAX_NODES 8192
#define JRULE_MAX_ALTS  1024
static int add(jrule *r, int type, const jval_t *from) {
    if (r->n >= JRULE_MAX_NODES) return bad(r, "schema has too many nodes", NULL);
    node *v = (node *)realloc(r->v, sizeof *v * (size_t)(r->n + 1));
    const jval_t **f = (const jval_t **)realloc(r->from, sizeof *f * (size_t)(r->n + 1));
    if (!v || !f) abort();
    r->v = v;
    r->from = f;
    f[r->n] = from;
    v[r->n] = (node){ .type = type, .max = -1, .more = -1 };
    return r->n++;
}
static size_t canon_utf8(const unsigned char *p, size_t n, uint32_t *cp) {
    if (!n) return 0;
    if (p[0] < 0x80) { *cp = p[0]; return 1; }
    int z, min;
    if (p[0] >= 0xC2 && p[0] <= 0xDF) { z = 2; min = 0x80; }
    else if (p[0] >= 0xE0 && p[0] <= 0xEF) { z = 3; min = 0x800; }
    else if (p[0] >= 0xF0 && p[0] <= 0xF4) { z = 4; min = 0x10000; }
    else return 0;
    if (n < (size_t)z) return 0;
    for (int i = 1; i < z; i++) if ((p[i] & 0xC0) != 0x80) return 0;
    if (z == 2) *cp = (uint32_t)(p[0] & 0x1F) << 6 | (p[1] & 0x3F);
    else if (z == 3) *cp = (uint32_t)(p[0] & 0x0F) << 12 | (uint32_t)(p[1] & 0x3F) << 6 | (p[2] & 0x3F);
    else *cp = (uint32_t)(p[0] & 7) << 18 | (uint32_t)(p[1] & 0x3F) << 12 | (uint32_t)(p[2] & 0x3F) << 6 | (p[3] & 0x3F);
    return *cp >= (uint32_t)min && *cp <= 0x10FFFF && (*cp < 0xD800 || *cp > 0xDFFF) ? (size_t)z : 0;
}
static void canon_cp(sb_t *s, uint32_t cp) {
    if (cp <= 0xFFFF) sb_printf(s, "\\u%04x", (unsigned)cp);
    else {
        cp -= 0x10000;
        sb_printf(s, "\\u%04x\\u%04x", (unsigned)(0xD800 + (cp >> 10)), (unsigned)(0xDC00 + (cp & 0x3FF)));
    }
}
static int canon_string(sb_t *s, const char *p, size_t n) {
    sb_append_char(s, '"');
    for (size_t i = 0; i < n;) {
        uint32_t cp = 0;
        size_t z = canon_utf8((const unsigned char *)p + i, n - i, &cp);
        if (!z) return -1;
        canon_cp(s, cp);
        i += z;
    }
    sb_append_char(s, '"');
    return 0;
}
static char *name_text_n(const char *k, size_t n) {
    sb_t s;
    sb_init(&s);
    if (canon_string(&s, k, n) < 0) { sb_free(&s); return NULL; }
    return s.data;
}
static char *name_text(const char *k) { return name_text_n(k, strlen(k)); }
static int lit(jrule *r, const jval_t *from, const jval_t *const *v, size_t n) {
    const int i = add(r, N_LIT, from);
    if (i < 0) return -1;
    char **t = (char **)calloc(n + 1, sizeof *t);
    if (!t) abort();
    for (size_t k = 0; k < n; k++) {
        sb_t s;
        sb_init(&s);
        if (v[k]->type == J_STR) {
            if (canon_string(&s, v[k]->str ? v[k]->str : "", v[k]->slen) < 0) { sb_free(&s); return -1; }
        } else if (v[k]->type == J_NULL) sb_append(&s, "null");
        else if (v[k]->type == J_BOOL) sb_append(&s, v[k]->b ? "true" : "false");
        else { sb_free(&s); return bad(r, "only scalar string, boolean and null constants are supported", NULL); }
        t[k] = s.data;
        size_t j = k;
        while (j && strcmp(t[j - 1], t[j]) > 0) { char *x = t[j - 1]; t[j - 1] = t[j]; t[j] = x; j--; }
    }
    r->v[i].text = t;
    r->v[i].n = (int)n;
    return i;
}
static int words(jrule *r, const char *a, const char *b) {
    const int i = add(r, N_LIT, NULL);
    if (i < 0) return -1;
    char **t = (char **)calloc(3, sizeof *t);
    if (!t) abort();
    t[0] = strdup(a);
    if (b) t[1] = strdup(b);
    r->v[i].text = t;
    r->v[i].n = b ? 2 : 1;
    return i;
}
static int numset(jrule *r, const jval_t *from, const jval_t *const *values, size_t n) {
    const int i = add(r, N_NUMSET, from);
    if (i < 0) return -1;
    num_key *keys = (num_key *)calloc(n, sizeof *keys);
    if (!keys) abort();
    for (size_t k = 0; k < n; k++) {
        if (values[k]->type != J_NUM || !values[k]->num_text || number_key_from_text(values[k]->num_text, &keys[k]) < 0) {
            for (size_t j = 0; j < k; j++) free(keys[j].core);
            free(keys);
            return bad(r, "numeric constant has an unsupported exponent", NULL);
        }
    }
    r->v[i].keys = keys;
    r->v[i].n = (int)n;
    return i;
}
static const jval_t *follow(const jrule *r, const char *ref) {
    const jval_t *v = r->root;
    if (!ref || *ref++ != '#') return NULL;
    while (v && *ref == '/') {
        ref++;
        sb_t part;
        sb_init(&part);
        while (*ref && *ref != '/') {
            if (*ref == '~') {
                if (ref[1] == '0') { sb_append_char(&part, '~'); ref += 2; }
                else if (ref[1] == '1') { sb_append_char(&part, '/'); ref += 2; }
                else { sb_free(&part); return NULL; }
            } else sb_append_char(&part, *ref++);
        }
        if (!part.data) sb_append(&part, "");
        if (v->type == J_OBJ) v = j_get(v, part.data);
        else if (v->type == J_ARR) {
            const char *p = part.data;
            if (!*p || (p[0] == '0' && p[1]) || strspn(p, "0123456789") != strlen(p)) v = NULL;
            else {
                unsigned long long at = strtoull(p, NULL, 10);
                v = at < v->count ? v->items[at] : NULL;
            }
        } else v = NULL;
        sb_free(&part);
    }
    return *ref ? NULL : v;
}
static int build(jrule *r, const jval_t *s, int depth);
static int limit(const jval_t *s, const char *key, int def, int *out) {
    const jval_t *v = j_get(s, key);
    if (!v) { *out = def; return 0; }
    if (v->type != J_NUM) return -1;
    if (!v->num_text) {
        /* Programmatically built DOM values have no decimal lexeme to inspect. */
        if (!isfinite(v->num) || trunc(v->num) != v->num || v->num < 0 || v->num > INT_MAX) return -1;
        *out = (int)v->num;
        return 0;
    }
    num_key k;
    if (number_key_from_text(v->num_text, &k) < 0) return -1;
    if (k.zero) { *out = 0; return 0; }
    if (k.negative || k.exp < 0) { free(k.core); return -1; }
    const size_t len = strlen(k.core);
    if (k.exp > 10 || len + (size_t)k.exp > 10) { free(k.core); return -1; }
    int64_t n = 0;
    for (size_t i = 0; i < len; i++) n = n * 10 + (k.core[i] - '0');
    for (int64_t i = 0; i < k.exp; i++) n *= 10;
    free(k.core);
    if (n > INT_MAX) return -1;
    *out = (int)n;
    return 0;
}
static int validate_keywords(jrule *r, const jval_t *s) {
    const jval_t *p = j_get(s, "properties"), *q = j_get(s, "required"), *a = j_get(s, "additionalProperties"), *it = j_get(s, "items");
    int x;
    if (p && p->type != J_OBJ) return bad(r, "properties must be an object", NULL);
    if (q && q->type != J_ARR) return bad(r, "required must be an array", NULL);
    if (q) for (size_t i = 0; i < q->count; i++) {
        const jval_t *name = q->items[i];
        if (name->type != J_STR || memchr(name->str, '\0', name->slen)) return bad(r, "required names must be strings without NUL", NULL);
        for (size_t j = 0; j < i; j++) if (q->items[j]->type == J_STR && q->items[j]->slen == name->slen && !memcmp(q->items[j]->str, name->str, name->slen)) return bad(r, "duplicate required name", NULL);
    }
    if (a && a->type != J_OBJ && a->type != J_BOOL) return bad(r, "additionalProperties must be a schema or boolean", NULL);
    if (it && it->type != J_OBJ && it->type != J_BOOL) return bad(r, "tuple items are not supported", NULL);
    if (limit(s, "minItems", 0, &x) < 0 || limit(s, "maxItems", -1, &x) < 0 || limit(s, "minLength", 0, &x) < 0 || limit(s, "maxLength", -1, &x) < 0) return bad(r, "invalid length or item limit", NULL);
    return 0;
}
static int object_node(jrule *r, const jval_t *from, char **names, int *kids, int *required, int n, int more) {
    const int i = add(r, N_OBJ, from);
    if (i < 0) return -1;
    node *v = &r->v[i];
    v->text = (char **)calloc((size_t)n + 1, sizeof *v->text);
    v->kid = (int *)calloc((size_t)n + 1, sizeof *v->kid);
    if (!v->text || !v->kid) abort();
    /* insertion sort all three parallel arrays */
    for (int k = 0; k < n; k++) { v->text[k] = names[k]; v->kid[k] = kids[k]; }
    for (int k = 1; k < n; k++) {
        char *name = v->text[k];
        int kid = v->kid[k], req = required[k], j = k;
        while (j && strcmp(v->text[j - 1], name) > 0) {
            v->text[j] = v->text[j - 1]; v->kid[j] = v->kid[j - 1]; required[j] = required[j - 1]; j--;
        }
        v->text[j] = name; v->kid[j] = kid; required[j] = req;
    }
    v->n = n;
    v->more = more;
    for (int k = 0; k < n; k++) if (required[k]) v->need |= 1ull << k;
    return i;
}
static void free_names(char **names, int n) {
    if (names) { for (int i = 0; i < n; i++) free(names[i]); free(names); }
}
static int object_schema(jrule *r, const jval_t *s, int depth) {
    const jval_t *p = j_get(s, "properties"), *q = j_get(s, "required"), *a = j_get(s, "additionalProperties");
    const size_t np = p ? p->count : 0, nr = q ? q->count : 0;
    /* Duplicate properties are rejected below.  With at most 64 declared
     * names, more than 64 required names necessarily adds a new name. */
    if (np > 64 || nr > 64) return bad(r, "more than 64 object names", NULL);
    int more;
    if (!a || (a->type == J_BOOL && a->b)) more = 0;             /* standard default */
    else if (a->type == J_BOOL) more = -1;
    else { more = build(r, a, depth + 1); if (more < 0) return -1; }
    const size_t cap = np + nr + 1;
    char **names = (char **)calloc(cap, sizeof *names);
    int *kids = (int *)calloc(cap, sizeof *kids);
    int *required = (int *)calloc(cap, sizeof *required);
    if (!names || !kids || !required) abort();
    int n = 0;
    for (size_t k = 0; k < np; k++) {
        const int c = build(r, p->items[k], depth + 1);
        if (c < 0) goto fail;
        char *x = name_text(p->keys[k]);
        if (!x) { bad(r, "invalid property name", NULL); goto fail; }
        for (int j = 0; j < n; j++) if (!strcmp(names[j], x)) { free(x); bad(r, "duplicate property", p->keys[k]); goto fail; }
        names[n] = x; kids[n] = c; required[n++] = 0;
    }
    for (size_t k = 0; k < nr; k++) {
        const jval_t *name = q->items[k];
        char *x = name_text_n(name->str, name->slen);
        if (!x) { bad(r, "invalid required name", NULL); goto fail; }
        int at = -1;
        for (int j = 0; j < n; j++) if (!strcmp(names[j], x)) { at = j; break; }
        if (at >= 0) { free(x); required[at] = 1; continue; }
        if (more < 0) { free(x); bad(r, "required name is forbidden by additionalProperties", NULL); goto fail; }
        if (n >= 64) { free(x); bad(r, "more than 64 object names", NULL); goto fail; }
        names[n] = x; kids[n] = more; required[n++] = 1;
    }
    const int i = object_node(r, s, names, kids, required, n, more);
    free(names); free(kids); free(required);                     /* node owns names */
    return i;
fail:
    free_names(names, n); free(kids); free(required); return -1;
}
static int one_type(jrule *r, const jval_t *s, const char *t, int depth) {
    if (!strcmp(t, "null")) return words(r, "null", NULL);
    if (!strcmp(t, "boolean")) return words(r, "false", "true");
    if (!strcmp(t, "number")) return add(r, N_NUM, NULL);
    if (!strcmp(t, "integer")) return add(r, N_INT, NULL);
    if (!strcmp(t, "string")) {
        int min, max;
        if (limit(s, "minLength", 0, &min) < 0 || limit(s, "maxLength", -1, &max) < 0 || (max >= 0 && min > max)) return bad(r, "invalid string length limits", NULL);
        const int i = add(r, N_STR, NULL); if (i < 0) return -1; r->v[i].min = min; r->v[i].max = max; return i;
    }
    if (!strcmp(t, "array")) {
        int min, max;
        if (limit(s, "minItems", 0, &min) < 0 || limit(s, "maxItems", -1, &max) < 0 || (max >= 0 && min > max)) return bad(r, "invalid array item limits", NULL);
        const int i = add(r, N_ARR, NULL);
        if (i < 0) return -1;
        r->v[i].min = min; r->v[i].max = max;
        const jval_t *it = j_get(s, "items");
        int k = 0;                                               /* omitted items means any JSON value */
        if (it) { k = build(r, it, depth + 1); if (k < 0) return -1; }
        r->v[i].more = k;
        return i;
    }
    if (strcmp(t, "object")) return bad(r, "unknown type", t);
    return object_schema(r, s, depth);
}
static int or_node(jrule *r, const jval_t *from, int *kids, int n) {
    const int i = add(r, N_OR, from);
    if (i < 0) return -1;
    int *copy = (int *)calloc((size_t)n, sizeof *copy);
    if (!copy) abort();
    memcpy(copy, kids, (size_t)n * sizeof *copy);
    r->v[i].kid = copy; r->v[i].n = n;
    return i;
}
static int either_types(jrule *r, const jval_t *from, const jval_t *s, const jval_t *list, int depth) {
    if (list->type != J_ARR || !list->count) return bad(r, "an empty type list", NULL);
    if (list->count > INT_MAX) return bad(r, "too many types", NULL);
    int *kids = (int *)calloc(list->count, sizeof *kids);
    if (!kids) abort();
    for (size_t k = 0; k < list->count; k++) {
        const jval_t *x = list->items[k];
        if (x->type != J_STR || memchr(x->str, '\0', x->slen)) { free(kids); return bad(r, "type list entries must be strings without NUL", NULL); }
        const int c = one_type(r, s, x->str, depth + 1);
        if (c < 0) { free(kids); return -1; }
        kids[k] = c;
    }
    const int i = or_node(r, from, kids, (int)list->count);
    free(kids);
    return i;
}
static int either_schemas(jrule *r, const jval_t *from, const jval_t *list, int depth) {
    if (list->type != J_ARR || !list->count) return bad(r, "an empty list of alternatives", NULL);
    if (list->count > JRULE_MAX_ALTS) return bad(r, "too many alternatives", NULL);
    int *kids = (int *)calloc(list->count, sizeof *kids);
    if (!kids) abort();
    for (size_t k = 0; k < list->count; k++) {
        const jval_t *x = list->items[k];
        if (x->type != J_OBJ && x->type != J_BOOL) { free(kids); return bad(r, "alternatives must be schemas", NULL); }
        const int c = build(r, x, depth + 1);
        if (c < 0) { free(kids); return -1; }
        kids[k] = c;
    }
    const int i = or_node(r, from, kids, (int)list->count);
    free(kids);
    return i;
}
static int all_types(jrule *r, const jval_t *s, int depth) {
    static const char *const types[] = { "null", "boolean", "number", "string", "object", "array" };
    int kids[6];
    for (int k = 0; k < 6; k++) { kids[k] = one_type(r, s, types[k], depth + 1); if (kids[k] < 0) return -1; }
    return or_node(r, s, kids, 6);
}
static int scalar_or_number(jrule *r, const jval_t *from, const jval_t *const *values, size_t n) {
    if (n > JRULE_MAX_ALTS) return bad(r, "too many enum alternatives", NULL);
    int *kids = (int *)calloc(n, sizeof *kids);
    if (!kids) abort();
    int count = 0;
    for (size_t k = 0; k < n; k++) {
        int c;
        if (values[k]->type == J_NUM) {
            const jval_t *one = values[k];
            c = numset(r, from, &one, 1);
        } else if (values[k]->type == J_STR || values[k]->type == J_BOOL || values[k]->type == J_NULL) {
            const jval_t *one = values[k];
            c = lit(r, from, &one, 1);
        } else { free(kids); return bad(r, "composite constants are not supported", NULL); }
        if (c < 0) { free(kids); return -1; }
        kids[count++] = c;
    }
    if (count == 1) { int c = kids[0]; free(kids); return c; }
    const int i = or_node(r, from, kids, count);
    free(kids);
    return i;
}
static int build_inner(jrule *r, const jval_t *s, int depth) {
    const jval_t *x;
    if (check_keywords(r, s) < 0 || validate_keywords(r, s) < 0) return -1;
    if ((x = j_get(s, "$ref"))) {
        if (x->type != J_STR || memchr(x->str, '\0', x->slen) || sibling_keyword(s, "$ref")) return bad(r, "unsupported $ref siblings", NULL);
        const jval_t *t = follow(r, x->str);
        return t && t != s ? build(r, t, depth + 1) : bad(r, "cannot find", x->str);
    }
    if ((x = j_get(s, "const"))) {
        if (sibling_keyword(s, "const")) return bad(r, "const with other constraints is not supported", NULL);
        const jval_t *one = x;
        return scalar_or_number(r, s, &one, 1);
    }
    if ((x = j_get(s, "enum"))) {
        if (x->type != J_ARR || sibling_keyword(s, "enum")) return bad(r, "unsupported enum siblings", NULL);
        return x->count ? scalar_or_number(r, s, (const jval_t *const *)x->items, x->count) : bad(r, "an empty enum", NULL);
    }
    if (j_get(s, "oneOf")) return bad(r, "oneOf is not supported", NULL);
    if ((x = j_get(s, "anyOf"))) {
        if (sibling_keyword(s, "anyOf")) return bad(r, "unsupported anyOf siblings", NULL);
        return either_schemas(r, s, x, depth);
    }
    if ((x = j_get(s, "allOf"))) {
        if (sibling_keyword(s, "allOf")) return bad(r, "unsupported allOf siblings", NULL);
        if (x->type != J_ARR || x->count != 1 || (x->items[0]->type != J_OBJ && x->items[0]->type != J_BOOL)) return bad(r, "allOf with other than one schema is not supported", NULL);
        return build(r, x->items[0], depth + 1);
    }
    x = j_get(s, "type");
    if (x) {
        if (x->type == J_ARR) return either_types(r, s, s, x, depth);
        if (x->type != J_STR || memchr(x->str, '\0', x->slen)) return bad(r, "type must be a string or list without NUL", NULL);
        return one_type(r, s, x->str, depth + 1);
    }
    if (!j_get(s, "properties") && !j_get(s, "required") && !j_get(s, "additionalProperties") &&
        !j_get(s, "items") && !j_get(s, "minItems") && !j_get(s, "maxItems") && !j_get(s, "minLength") && !j_get(s, "maxLength")) return 0;
    /* Applicator keywords constrain only their applicable instance type. */
    return all_types(r, s, depth);
}
static int build(jrule *r, const jval_t *s, int depth) {
    if (s && s->type == J_BOOL) return s->b ? 0 : add(r, N_NEVER, NULL);
    if (!s || s->type != J_OBJ) return bad(r, "a schema must be an object or boolean", NULL);
    for (int i = 1; i < r->n; i++) if (r->from[i] == s) return i;
    if (depth > 128) return bad(r, "too deep", NULL);
    /* An alias reserves the schema before its children are built.  Recursive
     * references therefore find this node instead of recursing in the compiler. */
    const int slot = add(r, N_ALIAS, s);
    if (slot < 0) return -1;
    r->v[slot].kid = (int *)calloc(1, sizeof(int));
    if (!r->v[slot].kid) abort();
    r->v[slot].n = 1;
    const int actual = build_inner(r, s, depth);
    if (actual < 0) return -1;
    r->v[slot].kid[0] = actual;
    return slot;
}

/* ---------- canonical input strings ---------- */
static int canon_emit(char *out, uint32_t cp) {
    static const char hex[] = "0123456789abcdef";
    if (cp <= 0xFFFF) {
        out[0] = '\\'; out[1] = 'u'; out[2] = hex[(cp >> 12) & 15]; out[3] = hex[(cp >> 8) & 15]; out[4] = hex[(cp >> 4) & 15]; out[5] = hex[cp & 15];
        return 6;
    }
    cp -= 0x10000;
    uint32_t hi = 0xD800 + (cp >> 10), lo = 0xDC00 + (cp & 0x3FF);
    const uint32_t pair[2] = { hi, lo };
    for (int k = 0; k < 2; k++) {
        char *o = out + k * 6;
        o[0] = '\\'; o[1] = 'u'; o[2] = hex[(pair[k] >> 12) & 15]; o[3] = hex[(pair[k] >> 8) & 15]; o[4] = hex[(pair[k] >> 4) & 15]; o[5] = hex[pair[k] & 15];
    }
    return 12;
}
/* mode: 0 outside, 1 string, 2 escape, 3 first \u, 4 high-surrogate backslash,
 * 5 high-surrogate u, 6 low-surrogate digits.  utf8 buffers raw UTF-8. */
static int jcanon_next(jcanon *c, unsigned char ch, char *out, size_t *on) {
    *on = 0;
    if (!c->mode) {
        if (ch == '"') { c->mode = 1; out[(*on)++] = '"'; }
        else out[(*on)++] = (char)ch;
        return 1;
    }
    if (c->mode == 1) {
        if (c->utf8) {
            if (ch < c->lo || ch > c->hi) return 0;
            c->cp = (c->cp << 6) | (ch & 0x3F);
            c->utf8--;
            c->lo = 0x80; c->hi = 0xBF;
            if (c->utf8) return 1;
            if (c->cp < 0x80 || c->cp > 0x10FFFF || (c->cp >= 0xD800 && c->cp <= 0xDFFF)) return 0;
            *on = (size_t)canon_emit(out, c->cp);
            return 1;
        }
        if (ch == '"') { c->mode = 0; out[(*on)++] = '"'; return 1; }
        if (ch == '\\') { c->mode = 2; return 1; }
        if (ch < 0x20) return 0;
        if (ch < 0x80) { *on = (size_t)canon_emit(out, ch); return 1; }
        if (ch < 0xC2 || ch > 0xF4) return 0;
        c->total = ch < 0xE0 ? 2 : ch < 0xF0 ? 3 : 4;
        c->lead = ch;
        c->utf8 = c->total - 1;
        c->cp = ch < 0xE0 ? ch & 0x1F : ch < 0xF0 ? ch & 0x0F : ch & 7;
        c->lo = ch == 0xE0 ? 0xA0 : ch == 0xF0 ? 0x90 : 0x80;
        c->hi = ch == 0xED ? 0x9F : ch == 0xF4 ? 0x8F : 0xBF;
        return 1;
    }
    if (c->mode == 2) {
        uint32_t cp;
        switch (ch) {
        case '"': cp = '"'; break; case '\\': cp = '\\'; break; case '/': cp = '/'; break;
        case 'b': cp = '\b'; break; case 'f': cp = '\f'; break; case 'n': cp = '\n'; break;
        case 'r': cp = '\r'; break; case 't': cp = '\t'; break;
        case 'u': c->mode = 3; c->digits = 0; c->cp = 0; return 1;
        default: return 0;
        }
        c->mode = 1;
        *on = (size_t)canon_emit(out, cp);
        return 1;
    }
    if (c->mode == 4) { if (ch != '\\') return 0; c->mode = 5; return 1; }
    if (c->mode == 5) { if (ch != 'u') return 0; c->mode = 6; c->digits = 0; c->cp = 0; return 1; }
    if (c->mode == 3 || c->mode == 6) {
        const int h = jx_hex(ch);
        if (h < 0) return 0;
        c->cp = (c->cp << 4) | (uint32_t)h;
        c->digits++;
        if (c->digits < 4) return 1;
        if (c->mode == 3) {
            if (c->cp >= 0xD800 && c->cp <= 0xDBFF) { c->high = c->cp; c->mode = 4; return 1; }
            if (c->cp >= 0xDC00 && c->cp <= 0xDFFF) return 0;
            c->mode = 1;
            *on = (size_t)canon_emit(out, c->cp);
            return 1;
        }
        if (c->cp < 0xDC00 || c->cp > 0xDFFF) return 0;
        c->mode = 1;
        *on = (size_t)canon_emit(out, 0x10000 + ((c->high - 0xD800) << 10) + (c->cp - 0xDC00));
        return 1;
    }
    return 0;
}
static int jpending(const jcanon *c) { return c->utf8 || c->mode == 2 || c->mode == 3 || c->mode == 4 || c->mode == 5 || c->mode == 6; }
/* ---------- following the canonical text ---------- */
static int narrow(const node *v, frame *f, int c) {
    int lo = f->lo, hi = f->hi;
    while (lo < hi && ((int)strlen(v->text[lo]) <= f->pos || (uint8_t)v->text[lo][f->pos] != c)) lo++;
    int e = lo;
    while (e < hi && (int)strlen(v->text[e]) > f->pos && (uint8_t)v->text[e][f->pos] == c) e++;
    if (lo == e) return 0;
    f->lo = lo; f->hi = e; f->pos++;
    return 1;
}
static int object_can_add(const node *v, const frame *f) {
    if (v->more >= 0) return 1;
    for (int i = 0; i < v->n; i++) if (!(f->seen >> i & 1)) return 1;
    return 0;
}
static int key_has_unseen(const frame *f) {
    for (int i = f->lo; i < f->hi; i++) if (!(f->seen >> i & 1)) return 1;
    return 0;
}
/* Canonical string contents are \\uXXXX escapes.  Count a code point only
 * after its complete escape (or surrogate pair), so maxLength is not byte based. */
static int string_byte(frame *f, int c, int max) {
    if (f->sub == 0) {
        if (c != '\\' || (max >= 0 && f->seen >= (uint64_t)max)) return 0;
        f->sub = 1;
        return 1;
    }
    if (f->sub == 1) { if (c != 'u') return 0; f->sub = 2; f->pos = 0; f->lo = 0; return 1; }
    if (f->sub == 6) { if (c != '\\') return 0; f->sub = 7; return 1; }
    if (f->sub == 7) { if (c != 'u') return 0; f->sub = 8; f->pos = 0; f->lo = 0; return 1; }
    if (f->sub == 2 || f->sub == 8) {
        const int h = jx_hex(c);
        if (h < 0) return 0;
        f->lo = (f->lo << 4) | h;
        f->pos++;
        if (f->pos < 4) return 1;
        if (f->sub == 2) {
            if (f->lo >= 0xD800 && f->lo <= 0xDBFF) { f->hi = f->lo; f->sub = 6; return 1; }
            if (f->lo >= 0xDC00 && f->lo <= 0xDFFF) return 0;
            f->seen++; f->sub = 0; return 1;
        }
        if (f->lo < 0xDC00 || f->lo > 0xDFFF) return 0;
        (void)f->hi;                 /* the high surrogate was checked above */
        f->seen++; f->sub = 0; return 1;
    }
    return 0;
}
static void step(jrule *r, const way *w0, int c, ways *o);
static void begin_dfs(jrule *r, const way *w0, int nd, int c, ways *o, uint64_t *vis) {
    if (nd < 0 || nd >= r->n) return;
    if (vis[nd >> 6] & (1ULL << (nd & 63))) return;
    vis[nd >> 6] |= (1ULL << (nd & 63));
    const node *v = &r->v[nd];
    if (v->type == N_NEVER) return;
    if (v->type == N_ALIAS || v->type == N_OR) {
        if (v->type == N_ALIAS) begin_dfs(r, w0, v->kid[0], c, o, vis);
        else for (int i = 0; i < v->n; i++) begin_dfs(r, w0, v->kid[i], c, o, vis);
        return;
    }
    way w;
    if (!way_copy(&w, w0)) return;
    frame *f = &w.f[w.n - 1];
    frame_free(f);
    *f = (frame){ .node = nd };
    const int any = v->type == N_ANY;
    if (c == '{' && (any || v->type == N_OBJ)) {
        f->ph = F_OPEN;
        if (any) f->node = r->obj_any;
        keep(o, &w);
    } else if (c == '[' && (any || v->type == N_ARR)) { f->ph = F_AOPEN; keep(o, &w); }
    else if (c == '"' && (any || v->type == N_STR)) { f->ph = F_STR; keep(o, &w); }
    else if (v->type == N_LIT || (any && strchr("tfn", c) && c)) {
        if (any) { f->node = 1; v = &r->v[1]; }
        f->ph = F_LIT; f->hi = v->n;
        if (narrow(v, f, c)) keep(o, &w);
    } else if (any || v->type == N_NUM || v->type == N_INT || v->type == N_NUMSET) {
        f->ph = F_NUM;
        if (in_number(f, c, v->type == N_INT, v->type == N_NUMSET) && number_prefix(v, f)) keep(o, &w);
    }
    way_free(&w);
}
static void begin(jrule *r, const way *w0, int nd, int c, ways *o) {
    uint64_t vis[(JRULE_MAX_NODES + 63) / 64];
    const size_t nwords = ((size_t)r->n + 63u) >> 6;
    if (nwords > sizeof vis / sizeof *vis) return;
    memset(vis, 0, nwords * sizeof *vis);
    begin_dfs(r, w0, nd, c, o, vis);
}
static void step(jrule *r, const way *w0, int c, ways *o) {
    if (w0->done) {
        if (isws(c)) keep(o, w0);
        return;
    }
    if (!w0->n) return;
    const int ph = w0->f[w0->n - 1].ph;
    if (isws(c) && ph != F_KEY && ph != F_KEY_UNKNOWN && ph != F_STR && ph != F_NUM && ph != F_LIT) { keep(o, w0); return; }
    way w;
    if (!way_copy(&w, w0)) return;
    frame *f = &w.f[w.n - 1];
    const node *v = &r->v[f->node];
    switch (f->ph) {
    case F_VAL:
        begin(r, &w, f->node, c, o);
        break;
    case F_OPEN: case F_NEXT: case F_COMMA:
        if (c == '}' && f->ph != F_COMMA) {
            if ((f->seen & v->need) == v->need) { pop(&w); keep(o, &w); }
        } else if (c == ',' ? f->ph == F_NEXT : c == '"' && f->ph != F_NEXT) {
            if (object_can_add(v, f)) {
                f->ph = c == ',' ? F_COMMA : F_KEY;
                f->lo = 0; f->hi = v->n; f->pos = 1; f->sub = 0;
                keep(o, &w);
            }
        }
        break;
    case F_KEY: {
        frame g = *f;
        const int hit = narrow(v, &g, c);
        if (hit && c == '"') {
            int at = -1;
            for (int i = g.lo; i < g.hi; i++) if (!v->text[i][g.pos]) { at = i; break; }
            if (at >= 0) {
                if (f->seen >> at & 1) break;
                f->ph = F_COLON; f->lo = v->kid[at]; f->seen |= 1ull << at;
                keep(o, &w);
            } else if (v->more >= 0) { f->ph = F_COLON; f->lo = v->more; keep(o, &w); }
        } else if (hit) {
            if (v->more >= 0 || key_has_unseen(&g)) { *f = g; keep(o, &w); }
        } else if (v->more >= 0) {
            if (c == '"') { f->ph = F_COLON; f->lo = v->more; keep(o, &w); }
            else { f->ph = F_KEY_UNKNOWN; keep(o, &w); }
        }
        break;
    }
    case F_KEY_UNKNOWN:
        if (c == '"') { f->ph = F_COLON; f->lo = v->more; keep(o, &w); }
        else keep(o, &w);
        break;
    case F_COLON:
        if (c == ':') { const int k = f->lo; f->ph = F_NEXT; if (push(&w, k, F_VAL)) keep(o, &w); }
        break;
    case F_AOPEN: case F_ANEXT: {
        const int any = v->type == N_ANY, min = any ? 0 : v->min, max = any ? -1 : v->max, items = any ? 0 : v->more;
        if (c == ']') { if (f->pos >= min) { pop(&w); keep(o, &w); } break; }
        if (max >= 0 && f->pos >= max) break;
        if (f->ph == F_ANEXT) {
            if (c != ',') break;
            f->pos++;
            if (push(&w, items, F_VAL)) keep(o, &w);
        } else {
            f->ph = F_ANEXT; f->pos = 1;
            if (push(&w, items, F_VAL)) begin(r, &w, items, c, o);
        }
        break;
    }
    case F_STR:
        if (c == '"' && !f->sub) {
            if (v->type != N_STR || f->seen >= (uint64_t)v->min) { pop(&w); keep(o, &w); }
        } else if (string_byte(f, c, v->type == N_STR ? v->max : -1)) keep(o, &w);
        break;
    case F_NUM:
        if (in_number(f, c, v->type == N_INT, v->type == N_NUMSET)) {
            if (number_prefix(v, f)) keep(o, &w);
        } else if (number_valid(v, f)) { pop(&w); step(r, &w, c, o); }
        break;
    case F_LIT: {
        const int end = !v->text[f->lo][f->pos];
        if (narrow(v, f, c)) keep(o, &w);
        else if (end) { pop(&w); step(r, &w, c, o); }
        break;
    }
    }
    way_free(&w);
}
static int run(jrule *r, ways *a, const char *p, size_t n) {
    ways t = {0};
    for (size_t i = 0; i < n; i++) {
        ways_clear(&t);
        for (int k = 0; k < a->n; k++) step(r, &a->w[k], (uint8_t)p[i], &t);
        ways_free(a);
        *a = t;
        t = (ways){0};
        if (!a->n) break;
    }
    ways_free(&t);
    return a->n != 0;
}
static ways ways_copy(const ways *s) {
    ways d = {0};
    for (int i = 0; i < s->n; i++) keep(&d, &s->w[i]);
    return d;
}
static void cp_add(uint32_t **v, size_t *n, size_t *cap, uint32_t cp) {
    for (size_t i = 0; i < *n; i++) if ((*v)[i] == cp) return;
    if (*n == *cap) {
        size_t nc = *cap ? *cap * 2 : 16;
        uint32_t *p = (uint32_t *)realloc(*v, nc * sizeof *p);
        if (!p) abort();
        *v = p; *cap = nc;
    }
    (*v)[(*n)++] = cp;
}
static void hex4(char *out, uint32_t x) {
    static const char h[] = "0123456789abcdef";
    out[0] = h[(x >> 12) & 15]; out[1] = h[(x >> 8) & 15];
    out[2] = h[(x >> 4) & 15]; out[3] = h[x & 15];
}
static uint32_t hex4_get(const char *p) {
    uint32_t x = 0;
    for (int i = 0; i < 4; i++) { const int h = jx_hex(p[i]); if (h < 0) return UINT32_MAX; x = (x << 4) | (uint32_t)h; }
    return x;
}
static void collect_cps(const char *text, uint32_t **v, size_t *n, size_t *cap) {
    const size_t z = strlen(text);
    for (size_t i = 0; i + 5 < z; i++) {
        if (text[i] != '\\' || text[i + 1] != 'u') continue;
        uint32_t a = hex4_get(text + i + 2);
        if (a == UINT32_MAX) continue;
        uint32_t cp = a;
        if (a >= 0xD800 && a <= 0xDBFF && i + 11 < z && text[i + 6] == '\\' && text[i + 7] == 'u') {
            const uint32_t b = hex4_get(text + i + 8);
            if (b >= 0xDC00 && b <= 0xDFFF) {
                cp = 0x10000 + ((a - 0xD800) << 10) + (b - 0xDC00);
                i += 6;
            } else continue;
        } else if (a >= 0xD800 && a <= 0xDFFF) continue;
        cp_add(v, n, cap, cp);
        i += 5;
    }
}
static uint32_t *completion_cps(jrule *r, size_t *out_n) {
    static const uint32_t defaults[] = { 0, 'a', '0', 0xE9, 0x20AC, 0x1F600 };
    uint32_t *v = NULL; size_t n = 0, cap = 0;
    for (size_t i = 0; i < sizeof defaults / sizeof *defaults; i++) cp_add(&v, &n, &cap, defaults[i]);
    for (int k = 0; k < r->n; k++) {
        const node *node = &r->v[k];
        if ((node->type == N_OBJ || node->type == N_LIT) && node->text)
            for (int i = 0; i < node->n; i++) if (node->text[i]) collect_cps(node->text[i], &v, &n, &cap);
    }
    *out_n = n;
    return v;
}
static int completion_cp(jrule *r, jcanon c, const ways *w, uint32_t cp) {
    if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) return 0;
    uint32_t unit[2]; int nu;
    if (cp <= 0xFFFF) { unit[0] = cp; nu = 1; }
    else {
        cp -= 0x10000;
        unit[0] = 0xD800 + (cp >> 10); unit[1] = 0xDC00 + (cp & 0x3FF); nu = 2;
        cp += 0x10000;
    }
    char want[12], suffix[32], got[24], tmp[4];
    const size_t wn = (size_t)canon_emit(want, cp);
    size_t sn = 0;
    if (c.utf8) {
        unsigned char raw[4]; size_t z;
        if (cp <= 0x7F) { raw[0] = (unsigned char)cp; z = 1; }
        else if (cp <= 0x7FF) { raw[0] = 0xC0 | (cp >> 6); raw[1] = 0x80 | (cp & 63); z = 2; }
        else if (cp <= 0xFFFF) { raw[0] = 0xE0 | (cp >> 12); raw[1] = 0x80 | ((cp >> 6) & 63); raw[2] = 0x80 | (cp & 63); z = 3; }
        else { raw[0] = 0xF0 | (cp >> 18); raw[1] = 0x80 | ((cp >> 12) & 63); raw[2] = 0x80 | ((cp >> 6) & 63); raw[3] = 0x80 | (cp & 63); z = 4; }
        const int off = c.total - c.utf8;
        if ((int)z != c.total || raw[0] != c.lead || off < 0 || off >= (int)z) return 0;
        memcpy(suffix, raw + off, z - (size_t)off); sn = z - (size_t)off;
    } else if (c.mode == 2) {
        suffix[sn++] = 'u'; hex4(suffix + sn, unit[0]); sn += 4;
        if (nu == 2) { suffix[sn++] = '\\'; suffix[sn++] = 'u'; hex4(suffix + sn, unit[1]); sn += 4; }
    } else if (c.mode == 3) {
        if (c.digits < 0 || c.digits > 4) return 0;
        hex4(tmp, unit[0]);
        for (int i = c.digits; i < 4; i++) suffix[sn++] = tmp[i];
        if (nu == 2) { suffix[sn++] = '\\'; suffix[sn++] = 'u'; hex4(suffix + sn, unit[1]); sn += 4; }
    } else if (c.mode == 4 || c.mode == 5 || c.mode == 6) {
        if (nu != 2 || unit[0] != c.high) return 0;
        if (c.mode == 4) { suffix[sn++] = '\\'; suffix[sn++] = 'u'; }
        else if (c.mode == 5) suffix[sn++] = 'u';
        hex4(tmp, unit[1]);
        const int at = c.mode == 6 ? c.digits : 0;
        if (at < 0 || at > 4) return 0;
        for (int i = at; i < 4; i++) suffix[sn++] = tmp[i];
    } else return 0;

    jcanon d = c;
    size_t gn = 0;
    for (size_t i = 0; i < sn; i++) {
        char out[12]; size_t on = 0;
        if (!jcanon_next(&d, (unsigned char)suffix[i], out, &on) || gn + on > sizeof got) return 0;
        if (on) { memcpy(got + gn, out, on); gn += on; }
    }
    if (jpending(&d) || gn != wn || memcmp(got, want, wn)) return 0;
    ways nw = ways_copy(w);
    const int ok = run(r, &nw, got, gn) && nw.n;
    ways_free(&nw);
    return ok;
}
static int scalar_in_range(uint32_t lo, uint32_t hi, uint32_t *cp) {
    if (lo > hi) return 0;
    if (lo < 0xD800 || lo > 0xDFFF) { *cp = lo; return 1; }
    if (hi >= 0xE000) { *cp = 0xE000; return 1; }
    return 0;
}
/* Find one scalar compatible with a pending canonical escape or UTF-8
 * sequence.  This is used only for ways which accept arbitrary string data. */
static int completion_any_cp(jcanon c, uint32_t *cp) {
    if (c.utf8) {
        uint32_t lo = c.cp, hi = c.cp;
        for (int i = 0; i < c.utf8; i++) {
            const unsigned dlo = i ? 0 : c.lo - 0x80, dhi = i ? 63 : c.hi - 0x80;
            lo = (lo << 6) | dlo; hi = (hi << 6) | dhi;
        }
        const uint32_t min = c.total == 2 ? 0x80 : c.total == 3 ? 0x800 : 0x10000;
        if (lo < min) lo = min;
        if (hi > 0x10FFFF) hi = 0x10FFFF;
        return scalar_in_range(lo, hi, cp);
    }
    if (c.mode == 2) { *cp = '\n'; return 1; }
    if (c.mode == 4) {
        *cp = 0x10000 + ((c.high - 0xD800) << 10);
        return 1;
    }
    if (c.mode == 3 || c.mode == 5 || c.mode == 6) {
        /* mode 5 has consumed the second backslash but not its 'u'; the
         * previous high-surrogate digit count is stale there. */
        const int digits = c.mode == 5 ? 0 : c.digits;
        if (digits < 0 || digits > 3) return 0;
        const int rem = 4 - digits, shift = rem * 4;
        const uint32_t base = (c.mode == 5 ? 0 : c.cp) << shift, last = base + (1u << shift) - 1;
        if (c.mode == 3) {
            if (scalar_in_range(base, last, cp)) return 1;
            /* A high surrogate can still be completed as a pair. */
            if (base <= 0xDBFF && last >= 0xD800) {
                const uint32_t high = base < 0xD800 ? 0xD800 : base;
                if (high <= 0xDBFF && high <= last) {
                    *cp = 0x10000 + ((high - 0xD800) << 10);
                    return 1;
                }
            }
            return 0;
        }
        const uint32_t lo = base < 0xDC00 ? 0xDC00 : base;
        const uint32_t hi = last > 0xDFFF ? 0xDFFF : last;
        if (lo > hi || c.high < 0xD800 || c.high > 0xDBFF) return 0;
        *cp = 0x10000 + ((c.high - 0xD800) << 10) + (lo - 0xDC00);
        return 1;
    }
    return 0;
}
static int arbitrary_string_way(jrule *r, const ways *w) {
    for (int i = 0; i < w->n; i++) {
        const way *p = &w->w[i];
        if (p->done || !p->n) continue;
        const frame *f = &p->f[p->n - 1];
        if (f->ph == F_STR && (r->v[f->node].type == N_ANY || r->v[f->node].type == N_STR)) return 1;
    }
    return 0;
}
static int jcompletion(jrule *r, jcanon c, const ways *w, int left) {
    (void)left;                 /* one complete code point is enough here */
    if (!jpending(&c)) return w->n != 0;
    if (!w->n) return 0;
    size_t nn = 0; uint32_t *cps = completion_cps(r, &nn);
    int ok = 0;
    for (size_t i = 0; i < nn; i++) if (completion_cp(r, c, w, cps[i])) { ok = 1; break; }
    free(cps);
    /* Arbitrary strings are not limited to code points in the schema. */
    if (!ok && arbitrary_string_way(r, w)) {
        uint32_t cp;
        if (completion_any_cp(c, &cp) && completion_cp(r, c, w, cp)) ok = 1;
    }
    return ok;
}
int jrule_fits(const jrule *rc, const char *p, size_t n) {
    jrule *r = (jrule *)rc;
    ways t = ways_copy(&r->now);
    if (!n || !t.n) { ways_free(&t); return 0; }
    jcanon c = r->canon;
    for (size_t i = 0; i < n; i++) {
        char out[12];
        size_t on = 0;
        if (!jcanon_next(&c, (unsigned char)p[i], out, &on) || (on && !run(r, &t, out, on))) { ways_free(&t); return 0; }
    }
    int ok = t.n && (!jpending(&c) || jcompletion(r, c, &t, 12));
    ways_free(&t);
    return ok;
}
void jrule_take(jrule *r, const char *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        char out[12];
        size_t on = 0;
        if (!jcanon_next(&r->canon, (uint8_t)p[i], out, &on)) { ways_clear(&r->now); return; }
        if (on) run(r, &r->now, out, on);
    }
}
static int ended(jrule *r, const way *w) {
    if (w->done) return 1;
    if (w->n != 1) return 0;
    const frame *f = &w->f[0];
    if (f->ph == F_NUM) return number_valid(&r->v[f->node], f);
    if (f->ph == F_LIT) return !r->v[f->node].text[f->lo][f->pos];
    return 0;
}
int jrule_complete(const jrule *r) {
    if (jpending(&r->canon)) return 0;
    for (int k = 0; k < r->now.n; k++) if (ended((jrule *)r, &r->now.w[k])) return 1;
    return 0;
}
int jrule_over(const jrule *r) {
    if (jpending(&r->canon) || !r->now.n) return jpending(&r->canon) ? 0 : 1;
    for (int k = 0; k < r->now.n; k++) {
        const way *w = &r->now.w[k];
        if (w->done) continue;
        if (w->n == 1 && w->f[0].ph == F_LIT && !r->v[w->f[0].node].text[w->f[0].lo][w->f[0].pos]) continue;
        return 0;
    }
    return 1;
}

jrule *jrule_new(const jval_t *schema, char *err, size_t cap) {
    jrule *r = (jrule *)calloc(1, sizeof *r);
    if (!r) return NULL;
    if (err && cap) err[0] = 0;
    r->err = err; r->errn = cap; r->root = schema;
    add(r, N_ANY, NULL);                                                       /* node 0: any JSON value */
    words(r, "false", "null");
    char **t = (char **)realloc(r->v[1].text, 3 * sizeof *t);
    if (!t) abort();
    t[2] = strdup("true"); r->v[1].text = t; r->v[1].n = 3;                  /* node 1: true/false/null */
    r->obj_any = add(r, N_OBJ, NULL); r->v[r->obj_any].more = 0;
    const int top = schema ? build(r, schema, 0) : r->obj_any;
    if (top < 0) { jrule_free(r); return NULL; }
    way w = {0};
    push(&w, top, F_VAL);
    keep(&r->now, &w);
    way_free(&w);
    return r;
}
void jrule_free(jrule *r) {
    if (!r) return;
    ways_free(&r->now);
    for (int i = 0; i < r->n; i++) {
        if (r->v[i].type == N_OBJ || r->v[i].type == N_LIT) for (int k = 0; k < r->v[i].n; k++) free(r->v[i].text[k]);
        if (r->v[i].type == N_NUMSET) for (int k = 0; k < r->v[i].n; k++) free(r->v[i].keys[k].core);
        free(r->v[i].text); free(r->v[i].kid); free(r->v[i].keys);
    }
    free(r->v); free(r->from); free(r);
}
