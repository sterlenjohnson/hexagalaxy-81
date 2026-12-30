#include "json.h"
#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------- growable string builder ---------- */


void sb_init(sb_t *s) {
    s->data = NULL;
    s->len = 0;
    s->cap = 0;
}

void sb_free(sb_t *s) {
    free(s->data);
    s->data = NULL;
    s->len = 0;
    s->cap = 0;
}

static void sb_reserve(sb_t *s, size_t add) {
    if (s->len == SIZE_MAX || add > SIZE_MAX - s->len - 1) abort();
    const size_t need = s->len + add + 1;
    if (need <= s->cap) return;
    size_t ncap = s->cap ? s->cap * 2 : 256;
    if (s->cap && ncap < s->cap) ncap = need;       /* doubling overflow */
    while (ncap < need) {
        if (ncap > SIZE_MAX / 2) { ncap = need; break; }
        ncap *= 2;
    }
    char *p = (char *)realloc(s->data, ncap);
    if (!p) abort();
    s->data = p;
    s->cap = ncap;
}

void sb_append_mem(sb_t *s, const char *p, size_t n) {
    sb_reserve(s, n);
    if (n > 0) memcpy(s->data + s->len, p, n);
    s->len += n;
    s->data[s->len] = '\0';
}

void sb_append(sb_t *s, const char *p) {
    if (p) sb_append_mem(s, p, strlen(p));
}

void sb_append_char(sb_t *s, char c) {
    sb_reserve(s, 1);
    s->data[s->len++] = c;
    s->data[s->len] = '\0';
}

void sb_printf(sb_t *s, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n > 0) {
        sb_reserve(s, (size_t)n);
        vsnprintf(s->data + s->len, (size_t)n + 1, fmt, ap2);
        s->len += (size_t)n;
    }
    va_end(ap2);
}

void sb_json_str(sb_t *s, const char *p, size_t n) {
    sb_append_char(s, '"');
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)p[i];
        switch (c) {
        case '"':  sb_append_mem(s, "\\\"", 2); break;
        case '\\': sb_append_mem(s, "\\\\", 2); break;
        case '\b': sb_append_mem(s, "\\b", 2); break;
        case '\f': sb_append_mem(s, "\\f", 2); break;
        case '\n': sb_append_mem(s, "\\n", 2); break;
        case '\r': sb_append_mem(s, "\\r", 2); break;
        case '\t': sb_append_mem(s, "\\t", 2); break;
        default:
            if (c < 0x20) sb_printf(s, "\\u%04x", (unsigned)c);
            else sb_append_char(s, (char)c);
            break;
        }
    }
    sb_append_char(s, '"');
}

void sb_json_cstr(sb_t *s, const char *p) {
    if (!p) sb_append_mem(s, "\"\"", 2);
    else sb_json_str(s, p, strlen(p));
}

/* ---------- minimal JSON DOM parser ---------- */


static jval_t *j_new(jtype_t t) {
    jval_t *v = (jval_t *)calloc(1, sizeof(*v));
    if (!v) abort();
    v->type = t;
    return v;
}

void j_free(jval_t *v) {
    if (!v) return;
    if (v->type == J_STR) free(v->str);
    if (v->type == J_NUM) free(v->num_text);
    if (v->type == J_ARR || v->type == J_OBJ) {
        for (size_t i = 0; i < v->count; i++) {
            if (v->keys) free(v->keys[i]);
            j_free(v->items[i]);
        }
        free(v->keys);
        free(v->items);
    }
    free(v);
}

typedef struct {
    const char *p;
    const char *end;
    int depth;
} jparse_t;

static void jp_ws(jparse_t *jp) {
    while (jp->p < jp->end) {
        unsigned char c = (unsigned char)*jp->p;
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') jp->p++;
        else break;
    }
}

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int jp_hex4(jparse_t *jp, uint32_t *out) {
    if (jp->end - jp->p < 4) return -1;
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        int h = hexval(jp->p[i]);
        if (h < 0) return -1;
        v = (v << 4) | (uint32_t)h;
    }
    jp->p += 4;
    *out = v;
    return 0;
}

static void sb_append_utf8(sb_t *s, uint32_t cp) {
    char buf[4];
    if (cp <= 0x7F) {
        buf[0] = (char)cp;
        sb_append_mem(s, buf, 1);
    } else if (cp <= 0x7FF) {
        buf[0] = (char)(0xC0 | (cp >> 6));
        buf[1] = (char)(0x80 | (cp & 0x3F));
        sb_append_mem(s, buf, 2);
    } else if (cp <= 0xFFFF && !(cp >= 0xD800 && cp <= 0xDFFF)) {
        buf[0] = (char)(0xE0 | (cp >> 12));
        buf[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        buf[2] = (char)(0x80 | (cp & 0x3F));
        sb_append_mem(s, buf, 3);
    } else if (cp <= 0x10FFFF) {
        buf[0] = (char)(0xF0 | (cp >> 18));
        buf[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        buf[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
        buf[3] = (char)(0x80 | (cp & 0x3F));
        sb_append_mem(s, buf, 4);
    }
}

/* Return the length of one valid UTF-8 sequence, without reading past end. */
static int utf8_get(const char *p, const char *end, uint32_t *cp) {
    const unsigned char *b = (const unsigned char *)p;
    const size_t n = (size_t)(end - p);
    if (!n) return 0;
    if (b[0] < 0x80) { *cp = b[0]; return 1; }
    int len, min;
    if (b[0] >= 0xC2 && b[0] <= 0xDF) { len = 2; min = 0x80; }
    else if (b[0] >= 0xE0 && b[0] <= 0xEF) { len = 3; min = 0x800; }
    else if (b[0] >= 0xF0 && b[0] <= 0xF4) { len = 4; min = 0x10000; }
    else return 0;
    if (n < (size_t)len) return 0;
    for (int i = 1; i < len; i++) if ((b[i] & 0xC0) != 0x80) return 0;
    if (len == 2) *cp = (uint32_t)(b[0] & 0x1F) << 6 | (b[1] & 0x3F);
    else if (len == 3) *cp = (uint32_t)(b[0] & 0x0F) << 12 | (uint32_t)(b[1] & 0x3F) << 6 | (b[2] & 0x3F);
    else *cp = (uint32_t)(b[0] & 0x07) << 18 | (uint32_t)(b[1] & 0x3F) << 12 | (uint32_t)(b[2] & 0x3F) << 6 | (b[3] & 0x3F);
    if (*cp < (uint32_t)min || *cp > 0x10FFFF || (*cp >= 0xD800 && *cp <= 0xDFFF)) return 0;
    return len;
}

static char *jp_parse_raw_str(jparse_t *jp, size_t *out_len) {
    *out_len = 0;
    if (jp->p >= jp->end || *jp->p != '"') return NULL;
    jp->p++;
    sb_t s;
    sb_init(&s);
    while (jp->p < jp->end) {
        const unsigned char c = (unsigned char)*jp->p;
        if (c == '"') {
            jp->p++;
            sb_reserve(&s, 0);
            if (!s.data) { s.data = (char *)calloc(1, 1); }
            *out_len = s.len;
            return s.data;
        }
        if (c == '\\') {
            jp->p++;
            if (jp->p >= jp->end) { sb_free(&s); return NULL; }
            char e = *jp->p++;
            switch (e) {
            case '"':  sb_append_char(&s, '"'); break;
            case '\\': sb_append_char(&s, '\\'); break;
            case '/':  sb_append_char(&s, '/'); break;
            case 'b':  sb_append_char(&s, '\b'); break;
            case 'f':  sb_append_char(&s, '\f'); break;
            case 'n':  sb_append_char(&s, '\n'); break;
            case 'r':  sb_append_char(&s, '\r'); break;
            case 't':  sb_append_char(&s, '\t'); break;
            case 'u': {
                uint32_t cp = 0;
                if (jp_hex4(jp, &cp) != 0) { sb_free(&s); return NULL; }
                if (cp >= 0xD800 && cp <= 0xDBFF) {
                    uint32_t lo = 0;
                    if (jp->end - jp->p < 6 || jp->p[0] != '\\' || jp->p[1] != 'u') { sb_free(&s); return NULL; }
                    jp->p += 2;
                    if (jp_hex4(jp, &lo) != 0 || lo < 0xDC00 || lo > 0xDFFF) { sb_free(&s); return NULL; }
                    cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                } else if (cp >= 0xDC00 && cp <= 0xDFFF) { sb_free(&s); return NULL; }
                sb_append_utf8(&s, cp);
                break;
            }
            default:
                sb_free(&s);
                return NULL;
            }
        } else if (c < 0x20) {
            sb_free(&s);
            return NULL;
        } else if (c < 0x80) {
            sb_append_char(&s, (char)c);
            jp->p++;
        } else {
            uint32_t cp = 0;
            const int n = utf8_get(jp->p, jp->end, &cp);
            if (!n) { sb_free(&s); return NULL; }
            sb_append_mem(&s, jp->p, (size_t)n);
            jp->p += n;
        }
    }
    sb_free(&s);
    return NULL;
}

static jval_t *jp_parse_num(jparse_t *jp) {
    const char *start = jp->p, *p = start;
    if (p < jp->end && *p == '-') p++;
    if (p >= jp->end) return NULL;
    if (*p == '0') p++;
    else if (*p >= '1' && *p <= '9') {
        do p++; while (p < jp->end && *p >= '0' && *p <= '9');
    } else return NULL;
    if (p < jp->end && *p == '.') {
        p++;
        if (p >= jp->end || *p < '0' || *p > '9') return NULL;
        do p++; while (p < jp->end && *p >= '0' && *p <= '9');
    }
    if (p < jp->end && (*p == 'e' || *p == 'E')) {
        p++;
        if (p < jp->end && (*p == '+' || *p == '-')) p++;
        if (p >= jp->end || *p < '0' || *p > '9') return NULL;
        do p++; while (p < jp->end && *p >= '0' && *p <= '9');
    }
    const size_t n = (size_t)(p - start);
    char *text = (char *)malloc(n + 1);
    if (!text) abort();
    memcpy(text, start, n); text[n] = 0;
    char *ep = NULL;
    const double d = strtod(text, &ep);
    if (ep != text + n) { free(text); return NULL; }
    jval_t *res = j_new(J_NUM);
    res->num = d;
    res->num_text = text;
    jp->p = p;
    return res;
}

static jval_t *jp_parse_val(jparse_t *jp) {
    if (++jp->depth > 128) return NULL;
    jp_ws(jp);
    if (jp->p >= jp->end) { jp->depth--; return NULL; }
    char c = *jp->p;
    jval_t *res = NULL;
    if (c == 'n' && jp->end - jp->p >= 4 && memcmp(jp->p, "null", 4) == 0) {
        jp->p += 4;
        res = j_new(J_NULL);
    } else if (c == 't' && jp->end - jp->p >= 4 && memcmp(jp->p, "true", 4) == 0) {
        jp->p += 4;
        res = j_new(J_BOOL);
        res->b = 1;
    } else if (c == 'f' && jp->end - jp->p >= 5 && memcmp(jp->p, "false", 5) == 0) {
        jp->p += 5;
        res = j_new(J_BOOL);
        res->b = 0;
    } else if (c == '"') {
        size_t len = 0;
        char *s = jp_parse_raw_str(jp, &len);
        if (s) {
            res = j_new(J_STR);
            res->str = s;
            res->slen = len;
        }
    } else if (c == '[') {
        jp->p++;
        res = j_new(J_ARR);
        jp_ws(jp);
        if (jp->p < jp->end && *jp->p == ']') {
            jp->p++;
        } else {
            for (;;) {
                jval_t *el = jp_parse_val(jp);
                if (!el) { j_free(res); res = NULL; break; }
                if (res->count == res->cap) {
                    size_t ncap = res->cap ? res->cap * 2 : 8;
                    jval_t **ni = (jval_t **)realloc(res->items, ncap * sizeof(*ni));
                    if (!ni) abort();
                    res->items = ni;
                    res->cap = ncap;
                }
                res->items[res->count++] = el;
                jp_ws(jp);
                if (jp->p < jp->end && *jp->p == ',') { jp->p++; continue; }
                if (jp->p < jp->end && *jp->p == ']') { jp->p++; break; }
                j_free(res); res = NULL; break;
            }
        }
    } else if (c == '{') {
        jp->p++;
        res = j_new(J_OBJ);
        jp_ws(jp);
        if (jp->p < jp->end && *jp->p == '}') {
            jp->p++;
        } else {
            for (;;) {
                jp_ws(jp);
                size_t klen = 0;
                char *k = jp_parse_raw_str(jp, &klen);
                if (!k || memchr(k, '\0', klen)) { free(k); j_free(res); res = NULL; break; }
                jp_ws(jp);
                if (jp->p >= jp->end || *jp->p != ':') { free(k); j_free(res); res = NULL; break; }
                jp->p++;
                jval_t *el = jp_parse_val(jp);
                if (!el) { free(k); j_free(res); res = NULL; break; }
                if (res->count == res->cap) {
                    size_t ncap = res->cap ? res->cap * 2 : 8;
                    char **nk = (char **)realloc(res->keys, ncap * sizeof(*nk));
                    jval_t **ni = (jval_t **)realloc(res->items, ncap * sizeof(*ni));
                    if (!nk || !ni) abort();
                    res->keys = nk;
                    res->items = ni;
                    res->cap = ncap;
                }
                res->keys[res->count] = k;
                res->items[res->count] = el;
                res->count++;
                jp_ws(jp);
                if (jp->p < jp->end && *jp->p == ',') { jp->p++; continue; }
                if (jp->p < jp->end && *jp->p == '}') { jp->p++; break; }
                j_free(res); res = NULL; break;
            }
        }
    } else if (c == '-' || (c >= '0' && c <= '9')) {
        res = jp_parse_num(jp);
    }
    jp->depth--;
    return res;
}

jval_t *j_parse(const char *s, size_t len) {
    if (!s || len == 0) return NULL;
    jparse_t jp = { s, s + len, 0 };
    jval_t *v = jp_parse_val(&jp);
    if (!v) return NULL;
    jp_ws(&jp);
    if (jp.p != jp.end) { j_free(v); return NULL; }
    return v;
}

jval_t *j_get(const jval_t *o, const char *k) {
    if (!o || o->type != J_OBJ) return NULL;
    for (size_t i = 0; i < o->count; i++) {
        if (strcmp(o->keys[i], k) == 0) return o->items[i];
    }
    return NULL;
}

const char *j_str(const jval_t *o, const char *k, const char *def) {
    jval_t *v = j_get(o, k);
    return (v && v->type == J_STR) ? v->str : def;
}

double j_num(const jval_t *o, const char *k, double def) {
    jval_t *v = j_get(o, k);
    return (v && v->type == J_NUM && isfinite(v->num)) ? v->num : def;
}

int j_int(const jval_t *o, const char *k, int def) {
    jval_t *v = j_get(o, k);
    if (!v || v->type != J_NUM || !isfinite(v->num) || v->num < (double)INT_MIN || v->num > (double)INT_MAX || trunc(v->num) != v->num) return def;
    return (int)v->num;
}

int j_bool(const jval_t *o, const char *k, int def) {
    jval_t *v = j_get(o, k);
    return (v && v->type == J_BOOL) ? v->b : def;
}

void sb_jval_dump(sb_t *s, const jval_t *v) {
    if (!v || v->type == J_NULL) { sb_append(s, "null"); return; }
    switch (v->type) {
    case J_BOOL: sb_append(s, v->b ? "true" : "false"); break;
    case J_NUM:
        if (v->num_text) sb_append(s, v->num_text);
        else if (!isfinite(v->num)) sb_append(s, "null");       /* never emit inf/nan as JSON */
        else sb_printf(s, "%.17g", v->num);
        break;
    case J_STR: sb_json_str(s, v->str, v->slen); break;
    case J_ARR:
        sb_append_char(s, '[');
        for (size_t i = 0; i < v->count; i++) {
            if (i) sb_append_char(s, ',');
            sb_jval_dump(s, v->items[i]);
        }
        sb_append_char(s, ']');
        break;
    case J_OBJ:
        sb_append_char(s, '{');
        for (size_t i = 0; i < v->count; i++) {
            if (i) sb_append_char(s, ',');
            sb_json_cstr(s, v->keys[i]);
            sb_append_char(s, ':');
            sb_jval_dump(s, v->items[i]);
        }
        sb_append_char(s, '}');
        break;
    default: sb_append(s, "null"); break;
    }
}
