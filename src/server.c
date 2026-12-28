#define _GNU_SOURCE
/*
 * server.c - Single-process HTTP/1.1 inference server for fold8 (Qwen4)
 *
 * Protocols:
 *   - Health:    GET / , GET /health
 *   - OpenAI:    GET /v1/models , POST /v1/chat/completions , POST /v1/completions
 *   - Anthropic: POST /v1/messages , POST /v1/messages/count_tokens
 *   - Ollama:    GET /api/version , GET /api/tags , POST /api/show ,
 *                POST /api/chat , POST /api/generate
 *
 * Features:
 *   - Prefix KV/GDN/PLE state reuse across turns
 *   - MTP speculative decoding, greedy and sampling (exact in both)
 *   - Checkpoint at the end of each prompt: regenerated or re-rendered
 *     replies resume there instead of prefilling the whole context again
 *   - Native Qwen4 Jinja chat template, <think>...</think> separation,
 *     and <tool_call><function=...><parameter=...>...</parameter></function></tool_call>
 *     parsing for OpenAI tool_calls, Anthropic tool_use, and Ollama tool_calls
 *   - Self-contained JSON DOM parser + escaping builder (no external deps)
 */
#include "server.h"
#include "media.h"
#include "tok.h"
#include "qwen4.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

#define SRV_MAX_BODY (64u * 1024u * 1024u)   /* pictures and sound arrive as base64 */
#define SRV_MAX_HDR  (64u * 1024u)
#define SRV_MAX_STOPS 16

static volatile sig_atomic_t g_stop = 0;

static void srv_sig_handler(int sig) {
    (void)sig;
    g_stop = 1;
}

static double srv_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int64_t srv_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

static void srv_iso_now(char *buf, size_t cap) {
    time_t t = time(NULL);
    struct tm tm;
    gmtime_r(&t, &tm);
    strftime(buf, cap, "%Y-%m-%dT%H:%M:%SZ", &tm);
}

/* ---------- growable string builder ---------- */

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} sb_t;

static void sb_init(sb_t *s) {
    s->data = NULL;
    s->len = 0;
    s->cap = 0;
}

static void sb_free(sb_t *s) {
    free(s->data);
    s->data = NULL;
    s->len = 0;
    s->cap = 0;
}

static void sb_reserve(sb_t *s, size_t add) {
    if (s->len + add + 1 <= s->cap) return;
    size_t ncap = s->cap ? s->cap * 2 : 256;
    while (ncap < s->len + add + 1) ncap *= 2;
    char *p = (char *)realloc(s->data, ncap);
    if (!p) abort();
    s->data = p;
    s->cap = ncap;
}

static void sb_append_mem(sb_t *s, const char *p, size_t n) {
    sb_reserve(s, n);
    if (n > 0) memcpy(s->data + s->len, p, n);
    s->len += n;
    s->data[s->len] = '\0';
}

static void sb_append(sb_t *s, const char *p) {
    if (p) sb_append_mem(s, p, strlen(p));
}

static void sb_append_char(sb_t *s, char c) {
    sb_reserve(s, 1);
    s->data[s->len++] = c;
    s->data[s->len] = '\0';
}

static void sb_printf(sb_t *s, const char *fmt, ...) {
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

static void sb_json_str(sb_t *s, const char *p, size_t n) {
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

static void sb_json_cstr(sb_t *s, const char *p) {
    if (!p) sb_append_mem(s, "\"\"", 2);
    else sb_json_str(s, p, strlen(p));
}

/* ---------- minimal JSON DOM parser ---------- */

typedef enum {
    J_NULL = 0,
    J_BOOL,
    J_NUM,
    J_STR,
    J_ARR,
    J_OBJ
} jtype_t;

typedef struct jval jval_t;
struct jval {
    jtype_t type;
    int b;
    double num;
    char *str;
    size_t slen;
    char **keys;
    jval_t **items;
    size_t count;
    size_t cap;
};

static jval_t *j_new(jtype_t t) {
    jval_t *v = (jval_t *)calloc(1, sizeof(*v));
    if (!v) abort();
    v->type = t;
    return v;
}

static void j_free(jval_t *v) {
    if (!v) return;
    if (v->type == J_STR) free(v->str);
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
    } else if (cp <= 0xFFFF) {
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

static char *jp_parse_raw_str(jparse_t *jp, size_t *out_len) {
    if (jp->p >= jp->end || *jp->p != '"') return NULL;
    jp->p++;
    sb_t s;
    sb_init(&s);
    while (jp->p < jp->end) {
        char c = *jp->p++;
        if (c == '"') {
            sb_reserve(&s, 0);
            if (!s.data) { s.data = (char *)calloc(1, 1); }
            *out_len = s.len;
            return s.data;
        }
        if (c == '\\') {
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
                    if (jp->end - jp->p >= 6 && jp->p[0] == '\\' && jp->p[1] == 'u') {
                        jp->p += 2;
                        uint32_t lo = 0;
                        if (jp_hex4(jp, &lo) == 0 && lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                    }
                }
                sb_append_utf8(&s, cp);
                break;
            }
            default:
                sb_free(&s);
                return NULL;
            }
        } else {
            sb_append_char(&s, c);
        }
    }
    sb_free(&s);
    return NULL;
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
                if (!k) { j_free(res); res = NULL; break; }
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
        char *ep = NULL;
        double d = strtod(jp->p, &ep);
        if (ep > jp->p && ep <= jp->end) {
            jp->p = ep;
            res = j_new(J_NUM);
            res->num = d;
        }
    }
    jp->depth--;
    return res;
}

static jval_t *j_parse(const char *s, size_t len) {
    if (!s || len == 0) return NULL;
    jparse_t jp = { s, s + len, 0 };
    jval_t *v = jp_parse_val(&jp);
    if (!v) return NULL;
    jp_ws(&jp);
    return v;
}

static jval_t *j_get(const jval_t *o, const char *k) {
    if (!o || o->type != J_OBJ) return NULL;
    for (size_t i = 0; i < o->count; i++) {
        if (strcmp(o->keys[i], k) == 0) return o->items[i];
    }
    return NULL;
}

static const char *j_str(const jval_t *o, const char *k, const char *def) {
    jval_t *v = j_get(o, k);
    return (v && v->type == J_STR) ? v->str : def;
}

static double j_num(const jval_t *o, const char *k, double def) {
    jval_t *v = j_get(o, k);
    return (v && v->type == J_NUM) ? v->num : def;
}

static int j_int(const jval_t *o, const char *k, int def) {
    jval_t *v = j_get(o, k);
    return (v && v->type == J_NUM) ? (int)v->num : def;
}

static int j_bool(const jval_t *o, const char *k, int def) {
    jval_t *v = j_get(o, k);
    return (v && v->type == J_BOOL) ? v->b : def;
}

static void sb_jval_dump(sb_t *s, const jval_t *v) {
    if (!v || v->type == J_NULL) { sb_append(s, "null"); return; }
    switch (v->type) {
    case J_BOOL: sb_append(s, v->b ? "true" : "false"); break;
    case J_NUM:
        if (v->num == (double)(int64_t)v->num && v->num > -1e15 && v->num < 1e15)
            sb_printf(s, "%lld", (long long)(int64_t)v->num);
        else
            sb_printf(s, "%.15g", v->num);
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

/* ---------- HTTP I/O ---------- */

static int send_all(int fd, const char *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = send(fd, buf + off, len - off, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        off += (size_t)w;
    }
    return 0;
}

/* Browser access is limited to pages served from this device. Programs outside a
 * browser send no Origin header and are not affected. */
static int origin_is_local(const char *o) {
    if (!strncasecmp(o, "http://", 7)) o += 7;
    else if (!strncasecmp(o, "https://", 8)) o += 8;
    else return 0; /* also "null", which any site can produce with a sandboxed frame */
    size_t n = *o == '[' ? strcspn(o, "]") + 1 : strcspn(o, ":");
    char host[256];
    if (n >= sizeof(host) || n > strlen(o)) return 0;
    memcpy(host, o, n);
    host[n] = '\0';
    const char *port = o + n;
    if (*port && (*port != ':' || !port[1] || port[1 + strspn(port + 1, "0123456789")])) return 0;
    if (!strcmp(host, "[::1]") || !strcasecmp(host, "localhost")) return 1;
    struct in_addr a;
    if (inet_pton(AF_INET, host, &a) == 1) return (ntohl(a.s_addr) >> 24) == 127;
    static const char tail[] = ".localhost"; /* browsers resolve these to loopback */
    if (n < sizeof(tail) || strcasecmp(host + n - (sizeof(tail) - 1), tail)) return 0;
    for (size_t i = 0; i < n; i++)
        if (!isalnum((unsigned char)host[i]) && host[i] != '-' && host[i] != '.') return 0;
    return 1;
}

/* Local origin of the request being answered, or "". The server handles one
 * connection at a time. */
static char g_cors_origin[320];

static void sb_append_cors(sb_t *h) {
    sb_append(h, "Vary: Origin\r\n");
    if (g_cors_origin[0])
        sb_printf(h,
            "Access-Control-Allow-Origin: %s\r\n"
            "Access-Control-Allow-Headers: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n", g_cors_origin);
}

static int send_http(int fd, int status, const char *reason, const char *ctype,
                     const char *body, size_t blen) {
    sb_t h;
    sb_init(&h);
    sb_printf(&h,
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n",
        status, reason, ctype, blen);
    sb_append_cors(&h);
    sb_append(&h, "\r\n");
    int rc = send_all(fd, h.data, h.len);
    sb_free(&h);
    if (rc == 0 && blen > 0) rc = send_all(fd, body, blen);
    return rc;
}

static int send_json_error(int fd, int status, const char *reason,
                           const char *etype, const char *msg) {
    sb_t b;
    sb_init(&b);
    sb_append(&b, "{\"error\":{\"type\":");
    sb_json_cstr(&b, etype);
    sb_append(&b, ",\"message\":");
    sb_json_cstr(&b, msg);
    sb_append(&b, "}}");
    int rc = send_http(fd, status, reason, "application/json", b.data, b.len);
    sb_free(&b);
    return rc;
}

static int send_stream_headers(int fd, const char *ctype) {
    sb_t h;
    sb_init(&h);
    sb_printf(&h,
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: %s\r\n"
        "Cache-Control: no-cache\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: close\r\n",
        ctype);
    sb_append_cors(&h);
    sb_append(&h, "\r\n");
    int rc = send_all(fd, h.data, h.len);
    sb_free(&h);
    return rc;
}

static int send_chunk(int fd, const char *data, size_t len) {
    if (len == 0) return 0;
    char hdr[32];
    int hl = snprintf(hdr, sizeof(hdr), "%zx\r\n", len);
    if (send_all(fd, hdr, (size_t)hl) != 0) return -1;
    if (send_all(fd, data, len) != 0) return -1;
    return send_all(fd, "\r\n", 2);
}

static int send_chunk_end(int fd) {
    return send_all(fd, "0\r\n\r\n", 5);
}

static int send_sse_data(int fd, const char *json, size_t len) {
    sb_t s;
    sb_init(&s);
    sb_append(&s, "data: ");
    sb_append_mem(&s, json, len);
    sb_append(&s, "\n\n");
    int rc = send_chunk(fd, s.data, s.len);
    sb_free(&s);
    return rc;
}

static int send_sse_event(int fd, const char *ev, const char *json, size_t len) {
    sb_t s;
    sb_init(&s);
    sb_printf(&s, "event: %s\ndata: ", ev);
    sb_append_mem(&s, json, len);
    sb_append(&s, "\n\n");
    int rc = send_chunk(fd, s.data, s.len);
    sb_free(&s);
    return rc;
}

typedef struct {
    char method[16];
    char path[512];
    char origin[320]; /* Origin header, "" if absent */
    char *body;
    size_t body_len;
} http_req_t;

static const char *find_header_ci(const char *hdrs, size_t hlen, const char *name) {
    size_t nlen = strlen(name);
    const char *p = hdrs;
    const char *end = hdrs + hlen;
    while (p < end) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        const char *lend = nl ? nl : end;
        if ((size_t)(lend - p) > nlen && strncasecmp(p, name, nlen) == 0 && p[nlen] == ':') {
            const char *v = p + nlen + 1;
            while (v < lend && (*v == ' ' || *v == '\t')) v++;
            return v;
        }
        p = nl ? nl + 1 : end;
    }
    return NULL;
}

static int read_http_req(int fd, http_req_t *req) {
    memset(req, 0, sizeof(*req));
    size_t cap = 8192, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) return -1;
    char *hend = NULL;
    while (!hend) {
        if (len + 4096 + 1 > cap) {
            if (cap >= SRV_MAX_HDR) { free(buf); return -1; }
            cap *= 2;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); return -1; }
            buf = nb;
        }
        ssize_t r = recv(fd, buf + len, 4096, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            free(buf);
            return -1;
        }
        if (r == 0) { free(buf); return -1; }
        len += (size_t)r;
        buf[len] = '\0';
        hend = strstr(buf, "\r\n\r\n");
    }
    size_t hlen = (size_t)(hend - buf);
    const char *sp1 = (const char *)memchr(buf, ' ', hlen);
    if (!sp1) { free(buf); return -1; }
    size_t mlen = (size_t)(sp1 - buf);
    if (mlen >= sizeof(req->method)) mlen = sizeof(req->method) - 1;
    memcpy(req->method, buf, mlen);
    req->method[mlen] = '\0';
    const char *ps = sp1 + 1;
    const char *sp2 = (const char *)memchr(ps, ' ', (size_t)(buf + hlen - ps));
    if (!sp2) { free(buf); return -1; }
    size_t plen = (size_t)(sp2 - ps);
    const char *q = (const char *)memchr(ps, '?', plen);
    if (q) plen = (size_t)(q - ps);
    if (plen >= sizeof(req->path)) plen = sizeof(req->path) - 1;
    memcpy(req->path, ps, plen);
    req->path[plen] = '\0';

    const char *og = find_header_ci(buf, hlen, "Origin");
    if (og) {
        size_t n = 0, max = (size_t)(buf + hlen - og);
        while (n < max && og[n] != '\r' && og[n] != '\n') n++;
        while (n > 0 && (og[n - 1] == ' ' || og[n - 1] == '\t')) n--;
        /* empty or too long: keep a value that is not a local origin */
        if (n == 0 || n >= sizeof(req->origin)) snprintf(req->origin, sizeof(req->origin), "null");
        else memcpy(req->origin, og, n); /* zero-filled above */
    }

    const char *te = find_header_ci(buf, hlen, "Transfer-Encoding");
    const char *cl = find_header_ci(buf, hlen, "Content-Length");
    char *body_start = hend + 4;
    size_t have = len - (size_t)(body_start - buf);

    if (te && strncasecmp(te, "chunked", 7) == 0) {
        /* Read raw chunked stream into raw buffer until "0\r\n\r\n" */
        sb_t raw;
        sb_init(&raw);
        sb_append_mem(&raw, body_start, have);
        free(buf);
        sb_t out;
        sb_init(&out);
        size_t pos = 0;
        for (;;) {
            /* Find chunk size line */
            const char *crlf = NULL;
            while (!(crlf = (pos < raw.len) ? strstr(raw.data + pos, "\r\n") : NULL)) {
                char tmp[4096];
                ssize_t r = recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) { if (r < 0 && errno == EINTR) continue; sb_free(&raw); sb_free(&out); return -1; }
                sb_append_mem(&raw, tmp, (size_t)r);
                if (raw.len > SRV_MAX_BODY + 65536) { sb_free(&raw); sb_free(&out); return -1; }
            }
            size_t csz = (size_t)strtoul(raw.data + pos, NULL, 16);
            pos = (size_t)(crlf - raw.data) + 2;
            if (csz == 0) break;
            if (out.len + csz > SRV_MAX_BODY) { sb_free(&raw); sb_free(&out); return -1; }
            while (raw.len - pos < csz + 2) {
                char tmp[4096];
                ssize_t r = recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) { if (r < 0 && errno == EINTR) continue; sb_free(&raw); sb_free(&out); return -1; }
                sb_append_mem(&raw, tmp, (size_t)r);
            }
            sb_append_mem(&out, raw.data + pos, csz);
            pos += csz + 2;
        }
        sb_free(&raw);
        req->body = out.data ? out.data : (char *)calloc(1, 1);
        req->body_len = out.len;
        return 0;
    }

    size_t need = cl ? (size_t)strtoul(cl, NULL, 10) : 0;
    if (need > SRV_MAX_BODY) { free(buf); return -1; }
    char *body = (char *)malloc(need + 1);
    if (!body) { free(buf); return -1; }
    size_t copy = have < need ? have : need;
    if (copy > 0) memcpy(body, body_start, copy);
    free(buf);
    size_t got = copy;
    while (got < need) {
        ssize_t r = recv(fd, body + got, need - got, 0);
        if (r < 0) { if (errno == EINTR) continue; free(body); return -1; }
        if (r == 0) { free(body); return -1; }
        got += (size_t)r;
    }
    body[need] = '\0';
    req->body = body;
    req->body_len = need;
    return 0;
}

/* ---------- Qwen4 prompt formatter (matches GGUF native template) ---------- */

/* one picture or sound of a message, base64 (or a data: URL). Addresses are not fetched. */
static void sb_append_media(sb_t *s, const char *b64, int sound) {
    const char *c = b64 && !strncmp(b64, "data:", 5) ? strchr(b64, ',') : NULL; char *t = NULL; unsigned char *d = NULL;
    if (c) b64 = c + 1;
    if (b64 && *b64 && (c || !strstr(b64, "://"))) { size_t n = media_base64(b64, strlen(b64), &d); if (n) t = sound ? media_sound("recording", d, n) : media_picture("picture", d, n); }
    sb_append(s, t ? t : sound ? "[a sound recording that could not be read]\n" : "[a picture that could not be read]\n"); free(t); free(d);
}
static void sb_append_content_val(sb_t *s, const jval_t *c) {
    if (!c) return;
    if (c->type == J_STR) {
        sb_append_mem(s, c->str, c->slen);
    } else if (c->type == J_ARR) {
        for (size_t i = 0; i < c->count; i++) {
            const jval_t *it = c->items[i];
            if (!it) continue;
            if (it->type == J_STR) sb_append_mem(s, it->str, it->slen);
            else if (it->type == J_OBJ) {
                const char *tp = j_str(it, "type", "");
                if (strcmp(tp, "text") == 0) {
                    const char *tx = j_str(it, "text", "");
                    sb_append(s, tx);
                } else if (strcmp(tp, "tool_result") == 0) {
                    const jval_t *rc = j_get(it, "content");
                    sb_append_content_val(s, rc);
                } else if (!strcmp(tp, "image_url") || !strcmp(tp, "input_image")) {
                    const jval_t *u = j_get(it, "image_url"); sb_append_media(s, u && u->type == J_OBJ ? j_str(u, "url", "") : j_str(it, "image_url", ""), 0);
                } else if (!strcmp(tp, "image") || !strcmp(tp, "audio")) {
                    const jval_t *u = j_get(it, "source"); sb_append_media(s, u ? j_str(u, "data", "") : j_str(it, "data", ""), tp[0] == 'a');
                } else if (!strcmp(tp, "input_audio")) {
                    const jval_t *u = j_get(it, "input_audio"); sb_append_media(s, u ? j_str(u, "data", "") : "", 1);
                }
            }
        }
    } else if (c->type == J_OBJ) {
        sb_jval_dump(s, c);
    }
}

static void sb_append_tool_call_xml(sb_t *s, const char *name, const jval_t *args) {
    sb_append(s, "<tool_call>\n<function=");
    sb_append(s, name ? name : "");
    sb_append(s, ">\n");
    jval_t *parsed = NULL;
    const jval_t *map = args;
    if (args && args->type == J_STR) {
        parsed = j_parse(args->str, args->slen);
        if (parsed && parsed->type == J_OBJ) map = parsed;
    }
    if (map && map->type == J_OBJ) {
        for (size_t i = 0; i < map->count; i++) {
            sb_append(s, "<parameter=");
            sb_append(s, map->keys[i]);
            sb_append(s, ">\n");
            const jval_t *val = map->items[i];
            if (val && val->type == J_STR) sb_append_mem(s, val->str, val->slen);
            else sb_jval_dump(s, val);
            sb_append(s, "\n</parameter>\n");
        }
    }
    if (parsed) j_free(parsed);
    sb_append(s, "</function>\n</tool_call>");
}

/* Format tools JSON array (OpenAI, Anthropic, or Ollama) into Qwen4 <tools> block */
static void sb_append_tools_header(sb_t *s, const jval_t *tools) {
    if (!tools || tools->type != J_ARR || tools->count == 0) return;
    sb_append(s,
        "\n\n# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n");
    for (size_t i = 0; i < tools->count; i++) {
        const jval_t *t = tools->items[i];
        if (!t || t->type != J_OBJ) continue;
        if (j_get(t, "function")) {
            sb_jval_dump(s, t);
        } else if (j_get(t, "input_schema")) {
            /* Convert Anthropic tool schema to OpenAI function wrapper */
            sb_append(s, "{\"type\":\"function\",\"function\":{\"name\":");
            sb_json_cstr(s, j_str(t, "name", ""));
            const char *desc = j_str(t, "description", NULL);
            if (desc) { sb_append(s, ",\"description\":"); sb_json_cstr(s, desc); }
            sb_append(s, ",\"parameters\":");
            sb_jval_dump(s, j_get(t, "input_schema"));
            sb_append(s, "}}");
        } else {
            sb_append(s, "{\"type\":\"function\",\"function\":");
            sb_jval_dump(s, t);
            sb_append(s, "}");
        }
        sb_append_char(s, '\n');
    }
    sb_append(s,
        "</tools>\n\n"
        "If you choose to call a function, use exactly this format:\n"
        "<tool_call>\n"
        "<function={function-name}>\n"
        "<parameter={parameter-name}>\n"
        "{parameter-value}\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>");
}

/* Format messages array (OpenAI/Ollama or Anthropic) into Qwen4 prompt text */
static char *format_chat_prompt(const jval_t *sys_val, const jval_t *msgs,
                                const jval_t *tools, int think) {
    sb_t s;
    sb_init(&s);
    const char *effort = think ? "high" : "off";
    sb_printf(&s, "<|im_start|>system\nReasoning effort is set to %s.", effort);
    sb_append_tools_header(&s, tools);
    sb_append(&s, "<|im_end|>\n");

    if (sys_val) {
        sb_append(&s, "<|im_start|>system\n");
        sb_append_content_val(&s, sys_val);
        sb_append(&s, "<|im_end|>\n");
    }

    if (msgs && msgs->type == J_ARR) {
        for (size_t i = 0; i < msgs->count; i++) {
            const jval_t *m = msgs->items[i];
            if (!m || m->type != J_OBJ) continue;
            const char *role = j_str(m, "role", "user");
            if (strcmp(role, "developer") == 0) role = "system";

            if (strcmp(role, "system") == 0) {
                sb_append(&s, "<|im_start|>system\n");
                sb_append_content_val(&s, j_get(m, "content"));
                sb_append(&s, "<|im_end|>\n");
            } else if (strcmp(role, "user") == 0) {
                const jval_t *content = j_get(m, "content");
                int has_tool_result = 0;
                if (content && content->type == J_ARR) {
                    for (size_t k = 0; k < content->count; k++) {
                        const jval_t *b = content->items[k];
                        if (b && b->type == J_OBJ && strcmp(j_str(b, "type", ""), "tool_result") == 0)
                            has_tool_result = 1;
                    }
                }
                if (has_tool_result) {
                    /* Anthropic tool_result blocks live inside role="user" */
                    for (size_t k = 0; k < content->count; k++) {
                        const jval_t *b = content->items[k];
                        if (!b || b->type != J_OBJ) continue;
                        const char *tp = j_str(b, "type", "");
                        if (strcmp(tp, "tool_result") == 0) {
                            sb_append(&s, "<|im_start|>tool\n");
                            sb_append_content_val(&s, j_get(b, "content"));
                            sb_append(&s, "\n<|im_end|>\n");
                        } else if (!strcmp(tp, "text") || !strcmp(tp, "image") || !strcmp(tp, "image_url") || !strcmp(tp, "input_audio")) {
                            const jval_t one = { .type = J_ARR, .items = (jval_t **)&content->items[k], .count = 1 };
                            sb_append(&s, "<|im_start|>user\n");
                            sb_append_content_val(&s, &one);
                            sb_append(&s, "<|im_end|>\n");
                        }
                    }
                } else {
                    sb_append(&s, "<|im_start|>user\n");
                    const jval_t *im = j_get(m, "images");           /* Ollama */
                    if (im && im->type == J_ARR) for (size_t k = 0; k < im->count; k++) if (im->items[k] && im->items[k]->type == J_STR) sb_append_media(&s, im->items[k]->str, 0);
                    sb_append_content_val(&s, content);
                    sb_append(&s, "<|im_end|>\n");
                }
            } else if (strcmp(role, "assistant") == 0) {
                sb_append(&s, "<|im_start|>assistant\n<think>");
                const char *rc = j_str(m, "reasoning_content", NULL);
                if (!rc) rc = j_str(m, "thinking", NULL);
                if (!rc) rc = j_str(m, "reasoning", NULL);
                if (rc && *rc) sb_append(&s, rc);
                const jval_t *content = j_get(m, "content");
                if (content && content->type == J_ARR) {
                    for (size_t k = 0; k < content->count; k++) {
                        const jval_t *b = content->items[k];
                        if (b && b->type == J_OBJ && strcmp(j_str(b, "type", ""), "thinking") == 0)
                            sb_append(&s, j_str(b, "thinking", ""));
                    }
                }
                sb_append(&s, "</think>");
                if (content && content->type == J_STR) {
                    sb_append_mem(&s, content->str, content->slen);
                } else if (content && content->type == J_ARR) {
                    for (size_t k = 0; k < content->count; k++) {
                        const jval_t *b = content->items[k];
                        if (!b || b->type != J_OBJ) continue;
                        const char *tp = j_str(b, "type", "");
                        if (strcmp(tp, "text") == 0) sb_append(&s, j_str(b, "text", ""));
                        else if (strcmp(tp, "tool_use") == 0)
                            sb_append_tool_call_xml(&s, j_str(b, "name", ""), j_get(b, "input"));
                    }
                }
                const jval_t *tcs = j_get(m, "tool_calls");
                if (tcs && tcs->type == J_ARR) {
                    for (size_t k = 0; k < tcs->count; k++) {
                        const jval_t *tc = tcs->items[k];
                        if (!tc || tc->type != J_OBJ) continue;
                        const jval_t *fn = j_get(tc, "function");
                        if (fn && fn->type == J_OBJ)
                            sb_append_tool_call_xml(&s, j_str(fn, "name", ""), j_get(fn, "arguments"));
                        else
                            sb_append_tool_call_xml(&s, j_str(tc, "name", ""), j_get(tc, "arguments"));
                    }
                }
                sb_append(&s, "<|im_end|>\n");
            } else if (strcmp(role, "tool") == 0) {
                sb_append(&s, "<|im_start|>tool\n");
                sb_append_content_val(&s, j_get(m, "content"));
                sb_append(&s, "\n<|im_end|>\n");
            }
        }
    }
    sb_append(&s, "<|im_start|>assistant\n<think>");
    if (!think) sb_append(&s, "</think>");
    return s.data;
}

/* ---------- parsed tool calls & thinking split ---------- */

typedef struct {
    char *name;
    char *args_json;   /* valid JSON object string */
    char id[32];
} parsed_tc_t;

typedef struct {
    sb_t thinking;
    sb_t text;
    parsed_tc_t *tcs;
    size_t n_tcs;
} parsed_out_t;

static void parsed_out_free(parsed_out_t *po) {
    sb_free(&po->thinking);
    sb_free(&po->text);
    for (size_t i = 0; i < po->n_tcs; i++) {
        free(po->tcs[i].name);
        free(po->tcs[i].args_json);
    }
    free(po->tcs);
    po->tcs = NULL;
    po->n_tcs = 0;
}

static char *trim_dup(const char *p, size_t n) {
    while (n > 0 && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) { p++; n--; }
    while (n > 0 && (p[n - 1] == ' ' || p[n - 1] == '\t' || p[n - 1] == '\n' || p[n - 1] == '\r')) n--;
    char *r = (char *)malloc(n + 1);
    if (!r) abort();
    if (n > 0) memcpy(r, p, n);
    r[n] = '\0';
    return r;
}

static int is_valid_json_value(const char *s, size_t n) {
    if (n == 0) return 0;
    char c = s[0];
    if (c == '{' || c == '[' || c == '"') {
        jval_t *v = j_parse(s, n);
        if (!v) return 0;
        j_free(v);
        return 1;
    }
    if ((n == 4 && memcmp(s, "true", 4) == 0) ||
        (n == 5 && memcmp(s, "false", 5) == 0) ||
        (n == 4 && memcmp(s, "null", 4) == 0)) return 1;
    if (c == '-' || (c >= '0' && c <= '9')) {
        char *ep = NULL;
        (void)strtod(s, &ep);
        if (ep == s + n) return 1;
    }
    return 0;
}

static uint64_t g_req_seq = 1;

static void parse_tool_calls_from_text(const char *src, size_t len, parsed_out_t *po) {
    const char *p = src;
    const char *end = src + len;
    while (p < end) {
        const char *tc = strstr(p, "<tool_call>");
        if (!tc || tc >= end) {
            sb_append_mem(&po->text, p, (size_t)(end - p));
            break;
        }
        sb_append_mem(&po->text, p, (size_t)(tc - p));
        const char *te = strstr(tc + 11, "</tool_call>");
        if (!te || te > end) {
            /* Incomplete tool_call block: stop here (keep text before it) */
            break;
        }
        const char *blk = tc + 11;
        const char *fn = strstr(blk, "<function=");
        if (fn && fn < te) {
            const char *fne = (const char *)memchr(fn + 10, '>', (size_t)(te - (fn + 10)));
            if (fne) {
                char *fname = trim_dup(fn + 10, (size_t)(fne - (fn + 10)));
                const char *body = fne + 1;
                const char *fend = strstr(body, "</function>");
                if (!fend || fend > te) fend = te;
                sb_t args;
                sb_init(&args);
                sb_append_char(&args, '{');
                int first = 1;
                const char *pp = body;
                while (pp < fend) {
                    const char *ps = strstr(pp, "<parameter=");
                    if (!ps || ps >= fend) break;
                    const char *pse = (const char *)memchr(ps + 11, '>', (size_t)(fend - (ps + 11)));
                    if (!pse) break;
                    char *pname = trim_dup(ps + 11, (size_t)(pse - (ps + 11)));
                    const char *vs = pse + 1;
                    /* Strip a single leading newline after <parameter=...> */
                    if (vs < fend && *vs == '\r') vs++;
                    if (vs < fend && *vs == '\n') vs++;
                    const char *ve = strstr(vs, "</parameter>");
                    if (!ve || ve > fend) { free(pname); break; }
                    size_t vlen = (size_t)(ve - vs);
                    if (vlen > 0 && vs[vlen - 1] == '\n') vlen--;
                    if (vlen > 0 && vs[vlen - 1] == '\r') vlen--;
                    if (!first) sb_append_char(&args, ',');
                    first = 0;
                    sb_json_cstr(&args, pname);
                    sb_append_char(&args, ':');
                    if (is_valid_json_value(vs, vlen)) sb_append_mem(&args, vs, vlen);
                    else sb_json_str(&args, vs, vlen);
                    free(pname);
                    pp = ve + 12;
                }
                sb_append_char(&args, '}');
                po->tcs = (parsed_tc_t *)realloc(po->tcs, (po->n_tcs + 1) * sizeof(*po->tcs));
                if (!po->tcs) abort();
                parsed_tc_t *dst = &po->tcs[po->n_tcs++];
                dst->name = fname;
                dst->args_json = args.data;
                snprintf(dst->id, sizeof(dst->id), "call_%llu_%zu",
                         (unsigned long long)g_req_seq, po->n_tcs);
            }
        } else {
            /* JSON fallback inside <tool_call>...</tool_call>: {"name":"...","arguments":{...}} */
            char *jb = trim_dup(blk, (size_t)(te - blk));
            jval_t *jv = j_parse(jb, strlen(jb));
            free(jb);
            if (jv && jv->type == J_OBJ) {
                const char *jname = j_str(jv, "name", NULL);
                const jval_t *jargs = j_get(jv, "arguments");
                if (jname && *jname) {
                    sb_t args; sb_init(&args);
                    if (jargs && jargs->type == J_STR) sb_append_mem(&args, jargs->str, jargs->slen);
                    else if (jargs) sb_jval_dump(&args, jargs);
                    else sb_append(&args, "{}");
                    po->tcs = (parsed_tc_t *)realloc(po->tcs, (po->n_tcs + 1) * sizeof(*po->tcs));
                    if (!po->tcs) abort();
                    parsed_tc_t *dst = &po->tcs[po->n_tcs++];
                    dst->name = strdup(jname);
                    dst->args_json = args.data;
                    snprintf(dst->id, sizeof(dst->id), "call_%llu_%zu",
                             (unsigned long long)g_req_seq, po->n_tcs);
                }
            }
            j_free(jv);
        }
        p = te + 12;
    }
    /* Trim trailing whitespace from text when tool calls were emitted */
    if (po->n_tcs > 0) {
        while (po->text.len > 0) {
            char c = po->text.data[po->text.len - 1];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') po->text.data[--po->text.len] = '\0';
            else break;
        }
    }
}

static void parse_full_output(const char *raw, size_t len, int started_in_think, parsed_out_t *po) {
    memset(po, 0, sizeof(*po));
    sb_init(&po->thinking);
    sb_init(&po->text);
    const char *body = raw;
    size_t blen = len;
    if (started_in_think) {
        const char *te = strstr(raw, "</think>");
        if (te) {
            sb_append_mem(&po->thinking, raw, (size_t)(te - raw));
            body = te + 8;
            while (body < raw + len && (*body == '\n' || *body == '\r')) body++;
            blen = (size_t)((raw + len) - body);
        } else {
            sb_append_mem(&po->thinking, raw, len);
            return;
        }
    }
    parse_tool_calls_from_text(body, blen, po);
}

/* ---------- prefix-caching inference core ---------- */

typedef struct {
    qwen4_model *m;
    const server_opts *o;
    int *cached_ids;
    int cached_n;
    qwen4_ckpt *ck;          /* state at the end of the last prompt */
    int *ck_ids, ck_n;
    int cap;
    float *r0;
    int *prompt_ids;
} srv_state_t;

static int srv_is_stop_tok(const tokenizer *t, int id) {
    return id == t->id_im_end || id == t->id_eot;
}

static int srv_argmax(const float *l, int n) {
    int b = 0;
    float bv = l[0];
    for (int i = 1; i < n; i++) if (l[i] > bv) { bv = l[i]; b = i; }
    return b;
}

/* Find longest trailing prefix of `buf` that matches a prefix of `tag` */
static size_t partial_tag_len(const char *buf, size_t blen, const char *tag) {
    size_t tlen = strlen(tag);
    size_t maxk = blen < tlen - 1 ? blen : tlen - 1;
    for (size_t k = maxk; k > 0; k--) {
        if (memcmp(buf + blen - k, tag, k) == 0) return k;
    }
    return 0;
}

/* Number of complete UTF-8 bytes at start of buf (holds back incomplete char) */
static size_t complete_utf8_len(const char *buf, size_t len) {
    if (len == 0) return 0;
    size_t i = len;
    while (i > 0 && i + 4 >= len && ((unsigned char)buf[i - 1] & 0xC0) == 0x80) i--;
    if (i == 0) return len; /* stray continuation byte */
    unsigned char lead = (unsigned char)buf[i - 1];
    size_t need = 1;
    if ((lead & 0x80) == 0) need = 1;
    else if ((lead & 0xE0) == 0xC0) need = 2;
    else if ((lead & 0xF0) == 0xE0) need = 3;
    else if ((lead & 0xF8) == 0xF0) need = 4;
    else return len;
    if (len - (i - 1) < need) return i - 1;
    return len;
}

typedef struct {
    int temp_set;
    float temp;
    float top_p;
    int top_k;
    float rep_pen;
    int max_tokens;
    int think;
    char *stops[SRV_MAX_STOPS];
    int n_stops;
    int stream;
    int raw; /* /v1/completions or /api/generate raw prompt */
    uint64_t seed; /* 0 = none given */
    int want_usage;
} gen_params_t;

static void gen_params_free(gen_params_t *gp) {
    for (int i = 0; i < gp->n_stops; i++) free(gp->stops[i]);
    gp->n_stops = 0;
}

static void gen_params_add_stop(gen_params_t *gp, const jval_t *sv) {
    if (!sv) return;
    if (sv->type == J_STR && sv->slen > 0 && gp->n_stops < SRV_MAX_STOPS) {
        gp->stops[gp->n_stops++] = strdup(sv->str);
    } else if (sv->type == J_ARR) {
        for (size_t i = 0; i < sv->count && gp->n_stops < SRV_MAX_STOPS; i++) {
            const jval_t *it = sv->items[i];
            if (it && it->type == J_STR && it->slen > 0)
                gp->stops[gp->n_stops++] = strdup(it->str);
        }
    }
}

/* "seed" of a request (Ollama: in options): the same request then gives the same text */
static void gen_params_set_seed(gen_params_t *gp, const jval_t *o) {
    const jval_t *v = o ? j_get(o, "seed") : NULL;
    if (!v || v->type != J_NUM) return;
    uint64_t x = (uint64_t)(int64_t)v->num + 0x9e3779b97f4a7c15ull;   /* splitmix64: 0, 1, 2 .. must not look alike */
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull; x = (x ^ (x >> 27)) * 0x94d049bb133111ebull; x ^= x >> 31;
    gp->seed = x ? x : 1;
}

typedef int (*emit_cb_t)(void *ctx, int is_think, const char *piece, size_t len);

typedef struct {
    int prompt_tok;
    int gen_tok;
    double prefill_s;
    double decode_s;
    int hit_stop_seq;
    const char *stop_seq;    /* the one that was hit, belongs to the gen_params_t */
    int hit_length;
    int hit_eos;
    int client_gone;
    int prefix_reused;
    sb_t raw_out;
} gen_res_t;

typedef struct {
    int in_think;
    int in_tool;
    sb_t pend;
    emit_cb_t cb;
    void *cb_ctx;
    int dead;
} stream_filt_t;

static void sf_flush_safe(stream_filt_t *sf, int force) {
    if (sf->dead || sf->in_tool || !sf->cb || sf->pend.len == 0) return;
    if (force) {
        if (sf->pend.len > 0) {
            if (sf->cb(sf->cb_ctx, sf->in_think, sf->pend.data, sf->pend.len) != 0) sf->dead = 1;
            sf->pend.len = 0;
            sf->pend.data[0] = '\0';
        }
        return;
    }
    while (!sf->dead && !sf->in_tool && sf->pend.len > 0) {
        const char *tag = sf->in_think ? "</think>" : "<tool_call>";
        size_t tlen = strlen(tag);
        const char *hit = strstr(sf->pend.data, tag);
        if (hit) {
            size_t before = (size_t)(hit - sf->pend.data);
            if (before > 0) {
                if (sf->cb(sf->cb_ctx, sf->in_think, sf->pend.data, before) != 0) {
                    sf->dead = 1;
                    return;
                }
            }
            if (sf->in_think) {
                sf->in_think = 0;
                size_t skip = before + tlen;
                while (skip < sf->pend.len && (sf->pend.data[skip] == '\n' || sf->pend.data[skip] == '\r'))
                    skip++;
                memmove(sf->pend.data, sf->pend.data + skip, sf->pend.len - skip + 1);
                sf->pend.len -= skip;
                continue;
            } else {
                sf->in_tool = 1;
                sf->pend.len = 0;
                sf->pend.data[0] = '\0';
                return;
            }
        }
        size_t hold = partial_tag_len(sf->pend.data, sf->pend.len, tag);
        size_t safe = sf->pend.len - hold;
        safe = complete_utf8_len(sf->pend.data, safe);
        if (safe == 0) break;
        if (sf->cb(sf->cb_ctx, sf->in_think, sf->pend.data, safe) != 0) {
            sf->dead = 1;
            return;
        }
        memmove(sf->pend.data, sf->pend.data + safe, sf->pend.len - safe + 1);
        sf->pend.len -= safe;
    }
}

static void sf_push(stream_filt_t *sf, const char *p, size_t n) {
    if (sf->dead || sf->in_tool || n == 0) return;
    sb_append_mem(&sf->pend, p, n);
    sf_flush_safe(sf, 0);
}

/* Add a token's text and look for stop strings. Text before a stop string is always sent, the string itself
 * never: bytes that could be the beginning of one wait in raw_out until the next token decides. */
static void emit_piece(gen_res_t *gr, const gen_params_t *gp, stream_filt_t *sf, size_t *fed, const char *p, size_t n) {
    sb_t *o = &gr->raw_out;
    const size_t old = o->len;
    sb_append_mem(o, p, n);
    size_t cut = o->len, hold = 0;
    for (int i = 0; i < gp->n_stops; i++) {
        const char *st = gp->stops[i];
        const size_t sl = strlen(st), from = old >= sl ? old - sl + 1 : 0;   /* a match must end in the new piece */
        const char *hit = o->len >= sl ? memmem(o->data + from, o->len - from, st, sl) : NULL;
        if (hit) {
            const size_t at = (size_t)(hit - o->data);
            if (!gr->hit_stop_seq || at < cut) { cut = at; gr->stop_seq = st; }
            gr->hit_stop_seq = 1;
        } else {
            const size_t k = partial_tag_len(o->data, o->len, st);
            if (k > hold) hold = k;
        }
    }
    if (gr->hit_stop_seq) { o->len = cut; o->data[cut] = '\0'; hold = 0; }
    if (o->len > *fed + hold) { sf_push(sf, o->data + *fed, o->len - hold - *fed); *fed = o->len - hold; }
}

static int run_generate(srv_state_t *st, const char *prompt_text,
                        const gen_params_t *gp, emit_cb_t cb, void *cb_ctx,
                        gen_res_t *gr) {
    memset(gr, 0, sizeof(*gr));
    sb_init(&gr->raw_out);
    qwen4_model *m = st->m;
    const tokenizer *tok = qwen4_tokenizer(m);
    int n_ctx = qwen4_n_ctx(m);
    int n_vocab = qwen4_n_vocab(m);

    int np = media_encode((tokenizer *)tok, prompt_text, st->prompt_ids, n_ctx + 16, 1);
    if (np <= 0) return -2;
    if (np >= n_ctx - 4) return -3; /* context length exceeded */

    int max_new = gp->max_tokens > 0 ? gp->max_tokens : st->o->default_max_tokens;
    if (np + max_new + 2 > n_ctx) max_new = n_ctx - np - 2;
    if (max_new < 1) return -3;

    gr->prompt_tok = np;

    /* Prefix cache check: reuse only when cached_n < np so we always eval >= 1 token */
    int common = 0;
    if (st->cached_n > 0 && np > st->cached_n &&
        memcmp(st->cached_ids, st->prompt_ids, (size_t)st->cached_n * sizeof(int)) == 0) {
        common = st->cached_n;
    }
    /* The last reply may come back re-rendered (trimmed, thinking dropped) or
     * be regenerated: the recurrent state cannot be cut, so fall back to the
     * checkpoint taken at the end of the last prompt. */
    int from_ck = 0;
    if (common == 0 && st->ck_n > 0 && np >= st->ck_n &&
        memcmp(st->ck_ids, st->prompt_ids, (size_t)st->ck_n * sizeof(int)) == 0) {
        common = st->ck_n;
        from_ck = 1;
    }
    gr->prefix_reused = common;

    qwen4_mtp_context(m, !st->o->no_mtp_spec);
    double t0 = srv_now_sec();
    float *logits = NULL;
    if (common == 0) {
        qwen4_reset(m);
        st->cached_n = st->ck_n = 0;
        logits = qwen4_eval(m, st->prompt_ids, np, 0);
    } else {
        if (from_ck) { qwen4_ckpt_load(m, st->ck); st->cached_n = common; }
        logits = common < np ? qwen4_eval(m, st->prompt_ids + common, np - common, common)
                             : qwen4_logits(m);
    }
    if (qwen4_ckpt_save(m, &st->ck, np) == 0) {
        memcpy(st->ck_ids, st->prompt_ids, (size_t)np * sizeof(int));
        st->ck_n = np;
    } else st->ck_n = 0;
    gr->prefill_s = srv_now_sec() - t0;

    /* All np prompt tokens are now evaluated in model state */
    memcpy(st->cached_ids, st->prompt_ids, (size_t)np * sizeof(int));
    int n_proc = np;
    st->cached_n = n_proc;

    sampler s;
    s.temp = gp->temp;
    s.top_k = gp->top_k > 0 ? gp->top_k : st->o->default_top_k;
    s.top_p = gp->top_p > 0.0f ? gp->top_p : st->o->default_top_p;
    s.rep_pen = gp->rep_pen > 0.0f ? gp->rep_pen : st->o->default_rep_pen;
    s.rng = gp->seed ? gp->seed : (uint64_t)srv_now_ns() ^ ((uint64_t)getpid() << 20);
    /* Speculation is exact for sampling too: every emitted token is drawn
     * from the verify row's own distribution (one rng draw per token, as in
     * the plain loop); the guess is kept only when the draw equals it. */
    int spec = !st->o->no_mtp_spec && qwen4_spec_ok(m);

    stream_filt_t sf;
    memset(&sf, 0, sizeof(sf));
    sf.in_think = (!gp->raw && gp->think) ? 1 : 0;
    sf.cb = cb;
    sf.cb_ctx = cb_ctx;
    sb_init(&sf.pend);

    double t1 = srv_now_sec();
    int pending = -1;
    int gen = 0;

    size_t fed = 0;   /* bytes of raw_out handed to the filter */
#define EMIT_ONE(tok_id) do { \
    char _sb[64]; \
    int _sn = tok_decode((tokenizer *)tok, (tok_id), _sb, (int)sizeof(_sb)); \
    if (_sn > 0) emit_piece(gr, gp, &sf, &fed, _sb, (size_t)_sn); \
} while (0)

    int first = qwen4_sample(m, logits, &s, st->cached_ids, n_proc);
    if (srv_is_stop_tok(tok, first)) {
        gr->hit_eos = 1;
    } else {
        gen++;
        EMIT_ONE(first);
        if (!gr->hit_stop_seq && !sf.dead) {
            st->cached_ids[n_proc] = first;
            pending = first;
        }
    }

    while (pending >= 0 && gen < max_new && !gr->hit_eos && !gr->hit_stop_seq && !sf.dead && !g_stop) {
        if (spec && n_proc + 2 < n_ctx && gen + 1 < max_new) {
            float *dl = qwen4_mtp_draft(m, pending, qwen4_mtp_h(m), n_proc);
            if (!dl) { spec = 0; continue; }
            int xhat = srv_argmax(dl, n_vocab);
            st->cached_ids[n_proc + 1] = xhat;
            qwen4_spec_snapshot(m);
            qwen4_eval_verify(m, st->cached_ids + n_proc, 2, n_proc, st->r0);
            int v0 = qwen4_sample(m, st->r0, &s, st->cached_ids, n_proc + 1);
            if (v0 == xhat) {
                n_proc += 2;
                st->cached_n = n_proc;
                pending = -1;
                if (srv_is_stop_tok(tok, xhat)) { gr->hit_eos = 1; break; }
                gen++;
                EMIT_ONE(xhat);
                if (gr->hit_stop_seq || sf.dead || gen >= max_new) break;
                int f = qwen4_sample(m, qwen4_logits(m), &s, st->cached_ids, n_proc);
                if (srv_is_stop_tok(tok, f)) { gr->hit_eos = 1; break; }
                gen++;
                EMIT_ONE(f);
                if (gr->hit_stop_seq || sf.dead) break;
                st->cached_ids[n_proc] = f;
                pending = f;
            } else {
                qwen4_spec_reject(m, pending);
                n_proc += 1;
                st->cached_n = n_proc;
                pending = -1;
                if (srv_is_stop_tok(tok, v0)) { gr->hit_eos = 1; break; }
                gen++;
                EMIT_ONE(v0);
                if (gr->hit_stop_seq || sf.dead) break;
                st->cached_ids[n_proc] = v0;
                pending = v0;
            }
        } else {
            if (n_proc + 1 >= n_ctx) { gr->hit_length = 1; break; }
            logits = qwen4_eval(m, st->cached_ids + n_proc, 1, n_proc);
            n_proc += 1;
            st->cached_n = n_proc;
            pending = -1;
            int nx = qwen4_sample(m, logits, &s, st->cached_ids, n_proc);
            if (srv_is_stop_tok(tok, nx)) { gr->hit_eos = 1; break; }
            gen++;
            EMIT_ONE(nx);
            if (gr->hit_stop_seq || sf.dead) break;
            st->cached_ids[n_proc] = nx;
            pending = nx;
        }
    }
#undef EMIT_ONE

    if (!gr->hit_eos && !gr->hit_stop_seq && !sf.dead && gen >= max_new) gr->hit_length = 1;
    if (!sf.dead && gr->raw_out.len > fed) sf_push(&sf, gr->raw_out.data + fed, gr->raw_out.len - fed);
    if (!sf.dead) sf_flush_safe(&sf, 1);
    gr->client_gone = sf.dead;
    gr->gen_tok = gen;
    gr->decode_s = srv_now_sec() - t1;
    sb_free(&sf.pend);
    fprintf(stderr, "srv: prefill %d (reused %d) in %.2fs | gen %d in %.2fs (%.2f tok/s) | ctx %d/%d\n",
            np, common, gr->prefill_s, gen, gr->decode_s,
            gr->decode_s > 0 ? (double)gen / gr->decode_s : 0.0, n_proc, n_ctx);
    return 0;
}

/* ---------- OpenAI streaming & handlers ---------- */

typedef struct {
    int fd;
    char id[32];
    int64_t created;
    const char *model;
    int sent_role;
} oai_stream_ctx_t;

static int oai_chat_emit(void *vctx, int is_think, const char *piece, size_t len) {
    oai_stream_ctx_t *c = (oai_stream_ctx_t *)vctx;
    sb_t s;
    sb_init(&s);
    sb_printf(&s,
        "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":",
        c->id, (long long)c->created);
    sb_json_cstr(&s, c->model);
    sb_append(&s, ",\"choices\":[{\"index\":0,\"delta\":{");
    if (!c->sent_role) {
        sb_append(&s, "\"role\":\"assistant\",");
        c->sent_role = 1;
    }
    sb_append(&s, is_think ? "\"reasoning_content\":" : "\"content\":");
    sb_json_str(&s, piece, len);
    sb_append(&s, "},\"finish_reason\":null}]}");
    int rc = send_sse_data(c->fd, s.data, s.len);
    sb_free(&s);
    return rc;
}

static void handle_oai_chat(srv_state_t *st, int fd, const jval_t *req) {
    gen_params_t gp;
    memset(&gp, 0, sizeof(gp));
    gp.temp = (float)j_num(req, "temperature", st->o->default_temp);
    gp.top_p = (float)j_num(req, "top_p", st->o->default_top_p);
    gp.top_k = j_int(req, "top_k", st->o->default_top_k);
    gp.rep_pen = (float)j_num(req, "frequency_penalty", 0.0) > 0.0 ? 1.1f : st->o->default_rep_pen;
    gp.max_tokens = j_int(req, "max_tokens", j_int(req, "max_completion_tokens", st->o->default_max_tokens));
    gp.stream = j_bool(req, "stream", 0);
    gp.think = st->o->think;
    const jval_t *re = j_get(req, "reasoning_effort");
    if (re && re->type == J_STR) gp.think = (strcmp(re->str, "none") != 0 && strcmp(re->str, "off") != 0);
    const jval_t *et = j_get(req, "enable_thinking");
    if (et && et->type == J_BOOL) gp.think = et->b;
    const jval_t *so = j_get(req, "stream_options");
    if (so && so->type == J_OBJ) gp.want_usage = j_bool(so, "include_usage", 0);
    gen_params_add_stop(&gp, j_get(req, "stop"));
    gen_params_set_seed(&gp, req);

    const jval_t *msgs = j_get(req, "messages");
    const jval_t *tools = j_get(req, "tools");
    char *prompt = format_chat_prompt(NULL, msgs, tools, gp.think);

    char id[32];
    snprintf(id, sizeof(id), "chatcmpl-%llu", (unsigned long long)(g_req_seq++));
    int64_t created = (int64_t)time(NULL);
    const char *model = st->o->model_name;

    gen_res_t gr;
    if (gp.stream) {
        if (send_stream_headers(fd, "text/event-stream") != 0) {
            free(prompt); gen_params_free(&gp); return;
        }
        oai_stream_ctx_t ctx = { fd, "", created, model, 0 };
        memcpy(ctx.id, id, sizeof(id));
        int rc = run_generate(st, prompt, &gp, oai_chat_emit, &ctx, &gr);
        free(prompt);
        if (rc != 0) {
            sb_t e; sb_init(&e);
            sb_append(&e, "{\"error\":{\"message\":\"context_length_exceeded\"}}");
            send_sse_data(fd, e.data, e.len);
            sb_free(&e);
            send_chunk_end(fd);
            sb_free(&gr.raw_out);
            gen_params_free(&gp);
            return;
        }
        parsed_out_t po;
        parse_full_output(gr.raw_out.data ? gr.raw_out.data : "", gr.raw_out.len, gp.think, &po);
        if (!gr.client_gone && po.n_tcs > 0) {
            sb_t s; sb_init(&s);
            sb_printf(&s, "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":", id, (long long)created);
            sb_json_cstr(&s, model);
            sb_append(&s, ",\"choices\":[{\"index\":0,\"delta\":{");
            if (!ctx.sent_role) sb_append(&s, "\"role\":\"assistant\",");
            sb_append(&s, "\"tool_calls\":[");
            for (size_t i = 0; i < po.n_tcs; i++) {
                if (i) sb_append_char(&s, ',');
                sb_printf(&s, "{\"index\":%zu,\"id\":", i);
                sb_json_cstr(&s, po.tcs[i].id);
                sb_append(&s, ",\"type\":\"function\",\"function\":{\"name\":");
                sb_json_cstr(&s, po.tcs[i].name);
                sb_append(&s, ",\"arguments\":");
                sb_json_cstr(&s, po.tcs[i].args_json);
                sb_append(&s, "}}");
            }
            sb_append(&s, "]},\"finish_reason\":null}]}");
            send_sse_data(fd, s.data, s.len);
            sb_free(&s);
        }
        if (!gr.client_gone) {
            const char *fr = po.n_tcs > 0 ? "tool_calls" : (gr.hit_length ? "length" : "stop");
            sb_t s; sb_init(&s);
            sb_printf(&s, "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":", id, (long long)created);
            sb_json_cstr(&s, model);
            sb_printf(&s, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]}", fr);
            send_sse_data(fd, s.data, s.len);
            if (gp.want_usage) {
                s.len = 0; s.data[0] = '\0';
                sb_printf(&s, "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":", id, (long long)created);
                sb_json_cstr(&s, model);
                sb_printf(&s, ",\"choices\":[],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                          gr.prompt_tok, gr.gen_tok, gr.prompt_tok + gr.gen_tok);
                send_sse_data(fd, s.data, s.len);
            }
            sb_free(&s);
            send_chunk(fd, "data: [DONE]\n\n", 14);
            send_chunk_end(fd);
        }
        parsed_out_free(&po);
        sb_free(&gr.raw_out);
        gen_params_free(&gp);
        return;
    }

    int rc = run_generate(st, prompt, &gp, NULL, NULL, &gr);
    free(prompt);
    if (rc == -3) {
        send_json_error(fd, 400, "Bad Request", "invalid_request_error", "Prompt exceeds model context length");
        sb_free(&gr.raw_out); gen_params_free(&gp); return;
    }
    if (rc != 0) {
        send_json_error(fd, 500, "Internal Server Error", "server_error", "Tokenization failed");
        sb_free(&gr.raw_out); gen_params_free(&gp); return;
    }
    parsed_out_t po;
    parse_full_output(gr.raw_out.data ? gr.raw_out.data : "", gr.raw_out.len, gp.think, &po);
    const char *fr = po.n_tcs > 0 ? "tool_calls" : (gr.hit_length ? "length" : "stop");

    sb_t b; sb_init(&b);
    sb_printf(&b, "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%lld,\"model\":", id, (long long)created);
    sb_json_cstr(&b, model);
    sb_append(&b, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    if (po.text.len > 0 || po.n_tcs == 0) sb_json_str(&b, po.text.data ? po.text.data : "", po.text.len);
    else sb_append(&b, "null");
    if (po.thinking.len > 0) {
        sb_append(&b, ",\"reasoning_content\":");
        sb_json_str(&b, po.thinking.data, po.thinking.len);
    }
    if (po.n_tcs > 0) {
        sb_append(&b, ",\"tool_calls\":[");
        for (size_t i = 0; i < po.n_tcs; i++) {
            if (i) sb_append_char(&b, ',');
            sb_append(&b, "{\"id\":");
            sb_json_cstr(&b, po.tcs[i].id);
            sb_append(&b, ",\"type\":\"function\",\"function\":{\"name\":");
            sb_json_cstr(&b, po.tcs[i].name);
            sb_append(&b, ",\"arguments\":");
            sb_json_cstr(&b, po.tcs[i].args_json);
            sb_append(&b, "}}");
        }
        sb_append_char(&b, ']');
    }
    sb_printf(&b, "},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
              fr, gr.prompt_tok, gr.gen_tok, gr.prompt_tok + gr.gen_tok);
    send_http(fd, 200, "OK", "application/json", b.data, b.len);
    sb_free(&b);
    parsed_out_free(&po);
    sb_free(&gr.raw_out);
    gen_params_free(&gp);
}

typedef struct {
    int fd;
    char id[32];
    int64_t created;
    const char *model;
} oai_cmpl_ctx_t;

static int oai_cmpl_emit(void *vctx, int is_think, const char *piece, size_t len) {
    (void)is_think;
    oai_cmpl_ctx_t *c = (oai_cmpl_ctx_t *)vctx;
    sb_t s; sb_init(&s);
    sb_printf(&s, "{\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%lld,\"model\":", c->id, (long long)c->created);
    sb_json_cstr(&s, c->model);
    sb_append(&s, ",\"choices\":[{\"index\":0,\"text\":");
    sb_json_str(&s, piece, len);
    sb_append(&s, ",\"finish_reason\":null}]}");
    int rc = send_sse_data(c->fd, s.data, s.len);
    sb_free(&s);
    return rc;
}

static void handle_oai_completions(srv_state_t *st, int fd, const jval_t *req) {
    gen_params_t gp;
    memset(&gp, 0, sizeof(gp));
    gp.temp = (float)j_num(req, "temperature", st->o->default_temp);
    gp.top_p = (float)j_num(req, "top_p", st->o->default_top_p);
    gp.top_k = j_int(req, "top_k", st->o->default_top_k);
    gp.rep_pen = st->o->default_rep_pen;
    gp.max_tokens = j_int(req, "max_tokens", st->o->default_max_tokens);
    gp.stream = j_bool(req, "stream", 0);
    gp.raw = 1;
    gen_params_add_stop(&gp, j_get(req, "stop"));
    gen_params_set_seed(&gp, req);
    const char *prompt = j_str(req, "prompt", "");
    char id[32];
    snprintf(id, sizeof(id), "cmpl-%llu", (unsigned long long)(g_req_seq++));
    int64_t created = (int64_t)time(NULL);
    gen_res_t gr;
    if (gp.stream) {
        if (send_stream_headers(fd, "text/event-stream") != 0) { gen_params_free(&gp); return; }
        oai_cmpl_ctx_t ctx = { fd, "", created, st->o->model_name };
        memcpy(ctx.id, id, sizeof(id));
        int rc = run_generate(st, prompt, &gp, oai_cmpl_emit, &ctx, &gr);
        if (rc == 0 && !gr.client_gone) {
            sb_t s; sb_init(&s);
            sb_printf(&s, "{\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%lld,\"model\":", id, (long long)created);
            sb_json_cstr(&s, st->o->model_name);
            sb_printf(&s, ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"%s\"}]}",
                      gr.hit_length ? "length" : "stop");
            send_sse_data(fd, s.data, s.len);
            sb_free(&s);
            send_chunk(fd, "data: [DONE]\n\n", 14);
        }
        send_chunk_end(fd);
        sb_free(&gr.raw_out); gen_params_free(&gp); return;
    }
    int rc = run_generate(st, prompt, &gp, NULL, NULL, &gr);
    if (rc == -3) { send_json_error(fd, 400, "Bad Request", "invalid_request_error", "Prompt exceeds context length"); sb_free(&gr.raw_out); gen_params_free(&gp); return; }
    if (rc != 0) { send_json_error(fd, 500, "Internal Server Error", "server_error", "Generation failed"); sb_free(&gr.raw_out); gen_params_free(&gp); return; }
    sb_t b; sb_init(&b);
    sb_printf(&b, "{\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%lld,\"model\":", id, (long long)created);
    sb_json_cstr(&b, st->o->model_name);
    sb_append(&b, ",\"choices\":[{\"index\":0,\"text\":");
    sb_json_str(&b, gr.raw_out.data ? gr.raw_out.data : "", gr.raw_out.len);
    sb_printf(&b, ",\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
              gr.hit_length ? "length" : "stop", gr.prompt_tok, gr.gen_tok, gr.prompt_tok + gr.gen_tok);
    send_http(fd, 200, "OK", "application/json", b.data, b.len);
    sb_free(&b); sb_free(&gr.raw_out); gen_params_free(&gp);
}

/* ---------- Anthropic Messages API ---------- */

typedef struct {
    int fd;
    int next_idx;
    int cur_type; /* -1 none, 0 thinking, 1 text */
    int cur_idx;
} anth_stream_ctx_t;

static int anth_close_block(anth_stream_ctx_t *c) {
    if (c->cur_type < 0) return 0;
    char buf[64];
    int n = snprintf(buf, sizeof(buf), "{\"type\":\"content_block_stop\",\"index\":%d}", c->cur_idx);
    c->cur_type = -1;
    return send_sse_event(c->fd, "content_block_stop", buf, (size_t)n);
}

static int anth_emit(void *vctx, int is_think, const char *piece, size_t len) {
    anth_stream_ctx_t *c = (anth_stream_ctx_t *)vctx;
    int want = is_think ? 0 : 1;
    if (c->cur_type != want) {
        if (anth_close_block(c) != 0) return -1;
        c->cur_idx = c->next_idx++;
        c->cur_type = want;
        char buf[160];
        int n = snprintf(buf, sizeof(buf),
            want == 0
                ? "{\"type\":\"content_block_start\",\"index\":%d,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}"
                : "{\"type\":\"content_block_start\",\"index\":%d,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}",
            c->cur_idx);
        if (send_sse_event(c->fd, "content_block_start", buf, (size_t)n) != 0) return -1;
    }
    sb_t s; sb_init(&s);
    sb_printf(&s, "{\"type\":\"content_block_delta\",\"index\":%d,\"delta\":{\"type\":\"%s\",\"%s\":",
              c->cur_idx, want == 0 ? "thinking_delta" : "text_delta",
              want == 0 ? "thinking" : "text");
    sb_json_str(&s, piece, len);
    sb_append(&s, "}}");
    int rc = send_sse_event(c->fd, "content_block_delta", s.data, s.len);
    sb_free(&s);
    return rc;
}

static void handle_anthropic_messages(srv_state_t *st, int fd, const jval_t *req) {
    gen_params_t gp;
    memset(&gp, 0, sizeof(gp));
    gp.temp = (float)j_num(req, "temperature", st->o->default_temp);
    gp.top_p = (float)j_num(req, "top_p", st->o->default_top_p);
    gp.top_k = j_int(req, "top_k", st->o->default_top_k);
    gp.rep_pen = st->o->default_rep_pen;
    gp.max_tokens = j_int(req, "max_tokens", st->o->default_max_tokens);
    gp.stream = j_bool(req, "stream", 0);
    gp.think = st->o->think;
    const jval_t *th = j_get(req, "thinking");
    if (th && th->type == J_OBJ) {
        const char *tp = j_str(th, "type", "");
        if (strcmp(tp, "enabled") == 0) gp.think = 1;
        else if (strcmp(tp, "disabled") == 0) gp.think = 0;
    }
    gen_params_add_stop(&gp, j_get(req, "stop_sequences"));

    const char *model = j_str(req, "model", st->o->model_name);
    char *prompt = format_chat_prompt(j_get(req, "system"), j_get(req, "messages"),
                                      j_get(req, "tools"), gp.think);
    char id[32];
    snprintf(id, sizeof(id), "msg_%llu", (unsigned long long)(g_req_seq++));
    gen_res_t gr;

    if (gp.stream) {
        if (send_stream_headers(fd, "text/event-stream") != 0) { free(prompt); gen_params_free(&gp); return; }
        int in_tok = media_encode((tokenizer *)qwen4_tokenizer(st->m), prompt, st->prompt_ids, qwen4_n_ctx(st->m) + 16, 1);
        if (in_tok < 0) in_tok = 0;
        sb_t ms; sb_init(&ms);
        sb_printf(&ms, "{\"type\":\"message_start\",\"message\":{\"id\":\"%s\",\"type\":\"message\",\"role\":\"assistant\",\"model\":", id);
        sb_json_cstr(&ms, model);
        sb_printf(&ms, ",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":%d,\"output_tokens\":0}}}", in_tok);
        send_sse_event(fd, "message_start", ms.data, ms.len);
        sb_free(&ms);

        anth_stream_ctx_t ctx = { fd, 0, -1, 0 };
        int rc = run_generate(st, prompt, &gp, anth_emit, &ctx, &gr);
        free(prompt);
        if (rc != 0) {
            sb_t e; sb_init(&e);
            sb_append(&e, "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"context_length_exceeded\"}}");
            send_sse_event(fd, "error", e.data, e.len);
            sb_free(&e);
            send_chunk_end(fd);
            sb_free(&gr.raw_out);
            gen_params_free(&gp);
            return;
        }
        parsed_out_t po;
        parse_full_output(gr.raw_out.data ? gr.raw_out.data : "", gr.raw_out.len, gp.think, &po);
        if (!gr.client_gone) {
            anth_close_block(&ctx);
            for (size_t i = 0; i < po.n_tcs; i++) {
                int idx = ctx.next_idx++;
                sb_t b; sb_init(&b);
                sb_printf(&b, "{\"type\":\"content_block_start\",\"index\":%d,\"content_block\":{\"type\":\"tool_use\",\"id\":", idx);
                sb_json_cstr(&b, po.tcs[i].id);
                sb_append(&b, ",\"name\":");
                sb_json_cstr(&b, po.tcs[i].name);
                sb_append(&b, ",\"input\":{}}}");
                send_sse_event(fd, "content_block_start", b.data, b.len);
                b.len = 0; b.data[0] = '\0';
                sb_printf(&b, "{\"type\":\"content_block_delta\",\"index\":%d,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":", idx);
                sb_json_cstr(&b, po.tcs[i].args_json);
                sb_append(&b, "}}");
                send_sse_event(fd, "content_block_delta", b.data, b.len);
                b.len = 0; b.data[0] = '\0';
                sb_printf(&b, "{\"type\":\"content_block_stop\",\"index\":%d}", idx);
                send_sse_event(fd, "content_block_stop", b.data, b.len);
                sb_free(&b);
            }
            const char *sr = po.n_tcs > 0 ? "tool_use" : (gr.hit_length ? "max_tokens" : (gr.hit_stop_seq ? "stop_sequence" : "end_turn"));
            sb_t md; sb_init(&md);
            sb_printf(&md, "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"%s\",\"stop_sequence\":", sr);
            if (gr.stop_seq) sb_json_cstr(&md, gr.stop_seq); else sb_append(&md, "null");
            sb_printf(&md, "},\"usage\":{\"output_tokens\":%d}}", gr.gen_tok);
            send_sse_event(fd, "message_delta", md.data, md.len);
            sb_free(&md);
            send_sse_event(fd, "message_stop", "{\"type\":\"message_stop\"}", 23);
            send_chunk_end(fd);
        }
        parsed_out_free(&po);
        sb_free(&gr.raw_out); gen_params_free(&gp); return;
    }

    int rc = run_generate(st, prompt, &gp, NULL, NULL, &gr);
    free(prompt);
    if (rc == -3) { send_json_error(fd, 400, "Bad Request", "invalid_request_error", "Prompt exceeds context length"); sb_free(&gr.raw_out); gen_params_free(&gp); return; }
    if (rc != 0) { send_json_error(fd, 500, "Internal Server Error", "api_error", "Generation failed"); sb_free(&gr.raw_out); gen_params_free(&gp); return; }

    parsed_out_t po;
    parse_full_output(gr.raw_out.data ? gr.raw_out.data : "", gr.raw_out.len, gp.think, &po);
    const char *sr = po.n_tcs > 0 ? "tool_use" : (gr.hit_length ? "max_tokens" : (gr.hit_stop_seq ? "stop_sequence" : "end_turn"));

    sb_t b; sb_init(&b);
    sb_printf(&b, "{\"id\":\"%s\",\"type\":\"message\",\"role\":\"assistant\",\"model\":", id);
    sb_json_cstr(&b, model);
    sb_append(&b, ",\"content\":[");
    int first = 1;
    if (po.thinking.len > 0) {
        sb_append(&b, "{\"type\":\"thinking\",\"thinking\":");
        sb_json_str(&b, po.thinking.data, po.thinking.len);
        sb_append_char(&b, '}');
        first = 0;
    }
    if (po.text.len > 0 || (po.thinking.len == 0 && po.n_tcs == 0)) {
        if (!first) sb_append_char(&b, ',');
        sb_append(&b, "{\"type\":\"text\",\"text\":");
        sb_json_str(&b, po.text.data ? po.text.data : "", po.text.len);
        sb_append_char(&b, '}');
        first = 0;
    }
    for (size_t i = 0; i < po.n_tcs; i++) {
        if (!first) sb_append_char(&b, ',');
        sb_append(&b, "{\"type\":\"tool_use\",\"id\":");
        sb_json_cstr(&b, po.tcs[i].id);
        sb_append(&b, ",\"name\":");
        sb_json_cstr(&b, po.tcs[i].name);
        sb_append(&b, ",\"input\":");
        sb_append(&b, po.tcs[i].args_json);
        sb_append_char(&b, '}');
        first = 0;
    }
    sb_printf(&b, "],\"stop_reason\":\"%s\",\"stop_sequence\":", sr);
    if (gr.stop_seq) sb_json_cstr(&b, gr.stop_seq); else sb_append(&b, "null");
    sb_printf(&b, ",\"usage\":{\"input_tokens\":%d,\"output_tokens\":%d}}", gr.prompt_tok, gr.gen_tok);
    send_http(fd, 200, "OK", "application/json", b.data, b.len);
    sb_free(&b);
    parsed_out_free(&po);
    sb_free(&gr.raw_out);
    gen_params_free(&gp);
}

static void handle_anthropic_count_tokens(srv_state_t *st, int fd, const jval_t *req) {
    int think = st->o->think;
    char *prompt = format_chat_prompt(j_get(req, "system"), j_get(req, "messages"),
                                      j_get(req, "tools"), think);
    int n_ctx = qwen4_n_ctx(st->m);
    int n = media_encode((tokenizer *)qwen4_tokenizer(st->m), prompt, st->prompt_ids, n_ctx + 16, 1);
    free(prompt);
    if (n < 0) n = 0;
    char buf[64];
    int bl = snprintf(buf, sizeof(buf), "{\"input_tokens\":%d}", n);
    send_http(fd, 200, "OK", "application/json", buf, (size_t)bl);
}

/* ---------- Ollama API ---------- */

typedef struct {
    int fd;
    const char *model;
    int is_chat;
} oll_stream_ctx_t;

static int oll_emit(void *vctx, int is_think, const char *piece, size_t len) {
    oll_stream_ctx_t *c = (oll_stream_ctx_t *)vctx;
    char ts[32];
    srv_iso_now(ts, sizeof(ts));
    sb_t s; sb_init(&s);
    sb_append(&s, "{\"model\":");
    sb_json_cstr(&s, c->model);
    sb_printf(&s, ",\"created_at\":\"%s\",", ts);
    if (c->is_chat) {
        sb_append(&s, "\"message\":{\"role\":\"assistant\",\"content\":");
        if (!is_think) sb_json_str(&s, piece, len);
        else sb_append(&s, "\"\"");
        if (is_think) {
            sb_append(&s, ",\"thinking\":");
            sb_json_str(&s, piece, len);
        }
        sb_append(&s, "},\"done\":false}\n");
    } else {
        sb_append(&s, "\"response\":");
        if (!is_think) sb_json_str(&s, piece, len);
        else sb_append(&s, "\"\"");
        if (is_think) {
            sb_append(&s, ",\"thinking\":");
            sb_json_str(&s, piece, len);
        }
        sb_append(&s, ",\"done\":false}\n");
    }
    int rc = send_chunk(c->fd, s.data, s.len);
    sb_free(&s);
    return rc;
}

static void handle_ollama_chat(srv_state_t *st, int fd, const jval_t *req) {
    gen_params_t gp;
    memset(&gp, 0, sizeof(gp));
    const jval_t *opt = j_get(req, "options");
    gp.temp = opt ? (float)j_num(opt, "temperature", st->o->default_temp) : st->o->default_temp;
    gp.top_p = opt ? (float)j_num(opt, "top_p", st->o->default_top_p) : st->o->default_top_p;
    gp.top_k = opt ? j_int(opt, "top_k", st->o->default_top_k) : st->o->default_top_k;
    gp.rep_pen = opt ? (float)j_num(opt, "repeat_penalty", st->o->default_rep_pen) : st->o->default_rep_pen;
    gp.max_tokens = opt ? j_int(opt, "num_predict", st->o->default_max_tokens) : st->o->default_max_tokens;
    gp.stream = j_bool(req, "stream", 1); /* Ollama defaults to streaming NDJSON */
    gp.think = j_bool(req, "think", st->o->think);
    if (opt) gen_params_add_stop(&gp, j_get(opt, "stop"));
    gen_params_set_seed(&gp, opt);

    const char *model = j_str(req, "model", st->o->model_name);
    char *prompt = format_chat_prompt(NULL, j_get(req, "messages"), j_get(req, "tools"), gp.think);
    gen_res_t gr;
    char ts[32];

    if (gp.stream) {
        if (send_stream_headers(fd, "application/x-ndjson") != 0) { free(prompt); gen_params_free(&gp); return; }
        oll_stream_ctx_t ctx = { fd, model, 1 };
        int rc = run_generate(st, prompt, &gp, oll_emit, &ctx, &gr);
        free(prompt);
        if (rc == 0 && !gr.client_gone) {
            parsed_out_t po;
            parse_full_output(gr.raw_out.data ? gr.raw_out.data : "", gr.raw_out.len, gp.think, &po);
            srv_iso_now(ts, sizeof(ts));
            sb_t s; sb_init(&s);
            sb_append(&s, "{\"model\":");
            sb_json_cstr(&s, model);
            sb_printf(&s, ",\"created_at\":\"%s\",\"message\":{\"role\":\"assistant\",\"content\":\"\"", ts);
            if (po.n_tcs > 0) {
                sb_append(&s, ",\"tool_calls\":[");
                for (size_t i = 0; i < po.n_tcs; i++) {
                    if (i) sb_append_char(&s, ',');
                    sb_append(&s, "{\"function\":{\"name\":");
                    sb_json_cstr(&s, po.tcs[i].name);
                    sb_append(&s, ",\"arguments\":");
                    sb_append(&s, po.tcs[i].args_json);
                    sb_append(&s, "}}");
                }
                sb_append_char(&s, ']');
            }
            int64_t pe_ns = (int64_t)(gr.prefill_s * 1e9);
            int64_t ev_ns = (int64_t)(gr.decode_s * 1e9);
            sb_printf(&s, "},\"done\":true,\"done_reason\":\"%s\",\"total_duration\":%lld,\"prompt_eval_count\":%d,\"prompt_eval_duration\":%lld,\"eval_count\":%d,\"eval_duration\":%lld}\n",
                      gr.hit_length ? "length" : "stop", (long long)(pe_ns + ev_ns),
                      gr.prompt_tok, (long long)pe_ns, gr.gen_tok, (long long)ev_ns);
            send_chunk(fd, s.data, s.len);
            sb_free(&s);
            parsed_out_free(&po);
        }
        send_chunk_end(fd);
        sb_free(&gr.raw_out); gen_params_free(&gp); return;
    }

    int rc = run_generate(st, prompt, &gp, NULL, NULL, &gr);
    free(prompt);
    if (rc == -3) { send_json_error(fd, 400, "Bad Request", "invalid_request_error", "Prompt exceeds context length"); sb_free(&gr.raw_out); gen_params_free(&gp); return; }
    if (rc != 0) { send_json_error(fd, 500, "Internal Server Error", "server_error", "Generation failed"); sb_free(&gr.raw_out); gen_params_free(&gp); return; }

    parsed_out_t po;
    parse_full_output(gr.raw_out.data ? gr.raw_out.data : "", gr.raw_out.len, gp.think, &po);
    srv_iso_now(ts, sizeof(ts));
    sb_t s; sb_init(&s);
    sb_append(&s, "{\"model\":");
    sb_json_cstr(&s, model);
    sb_printf(&s, ",\"created_at\":\"%s\",\"message\":{\"role\":\"assistant\",\"content\":", ts);
    sb_json_str(&s, po.text.data ? po.text.data : "", po.text.len);
    if (po.thinking.len > 0) {
        sb_append(&s, ",\"thinking\":");
        sb_json_str(&s, po.thinking.data, po.thinking.len);
    }
    if (po.n_tcs > 0) {
        sb_append(&s, ",\"tool_calls\":[");
        for (size_t i = 0; i < po.n_tcs; i++) {
            if (i) sb_append_char(&s, ',');
            sb_append(&s, "{\"function\":{\"name\":");
            sb_json_cstr(&s, po.tcs[i].name);
            sb_append(&s, ",\"arguments\":");
            sb_append(&s, po.tcs[i].args_json);
            sb_append(&s, "}}");
        }
        sb_append_char(&s, ']');
    }
    int64_t pe_ns = (int64_t)(gr.prefill_s * 1e9);
    int64_t ev_ns = (int64_t)(gr.decode_s * 1e9);
    sb_printf(&s, "},\"done\":true,\"done_reason\":\"%s\",\"total_duration\":%lld,\"prompt_eval_count\":%d,\"prompt_eval_duration\":%lld,\"eval_count\":%d,\"eval_duration\":%lld}\n",
              gr.hit_length ? "length" : "stop", (long long)(pe_ns + ev_ns),
              gr.prompt_tok, (long long)pe_ns, gr.gen_tok, (long long)ev_ns);
    send_http(fd, 200, "OK", "application/json", s.data, s.len);
    sb_free(&s);
    parsed_out_free(&po);
    sb_free(&gr.raw_out);
    gen_params_free(&gp);
}

static void handle_ollama_generate(srv_state_t *st, int fd, const jval_t *req) {
    gen_params_t gp;
    memset(&gp, 0, sizeof(gp));
    const jval_t *opt = j_get(req, "options");
    gp.temp = opt ? (float)j_num(opt, "temperature", st->o->default_temp) : st->o->default_temp;
    gp.top_p = opt ? (float)j_num(opt, "top_p", st->o->default_top_p) : st->o->default_top_p;
    gp.top_k = opt ? j_int(opt, "top_k", st->o->default_top_k) : st->o->default_top_k;
    gp.rep_pen = opt ? (float)j_num(opt, "repeat_penalty", st->o->default_rep_pen) : st->o->default_rep_pen;
    gp.max_tokens = opt ? j_int(opt, "num_predict", st->o->default_max_tokens) : st->o->default_max_tokens;
    gp.stream = j_bool(req, "stream", 1);
    gp.raw = j_bool(req, "raw", 0);
    gp.think = j_bool(req, "think", st->o->think);
    if (opt) gen_params_add_stop(&gp, j_get(opt, "stop"));
    gen_params_set_seed(&gp, opt);

    const char *model = j_str(req, "model", st->o->model_name);
    const char *pstr = j_str(req, "prompt", "");
    const char *sys = j_str(req, "system", NULL);
    char *prompt = NULL;
    if (gp.raw) {
        prompt = strdup(pstr);
    } else {
        sb_t s; sb_init(&s);
        sb_printf(&s, "<|im_start|>system\nReasoning effort is set to %s.<|im_end|>\n", gp.think ? "high" : "off");
        if (sys && *sys) sb_printf(&s, "<|im_start|>system\n%s<|im_end|>\n", sys);
        sb_printf(&s, "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>%s", pstr, gp.think ? "" : "</think>");
        prompt = s.data;
    }

    gen_res_t gr;
    char ts[32];
    if (gp.stream) {
        if (send_stream_headers(fd, "application/x-ndjson") != 0) { free(prompt); gen_params_free(&gp); return; }
        oll_stream_ctx_t ctx = { fd, model, 0 };
        int rc = run_generate(st, prompt, &gp, oll_emit, &ctx, &gr);
        free(prompt);
        if (rc == 0 && !gr.client_gone) {
            srv_iso_now(ts, sizeof(ts));
            int64_t pe_ns = (int64_t)(gr.prefill_s * 1e9);
            int64_t ev_ns = (int64_t)(gr.decode_s * 1e9);
            sb_t s; sb_init(&s);
            sb_append(&s, "{\"model\":");
            sb_json_cstr(&s, model);
            sb_printf(&s, ",\"created_at\":\"%s\",\"response\":\"\",\"done\":true,\"done_reason\":\"%s\",\"total_duration\":%lld,\"prompt_eval_count\":%d,\"prompt_eval_duration\":%lld,\"eval_count\":%d,\"eval_duration\":%lld}\n",
                      ts, gr.hit_length ? "length" : "stop", (long long)(pe_ns + ev_ns),
                      gr.prompt_tok, (long long)pe_ns, gr.gen_tok, (long long)ev_ns);
            send_chunk(fd, s.data, s.len);
            sb_free(&s);
        }
        send_chunk_end(fd);
        sb_free(&gr.raw_out); gen_params_free(&gp); return;
    }

    int rc = run_generate(st, prompt, &gp, NULL, NULL, &gr);
    free(prompt);
    if (rc == -3) { send_json_error(fd, 400, "Bad Request", "invalid_request_error", "Prompt exceeds context length"); sb_free(&gr.raw_out); gen_params_free(&gp); return; }
    if (rc != 0) { send_json_error(fd, 500, "Internal Server Error", "server_error", "Generation failed"); sb_free(&gr.raw_out); gen_params_free(&gp); return; }
    parsed_out_t po;
    parse_full_output(gr.raw_out.data ? gr.raw_out.data : "", gr.raw_out.len, (!gp.raw && gp.think), &po);
    srv_iso_now(ts, sizeof(ts));
    int64_t pe_ns = (int64_t)(gr.prefill_s * 1e9);
    int64_t ev_ns = (int64_t)(gr.decode_s * 1e9);
    sb_t s; sb_init(&s);
    sb_append(&s, "{\"model\":");
    sb_json_cstr(&s, model);
    sb_printf(&s, ",\"created_at\":\"%s\",\"response\":", ts);
    sb_json_str(&s, po.text.data ? po.text.data : "", po.text.len);
    if (po.thinking.len > 0) {
        sb_append(&s, ",\"thinking\":");
        sb_json_str(&s, po.thinking.data, po.thinking.len);
    }
    sb_printf(&s, ",\"done\":true,\"done_reason\":\"%s\",\"total_duration\":%lld,\"prompt_eval_count\":%d,\"prompt_eval_duration\":%lld,\"eval_count\":%d,\"eval_duration\":%lld}\n",
              gr.hit_length ? "length" : "stop", (long long)(pe_ns + ev_ns),
              gr.prompt_tok, (long long)pe_ns, gr.gen_tok, (long long)ev_ns);
    send_http(fd, 200, "OK", "application/json", s.data, s.len);
    sb_free(&s); parsed_out_free(&po); sb_free(&gr.raw_out); gen_params_free(&gp);
}

/* ---------- metadata / health handlers ---------- */

static void handle_health(srv_state_t *st, int fd) {
    sb_t b; sb_init(&b);
    sb_append(&b, "{\"status\":\"ok\",\"model\":");
    sb_json_cstr(&b, st->o->model_name);
    sb_printf(&b, ",\"ctx\":%d,\"kv_type\":\"%s\",\"kv_mb\":%.1f,\"cached_tokens\":%d}",
              qwen4_n_ctx(st->m), qwen4_kv_type_name(st->m),
              (double)qwen4_kv_bytes(st->m) / 1048576.0, st->cached_n);
    send_http(fd, 200, "OK", "application/json", b.data, b.len);
    sb_free(&b);
}

static void handle_v1_models(srv_state_t *st, int fd) {
    sb_t b; sb_init(&b);
    sb_append(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
    sb_json_cstr(&b, st->o->model_name);
    sb_printf(&b, ",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"fold8\",\"context_length\":%d}]}",
              (long long)time(NULL), qwen4_n_ctx(st->m));
    send_http(fd, 200, "OK", "application/json", b.data, b.len);
    sb_free(&b);
}

static void handle_api_tags(srv_state_t *st, int fd) {
    char ts[32];
    srv_iso_now(ts, sizeof(ts));
    sb_t b; sb_init(&b);
    sb_append(&b, "{\"models\":[{\"name\":");
    sb_json_cstr(&b, st->o->model_name);
    sb_append(&b, ",\"model\":");
    sb_json_cstr(&b, st->o->model_name);
    sb_printf(&b, ",\"modified_at\":\"%s\",\"size\":%lld,\"digest\":\"fold8-qwen4\",\"details\":{\"format\":\"gguf\",\"family\":\"qwen4exp\",\"parameter_size\":\"35B-A3B\",\"quantization_level\":\"UD-IQ1_S\"}}]}", ts, (long long)st->o->model_bytes);
    send_http(fd, 200, "OK", "application/json", b.data, b.len);
    sb_free(&b);
}

static void handle_api_show(srv_state_t *st, int fd) {
    sb_t b; sb_init(&b);
    sb_printf(&b,
        "{\"license\":\"Apache-2.0\",\"parameters\":\"num_ctx %d\",\"template\":\"qwen4-native\","
        "\"capabilities\":[\"completion\",\"tools\",\"thinking\"],"
        "\"details\":{\"format\":\"gguf\",\"family\":\"qwen4exp\",\"parameter_size\":\"35B-A3B\",\"quantization_level\":\"UD-IQ1_S\"},"
        "\"model_info\":{\"general.architecture\":\"qwen4exp\",\"qwen4exp.context_length\":%d,\"fold8.kv_type\":\"%s\"}}",
        qwen4_n_ctx(st->m), qwen4_n_ctx(st->m), qwen4_kv_type_name(st->m));
    send_http(fd, 200, "OK", "application/json", b.data, b.len);
    sb_free(&b);
}

/* ---------- main server loop ---------- */

/* OpenAI speech to text: a multipart form with "file" and optional "language", "response_format" */
static const char *form_part(const http_req_t *r, const char *name, size_t *n) {
    if (r->body_len < 4 || memcmp(r->body, "--", 2)) return NULL;
    const char *b = r->body, *end = b + r->body_len, *e = memchr(b, '\r', r->body_len); if (!e) return NULL;
    const size_t bl = (size_t)(e - b); char key[64]; snprintf(key, sizeof key, " name=\"%s\"", name);
    for (const char *p = b; p && p + bl + 4 < end;) {
        const char *hd = p + bl, *q = memmem(hd, (size_t)(end - hd), "\r\n\r\n", 4); if (!q) return NULL;
        const char *d = q + 4, *nx = memmem(d, (size_t)(end - d), b, bl); if (!nx) return NULL;
        if (memmem(hd, (size_t)(q - hd), key, strlen(key))) { *n = nx - d >= 2 ? (size_t)(nx - d) - 2 : 0; return d; }
        p = nx;
    }
    return NULL;
}
static void handle_transcription(int fd, const http_req_t *r) {
    size_t n = 0, ln = 0, fn = 0; const char *f = form_part(r, "file", &n), *l = form_part(r, "language", &ln), *rf = form_part(r, "response_format", &fn); char lang[8] = "";
    if (!f || !n) { send_json_error(fd, 400, "Bad Request", "invalid_request_error", "Send a multipart form with a file"); return; }
    if (l && ln < sizeof lang) memcpy(lang, l, ln);
    char *t = media_transcript("recording", (const unsigned char *)f, n, lang[0] ? lang : NULL, 0);
    if (!t) { send_json_error(fd, 500, "Internal Server Error", "server_error", "Transcription failed: no speech model or unreadable sound"); return; }
    if (rf && fn == 4 && !memcmp(rf, "text", 4)) send_http(fd, 200, "OK", "text/plain; charset=utf-8", t, strlen(t));
    else { sb_t s; sb_init(&s); sb_append(&s, "{\"text\":"); sb_json_cstr(&s, t); sb_append(&s, "}"); send_http(fd, 200, "OK", "application/json", s.data, s.len); sb_free(&s); }
    free(t);
}

int fold8_serve(qwen4_model *m, const server_opts *o) {
    const char *host = (o->host && *o->host) ? o->host : "127.0.0.1";
    int port = o->port > 0 ? o->port : 8080;

    signal(SIGPIPE, SIG_IGN);
    {
        struct sigaction sa;
        memset(&sa, 0, sizeof(sa));
        sa.sa_handler = srv_sig_handler;
        sa.sa_flags = 0; /* no SA_RESTART so accept() exits on SIGINT/SIGTERM */
        sigemptyset(&sa.sa_mask);
        sigaction(SIGINT, &sa, NULL);
        sigaction(SIGTERM, &sa, NULL);
    }

    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { perror("socket"); return 1; }
    int yes = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        fprintf(stderr, "server: invalid host '%s'\n", host);
        close(lfd);
        return 1;
    }
    if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("bind");
        close(lfd);
        return 1;
    }
    if (listen(lfd, 16) != 0) {
        perror("listen");
        close(lfd);
        return 1;
    }

    int n_ctx = qwen4_n_ctx(m);
    srv_state_t st;
    memset(&st, 0, sizeof(st));
    st.m = m;
    st.o = o;
    st.cap = n_ctx + 32;
    st.cached_ids = (int *)calloc((size_t)st.cap, sizeof(int));
    st.prompt_ids = (int *)calloc((size_t)st.cap, sizeof(int));
    st.ck_ids = (int *)calloc((size_t)st.cap, sizeof(int));
    st.r0 = (float *)malloc((size_t)qwen4_n_vocab(m) * sizeof(float));
    if (!st.cached_ids || !st.prompt_ids || !st.ck_ids || !st.r0) {
        free(st.cached_ids); free(st.prompt_ids); free(st.ck_ids); free(st.r0);
        close(lfd);
        return 1;
    }

    fprintf(stderr,
        "fold8 server listening on http://%s:%d\n"
        "  model=%s ctx=%d kv=%s (%.1f MiB)\n"
        "  OpenAI:    GET /v1/models | POST /v1/chat/completions | POST /v1/completions | POST /v1/audio/transcriptions\n"
        "  Anthropic: POST /v1/messages | POST /v1/messages/count_tokens\n"
        "  Ollama:    GET /api/version | GET /api/tags | GET /api/ps | POST /api/show | POST /api/chat | POST /api/generate\n",
        host, port, o->model_name, n_ctx, qwen4_kv_type_name(m),
        (double)qwen4_kv_bytes(m) / 1048576.0);

    while (!g_stop) {
        struct sockaddr_in cli;
        socklen_t clen = sizeof(cli);
        int cfd = accept(lfd, (struct sockaddr *)&cli, &clen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            perror("accept");
            break;
        }
        {
            struct timeval tv = { 15, 0 };
            setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        }
        http_req_t req;
        if (read_http_req(cfd, &req) != 0) {
            close(cfd);
            continue;
        }

        const int allowed = !req.origin[0] || origin_is_local(req.origin);
        snprintf(g_cors_origin, sizeof(g_cors_origin), "%s", allowed ? req.origin : "");

        if (!allowed) {
            /* Leaving out the CORS headers would only hide the answer: a page can
             * still send a text/plain POST that runs the model. */
            send_json_error(cfd, 403, "Forbidden", "forbidden", "Only pages from this device (localhost) may use this server");
        } else if (strcmp(req.method, "OPTIONS") == 0) {
            send_http(cfd, 204, "No Content", "text/plain", "", 0);
        } else if (strcmp(req.method, "GET") == 0 && strcmp(req.path, "/") == 0) {
            send_http(cfd, 200, "OK", "text/plain", "Ollama is running", 17);
        } else if (strcmp(req.method, "GET") == 0 && strcmp(req.path, "/health") == 0) {
            handle_health(&st, cfd);
        } else if (strcmp(req.method, "GET") == 0 && strcmp(req.path, "/v1/models") == 0) {
            handle_v1_models(&st, cfd);
        } else if (strcmp(req.method, "GET") == 0 && strcmp(req.path, "/api/version") == 0) {
            send_http(cfd, 200, "OK", "application/json", "{\"version\":\"0.6.0\"}", 19);
        } else if (strcmp(req.method, "GET") == 0 && strcmp(req.path, "/api/tags") == 0) {
            handle_api_tags(&st, cfd);
        } else if (strcmp(req.method, "GET") == 0 && strcmp(req.path, "/api/ps") == 0) {
            sb_t pb; sb_init(&pb);
            sb_append(&pb, "{\"models\":[{\"name\":");
            sb_json_cstr(&pb, o->model_name);
            sb_append(&pb, ",\"model\":");
            sb_json_cstr(&pb, o->model_name);
            sb_printf(&pb, ",\"size\":%lld,\"context_length\":%d,\"size_vram\":0}]}", (long long)o->model_bytes, n_ctx);
            send_http(cfd, 200, "OK", "application/json", pb.data, pb.len);
            sb_free(&pb);
        } else if (strcmp(req.method, "POST") == 0 && strcmp(req.path, "/api/show") == 0) {
            handle_api_show(&st, cfd);
        } else if (strcmp(req.method, "POST") == 0 && strcmp(req.path, "/v1/audio/transcriptions") == 0) {
            handle_transcription(cfd, &req);
        } else if (strcmp(req.method, "POST") == 0) {
            jval_t *json = j_parse(req.body, req.body_len);
            if (!json || json->type != J_OBJ) {
                send_json_error(cfd, 400, "Bad Request", "invalid_request_error", "Invalid JSON body");
            } else if (strcmp(req.path, "/v1/chat/completions") == 0) {
                handle_oai_chat(&st, cfd, json);
            } else if (strcmp(req.path, "/v1/completions") == 0) {
                handle_oai_completions(&st, cfd, json);
            } else if (strcmp(req.path, "/v1/messages") == 0) {
                handle_anthropic_messages(&st, cfd, json);
            } else if (strcmp(req.path, "/v1/messages/count_tokens") == 0) {
                handle_anthropic_count_tokens(&st, cfd, json);
            } else if (strcmp(req.path, "/api/chat") == 0) {
                handle_ollama_chat(&st, cfd, json);
            } else if (strcmp(req.path, "/api/generate") == 0) {
                handle_ollama_generate(&st, cfd, json);
            } else {
                send_json_error(cfd, 404, "Not Found", "not_found_error", "Unknown endpoint");
            }
            j_free(json);
        } else {
            send_json_error(cfd, 404, "Not Found", "not_found_error", "Not found");
        }

        free(req.body);
        close(cfd);
    }

    free(st.cached_ids);
    free(st.prompt_ids);
    free(st.ck_ids);
    qwen4_ckpt_free(st.ck);
    free(st.r0);
    close(lfd);
    return 0;
}
