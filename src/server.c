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
#include "chat.h"
#include "jrule.h"
#include "media.h"
#include "session.h"

#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <math.h>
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

/* Check whether a bare host[:port] (as in Origin or Host header) refers to
 * this device's loopback interface. */
static int host_is_local(const char *o) {
    if (!o || !*o) return 0;
    size_t n = *o == '[' ? strcspn(o, "]") + 1 : strcspn(o, ":");
    char host[256];
    if (n == 0 || n >= sizeof(host) || n > strlen(o)) return 0;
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

/* Browser access is limited to pages served from this device. Programs outside a
 * browser send no Origin header and are not affected. */
static int origin_is_local(const char *o) {
    if (!strncasecmp(o, "http://", 7)) o += 7;
    else if (!strncasecmp(o, "https://", 8)) o += 8;
    else return 0; /* also "null", which any site can produce with a sandboxed frame */
    return host_is_local(o);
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

/* Headers may already have been sent when generation fails.  Tell streaming
 * clients about the failure instead of ending the response as a clean EOF. */
static void send_stream_generation_error(int fd, int rc, int sse) {
    const char *msg = rc == -3 ? "context_length_exceeded" : "generation_failed";
    sb_t e;
    sb_init(&e);
    if (sse) {
        sb_append(&e, "{\"error\":{\"message\":");
        sb_json_cstr(&e, msg);
        sb_append(&e, "}}");
        send_sse_data(fd, e.data, e.len);
    } else {
        sb_append(&e, "{\"error\":");
        sb_json_cstr(&e, msg);
        sb_append(&e, "}\n");
        send_chunk(fd, e.data, e.len);
    }
    sb_free(&e);
}

typedef struct {
    char method[16];
    char path[512];
    char origin[320]; /* Origin header, "" if absent */
    char host[320];   /* Host header, "" if absent */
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

/* Framing headers are security-sensitive: looking only at the first occurrence
 * lets a second Content-Length or Transfer-Encoding change the interpretation
 * of the request.  Validate every occurrence before using either value. */
static int srv_framing_headers(const char *hdrs, size_t hlen,
                               const char **te, const char **cl) {
    const char *p = hdrs, *end = hdrs + hlen;
    int n_te = 0, n_cl = 0;
    *te = *cl = NULL;
    while (p < end) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
        const char *lend = nl ? nl : end;
        const char *colon = (const char *)memchr(p, ':', (size_t)(lend - p));
        if (colon) {
            const size_t n = (size_t)(colon - p);
            if (n == sizeof("Content-Length") - 1 &&
                !strncasecmp(p, "Content-Length", n)) {
                n_cl++;
                *cl = colon + 1;
            } else if (n == sizeof("Transfer-Encoding") - 1 &&
                       !strncasecmp(p, "Transfer-Encoding", n)) {
                n_te++;
                *te = colon + 1;
            }
        }
        p = nl ? nl + 1 : end;
    }
    /* Reject duplicates even when their values happen to agree.  Multiple
     * transfer codings are unsupported as well as TE+CL ambiguity. */
    return n_te <= 1 && n_cl <= 1 && !(n_te && n_cl) ? 0 : -1;
}

static const char *srv_header_end(const char *p, const char *end) {
    while (p < end && *p != '\r' && *p != '\n') p++;
    return p;
}

static int srv_header_is(const char *p, const char *end, const char *want) {
    while (p < end && (*p == ' ' || *p == '\t')) p++;
    while (end > p && (end[-1] == ' ' || end[-1] == '\t')) end--;
    const size_t n = strlen(want);
    return (size_t)(end - p) == n && !strncasecmp(p, want, n);
}

static int srv_parse_decimal(const char *p, const char *end, size_t *out) {
    while (p < end && (*p == ' ' || *p == '\t')) p++;
    if (p == end || !isdigit((unsigned char)*p)) return -1;
    size_t v = 0;
    do {
        const unsigned d = (unsigned)(*p - '0');
        if (v > (SIZE_MAX - d) / 10) return -1;
        v = v * 10 + d;
        p++;
    } while (p < end && isdigit((unsigned char)*p));
    while (p < end && (*p == ' ' || *p == '\t')) p++;
    if (p != end) return -1;
    *out = v;
    return 0;
}

static int srv_parse_chunk_size(const char *p, const char *end, size_t *out) {
    size_t v = 0;
    int digits = 0;
    while (p < end) {
        const unsigned char c = (unsigned char)*p;
        const int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
        if (d < 0) break;
        if (v > (SIZE_MAX - (size_t)d) / 16) return -1;
        v = v * 16 + (size_t)d;
        digits = 1;
        p++;
    }
    if (!digits) return -1;
    if (p < end && *p == ';') {                 /* chunk extensions are not needed here */
        for (p++; p < end; p++) if (!*p) return -1;
    }
    while (p < end && (*p == ' ' || *p == '\t')) p++;
    if (p != end) return -1;
    *out = v;
    return 0;
}

static const char *srv_find_crlf(const char *p, size_t n) {
    for (size_t i = 0; i + 1 < n; i++) if (p[i] == '\r' && p[i + 1] == '\n') return p + i;
    return NULL;
}

#define SRV_REQ_DEADLINE_S 30.0
#define SRV_MAX_CHUNK_LINE 1024u      /* chunk size and extensions */

static ssize_t srv_recv_until(int fd, void *buf, size_t n, double deadline) {
    for (;;) {
        double rem = deadline - srv_now_sec();
        if (rem <= 0.0) return -1;
        struct pollfd pf = { fd, POLLIN, 0 };
        int ms = (int)(rem * 1000.0);
        if (ms < 1) ms = 1;
        int pr = poll(&pf, 1, ms);
        if (pr < 0) { if (errno == EINTR) continue; return -1; }
        if (pr == 0) return -1;
        ssize_t r = recv(fd, buf, n, 0);
        if (r < 0) { if (errno == EINTR) continue; return -1; }
        return r;
    }
}

static int srv_recv_raw(int fd, sb_t *raw, double deadline) {
    char tmp[4096];
    const ssize_t r = srv_recv_until(fd, tmp, sizeof(tmp), deadline);
    if (r <= 0) return -1;
    const size_t cap = SRV_MAX_BODY + 65536u;
    if (raw->len > cap || (size_t)r > cap - raw->len) return -1;
    sb_append_mem(raw, tmp, (size_t)r);
    return 0;
}

/* Receive until the line at pos is complete; NULL after max bytes without CRLF. Only new bytes are
 * searched: a client that sends one byte at a time must not make us scan everything again each time. */
static const char *srv_recv_line(int fd, sb_t *raw, size_t pos, size_t max, double deadline) {
    size_t from = pos;
    for (;;) {
        if (pos > raw->len) return NULL;
        const char *crlf = raw->len > from ? srv_find_crlf(raw->data + from, raw->len - from) : NULL;
        if (crlf) return (size_t)(crlf - raw->data) - pos > max ? NULL : crlf;
        if (raw->len - pos > max) return NULL;
        if (raw->len > pos) from = raw->len - 1;      /* the last byte can be the CR */
        if (srv_recv_raw(fd, raw, deadline)) return NULL;
    }
}

/* Consume the optional trailer section after the zero-sized chunk.  The last
 * chunk line is followed by zero or more trailer fields and an empty line;
 * requiring an immediately empty line rejects valid HTTP/1.1 requests. */
static int srv_consume_trailers(int fd, sb_t *raw, size_t *pos, double deadline) {
    size_t used = 0;
    for (;;) {
        const char *crlf = srv_recv_line(fd, raw, *pos, SRV_MAX_HDR - 2, deadline);
        if (!crlf) return -1;
        const size_t line = (size_t)(crlf - (raw->data + *pos));
        if (line > SRV_MAX_HDR - 2 || used > SRV_MAX_HDR - 2 - line) return -1;
        used += line + 2;
        *pos += line + 2;
        if (!line) return 0;
    }
}

static int read_http_req(int fd, http_req_t *req) {
    memset(req, 0, sizeof(*req));
    const double deadline = srv_now_sec() + SRV_REQ_DEADLINE_S;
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
        ssize_t r = srv_recv_until(fd, buf + len, 4096, deadline);
        if (r <= 0) { free(buf); return -1; }
        const size_t from = len > 3 ? len - 3 : 0;    /* the new bytes, and an end split across two reads */
        len += (size_t)r;
        buf[len] = '\0';
        hend = (char *)memmem(buf + from, len - from, "\r\n\r\n", 4);
    }
    size_t hlen = (size_t)(hend - buf);
    if (memchr(buf, '\0', hlen)) { free(buf); return -1; }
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

    const char *ho = find_header_ci(buf, hlen, "Host");
    if (ho) {
        size_t n = 0, max = (size_t)(buf + hlen - ho);
        while (n < max && ho[n] != '\r' && ho[n] != '\n') n++;
        while (n > 0 && (ho[n - 1] == ' ' || ho[n - 1] == '\t')) n--;
        if (n == 0 || n >= sizeof(req->host)) snprintf(req->host, sizeof(req->host), "invalid");
        else memcpy(req->host, ho, n);
    }

    const char *te = NULL, *cl = NULL;
    if (srv_framing_headers(buf, hlen, &te, &cl)) { free(buf); return -1; }
    const char *hdr_end = buf + hlen;
    char *body_start = hend + 4;
    size_t have = len - (size_t)(body_start - buf);

    if (te && !srv_header_is(te, srv_header_end(te, hdr_end), "chunked")) { free(buf); return -1; }
    if (te) {
        /* Read raw chunked stream into raw buffer until "0\r\n\r\n". */
        sb_t raw;
        sb_init(&raw);
        sb_append_mem(&raw, body_start, have);
        free(buf);
        sb_t out;
        sb_init(&out);
        size_t pos = 0;
        for (;;) {
            const char *crlf = srv_recv_line(fd, &raw, pos, SRV_MAX_CHUNK_LINE, deadline);
            if (!crlf) goto chunk_fail;
            size_t csz;
            if (srv_parse_chunk_size(raw.data + pos, crlf, &csz) || csz > SRV_MAX_BODY) goto chunk_fail;
            pos = (size_t)(crlf - raw.data) + 2;
            if (csz == 0) {
                if (srv_consume_trailers(fd, &raw, &pos, deadline)) goto chunk_fail;
                break;
            }
            if (out.len > SRV_MAX_BODY || csz > SRV_MAX_BODY - out.len) goto chunk_fail;
            const size_t need = csz + 2;       /* csz is bounded by SRV_MAX_BODY */
            if (pos > raw.len) goto chunk_fail;
            while (raw.len - pos < need) if (srv_recv_raw(fd, &raw, deadline)) goto chunk_fail;
            if (raw.data[pos + csz] != '\r' || raw.data[pos + csz + 1] != '\n') goto chunk_fail;
            sb_append_mem(&out, raw.data + pos, csz);
            pos += need;
        }
        sb_free(&raw);
        req->body = out.data ? out.data : (char *)calloc(1, 1);
        if (!req->body) { sb_free(&out); return -1; }
        req->body_len = out.len;
        return 0;
chunk_fail:
        sb_free(&raw);
        sb_free(&out);
        return -1;
    }

    size_t need = 0;
    if (cl && (srv_parse_decimal(cl, srv_header_end(cl, hdr_end), &need) || need > SRV_MAX_BODY)) { free(buf); return -1; }
    char *body = (char *)malloc(need + 1);
    if (!body) { free(buf); return -1; }
    size_t copy = have < need ? have : need;
    if (copy > 0) memcpy(body, body_start, copy);
    free(buf);
    size_t got = copy;
    while (got < need) {
        ssize_t r = srv_recv_until(fd, body + got, need - got, deadline);
        if (r <= 0) { free(body); return -1; }
        got += (size_t)r;
    }
    body[need] = '\0';
    req->body = body;
    req->body_len = need;
    return 0;
}

static uint64_t g_req_seq = 1;

/* ---------- prefix-caching inference core ---------- */

typedef struct {
    engine *e;
    const server_opts *o;
    session s;               /* the conversation the model has evaluated */
    int *prompt_ids;
} srv_state_t;

static int srv_encode(srv_state_t *st, const char *prompt) {
    return media_encode((tokenizer *)st->e->fmt.tok, prompt, st->prompt_ids, st->e->n_ctx + 16, 1);
}

static long srv_avail_mb(void) {
    long kb = -1; char l[128]; FILE *f = fopen("/proc/meminfo", "r"); if (!f) return -1;
    while (fgets(l, sizeof l, f)) if (sscanf(l, "MemAvailable: %ld", &kb) == 1) break;
    fclose(f); return kb < 0 ? -1 : kb / 1024;
}

/* Under memory pressure, drop spare checkpoints and shrink the expert cache before lmkd kills Termux. */
static void srv_mem_guard(srv_state_t *st) {
    static long thr = -2;
    if (thr == -2) { const char *v = getenv("FOLD8_MEM_GUARD_MB"); thr = v && *v ? atol(v) : 1300; }
    if (thr <= 0) return;
    long mb = srv_avail_mb();
    if (mb < 0 || mb >= thr) return;
    size_t freed = session_trim(&st->s, 1);
    if (st->e->trim) {
        long lack = thr - mb + 256;
        if (lack < 256) lack = 256;
        freed += st->e->trim(st->e, (size_t)lack << 20);
    }
    mb = srv_avail_mb();
    if (mb >= 0 && mb < thr) freed += session_trim(&st->s, 0);
    if (freed) fprintf(stderr, "srv: low memory guard released %.0f MB (avail %ld MB)\n",
                       (double)freed / 1048576.0, srv_avail_mb());
}

/* Find longest trailing prefix of `buf` that matches a prefix of `tag` */
static size_t partial_tag_len(const char *buf, size_t blen, const char *tag, size_t tlen) {
    if (!tlen) return 0;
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
    size_t stop_len[SRV_MAX_STOPS];
    int n_stops;
    int stream;
    int raw; /* /v1/completions or /api/generate raw prompt */
    uint64_t seed; /* 0 = none given */
    int want_usage;
    jrule *rule;   /* the reply is JSON of this form */
    sb_t note;     /* and this tells the model so */
} gen_params_t;

/* Prompt templates and tokenizers use C strings.  Reject embedded NULs instead
 * of silently truncating a request at the first one. */
static int srv_json_has_nul_except(const jval_t *v, const jval_t *const *allow, size_t na) {
    if (!v) return 0;
    for (size_t i = 0; i < na; i++) if (allow[i] && v == allow[i]) return 0;
    if (v->type == J_STR)
        return !v->str || (v->slen && memchr(v->str, '\0', v->slen) != NULL);
    if (v->type == J_ARR) {
        for (size_t i = 0; i < v->count; i++)
            if (srv_json_has_nul_except(v->items[i], allow, na)) return 1;
    } else if (v->type == J_OBJ) {
        for (size_t i = 0; i < v->count; i++) {
            if (!v->keys[i]) return 1;
            if (srv_json_has_nul_except(v->items[i], allow, na)) return 1;
        }
    }
    return 0;
}

/* Stop sequences are matched with explicit lengths, so they may contain NUL.
 * Every other string can reach prompt/template/tokenizer C-string APIs and is
 * rejected at the request boundary.  Only the actual top-level stop fields and
 * Ollama's options.stop are exempt; a schema property named "stop" is not. */
static int srv_json_request_has_nul(const jval_t *v) {
    const jval_t *options = j_get(v, "options");
    const jval_t *allow[] = {
        j_get(v, "stop"), j_get(v, "stop_sequences"),
        options && options->type == J_OBJ ? j_get(options, "stop") : NULL
    };
    return srv_json_has_nul_except(v, allow, sizeof allow / sizeof allow[0]);
}

static void gen_params_free(gen_params_t *gp) {
    for (int i = 0; i < gp->n_stops; i++) free(gp->stops[i]);
    gp->n_stops = 0;
    jrule_free(gp->rule); gp->rule = NULL; sb_free(&gp->note);
}

/* A wanted form of the reply: OpenAI response_format, Ollama format ("json" or a schema), Anthropic
 * output_config.format. Answers the request and returns -1 when it cannot be used. */
static int gen_params_set_format(srv_state_t *st, int fd, gen_params_t *gp, const jval_t *f, const jval_t *tools) {
    st->e->fmt.note = NULL;
    if (!f || f->type == J_NULL || (f->type == J_STR && !f->slen)) return 0;
    const char *t = f->type == J_STR ? f->str : f->type == J_OBJ ? j_str(f, "type", "") : "?"; const jval_t *schema = NULL; char err[256] = "";
    if (!strcmp(t, "text")) return 0;
    if (!strcmp(t, "json_schema")) { schema = j_get(f, "json_schema"); schema = j_get(schema ? schema : f, "schema"); if (!schema) snprintf(err, sizeof err, "json_schema without a schema"); }
    else if (f->type == J_OBJ && strcmp(t, "json_object")) schema = f;              /* Ollama: the schema itself */
    else if (strcmp(t, "json") && strcmp(t, "json_object")) snprintf(err, sizeof err, "Unknown format");
    if (tools && tools->type == J_ARR && tools->count) snprintf(err, sizeof err, "A JSON format cannot be combined with tools");
    if (!err[0]) gp->rule = jrule_new(schema, err, sizeof err);
    if (!gp->rule) { send_json_error(fd, 400, "Bad Request", "invalid_request_error", err); gen_params_free(gp); return -1; }
    sb_init(&gp->note);
    if (schema) { sb_append(&gp->note, "Answer only with JSON that fits this JSON schema: "); sb_jval_dump(&gp->note, schema); } else sb_append(&gp->note, "Answer only with a JSON object.");
    if (!gp->raw) st->e->fmt.note = gp->note.data;                               /* chat_prompt() takes it */
    return 0;
}

static void gen_params_add_stop_one(gen_params_t *gp, const jval_t *sv) {
    if (!sv || sv->type != J_STR || !sv->str || !sv->slen || sv->slen == SIZE_MAX ||
        gp->n_stops >= SRV_MAX_STOPS) return;
    const int i = gp->n_stops;
    char *copy = (char *)malloc(sv->slen + 1);
    if (!copy) abort();                 /* the rest of the JSON builder has the same policy */
    memcpy(copy, sv->str, sv->slen);
    copy[sv->slen] = '\0';
    gp->stops[i] = copy;
    gp->stop_len[i] = sv->slen;
    gp->n_stops++;
}

static void gen_params_add_stop(gen_params_t *gp, const jval_t *sv) {
    if (!sv) return;
    if (sv->type == J_STR) gen_params_add_stop_one(gp, sv);
    else if (sv->type == J_ARR) {
        for (size_t i = 0; i < sv->count && gp->n_stops < SRV_MAX_STOPS; i++)
            gen_params_add_stop_one(gp, sv->items[i]);
    }
}

/* "seed" of a request (Ollama: in options): the same request then gives the same text */
static void gen_params_set_seed(gen_params_t *gp, const jval_t *o) {
    const jval_t *v = o ? j_get(o, "seed") : NULL;
    /* The parser deliberately retains overflowing JSON numbers.  Do not cast
     * one to int64_t until its value is known to be representable. */
    if (!v || v->type != J_NUM || !isfinite(v->num) || v->num < -0x1p63 || v->num >= 0x1p63) return;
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
    size_t stop_seq_len;
    int hit_length;
    int hit_eos;
    int client_gone;
    int prefix_reused;
    sb_t raw_out;
} gen_res_t;

typedef struct {
    int in_think;
    int in_tool;
    int marks;               /* <think> may come anywhere in the reply */
    int plain;               /* JSON: no tool calls in it */
    chat_json_state json;    /* lexical state of bytes already handed to cb */
    sb_t pend;
    emit_cb_t cb;
    void *cb_ctx;
    int dead;
} stream_filt_t;

static void sf_advance(stream_filt_t *sf, const char *p, size_t n) {
    if (sf->plain && !sf->in_think) chat_json_advance(&sf->json, p, n);
}

static void sf_flush_safe(stream_filt_t *sf, int force) {
    if (sf->dead || sf->in_tool || !sf->cb || sf->pend.len == 0) return;
    if (force) {
        sf_advance(sf, sf->pend.data, sf->pend.len);
        if (sf->cb(sf->cb_ctx, sf->in_think, sf->pend.data, sf->pend.len) != 0) sf->dead = 1;
        sf->pend.len = 0;
        sf->pend.data[0] = '\0';
        return;
    }
    while (!sf->dead && !sf->in_tool && sf->pend.len > 0) {
        const char *tag = sf->in_think ? "</think>" : "<tool_call>";
        const int look = sf->in_think || !sf->plain;
        size_t hold = 0, k = 0;
        const char *hit = look ? chat_mark(sf->pend.data, sf->pend.len, tag,
                                           sf->plain && !sf->in_think, sf->json, &k) : NULL;
        if (look) hold = k;
        if (sf->marks && !sf->in_think) {
            const char *th = chat_mark(sf->pend.data, sf->pend.len, "<think>", sf->plain, sf->json, &k);
            if (k > hold) hold = k;
            if (th && (!hit || th < hit)) { hit = th; tag = "<think>"; }
        }
        if (hit) {
            size_t before = (size_t)(hit - sf->pend.data);
            if (before > 0) {
                sf_advance(sf, sf->pend.data, before);
                if (sf->cb(sf->cb_ctx, sf->in_think, sf->pend.data, before) != 0) {
                    sf->dead = 1;
                    return;
                }
            }
            if (sf->in_think || !strcmp(tag, "<think>")) {
                sf->in_think = !sf->in_think;
                size_t skip = before + strlen(tag);
                while (skip < sf->pend.len && (sf->pend.data[skip] == '\n' || sf->pend.data[skip] == '\r'))
                    skip++;
                memmove(sf->pend.data, sf->pend.data + skip, sf->pend.len - skip + 1);
                sf->pend.len -= skip;
                sf->json = (chat_json_state){0};
                continue;
            } else {
                sf->in_tool = 1;
                sf->pend.len = 0;
                sf->pend.data[0] = '\0';
                return;
            }
        }
        size_t safe = sf->pend.len - hold;
        safe = complete_utf8_len(sf->pend.data, safe);
        if (safe == 0) break;
        sf_advance(sf, sf->pend.data, safe);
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
        const size_t sl = gp->stop_len[i], from = old >= sl ? old - sl + 1 : 0;   /* a match must end in the new piece */
        const char *hit = o->len >= sl ? memmem(o->data + from, o->len - from, st, sl) : NULL;
        if (hit) {
            const size_t at = (size_t)(hit - o->data);
            if (!gr->hit_stop_seq || at < cut) { cut = at; gr->stop_seq = st; gr->stop_seq_len = sl; }
            gr->hit_stop_seq = 1;
        } else {
            const size_t k = partial_tag_len(o->data, o->len, st, sl);
            if (k > hold) hold = k;
        }
    }
    if (gr->hit_stop_seq) { o->len = cut; o->data[cut] = '\0'; hold = 0; }
    if (o->len > *fed + hold) { sf_push(sf, o->data + *fed, o->len - hold - *fed); *fed = o->len - hold; }
}

static int srv_clamp_max_new(int np, int max_new, int n_ctx) {
    const int64_t end = (int64_t)np + max_new + 2;
    return end > n_ctx ? n_ctx - np - 2 : max_new;
}

static int run_generate(srv_state_t *st, const char *prompt_text,
                        const gen_params_t *gp, emit_cb_t cb, void *cb_ctx,
                        gen_res_t *gr) {
    memset(gr, 0, sizeof(*gr));
    sb_init(&gr->raw_out);
    engine *e = st->e;
    const int n_ctx = e->n_ctx;
    int *hist = st->s.ids;

    int np;
    if (gp->raw && e->fmt.kind == CHAT_GEMMA && strncmp(prompt_text, "<bos>", 5)) {
        sb_t b; sb_init(&b); sb_printf(&b, "<bos>%s", prompt_text); np = srv_encode(st, b.data); sb_free(&b);
    } else np = srv_encode(st, prompt_text);
    if (np <= 0) return -2;
    if (np >= n_ctx - 4) return -3; /* context length exceeded */

    int max_new = gp->max_tokens > 0 ? gp->max_tokens : st->o->default_max_tokens;
    max_new = srv_clamp_max_new(np, max_new, n_ctx);
    if (max_new < 1) return -3;

    gr->prompt_tok = np;

    /* length of the system prompt in tokens; it ends in front of a control token, so it can be counted alone */
    int head = 0;
    if (!gp->raw && e->fmt.head > 0 && e->fmt.head < strlen(prompt_text)) {
        int *t = (int *)malloc(sizeof(int) * (size_t)(np + 16)); char *p = strndup(prompt_text, e->fmt.head);
        if (t && p) { head = media_encode((tokenizer *)e->fmt.tok, p, t, np + 16, 1); if (head < 1 || head >= np || memcmp(t, st->prompt_ids, sizeof(int) * (size_t)head)) head = 0; }
        free(t); free(p);
    }
    double t0 = srv_now_sec();
    srv_mem_guard(st);
    const int common = session_read(&st->s, st->prompt_ids, np, head);
    if (common < 0) return -2;
    gr->prefix_reused = common;
    gr->prefill_s = srv_now_sec() - t0;

    sampler s;
    s.temp = gp->temp;
    s.top_k = gp->top_k > 0 ? gp->top_k : st->o->default_top_k;
    s.top_p = gp->top_p > 0.0f ? gp->top_p : st->o->default_top_p;
    s.rep_pen = gp->rep_pen > 0.0f ? gp->rep_pen : st->o->default_rep_pen;
    s.rng = gp->seed ? gp->seed : (uint64_t)srv_now_ns() ^ ((uint64_t)getpid() << 20);

    stream_filt_t sf;
    memset(&sf, 0, sizeof(sf));
    if (gp->raw) e->fmt.in_think = 0;
    e->fmt.mode = 0;
    e->fmt.plain = gp->rule != NULL;
    sf.in_think = e->fmt.in_think;
    sf.plain = e->fmt.plain;
    sf.marks = e->fmt.kind == CHAT_GEMMA || e->fmt.kind == CHAT_INKLING;
    sf.cb = cb;
    sf.cb_ctx = cb_ctx;
    sb_init(&sf.pend);

    double t1 = srv_now_sec();
    size_t fed = 0;   /* bytes of raw_out handed to the filter */
    int gen = 0, fresh = 1, at = np, gen_err = 0;       /* hist[at .. at+fresh) is chosen but not shown */
    e->rule = gp->rule;
    e->rule_wait = !gp->rule || gp->raw ? 0 : e->fmt.in_think ? 1 : gp->think && sf.marks ? 2 : 0;
    hist[np] = e->sample(e, &s, hist, np);
    if (hist[np] < 0) { gen_err = 1; session_drop(&st->s); }
    for (; !gen_err;) {
        for (int i = 0; i < fresh && !gr->hit_stop_seq && !sf.dead && gen < max_new; i++) {
            if (engine_stops(e, hist[at + i])) { gr->hit_eos = 1; break; }
            char piece[512];
            const int n = chat_piece(&e->fmt, hist[at + i], piece, (int)sizeof(piece));
            gen++;
            if (n > 0) emit_piece(gr, gp, &sf, &fed, piece, (size_t)n);
        }
        if (gr->hit_eos || gr->hit_stop_seq || sf.dead || gen >= max_new || g_stop) break;
        const int pos = at + fresh - 1;    /* the last chosen token is the one to evaluate */
        if (pos + 1 >= n_ctx) { gr->hit_length = 1; break; }
        const int k = e->step(e, &s, hist, pos, max_new - gen, &st->s.n);
        if (k < 1) { gen_err = 1; session_drop(&st->s); break; }
        at = pos + 1;
        fresh = k;
    }

    e->rule = NULL;
    if (gen_err) {
        gr->gen_tok = gen;
        gr->decode_s = srv_now_sec() - t1;
        sb_free(&sf.pend);
        return -4;
    }
    if (!gr->hit_eos && !gr->hit_stop_seq && !sf.dead && gen >= max_new) gr->hit_length = 1;
    if (!sf.dead && gr->raw_out.len > fed) sf_push(&sf, gr->raw_out.data + fed, gr->raw_out.len - fed);
    if (!sf.dead) sf_flush_safe(&sf, 1);
    gr->client_gone = sf.dead;
    gr->gen_tok = gen;
    gr->decode_s = srv_now_sec() - t1;
    sb_free(&sf.pend);
    fprintf(stderr, "srv: prefill %d (reused %d) in %.2fs | gen %d in %.2fs (%.2f tok/s) | ctx %d/%d\n",
            np, common, gr->prefill_s, gen, gr->decode_s,
            gr->decode_s > 0 ? (double)gen / gr->decode_s : 0.0, st->s.n, n_ctx);
    srv_mem_guard(st);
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
    if (gen_params_set_format(st, fd, &gp, j_get(req, "response_format"), j_get(req, "tools"))) return;

    const jval_t *msgs = j_get(req, "messages");
    const jval_t *tools = j_get(req, "tools");
    char *prompt = chat_prompt(&st->e->fmt, NULL, msgs, tools, gp.think);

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
            send_stream_generation_error(fd, rc, 1);
            send_chunk_end(fd);
            sb_free(&gr.raw_out);
            gen_params_free(&gp);
            return;
        }
        parsed_out_t po;
        parse_full_output(&st->e->fmt, gr.raw_out.data ? gr.raw_out.data : "", gr.raw_out.len, &po);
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
                sb_printf(&s, ",\"choices\":[],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,\"prompt_tokens_details\":{\"cached_tokens\":%d}}}",
                          gr.prompt_tok, gr.gen_tok, gr.prompt_tok + gr.gen_tok, gr.prefix_reused);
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
    parse_full_output(&st->e->fmt, gr.raw_out.data ? gr.raw_out.data : "", gr.raw_out.len, &po);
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
    sb_printf(&b, "},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,\"prompt_tokens_details\":{\"cached_tokens\":%d}}}",
              fr, gr.prompt_tok, gr.gen_tok, gr.prompt_tok + gr.gen_tok, gr.prefix_reused);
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
        } else if (rc != 0) {
            send_stream_generation_error(fd, rc, 1);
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
    sb_printf(&b, ",\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,\"prompt_tokens_details\":{\"cached_tokens\":%d}}}",
              gr.hit_length ? "length" : "stop", gr.prompt_tok, gr.gen_tok, gr.prompt_tok + gr.gen_tok, gr.prefix_reused);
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
    const jval_t *oc = j_get(req, "output_config");
    if (gen_params_set_format(st, fd, &gp, oc && oc->type == J_OBJ ? j_get(oc, "format") : j_get(req, "output_format"), j_get(req, "tools"))) return;

    const char *model = j_str(req, "model", st->o->model_name);
    char *prompt = chat_prompt(&st->e->fmt, j_get(req, "system"), j_get(req, "messages"),
                                      j_get(req, "tools"), gp.think);
    char id[32];
    snprintf(id, sizeof(id), "msg_%llu", (unsigned long long)(g_req_seq++));
    gen_res_t gr;

    if (gp.stream) {
        if (send_stream_headers(fd, "text/event-stream") != 0) { free(prompt); gen_params_free(&gp); return; }
        int in_tok = srv_encode(st, prompt);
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
            sb_printf(&e, "{\"type\":\"error\",\"error\":{\"type\":\"%s\",\"message\":\"%s\"}}",
                      rc == -3 ? "invalid_request_error" : "api_error",
                      rc == -3 ? "context_length_exceeded" : "generation_failed");
            send_sse_event(fd, "error", e.data, e.len);
            sb_free(&e);
            send_chunk_end(fd);
            sb_free(&gr.raw_out);
            gen_params_free(&gp);
            return;
        }
        parsed_out_t po;
        parse_full_output(&st->e->fmt, gr.raw_out.data ? gr.raw_out.data : "", gr.raw_out.len, &po);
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
            if (gr.stop_seq) sb_json_str(&md, gr.stop_seq, gr.stop_seq_len); else sb_append(&md, "null");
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
    parse_full_output(&st->e->fmt, gr.raw_out.data ? gr.raw_out.data : "", gr.raw_out.len, &po);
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
    if (gr.stop_seq) sb_json_str(&b, gr.stop_seq, gr.stop_seq_len); else sb_append(&b, "null");
    sb_printf(&b, ",\"usage\":{\"input_tokens\":%d,\"output_tokens\":%d}}", gr.prompt_tok, gr.gen_tok);
    send_http(fd, 200, "OK", "application/json", b.data, b.len);
    sb_free(&b);
    parsed_out_free(&po);
    sb_free(&gr.raw_out);
    gen_params_free(&gp);
}

static void handle_anthropic_count_tokens(srv_state_t *st, int fd, const jval_t *req) {
    int think = st->o->think;
    char *prompt = chat_prompt(&st->e->fmt, j_get(req, "system"), j_get(req, "messages"),
                                      j_get(req, "tools"), think);
    int n = srv_encode(st, prompt);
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
    if (gen_params_set_format(st, fd, &gp, j_get(req, "format"), j_get(req, "tools"))) return;

    const char *model = j_str(req, "model", st->o->model_name);
    char *prompt = chat_prompt(&st->e->fmt, NULL, j_get(req, "messages"), j_get(req, "tools"), gp.think);
    gen_res_t gr;
    char ts[32];

    if (gp.stream) {
        if (send_stream_headers(fd, "application/x-ndjson") != 0) { free(prompt); gen_params_free(&gp); return; }
        oll_stream_ctx_t ctx = { fd, model, 1 };
        int rc = run_generate(st, prompt, &gp, oll_emit, &ctx, &gr);
        free(prompt);
        if (rc == 0 && !gr.client_gone) {
            parsed_out_t po;
            parse_full_output(&st->e->fmt, gr.raw_out.data ? gr.raw_out.data : "", gr.raw_out.len, &po);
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
        } else if (rc != 0) {
            send_stream_generation_error(fd, rc, 0);
        }
        send_chunk_end(fd);
        sb_free(&gr.raw_out); gen_params_free(&gp); return;
    }

    int rc = run_generate(st, prompt, &gp, NULL, NULL, &gr);
    free(prompt);
    if (rc == -3) { send_json_error(fd, 400, "Bad Request", "invalid_request_error", "Prompt exceeds context length"); sb_free(&gr.raw_out); gen_params_free(&gp); return; }
    if (rc != 0) { send_json_error(fd, 500, "Internal Server Error", "server_error", "Generation failed"); sb_free(&gr.raw_out); gen_params_free(&gp); return; }

    parsed_out_t po;
    parse_full_output(&st->e->fmt, gr.raw_out.data ? gr.raw_out.data : "", gr.raw_out.len, &po);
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
    if (gen_params_set_format(st, fd, &gp, j_get(req, "format"), NULL)) return;

    const char *model = j_str(req, "model", st->o->model_name);
    const char *pstr = j_str(req, "prompt", "");
    char *prompt = NULL;
    if (gp.raw) {
        prompt = strdup(pstr);
    } else {
        /* the same as a chat with one message */
        jval_t role = { .type = J_STR, .str = "user", .slen = 4 }, text = { .type = J_STR, .str = (char *)pstr, .slen = strlen(pstr) };
        char *keys[] = { "role", "content", "images" }; jval_t *vals[] = { &role, &text, j_get(req, "images") };
        jval_t msg = { .type = J_OBJ, .keys = keys, .items = vals, .count = vals[2] ? 3 : 2 }, *one[] = { &msg };
        const jval_t msgs = { .type = J_ARR, .items = one, .count = 1 }, *sv = j_get(req, "system");
        prompt = chat_prompt(&st->e->fmt, sv && sv->type == J_STR && sv->slen ? sv : NULL, &msgs, NULL, gp.think);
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
        } else if (rc != 0) {
            send_stream_generation_error(fd, rc, 0);
        }
        send_chunk_end(fd);
        sb_free(&gr.raw_out); gen_params_free(&gp); return;
    }

    int rc = run_generate(st, prompt, &gp, NULL, NULL, &gr);
    free(prompt);
    if (rc == -3) { send_json_error(fd, 400, "Bad Request", "invalid_request_error", "Prompt exceeds context length"); sb_free(&gr.raw_out); gen_params_free(&gp); return; }
    if (rc != 0) { send_json_error(fd, 500, "Internal Server Error", "server_error", "Generation failed"); sb_free(&gr.raw_out); gen_params_free(&gp); return; }
    parsed_out_t po;
    parse_full_output(&st->e->fmt, gr.raw_out.data ? gr.raw_out.data : "", gr.raw_out.len, &po);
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
              st->e->n_ctx, st->e->kv_type,
              (double)st->e->kv_bytes / 1048576.0, st->s.n);
    send_http(fd, 200, "OK", "application/json", b.data, b.len);
    sb_free(&b);
}

static void handle_v1_models(srv_state_t *st, int fd) {
    sb_t b; sb_init(&b);
    sb_append(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
    sb_json_cstr(&b, st->o->model_name);
    sb_printf(&b, ",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"fold8\",\"context_length\":%d}]}",
              (long long)time(NULL), st->e->n_ctx);
    send_http(fd, 200, "OK", "application/json", b.data, b.len);
    sb_free(&b);
}

/* family, size and quantization as the model file states them */
static void sb_details(sb_t *b, const srv_state_t *st) {
    sb_printf(b, "{\"format\":\"gguf\",\"family\":\"%s\",\"parameter_size\":", st->e->arch);
    sb_json_cstr(b, st->o->model_size ? st->o->model_size : "");
    sb_append(b, ",\"quantization_level\":"); sb_json_cstr(b, st->o->model_quant ? st->o->model_quant : ""); sb_append(b, "}");
}

static void handle_api_tags(srv_state_t *st, int fd) {
    char ts[32];
    srv_iso_now(ts, sizeof(ts));
    sb_t b; sb_init(&b);
    sb_append(&b, "{\"models\":[{\"name\":");
    sb_json_cstr(&b, st->o->model_name);
    sb_append(&b, ",\"model\":");
    sb_json_cstr(&b, st->o->model_name);
    sb_printf(&b, ",\"modified_at\":\"%s\",\"size\":%lld,\"digest\":\"fold8-%s\",\"details\":", ts, (long long)st->o->model_bytes, st->e->arch);
    sb_details(&b, st);
    sb_append(&b, "}]}");
    send_http(fd, 200, "OK", "application/json", b.data, b.len);
    sb_free(&b);
}

static void handle_api_show(srv_state_t *st, int fd) {
    const engine *e = st->e; const char *a = e->arch;
    sb_t b; sb_init(&b);
    sb_printf(&b, "{\"parameters\":\"num_ctx %d\",\"template\":\"built in\",\"capabilities\":[\"completion\",\"tools\",\"thinking\"%s],\"details\":", e->n_ctx, media_can_see() ? ",\"vision\"" : "");
    sb_details(&b, st);
    sb_printf(&b, ",\"model_info\":{\"general.architecture\":\"%s\",\"%s.context_length\":%d,\"fold8.kv_type\":\"%s\"}}", a, a, e->n_ctx, e->kv_type);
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

int fold8_serve(engine *e, const server_opts *o) {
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

    const int n_ctx = e->n_ctx, cap = n_ctx + 32;
    srv_state_t st;
    memset(&st, 0, sizeof(st));
    st.e = e;
    st.o = o;
    st.prompt_ids = (int *)calloc((size_t)cap, sizeof(int));
    if (session_init(&st.s, e) || !st.prompt_ids) { free(st.prompt_ids); session_free(&st.s); close(lfd); return 1; }
    if (o->cache_dir && session_disk(&st.s, o->cache_dir, o->cache_bytes, o->model_id)) { free(st.prompt_ids); session_free(&st.s); close(lfd); return 1; }

    fprintf(stderr,
        "fold8 server listening on http://%s:%d\n"
        "  model=%s ctx=%d kv=%s (%.1f MiB)\n"
        "  OpenAI:    GET /v1/models | POST /v1/chat/completions | POST /v1/completions | POST /v1/audio/transcriptions\n"
        "  Anthropic: POST /v1/messages | POST /v1/messages/count_tokens\n"
        "  Ollama:    GET /api/version | GET /api/tags | GET /api/ps | POST /api/show | POST /api/chat | POST /api/generate\n",
        host, port, o->model_name, n_ctx, e->kv_type,
        (double)e->kv_bytes / 1048576.0);

    while (!g_stop) {
        struct sockaddr_in cli;
        socklen_t clen = sizeof(cli);
        /* nothing to do for a while: write the conversation down, Android may end the process at any time */
        if (o->cache_dir) { struct pollfd pf = { lfd, POLLIN, 0 }; const int r = poll(&pf, 1, 10000); if (r < 0) continue; if (!r) { session_flush(&st.s); if (poll(&pf, 1, -1) < 0) continue; } }
        int cfd = accept(lfd, (struct sockaddr *)&cli, &clen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            perror("accept");
            break;
        }
        {
            struct timeval rtv = { 15, 0 }, stv = { 30, 0 };
            setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
            setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
        }
        http_req_t req;
        if (read_http_req(cfd, &req) != 0) {
            close(cfd);
            continue;
        }

        const int loopback_bind = (ntohl(addr.sin_addr.s_addr) >> 24) == 127;
        const int host_ok = !loopback_bind || !req.host[0] || host_is_local(req.host);
        const int allowed = host_ok && (!req.origin[0] || origin_is_local(req.origin));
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
            } else if (srv_json_request_has_nul(json)) {
                send_json_error(cfd, 400, "Bad Request", "invalid_request_error", "String values may not contain NUL characters");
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

    session_flush(&st.s);
    free(st.prompt_ids);
    session_free(&st.s);
    close(lfd);
    return 0;
}
