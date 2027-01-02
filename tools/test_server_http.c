/* Model-free HTTP framing tests.  Including server.c keeps the parser's
 * file-local entry point testable without starting a model-backed server. */
#include "../src/json.c"
#include "../src/server.c"

#include <sys/socket.h>
#include <limits.h>

/* The stop-matching path uses the chat filter's marker hooks.  These tests do
 * not need a model or a marker, so provide inert hooks for the linker. */
void chat_json_advance(chat_json_state *s, const char *p, size_t n) {
    (void)s; (void)p; (void)n;
}
const char *chat_mark(const char *p, size_t n, const char *tag, int json_aware,
                      chat_json_state state, size_t *partial) {
    (void)p; (void)n; (void)tag; (void)json_aware; (void)state;
    if (partial) *partial = 0;
    return NULL;
}

static int failures;

static int request(const char *wire, size_t len, http_req_t *req) {
    memset(req, 0, sizeof(*req));
    int fds[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds)) return -2;
    size_t off = 0;
    while (off < len) {
        ssize_t n = send(fds[1], wire + off, len - off, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { close(fds[0]); close(fds[1]); return -2; }
        off += (size_t)n;
    }
    shutdown(fds[1], SHUT_WR);
    const int rc = read_http_req(fds[0], req);
    close(fds[0]);
    close(fds[1]);
    return rc;
}

/* one byte per receive: every line end is split across two reads */
static int request_bytes(const char *wire, size_t len, http_req_t *req) {
    memset(req, 0, sizeof(*req));
    int fds[2];
    if (socketpair(AF_UNIX, SOCK_SEQPACKET, 0, fds)) return -2;
    for (size_t i = 0; i < len; i++) if (send(fds[1], wire + i, 1, MSG_DONTWAIT) != 1) { close(fds[0]); close(fds[1]); return -2; }
    shutdown(fds[1], SHUT_WR);
    const int rc = read_http_req(fds[0], req);
    close(fds[0]);
    close(fds[1]);
    return rc;
}

static void expect_ok_how(const char *name, const char *wire, const char *want, int bytes) {
    http_req_t req;
    const int rc = bytes ? request_bytes(wire, strlen(wire), &req) : request(wire, strlen(wire), &req);
    if (rc == -2) {
        fprintf(stderr, "FAIL %s: test socket setup failed\n", name);
        failures++;
        return;
    }
    if (rc || req.body_len != strlen(want) || (req.body_len && memcmp(req.body, want, req.body_len))) {
        fprintf(stderr, "FAIL %s: rc=%d len=%zu body=%.*s\n", name, rc, req.body_len,
                (int)req.body_len, req.body ? req.body : "");
        failures++;
    }
    free(req.body);
}

static void expect_ok(const char *name, const char *wire, const char *want) { expect_ok_how(name, wire, want, 0); expect_ok_how(name, wire, want, 1); }

static void expect_bad(const char *name, const char *wire) {
    http_req_t req;
    const int rc = request(wire, strlen(wire), &req);
    if (rc == -2) {
        fprintf(stderr, "FAIL %s: test socket setup failed\n", name);
        failures++;
    } else if (!rc) {
        fprintf(stderr, "FAIL %s: malformed request accepted (len=%zu)\n", name, req.body_len);
        failures++;
        free(req.body);
    }
}

static void check_numeric_options(void) {
    const char *infinite_seed = "{\"seed\":1e999}";
    jval_t *o = j_parse(infinite_seed, strlen(infinite_seed));
    gen_params_t gp = { .seed = 123 };
    if (!o) { fprintf(stderr, "FAIL numeric test JSON\n"); failures++; return; }
    gen_params_set_seed(&gp, o);
    if (gp.seed != 123) { fprintf(stderr, "FAIL infinite seed changed state\n"); failures++; }
    j_free(o);
    const char *large_seed = "{\"seed\":9223372036854775808}";
    o = j_parse(large_seed, strlen(large_seed));
    if (!o) { fprintf(stderr, "FAIL large seed test JSON\n"); failures++; return; }
    gen_params_set_seed(&gp, o);
    if (gp.seed != 123) { fprintf(stderr, "FAIL out-of-range seed changed state\n"); failures++; }
    j_free(o);
    const char *infinite_number = "{\"x\":1e999}";
    o = j_parse(infinite_number, strlen(infinite_number));
    if (!o || j_num(o, "x", 7.0) != 7.0) { fprintf(stderr, "FAIL non-finite number was not defaulted\n"); failures++; }
    j_free(o);
    if (srv_clamp_max_new(10, INT_MAX, 128) != 116 || srv_clamp_max_new(10, 20, 128) != 20) {
        fprintf(stderr, "FAIL max_tokens context clamp\n"); failures++;
    }
}

static void check_nul_and_stops(void) {
    const char *nested = "{\"messages\":[{\"role\":\"user\",\"content\":\"a\\u0000b\"}]}";
    jval_t *o = j_parse(nested, strlen(nested));
    if (!o || !srv_json_has_nul_except(o, NULL, 0) || !srv_json_request_has_nul(o)) {
        fprintf(stderr, "FAIL nested embedded NUL was not rejected\n");
        failures++;
    }
    j_free(o);
    const char *ordinary = "{\"prompt\":\"ordinary text\"}";
    o = j_parse(ordinary, strlen(ordinary));
    if (!o || srv_json_has_nul_except(o, NULL, 0) || srv_json_request_has_nul(o)) {
        fprintf(stderr, "FAIL ordinary string rejected\n");
        failures++;
    }
    j_free(o);

    const char *stop_json = "{\"stop\":[\"a\\u0000b\"]}";
    o = j_parse(stop_json, strlen(stop_json));
    if (!o || srv_json_request_has_nul(o)) {
        fprintf(stderr, "FAIL length-aware stop string was rejected\n");
        failures++;
    }
    gen_params_t gp;
    memset(&gp, 0, sizeof gp);
    if (o) gen_params_add_stop(&gp, j_get(o, "stop"));
    if (gp.n_stops != 1 || gp.stop_len[0] != 3 ||
        memcmp(gp.stops[0], "a\0b", 3) != 0) {
        fprintf(stderr, "FAIL stop string lost its embedded NUL\n");
        failures++;
    }

    gen_res_t gr;
    memset(&gr, 0, sizeof gr);
    sb_init(&gr.raw_out);
    stream_filt_t sf;
    memset(&sf, 0, sizeof sf);
    sb_init(&sf.pend);
    size_t fed = 0;
    emit_piece(&gr, &gp, &sf, &fed, "x", 1);
    emit_piece(&gr, &gp, &sf, &fed, "a\0b", 3);
    if (!gr.hit_stop_seq || gr.stop_seq_len != 3 || gr.raw_out.len != 1 ||
        gr.raw_out.data[0] != 'x') {
        fprintf(stderr, "FAIL length-aware stop matching\n");
        failures++;
    }
    sb_free(&sf.pend);
    sb_free(&gr.raw_out);
    for (int i = 0; i < gp.n_stops; i++) free(gp.stops[i]);
    j_free(o);
}

static void check_stream_errors(void) {
    int fds[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds)) {
        fprintf(stderr, "FAIL stream error socketpair\n");
        failures++;
        return;
    }
    send_stream_generation_error(fds[0], -4, 1);
    send_stream_generation_error(fds[0], -3, 0);
    shutdown(fds[0], SHUT_WR);
    char buf[2048];
    size_t n = 0;
    for (;;) {
        ssize_t r = read(fds[1], buf + n, sizeof buf - n);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        n += (size_t)r;
        if (n == sizeof buf) break;
    }
    if (!memmem(buf, n, "generation_failed", 17) ||
        !memmem(buf, n, "context_length_exceeded", 23)) {
        fprintf(stderr, "FAIL streaming generation errors were not emitted\n");
        failures++;
    }
    close(fds[0]);
    close(fds[1]);
}

int main(void) {
    check_numeric_options();
    check_nul_and_stops();
    check_stream_errors();
    expect_ok("content length", "POST / HTTP/1.1\r\nContent-Length: 3\r\n\r\nabc", "abc");
    expect_ok("chunked", "POST / HTTP/1.1\r\nTransfer-Encoding: Chunked\r\n\r\n1\r\nA\r\n2;test=yes\r\nBC\r\n0\r\n\r\n", "ABC");
    expect_ok("chunk trailers", "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n1\r\nA\r\n0\r\nX-Trailer: value\r\nAnother: yes\r\n\r\n", "A");
    expect_ok("empty chunks", "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n", "");

    {   /* a chunk-size line without an end is refused early, not searched again on every read */
        static char w[8192]; const int h = snprintf(w, sizeof w, "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n1;");
        memset(w + h, 'x', 4000); memcpy(w + h + 4000, "\r\nA\r\n0\r\n\r\n", 13);
        expect_bad("long chunk line", w);
    }
    expect_bad("negative chunk", "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n1\r\nA\r\n-1\r\nX");
    expect_bad("chunk overflow", "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nFFFFFFFFFFFFFFFFF\r\n");
    expect_bad("chunk junk", "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n1x\r\nA\r\n0\r\n\r\n");
    expect_bad("chunk data CRLF", "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n1\r\nAXX0\r\n\r\n");
    expect_bad("missing final CRLF", "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n");
    expect_bad("TE prefix", "POST / HTTP/1.1\r\nTransfer-Encoding: chunked-junk\r\n\r\n0\r\n\r\n");
    expect_bad("TE and CL", "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 3\r\n\r\n0\r\n\r\n");
    expect_bad("duplicate CL", "POST / HTTP/1.1\r\nContent-Length: 3\r\nContent-Length: 3\r\n\r\nabc");
    expect_bad("different CL", "POST / HTTP/1.1\r\nContent-Length: 3\r\nContent-Length: 4\r\n\r\nabc");
    expect_bad("duplicate TE", "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n");
    expect_bad("multiple TE codings", "POST / HTTP/1.1\r\nTransfer-Encoding: gzip, chunked\r\n\r\n0\r\n\r\n");
    expect_bad("negative CL", "POST / HTTP/1.1\r\nContent-Length: -1\r\n\r\n");
    expect_bad("CL junk", "POST / HTTP/1.1\r\nContent-Length: 3x\r\n\r\nabc");
    expect_bad("CL overflow", "POST / HTTP/1.1\r\nContent-Length: 999999999999999999999999\r\n\r\n");

    /* Security: reject embedded NUL in headers and verify local Host checks. */
    {
        int fds[2];
        if (!socketpair(AF_UNIX, SOCK_STREAM, 0, fds)) {
            const char nul_hdr[] = "GET /health HTTP/1.1\r\nX-A: a\0b\r\n\r\n";
            (void)write(fds[1], nul_hdr, sizeof nul_hdr - 1);
            shutdown(fds[1], SHUT_WR);
            http_req_t req;
            if (read_http_req(fds[0], &req) == 0) {
                fprintf(stderr, "FAIL embedded NUL header accepted\n");
                free(req.body);
                failures++;
            }
            close(fds[0]); close(fds[1]);
        }
        if (!host_is_local("127.0.0.1:8080") || !host_is_local("localhost:8080") ||
            !host_is_local("[::1]:8080") || host_is_local("evil.example.com:8080") ||
            host_is_local("127.0.0.1.evil.com")) {
            fprintf(stderr, "FAIL host_is_local check\n");
            failures++;
        }
    }

    if (!failures) puts("PASS");
    return failures != 0;
}
