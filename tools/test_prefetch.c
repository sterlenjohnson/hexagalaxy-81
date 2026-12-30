#define _GNU_SOURCE
#include "../src/prefetch.h"

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int failures;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        failures++; \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
    } \
} while (0)

static int make_file(const char *path, const unsigned char *data, size_t len) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return -1;
    size_t done = 0;
    while (done < len) {
        ssize_t n = write(fd, data + done, len - done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { close(fd); return -1; }
        done += (size_t)n;
    }
    return close(fd);
}

static void *aligned_alloc(size_t len) {
    void *p = NULL;
    if (posix_memalign(&p, 4096, len) != 0) return NULL;
    return p;
}

typedef struct {
    int calls;
} conv_ctx;

static void convert(void *arg, const void *data) {
    conv_ctx *ctx = arg;
    if (data) ctx->calls++;
}

int main(void) {
    char path[] = "tools/out/test/prefetch-XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) {
        perror("mkstemp");
        return 1;
    }
    close(fd);

    enum { DATA_LEN = 8192 };
    unsigned char *data = malloc(DATA_LEN);
    unsigned char *dst = aligned_alloc(8192);
    if (!data || !dst) {
        fprintf(stderr, "allocation failed\n");
        return 1;
    }
    for (size_t i = 0; i < DATA_LEN; i++) data[i] = (unsigned char)(i * 37 + 11);

    /* An unaligned request may read alignment padding, but the payload must
     * be complete and start at the requested offset. */
    if (make_file(path, data, DATA_LEN) != 0) return 1;
    pfq *q = pfq_open(path, 2);
    CHECK(q != NULL, "pfq_open");
    if (q) {
        int t = pfq_submit(q, 4090, 100, dst);
        CHECK(t >= 0, "unaligned submit");
        if (t >= 0) {
            CHECK(pfq_wait(q, t) == 0, "unaligned wait");
            CHECK(memcmp(dst + 4090, data + 4090, 100) == 0,
                  "unaligned payload");
        }
        CHECK(pfq_submit(q, 1, SIZE_MAX, dst) == -1,
              "pad + len overflow rejected");
        CHECK(pfq_submit(q, UINT64_MAX, 4096, dst) == -1,
              "unrepresentable file range rejected");
        CHECK(pfq_submit(q, 0, 0, dst) == -1, "zero-length request rejected");
        CHECK(pfq_wait(q, -1) == -1 && pfq_poll(q, PFQ_MAX_JOBS) == -1,
              "invalid tickets rejected");
        pfq_close(q);
    }

    /* EOF is allowed to omit alignment padding after a complete payload. */
    const size_t eof_len = 4100;
    if (make_file(path, data, eof_len) != 0) return 1;
    q = pfq_open(path, 1);
    CHECK(q != NULL, "EOF pfq_open");
    if (q) {
        int t = pfq_submit(q, 4090, 10, dst);
        CHECK(t >= 0, "EOF submit");
        if (t >= 0) {
            CHECK(pfq_wait(q, t) == 0, "EOF padding is not a payload error");
            CHECK(memcmp(dst + 4090, data + 4090, 10) == 0,
                  "EOF payload");
        }
        pfq_close(q);
    }

    /* A short file must not report a successful partial payload. */
    if (make_file(path, data, 100) != 0) return 1;
    q = pfq_open(path, 1);
    CHECK(q != NULL, "truncated pfq_open");
    if (q) {
        int t = pfq_submit(q, 0, 4096, dst);
        CHECK(t >= 0, "truncated submit");
        if (t >= 0) CHECK(pfq_wait(q, t) == -1, "truncated payload rejected");

        conv_ctx ctx = { 0 };
        t = pfq_submit_conv(q, 0, 4096, convert, &ctx, sizeof(ctx));
        CHECK(t >= 0, "truncated conversion submit");
        if (t >= 0) {
            CHECK(pfq_wait(q, t) == -1, "truncated conversion rejected");
            CHECK(ctx.calls == 0, "conversion not called for short payload");
        }
        pfq_close(q);
    }

    free(dst);
    free(data);
    unlink(path);
    if (failures) {
        fprintf(stderr, "%d prefetch failure(s)\n", failures);
        return 1;
    }
    puts("prefetch tests passed");
    return 0;
}
