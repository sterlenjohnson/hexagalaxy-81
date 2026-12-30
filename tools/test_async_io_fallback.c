#define _GNU_SOURCE
#include "../src/async_io.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static atomic_int direct_calls;
static atomic_int direct_fd = -1;
static atomic_int old_closed;

ssize_t __real_pread(int fd, void *buf, size_t count, off_t offset);
int __real_close(int fd);

/* The first direct read stays inside pread while the second one requests the
 * buffered fallback.  On the old implementation the second worker can close
 * the first worker's descriptor; on the fixed implementation the write-side
 * lock keeps it open until the first read returns. */
ssize_t __wrap_pread(int fd, void *buf, size_t count, off_t offset) {
    int flags = fcntl(fd, F_GETFL);
    if (flags < 0 || !(flags & O_DIRECT)) return __real_pread(fd, buf, count, offset);
    atomic_store(&direct_fd, fd);
    int call = atomic_fetch_add(&direct_calls, 1) + 1;
    if (call == 1) {
        for (int i = 0; i < 2000 && !atomic_load(&old_closed); i++) usleep(100);
    } else if (call == 2) {
        errno = EINVAL;
        return -1;
    }
    return __real_pread(fd, buf, count, offset);
}

int __wrap_close(int fd) {
    int flags = fcntl(fd, F_GETFL);
    int saved_errno = errno;
    int direct = flags >= 0 && (flags & O_DIRECT) && fd == atomic_load(&direct_fd);
    int r = __real_close(fd);
    if (r == 0) errno = saved_errno;
    if (direct) atomic_store(&old_closed, 1);
    return r;
}

static int test_zero_size_pseudo_file(void) {
    /* procfs reports st_size=0 even though pread returns data.  It must not
     * be treated as an empty regular file by the EOF clamp. */
    unsigned char expected = 0;
    int fd = open("/proc/self/cmdline", O_RDONLY | O_CLOEXEC);
    if (fd < 0 || pread(fd, &expected, 1, 0) != 1) {
        perror("procfs reference read");
        if (fd >= 0) close(fd);
        return 1;
    }
    close(fd);

    afio_t *io = afio_open("/proc/self/cmdline", 4096, AFIO_NO_DIRECT);
    if (!io) {
        perror("afio_open procfs");
        return 1;
    }
    int slot = -1;
    void *p = NULL;
    size_t n = 0;
    int failed = 0;
    if (afio_submit(io, 0, 1) < 0) {
        fprintf(stderr, "procfs submit: %s\n", afio_strerror(io));
        failed = 1;
    } else if (afio_wait(io, &slot, &p, &n) != 0 || n != 1 || !p ||
               *(unsigned char *)p != expected) {
        fprintf(stderr, "procfs read failed: %s (n=%zu)\n", afio_strerror(io), n);
        failed = 1;
    }
    if (slot >= 0) afio_release(io, slot);
    afio_close(io);
    return failed;
}

int main(void) {
    int failures = test_zero_size_pseudo_file();
    char path[] = "tools/out/test/async-fallback-XXXXXX";
    enum { LEN = 8192 };
    unsigned char *expected = malloc(LEN);
    if (!expected) return 1;
    for (int i = 0; i < LEN; i++) expected[i] = (unsigned char)(i * 19 + 7);
    int fd = mkstemp(path);
    if (fd < 0 || write(fd, expected, LEN) != LEN) {
        perror("fallback fixture");
        return 1;
    }
    close(fd);

    setenv("FOLD8_IO_THREADS", "2", 1);
    afio_t *io = afio_open(path, 4096, 0);
    if (!io) {
        fprintf(stderr, "afio_open: %s\n", strerror(errno));
        return 1;
    }
    if (!afio_is_direct(io)) {
        fprintf(stderr, "fixture did not open O_DIRECT; fallback race not exercised\n");
        afio_close(io);
        unlink(path);
        free(expected);
        return 1;
    }
    int s0 = afio_submit(io, 0, 4096);
    int s1 = afio_submit(io, 4096, 4096);
    failures += (s0 < 0 || s1 < 0);
    for (int part = 0; part < 2 && !failures; part++) {
        int slot = -1;
        void *p = NULL;
        size_t n = 0;
        if (afio_wait(io, &slot, &p, &n) != 0 || n != 4096 ||
            memcmp(p, expected + (size_t)part * 4096, 4096) != 0) {
            fprintf(stderr, "fallback read %d failed: %s\n", part, afio_strerror(io));
            failures = 1;
        } else {
            afio_release(io, slot);
        }
    }
    afio_close(io);
    unlink(path);
    free(expected);
    unsetenv("FOLD8_IO_THREADS");
    if (failures) {
        fprintf(stderr, "async fallback race test failed\n");
        return 1;
    }
    puts("async fallback race test passed");
    return 0;
}
