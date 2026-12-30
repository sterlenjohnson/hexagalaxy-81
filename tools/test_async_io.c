#define _GNU_SOURCE
/*
 * test_async_io.c - exercise src/async_io.c against a real model shard.
 *
 * Read-only: the shard is opened O_RDONLY and never modified.
 * Usage: test_async_io <file> [offset] [bytes]
 */
#include "../src/async_io.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define CHUNK (4u << 20)
#define ROUNDS 4

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static ssize_t ref_read(int fd, void *buf, size_t len, uint64_t off) {
    size_t got = 0;
    while (got < len) {
        ssize_t r = pread(fd, (char *)buf + got, len - got,
                         (off_t)(off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) break;
        got += (size_t)r;
    }
    return (ssize_t)got;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <file> [offset] [bytes]\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    uint64_t off = argc > 2 ? strtoull(argv[2], NULL, 0) : (64ull << 20) + 1234;
    size_t total = argc > 3 ? (size_t)strtoull(argv[3], NULL, 0) : (16u << 20);

    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        fprintf(stderr, "open %s: %s\n", path, strerror(errno));
        return 1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        fprintf(stderr, "fstat: %s\n", strerror(errno));
        close(fd);
        return 1;
    }
    uint64_t fsize = (uint64_t)st.st_size;
    if (fsize < CHUNK) {
        fprintf(stderr, "%s is too small (%" PRIu64 " bytes)\n", path, fsize);
        close(fd);
        return 1;
    }
    if (total > fsize) total = ((size_t)fsize / CHUNK) * CHUNK;
    if (total < CHUNK) total = CHUNK;
    int nchunks = (int)(total / CHUNK);
    total = (size_t)nchunks * CHUNK;
    if (off > fsize - total) off = fsize - total;

    printf("file: %s (%" PRIu64 " bytes)\n", path, fsize);
    printf("region: offset %" PRIu64 ", %zu bytes (%d x %u KiB)\n",
           off, total, nchunks, CHUNK >> 10);

    unsigned char *ref = (unsigned char *)malloc(total);
    if (!ref) {
        fprintf(stderr, "out of memory\n");
        close(fd);
        return 1;
    }
    for (int i = 0; i < nchunks; i++) {
        if (ref_read(fd, ref + (size_t)i * CHUNK, CHUNK,
                     off + (uint64_t)i * CHUNK) != (ssize_t)CHUNK) {
            fprintf(stderr, "reference pread failed for chunk %d\n", i);
            free(ref);
            close(fd);
            return 1;
        }
    }

    int failures = 0;

    /* ---- correctness + double buffering ------------------------------- */
    afio_t *io = afio_open(path, CHUNK, 0);
    if (!io) {
        fprintf(stderr, "afio_open: %s\n", strerror(errno));
        free(ref);
        close(fd);
        return 1;
    }
    printf("O_DIRECT: %s\n", afio_is_direct(io) ? "enabled" : "buffered");

    int used[AFIO_NBUFS] = {0};
    int s = afio_submit(io, off, CHUNK);
    if (s < 0) {
        fprintf(stderr, "initial submit: %s\n", afio_strerror(io));
        failures++;
    }
    int good_chunks = 0;
    for (int i = 0; i < nchunks && s >= 0; i++) {
        int slot;
        void *p;
        size_t n;
        if (afio_wait(io, &slot, &p, &n) != 0) {
            fprintf(stderr, "wait %d: %s\n", i, afio_strerror(io));
            failures++;
            break;
        }
        used[slot] = 1;
        if (i + 1 < nchunks) {
            int ns = afio_submit(io, off + (uint64_t)(i + 1) * CHUNK, CHUNK);
            if (ns < 0) {
                fprintf(stderr, "submit %d: %s\n", i + 1, afio_strerror(io));
                failures++;
            } else if (ns == slot) {
                fprintf(stderr, "prefetch reused the buffer being held\n");
                failures++;
            }
        }
        if (n != CHUNK || memcmp(p, ref + (size_t)i * CHUNK, CHUNK) != 0) {
            fprintf(stderr, "chunk %d mismatch (got %zu bytes)\n", i, n);
            failures++;
        } else {
            good_chunks++;
        }
        afio_release(io, slot);
    }
    int both = used[0] && used[1];
    printf("correctness: %d/%d chunks match pread reference%s\n", good_chunks,
           nchunks, both ? ", both buffers used" : "");
    if (!both) failures++;

    /* unaligned offset + odd length across the internal alignment path */
    {
        const size_t odd = 123457;
        uint64_t ooff = off + (uint64_t)2 * CHUNK + 13;
        if (ooff + odd <= fsize) {
            unsigned char *tmp = (unsigned char *)malloc(odd);
            int os = afio_submit(io, ooff, odd);
            int slot;
            void *p;
            size_t n;
            if (os < 0 || afio_wait(io, &slot, &p, &n) != 0) {
                fprintf(stderr, "odd read: %s\n", afio_strerror(io));
                failures++;
            } else {
                ssize_t rn = ref_read(fd, tmp, odd, ooff);
                if (rn != (ssize_t)odd || n != odd ||
                    memcmp(p, tmp, odd) != 0) {
                    fprintf(stderr, "odd read mismatch (got %zu)\n", n);
                    failures++;
                } else {
                    printf("odd read: %zu bytes at unaligned offset match\n",
                           odd);
                }
                afio_release(io, slot);
            }
            free(tmp);
        }
    }

    /* ---- throughput --------------------------------------------------- */
    {
        const int nreads = ROUNDS * nchunks;
        double t0 = now_s();
        int ps = afio_submit(io, off, CHUNK);
        int done = 0;
        if (ps >= 0) {
            for (int k = 0; k < nreads; k++) {
                int slot;
                void *p;
                size_t n;
                if (afio_wait(io, &slot, &p, &n) != 0) {
                    fprintf(stderr, "throughput wait %d: %s\n", k,
                            afio_strerror(io));
                    failures++;
                    break;
                }
                if (k + 1 < nreads) {
                    int next = (k + 1) % nchunks;
                    if (afio_submit(io, off + (uint64_t)next * CHUNK,
                                    CHUNK) < 0) {
                        fprintf(stderr, "throughput submit %d: %s\n", k + 1,
                                afio_strerror(io));
                        failures++;
                    }
                }
                afio_release(io, slot);
                done++;
            }
        }
        double dt = now_s() - t0;
        double bytes = (double)done * (double)CHUNK;
        printf("throughput: %.3f GB/s (%.2f MiB in %.6f s, %d reads)\n",
               dt > 0.0 ? bytes / dt / 1e9 : 0.0, bytes / (1024.0 * 1024.0), dt,
               done);
    }

    printf("counters: bytes=%" PRIu64 " reads=%" PRIu64 " errors=%" PRIu64
           " fallbacks=%" PRIu64 " direct=%d\n",
           afio_bytes_read(io), afio_reads(io), afio_errors(io),
           afio_fallbacks(io), afio_is_direct(io));

    /* ---- cancel ------------------------------------------------------- */
    {
        int s1 = afio_submit(io, off, CHUNK);
        int s2 = afio_submit(io, off + CHUNK, CHUNK);
        int s3 = afio_submit(io, off + 2 * CHUNK, CHUNK);
        afio_cancel(io);
        int slot;
        void *p;
        size_t n;
        int w = afio_wait(io, &slot, &p, &n);
        printf("cancel: submits %d %d %d, wait=%d (%s)\n", s1, s2, s3, w,
               afio_strerror(io));
        if (w != -1 || afio_errno(io) != ECANCELED) failures++;
    }
    afio_close(io);

    /* ---- buffered path ------------------------------------------------ */
    {
        afio_t *bio = afio_open(path, CHUNK, AFIO_NO_DIRECT);
        if (!bio) {
            fprintf(stderr, "buffered afio_open: %s\n", strerror(errno));
            failures++;
        } else {
            int bs = afio_submit(bio, off, CHUNK);
            int slot = -1;
            void *p;
            size_t n;
            if (bs < 0) {
                fprintf(stderr, "buffered submit: %s\n", afio_strerror(bio));
                failures++;
            } else if (afio_wait(bio, &slot, &p, &n) != 0) {
                fprintf(stderr, "buffered read: %s\n", afio_strerror(bio));
                failures++;
            } else {
                if (n != CHUNK || memcmp(p, ref, CHUNK) != 0) {
                    fprintf(stderr, "buffered read mismatch\n");
                    failures++;
                } else {
                    printf("buffered path: %u KiB match, direct=%d\n",
                           CHUNK >> 10, afio_is_direct(bio));
                }
                afio_release(bio, slot);
            }
            afio_close(bio);
        }
    }

    /* ---- file-boundary and range validation --------------------------- */
    {
        char path[] = "tools/out/test/async-io-empty-XXXXXX";
        int tfd = mkstemp(path);
        if (tfd < 0) {
            fprintf(stderr, "empty-file mkstemp: %s\n", strerror(errno));
            failures++;
        } else {
            close(tfd);
            afio_t *empty = afio_open(path, 4096, AFIO_NO_DIRECT);
            if (!empty) {
                fprintf(stderr, "empty afio_open: %s\n", strerror(errno));
                failures++;
            } else {
                if (afio_submit(empty, 0, 1) != -1 || afio_errno(empty) != EIO) {
                    fprintf(stderr, "empty-file read was not rejected\n");
                    failures++;
                }
                afio_close(empty);
            }
            unlink(path);
        }
    }
    {
        char path[] = "tools/out/test/async-io-bound-XXXXXX";
        unsigned char tiny[16];
        for (size_t i = 0; i < sizeof(tiny); i++) tiny[i] = (unsigned char)(i + 1);
        int tfd = mkstemp(path);
        if (tfd < 0 || write(tfd, tiny, sizeof(tiny)) != (ssize_t)sizeof(tiny)) {
            fprintf(stderr, "boundary file creation failed\n");
            if (tfd >= 0) close(tfd);
            failures++;
        } else {
            close(tfd);
            afio_t *bounds = afio_open(path, 4096, AFIO_NO_DIRECT);
            if (!bounds) {
                fprintf(stderr, "boundary afio_open: %s\n", strerror(errno));
                failures++;
            } else {
                int s = afio_submit(bounds, 0, sizeof(tiny));
                int slot = -1;
                void *p = NULL;
                size_t n = 0;
                if (s < 0 || afio_wait(bounds, &slot, &p, &n) != 0 ||
                    n != sizeof(tiny) || memcmp(p, tiny, sizeof(tiny)) != 0) {
                    fprintf(stderr, "exact-EOF read failed\n");
                    failures++;
                } else {
                    afio_release(bounds, slot);
                }
                if (afio_submit(bounds, sizeof(tiny), 1) != -1 ||
                    afio_errno(bounds) != EIO) {
                    fprintf(stderr, "past-EOF read was not rejected\n");
                    failures++;
                }
                if (afio_submit(bounds, UINT64_MAX, 4096) != -1) {
                    fprintf(stderr, "overflowing file range was not rejected\n");
                    failures++;
                }
                afio_close(bounds);
            }
            unlink(path);
        }
    }

    free(ref);
    close(fd);
    printf("%s (%d failure%s)\n", failures ? "FAIL" : "PASS", failures,
           failures == 1 ? "" : "s");
    return failures ? 2 : 0;
}
