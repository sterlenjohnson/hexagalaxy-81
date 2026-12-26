/*
 * bench_ple_gather.c - per-token Engram/PLE row gather cost: mmap page-fault
 * (current engine path) vs O_DIRECT pread (serial and parallel).
 *
 * Each "token" gathers 16 random 72-byte rows (IQ4_NL, 128 wide) from the
 * sidecar file, the same shape ple_layer() reads. Random rows are fresh each
 * token, so the page cache rarely helps (matching real traffic: 11.5 GB table).
 *
 *   clang -O2 -pthread -o tools/bench_ple_gather tools/bench_ple_gather.c
 *   tools/bench_ple_gather ~/models/qwen4/Qwen4-35B-A3B-engram-IQ4_NL.gguf [tokens]
 */
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define ROWS 16
#define ROWB 72

static double now_ms(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}
static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint64_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

typedef struct { int fd; uint64_t off; uint8_t *buf; volatile uint32_t sum; } job;
static void *rd(void *p) {
    job *j = p;
    uint64_t a = j->off & ~4095ull;
    size_t len = ((j->off + ROWB + 4095) & ~4095ull) - a;
    if (pread(j->fd, j->buf, len, (off_t) a) < (ssize_t)(j->off - a + ROWB)) { perror("pread"); }
    uint32_t s = 0; for (int i = 0; i < ROWB; i++) s += j->buf[j->off - a + i];
    j->sum = s;
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s file [tokens]\n", argv[0]); return 1; }
    int ntok = argc > 2 ? atoi(argv[2]) : 64;
    int fd = open(argv[1], O_RDONLY);
    int dfd = open(argv[1], O_RDONLY | O_DIRECT);
    if (fd < 0 || dfd < 0) { perror("open"); return 1; }
    struct stat st; fstat(fd, &st);
    uint64_t lo = 64ull << 20, span = (uint64_t) st.st_size - lo - 8192;
    uint8_t *map = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { perror("mmap"); return 1; }
    uint8_t *bufs[ROWS];
    for (int i = 0; i < ROWS; i++) if (posix_memalign((void **)&bufs[i], 4096, 8192)) return 1;

    volatile uint32_t sink = 0;
    double t_map = 0, t_ser = 0, t_par = 0;
    for (int t = 0; t < ntok; t++) {
        uint64_t off[ROWS];
        /* A: mmap fault + MADV_DONTNEED (engine default policy) */
        for (int i = 0; i < ROWS; i++) off[i] = lo + (rnd() % span) / ROWB * ROWB;
        double a = now_ms();
        for (int i = 0; i < ROWS; i++) {
            const uint8_t *s = map + off[i]; uint32_t x = 0;
            for (int k = 0; k < ROWB; k++) x += s[k];
            sink += x;
            uintptr_t pg = (uintptr_t) s & ~4095ull;
            madvise((void *) pg, ((uintptr_t) s + ROWB + 4095 - pg) & ~4095ull, MADV_DONTNEED);
        }
        t_map += now_ms() - a;

        /* B: serial O_DIRECT pread */
        for (int i = 0; i < ROWS; i++) off[i] = lo + (rnd() % span) / ROWB * ROWB;
        a = now_ms();
        for (int i = 0; i < ROWS; i++) { job j = { dfd, off[i], bufs[i], 0 }; rd(&j); sink += j.sum; }
        t_ser += now_ms() - a;

        /* C: 16 concurrent O_DIRECT preads (one thread each; queue depth 16) */
        for (int i = 0; i < ROWS; i++) off[i] = lo + (rnd() % span) / ROWB * ROWB;
        a = now_ms();
        pthread_t th[ROWS]; job js[ROWS];
        for (int i = 0; i < ROWS; i++) { js[i] = (job){ dfd, off[i], bufs[i], 0 }; pthread_create(&th[i], NULL, rd, &js[i]); }
        for (int i = 0; i < ROWS; i++) { pthread_join(th[i], NULL); sink += js[i].sum; }
        t_par += now_ms() - a;
    }
    printf("per token (%d rows x %d B), %d tokens:\n", ROWS, ROWB, ntok);
    printf("  mmap fault + DONTNEED : %7.3f ms\n", t_map / ntok);
    printf("  O_DIRECT pread serial : %7.3f ms\n", t_ser / ntok);
    printf("  O_DIRECT pread x16 par: %7.3f ms\n", t_par / ntok);
    printf("(sink %u)\n", sink);
    return 0;
}
