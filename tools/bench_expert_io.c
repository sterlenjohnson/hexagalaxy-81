/* bench_expert_io.c - does interleaving one expert's gate|up|down into one
 * contiguous blob make expert reads faster than the GGUF layout?
 *
 * The engine reads a missed expert from the model file as separate preads
 * into its afio buffers (gate and up are adjacent in the GGUF; down lives
 * gigabytes away). A repacked format could store gate|up|down contiguously
 * per expert. This measures the I/O side of that idea on scratch files with
 * the real per-expert sizes (IQ1_S gate/up 200 KiB each, IQ2_XXS down
 * 264 KiB):
 *   arm A (scattered): pread gate, pread up (adjacent), pread down (far)
 *   arm B (packed):    one pread of the expert's whole 660 KiB
 * Page cache is dropped between rounds (POSIX_FADV_DONTNEED) so every round
 * is served from UFS, like a real cache miss.
 *
 * Build: clang -O2 tools/bench_expert_io.c -o bench_expert_io
 * Run:   bench_expert_io <scratch-dir> [rounds] [threads] */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <pthread.h>
#include <sys/stat.h>

#define GATE_SZ 204800u
#define UP_SZ   204800u
#define DOWN_SZ 270336u
#define EXP_SZ  (GATE_SZ + UP_SZ + DOWN_SZ)
#define NEXP    64
#define GAP     (16u << 20)
#define DOWN_BASE ((off_t) NEXP * (GATE_SZ + UP_SZ) + GAP)
#define SCAT_SIZE (DOWN_BASE + (off_t) NEXP * DOWN_SZ)
#define PACK_STRIDE (((EXP_SZ) + 4095u) & ~4095u)
#define PACK_SIZE ((off_t) NEXP * PACK_STRIDE)

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double) t.tv_sec + (double) t.tv_nsec * 1e-9;
}

static volatile unsigned sink;

static void fill(int fd, off_t size) {
    static unsigned char buf[1u << 20];
    unsigned x = 12345;
    off_t off = 0;
    while (off < size) {
        size_t n = size - off < (off_t) sizeof(buf) ? (size_t)(size - off) : sizeof(buf);
        for (size_t i = 0; i < n; i++) { x = x * 1664525u + 1013904223u; buf[i] = (unsigned char)(x >> 24); }
        if (pwrite(fd, buf, n, off) != (ssize_t) n) { perror("pwrite"); exit(1); }
        off += (off_t) n;
    }
    fsync(fd);
}

static int open_scratch(const char *path, off_t size) {
    int fd = open(path, O_RDWR | O_CREAT, 0600);
    if (fd < 0) { perror(path); exit(1); }
    struct stat st;
    fstat(fd, &st);
    if (st.st_size != size) { ftruncate(fd, 0); fill(fd, size); }
    return fd;
}

static void *scat_thread(void *a) {
    int fd = *(int *) a;
    unsigned char *buf = NULL; posix_memalign((void **) &buf, 4096, EXP_SZ);
    unsigned s = 0;
    for (int e = 0; e < NEXP; e++) {
        off_t g = (off_t) e * (GATE_SZ + UP_SZ);
        if (pread(fd, buf, GATE_SZ, g) != (ssize_t) GATE_SZ) { perror("pread g"); exit(1); }
        if (pread(fd, buf, UP_SZ, g + GATE_SZ) != (ssize_t) UP_SZ) { perror("pread u"); exit(1); }
        if (pread(fd, buf, DOWN_SZ, DOWN_BASE + (off_t) e * DOWN_SZ) != (ssize_t) DOWN_SZ) { perror("pread d"); exit(1); }
        s += buf[(size_t) e * 977 % EXP_SZ];
    }
    sink += s;
    free(buf);
    return NULL;
}

static int g_chunks = 1;   /* split each expert read into this many preads */

static void *pack_thread(void *a) {
    int fd = *(int *) a;
    unsigned char *buf = NULL; posix_memalign((void **) &buf, 4096, EXP_SZ);
    unsigned s = 0;
    for (int e = 0; e < NEXP; e++) {
        for (int q = 0; q < g_chunks; q++) {
            size_t off = (size_t) EXP_SZ * (size_t) q / (size_t) g_chunks;
            size_t len = (size_t) EXP_SZ * (size_t) (q + 1) / (size_t) g_chunks - off;
            if (pread(fd, buf + off, len, (off_t) e * PACK_STRIDE + (off_t) off) != (ssize_t) len) { perror("pread p"); exit(1); }
        }
        s += buf[(size_t) e * 977 % EXP_SZ];
    }
    sink += s;
    free(buf);
    return NULL;
}

static double run(void *(*fn)(void *), int fd, int threads) {
    pthread_t th[8];
    double t0 = now();
    if (threads <= 1) { fn(&fd); return now() - t0; }
    for (int i = 0; i < threads; i++) pthread_create(&th[i], NULL, fn, &fd);
    for (int i = 0; i < threads; i++) pthread_join(th[i], NULL);
    return now() - t0;
}

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : ".";
    int rounds = argc > 2 ? atoi(argv[2]) : 8;
    int threads = argc > 3 ? atoi(argv[3]) : 1;
    if (argc > 4) g_chunks = atoi(argv[4]) > 0 ? atoi(argv[4]) : 1;
    char ps[512], ss[512];
    snprintf(ps, sizeof ps, "%s/pack.bin", dir);
    snprintf(ss, sizeof ss, "%s/scat.bin", dir);
    int fp = open_scratch(ps, PACK_SIZE);
    int fs = open_scratch(ss, SCAT_SIZE);
    double ta = 0, tb = 0;
    for (int r = 0; r < rounds; r++) {
        posix_fadvise(fp, 0, 0, POSIX_FADV_DONTNEED);
        posix_fadvise(fs, 0, 0, POSIX_FADV_DONTNEED);
        double a, b;
        if (r % 2 == 0) { a = run(scat_thread, fs, threads); b = run(pack_thread, fp, threads); }
        else            { b = run(pack_thread, fp, threads); a = run(scat_thread, fs, threads); }
        ta += a; tb += b;
        printf("round %d: scattered %6.1f MB/s   packed %6.1f MB/s   (%.2fx)\n",
               r + 1, (double) NEXP * EXP_SZ / a / 1e6, (double) NEXP * EXP_SZ / b / 1e6,
               a / b);
        fflush(stdout);
    }
    printf("mean: scattered %.1f MB/s, packed %.1f MB/s -> %.2fx (threads %d)\n",
           (double) rounds * NEXP * EXP_SZ / ta / 1e6,
           (double) rounds * NEXP * EXP_SZ / tb / 1e6, ta / tb, threads);
    printf("sink %u\n", sink);
    return 0;
}
