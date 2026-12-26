/* ufs_probe.c - random O_DIRECT read throughput vs thread count (queue depth)
 * on a large file, e.g. the model GGUF. Usage: ufs_probe <file> [kb] [reads/thread]
 * Build: clang -O2 -pthread tools/ufs_probe.c -o tools/ufs_probe */
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int fd; static size_t blk; static off_t fsz; static int nreads;
static void *th(void *a) {
    unsigned seed = (unsigned)(size_t)a * 2654435761u + 12345;
    void *buf; if (posix_memalign(&buf, 4096, blk)) return NULL;
    for (int i = 0; i < nreads; i++) {
        seed = seed * 1103515245u + 12345u;
        off_t o = ((off_t)(((uint64_t)seed << 16) % (uint64_t)(fsz - blk))) & ~(off_t)4095;
        if (pread(fd, buf, blk, o) < 0) { perror("pread"); break; }
    }
    free(buf); return NULL;
}
int main(int argc, char **argv) {
    if (argc < 2) return 1;
    blk = (size_t)(argc > 2 ? atoi(argv[2]) : 256) * 1024;
    nreads = argc > 3 ? atoi(argv[3]) : 200;
    fd = open(argv[1], O_RDONLY | O_DIRECT);
    if (fd < 0) { perror("open"); return 1; }
    struct stat st; fstat(fd, &st); fsz = st.st_size;
    int qs[] = { 1, 2, 4, 8, 16 };
    for (int qi = 0; qi < 5; qi++) {
        int q = qs[qi]; pthread_t t[16];
        double t0 = now();
        for (int i = 0; i < q; i++) pthread_create(&t[i], 0, th, (void *)(size_t)(i + 1 + qi * 100));
        for (int i = 0; i < q; i++) pthread_join(t[i], 0);
        double dt = now() - t0;
        double gb = (double)q * nreads * blk / 1e9;
        printf("qd %2d: %.2f GB/s  %.3f ms/read avg latency\n", q, gb / dt, dt * 1e3 * q / ((double)q * nreads));
    }
    return 0;
}
