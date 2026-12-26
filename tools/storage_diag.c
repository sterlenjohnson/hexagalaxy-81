/* storage_diag.c - raw UFS read ceiling on the real GGUF file (directive
 * 4a), plus a compute-only section to decompose the profiler's "residual".
 *
 * Matrix: mode {buffered pread, O_DIRECT 4096-aligned} x chunk {256K,1M,2M}
 * x workers {1,2,4,8} x pattern {offset-sorted, random}.
 * Logs: read_ahead_kb for the file's block device, MemAvailable, VmRSS,
 * pswpin/pswpout delta, ru_majflt delta.
 *
 * Compute-only section (--compute, links src/quant.c on resident data):
 *   - Q4_K head shape 248320x2048 (pure matvec compute, single thread)
 *   - IQ1_S expert shape 512x2048 and IQ2_XXS down shape 2048x512
 *   - f32 dot-only rate (ns/elem)
 *
 * Build: clang -O3 -march=armv8.2-a+fp16+dotprod+i8mm -funroll-loops -Isrc \
 *            -pthread -lm tools/storage_diag.c src/quant.c -o tools/storage_diag
 * Run:   tools/storage_diag [file.gguf] [--compute] [total_mb_per_combo]
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <pthread.h>
#include <time.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include "quant.h"

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

struct wjob {
    int fd;
    int direct;
    size_t chunk;
    uint64_t file_size, total_bytes;
    int sorted;
    int wid;
    uint64_t rot;          /* per-combo base rotation (page-cache bias) */
    void *buf;             /* chunk-sized, 4096-aligned */
    uint64_t *offs;        /* per-request offsets (random mode) */
    double t;
};

static void *worker(void *arg) {
    struct wjob *j = (struct wjob *)arg;
    size_t nreq = (size_t)(j->total_bytes / j->chunk);
    uint64_t region = (j->file_size > j->total_bytes)
                    ? (j->file_size - j->total_bytes) : 0;
    uint64_t base = region
                  ? ((region * (uint64_t)j->wid + j->rot) % (region + 1)) & ~(uint64_t)4095
                  : 0;
    double t0 = now_sec();
    for (size_t i = 0; i < nreq; i++) {
        uint64_t off;
        if (j->sorted) {
            off = base + (uint64_t)i * j->chunk;
            if (off + j->chunk > j->file_size) off = 0;
        } else {
            off = j->offs[i] & ~(uint64_t)4095;
            if (off + j->chunk > j->file_size) off = 0;
        }
        ssize_t got = pread(j->fd, j->buf, j->chunk, (off_t)off);
        if (got < (ssize_t)j->chunk) { fprintf(stderr, "short read %zd\n", got); break; }
    }
    j->t = now_sec() - t0;
    return NULL;
}

static uint64_t meminfo_kb(const char *key) {
    FILE *f = fopen("/proc/meminfo", "r");
    char line[256];
    uint64_t v = 0;
    if (!f) return 0;
    while (fgets(line, sizeof(line), f))
        if (!strncmp(line, key, strlen(key))) { v = strtoull(line + strlen(key), NULL, 10); break; }
    fclose(f);
    return v;
}

static uint64_t vmstat_val(const char *key) {
    FILE *f = fopen("/proc/vmstat", "r");
    char line[128];
    uint64_t v = 0;
    if (!f) return 0;
    while (fgets(line, sizeof(line), f)) {
        size_t klen = strlen(key);
        if (!strncmp(line, key, klen) && line[klen] == ' ') { v = strtoull(line + klen + 1, NULL, 10); break; }
    }
    fclose(f);
    return v;
}

/* dev_t major/minor without sysmacros.h dependency (Linux encoding) */
#define MY_MAJOR(dev) ((unsigned)(((dev) & 0x00000fff00u) >> 8) | \
                       ((unsigned)(((dev) & ~0xfffUL) >> 32)))
#define MY_MINOR(dev) (((dev) & 0xffu) | (((dev) & 0xfff00000u) >> 12))

static void read_ahead_for(const char *path) {
    struct stat st;
    if (stat(path, &st) != 0) return;
    char p[128];
    snprintf(p, sizeof(p), "/sys/dev/block/%u:%u/queue/read_ahead_kb",
             MY_MAJOR((unsigned long long)st.st_dev), MY_MINOR((unsigned long long)st.st_dev));
    FILE *f = fopen(p, "r");
    if (f) {
        char v[32] = {0};
        if (fgets(v, sizeof(v), f)) printf("read_ahead_kb (%s): %s", p, v);
        fclose(f);
    } else {
        printf("read_ahead_kb: %s not found\n", p);
    }
}

struct combo { const char *mode; size_t chunk; int workers; const char *pattern; };

static double run_combo(const char *path, int fd_base, struct combo c,
                        size_t total_mb, int combo_idx) {
    size_t total = total_mb << 20;
    struct stat st;
    if (stat(path, &st) != 0) { perror("stat"); exit(1); }
    int flags = O_RDONLY | (c.mode[0] == 'O' ? O_DIRECT : 0);
    int fd = open(path, flags);
    if (fd < 0 && (flags & O_DIRECT)) {
        fprintf(stderr, "O_DIRECT open failed (%s) - falling back to buffered\n",
                strerror(errno));
        fd = open(path, O_RDONLY);
    }
    if (fd < 0) { perror("open"); exit(1); }
    (void)fd_base;

    pthread_t th[8];
    struct wjob jobs[8];
    memset(jobs, 0, sizeof(jobs));
    size_t per = total / c.workers;
    for (int w = 0; w < c.workers; w++) {
        jobs[w].fd = fd;
        jobs[w].direct = (flags & O_DIRECT) ? 1 : 0;
        jobs[w].chunk = c.chunk;
        jobs[w].file_size = (uint64_t)st.st_size;
        jobs[w].total_bytes = per;
        jobs[w].sorted = (c.pattern[0] == 's');
        jobs[w].wid = w;
        if (posix_memalign(&jobs[w].buf, 4096, c.chunk) != 0) { perror("memalign"); exit(1); }
        if (!jobs[w].sorted) {
            jobs[w].offs = calloc(per / c.chunk, sizeof(uint64_t));
            uint32_t s = 0x9e3779b9u + (uint32_t)w * 2654435761u;
            for (size_t i = 0; i < per / c.chunk; i++) {
                s = s * 1664525u + 1013904223u;
                jobs[w].offs[i] = (uint64_t)(s >> 8) << 12;
                if (jobs[w].offs[i] + c.chunk > (uint64_t)st.st_size)
                    jobs[w].offs[i] = ((uint64_t)(s >> 8) % ((uint64_t)st.st_size - c.chunk)) & ~(uint64_t)4095;
            }
        }
    }
    /* rotation: shift each combo's windows by a deterministic offset to
     * reduce page-cache reuse bias between combos */
    uint64_t rot = ((uint64_t)combo_idx * 7919u) << 20;
    for (int w = 0; w < c.workers; w++) jobs[w].rot = rot;

    double t0 = now_sec();
    for (int w = 0; w < c.workers; w++) pthread_create(&th[w], NULL, worker, &jobs[w]);
    for (int w = 0; w < c.workers; w++) pthread_join(th[w], NULL);
    double dt = now_sec() - t0;

    double mbs = (double)total / dt / 1e6;
    printf("%-9s %-5zuK w%d %-7s %8.2f MB/s  (%.3f s)\n",
           c.mode, c.chunk >> 10, c.workers, c.pattern, mbs, dt);
    for (int w = 0; w < c.workers; w++) {
        free(jobs[w].buf);
        free(jobs[w].offs);
    }
    close(fd);
    return mbs;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1]
        : "/data/data/com.termux/files/home/models/qwen4/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf";
    int compute = (argc > 2 && !strcmp(argv[2], "--compute"));
    size_t total_mb = (argc > 3) ? (size_t)atoi(argv[3]) : 512;
    if (compute) {
        /* ---- compute-only section (resident data, quant.c kernels) ---- */
        struct { uint32_t type; const char *name; uint64_t n_in, n_out; } shapes[] = {
            { Q4_T_Q4_K, "head Q4_K 248320x2048", 2048, 248320 },
            { Q4_T_IQ1_S, "expert gate/up IQ1_S 512x2048", 2048, 512 },
            { Q4_T_IQ2_XXS, "expert down IQ2_XXS 2048x512", 512, 2048 },
            { Q4_T_Q5_K, "shared Q5_K 512x2048", 2048, 512 },
        };
        for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
            size_t rb = q4_row_bytes(shapes[s].type, shapes[s].n_in);
            uint8_t *w = malloc(rb * shapes[s].n_out);
            float *x = calloc(shapes[s].n_in, 4), *y = malloc(shapes[s].n_out * 4);
            if (!w || !x || !y) { printf("alloc fail\n"); return 1; }
            for (size_t i = 0; i < rb * shapes[s].n_out; i++) w[i] = (uint8_t)(i * 31 + 7);
            double t0 = now_sec();
            int reps = shapes[s].n_out > 100000 ? 3 : 40;
            for (int r = 0; r < reps; r++)
                q4_matvec(shapes[s].type, w, shapes[s].n_in, shapes[s].n_out, x, y);
            double dt = (now_sec() - t0) / reps;
            printf("compute %-30s %8.2f ms/call (single-thread, resident)\n",
                   shapes[s].name, dt * 1e3);
            free(w); free(x); free(y);
        }
        /* f32 dot-only rate */
        {
            const uint64_t n = 2048;
            float *a = malloc(4 * n), *b = malloc(4 * n);
            for (uint64_t i = 0; i < n; i++) { a[i] = (float)(i & 63) * 0.01f; b[i] = (float)(i & 31) * 0.02f; }
            double t0 = now_sec();
            float acc = 0;
            for (int r = 0; r < 20000; r++) acc += q4_dot_row(Q4_T_F32, a, b, n);
            double dt = now_sec() - t0;
            printf("compute f32 dot-only: %.3f ns/elem (%.2f GMAC/s 1T) sink=%g\n",
                   dt * 1e9 / (20000.0 * n), 20000.0 * n / dt / 1e9, (double)acc);
        }
        return 0;
    }
    /* ---- storage matrix ---- */
    struct stat st0;
    if (stat(path, &st0) != 0) { perror("stat"); return 1; }
    printf("file: %s (%.2f GB)\n", path, (double)st0.st_size / 1e9);
    read_ahead_for(path);
    uint64_t pswin0 = vmstat_val("pswpin"), pswout0 = vmstat_val("pswpout");
    struct rusage ru0, ru1;
    getrusage(RUSAGE_SELF, &ru0);
    printf("MemAvailable before: %llu kB\n",
           (unsigned long long)meminfo_kb("MemAvailable:"));

    int idx = 0;
    static const size_t chunks[] = { 256u << 10, 1u << 20, 2u << 20 };
    /* phase A: single worker, mode x chunk x pattern */
    for (int m = 0; m < 2; m++)
        for (size_t ci = 0; ci < 3; ci++)
            for (int p = 0; p < 2; p++) {
                struct combo c = { m == 0 ? "buffered" : "O_DIRECT", chunks[ci], 1,
                                   p == 0 ? "sorted" : "random" };
                run_combo(path, 0, c, total_mb, idx++);
            }
    /* phase B: worker sweep at 1MB, both modes, sorted+random */
    for (int m = 0; m < 2; m++)
        for (int w = 1; w <= 8; w *= 2)
            for (int p = 0; p < 2; p++) {
                struct combo c = { m == 0 ? "buffered" : "O_DIRECT", 1u << 20, w,
                                   p == 0 ? "sorted" : "random" };
                run_combo(path, 0, c, total_mb, idx++);
            }

    getrusage(RUSAGE_SELF, &ru1);
    printf("--- system deltas over the whole matrix ---\n");
    printf("ru_majflt delta: %ld  ru_minflt delta: %ld\n",
           (long)(ru1.ru_majflt - ru0.ru_majflt), (long)(ru1.ru_minflt - ru0.ru_minflt));
    printf("pswpin delta: %llu  pswpout delta: %llu\n",
           (unsigned long long)(vmstat_val("pswpin") - pswin0),
           (unsigned long long)(vmstat_val("pswpout") - pswout0));
    printf("MemAvailable after: %llu kB\n",
           (unsigned long long)meminfo_kb("MemAvailable:"));
    return 0;
}
