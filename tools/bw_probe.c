/* bw_probe.c - sustained DRAM read bandwidth vs thread count (NEON loads,
 * 512 MiB buffer, best of 5). Build: clang -O3 -march=armv8.2-a -pthread
 *   tools/bw_probe.c -o tools/bw_probe */
#include <arm_neon.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
typedef struct { const float *p; size_t n; float out; } job;
static void *rd(void *a) {
    job *j = a; float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    for (size_t i = 0; i < j->n; i += 16) {
        s0 = vaddq_f32(s0, vld1q_f32(j->p + i)); s1 = vaddq_f32(s1, vld1q_f32(j->p + i + 4));
        s2 = vaddq_f32(s2, vld1q_f32(j->p + i + 8)); s3 = vaddq_f32(s3, vld1q_f32(j->p + i + 12));
    }
    j->out = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    return NULL;
}
int main(void) {
    size_t bytes = (size_t)512 << 20, n = bytes / 4;
    float *buf; if (posix_memalign((void **)&buf, 64, bytes)) return 1; memset(buf, 1, bytes);
    for (int nt = 1; nt <= 8; nt++) {
        double best = 1e9;
        for (int it = 0; it < 5; it++) {
            pthread_t th[8]; job jb[8]; size_t per = (n / nt) & ~(size_t)15;
            double t0 = now();
            for (int i = 0; i < nt; i++) { jb[i] = (job){ buf + i * per, per, 0 }; pthread_create(&th[i], 0, rd, &jb[i]); }
            for (int i = 0; i < nt; i++) pthread_join(th[i], 0);
            double dt = now() - t0; if (dt < best) best = dt;
        }
        printf("threads %d: %.1f GB/s\n", nt, bytes / best / 1e9);
    }
    return 0;
}
