/* mailbox_host.c - round-trip latency of a persistent NPU worker (stream_skel
 * method 3) polled through shared rpcmem, vs one FastRPC call per job.
 * usage: mailbox_host [n=1024] */
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef struct { void *pv; size_t nLen; } remote_buf;
typedef union { remote_buf buf; uint32_t h; } remote_arg;
#define MAKE_SC(m, i, o) ((((uint32_t)(m)) & 0x1fu) << 24 | (((uint32_t)(i)) & 0xffu) << 16 | (((uint32_t)(o)) & 0xffu) << 8)
struct rpc_unsigned_module { int domain; int enable; };
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int (*rinv)(uint64_t, uint32_t, remote_arg *); static uint64_t hd; static remote_arg A[3]; static int irc = -999;
static void *inv_thread(void *u) { (void) u; irc = rinv(hd, MAKE_SC(3, 3, 0), A); return NULL; }
static inline void flush(volatile void *p) { __asm__ volatile("dc civac, %0" :: "r"(p) : "memory"); __asm__ volatile("dsb sy" ::: "memory"); }
static int cmp(const void *a, const void *b) { double x = *(const double *) a, y = *(const double *) b; return x < y ? -1 : x > y; }
int main(int argc, char **argv) {
    uint32_t n = argc > 1 ? atoi(argv[1]) : 1024;
    void *lib = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    int (*rsc)(uint32_t, void *, uint32_t) = dlsym(lib, "remote_session_control");
    int (*ropen)(const char *, uint64_t *) = dlsym(lib, "remote_handle64_open");
    rinv = dlsym(lib, "remote_handle64_invoke");
    void *(*ralloc)(int, uint32_t, int) = dlsym(lib, "rpcmem_alloc");
    struct rpc_unsigned_module um = { 3, 1 };
    if (rsc(2, &um, sizeof um)) { fprintf(stderr, "unsigned PD failed\n"); return 1; }
    if (ropen("file://libf8stream_skel.so?f8stream_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0", &hd) || !hd) { fprintf(stderr, "open failed\n"); return 1; }
    size_t wb = 64u << 20;
    int8_t *w = ralloc(25, 1, (int) wb), *x = ralloc(25, 1, n);
    volatile uint32_t *mb = ralloc(25, 1, 4096);
    for (size_t i = 0; i < wb; i++) w[i] = (int8_t) (i * 2654435761u >> 24);
    for (uint32_t i = 0; i < n; i++) x[i] = (int8_t) (i * 37 + 11);
    memset((void *) mb, 0, 4096);
    A[0].buf.pv = w; A[0].buf.nLen = wb; A[1].buf.pv = x; A[1].buf.nLen = n; A[2].buf.pv = (void *) mb; A[2].buf.nLen = 4096;
    pthread_t th; pthread_create(&th, NULL, inv_thread, NULL);
    /* wait for the worker to come up: first job must complete */
    uint32_t seq = 0;
    double t0 = now();
    mb[1] = 0; mb[2] = 1; mb[0] = ++seq; flush(mb);
    while (__atomic_load_n(&mb[16], __ATOMIC_ACQUIRE) != seq) { flush(&mb[16]); if (now() - t0 > 10) { fprintf(stderr, "worker never answered (irc=%d)\n", irc); return 1; } }
    printf("worker up after %.1f ms\n", (now() - t0) * 1e3);
    struct { const char *nm; uint32_t kb, thr; } cases[] = { { "empty job", 0, 1 }, { "64 KB matvec, 1 thr", 64, 1 }, { "1 MB matvec, 6 thr", 1024, 6 }, { "4 MB matvec, 6 thr", 4096, 6 } };
    for (int c = 0; c < 4; c++) {
        double lat[2000]; int N = 2000;
        for (int i = 0; i < N; i++) {
            mb[1] = (uint32_t) ((size_t) cases[c].kb * 1024 / n); mb[2] = cases[c].thr;
            double a = now(); mb[0] = ++seq; flush(mb);
            while (__atomic_load_n(&mb[16], __ATOMIC_ACQUIRE) != seq) flush(&mb[16]);
            lat[i] = now() - a;
        }
        qsort(lat, N, sizeof lat[0], cmp);
        printf("mailbox %-22s median %7.1f us  p10 %7.1f  p90 %7.1f\n", cases[c].nm, lat[N / 2] * 1e6, lat[N / 10] * 1e6, lat[N * 9 / 10] * 1e6);
    }
    int32_t chk = 0; for (uint32_t j = 0; j < n; j++) chk += w[j] * x[j];
    printf("row0 check: dsp %d cpu %d %s\n", (int32_t) mb[18], chk, (int32_t) mb[18] == chk ? "ok" : "BAD");
    mb[3] = 1; flush(mb); pthread_join(th, NULL);
    printf("invoke rc=%d, jobs served %u\n", irc, mb[17]);
    return 0;
}
