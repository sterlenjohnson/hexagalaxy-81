/* stream_host.c - drives stream_skel.c method 2 (NPU int8 weight streaming).
 * usage: stream_host [MB=512] [n=1024] [reps=8] [secs=0]
 * Prints DSP-side GB/s for threads x mode, checks results vs CPU, and with
 * secs>0 runs a sustained loop (threads=6, best mode) for the thermal test,
 * printing tok/s-equivalent for a 0.6 GB/token model every second. */
#include <dlfcn.h>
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

int main(int argc, char **argv) {
    size_t mb = argc > 1 ? atoi(argv[1]) : 512;
    uint32_t n = argc > 2 ? atoi(argv[2]) : 1024;
    uint32_t reps = argc > 3 ? atoi(argv[3]) : 8;
    double secs = argc > 4 ? atof(argv[4]) : 0;
    void *lib = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    int (*rsc)(uint32_t, void *, uint32_t) = dlsym(lib, "remote_session_control");
    int (*ropen)(const char *, uint64_t *) = dlsym(lib, "remote_handle64_open");
    int (*rclose)(uint64_t) = dlsym(lib, "remote_handle64_close");
    int (*rinv)(uint64_t, uint32_t, remote_arg *) = dlsym(lib, "remote_handle64_invoke");
    void *(*ralloc)(int, uint32_t, int) = dlsym(lib, "rpcmem_alloc");
    if (!rsc || !ropen || !rinv || !ralloc) { fprintf(stderr, "missing symbols\n"); return 1; }
    struct rpc_unsigned_module um = { 3, 1 };
    if (rsc(2, &um, sizeof um)) { fprintf(stderr, "unsigned PD failed\n"); return 1; }
    uint64_t hd = 0;
    if (ropen("file://libf8stream_skel.so?f8stream_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0", &hd) || !hd) {
        fprintf(stderr, "open failed\n"); return 1;
    }
    size_t wb = mb << 20; wb -= wb % n;
    int8_t *w = NULL;
    while (!w && wb >= (64u << 20)) { w = ralloc(25, 1, (int) wb); if (!w) wb /= 2; }
    if (!w) { fprintf(stderr, "rpcmem_alloc failed\n"); return 1; }
    uint32_t rows = (uint32_t) (wb / n);
    int8_t *x = ralloc(25, 1, n);
    int32_t *y = ralloc(25, 1, (int) ((rows + 8) * 4));
    uint32_t *prm = ralloc(25, 1, 16);
    uint64_t s = 0x9E3779B97F4A7C15ull;
    for (size_t i = 0; i < wb; i += 8) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; memcpy(w + i, &s, 8); }
    for (uint32_t i = 0; i < n; i++) x[i] = (int8_t) (i * 37 + 11);
    printf("weights %.0f MB in rpcmem, n=%u rows=%u reps=%u\n", wb / 1048576.0, n, rows, reps);
    remote_arg a[4];
    a[0].buf.pv = w; a[0].buf.nLen = wb; a[1].buf.pv = x; a[1].buf.nLen = n;
    a[2].buf.pv = prm; a[2].buf.nLen = 16; a[3].buf.pv = y; a[3].buf.nLen = (size_t) (rows + 8) * 4;
    uint32_t *st = (uint32_t *) (y + rows);
    const char *mname[] = { "direct", "l2fetch", "vtcm" };
    int threads[] = { 1, 2, 4, 6 };
    double best = 0; int bm = 0;
    for (int m = 0; m < 3; m++) for (int ti = 0; ti < 4; ti++) {
        prm[0] = threads[ti]; prm[1] = 1; prm[2] = m; prm[3] = 1;
        rinv(hd, MAKE_SC(2, 3, 1), a);                    /* warm + vote */
        prm[1] = reps;
        double t0 = now();
        int rc = rinv(hd, MAKE_SC(2, 3, 1), a);
        double t1 = now();
        double dsp = st[0] / 19.2e6;
        double gbs = (double) wb * reps / dsp / 1e9;
        int bad = 0;
        for (uint32_t r = 0; r < rows; r += rows / 64 + 1) {
            int32_t acc = 0; for (uint32_t j = 0; j < n; j++) acc += w[(size_t) r * n + j] * x[j];
            if (acc != y[r]) bad++;
        }
        printf("%-8s thr=%d(%u) rc=%d  dsp %.1f ms/pass  host %.1f ms/pass  %.1f GB/s  -> %.0f tok/s @0.6GB  vtcm=%u clk=%.0fMHz vote=%x bad=%d\n",
               mname[m], threads[ti], st[1], rc, dsp * 1e3 / reps, (t1 - t0) * 1e3 / reps, gbs,
               gbs / 0.6, st[2], st[3] / 1e6, st[4], bad);
        if (gbs > best && !bad && st[1] == (uint32_t) threads[ti] && (m != 2 || st[2])) { best = gbs; bm = m; }
    }
    /* small-call dispatch cost: one 1 MB matvec (a 0.6B layer's q proj ~ 2 MB) */
    {
        remote_arg b[4]; memcpy(b, a, sizeof b);
        uint32_t r1 = (1u << 20) / n; b[0].buf.nLen = (size_t) r1 * n; b[3].buf.nLen = (size_t) (r1 + 8) * 4;
        prm[0] = 6; prm[1] = 1; prm[2] = 0; prm[3] = 0;
        double t0 = now(); for (int i = 0; i < 200; i++) rinv(hd, MAKE_SC(2, 3, 1), b); double t1 = now();
        printf("dispatch: 1 MB matvec per call, 200 calls: %.3f ms/call (host round trip)\n", (t1 - t0) * 5);
    }
    if (secs > 0) {
        int sm = getenv("SMODE") ? atoi(getenv("SMODE")) : bm;
        prm[0] = 6; prm[1] = reps; prm[2] = sm; prm[3] = 1;
        printf("sustained %s, 6 threads, %u passes/invoke, %.0f s:\n", mname[sm], reps, secs);
        double t0 = now(), tl = t0; double bytes = 0;
        while (now() - t0 < secs) {
            rinv(hd, MAKE_SC(2, 3, 1), a); bytes += (double) wb * reps;
            double t = now();
            if (t - tl >= 5) { printf("  t=%3.0fs %.1f GB/s (%.0f tok/s @0.6GB)\n", t - t0, bytes / (t - tl) / 1e9, bytes / (t - tl) / 0.6e9); fflush(stdout); bytes = 0; tl = t; }
        }
    }
    rinv(hd, MAKE_SC(1, 0, 0), a);
    rclose(hd);
    return 0;
}
