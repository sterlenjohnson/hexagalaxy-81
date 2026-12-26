/* npu_mb.c - host side of the persistent NPU mailbox worker (see npu_mb.h). */
#include "npu_mb.h"
#include "quant.h"
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define BLK_BYTES 4864
#define XSB 576

typedef struct { void *pv; size_t nLen; } remote_buf;
typedef union { remote_buf buf; uint32_t h; } remote_arg;
#define MAKE_SC(m, i, o) ((((uint32_t)(m)) & 0x1fu) << 24 | (((uint32_t)(i)) & 0xffu) << 16 | (((uint32_t)(o)) & 0xffu) << 8)
struct rpc_unsigned_module { int domain; int enable; };

struct npu_q4k { size_t w_off; uint32_t nblk, nsb; uint64_t n_in, r0, r1; };

static struct {
    int up;
    uint64_t hd;
    int (*rinv)(uint64_t, uint32_t, remote_arg *);
    int (*rclose)(uint64_t);
    uint8_t *arena; size_t size, used;
    volatile uint32_t *mb;
    remote_arg a[2];
    pthread_t th; volatile int irc; long invokes;
    uint32_t seq;
    /* in-flight job */
    int busy; npu_q4k *h; float *C; size_t ldc; int T;
    size_t x_off, y_off, io_cap;
} N;

static inline void cflush(const volatile void *p) { __asm__ volatile("dc civac, %0" :: "r"(p) : "memory"); }
static void flush_range(const void *p, size_t n) {
    uintptr_t a = (uintptr_t)p & ~(uintptr_t)63, e = (uintptr_t)p + n;
    for (; a < e; a += 64) cflush((const void *)a);
    __asm__ volatile("dsb sy" ::: "memory");
}

/* The worker returns every ~2 s while idle (a single invoke may not run
 * ~10 s: the DSP resets the session); re-enter until stop is requested. */
static void *inv_thread(void *u) {
    (void)u;
    for (;;) {
        N.irc = -999;
        int rc = N.rinv(N.hd, MAKE_SC(3, 2, 0), N.a);
        N.irc = rc; N.invokes++;
        if (rc != 0 || N.mb[3]) break;
    }
    return NULL;
}

static size_t arena_alloc(size_t bytes) {
    size_t o = (N.used + 127) & ~(size_t)127;
    if (o + bytes > N.size) return (size_t)-1;
    N.used = o + bytes;
    return o;
}

int npu_mb_ready(void) { return N.up; }
size_t npu_mb_used(void) { return N.used; }

int npu_mb_init(size_t bytes) {
    if (N.up) return 0;
    void *lib = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return -1;
    int (*rsc)(uint32_t, void *, uint32_t) = dlsym(lib, "remote_session_control");
    int (*ropen)(const char *, uint64_t *) = dlsym(lib, "remote_handle64_open");
    N.rinv = dlsym(lib, "remote_handle64_invoke");
    N.rclose = dlsym(lib, "remote_handle64_close");
    void *(*ralloc)(int, uint32_t, int) = dlsym(lib, "rpcmem_alloc");
    if (!rsc || !ropen || !N.rinv || !ralloc) return -1;
    struct rpc_unsigned_module um = { 3, 1 };
    if (rsc(2, &um, sizeof um)) return -1;
    if (ropen("file://libf8npu_skel.so?f8npu_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0", &N.hd) || !N.hd)
        return -1;
    if (bytes > 0x7fff0000u) bytes = 0x7fff0000u;
    N.io_cap = 4u << 20;
    N.arena = ralloc(25, 1, (int)(bytes + N.io_cap * 2));
    N.mb = ralloc(25, 1, 4096);
    if (!N.arena || !N.mb) return -1;
    N.size = bytes + N.io_cap * 2;
    memset((void *)N.mb, 0, 4096);
    N.x_off = arena_alloc(N.io_cap);
    N.y_off = arena_alloc(N.io_cap);
    N.a[0].buf.pv = N.arena; N.a[0].buf.nLen = N.size;
    N.a[1].buf.pv = (void *)N.mb; N.a[1].buf.nLen = 4096;
    flush_range((const void *)N.mb, 4096);
    { const char *v = getenv("FOLD8_NPU_VOTE");   /* max (default) | nom | svs, read by the worker per invoke */
      N.mb[14] = v && !strcmp(v, "nom") ? 1 : v && !strcmp(v, "svs") ? 2 : 0;
      flush_range((const void *)N.mb, 64); }
    if (pthread_create(&N.th, NULL, inv_thread, NULL)) return -1;
    /* first (empty) job proves the worker is alive */
    N.mb[5] = 0; N.mb[0] = ++N.seq; flush_range((const void *)N.mb, 64);
    struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
    for (;;) {
        cflush(&N.mb[16]);
        if (__atomic_load_n(&N.mb[16], __ATOMIC_ACQUIRE) == N.seq) break;
        clock_gettime(CLOCK_MONOTONIC, &t1);
        if (t1.tv_sec - t0.tv_sec > 10) { fprintf(stderr, "npu_mb: worker did not start (rc %d)\n", N.irc); return -1; }
    }
    N.up = 1;
    return 0;
}

void npu_mb_shutdown(void) {
    if (!N.up) return;
    if (N.busy) npu_q4k_wait();
    N.mb[3] = 1; flush_range((const void *)N.mb, 64);
    pthread_join(N.th, NULL);
    if (N.rclose) N.rclose(N.hd);
    N.up = 0;
}

npu_q4k *npu_q4k_register(const void *w, uint64_t n_in, uint64_t r0, uint64_t r1) {
    if (!N.up || n_in % 256 || r1 <= r0) return NULL;
    uint32_t nsb = (uint32_t)(n_in / 256), nblk = (uint32_t)((r1 - r0 + 31) / 32);
    size_t off = arena_alloc((size_t)nblk * nsb * BLK_BYTES);
    if (off == (size_t)-1) return NULL;
    npu_q4k *h = calloc(1, sizeof *h);
    h->w_off = off; h->nblk = nblk; h->nsb = nsb; h->n_in = n_in; h->r0 = r0; h->r1 = r1;
    const size_t rb = (size_t)nsb * 144;
    uint8_t *dst = N.arena + off;
    for (uint32_t b = 0; b < nblk; b++)
        for (uint32_t s = 0; s < nsb; s++, dst += BLK_BYTES) {
            memset(dst, 0, BLK_BYTES);
            float *dd = (float *)(dst + 4096 + 512), *dm = dd + 32;
            for (int r = 0; r < 32; r++) {
                uint64_t row = r0 + (uint64_t)b * 32 + r;
                if (row >= r1) continue;
                const uint8_t *sb = (const uint8_t *)w + row * rb + (size_t)s * 144;
                _Float16 hd, hm; memcpy(&hd, sb, 2); memcpy(&hm, sb + 2, 2);
                dd[r] = (float)hd; dm[r] = (float)hm;
                uint8_t sm[16]; q4_kq_dec_scales(sb + 4, sm);
                for (int g = 0; g < 8; g++) { dst[4096 + g * 32 + r] = sm[g]; dst[4096 + 256 + g * 32 + r] = sm[8 + g]; }
                const uint8_t *qs = sb + 16;
                for (int k4 = 0; k4 < 32; k4++) memcpy(dst + k4 * 128 + r * 4, qs + 4 * k4, 4);
            }
        }
    flush_range(N.arena + off, (size_t)nblk * nsb * BLK_BYTES);
    return h;
}
uint64_t npu_q4k_r0(const npu_q4k *h) { return h->r0; }
uint64_t npu_q4k_r1(const npu_q4k *h) { return h->r1; }

/* x = dy*(64*xh + xl) per 256, |xh| <= 127, |xl| <= 32 */
static void quant_x(const float *x, uint64_t n, uint8_t *o) {
    for (uint64_t s = 0; s < n / 256; s++, x += 256, o += XSB) {
        float amax = 0.0f;
        for (int j = 0; j < 256; j++) { float a = fabsf(x[j]); if (a > amax) amax = a; }
        float dy = amax > 0.0f ? amax / 8128.0f : 1.0f, id = 1.0f / dy;
        memcpy(o, &dy, 4);
        int8_t *xh = (int8_t *)(o + 4), *xl = xh + 256;
        int16_t qb[16];
        memset(qb, 0, sizeof qb);
        for (int j = 0; j < 256; j++) {
            int v = (int)lrintf(x[j] * id);
            if (v > 8128) v = 8128; if (v < -8128) v = -8128;
            int h = (int)lrintf((float)v / 64.0f);
            if (h > 127) h = 127; if (h < -127) h = -127;
            int l = v - 64 * h;
            xh[j] = (int8_t)h; xl[j] = (int8_t)l;
            qb[j / 32] += (int16_t)h; qb[8 + j / 32] += (int16_t)l;
        }
        memcpy(o + 4 + 512, qb, 32);
    }
}

int npu_q4k_submit(npu_q4k *h, const float *A, const int *idx, int T, float *C, size_t ldc) {
    if (!N.up || N.busy || !h || T < 1 || T > 4) return -1;
    size_t xb = (size_t)T * h->nsb * XSB, yb = (size_t)T * (h->r1 - h->r0) * 4;
    if (xb > N.io_cap || yb > N.io_cap) return -1;
    for (int t = 0; t < T; t++)
        quant_x(A + (size_t)(idx ? idx[t] : t) * h->n_in, h->n_in, N.arena + N.x_off + (size_t)t * h->nsb * XSB);
    flush_range(N.arena + N.x_off, xb);
    flush_range(N.arena + N.y_off, yb);       /* drop stale lines before the DSP writes */
    volatile uint32_t *mb = N.mb;
    mb[4] = (uint32_t)h->w_off; mb[5] = h->nblk; mb[6] = h->nsb; mb[7] = (uint32_t)T;
    mb[8] = (uint32_t)N.x_off; mb[9] = (uint32_t)N.y_off; mb[10] = (uint32_t)(h->r1 - h->r0);
    mb[13] = getenv("NPU_DBG") ? (uint32_t)atoi(getenv("NPU_DBG")) : 0;
    mb[11] = getenv("NPU_THR") ? (uint32_t)atoi(getenv("NPU_THR")) : 0; mb[12] = (uint32_t)(h->r1 - h->r0);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    mb[0] = ++N.seq;
    flush_range((const void *)mb, 64);
    N.busy = 1; N.h = h; N.C = C; N.ldc = ldc; N.T = T;
    return 0;
}

int npu_q4k_wait(void) {
    if (!N.busy) return -1;
    volatile uint32_t *mb = N.mb;
    struct timespec t0, t1; int spins = 0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (;;) {
        cflush(&mb[16]);
        if (__atomic_load_n(&mb[16], __ATOMIC_ACQUIRE) == N.seq) break;
        __asm__ volatile("yield" ::: "memory");
        if (++spins % 4096 == 0) {
            clock_gettime(CLOCK_MONOTONIC, &t1);
            if ((t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9 > 2.0) {
                fprintf(stderr, "npu_mb: job %u timed out (w_off %u nblk %u nsb %u T %u x_off %u y_off %u rows %u, used %zu of %zu; invoke rc %d, done %u) - NPU disabled\n",
                        N.seq, mb[4], mb[5], mb[6], mb[7], mb[8], mb[9], mb[12], N.used, N.size, N.irc, mb[16]);
                N.busy = 0; N.up = 0;
                return -1;
            }
        }
    }
    N.busy = 0;
    cflush(&mb[16]);
    if (!mb[19]) return -1;
    npu_q4k *h = N.h;
    size_t nr = h->r1 - h->r0;
    flush_range(N.arena + N.y_off, (size_t)N.T * nr * 4);
    const float *y = (const float *)(N.arena + N.y_off);
    for (int t = 0; t < N.T; t++)
        memcpy(N.C + (size_t)t * N.ldc + h->r0, y + (size_t)t * nr, nr * 4);
    return 0;
}

double npu_mb_last_us(void) { cflush(&N.mb[18]); return N.mb[18] / 19.2; }
