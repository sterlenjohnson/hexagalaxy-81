/* npu_gdn - GDN prefill on the Hexagon CDSP (see npu_gdn.h).
 *
 * Default: a persistent DSP worker (libhmxgdn_skel.so method 9) serves jobs
 * through a shared-memory mailbox; one FastRPC invoke per ~2 s epoch instead
 * of one per (layer, <=128-token chunk). Cache maintenance is explicit: the
 * host cleans what it writes (qkv/z rows, meta, state on load) and
 * invalidates Y and the state block before reading; the skel invalidates
 * meta, reads qkv/z by cache-bypassing DMA and cleans S, conv and Y.
 * FOLD8_NPU_GDN_MB=0: one synchronous FastRPC call per job (method 8),
 * FastRPC doing the maintenance for its arguments.
 * Everything lives in one rpcmem arena: staging | Y | layer blocks. */
#include "npu_gdn.h"

#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { void *pv; size_t nLen; } rbuf;
typedef union { rbuf buf; uint64_t h64; } rarg;
struct rpc_unsigned_module { int domain; int enable; };
#define MAKE_SC(m, i, o) (((uint32_t)(m) << 24) | ((uint32_t)(i) << 16) | ((uint32_t)(o) << 8))
#define HMX_FP16_MODE 0x484d5803u
#define NPU_MM_VERSION 6u     /* same as MM_VERSION in tools/htp/npu_mm.h */

/* q4_cmd_hmx_dn_t (reference q4_npu_cmd.h), padded to the 128-byte packet */
typedef struct {
    uint32_t op, seq, batch, base_va, q_off, k_off, v_off, z_off, s_off, meta_off,
             y_off, s_out_io_off, flags, head_range, qkv_io_off, z_io_off,
             conv_w_off, conv_s_off, conv_out_off;
    uint32_t pad[32 - 19];
} dn_cmd;
typedef struct { float g_step[128][32], beta[128][32], la_norm[128]; } dn_meta;

enum {
    D = 128, HV = 32, HK = 16, QKV = 8192, VD = 4096,
    /* staging */
    ST_META = 0,
    ST_QKV = 64 << 10,
    ST_Z16 = ST_QKV + NPU_GDN_MAXB * QKV * 2,
    ST_SIZE = ST_Z16 + NPU_GDN_MAXB * VD * 2,
    /* per-layer block */
    LY_S = 0,
    LY_CS = HV * D * D * 2,
    LY_CW = LY_CS + 3 * QKV * 4,
    LY_SIZE = LY_CW + 4 * QKV * 4,
    Y_SIZE = NPU_GDN_MAXB * VD * 2,
    OFF_ST = 0, OFF_Y = ST_SIZE, OFF_LY = OFF_Y + Y_SIZE,
};

struct npu_gdn_layer { uint8_t *blk; float norm_w[D]; };

static struct {
    int up, failed;
    uint64_t hd;
    int (*rinv)(uint64_t, uint32_t, rarg *);
    int (*rclose)(uint64_t);
    void *(*ralloc)(int, uint32_t, int);
    uint8_t *arena, *st, *y, *ly_pool;
    size_t arena_sz, extra_off;     /* extra: npu_mm buffers at the end, 0 = none */
    int (*mmap_fd)(int, int, void *, int, size_t, int);
    int mbox;                       /* 1: mailbox worker */
    volatile uint32_t *mb;
    pthread_t th; volatile int irc; long invokes; volatile int th_done;
    int n_ly, used_ly;
    npu_gdn_layer *lys;
    uint32_t seq;
    int dsp_threads, vote_mode;
    double last_us, sum_dsp, sum_wall; long calls;
} G;
#include <time.h>
static double now_us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec * 1e-3; }
static void report(void) {
    if (G.calls) fprintf(stderr, "npu gdn: %ld calls, wall %.0f us/call, dsp %.0f us/call\n",
                         G.calls, G.sum_wall / G.calls, G.sum_dsp / G.calls);
}

static inline void cflush(const volatile void *p) { __asm__ volatile("dc civac, %0" :: "r"(p) : "memory"); }
static void flush_range(const void *p, size_t n) {
    uintptr_t a = (uintptr_t)p & ~(uintptr_t)63, e = (uintptr_t)p + n;
    for (; a < e; a += 64) cflush((const void *)a);
    __asm__ volatile("dsb sy" ::: "memory");
}
void npu_gdn_cache_flush(const void *p, size_t n) { flush_range(p, n); }

/* re-enter the worker every epoch until stop */
static void *inv_thread(void *u) {
    (void)u;
    rarg a[2];
    a[0].buf.pv = G.arena; a[0].buf.nLen = G.arena_sz;
    a[1].buf.pv = (void *)G.mb; a[1].buf.nLen = 4096;
    for (;;) {
        int rc = G.rinv(G.hd, MAKE_SC(9, 2, 0), a);
        G.irc = rc; G.invokes++;
        cflush(&G.mb[3]);
        if (rc != 0 || G.mb[3]) break;
    }
    G.th_done = 1;
    return NULL;
}

static inline uint16_t f2h(float f) { _Float16 h = (_Float16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
static inline float h2f(uint16_t u) { _Float16 h; memcpy(&h, &u, 2); return (float)h; }

int npu_gdn_ready(void) { return G.up; }
double npu_gdn_last_us(void) { return G.last_us; }

int npu_gdn_init(int n_layers, size_t extra) {
    if (G.up) return 0;
    if (G.failed) return -1;
    G.failed = 1;
    double ti0 = now_us();
    void *lib = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) { fprintf(stderr, "npu_gdn: no libcdsprpc.so\n"); return -1; }
    int (*rsc)(uint32_t, void *, uint32_t) = dlsym(lib, "remote_session_control");
    int (*ropen)(const char *, uint64_t *) = dlsym(lib, "remote_handle64_open");
    G.rinv = dlsym(lib, "remote_handle64_invoke");
    G.rclose = dlsym(lib, "remote_handle64_close");
    G.ralloc = dlsym(lib, "rpcmem_alloc");
    if (!rsc || !ropen || !G.rinv || !G.ralloc) return -1;
    struct rpc_unsigned_module um = { 3, 1 };
    if (rsc(2, &um, sizeof um)) return -1;
    if (ropen("file://libhmxgdn_skel.so?hmxgdn_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0", &G.hd) || !G.hd) {
        fprintf(stderr, "npu_gdn: cannot open libhmxgdn_skel.so (build: tools/htp/build_hmx_gdn.sh)\n");
        return -1;
    }
    double ti1 = now_us();
    uint32_t in[5] = { 0, 0, 0, 0, HMX_FP16_MODE }, out[7] = { 0 };
    rarg a[2];
    a[0].buf.pv = in; a[0].buf.nLen = sizeof in; a[1].buf.pv = out; a[1].buf.nLen = sizeof out;
    int rc = G.rinv(G.hd, MAKE_SC(2, 1, 1), a);
    if (rc || out[5] != HMX_FP16_MODE) {
        fprintf(stderr, "npu_gdn: DSP init rc=%d hmx=%#x vtcm=%u\n", rc, out[5], out[1]);
        G.rclose(G.hd);
        return -1;
    }
    G.arena_sz = OFF_LY + (size_t)n_layers * LY_SIZE;
    if (extra) {      /* a library without matmul jobs would take one for a GDN job: ask first */
        uint32_t cap[2] = { 0 };
        rarg q[1]; q[0].buf.pv = cap; q[0].buf.nLen = sizeof cap;
        G.mmap_fd = dlsym(lib, "fastrpc_mmap");
        if (G.mmap_fd && !G.rinv(G.hd, MAKE_SC(12, 0, 1), q) && cap[0] == NPU_MM_VERSION) {
            G.extra_off = (G.arena_sz + 4095) & ~(size_t)4095;
            G.arena_sz = G.extra_off + extra;
        } else fprintf(stderr, "npu mm: the DSP library is too old (build: tools/htp/build_npu_mm.sh)\n");
    }
    G.arena = G.ralloc(25, 1, (int)G.arena_sz);
    G.mb = G.ralloc(25, 1, 4096);
    G.lys = calloc(n_layers > 0 ? (size_t)n_layers : 1, sizeof *G.lys);
    if (!G.arena || !G.mb || !G.lys) { fprintf(stderr, "npu_gdn: rpcmem alloc failed\n"); return -1; }
    G.st = G.arena + OFF_ST; G.y = G.arena + OFF_Y; G.ly_pool = G.arena + OFF_LY;
    memset(G.arena, 0, G.arena_sz);
    memset((void *)G.mb, 0, 4096);
    flush_range(G.arena, G.arena_sz);
    flush_range((const void *)G.mb, 4096);
    { const char *e = getenv("FOLD8_NPU_GDN_MB"); G.mbox = !(e && *e && !strcmp(e, "0")); }
    G.dsp_threads = (int)(out[0] >= 2 && out[0] <= 6 ? out[0] : 6);
    G.vote_mode = 0;
    {
        int req_th = 0, req_vote = -1;
        const char *et = getenv("FOLD8_NPU_THREADS");
        if (et && *et) {
            req_th = atoi(et);
            if (req_th < 2) req_th = 2;
            if (req_th > 6) req_th = 6;
        }
        const char *ev = getenv("FOLD8_NPU_VOTE");
        if (ev && *ev) {
            if (!strcmp(ev, "nom")) req_vote = 1;
            else if (!strcmp(ev, "svs")) req_vote = 2;
            else if (!strcmp(ev, "max") || !strcmp(ev, "turbo")) req_vote = 0;
        }
        if (req_th > 0 || req_vote >= 0) {
            uint32_t cin[2] = { (uint32_t)req_th, req_vote >= 0 ? (uint32_t)req_vote : 99u };
            uint32_t cout[2] = { (uint32_t)G.dsp_threads, (uint32_t)G.vote_mode };
            rarg ca[2];
            ca[0].buf.pv = cin; ca[0].buf.nLen = sizeof cin;
            ca[1].buf.pv = cout; ca[1].buf.nLen = sizeof cout;
            if (G.rinv(G.hd, MAKE_SC(13, 1, 1), ca) == 0) {
                G.dsp_threads = (int)cout[0];
                G.vote_mode = (int)cout[1];
            }
        }
    }
    if (G.mbox && pthread_create(&G.th, NULL, inv_thread, NULL)) G.mbox = 0;
    fprintf(stderr, "npu_gdn: init open %.0f ms, dsp init+alloc %.0f ms, %s, arena %.1f MB, dsp %dt vote=%s\n", (ti1 - ti0) / 1e3,
            (now_us() - ti1) / 1e3, G.mbox ? "mailbox worker" : "per-call FastRPC", G.arena_sz / 1048576.0,
            G.dsp_threads, G.vote_mode == 1 ? "nom" : G.vote_mode == 2 ? "svs" : "max");
    G.n_ly = n_layers;
    G.failed = 0;
    G.up = 1;
    atexit(report);
    return 0;
}

void npu_gdn_shutdown(void) {
    if (!G.up) return;
    if (G.mbox) {
        G.mb[3] = 1; flush_range((const void *)G.mb, 64);
        pthread_join(G.th, NULL);
    }
    rarg a[1] = { { { NULL, 0 } } };
    G.rinv(G.hd, MAKE_SC(1, 0, 0), a);
    G.rclose(G.hd);
    G.up = 0;
}

npu_gdn_layer *npu_gdn_layer_new(const float *conv_w, const float *norm_w) {
    if (!G.up || G.used_ly >= G.n_ly) return NULL;
    npu_gdn_layer *L = &G.lys[G.used_ly];
    L->blk = G.ly_pool + (size_t)G.used_ly * LY_SIZE;
    G.used_ly++;
    memcpy(L->norm_w, norm_w, sizeof L->norm_w);
    /* conv_w [ch][tap] -> [tap][ch'], v channels in DSP head order */
    float *cw = (float *)(L->blk + LY_CW);
    for (int ch = 0; ch < QKV; ch++) {
        int src = ch;
        if (ch >= 2 * HK * D) {
            int p = (ch - 2 * HK * D) / D, i = (ch - 2 * HK * D) % D;
            src = 2 * HK * D + npu_gdn_head(p) * D + i;
        }
        for (int k = 0; k < 4; k++) cw[(size_t)k * QKV + ch] = conv_w[(size_t)src * 4 + k];
    }
    memset(L->blk, 0, LY_CW);
    flush_range(L->blk, LY_SIZE);
    return L;
}

void npu_gdn_load(npu_gdn_layer *L, const float *S, const float *conv) {
    if (!S || !conv) {   /* all-zero state */
        memset(L->blk, 0, LY_CW);
        flush_range(L->blk, LY_CW);
        return;
    }
    uint16_t *s = (uint16_t *)(L->blk + LY_S);
    for (int p = 0; p < HV; p++) {
        const float *src = S + (size_t)npu_gdn_head(p) * D * D;
        uint16_t *dst = s + (size_t)p * D * D;
        for (int i = 0; i < D * D; i++) dst[i] = f2h(src[i]);
    }
    float *cs = (float *)(L->blk + LY_CS);
    for (int k = 0; k < 3; k++) {
        const float *src = conv + (size_t)k * QKV;
        float *dst = cs + (size_t)k * QKV;
        memcpy(dst, src, 2 * HK * D * sizeof(float));
        for (int p = 0; p < HV; p++)
            memcpy(dst + 2 * HK * D + p * D, src + 2 * HK * D + npu_gdn_head(p) * D, D * sizeof(float));
    }
    flush_range(L->blk, LY_CW);
}

void npu_gdn_store(npu_gdn_layer *L, float *S, float *conv) {
    flush_range(L->blk, LY_CW);   /* drop host lines: the DSP wrote the block */
    const uint16_t *s = (const uint16_t *)(L->blk + LY_S);
    for (int p = 0; p < HV; p++) {
        float *dst = S + (size_t)npu_gdn_head(p) * D * D;
        const uint16_t *src = s + (size_t)p * D * D;
        for (int i = 0; i < D * D; i++) dst[i] = h2f(src[i]);
    }
    const float *cs = (const float *)(L->blk + LY_CS);
    for (int k = 0; k < 3; k++) {
        float *dst = conv + (size_t)k * QKV;
        const float *src = cs + (size_t)k * QKV;
        memcpy(dst, src, 2 * HK * D * sizeof(float));
        for (int p = 0; p < HV; p++)
            memcpy(dst + 2 * HK * D + npu_gdn_head(p) * D, src + 2 * HK * D + p * D, D * sizeof(float));
    }
}

static uint8_t *g_saved;
void npu_gdn_save(npu_gdn_layer *L) {
    if (!g_saved && !(g_saved = malloc(LY_CW))) return;
    flush_range(L->blk, LY_CW);   /* drop host lines: the DSP wrote the block */
    memcpy(g_saved, L->blk, LY_CW);
}
void npu_gdn_undo(npu_gdn_layer *L) {
    if (!g_saved) abort();
    memcpy(L->blk, g_saved, LY_CW);
    flush_range(L->blk, LY_CW);
}

void npu_gdn_bufs(npu_gdn_io *io) {
    dn_meta *mt = (dn_meta *)(G.st + ST_META);
    io->qkv16 = (uint16_t *)(G.st + ST_QKV);
    io->z16 = (uint16_t *)(G.st + ST_Z16);
    io->g = mt->g_step;
    io->beta = mt->beta;
    io->y = (const uint16_t *)G.y;
}

void npu_gdn_post(const uint32_t *words, int n) {
    volatile uint32_t *mb = G.mb;
    for (int i = 0; i < n; i++) mb[4 + i] = words[i];
    __atomic_thread_fence(__ATOMIC_RELEASE);
    mb[0] = ++G.seq;
    flush_range((const void *)mb, 64);
}

int npu_gdn_wait(double *dsp_us) {
    volatile uint32_t *mb = G.mb;
    const uint32_t seq = G.seq;
    double w0 = now_us();
    for (long spins = 0;; spins++) {
        cflush(&mb[16]);
        if (__atomic_load_n(&mb[16], __ATOMIC_ACQUIRE) == seq) break;
        __asm__ volatile("yield" ::: "memory");
        if ((spins & 255) == 255) {
            if (G.th_done || now_us() - w0 > 5e6) {
                fprintf(stderr, "npu_gdn: worker job %u timed out (invoke rc %d, %ld invokes, done %u)\n",
                        seq, G.irc, G.invokes, mb[16]);
                return -1;
            }
            sched_yield();
        }
    }
    cflush(&mb[16]);
    *dsp_us = mb[18];
    if (!mb[19]) { fprintf(stderr, "npu_gdn: worker job %u failed\n", seq); return -1; }
    return 0;
}

int npu_gdn_config(int dsp_threads, int vote_mode) {
    if (!G.up || !G.rinv) return -1;
    uint32_t cin[2] = {
        (dsp_threads >= 2 && dsp_threads <= 6) ? (uint32_t)dsp_threads : 0u,
        (vote_mode >= 0 && vote_mode <= 2) ? (uint32_t)vote_mode : 99u
    };
    uint32_t cout[2] = { (uint32_t)G.dsp_threads, (uint32_t)G.vote_mode };
    rarg ca[2];
    ca[0].buf.pv = cin; ca[0].buf.nLen = sizeof cin;
    ca[1].buf.pv = cout; ca[1].buf.nLen = sizeof cout;
    if (G.rinv(G.hd, MAKE_SC(13, 1, 1), ca) != 0) return -1;
    G.dsp_threads = (int)cout[0];
    G.vote_mode = (int)cout[1];
    return 0;
}

void *npu_gdn_extra(uint32_t *off) {
    if (!G.up || !G.mbox || !G.extra_off) return NULL;
    *off = (uint32_t)G.extra_off;
    return G.arena + G.extra_off;
}

int npu_gdn_map(const void *va, int fd, size_t size, uint32_t *dsp_va) {
    int rc = G.mmap_fd(3 /* CDSP */, fd, (void *)(uintptr_t)va, 0, size, 3 /* FASTRPC_MAP_FD_DELAYED */);
    if (rc) { fprintf(stderr, "npu mm: fastrpc_mmap %zu MB: %#x\n", size >> 20, rc); return -1; }
    uint32_t in[2] = { (uint32_t)fd, (uint32_t)size }, out[2] = { 1, 0 };
    rarg a[2];
    a[0].buf.pv = in; a[0].buf.nLen = sizeof in; a[1].buf.pv = out; a[1].buf.nLen = sizeof out;
    rc = G.rinv(G.hd, MAKE_SC(3, 1, 1), a);
    if (rc || out[0] || !out[1]) { fprintf(stderr, "npu mm: DSP map %zu MB: rc %#x/%#x\n", size >> 20, rc, out[0]); return -1; }
    *dsp_va = out[1];
    return 0;
}

int npu_gdn_run(npu_gdn_layer *L, int B) {
    if (!G.up || !L || B < 1 || B > NPU_GDN_MAXB) return -1;
    {   /* FOLD8_NPU_FAIL_AT=<n>: test the CPU takeover, job n fails with a half-written state */
        static long at = -1, n;
        if (at < 0) { const char *e = getenv("FOLD8_NPU_FAIL_AT"); at = e ? atol(e) : 0; }
        if (at > 0 && ++n == at) { memset(L->blk, 0x5a, LY_CW / 2); return -1; }
    }
    dn_meta *mt = (dn_meta *)(G.st + ST_META);
    memcpy(mt->la_norm, L->norm_w, sizeof mt->la_norm);
    if (G.mbox) {
        flush_range(mt, sizeof *mt);
        const uint32_t job[8] = { (uint32_t)B, (uint32_t)(L->blk - G.arena), OFF_ST + ST_META,
                                  OFF_ST + ST_QKV, OFF_ST + ST_Z16, OFF_Y, 0, 0 };
        double w0 = now_us(), us;
        npu_gdn_post(job, 8);
        if (npu_gdn_wait(&us)) return -1;
        G.sum_wall += now_us() - w0; G.sum_dsp += us; G.calls++;
        G.last_us = us;
        return 0;
    }
    dn_cmd c;
    memset(&c, 0, sizeof c);
    c.op = 21; c.seq = ++G.seq; c.batch = (uint32_t)B;
    c.meta_off = ST_META;   /* Q/K/V/Z scratch: DSP-private (flag bit 30) */
    c.s_off = LY_S; c.conv_s_off = LY_CS; c.conv_w_off = LY_CW;
    c.qkv_io_off = ST_QKV; c.z_io_off = ST_Z16;
    c.flags = 0x08 | 0x01 | 0x40000000u; c.head_range = 0;   /* DSP conv, Y fp16 */
    uint32_t resp[4] = { 0 };
    rarg a[5];
    a[0].buf.pv = &c; a[0].buf.nLen = sizeof c;
    a[1].buf.pv = G.st; a[1].buf.nLen = ST_SIZE;   /* sub-ranges of the one rpcmem arena */
    a[2].buf.pv = L->blk; a[2].buf.nLen = LY_SIZE;
    a[3].buf.pv = G.y; a[3].buf.nLen = (size_t)B * VD * 2;
    a[4].buf.pv = resp; a[4].buf.nLen = sizeof resp;
    double w0 = now_us();
    int rc = G.rinv(G.hd, MAKE_SC(8, 3, 2), a);
    G.sum_wall += now_us() - w0; G.sum_dsp += resp[2]; G.calls++;
    if (rc || resp[0] != 1 || resp[1] != 0) {
        fprintf(stderr, "npu_gdn: run rc=%d ok=%u status=%d\n", rc, resp[0], (int)resp[1]);
        return -1;
    }
    G.last_us = resp[2];
    return 0;
}
