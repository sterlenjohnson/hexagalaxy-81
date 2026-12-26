/* echo_test.c - discriminate the zero-copy data path on this device's CDSP:
 * rpcmem_alloc -> rpcmem_to_fd -> skel do_map_chunk (HAP_mmap2) -> DSP VA
 * -> echo readback (local method 5).
 *
 * Test 1: fill pattern BEFORE mapping, map, echo, compare (weight-streaming
 *         path - exactly how the engine feeds dense/lm_head/Tier-1 data).
 * Test 2: host write AFTER mapping, echo, compare (raw coherence probe).
 * Sizes: 4 KB and 1 MB.
 */
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/ioctl.h>

#ifndef DMA_BUF_SYNC_READ
#define DMA_BUF_SYNC_READ      (1u << 0)
#define DMA_BUF_SYNC_WRITE     (1u << 1)
#define DMA_BUF_SYNC_RW        (DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE)
#define DMA_BUF_SYNC_START     (0u << 2)
#define DMA_BUF_SYNC_END       (1u << 2)
#define DMA_BUF_BASE           'b'
struct dma_buf_sync { unsigned long long flags; };
#define DMA_BUF_IOCTL_SYNC     _IOW(DMA_BUF_BASE, 0, struct dma_buf_sync)
#endif

static int dma_sync(int fd, unsigned long long flags) {
    struct dma_buf_sync a; a.flags = flags;
    return ioctl(fd, DMA_BUF_IOCTL_SYNC, &a);
}

typedef struct { void *pv; size_t nLen; } remote_buf;
typedef union { remote_buf buf; uint32_t h; uint64_t h64; } remote_arg;
struct rpc_unsigned_module { int domain; int enable; };
#define SC(m, i, o) ((((uint32_t)(m)) & 0x1f) << 24 | \
                     (((uint32_t)(i)) & 0xff) << 16 | \
                     (((uint32_t)(o)) & 0xff) << 8)

static int (*rsc)(uint32_t, void *, uint32_t);
static int (*ropen)(const char *, uint64_t *);
static int (*rinv)(uint64_t, uint32_t, remote_arg *);
static int (*rclose)(uint64_t);
static void (*rpcmem_init)(void);
static void *(*rpcmem_alloc)(int, uint32_t, int);
static int (*rpcmem_to_fd)(void *);
static int (*fastrpc_mmap)(int, int, void *, int, size_t, int);

static uint64_t g_h;
static unsigned g_flags = 1;

static int map_chunk(void *host, size_t n, uint32_t *va_out) {
    int fd = rpcmem_to_fd(host);
    /* mirror the engine's npu_map_chunk: host-side FastRPC registration
     * BEFORE the skel-side HAP_mmap2 (without it the DSP-side mmap fails) */
    int mrc = fastrpc_mmap ? fastrpc_mmap(3, fd, host, 0, n, 3) : -99;
    uint32_t in[4] = { (uint32_t)fd, (uint32_t)n, 0, 0 };
    uint32_t out[4] = { 0, 0, 0, 0 };
    remote_arg pa[2];
    pa[0].buf.pv = in; pa[0].buf.nLen = sizeof(in);
    pa[1].buf.pv = out; pa[1].buf.nLen = sizeof(out);
    int rc = rinv(g_h, SC(3, 1, 1), pa);
    printf("    map_chunk dbg: fd=%d fastrpc_mmap rc=%d in={%u,%u} invoke rc=0x%x out={0x%x,0x%x}\n",
           fd, mrc, in[0], in[1], (unsigned)rc, out[0], out[1]);
    *va_out = out[1];
    return rc == 0 && out[0] == 0 ? 0 : -1;
}

static int echo(uint32_t va, void *dst, size_t n) {
    uint32_t in[4];
    in[0] = va; in[1] = (uint32_t)n; in[2] = 0; in[3] = 0;
    remote_arg pa[2];
    pa[0].buf.pv = in; pa[0].buf.nLen = sizeof(in);
    pa[1].buf.pv = dst; pa[1].buf.nLen = n;
    return rinv(g_h, SC(5, 1, 1), pa);
}

static size_t cmp_pattern(const uint8_t *got, const uint8_t *want, size_t n,
                          int *first_mismatch, uint8_t *got_at_mm) {
    size_t bad = 0;
    *first_mismatch = -1;
    for (size_t i = 0; i < n; i++) {
        if (got[i] != want[i]) {
            if (*first_mismatch < 0) { *first_mismatch = (int)i; *got_at_mm = got[i]; }
            bad++;
        }
    }
    return bad;
}

static void fill(uint8_t *p, size_t n, int mul, int add) {
    for (size_t i = 0; i < n; i++) p[i] = (uint8_t)(i * mul + add);
}

static void run_case(const char *name, size_t n) {
    uint8_t *b0 = rpcmem_alloc(25, g_flags, (int)n);
    uint8_t *b1 = rpcmem_alloc(25, g_flags, (int)n);
    if (!b0 || !b1) { printf("%s: rpcmem_alloc FAILED\n", name); return; }
    fill(b0, n, 7, 3);
    fill(b1, n, 13, 5);

    uint32_t va0 = 0, va1 = 0;
    int rc0 = map_chunk(b0, n, &va0);
    int rc1 = map_chunk(b1, n, &va1);
    printf("%s: map b0 rc=%d va=0x%08x | b1 rc=%d va=0x%08x\n",
           name, rc0, va0, rc1, va1);
    if (rc0 || rc1) return;

    uint8_t *e0 = malloc(n), *e1 = malloc(n);
    /* Test 1: pre-map patterns */
    memset(e0, 0xCD, n); memset(e1, 0xCD, n);
    int rc = echo(va0, e0, n);
    int fm; uint8_t gm;
    size_t bad = cmp_pattern(e0, b0, n, &fm, &gm);
    printf("  T1 echo(b0) rc=%d: %s (bad=%zu/%zu%s)\n", rc,
           bad == 0 ? "MATCH" : "MISMATCH", bad, n,
           fm >= 0 ? "" : "");
    if (bad && fm >= 0) {
        /* characterize: all-zero? constant? shifted? */
        int allz = 1, same = 1;
        for (size_t i = 0; i < n; i++) { if (e0[i]) { allz = 0; break; } }
        uint8_t c = e0[0];
        for (size_t i = 0; i < n; i++) { if (e0[i] != c) { same = 0; break; } }
        printf("     echo content: %s\n", allz ? "ALL-ZERO" :
               same ? "CONSTANT" : "varied");
        printf("     first mismatch @%zu: got=0x%02x want=0x%02x | echo[0..7]: %02x %02x %02x %02x %02x %02x %02x %02x\n",
               fm, gm, b0[fm], e0[0], e0[1], e0[2], e0[3], e0[4], e0[5], e0[6], e0[7]);
    }
    rc = echo(va1, e1, n);
    bad = cmp_pattern(e1, b1, n, &fm, &gm);
    printf("  T1 echo(b1) rc=%d: %s (bad=%zu)\n", rc, bad == 0 ? "MATCH" : "MISMATCH", bad);

    /* Test 2: post-map host write (x direction: host -> DSP read) */
    fill(b0, n, 29, 11);
    memset(e0, 0xCD, n);
    rc = echo(va0, e0, n);
    bad = cmp_pattern(e0, b0, n, &fm, &gm);
    printf("  T2 post-map write (host->DSP): rc=%d %s (bad=%zu)\n", rc,
           bad == 0 ? "VISIBLE" : "NOT-VISIBLE", bad);

    /* Test 2b: same, with DMA_BUF_IOCTL_SYNC flush (what the engine does via
     * dspqueue FLUSH_SENDER for x) */
    {
        int fd = rpcmem_to_fd(b0);
        int s1 = dma_sync(fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
        fill(b0, n, 31, 7);
        int s2 = dma_sync(fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
        memset(e0, 0xCD, n);
        rc = echo(va0, e0, n);
        bad = cmp_pattern(e0, b0, n, &fm, &gm);
        printf("  T2b sync-flush (host->DSP): rc=%d sync=%d/%d %s (bad=%zu)\n", rc, s1, s2,
               bad == 0 ? "VISIBLE" : "NOT-VISIBLE", bad);
    }

    /* Test 3: DSP fill -> host read (y direction). Host cache currently
     * holds the T2 pattern (echo marshalling read it); DSP overwrites the
     * same buffer, host re-reads its own VA with NO maintenance. */
    {
        uint32_t fin[4] = { va0, (uint32_t)n, 0xC5C5C5C5u, 0 };
        remote_arg pa6[2];
        pa6[0].buf.pv = fin; pa6[0].buf.nLen = sizeof(fin);
        pa6[1].buf.pv = NULL; pa6[1].buf.nLen = 0;
        rc = rinv(g_h, SC(7, 1, 0), pa6);   /* method 7 = fill + dccleaninva */
        volatile uint8_t sink = b0[0]; (void)sink; /* ensure cache lines hot */
        int c5 = 1, stale = 1;
        for (size_t i = 0; i < n; i++) {
            if (b0[i] != 0xC5) c5 = 0;
            if (b0[i] != (uint8_t)(i * 29 + 11)) stale = 0;
        }
        printf("  T3 DSP fill(clean)->host read, no inval: rc=%d %s\n", rc,
               c5 ? "VISIBLE (fresh)" : (stale ? "STALE (host cache not invalidated)" : "PARTIAL/MIXED"));

        /* Test 3b: same DSP fill, but host invalidates via DMA_BUF_IOCTL_SYNC */
        fill(b0, n, 41, 13);   /* dirty the host cache again */
        volatile uint8_t s2k = b0[0]; (void)s2k;
        uint32_t fin2[4] = { va0, (uint32_t)n, 0x3A3A3A3Au, 0 };
        remote_arg pa6b[2];
        pa6b[0].buf.pv = fin2; pa6b[0].buf.nLen = sizeof(fin2);
        pa6b[1].buf.pv = NULL; pa6b[1].buf.nLen = 0;
        rc = rinv(g_h, SC(7, 1, 0), pa6b);   /* method 7 = fill + dccleaninva */
        int fd = rpcmem_to_fd(b0);
        int s1 = dma_sync(fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
        int ok = 1;
        for (size_t i = 0; i < n; i++) if (b0[i] != 0x3A) { ok = 0; break; }
        int s2 = dma_sync(fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
        printf("  T3b DSP fill(clean)+host sync-inval: rc=%d sync=%d/%d %s\n", rc, s1, s2,
               ok ? "VISIBLE (fresh)" : "STILL-STALE");
    }

    free(e0); free(e1);
}

/* T4: DSP -> host write into buffers the host has NEVER touched (no host
 * cache lines exist). Discriminates DSP writeback vs host invalidation. */
static void run_fresh_case(const char *name, size_t n) {
    uint8_t *b2 = rpcmem_alloc(25, g_flags, (int)n);
    uint8_t *b3 = rpcmem_alloc(25, g_flags, (int)n);
    if (!b2 || !b3) { printf("%s fresh: alloc FAILED\n", name); return; }
    uint32_t va2 = 0, va3 = 0;
    if (map_chunk(b2, n, &va2) || map_chunk(b3, n, &va3)) return;

    uint32_t f2[4] = { va2, (uint32_t)n, 0x11111111u, 0 };
    uint32_t f3[4] = { va3, (uint32_t)n, 0x22222222u, 0 };
    remote_arg p2[2], p3[2];
    p2[0].buf.pv = f2; p2[0].buf.nLen = sizeof(f2); p2[1].buf.pv = NULL; p2[1].buf.nLen = 0;
    p3[0].buf.pv = f3; p3[0].buf.nLen = sizeof(f3); p3[1].buf.pv = NULL; p3[1].buf.nLen = 0;
    int rc1 = rinv(g_h, SC(6, 1, 0), p2);   /* no clean */
    int rc2 = rinv(g_h, SC(7, 1, 0), p3);   /* dccleaninva */
    int ok2 = 1, ok3 = 1;
    for (size_t i = 0; i < n; i++) { if (b2[i] != 0x11) { ok2 = 0; break; } }
    for (size_t i = 0; i < n; i++) { if (b3[i] != 0x22) { ok3 = 0; break; } }
    printf("%s fresh: DSP-write no-clean rc=%d %s | DSP-write+dccleaninva rc=%d %s\n",
           name, rc1, ok2 ? "VISIBLE" : "LOST", rc2, ok3 ? "VISIBLE" : "LOST");
    if (!ok2) printf("     no-clean first bytes: %02x %02x %02x %02x | want 11\n", b2[0], b2[1], b2[2], b2[3]);
    if (!ok3) printf("     dcclean  first bytes: %02x %02x %02x %02x | want 22\n", b3[0], b3[1], b3[2], b3[3]);
}

int main(int argc, char **argv) {
    if (argc > 1) g_flags = (unsigned)strtoul(argv[1], NULL, 0);
    printf("rpcmem flags = %u (%s)\n", g_flags, g_flags ? "cached" : "uncached");
    void *lib = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    rsc = dlsym(lib, "remote_session_control");
    ropen = dlsym(lib, "remote_handle64_open");
    rinv = dlsym(lib, "remote_handle64_invoke");
    rclose = dlsym(lib, "remote_handle64_close");
    rpcmem_init = dlsym(lib, "rpcmem_init");
    rpcmem_alloc = dlsym(lib, "rpcmem_alloc");
    rpcmem_to_fd = dlsym(lib, "rpcmem_to_fd");
    fastrpc_mmap = dlsym(lib, "fastrpc_mmap");
    if (!rsc || !ropen || !rinv || !rclose || !rpcmem_init || !rpcmem_alloc ||
        !rpcmem_to_fd || !fastrpc_mmap) { fprintf(stderr, "missing symbols\n"); return 1; }

    struct rpc_unsigned_module um = { 3, 1 };
    int rc = rsc(2, &um, sizeof(um));
    printf("unsigned_pd rc=0x%x\n", (unsigned)rc);
    if (rc) return 1;

    rc = ropen("file:///libq4echo_skel.so?qwen4_skel_handle_invoke"
               "&_modver=1.0&_dom=cdsp", &g_h);
    printf("open rc=0x%x handle=0x%llx\n", (unsigned)rc, (unsigned long long)g_h);
    if (rc || !g_h) return 1;

    rpcmem_init();

    /* init (qid=0, io_sz=0 - skips dspqueue + io mapping) */
    uint32_t cin[16] = { 0 }, cout[16] = { 0 };
    remote_arg pa[2];
    pa[0].buf.pv = cin; pa[0].buf.nLen = sizeof(cin);
    pa[1].buf.pv = cout; pa[1].buf.nLen = sizeof(cout);
    rc = rinv(g_h, SC(2, 1, 1), pa);
    printf("init rc=0x%x threads=%u vtcm=%u\n", (unsigned)rc, cout[0], cout[1]);
    if (rc) { rclose(g_h); return 1; }

    run_case("4KB", 4096);
    run_case("64KB", 64 * 1024);
    run_case("1MB", 1024 * 1024);
    run_case("4.5MB(io_buf size)", 4608 * 1024);
    run_case("8MB", 8 * 1024 * 1024);
    run_fresh_case("4KB", 4096);
    run_fresh_case("64KB", 64 * 1024);
    run_fresh_case("1MB", 1024 * 1024);
    run_fresh_case("4.5MB", 4608 * 1024);

    {
        float out[16];
        for (int i = 0; i < 16; i++) out[i] = -777.0f;
        remote_arg p8[2];
        uint32_t dummy[4] = { 0 };
        p8[0].buf.pv = dummy; p8[0].buf.nLen = sizeof(dummy);
        p8[1].buf.pv = out; p8[1].buf.nLen = sizeof(out);
        int rc = rinv(g_h, SC(8, 1, 1), p8);
        printf("HVX FP probe rc=0x%x: scalar_add=%.1f sf_add=%.1f sf_mul=%.1f sf_eq_Vw=%.1f unused=%.1f extractw5=%.1f sf_add2=%.1f int_add=%.0f\n",
               (unsigned)rc, out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7]);
        printf("   want:              2.0       2.0       1.0       1.0       -1.0     1.0        4.5       2130706432\n");
        printf("   hvx_lock rc=%.0f\n", out[8]);
        printf("   union-free: sf_add_bits=%.0f (want 1073741824) sf_mul_bits=%.0f (want 1065353216) one_bits=%.0f\n",
               out[9], out[10], out[11]);
        printf("   clean lock: m1=%.0f m2=%.0f m3=%.0f (rc*1e6 + bits; want rc=0 -> 1073741824)\n", out[21], out[22], out[23]);
        printf("   qf32: add_sf_bits=%.0f (want 1073741824) mul_sf_bits=%.0f (want 1080033280) add_qf32_bits=%.0f cvt_qf32_bits=%.0f\n",
               out[24], out[25], out[26], out[27]);
        printf("   vmin=%.1f (want 1.0) vmax=%.1f (want 3.5)\n", out[17], out[18]);
        printf("   lock modes (rc*1000 + sf_add_bits): ");
        for (int i = 0; i < 5; i++) printf("m%d=%.0f ", i, out[12 + i]);
        printf("\n   (want m*=1073741824 if FP works; rc=1 -> 1000+bits)\n");
    }

    rinv(g_h, SC(4, 0, 0), NULL); /* shutdown */
    rclose(g_h);
    printf("done\n");
    return 0;
}
