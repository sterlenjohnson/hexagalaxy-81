/* hmx_probe_host.c - runs hmx_probe_skel.c and checks the PRM FP16 example:
 * out[sp][ch] = (sp + 0.01*ch) * ch, result layout = activation layout
 * (2 spatials per 128 B vector, channel-major inside). */
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct { void *pv; size_t nLen; } remote_buf;
typedef union { remote_buf buf; uint32_t h; } remote_arg;
#define MAKE_SC(m, i, o) ((((uint32_t)(m)) & 0x1fu) << 24 | (((uint32_t)(i)) & 0xffu) << 16 | (((uint32_t)(o)) & 0xffu) << 8)
struct rpc_unsigned_module { int domain; int enable; };

static float h2f(uint16_t h) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0) v = ldexpf((float) m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = ldexpf((float) (m | 1024), (int) e - 25);
    return s ? -v : v;
}

static int check(const char *name, const uint16_t *r) {
    int bad = 0, nz = 0; double maxrel = 0;
    for (int vec = 0; vec < 16; vec++)
        for (int ch = 0; ch < 32; ch++)
            for (int k = 0; k < 2; k++) {
                int sp = vec * 2 + k;
                float got = h2f(r[(vec * 32 + ch) * 2 + k]);
                float want = ((float) sp + ch * 0.01f) * (float) ch;
                if (got != 0) nz++;
                double err = fabs(got - want), rel = err / (fabs(want) > 1 ? fabs(want) : 1);
                if (rel > maxrel) maxrel = rel;
                if (rel > 4e-3) {
                    if (bad < 6) printf("  %s mismatch sp=%d ch=%d got %g want %g (raw 0x%04x)\n", name, sp, ch, got, want, r[(vec * 32 + ch) * 2 + k]);
                    bad++;
                }
            }
    printf("%s: %d/1024 bad, %d nonzero, max rel err %.2e\n", name, bad, nz, maxrel);
    return bad;
}

int main(void) {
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
    int orc = ropen("file://libhmxprobe_skel.so?hmxprobe_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0", &hd);
    if (orc || !hd) { fprintf(stderr, "open failed rc=0x%x\n", orc); return 1; }
    size_t nb = 64 + 2 * 2048;
    uint8_t *buf = ralloc(25, 1, (int) nb);
    memset(buf, 0, nb);
    remote_arg a[1]; a[0].buf.pv = buf; a[0].buf.nLen = nb;
    int rc = rinv(hd, MAKE_SC(2, 0, 1), a);
    uint32_t *st = (uint32_t *) buf;
    printf("invoke rc=0x%x magic=0x%x stage=%u\n", rc, st[0], st[11]);
    printf("power rc=%d attr_init=%d vtcm_param=%d hmx_param=%d ctx=0x%x vtcm=0x%08x hmx_lock=%d\n",
           (int) st[1], (int) st[2], (int) st[3], (int) st[4], st[5], st[6], (int) st[7]);
    int bad = 0;
    if (st[8]) bad += check("path A (cvt.hf + mxmem=cvt)", (uint16_t *) (buf + 64));
    if (st[9]) bad += check("path B (mxmem:after.hf = acc)", (uint16_t *) (buf + 64 + 2048));
    if (st[10]) {
        double s = st[10] / 19.2e6;
        printf("timing: 1000 x 32x32x32 fp16 multiplies in %.1f us -> %.1f GFLOP/s (2*32768 flop each)\n",
               s * 1e6, 1000.0 * 2 * 32768 / s / 1e9);
    }
    /* method 3: GEMM throughput (deep form), 384 tiles = a 12288 x 2048 matrix */
    memset(buf, 0, 64); st[15] = 384;
    rc = rinv(hd, MAKE_SC(3, 0, 1), a);
    printf("gemm: rc=0x%x magic=0x%x stage=%u ctx=0x%x lock=%d tiles=%u bad=%u first=0x%04x\n",
           rc, st[0], st[10], st[7], (int) st[8], st[4], st[5], st[6]);
    if (st[10] >= 2) {
        const int reps[3] = { 1, 4, 16 };
        for (int r = 0; r < 3; r++) {
            double s = st[1 + r] / 19.2e6;
            double macs = (double) reps[r] * st[4] * 32.0 * 2048.0 * 32.0;
            printf("  %2d sweep(s): %8.1f us  -> %.2f us/sweep, %.2f TMAC/s fp16 (32-token tile)\n",
                   reps[r], s * 1e6, s * 1e6 / reps[r], macs / s / 1e12);
        }
    }
    rinv(hd, MAKE_SC(1, 0, 0), a);
    rclose(hd);
    return bad ? 2 : (st[8] && st[9] ? 0 : 3);
}
