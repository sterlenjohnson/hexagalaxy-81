/* dq_test.c - exercise the *exact* dspqueue io path the reference engine uses:
 *
 *   host writes x into io_buf, submits a job with the x buffer attached
 *   (FLUSH_SENDER|INVAL_RECIP), skel copies x -> y, cleans y from the DSP
 *   cache, hands y back as a response buffer, host reads y from io_buf.
 *
 * Op 0x7F in q4echo_skel.c does the copy. Test A attaches the x buffer (the
 * engine's behaviour); test B omits it (control: proves the copy is real).
 */
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "q4_npu_cmd.h"

typedef struct dspqueue *dspqueue_t;
typedef void (*dspqueue_cb_t)(dspqueue_t, int, void *);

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
static int (*dq_create)(int, uint32_t, uint32_t, uint32_t, dspqueue_cb_t, dspqueue_cb_t, void *, dspqueue_t *);
static int (*dq_export)(dspqueue_t, uint64_t *);
static int (*dq_write)(dspqueue_t, uint32_t, uint32_t, struct q4_dq_buffer *, uint32_t, const uint8_t *, uint32_t);
static int (*dq_read)(dspqueue_t, uint32_t *, uint32_t, uint32_t *, struct q4_dq_buffer *, uint32_t, uint32_t *, uint8_t *, uint32_t);

static uint64_t g_h;
static const uint32_t IO_SZ = Q4_NPU_IO_TOTAL;

static int dq_call(dspqueue_t q, q4_npu_cmd_t *cmd, struct q4_dq_buffer *tb, uint32_t nb) {
    uint32_t fl = Q4_DQ_PKT_MESSAGE | (nb ? Q4_DQ_PKT_BUFFERS : 0u);
    int rc = dq_write(q, fl, nb, nb ? tb : NULL, sizeof(*cmd), cmd->raw, Q4_DQ_TIMEOUT_NONE);
    if (rc) return rc;
    q4_npu_resp_t resp = {0};
    struct q4_dq_buffer rxb[4];
    uint32_t rfl = 0, rnb = 0, rml = 0;
    rc = dq_read(q, &rfl, 4, &rnb, rxb, sizeof(resp), &rml, (uint8_t *)&resp, Q4_DQ_TIMEOUT_NONE);
    if (rc) return rc;
    return resp.status;
}

/* ---- synthetic Q8 GEMV unit test against the real exec_q8_g64 ---- */
static float bf16_to_f32(uint16_t h) { float f; *(uint32_t *)&f = (uint32_t)h << 16; return f; }
static uint16_t f32_to_bf16(float f) { uint32_t u; *(uint32_t *)&u = f; return (uint16_t)(u >> 16); }

static void run_q8_unit(dspqueue_t q, uint8_t *io, uint32_t io_va) {
    const uint32_t K = 2048, M = 8, NG = 32;
    const uint32_t XO = 0, YO = Q4_NPU_IO_Y_OFF;
    const uint32_t WO = 0x2D0000, SO = 0x300000, BO = 0x310000; /* page-aligned */

    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.hdr.op = 0x80u;
    cmd.gemv.in_dim = K;
    cmd.gemv.group_size = 64;
    cmd.gemv.n_mats = 1;
    cmd.gemv.batch = 1;
    cmd.gemv.x_off = XO;
    cmd.gemv.mats[0] = (q4_mat_desc_t){ io_va + WO, io_va + SO, io_va + BO, M, YO, {0} };

    /* x = all 1.0 -> per group: max=1, sc=1/127, xq=127 -> dot=64*127=8128 */
    for (uint32_t i = 0; i < K; i++) *(float *)(io + XO + i * 4) = 1.0f;
    /* w = all 1 (int8), s = 1.0 bf16, b = 0.0 bf16 */
    memset(io + WO, 1, (size_t)K * M);
    for (uint32_t i = 0; i < M * NG; i++) {
        *(uint16_t *)(io + SO + i * 2) = f32_to_bf16(1.0f);
        *(uint16_t *)(io + BO + i * 2) = f32_to_bf16(0.0f);
    }
    memset(io + YO, 0xCD, M * 4);
    /* flush the inputs host->DSP: unflushed x is STALE (see the trials) */
    int io_fd = rpcmem_to_fd(io);
    /* cache ops are page-granular: one 4K-aligned range covering x/w/s/b */
    uint32_t flush_end = (BO + M * NG * 2 + 4095u) & ~4095u;
    struct q4_dq_buffer tb[1] = {
        { (uint32_t)io_fd, flush_end, 0, Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} },
    };
    int st = dq_call(q, &cmd, tb, 1);
    printf("Q8 unit A (w=1,s=1,b=0): status=%d  y[0..7] =", st);
    for (uint32_t i = 0; i < 8; i++) printf(" %.4f", *(float *)(io + YO + i * 4));
    printf("  | probe: acc0=%.4f xsc*1e3=%.4f xsx=%.1f s0f=%.4f xsclane=%.4f",
           *(float *)(io + 4000000), *(float *)(io + 4000004), *(float *)(io + 4000008),
           *(float *)(io + 4000012), *(float *)(io + 4000016));
    printf(" | Sraw=%.0f S32=%.0f W0=%.0f xq0=%.0f Sdirect=%.0f",
           *(float *)(io + 4000020), *(float *)(io + 4000024), *(float *)(io + 4000028),
           *(float *)(io + 4000032), *(float *)(io + 4000036));
    printf("   want %.4f (2048*1*1/127*32/32... = K*1 = 2048)\n", (float)K);

    /* w = all 2 -> dot doubles -> y = 2K */
    memset(io + WO, 2, (size_t)K * M);
    memset(io + YO, 0xCD, M * 4);
    st = dq_call(q, &cmd, tb, 1);
    printf("Q8 unit B (w=2,s=1,b=0): status=%d  y[0..3] =", st);
    for (uint32_t i = 0; i < 4; i++) printf(" %.4f", *(float *)(io + YO + i * 4));
    printf("   want %.4f\n", (float)(2 * K));

    /* s = 0.5 -> y halves */
    memset(io + WO, 1, (size_t)K * M);
    for (uint32_t i = 0; i < M * NG; i++) *(uint16_t *)(io + SO + i * 2) = f32_to_bf16(0.5f);
    memset(io + YO, 0xCD, M * 4);
    st = dq_call(q, &cmd, tb, 1);
    printf("Q8 unit C (w=1,s=0.5) : status=%d  y[0..3] =", st);
    for (uint32_t i = 0; i < 4; i++) printf(" %.4f", *(float *)(io + YO + i * 4));
    printf("   want %.4f\n", (float)K * 0.5f);

    /* bias: b = 1.0 bf16, s = 0 -> y = xsx (= sum x = K) */
    for (uint32_t i = 0; i < M * NG; i++) {
        *(uint16_t *)(io + SO + i * 2) = f32_to_bf16(0.0f);
        *(uint16_t *)(io + BO + i * 2) = f32_to_bf16(1.0f);
    }
    memset(io + YO, 0xCD, M * 4);
    st = dq_call(q, &cmd, tb, 1);
    printf("Q8 unit D (s=0,b=1)   : status=%d  y[0..3] =", st);
    for (uint32_t i = 0; i < 4; i++) printf(" %.4f", *(float *)(io + YO + i * 4));
    printf("   want %.4f (sum x = K)\n", (float)K);
    (void)bf16_to_f32;
}

/* stage-by-stage probe of the Q8 GEMV math */
static void run_q8_stages(dspqueue_t q, uint8_t *io, uint32_t io_va) {
    const uint32_t K = 2048, M = 8, NG = 32;
    const uint32_t XO = 0, YO = Q4_NPU_IO_Y_OFF;
    const uint32_t WO = 3000000, SO = 3100000;
    for (uint32_t i = 0; i < K; i++) *(float *)(io + XO + i * 4) = 1.0f;
    memset(io + WO, 1, (size_t)K * M);
    for (uint32_t i = 0; i < M * NG; i++) *(uint16_t *)(io + SO + i * 2) = f32_to_bf16(1.0f);

    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.hdr.op = 0x82u;
    cmd.gemv.in_dim = K;
    cmd.gemv.n_mats = 1;
    cmd.gemv.batch = 1;
    cmd.gemv.x_off = XO;
    cmd.gemv.mats[0] = (q4_mat_desc_t){ io_va + WO, io_va + SO, 0, M, YO, {0} };

    const char *names[4] = { "group dots (want 8128)", "bf16 scale load (want 1.0)",
                             "horizontal sf reduce (want 32/64)", "fused lanes (want 64.0)" };
    for (uint32_t st = 1; st <= 4; st++) {
        cmd.gemv.group_size = st;
        memset(io + YO, 0xCD, 128);
        int rc = dq_call(q, &cmd, NULL, 0);
        printf("stage %u %-34s rc=%d:", st, names[st - 1], rc);
        int n = (st == 3) ? 2 : (st == 4 ? 9 : 6);
        for (int i = 0; i < n; i++) printf(" %.1f", *(float *)(io + YO + i * 4));
        printf("\n");
    }
}

static void run_hvx_probe(dspqueue_t q, uint8_t *io, uint32_t io_va) {
    for (uint32_t i = 0; i < 2048; i++) *(float *)(io + i * 4) = 1.0f;
    for (uint32_t i = 0; i < 8 * 32; i++) *(uint16_t *)(io + 3100000 + i * 2) = f32_to_bf16(1.0f);
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.hdr.op = 0x83u;
    int rc = dq_call(q, &cmd, NULL, 0);
    printf("hvx probe rc=%d: raw=%d unpack_lo=%d vasl=%.1f sfadd=%.1f vror=%.1f extractw=%.1f reduce=%.1f eqv=%.1f zadd=%.1f xq0=%d\n",
           rc, (int)*(float *)(io + 4000000), (int)*(float *)(io + 4000004),
           *(float *)(io + 4000008), *(float *)(io + 4000012), *(float *)(io + 4000016),
           *(float *)(io + 4000020), *(float *)(io + 4000024), *(float *)(io + 4000028),
           *(float *)(io + 4000032), (int)*(float *)(io + 4000036));
    printf("   want: raw=0x3f803f80 unpack_lo=0x3f80 vasl=1.0 sfadd=2.0 vror=1.0 extractw=1.0 reduce=32.0 eqv=1.0 zadd=1.0\n");
}

int main(void) {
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
    dq_create = dlsym(lib, "dspqueue_create");
    dq_export = dlsym(lib, "dspqueue_export");
    dq_write = dlsym(lib, "dspqueue_write");
    dq_read = dlsym(lib, "dspqueue_read");
    if (!rsc || !ropen || !rinv || !rclose || !rpcmem_init || !rpcmem_alloc ||
        !rpcmem_to_fd || !fastrpc_mmap || !dq_create || !dq_export || !dq_write || !dq_read) {
        fprintf(stderr, "missing symbols\n"); return 1;
    }

    struct rpc_unsigned_module um = { 3, 1 };
    if (rsc(2, &um, sizeof(um))) { fprintf(stderr, "unsigned_pd failed\n"); return 1; }

    int rc = ropen("file:///libq4echo_skel.so?qwen4_skel_handle_invoke"
                   "&_modver=1.0&_dom=cdsp", &g_h);
    printf("open rc=0x%x\n", (unsigned)rc);
    if (rc || !g_h) return 1;

    rpcmem_init();
    uint8_t *io = rpcmem_alloc(25, 1, (int)IO_SZ);
    if (!io) { fprintf(stderr, "io alloc failed\n"); return 1; }
    int io_fd = rpcmem_to_fd(io);
    if (fastrpc_mmap(3, io_fd, io, 0, IO_SZ, 3)) { fprintf(stderr, "fastrpc_mmap failed\n"); return 1; }

    dspqueue_t q = NULL;
    uint64_t qid = 0;
    if (dq_create(3, 0, 16384, 16384, NULL, NULL, NULL, &q) || dq_export(q, &qid)) {
        fprintf(stderr, "dspqueue create/export failed\n"); return 1;
    }
    printf("dspqueue qid=0x%llx io_fd=%d io_sz=%u\n", (unsigned long long)qid, io_fd, IO_SZ);

    /* init: cin = {qid lo, qid hi, io_fd, io_sz} */
    uint32_t cin[8] = { (uint32_t)qid, (uint32_t)(qid >> 32), (uint32_t)io_fd, IO_SZ, 0, 0, 0, 0 };
    uint32_t cout[8] = { 0 };
    remote_arg pa[2];
    pa[0].buf.pv = cin; pa[0].buf.nLen = sizeof(cin);
    pa[1].buf.pv = cout; pa[1].buf.nLen = sizeof(cout);
    rc = rinv(g_h, SC(2, 1, 1), pa);
    printf("init rc=0x%x threads=%u vtcm=%u pwr=%u dq=%d io_va=0x%08x\n",
           (unsigned)rc, cout[0], cout[1], cout[2], (int)cout[3], cout[4]);
    if (rc || cout[3] != 0 || !cout[4]) return 1;

    run_q8_unit(q, io, cout[4]);
    run_q8_stages(q, io, cout[4]);
    run_hvx_probe(q, io, cout[4]);

    const uint32_t X = 0, Y = Q4_NPU_IO_Y_OFF;
    const uint32_t LEN = 8192;

    for (int trial = 0; trial < 3; trial++) {
        uint8_t pat = (uint8_t)(0x40 + trial * 0x11);
        memset(io + X, pat, LEN);
        memset(io + Y, 0xEE, LEN);   /* host-touched y, like the engine */

        q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
        cmd.hdr.op = 0x7Fu;
        cmd.gemv.x_off = X;
        cmd.gemv.in_dim = LEN;
        cmd.gemv.n_mats = 1;
        cmd.gemv.mats[0].y_off = Y;

        struct q4_dq_buffer tb = { (uint32_t)io_fd, LEN, X,
                                   Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
        int st = dq_call(q, &cmd, &tb, 1);
        size_t bad = 0, first = 0;
        for (uint32_t i = 0; i < LEN; i++) if (io[Y + i] != pat) { if (!bad) first = i; bad++; }
        printf("trial %d WITH x-buffer  : status=%d %s (bad=%zu/%u, first=%zu got=0x%02x want=0x%02x)\n",
               trial, st, bad ? "STALE" : "VISIBLE", bad, LEN, first, io[Y + first], pat);

        memset(io + X, pat ^ 0xFF, LEN);
        memset(io + Y, 0xEE, LEN);
        st = dq_call(q, &cmd, NULL, 0);
        bad = 0; first = 0;
        for (uint32_t i = 0; i < LEN; i++) if (io[Y + i] != (uint8_t)(pat ^ 0xFF)) { if (!bad) first = i; bad++; }
        printf("trial %d NO x-buffer    : status=%d %s (bad=%zu/%u)\n",
               trial, st, bad ? "STALE (expected)" : "VISIBLE", bad, LEN);
    }

    rinv(g_h, SC(4, 0, 0), NULL);
    rclose(g_h);
    printf("done\n");
    return 0;
}
