/* stream_skel.c - NPU (Hexagon v81 CDSP) weight-streaming probe (2026-12-22).
 *
 * Question it answers: for a small dense model whose decode is one pass of
 * int8 weights per token (e.g. Qwen3-0.6B Q8_0, ~0.6 GB/token), how fast
 * can the HVX units stream + dot those weights out of shared DRAM, and is
 * staging tiles through the 8 MB VTCM ("8 MB stream") any faster?
 *
 * method 2: int8 x int8 matvec over a rpcmem (zero-copy) weight buffer.
 *   pra[0] = W  int8 rows*n (rpcmem)
 *   pra[1] = x  int8 n (n % 128 == 0, n <= 8192)
 *   pra[2] = params uint32[4]: threads, reps, mode, vote
 *            mode 0 = direct HVX loads, 1 = + l2fetch ahead,
 *                 2 = copy each row block into VTCM then dot from VTCM
 *   pra[3] = out: int32 y[rows] then uint32 stats[8] at the end:
 *            [0] hw ticks (19.2 MHz) for all reps  [1] threads used
 *            [2] vtcm ok  [3] clk Hz  [4] vote rc
 * Per-row scale handling of real Q8_0 (fp16 per 32) is not modelled: it is
 * 6% of the bytes; this measures the streaming/dot ceiling.
 */
#include <stdint.h>
#include <stddef.h>
#include <AEEStdDef.h>
#include <AEEStdErr.h>
#include <remote.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <HAP_power.h>

extern int HAP_power_get(void *ctx, HAP_power_response_t *r) __attribute__((weak));
extern uint64_t qurt_sysclock_get_hw_ticks(void) __attribute__((weak));

typedef struct {
    char name[16]; uint8_t tcb_partition, affinity; uint16_t priority;
    uint8_t asid_flags, bus_priority; uint16_t timetest_id;
    uint32_t stack_size; void *stack_addr; uint16_t detachstate, pad;
} f8_qurt_attr_t;
extern int qurt_thread_create(unsigned int *tid, f8_qurt_attr_t *attr,
                              void (*entry)(void *), void *arg) __attribute__((weak));
extern void qurt_thread_exit(int status) __attribute__((weak));
extern unsigned int qurt_thread_get_id(void) __attribute__((weak));
extern int qurt_thread_get_priority(unsigned int tid) __attribute__((weak));

#include <HAP_compute_res.h>

static int pwr_ctx = 0x46380002;
static int vote_turbo(void) {
    if (!HAP_power_set) return -999;
    HAP_power_request_t r;
    __builtin_memset(&r, 0, sizeof r);
    r.type = HAP_power_set_DCVS_v3;
    r.dcvs_v3.set_dcvs_enable = 1;
    r.dcvs_v3.dcvs_enable = 0;
    r.dcvs_v3.dcvs_option = HAP_DCVS_V2_PERFORMANCE_MODE;
    r.dcvs_v3.set_latency = 1;
    r.dcvs_v3.latency = 10;
    r.dcvs_v3.set_core_params = 1;
    r.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
    r.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
    r.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_MAX;
    r.dcvs_v3.set_bus_params = 1;
    r.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
    r.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
    r.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
    r.dcvs_v3.set_sleep_disable = 1;
    r.dcvs_v3.sleep_disable = 1;
    int rc = HAP_power_set(&pwr_ctx, &r);
    HAP_power_request_t m;
    __builtin_memset(&m, 0, sizeof m);
    m.type = HAP_power_set_mips_bw;
    m.mips_bw.set_mips = 1;
    m.mips_bw.mipsPerThread = 2000;
    m.mips_bw.mipsTotal = 12000;
    m.mips_bw.set_bus_bw = 1;
    m.mips_bw.bwBytePerSec = 60000000000ULL;
    m.mips_bw.busbwUsagePercentage = 100;
    m.mips_bw.set_latency = 1;
    m.mips_bw.latency = 10;
    return rc | (HAP_power_set(&pwr_ctx, &m) << 8);
}
static uint32_t clk_hz(void) {
    if (!HAP_power_get) return 0;
    HAP_power_response_t r;
    __builtin_memset(&r, 0, sizeof r);
    r.type = HAP_power_get_clk_Freq;
    return HAP_power_get(&pwr_ctx, &r) == 0 ? r.clkFreqHz : 0;
}

#define NT_MAX 6
#define VT_SLICE (1u << 20)   /* 1 MB of VTCM per thread (x2 halves) */
static uint8_t stacks[NT_MAX][16384] __attribute__((aligned(64)));
static unsigned int tids[NT_MAX];
static volatile uint32_t seq, pending, stop_f, alive;
static int nt_up = 1, run_nt = 1;
static uint8_t xbuf[8192] __attribute__((aligned(128)));
static uint8_t *vtcm; static unsigned int vtcm_ctx;

static struct { const uint8_t *w; int32_t *y; uint32_t n, rows, mode; } job;

static inline int32_t hsum(HVX_Vector v) {
    for (int s = 64; s >= 4; s >>= 1) v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, s));
    return Q6_R_vextract_VR(v, 0);
}

static void dot_rows(const uint8_t *w, int32_t *y, uint32_t r0, uint32_t r1, uint32_t n) {
    const HVX_Vector *xv = (const HVX_Vector *) xbuf;
    const uint32_t nv = n / 128;
    uint32_t r = r0;
    for (; r + 4 <= r1; r += 4) {
        const HVX_Vector *a = (const HVX_Vector *) (w + (size_t) r * n);
        const HVX_Vector *b = a + nv, *c = b + nv, *d = c + nv;
        HVX_Vector s0 = Q6_V_vzero(), s1 = s0, s2 = s0, s3 = s0;
        for (uint32_t i = 0; i < nv; i++) {
            HVX_Vector xx = xv[i];
            s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, a[i], xx);
            s1 = Q6_Vw_vrmpyacc_VwVbVb(s1, b[i], xx);
            s2 = Q6_Vw_vrmpyacc_VwVbVb(s2, c[i], xx);
            s3 = Q6_Vw_vrmpyacc_VwVbVb(s3, d[i], xx);
        }
        y[r] = hsum(s0); y[r + 1] = hsum(s1); y[r + 2] = hsum(s2); y[r + 3] = hsum(s3);
    }
    for (; r < r1; r++) {
        const HVX_Vector *a = (const HVX_Vector *) (w + (size_t) r * n);
        HVX_Vector s0 = Q6_V_vzero();
        for (uint32_t i = 0; i < nv; i++) s0 = Q6_Vw_vrmpyacc_VwVbVb(s0, a[i], xv[i]);
        y[r] = hsum(s0);
    }
}

static void slice(int tid, int nt) {
    const uint32_t r0 = (uint32_t) ((uint64_t) job.rows * tid / nt);
    const uint32_t r1 = (uint32_t) ((uint64_t) job.rows * (tid + 1) / nt);
    const uint32_t n = job.n;
    if (job.mode == 0) { dot_rows(job.w, job.y, r0, r1, n); return; }
    const uint32_t blk = 16;                       /* rows per step */
    if (job.mode == 1) {
        for (uint32_t r = r0; r < r1; r += blk) {
            uint32_t e = r + blk < r1 ? r + blk : r1;
            uint32_t pr = r + 2 * blk;             /* prefetch two blocks ahead */
            if (pr < r1) {
                uint32_t lines = (blk * n) / 128; if (lines > 255) lines = 255;
                uint32_t rt = (128u << 16) | (128u << 8) | lines;
                __asm__ volatile("l2fetch(%0, %1)" :: "r"(job.w + (size_t) pr * n), "r"(rt) : "memory");
            }
            dot_rows(job.w, job.y, r, e, n);
        }
        return;
    }
    /* mode 2: stage blocks into this thread's VTCM slice, then dot from VTCM */
    uint8_t *vt = vtcm + (size_t) tid * VT_SLICE;
    uint32_t vb = VT_SLICE / n; if (vb > 256) vb = 256; vb &= ~3u; if (!vb) vb = 4;
    for (uint32_t r = r0; r < r1; r += vb) {
        uint32_t e = r + vb < r1 ? r + vb : r1;
        const HVX_Vector *s = (const HVX_Vector *) (job.w + (size_t) r * n);
        HVX_Vector *dv = (HVX_Vector *) vt;
        uint32_t nvec = (e - r) * n / 128;
        for (uint32_t i = 0; i < nvec; i++) dv[i] = s[i];
        dot_rows(vt - (size_t) r * n, job.y, r, e, n);
    }
}

static void worker(void *arg) {
    const int tid = (int) (uintptr_t) arg;
    uint32_t last = 0;
    for (;;) {
        uint32_t s = __atomic_load_n(&seq, __ATOMIC_ACQUIRE);
        if (s == last) {
            if (__atomic_load_n(&stop_f, __ATOMIC_ACQUIRE)) break;
            __asm__ volatile("pause(#16)" ::: "memory");
            continue;
        }
        last = s;
        if (__atomic_load_n(&stop_f, __ATOMIC_ACQUIRE)) break;
        if (tid < run_nt) slice(tid, run_nt);
        __atomic_fetch_sub(&pending, 1, __ATOMIC_RELEASE);
    }
    __atomic_fetch_sub(&alive, 1, __ATOMIC_RELEASE);
    if (qurt_thread_exit) qurt_thread_exit(0);
}

static void pool_up(void) {
    if (nt_up > 1 || !qurt_thread_create) return;
    while (__atomic_load_n(&alive, __ATOMIC_ACQUIRE) != 0) __asm__ volatile("pause(#16)" ::: "memory");
    stop_f = 0;
    const int prio = (qurt_thread_get_id && qurt_thread_get_priority)
                   ? qurt_thread_get_priority(qurt_thread_get_id()) : 100;
    int up = 1;
    for (int t = 1; t < NT_MAX; t++) {
        f8_qurt_attr_t a;
        __builtin_memset(&a, 0, sizeof a);
        a.priority = (uint16_t) prio; a.bus_priority = 0xff; a.timetest_id = 0xfffe;
        a.name[0] = 's'; a.name[1] = 't'; a.name[2] = (char) ('0' + t);
        a.stack_addr = stacks[t]; a.stack_size = sizeof stacks[t];
        __atomic_fetch_add(&alive, 1, __ATOMIC_RELEASE);
        if (qurt_thread_create(&tids[t], &a, worker, (void *) (uintptr_t) t) != 0) {
            __atomic_fetch_sub(&alive, 1, __ATOMIC_RELEASE);
            break;
        }
        up++;
    }
    nt_up = up;
}
static void pool_down(void) {
    if (nt_up <= 1) return;
    __atomic_store_n(&stop_f, 1, __ATOMIC_RELEASE);
    __atomic_fetch_add(&seq, 1, __ATOMIC_RELEASE);
    while (__atomic_load_n(&alive, __ATOMIC_ACQUIRE) != 0) __asm__ volatile("pause(#16)" ::: "memory");
    nt_up = 1;
}
static void run(int want) {
    int nt = want < nt_up ? want : nt_up; if (nt < 1) nt = 1;
    run_nt = nt;
    if (nt_up > 1) {
        __atomic_store_n(&pending, (uint32_t) (nt_up - 1), __ATOMIC_RELEASE);
        __atomic_fetch_add(&seq, 1, __ATOMIC_RELEASE);
    }
    slice(0, nt);
    while (nt_up > 1 && __atomic_load_n(&pending, __ATOMIC_ACQUIRE) != 0)
        __asm__ volatile("pause(#1)" ::: "memory");
}

static int vtcm_get(void) {
    if (vtcm) return 1;
    compute_res_attr_t a;
    if (HAP_compute_res_attr_init(&a) != 0) return 0;
    if (HAP_compute_res_attr_set_vtcm_param(&a, NT_MAX * VT_SLICE, 0) != 0) return 0;
    vtcm_ctx = HAP_compute_res_acquire(&a, 100000);
    if (!vtcm_ctx) return 0;
    vtcm = (uint8_t *) HAP_compute_res_attr_get_vtcm_ptr(&a);
    return vtcm != 0;
}

/* method 3: persistent mailbox worker. pra[0] = W, pra[1] = x, pra[2] = mailbox
 * uint32[32] (rpcmem, shared with the CPU): [0] req seq (CPU), [1] rows for the
 * job (0 = empty job), [2] threads, [3] stop, [16] done seq (DSP), [17] jobs done.
 * The invoke returns only when stop is set; one FastRPC call serves any number
 * of jobs. Lines are invalidated / cleaned explicitly in case the CDSP is not
 * I/O-coherent with the CPU caches. */
static inline void dc_inv(const volatile void *p) { __asm__ volatile("dcinva(%0)" :: "r"(p) : "memory"); }
static inline void dc_clean(const volatile void *p) { __asm__ volatile("dccleana(%0)" :: "r"(p) : "memory"); }
static int mailbox_loop(remote_arg *pra) {
    const uint8_t *w = (const uint8_t *) pra[0].buf.pv;
    const uint32_t n = (uint32_t) pra[1].buf.nLen;
    volatile uint32_t *mb = (volatile uint32_t *) pra[2].buf.pv;
    if (!n || n % 128 || n > sizeof xbuf || pra[2].buf.nLen < 128) return AEE_EBADPARM;
    const uint32_t maxrows = (uint32_t) (pra[0].buf.nLen / n);
    static int32_t ybuf[65536] __attribute__((aligned(128)));
    __builtin_memcpy(xbuf, pra[1].buf.pv, n);
    vote_turbo();
    pool_up();
    uint32_t last = 0, jobs = 0;
    for (;;) {
        dc_inv(mb);
        uint32_t r = mb[0];
        if (mb[3]) break;
        if (r == last) { __asm__ volatile("pause(#1)" ::: "memory"); continue; }
        last = r;
        uint32_t rows = mb[1]; if (rows > maxrows) rows = maxrows; if (rows > 65536) rows = 65536;
        if (rows) { job.w = w; job.y = ybuf; job.n = n; job.rows = rows; job.mode = 0; run((int) mb[2]); }
        jobs++;
        mb[17] = jobs; mb[18] = (uint32_t) ybuf[0];
        __atomic_store_n(&mb[16], r, __ATOMIC_RELEASE);
        dc_clean(&mb[16]);
    }
    mb[17] = jobs; dc_clean(&mb[16]);
    return AEE_SUCCESS;
}

__attribute__((visibility("default")))
int f8stream_skel_handle_invoke(remote_handle64 handle, uint32_t _sc, remote_arg *_pra) {
    (void) handle;
    const uint32_t method = REMOTE_SCALARS_METHOD(_sc);
    const uint32_t n_in = REMOTE_SCALARS_INBUFS(_sc);
    if (method == 0) return AEE_SUCCESS;
    if (method == 1) {
        pool_down();
        if (vtcm_ctx) { HAP_compute_res_release(vtcm_ctx); vtcm_ctx = 0; vtcm = 0; }
        return AEE_SUCCESS;
    }
    if (method == 3 && n_in == 3) return mailbox_loop(_pra);
    if (method != 2 || n_in != 3) return AEE_EUNSUPPORTED;
    const uint8_t *w = (const uint8_t *) _pra[0].buf.pv;
    const uint32_t n = (uint32_t) _pra[1].buf.nLen;
    const uint32_t *p = (const uint32_t *) _pra[2].buf.pv;
    int32_t *y = (int32_t *) _pra[3].buf.pv;
    if (!n || n % 128 || n > sizeof xbuf || _pra[2].buf.nLen < 16) return AEE_EBADPARM;
    const uint32_t ycap = (uint32_t) (_pra[3].buf.nLen / 4);
    if (ycap < 9) return AEE_EBADPARM;
    uint32_t rows = (uint32_t) (_pra[0].buf.nLen / n);
    if (rows > ycap - 8) rows = ycap - 8;
    uint32_t *st = (uint32_t *) (y + ycap - 8);
    for (int i = 0; i < 8; i++) st[i] = 0;
    if (p[3]) st[4] = (uint32_t) vote_turbo();
    __builtin_memcpy(xbuf, _pra[1].buf.pv, n);
    uint32_t mode = p[2];
    if (mode == 2) { st[2] = (uint32_t) vtcm_get(); if (!st[2]) mode = 0; }
    if (p[0] > 1) pool_up();
    job.w = w; job.y = y; job.n = n; job.rows = rows; job.mode = mode;
    uint64_t t0 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
    for (uint32_t k = 0; k < (p[1] ? p[1] : 1); k++) run((int) p[0]);
    uint64_t t1 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
    st[0] = (uint32_t) (t1 - t0);
    st[1] = (uint32_t) run_nt;
    st[3] = clk_hz();
    return AEE_SUCCESS;
}
