/* f8npu_skel.c - persistent NPU (Hexagon v81 CDSP) worker for fold8 (2026-12-22).
 *
 * One FastRPC invoke (method 3) starts a worker that serves jobs through a
 * shared-memory mailbox until told to stop (round trip ~1 us instead of a
 * ~0.4 ms FastRPC call per job). Job: Q4_K matmul over a row-block-repacked
 * weight copy in the shared arena, 1..4 tokens, hi/lo (int16-equivalent)
 * activations.
 *
 *   pra[0] = arena (rpcmem): weights, activations, outputs; jobs use offsets
 *   pra[1] = mailbox uint32[64] (rpcmem)
 *     [0] req seq (CPU)   [3] stop
 *     [4] w_off  [5] nblk (32-row blocks)  [6] nsb (superblocks per row)
 *     [7] T      [8] x_off  [9] y_off   [10] y_stride (floats per token)
 *     [11] threads  [12] rows (valid rows, <= 32*nblk)
 *     [16] done seq (DSP)  [17] jobs  [18] hw ticks of last job
 *
 * Weight layout per (block b of 32 rows, superblock s), 4864 bytes:
 *   qs:   32 vectors of 128 B: vector k4, lane r = Q4_K qs bytes 4k4..4k4+3 of row r
 *   sc:   8 groups x 32 rows bytes (6-bit scales)
 *   mn:   8 groups x 32 rows bytes (6-bit mins)
 *   d:    32 floats, dmin: 32 floats
 * Q4_K qs byte k: low nibble = element 64(k/32) + k%32, high = that + 32.
 * Activations per token, per superblock s: dy (float, x = dy*(64*xh + xl)),
 *   xh[256] int8, xl[256] int8, qbh[8] int16 (sum xh per group), qbl[8] int16.
 *   => stride per token-superblock: 4 + 256 + 256 + 16 + 16 = 548 -> padded 576.
 * y[t*y_stride + row] = dy-scaled result (float).
 */
#include <stdint.h>
#include <stddef.h>
#include <AEEStdDef.h>
#include <AEEStdErr.h>
#include <remote.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <HAP_power.h>
#include <HAP_compute_res.h>

#define BLK_BYTES 4864
#define XSB 576
#define NT_MAX 6

extern uint64_t qurt_sysclock_get_hw_ticks(void) __attribute__((weak));
typedef struct {
    char name[16]; uint8_t tcb_partition, affinity; uint16_t priority;
    uint8_t asid_flags, bus_priority; uint16_t timetest_id;
    uint32_t stack_size; void *stack_addr; uint16_t detachstate, pad;
} f8_qurt_attr_t;
extern int qurt_thread_create(unsigned int *tid, f8_qurt_attr_t *attr,
                              void (*entry)(void *), void *arg) __attribute__((weak));
extern void qurt_thread_exit(int status) __attribute__((weak));
extern int qurt_timer_sleep(unsigned long long us) __attribute__((weak));
extern unsigned int qurt_thread_get_id(void) __attribute__((weak));
extern int qurt_thread_get_priority(unsigned int tid) __attribute__((weak));

static int pwr_ctx = 0x46380003;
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
/* mode (mailbox word 14): 0 = max (core+bus pinned at MAX, sleep off,
 * 60 GB/s - the original vote), 1 = nom, 2 = svs: a target corner with DCVS
 * on and sleep allowed, so idle DSP and DDR clocks can drop */
static int vote_mode(int mode) {
    if (mode == 0) return vote_turbo();
    if (!HAP_power_set) return -999;
    const int tc = mode == 1 ? HAP_DCVS_VCORNER_NOM : HAP_DCVS_VCORNER_SVS;
    HAP_power_request_t r;
    __builtin_memset(&r, 0, sizeof r);
    r.type = HAP_power_set_DCVS_v3;
    r.dcvs_v3.set_dcvs_enable = 1;
    r.dcvs_v3.dcvs_enable = 1;
    r.dcvs_v3.dcvs_option = HAP_DCVS_V2_POWER_SAVER_MODE;
    r.dcvs_v3.set_latency = 1;
    r.dcvs_v3.latency = 100;
    r.dcvs_v3.set_core_params = 1;
    r.dcvs_v3.core_params.target_corner = tc;
    r.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_SVS2;
    r.dcvs_v3.core_params.max_corner = tc;
    r.dcvs_v3.set_bus_params = 1;
    r.dcvs_v3.bus_params.target_corner = tc;
    r.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_SVS2;
    r.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
    r.dcvs_v3.set_sleep_disable = 1;
    r.dcvs_v3.sleep_disable = 0;
    return HAP_power_set(&pwr_ctx, &r);
}

static inline void dc_inv(const volatile void *p) { __asm__ volatile("dcinva(%0)" :: "r"(p) : "memory"); }
static inline void dc_clean(const volatile void *p) { __asm__ volatile("dccleana(%0)" :: "r"(p) : "memory"); }
static void inv_range(const void *p, size_t n) {
    uintptr_t a = (uintptr_t) p & ~(uintptr_t) 63, e = (uintptr_t) p + n;
    for (; a < e; a += 64) dc_inv((const void *) a);
}
static void clean_range(const void *p, size_t n) {
    uintptr_t a = (uintptr_t) p & ~(uintptr_t) 63, e = (uintptr_t) p + n;
    for (; a < e; a += 64) dc_clean((const void *) a);
}

static struct {
    const uint8_t *w; const uint8_t *x; float *y;
    uint32_t nblk, nsb, T, ystride, rows, dbg;
} job;

/* one 32-row block, all superblocks, T tokens */
static void q4k_block(uint32_t b) {
    const uint32_t nsb = job.nsb, T = job.T;
    const uint8_t *wb = job.w + (size_t) b * nsb * BLK_BYTES;
    float acc[4][32] __attribute__((aligned(128)));
    for (uint32_t t = 0; t < T; t++) for (int r = 0; r < 32; r++) acc[t][r] = 0.0f;
    const HVX_Vector m15 = Q6_Vb_vsplat_R(0x0f);
    for (uint32_t s = 0; s < nsb; s++, wb += BLK_BYTES) {
        const HVX_Vector *qv = (const HVX_Vector *) wb;
        const uint8_t *scb = wb + 4096, *mnb = wb + 4096 + 256;
        const float *dd = (const float *) (wb + 4096 + 512), *dm = dd + 32;
        /* scales / mins as word vectors: group g lanes = rows */
        HVX_Vector scw[8], mnw[8];
        for (int h = 0; h < 2; h++) {
            HVX_VectorPair p = Q6_Wuh_vunpack_Vub(*(const HVX_Vector *) (scb + 128 * h));
            HVX_VectorPair q0 = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(p)), q1 = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(p));
            scw[4 * h + 0] = Q6_V_lo_W(q0); scw[4 * h + 1] = Q6_V_hi_W(q0);
            scw[4 * h + 2] = Q6_V_lo_W(q1); scw[4 * h + 3] = Q6_V_hi_W(q1);
            HVX_VectorPair pm = Q6_Wuh_vunpack_Vub(*(const HVX_Vector *) (mnb + 128 * h));
            HVX_VectorPair m0 = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(pm)), m1 = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(pm));
            mnw[4 * h + 0] = Q6_V_lo_W(m0); mnw[4 * h + 1] = Q6_V_hi_W(m0);
            mnw[4 * h + 2] = Q6_V_lo_W(m1); mnw[4 * h + 3] = Q6_V_hi_W(m1);
        }
        HVX_Vector Sh[4], Sl[4], Mh[4], Ml[4];
        for (uint32_t t = 0; t < T; t++) { Sh[t] = Q6_V_vzero(); Sl[t] = Sh[t]; Mh[t] = Sh[t]; Ml[t] = Sh[t]; }
        for (int c = 0; c < 4; c++) {
            HVX_Vector L[8], H[8];
            for (int k = 0; k < 8; k++) {
                HVX_Vector v = qv[8 * c + k];
                L[k] = Q6_V_vand_VV(v, m15);
                H[k] = Q6_Vub_vlsr_VubR(v, 4);
            }
            if (job.dbg & 2) { HVX_Vector z = Q6_V_vzero(); for (int k = 0; k < 8; k++) z = Q6_V_vor_VV(z, Q6_V_vor_VV(L[k], H[k])); Sh[0] = Q6_V_vor_VV(Sh[0], z); continue; }
            for (uint32_t t = 0; t < T; t++) {
                const uint8_t *xs = job.x + ((size_t) t * nsb + s) * XSB;
                const uint8_t *xh = xs + 4, *xl = xs + 4 + 256;
                HVX_Vector aLh = Q6_V_vzero(), aLl = aLh, aHh = aLh, aHl = aLh;
                for (int k = 0; k < 8; k++) {
                    const int e = c * 64 + k * 4;
                    aLh = Q6_Vw_vrmpyacc_VwVubRb(aLh, L[k], *(const int32_t *) (xh + e));
                    aLl = Q6_Vw_vrmpyacc_VwVubRb(aLl, L[k], *(const int32_t *) (xl + e));
                    aHh = Q6_Vw_vrmpyacc_VwVubRb(aHh, H[k], *(const int32_t *) (xh + e + 32));
                    aHl = Q6_Vw_vrmpyacc_VwVubRb(aHl, H[k], *(const int32_t *) (xl + e + 32));
                }
                Sh[t] = Q6_Vw_vmpyieacc_VwVwVuh(Sh[t], aLh, scw[2 * c]);
                Sh[t] = Q6_Vw_vmpyieacc_VwVwVuh(Sh[t], aHh, scw[2 * c + 1]);
                Sl[t] = Q6_Vw_vmpyieacc_VwVwVuh(Sl[t], aLl, scw[2 * c]);
                Sl[t] = Q6_Vw_vmpyieacc_VwVwVuh(Sl[t], aHl, scw[2 * c + 1]);
            }
        }
        if (job.dbg & 1) { *(HVX_Vector *) acc[0] = Q6_V_vor_VV(*(HVX_Vector *) acc[0], Sh[0]); continue; }
        for (uint32_t t = 0; t < T; t++) {
            const uint8_t *xs = job.x + ((size_t) t * nsb + s) * XSB;
            const int16_t *qbh = (const int16_t *) (xs + 4 + 512), *qbl = qbh + 8;
            for (int g = 0; g < 8; g++) {
                Mh[t] = Q6_Vw_vmpyiacc_VwVwRh(Mh[t], mnw[g], (int32_t) (uint16_t) qbh[g] | ((int32_t) qbh[g] << 16));
                Ml[t] = Q6_Vw_vmpyiacc_VwVwRh(Ml[t], mnw[g], (int32_t) (uint16_t) qbl[g] | ((int32_t) qbl[g] << 16));
            }
            /* S = 64*Sh + Sl, M = 64*Mh + Ml (both < 2^31), then
             * acc += (dy*d)*S - (dy*dmin)*M in qf32, kept as IEEE between steps */
            HVX_Vector S = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(Sh[t], 6), Sl[t]);
            HVX_Vector M = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(Mh[t], 6), Ml[t]);
            const float dy = *(const float *) xs;
            HVX_Vector vdy = Q6_V_vsplat_R(*(const int32_t *) &dy);
            HVX_Vector Dy = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *) dd, vdy));
            HVX_Vector DMy = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *) dm, vdy));
            HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(Dy, Q6_Vsf_equals_Vw(S));
            HVX_Vector p2 = Q6_Vqf32_vmpy_VsfVsf(DMy, Q6_Vsf_equals_Vw(M));
            HVX_Vector df = Q6_Vqf32_vsub_Vqf32Vqf32(p1, p2);
            HVX_Vector *av = (HVX_Vector *) acc[t];
            *av = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(df, *av));
        }
    }
    const uint32_t r0 = b * 32;
    for (uint32_t t = 0; t < T; t++) {
        float *y = job.y + (size_t) t * job.ystride + r0;
        uint32_t nr = job.rows - r0 < 32 ? job.rows - r0 : 32;
        for (uint32_t r = 0; r < nr; r++) y[r] = acc[t][r];
    }
}

static inline void pf_block(uint32_t b) {
    const uint8_t *p = job.w + (size_t) b * job.nsb * BLK_BYTES;
    uint32_t lines = job.nsb * BLK_BYTES / 128;
    for (uint32_t o = 0; o < lines; o += 255) {
        uint32_t h = lines - o < 255 ? lines - o : 255;
        uint32_t rt = (128u << 16) | (128u << 8) | h;
        __asm__ volatile("l2fetch(%0, %1)" :: "r"(p + (size_t) o * 128), "r"(rt) : "memory");
    }
}
static void slice(int tid, int nt) {
    uint32_t b0 = (uint32_t) ((uint64_t) job.nblk * tid / nt), b1 = (uint32_t) ((uint64_t) job.nblk * (tid + 1) / nt);
    const uint32_t ahead = job.dbg >> 8 ? job.dbg >> 8 : 1;
    if (!(job.dbg & 4)) for (uint32_t k = 0; k < ahead && b0 + k < b1; k++) pf_block(b0 + k);
    for (uint32_t b = b0; b < b1; b++) {
        if (!(job.dbg & 4) && b + ahead < b1) pf_block(b + ahead);
        q4k_block(b);
    }
    if (b1 > b0) {
        const uint32_t r0 = b0 * 32, r1 = b1 * 32 < job.rows ? b1 * 32 : job.rows;
        for (uint32_t t = 0; t < job.T; t++) clean_range(job.y + (size_t) t * job.ystride + r0, (r1 - r0) * 4);
    }
}

/* ---- thread pool (same scheme as stream_skel) ---- */
static uint8_t stacks[NT_MAX][32768] __attribute__((aligned(128)));
static unsigned int tids[NT_MAX];
static volatile uint32_t seq, pending, stop_f, alive;
static int nt_up = 1, run_nt = 1;
static uint32_t seq_base;
static volatile uint32_t idle_f;   /* set by the serve loop after IDLE_TICKS without a job: everyone sleeps-polls */   /* seq when the pool came up: a re-created worker must not take an old seq for a job */
static void worker(void *arg) {
    const int tid = (int) (uintptr_t) arg;
    uint32_t last = seq_base;
    for (;;) {
        uint32_t s = __atomic_load_n(&seq, __ATOMIC_ACQUIRE);
        if (s == last) {
            if (__atomic_load_n(&stop_f, __ATOMIC_ACQUIRE)) break;
            if (idle_f && qurt_timer_sleep) qurt_timer_sleep(100);
            else __asm__ volatile("pause(#1)" ::: "memory");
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
    stop_f = 0; pending = 0;
    seq_base = __atomic_load_n(&seq, __ATOMIC_ACQUIRE);
    const int prio = (qurt_thread_get_id && qurt_thread_get_priority) ? qurt_thread_get_priority(qurt_thread_get_id()) : 100;
    int up = 1;
    for (int t = 1; t < NT_MAX; t++) {
        f8_qurt_attr_t a;
        __builtin_memset(&a, 0, sizeof a);
        a.priority = (uint16_t) prio; a.bus_priority = 0xff; a.timetest_id = 0xfffe;
        a.name[0] = 'f'; a.name[1] = '8'; a.name[2] = (char) ('0' + t);
        a.stack_addr = stacks[t]; a.stack_size = sizeof stacks[t];
        __atomic_fetch_add(&alive, 1, __ATOMIC_RELEASE);
        if (qurt_thread_create(&tids[t], &a, worker, (void *) (uintptr_t) t) != 0) { __atomic_fetch_sub(&alive, 1, __ATOMIC_RELEASE); break; }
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
    while (nt_up > 1 && __atomic_load_n(&pending, __ATOMIC_ACQUIRE) != 0) __asm__ volatile("pause(#1)" ::: "memory");
}

static int serve(remote_arg *pra) {
    uint8_t *arena = (uint8_t *) pra[0].buf.pv;
    const size_t asz = pra[0].buf.nLen;
    volatile uint32_t *mb = (volatile uint32_t *) pra[1].buf.pv;
    if (pra[1].buf.nLen < 256) return AEE_EBADPARM;
    dc_inv(mb);
    vote_mode((int) mb[14]);
    pool_up();
    /* The DSP resets the session (host sees ECONNRESET) once a single invoke
     * runs ~10 s, so return while idle after EPOCH_TICKS (2 s at 19.2 MHz);
     * the host thread re-invokes at once. Resume from the done seq so a job
     * posted across the gap is neither lost nor run twice. */
    dc_inv(mb);
    uint32_t last = mb[16], jobs = 0, spin = 0;
    const uint64_t EPOCH_TICKS = 2ull * 19200000ull, IDLE_TICKS = 96000;   /* 2 s, 5 ms */
    uint64_t e0 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0, tl = e0;
    for (;;) {
        dc_inv(mb);
        uint32_t r = mb[0];
        if (mb[3]) break;
        if (r == last) {
            /* spin for IDLE_TICKS (5 ms) after a job - decode jobs come faster
             * than that - then sleep-poll at 100 us so a phone that is
             * prefilling on the CPU, or idle, does not pay for a spinning DSP */
            if (idle_f) qurt_timer_sleep(100);
            else __asm__ volatile("pause(#1)" ::: "memory");
            if ((idle_f || (++spin & 1023) == 0) && qurt_sysclock_get_hw_ticks) {
                uint64_t now = qurt_sysclock_get_hw_ticks();
                if (now - e0 > EPOCH_TICKS) break;
                if (!idle_f && qurt_timer_sleep && now - tl > IDLE_TICKS) idle_f = 1;
            }
            continue;
        }
        idle_f = 0;
        last = r;
        inv_range((const void *) &mb[0], 64);
        uint32_t T = mb[7] < 1 ? 1 : mb[7] > 4 ? 4 : mb[7];
        size_t wo = mb[4], xo = mb[8], yo = mb[9];
        size_t wsz = (size_t) mb[5] * mb[6] * BLK_BYTES, xsz = (size_t) T * mb[6] * XSB;
        int ok = wo + wsz <= asz && xo + xsz <= asz && yo + (size_t) T * mb[10] * 4 <= asz && mb[12] <= mb[5] * 32;
        uint64_t t0 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
        if (ok && mb[5]) {
            inv_range(arena + xo, xsz);
            job.w = arena + wo; job.x = arena + xo; job.y = (float *) (arena + yo);
            job.nblk = mb[5]; job.nsb = mb[6]; job.dbg = mb[13]; job.T = T; job.ystride = mb[10]; job.rows = mb[12];
            run((int) (mb[11] ? mb[11] : NT_MAX));
        }
        uint64_t t1 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
        jobs++;
        mb[17] = jobs; mb[18] = (uint32_t) (t1 - t0); mb[19] = ok;
        __atomic_store_n(&mb[16], r, __ATOMIC_RELEASE);
        dc_clean(&mb[16]);
        tl = t1;
        if (t1 && t1 - e0 > EPOCH_TICKS) break;   /* busy too: end the epoch between jobs */
    }
    pool_down();
    if (jobs) { mb[17] = jobs; dc_clean(&mb[16]); }
    return AEE_SUCCESS;
}

__attribute__((visibility("default")))
int f8npu_skel_handle_invoke(remote_handle64 handle, uint32_t _sc, remote_arg *_pra) {
    (void) handle;
    const uint32_t method = REMOTE_SCALARS_METHOD(_sc);
    if (method == 0) return AEE_SUCCESS;
    if (method == 3 && REMOTE_SCALARS_INBUFS(_sc) == 2) return serve(_pra);
    return AEE_EUNSUPPORTED;
}
