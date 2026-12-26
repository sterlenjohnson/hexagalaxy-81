/*
 * Minimal custom FastRPC skeleton for the Fold 8 Ultra (SM-F976U / canoe /
 * Hexagon v81) HTP proof-of-execution.
 *
 * This file is intentionally tiny: it proves that an unsigned, app-private
 * skeleton can be loaded and executed on the CDSP user PD through the FastRPC
 * AIDL HAL, without root and without QNN.
 *
 * Entry ABI for a remote_handle64 interface:
 *   int <iface>_skel_handle_invoke(remote_handle64 handle,
 *                                  uint32_t _sc,
 *                                  remote_arg *_pra);
 *
 * Scalar layout follows Qualcomm's FastRPC remote scalars:
 *   method = REMOTE_SCALARS_METHOD(_sc)
 *   method 0 / 1 are open / close (returned as success here; this stateless
 *   demo does not keep per-handle DSP state).
 *   method 2: weighted signed checksum of an int32 input buffer, plus
 *   metadata written to the output buffer.
 *   method 3: int8 matrix-vector product (same shape as the Adreno GPU
 *   proof), used to compare CPU, GPU and NPU on identical data.
 *   method 4: IQ1_S dequant + dot product with an f32 activation row.
 *   method 5: IQ1_M dequant + dot product with an f32 activation row.
 *   method 6: RMSNorm over an f32 row with an f32 weight row and epsilon.
 *   method 7: batched IQ1_S matvec - ONE call computes y[r]=dot(W_row_r, x)
 *             for every weight row (HVX-vectorized dequant+dot when built with
 *             -DFOLD8_USE_HVX; scalar dot otherwise).  Amortizes the ~0.3 ms
 *             FastRPC dispatch cost that dominates the per-row method 4.
 *   method 8: fused expert triple - ONE call computes the whole IQ1_S expert
 *             FFN (gate/up dots, silu*up, down dot) for one expert; n and nff
 *             must both be multiples of QK_K.
 *   method 10: INTEGER-ONLY batched IQ1_S matvec (v81 HVX-FP is dead):
 *             host-quantized int8 x, scalar vrmpybsu dots, scalar-f32 epilogue.
 *   method 9: cost-model echo probe (O(1) DSP work) used to separate FastRPC
 *             dispatch overhead from per-byte buffer-copy cost.
 *
 * Build: see run_fastrpc_test.sh. Termux clang 21 supports only up to
 * hexagonv79, so this ELF is v79; the v81 HTP loader accepts it.
 */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>

#include <AEEStdDef.h>
#include <AEEStdErr.h>
#include <remote.h>

#include "iq1s_grid.h"

#define QK_K 256
#define IQ1S_DELTA 0.125f

static inline uint16_t ld16(const uint8_t *p) {
    return (uint16_t) (p[0] | ((uint16_t) p[1] << 8));
}

static inline float f32_from_bits(uint32_t u) {
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t) (h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1f;
    uint32_t m = h & 0x3ff;
    uint32_t u;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            m <<= 1;
            int shift = 0;
            while (!(m & 0x400)) { m <<= 1; shift++; }
            m &= 0x3ff;
            u = s | (uint32_t) (127 - 15 - shift) << 23 | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    return f32_from_bits(u);
}

/* The skel links only libc: seed from the exponent bits, then Newton. */
static inline float sqrtf_local(float x) {
    if (x <= 0.0f) return 0.0f;
    uint32_t u;
    __builtin_memcpy(&u, &x, sizeof(u));
    u = (u >> 1) + 0x1fbd1df5u;
    float y = f32_from_bits(u);
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    return y;
}

/* exp / sigmoid / silu for the fused-expert method, mirroring src/qwen4.c
 * silu_f() = x * sigmoid_f(x).  exp via 2^(x*log2e): reduce to 2^r on
 * r in [-0.5,0.5] (deg-4 poly, ~1e-7) and scale by 2^k via the exponent
 * field.  Clamped to the range where sigmoid saturates anyway. */
static inline float exp_local(float x) {
    if (x <= -60.0f) return 0.0f;
    if (x >= 60.0f) return 1.7e26f; /* > float-safe; silu saturates anyway */
    const float y = x * 1.4426950408889634f;          /* x * log2(e) */
    const float kf = (y >= 0.0f) ? (float) (int) (y + 0.5f)
                                 : (float) (int) (y - 0.5f);
    const int k = (int) kf;
    const float r = y - kf;                            /* [-0.5, 0.5] */
    const float r2 = r * r;
    /* 2^r = e^(r ln2), degree-4 Taylor about 0 */
    const float p = 1.0f + r * 0.6931471805599453f
                  + r2 * (0.2402265069591007f + r * 0.05550410866482158f
                         + r2 * 0.009618129157134399f);
    uint32_t u;
    __builtin_memcpy(&u, &p, sizeof(u));
    u += (uint32_t) k << 23;                           /* multiply by 2^k */
    return f32_from_bits(u);
}

static inline float sigmoid_local(float x) {
    if (x >= 0.0f) {
        float z = exp_local(-x);
        return 1.0f / (1.0f + z);
    }
    float z = exp_local(x);
    return z / (1.0f + z);
}

static inline float silu_local(float x) { return x * sigmoid_local(x); }

/* IQ1_S dequant + dot, mirroring src/quant.c dot_iq1_s() exactly. */
static float dot_iq1_s(const uint8_t *p, const float *x, uint32_t n) {
    float s = 0.0f;
    for (uint32_t b = 0; b < n / QK_K; b++, p += 50, x += QK_K) {
        const float d = fp16_to_f32(ld16(p));
        const uint8_t *qs = p + 2;
        const uint8_t *qh = p + 34;
        for (int ib = 0; ib < 8; ib++) {
            const uint16_t h = ld16(qh + 2 * ib);
            const float dl = d * (float) (2 * ((h >> 12) & 7) + 1);
            const float delta = (h & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 4; l++) {
                const unsigned idx =
                    (unsigned) qs[4 * ib + l] | (((h >> (3 * l)) & 7) << 8);
                const int8_t *grid = iq1s_grid_bytes[idx];
                const float *xp = x + ib * 32 + l * 8;
                for (int j = 0; j < 8; j++)
                    s += dl * ((float) grid[j] + delta) * xp[j];
            }
        }
    }
    return s;
}

/* IQ1_M dequant + dot, mirroring src/quant.c dot_iq1_m() exactly. */
static float dot_iq1_m(const uint8_t *p, const float *x, uint32_t n) {
    float s = 0.0f;
    for (uint32_t b = 0; b < n / QK_K; b++, p += 56, x += QK_K) {
        const uint8_t *qs_base = p;
        const uint8_t *qh_base = p + 32;
        const uint8_t *scales = p + 48;
        uint16_t sc[4];
        for (int k = 0; k < 4; k++) sc[k] = ld16(scales + 2 * k);
        const uint16_t su = (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                                       ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
        const float d = fp16_to_f32(su);
        for (int ib = 0; ib < 8; ib++) {
            const uint8_t *qs = qs_base + 4 * ib;
            const uint8_t *qh = qh_base + 2 * ib;
            const float dl1 =
                d * (float) (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 7) + 1);
            const float dl2 =
                d * (float) (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1);
            const unsigned idx[4] = {
                qs[0] | (((unsigned) qh[0] & 7) << 8),
                qs[1] | ((((unsigned) qh[0] >> 4) & 7) << 8),
                qs[2] | (((unsigned) qh[1] & 7) << 8),
                qs[3] | ((((unsigned) qh[1] >> 4) & 7) << 8),
            };
            const float delta[4] = {
                (qh[0] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA,
                (qh[0] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA,
                (qh[1] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA,
                (qh[1] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA,
            };
            for (int l = 0; l < 4; l++) {
                const float dl = (l < 2) ? dl1 : dl2;
                const int8_t *grid = iq1s_grid_bytes[idx[l]];
                const float *xp = x + ib * 32 + l * 8;
                for (int j = 0; j < 8; j++)
                    s += dl * ((float) grid[j] + delta[l]) * xp[j];
            }
        }
    }
    return s;
}

/* Same math as src/qwen4.c rmsnorm_f(). */
static void rmsnorm_f32(const float *x, const float *w, float *y,
                        uint32_t n, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; i++) ss += x[i] * x[i];
    const float inv = 1.0f / sqrtf_local(ss / (float) n + eps);
    for (uint32_t i = 0; i < n; i++) y[i] = x[i] * inv * w[i];
}

/* ---------------------------------------------------------------------------
 * HVX (128-byte vector) acceleration for the batched IQ1_S matvec.
 *
 * Termux clang 21 only emits HVX for 128-byte vectors (32/64-byte vectors are
 * scalarized), so every arithmetic step below works on a full 32-float
 * (128-byte) vector.  The ternary codebook is pre-converted to a float LUT
 * (2048 rows x 8 floats) so dequant needs no int8->float widening: each 8-value
 * grid row is a plain 32-byte copy, then one vector FMA scales it by dl and
 * adds dl*delta.  A running 32-float accumulator is horizontally summed once
 * per row.  Compiled only when FOLD8_USE_HVX is defined; the scalar
 * dot_iq1_s() above stays as the fallback path.
 * ------------------------------------------------------------------------ */
#if defined(FOLD8_USE_HVX)

typedef float hv32f __attribute__((vector_size(128))); /* 32 floats = 128 B */

/* Float mirror of iq1s_grid_bytes (value == (float)grid), built once. */
static float grid_f32[2048][8];
static int grid_f32_ready = 0;

static void build_grid_f32(void) {
    for (int i = 0; i < 2048; i++)
        for (int j = 0; j < 8; j++)
            grid_f32[i][j] = (float) iq1s_grid_bytes[i][j];
    grid_f32_ready = 1;
}

static inline hv32f hv_load(const float *p) {
    hv32f v;
    __builtin_memcpy(&v, p, 128);
    return v;
}

/* dot(W_row, x) for one IQ1_S row, HVX-vectorized.  Mirrors dot_iq1_s(). */
static float dot_iq1_s_row_hvx(const uint8_t *p, const float *x, uint32_t n) {
    hv32f acc = (hv32f) { 0 };
    for (uint32_t b = 0; b < n / QK_K; b++, p += 50, x += QK_K) {
        const float d = fp16_to_f32(ld16(p));
        const uint8_t *qs = p + 2;
        const uint8_t *qh = p + 34;
        for (int ib = 0; ib < 8; ib++) {
            const uint16_t h = ld16(qh + 2 * ib);
            const float dl = d * (float) (2 * ((h >> 12) & 7) + 1);
            const float delta = (h & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
            const float base = dl * delta;
            float wt[32] __attribute__((aligned(128)));
            const unsigned i0 = (unsigned) qs[4 * ib + 0] | (((h >> 0) & 7) << 8);
            const unsigned i1 = (unsigned) qs[4 * ib + 1] | (((h >> 3) & 7) << 8);
            const unsigned i2 = (unsigned) qs[4 * ib + 2] | (((h >> 6) & 7) << 8);
            const unsigned i3 = (unsigned) qs[4 * ib + 3] | (((h >> 9) & 7) << 8);
            __builtin_memcpy(&wt[0], &grid_f32[i0 & 2047], 32);
            __builtin_memcpy(&wt[8], &grid_f32[i1 & 2047], 32);
            __builtin_memcpy(&wt[16], &grid_f32[i2 & 2047], 32);
            __builtin_memcpy(&wt[24], &grid_f32[i3 & 2047], 32);
            hv32f w = hv_load(wt);
            w = w * dl + base;                 /* 128B broadcast FMA */
            acc = acc + w * hv_load(x + ib * 32); /* 128B FMA accumulate */
        }
    }
    float t[32] __attribute__((aligned(128)));
    __builtin_memcpy(t, &acc, 128);
    float s = 0.0f;
    for (int i = 0; i < 32; i++) s += t[i];
    return s;
}

#endif /* FOLD8_USE_HVX */


/* ---------------------------------------------------------------------------
 * Method 10: INTEGER-ONLY batched IQ1_S matvec (2026-12-18).
 *
 * The v81 CDSP unsigned PD returns 0/NaN for EVERY HVX float op (.sf and
 * qf32; docs/ref-hexagon-qwen4.md Phase 5), so no float vector code may run
 * here. The ternary dot is pure integer: the host quantizes x per 32-block
 * (q4_quant_row_i8: xq int8, scale sx) and sends exact f32 block sums bs
 * and int32 block sums qsum = sum(xq). On the DSP, grid+1 in {0,1,2} is an
 * unsigned byte, so the scalar M-slot op vrmpybsu (8 signed x unsigned
 * byte MACs -> 2 words) gives  sum((g+1)*xq)  and  sum(g*xq) = that - qsum.
 * The per-32 epilogue  s += isum*(dl*sx) + dl*delta*bs  is SCALAR float
 * (works on this DSP) - identical formula to src/quant.c
 * q4_dot_row_iq1_s_int8, so the CPU int8 path is the exact reference.
 * Compiled with vectorization disabled for this function (no HVX .sf).
 * ------------------------------------------------------------------------ */
static uint64_t iq1s_gp1[2048];        /* grid + 1, 8 unsigned bytes per row */
static int iq1s_gp1_ready = 0;

static void build_iq1s_gp1(void) {
    for (int i = 0; i < 2048; i++) {
        uint64_t v = 0;
        for (int j = 0; j < 8; j++)
            v |= (uint64_t) (uint8_t) (iq1s_grid_bytes[i][j] + 1) << (8 * j);
        iq1s_gp1[i] = v;
    }
    iq1s_gp1_ready = 1;
}

/* xq is copied once per call into this 8-aligned buffer so the inner loop
 * uses memd loads (FastRPC gives no alignment guarantee). */
#define IQ1S_INT_NMAX 8192
static uint64_t iq1s_xq_al[IQ1S_INT_NMAX / 8];
static inline uint64_t ld64u(const int8_t *p) {
    return *(const uint64_t *) __builtin_assume_aligned(p, 8);
}

__attribute__((noinline))
static float dot_iq1_s_row_int(const uint8_t *p, const int8_t *xq,
                               const float *sx, const float *bs,
                               const int32_t *qsum, uint32_t n) {
    /* One chain per row: a 2-chain (even/odd sub-block) variant measured
     * SLOWER on one HW thread (2.35 vs 2.15 us/row, register spills), so
     * parallelism comes from the 6-thread pool instead. Same formula and
     * order as src/quant.c q4_dot_row_iq1_s_int8. */
    float s = 0.0f;
#pragma clang loop vectorize(disable) interleave(disable)
    for (uint32_t b = 0; b < n / QK_K; b++, p += 50, xq += QK_K,
                                        sx += 8, bs += 8, qsum += 8) {
        const float d = fp16_to_f32(ld16(p));
        const uint8_t *qs = p + 2;
        const uint8_t *qh = p + 34;
#pragma clang loop vectorize(disable) interleave(disable) unroll(disable)
        for (int ib = 0; ib < 8; ib++) {
            const uint16_t h = ld16(qh + 2 * ib);
            const float dl = d * (float) (2 * ((h >> 12) & 7) + 1);
            const float delta = (h & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
            const int8_t *xb = xq + ib * 32;
            const unsigned i0 = (unsigned) qs[4 * ib + 0] | (((h >> 0) & 7) << 8);
            const unsigned i1 = (unsigned) qs[4 * ib + 1] | (((h >> 3) & 7) << 8);
            const unsigned i2 = (unsigned) qs[4 * ib + 2] | (((h >> 6) & 7) << 8);
            const unsigned i3 = (unsigned) qs[4 * ib + 3] | (((h >> 9) & 7) << 8);
            long long acc = 0;
            acc = __builtin_HEXAGON_M5_vrmacbsu(acc, (long long) ld64u(xb + 0),  (long long) iq1s_gp1[i0]);
            acc = __builtin_HEXAGON_M5_vrmacbsu(acc, (long long) ld64u(xb + 8),  (long long) iq1s_gp1[i1]);
            acc = __builtin_HEXAGON_M5_vrmacbsu(acc, (long long) ld64u(xb + 16), (long long) iq1s_gp1[i2]);
            acc = __builtin_HEXAGON_M5_vrmacbsu(acc, (long long) ld64u(xb + 24), (long long) iq1s_gp1[i3]);
            const int32_t isum = (int32_t) (uint32_t) acc + (int32_t) (uint32_t) ((uint64_t) acc >> 32)
                               - qsum[ib];
            s += (float) isum * (dl * sx[ib]);
            s += dl * delta * bs[ib];
        }
    }
    return s;
}

/* ---- persistent DSP worker pool for method 10 (qurt, weak-linked) ----
 * Same qurt_thread_attr_t layout / spin protocol as the reference engine
 * (refs/hexagon-qwen4 npu_turbo_skel.c), which runs on this v81 CDSP.
 * Workers spin with pause() between jobs; method 1 (close) stops them. */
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

#define F8_NT 6
static uint8_t f8_stacks[F8_NT][16384] __attribute__((aligned(64)));
static unsigned int f8_tids[F8_NT];
static volatile uint32_t f8_seq, f8_pending, f8_stop, f8_alive;
static int f8_nt = 1;              /* threads actually running (1 = no pool) */
static int f8_run_nt = 1;          /* slices for the current job (1 = caller only) */

static struct {
    const uint8_t *w; const int8_t *xq; const float *sx, *bs;
    const int32_t *qsum; float *y; uint32_t n, rows, row_bytes;
} f8_job;

static void f8_slice(int tid, int nt) {
    const uint32_t r0 = (uint32_t) ((uint64_t) f8_job.rows * tid / nt);
    const uint32_t r1 = (uint32_t) ((uint64_t) f8_job.rows * (tid + 1) / nt);
    for (uint32_t r = r0; r < r1; r++)
        f8_job.y[r] = dot_iq1_s_row_int(f8_job.w + (size_t) r * f8_job.row_bytes,
                                        f8_job.xq, f8_job.sx, f8_job.bs,
                                        f8_job.qsum, f8_job.n);
}

static void f8_worker(void *arg) {
    const int tid = (int) (uintptr_t) arg;
    uint32_t last = 0;
    for (;;) {
        uint32_t s = __atomic_load_n(&f8_seq, __ATOMIC_ACQUIRE);
        if (s == last) {
            if (__atomic_load_n(&f8_stop, __ATOMIC_ACQUIRE)) break;
            __asm__ volatile("pause(#16)" ::: "memory");
            continue;
        }
        last = s;
        if (__atomic_load_n(&f8_stop, __ATOMIC_ACQUIRE)) break;
        f8_slice(tid, f8_run_nt);
        __atomic_fetch_sub(&f8_pending, 1, __ATOMIC_RELEASE);
    }
    __atomic_fetch_sub(&f8_alive, 1, __ATOMIC_RELEASE);
    if (qurt_thread_exit) qurt_thread_exit(0);
}

static void f8_pool_up(void) {
    if (f8_nt > 1 || !qurt_thread_create) return;
    /* never reuse a stack while a previous worker is still exiting */
    while (__atomic_load_n(&f8_alive, __ATOMIC_ACQUIRE) != 0)
        __asm__ volatile("pause(#16)" ::: "memory");
    f8_stop = 0;
    const int prio = (qurt_thread_get_id && qurt_thread_get_priority)
                   ? qurt_thread_get_priority(qurt_thread_get_id()) : 100;
    int up = 1;
    for (int t = 1; t < F8_NT; t++) {
        f8_qurt_attr_t a;
        __builtin_memset(&a, 0, sizeof a);
        a.priority = (uint16_t) prio; a.bus_priority = 0xff; a.timetest_id = 0xfffe;
        a.name[0] = 'f'; a.name[1] = '8'; a.name[2] = (char) ('0' + t);
        a.stack_addr = f8_stacks[t]; a.stack_size = sizeof f8_stacks[t];
        __atomic_fetch_add(&f8_alive, 1, __ATOMIC_RELEASE);
        if (qurt_thread_create(&f8_tids[t], &a, f8_worker, (void *) (uintptr_t) t) != 0) {
            __atomic_fetch_sub(&f8_alive, 1, __ATOMIC_RELEASE);
            break;
        }
        up++;
    }
    f8_nt = up;   /* workers read f8_nt only after a seq bump */
}

static void f8_pool_down(void) {
    if (f8_nt <= 1) return;
    __atomic_store_n(&f8_stop, 1, __ATOMIC_RELEASE);
    __atomic_fetch_add(&f8_seq, 1, __ATOMIC_RELEASE);
    while (__atomic_load_n(&f8_alive, __ATOMIC_ACQUIRE) != 0)
        __asm__ volatile("pause(#16)" ::: "memory");
    f8_nt = 1;
}

static void f8_run(int want) {
    /* want == 1 runs on the caller only (no seq bump: idle workers keep
     * spinning, nothing is torn down). */
    const int nt = (want > 1) ? f8_nt : 1;
    f8_run_nt = nt;
    if (nt > 1) {
        __atomic_store_n(&f8_pending, (uint32_t) (nt - 1), __ATOMIC_RELEASE);
        __atomic_fetch_add(&f8_seq, 1, __ATOMIC_RELEASE);
    }
    f8_slice(0, nt);
    while (nt > 1 && __atomic_load_n(&f8_pending, __ATOMIC_ACQUIRE) != 0)
        __asm__ volatile("pause(#1)" ::: "memory");
}

/* One IQ1_S row dot, HVX when available else scalar. */
static inline float iq1s_dot_row(const uint8_t *p, const float *x, uint32_t n) {
#if defined(FOLD8_USE_HVX)
    return dot_iq1_s_row_hvx(p, x, n);
#else
    return dot_iq1_s(p, x, n);
#endif
}


#if defined(FOLD8_USE_HVX)
/* ---------------------------------------------------------------------------
 * Method 11: v81 HVX float probe, in-register only (2026-12-18).
 * The v81 PRM (80-N3040-23) has NO IEEE-output arithmetic (Vd.sf=vadd/vmpy
 * (Vu.sf,Vv.sf) are absent); every add/mul writes qf32, whose v81 register
 * form carries 4 hidden extended bits (Vu.x, vgetqfext/vsetqfext) that a
 * plain vmem store drops. So qf32 results must be converted to IEEE
 * (Vd.sf=Vu.qf32) IN REGISTER before any store. Each test below keeps the
 * chain in registers and stores only the final IEEE/int vector. Lane 0 of
 * each result goes to out[t]; out[31] = magic.
 * ------------------------------------------------------------------------ */
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

static inline uint32_t f2u(float f) { uint32_t u; __builtin_memcpy(&u, &f, 4); return u; }

__attribute__((noinline))
static void hvx_fp_probe(uint32_t *out) {
    HVX_Vector res[16] __attribute__((aligned(128)));
    const HVX_Vector a = Q6_V_vsplat_R((int) f2u(1.5f));
    const HVX_Vector b = Q6_V_vsplat_R((int) f2u(2.25f));
    const HVX_Vector w3 = Q6_V_vsplat_R(3);
    /* 0: int -> sf (reported working)                     expect 3.0  */
    res[0] = Q6_Vsf_equals_Vw(w3);
    /* 1: qf32 = sf + sf, -> sf in register                 expect 3.75 */
    res[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
    /* 2: qf32 = sf * sf, -> sf                             expect 3.375 */
    res[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
    /* 3: qf32 chain: (a*b) + (a+b), all qf32, -> sf        expect 7.125 */
    res[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                 Q6_Vqf32_vmpy_VsfVsf(a, b), Q6_Vqf32_vadd_VsfVsf(a, b)));
    /* 4: raw qf32 bits of a+b (stored: ext bits lost)       info only  */
    res[4] = Q6_Vqf32_vadd_VsfVsf(a, b);
    /* 5: ext bits of a+b expanded 1 bit/byte                info only  */
    res[5] = Q6_V_vgetqfext_VR(Q6_Vqf32_vadd_VsfVsf(a, b), 0x01010101);
    /* 6: sf -> qf32 (a + 0.0) -> sf round trip                       expect 1.5  */
    res[6] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, Q6_V_vsplat_R(0)));
    /* 7: loop accumulate 32x (a*b) in qf32, then -> sf      expect 108  */
    {
        HVX_Vector acc = Q6_Vqf32_vadd_VsfVsf(Q6_V_vsplat_R(0), Q6_V_vsplat_R(0));
        for (int i = 0; i < 32; i++)
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(a, b));
        res[7] = Q6_Vsf_equals_Vqf32(acc);
    }
    /* 8: v79-only IEEE-output add (absent from v81 PRM)     v79: 3.75  */
    res[8] = Q6_Vsf_vadd_VsfVsf(a, b);
    /* 9: v79-only IEEE-output mul                           v79: 3.375 */
    res[9] = Q6_Vsf_vmpy_VsfVsf(a, b);
    /* 10: sf -> w (IEEE to int)                             expect 3    */
    res[10] = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, a)));
    for (int t = 0; t < 11; t++) {
        uint32_t tmp[32] __attribute__((aligned(128)));
        __builtin_memcpy(tmp, &res[t], 128);
        out[t] = tmp[0];
        out[16 + t] = tmp[7] ^ tmp[0];  /* lanes uniform? expect 0      */
    }
    out[31] = 0x51F3B0B5u;
}
#endif


/* ---------------------------------------------------------------------------
 * Method 12: DSP clock-vote probe (2026-12-18).
 *   in  pra[0] = uint32 mode: 0 = measure only, 1 = reference engine's raw
 *                128-byte DCVS_v3 vote (qwen4_skel.c set_turbo_power),
 *                2 = SDK-struct DCVS_v3 vote (core+bus TURBO_PLUS..MAX,
 *                DCVS off, sleep disabled, latency 10us) + mips/bw vote,
 *                3 = release (DCVS_v3 init defaults)
 *   out pra[n_in] = uint32[16]: [0] rc vote1 [1] rc vote2 [2] clkHz before
 *                [3] clkHz after [4] loop qtimer ticks [5] loop pcycles
 *                [6..12] HAP_power_request_t field offsets (layout check)
 *                [13] sizeof(HAP_power_request_t) [15] magic
 * ------------------------------------------------------------------------ */
#include <HAP_power.h>
extern int HAP_power_get(void *ctx, HAP_power_response_t *r) __attribute__((weak));
extern uint64_t qurt_sysclock_get_hw_ticks(void) __attribute__((weak));
static int f8_pwr_ctx = 0x46380001;

static uint32_t f8_clk_hz(void) {
    if (!HAP_power_get) return 0;
    HAP_power_response_t r;
    __builtin_memset(&r, 0, sizeof r);
    r.type = HAP_power_get_clk_Freq;
    return HAP_power_get(&f8_pwr_ctx, &r) == 0 ? r.clkFreqHz : 0;
}

static void f8_loop_time(uint32_t *ticks, uint32_t *cyc) {
    uint64_t t0 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
    uint64_t c0, c1; __asm__ volatile("%0 = c15:14" : "=r"(c0));
    uint32_t x = 1;
    __asm__ volatile("loop0(1f, %1)\n1:\n{ %0 = add(%0, #1) }:endloop0\n"
                     : "+r"(x) : "r"(4000000) : "lc0", "sa0");
    __asm__ volatile("%0 = c15:14" : "=r"(c1));
    uint64_t t1 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
    *ticks = (uint32_t) (t1 - t0); *cyc = (uint32_t) (c1 - c0) + (x & 0);
}

static int f8_vote_sdk(void) {
    HAP_power_request_t r;
    __builtin_memset(&r, 0, sizeof r);
    r.type = HAP_power_set_DCVS_v3;
    r.dcvs_v3.set_dcvs_enable = 1;
    r.dcvs_v3.dcvs_enable = 0;              /* hold the voted corner */
    r.dcvs_v3.dcvs_option = HAP_DCVS_V2_PERFORMANCE_MODE;
    r.dcvs_v3.set_latency = 1;
    r.dcvs_v3.latency = 10;                 /* us: no deep sleep */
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
    return HAP_power_set(&f8_pwr_ctx, &r);
}

static int f8_vote_mips(void) {
    HAP_power_request_t r;
    __builtin_memset(&r, 0, sizeof r);
    r.type = HAP_power_set_mips_bw;
    r.mips_bw.set_mips = 1;
    r.mips_bw.mipsPerThread = 2000;
    r.mips_bw.mipsTotal = 12000;
    r.mips_bw.set_bus_bw = 1;
    r.mips_bw.bwBytePerSec = 60000000000ULL;
    r.mips_bw.busbwUsagePercentage = 100;
    r.mips_bw.set_latency = 1;
    r.mips_bw.latency = 10;
    return HAP_power_set(&f8_pwr_ctx, &r);
}

static int f8_vote_ref_raw(int *rc2) {
    uint8_t req[128] __attribute__((aligned(8)));
    for (int i = 0; i < 128; i++) req[i] = 0;
    req[0x00] = 0x0c; req[0x08] = 1; req[0x09] = 0;
    req[0x10] = 1; req[0x14] = 7; req[0x15] = 7; req[0x16] = 7;
    req[0x24] = 1; req[0x28] = 7; req[0x29] = 7; req[0x2a] = 7;
    req[0x3c] = 1; req[0x40] = 7; req[0x41] = 7; req[0x42] = 7;
    req[0x54] = 1; req[0x55] = 1;
    int rc1 = HAP_power_set(&f8_pwr_ctx, (HAP_power_request_t *) (void *) req);
    for (int i = 0; i < 128; i++) req[i] = 0;
    req[0x00] = 0x01; req[0x08] = 1;
    *(uint32_t *) (req + 0x0c) = 2000u; *(uint32_t *) (req + 0x10) = 2000u;
    req[0x14] = 1; *(uint64_t *) (req + 0x18) = 60000000000ULL;
    *(uint16_t *) (req + 0x20) = 100u;
    *rc2 = HAP_power_set(&f8_pwr_ctx, (HAP_power_request_t *) (void *) req);
    return rc1;
}

static void f8_clock_probe(uint32_t mode, uint32_t *o) {
    o[2] = f8_clk_hz();
    int rc1 = 0, rc2 = 0;
    if (!HAP_power_set) { rc1 = rc2 = -999; }
    else if (mode == 1) rc1 = f8_vote_ref_raw(&rc2);
    else if (mode == 2) { rc1 = f8_vote_sdk(); rc2 = f8_vote_mips(); }
    else if (mode == 3) {
        HAP_power_request_t r; __builtin_memset(&r, 0, sizeof r);
        HAP_power_set_dcvs_v3_init(&r);
        r.dcvs_v3.set_dcvs_enable = 1; r.dcvs_v3.dcvs_enable = 1;
        r.dcvs_v3.dcvs_option = HAP_DCVS_V2_POWER_SAVER_MODE;
        rc1 = HAP_power_set(&f8_pwr_ctx, &r);
    }
    o[0] = (uint32_t) rc1; o[1] = (uint32_t) rc2;
    f8_loop_time(&o[4], &o[5]);          /* warm-up + let DCVS settle */
    f8_loop_time(&o[4], &o[5]);
    o[3] = f8_clk_hz();
    o[6]  = (uint32_t) __builtin_offsetof(HAP_power_request_t, dcvs_v3);
    o[7]  = (uint32_t) __builtin_offsetof(HAP_power_request_t, dcvs_v3.set_latency);
    o[8]  = (uint32_t) __builtin_offsetof(HAP_power_request_t, dcvs_v3.set_core_params);
    o[9]  = (uint32_t) __builtin_offsetof(HAP_power_request_t, dcvs_v3.core_params);
    o[10] = (uint32_t) __builtin_offsetof(HAP_power_request_t, dcvs_v3.set_bus_params);
    o[11] = (uint32_t) __builtin_offsetof(HAP_power_request_t, dcvs_v3.bus_params);
    o[12] = (uint32_t) __builtin_offsetof(HAP_power_request_t, dcvs_v3.set_sleep_disable);
    o[13] = (uint32_t) sizeof(HAP_power_request_t);
    o[15] = 0xC10CC10Cu;
}

__attribute__((visibility("default")))
int fold8_iface_skel_handle_invoke(remote_handle64 handle,
                                   uint32_t _sc,
                                   remote_arg *_pra) {
    (void) handle;

    const uint32_t method = REMOTE_SCALARS_METHOD(_sc);
    const uint32_t n_in = REMOTE_SCALARS_INBUFS(_sc);
    const uint32_t n_out = REMOTE_SCALARS_OUTBUFS(_sc);

    if (method == 0 || method == 1) {
        /* open / close. The only DSP-side state is the method-10 worker
         * pool, stopped on close. */
        if (method == 1) f8_pool_down();
        return AEE_SUCCESS;
    }

    if (method < 2 || method > 12) {
        return AEE_EUNSUPPORTED;
    }

    if (_pra == 0 || n_in < 1 || n_out < 1) {
        return AEE_EBADPARM;
    }

    if (method == 3) {
        /* int8 matrix-vector product: pra[0]=A rows x n, pra[1]=x n,
         * pra[n_in]=y rows (int32). */
        if (n_in < 2) return AEE_EBADPARM;

        const signed char *A = (const signed char *) _pra[0].buf.pv;
        const signed char *x = (const signed char *) _pra[1].buf.pv;
        int32_t *y = (int32_t *) _pra[n_in].buf.pv;
        const uint32_t n = (uint32_t) _pra[1].buf.nLen;
        const uint32_t rows_a = (uint32_t) (_pra[0].buf.nLen / (n ? n : 1));
        const uint32_t rows_y = (uint32_t) (_pra[n_in].buf.nLen / sizeof(int32_t));
        const uint32_t rows = rows_a < rows_y ? rows_a : rows_y;

        for (uint32_t r = 0; r < rows; r++) {
            int32_t acc = 0;
            const signed char *ar = A + (size_t) r * n;
            for (uint32_t j = 0; j < n; j++) {
                acc += (int32_t) ar[j] * (int32_t) x[j];
            }
            y[r] = acc;
        }
        return AEE_SUCCESS;
    }

    if (method == 4 || method == 5) {
        /* IQ1 low-bit dot: pra[0]=blocks, pra[1]=x f32, pra[n_in]=y f32. */
        if (n_in < 2) return AEE_EBADPARM;

        const uint8_t *w = (const uint8_t *) _pra[0].buf.pv;
        const float *x = (const float *) _pra[1].buf.pv;
        float *y = (float *) _pra[n_in].buf.pv;
        const uint32_t block = (method == 4) ? 50u : 56u;
        uint32_t n = (uint32_t) (_pra[1].buf.nLen / sizeof(float));
        const uint32_t nw = (uint32_t) (_pra[0].buf.nLen / block);
        const uint32_t cap = (uint32_t) (_pra[n_in].buf.nLen / sizeof(float));

        if (n > nw * QK_K) n = nw * QK_K;
        n -= n % QK_K;
        if (cap < 1 || n == 0) return AEE_EBADPARM;

        y[0] = (method == 4) ? dot_iq1_s(w, x, n) : dot_iq1_m(w, x, n);
        if (cap > 1) y[1] = (float) n;
        return AEE_SUCCESS;
    }

    if (method == 6) {
        /* RMSNorm: pra[0]=x f32, pra[1]=weight f32, pra[2]=eps f32,
         * pra[n_in]=y f32. */
        if (n_in < 3) return AEE_EBADPARM;

        const float *x = (const float *) _pra[0].buf.pv;
        const float *w = (const float *) _pra[1].buf.pv;
        const float *ep = (const float *) _pra[2].buf.pv;
        float *y = (float *) _pra[n_in].buf.pv;
        uint32_t n = (uint32_t) (_pra[0].buf.nLen / sizeof(float));
        const uint32_t nw = (uint32_t) (_pra[1].buf.nLen / sizeof(float));
        const uint32_t ny = (uint32_t) (_pra[n_in].buf.nLen / sizeof(float));

        if (_pra[2].buf.nLen < sizeof(float) || ep == 0) return AEE_EBADPARM;
        if (n > nw) n = nw;
        if (n > ny) n = ny;
        if (n == 0) return AEE_EBADPARM;

        rmsnorm_f32(x, w, y, n, ep[0]);
        return AEE_SUCCESS;
    }

    if (method == 7) {
        /* Batched IQ1_S matvec: ONE call computes y[0..rows-1] = dot(W_row_r, x)
         * for every weight row.  Protocol (sizes derived from nLen, matching
         * method 4's style):
         *   pra[0]    = weights, nLen = rows * row_bytes, row_bytes = 50*(n/256)
         *   pra[1]    = x,       nLen = n * sizeof(float)
         *   pra[n_in] = y,       nLen = (rows + 2) * sizeof(float); the trailing
         *              two floats are a status header y[n]=n and y[n+1]=rows.
         * HVX-vectorized when FOLD8_USE_HVX is set, else the scalar dot. */
        if (n_in < 2) return AEE_EBADPARM;

        const uint8_t *w = (const uint8_t *) _pra[0].buf.pv;
        const float *x = (const float *) _pra[1].buf.pv;
        float *y = (float *) _pra[n_in].buf.pv;
        const uint32_t n = (uint32_t) (_pra[1].buf.nLen / sizeof(float));
        const uint32_t ycap = (uint32_t) (_pra[n_in].buf.nLen / sizeof(float));

        if (n == 0 || n % QK_K != 0 || ycap < 2) return AEE_EBADPARM;
        const uint32_t row_bytes = (n / QK_K) * 50u;
        const uint32_t rows_w = (uint32_t) (_pra[0].buf.nLen / row_bytes);
        const uint32_t cap = ycap - 2u;
        const uint32_t rows = rows_w < cap ? rows_w : cap;
        if (rows == 0 || row_bytes == 0) return AEE_EBADPARM;

#if defined(FOLD8_USE_HVX)
        if (!grid_f32_ready) build_grid_f32();
#endif
        for (uint32_t r = 0; r < rows; r++) {
            const uint8_t *row = w + (size_t) r * row_bytes;
#if defined(FOLD8_USE_HVX)
            y[r] = dot_iq1_s_row_hvx(row, x, n);
#else
            y[r] = dot_iq1_s(row, x, n);
#endif
        }
        y[ycap - 2u] = (float) n;
        y[ycap - 1u] = (float) rows;
        return AEE_SUCCESS;
    }

    if (method == 8) {
        /* Fused expert triple in ONE call (one expert per call):
         *   gate[r] = dot(W1_row_r, x);  up[r] = dot(W2_row_r, x)
         *   hidden[r] = silu(gate[r]) * up[r]
         *   y[i] = dot(W3_row_i, hidden)
         * Shapes: W1,W2 = nff rows x row_bytes(n); W3 = n rows x row_bytes(nff).
         *   pra[0]=W1, pra[1]=W2, pra[2]=W3, pra[3]=x (n f32),
         *   pra[n_in]=y (n f32 + 2-float header: y[n]=n, y[n+1]=nff).
         * n and nff must both be multiples of QK_K. */
        if (n_in < 4) return AEE_EBADPARM;

        const uint8_t *W1 = (const uint8_t *) _pra[0].buf.pv;
        const uint8_t *W2 = (const uint8_t *) _pra[1].buf.pv;
        const uint8_t *W3 = (const uint8_t *) _pra[2].buf.pv;
        const float *x = (const float *) _pra[3].buf.pv;
        float *y = (float *) _pra[n_in].buf.pv;
        const uint32_t n = (uint32_t) (_pra[3].buf.nLen / sizeof(float));
        const uint32_t ycap = (uint32_t) (_pra[n_in].buf.nLen / sizeof(float));

        if (n == 0 || n % QK_K != 0 || ycap < n + 2) return AEE_EBADPARM;
        const uint32_t rb1 = (n / QK_K) * 50u;          /* W1/W2 row bytes */
        const uint32_t nff = (uint32_t) (_pra[0].buf.nLen / rb1);
        if (nff == 0 || nff % QK_K != 0) return AEE_EBADPARM;
        const uint32_t rb3 = (nff / QK_K) * 50u;        /* W3 row bytes */
        if (_pra[1].buf.nLen < (size_t) rb1 * nff) return AEE_EBADPARM;
        if (_pra[2].buf.nLen < (size_t) rb3 * n) return AEE_EBADPARM;

#if defined(FOLD8_USE_HVX)
        if (!grid_f32_ready) build_grid_f32();
#endif
        float *hidden = (float *) malloc((size_t) nff * sizeof(float));
        if (!hidden) return AEE_EBADPARM;
        for (uint32_t r = 0; r < nff; r++) {
            const float g = iq1s_dot_row(W1 + (size_t) r * rb1, x, n);
            const float u = iq1s_dot_row(W2 + (size_t) r * rb1, x, n);
            hidden[r] = silu_local(g) * u;
        }
        for (uint32_t i = 0; i < n; i++)
            y[i] = iq1s_dot_row(W3 + (size_t) i * rb3, hidden, nff);
        y[ycap - 2u] = (float) n;
        y[ycap - 1u] = (float) nff;
        free(hidden);
        return AEE_SUCCESS;
    }

    if (method == 12) {
        if (_pra[n_in].buf.nLen < 64 || _pra[0].buf.nLen < 4) return AEE_EBADPARM;
        uint32_t o[16];
        for (int i = 0; i < 16; i++) o[i] = 0;
        f8_clock_probe(*(const uint32_t *) _pra[0].buf.pv, o);
        __builtin_memcpy(_pra[n_in].buf.pv, o, 64);
        return AEE_SUCCESS;
    }

    if (method == 11) {
        /* HVX float probe: pra[n_in] = out, >= 32 uint32. */
        if (_pra[n_in].buf.nLen < 128) return AEE_EBADPARM;
#if defined(FOLD8_USE_HVX)
        uint32_t o[32];
        for (int i = 0; i < 32; i++) o[i] = 0;
        hvx_fp_probe(o);
        __builtin_memcpy(_pra[n_in].buf.pv, o, 128);
        return AEE_SUCCESS;
#else
        return AEE_EUNSUPPORTED;
#endif
    }

    if (method == 10) {
        /* Integer-only batched IQ1_S matvec (see dot_iq1_s_row_int).
         *   pra[0] = weights, rows * 50*(n/256) bytes
         *   pra[1] = xq int8, nLen = n
         *   pra[2] = meta: float sx[n/32], float bs[n/32], int32 qsum[n/32]
         *   pra[n_in] = y f32, (rows + 2); y[rows]=n, y[rows+1]=rows. */
        if (n_in < 3) return AEE_EBADPARM;
        const uint8_t *w = (const uint8_t *) _pra[0].buf.pv;
        const int8_t *xq = (const int8_t *) _pra[1].buf.pv;
        const uint32_t n = (uint32_t) _pra[1].buf.nLen;
        float *y = (float *) _pra[n_in].buf.pv;
        const uint32_t ycap = (uint32_t) (_pra[n_in].buf.nLen / sizeof(float));
        if (n == 0 || n % QK_K != 0 || ycap < 3) return AEE_EBADPARM;
        const uint32_t nb32 = n / 32;
        if (_pra[2].buf.nLen < (size_t) nb32 * 12) return AEE_EBADPARM;
        const float *sx = (const float *) _pra[2].buf.pv;
        const float *bs = sx + nb32;
        const int32_t *qsum = (const int32_t *) (bs + nb32);
        const uint32_t row_bytes = (n / QK_K) * 50u;
        const uint32_t rows_w = (uint32_t) (_pra[0].buf.nLen / row_bytes);
        const uint32_t cap = ycap - 2u;
        const uint32_t rows = rows_w < cap ? rows_w : cap;
        if (rows == 0) return AEE_EBADPARM;
        if (n > IQ1S_INT_NMAX) return AEE_EBADPARM;
        if (!iq1s_gp1_ready) build_iq1s_gp1();
        __builtin_memcpy(iq1s_xq_al, xq, n);
        const int8_t *xa = (const int8_t *) iq1s_xq_al;
        /* optional pra[3] (in) = uint32 thread request: 1 = single thread,
         * otherwise the 6-thread pool (brought up on first use). */
        uint32_t want = F8_NT;
        if (n_in >= 4 && _pra[3].buf.nLen >= 4) want = *(const uint32_t *) _pra[3].buf.pv;
        if (want > 1) f8_pool_up();
        f8_job.w = w; f8_job.xq = xa; f8_job.sx = sx; f8_job.bs = bs;
        f8_job.qsum = qsum; f8_job.y = y; f8_job.n = n; f8_job.rows = rows;
        f8_job.row_bytes = row_bytes;
        f8_run((int) want);
        y[ycap - 2u] = (float) n;
        y[ycap - 1u] = (float) f8_run_nt * 100000.0f + (float) rows;
        return AEE_SUCCESS;
    }

    if (method == 9) {
        /* Cost-model probe: touch as little as possible so timing an invoke
         * isolates FastRPC dispatch + buffer-copy cost from DSP compute.
         *   pra[0] = payload (any size, only the first word is read)
         *   pra[n_in] = status out (int32).  O(1) work on the DSP. */
        const uint8_t *in = (const uint8_t *) _pra[0].buf.pv;
        const size_t in_len = _pra[0].buf.nLen;
        int32_t *out = (int32_t *) _pra[n_in].buf.pv;
        if (out != 0) {
            const uint32_t cap = (uint32_t) (_pra[n_in].buf.nLen / sizeof(int32_t));
            if (cap > 0) out[0] = 0xEC40E9D7; /* "ECHO" probe magic */
            if (cap > 1) out[1] = (in_len >= 4) ? (int32_t) ((const int32_t *) in)[0] : 0;
            if (cap > 2) out[2] = (int32_t) in_len;
        }
        return AEE_SUCCESS;
    }

    const int32_t *in = (const int32_t *) _pra[0].buf.pv;
    int32_t *out = (int32_t *) _pra[n_in].buf.pv;
    const uint32_t n_elems = (uint32_t) (_pra[0].buf.nLen / sizeof(int32_t));
    const uint32_t out_cap = (uint32_t) (_pra[n_in].buf.nLen / sizeof(int32_t));

    int32_t acc = 0;
    for (uint32_t i = 0; i < n_elems; i++) {
        const int32_t weight = (int32_t) ((i % 7u) + 1u);
        acc += in[i] * weight;
    }

    if (out_cap > 0) out[0] = acc;
    if (out_cap > 1) out[1] = (int32_t) n_elems;
    if (out_cap > 2) out[2] = (int32_t) _sc;
    if (out_cap > 3) out[3] = (int32_t) n_in;
    if (out_cap > 4) out[4] = (int32_t) n_out;
    if (out_cap > 5) out[5] = 0x464c4438; /* "FLD8" */

    return AEE_SUCCESS;
}
