/* hmx_probe_skel.c - does HMX run from an unsigned PD on this CDSP (v81)?
 *
 * Runs the FP16 example of the Hexagon V81 HMX PRM (ch. 3): a 32x32 activation
 * crouton (spatial + 0.01*channel) times a diagonal weight (w[c][c] = c), so
 * out[sp][ch] = (sp + 0.01*ch) * ch.  HMX instructions are written as inline
 * asm and assembled by LLVM main's llvm-mc (clang 21 does not know them).
 *
 * method 2: out buf (uint32 status[16] + 2 KB result per path)
 *   st[0] magic  st[1] power rc  st[2] attr_init rc  st[3] vtcm param rc
 *   st[4] hmx param rc  st[5] acquire ctx  st[6] vtcm ptr  st[7] hmx lock rc
 *   st[8] path A done (cvt + store)  st[9] path B done (:after.hf store)
 *   st[10] hw ticks for 1000 multiplies (path C, timing)  st[11] stage reached
 */
#include <stdint.h>
#include <stddef.h>
#include <AEEStdDef.h>
#include <AEEStdErr.h>
#include <remote.h>
#include <HAP_power.h>
#include <HAP_compute_res.h>

extern uint64_t qurt_sysclock_get_hw_ticks(void) __attribute__((weak));

static int pwr_ctx = 0x484d5801;

static int hmx_power(int up) {
    if (!HAP_power_set) return -999;
    HAP_power_request_t p;
    __builtin_memset(&p, 0, sizeof p);
    p.type = HAP_power_set_HMX_v2;
    p.hmx_v2.set_power = 1;
    p.hmx_v2.power_up = up;
    p.hmx_v2.set_clock = up;
    p.hmx_v2.min_corner = p.hmx_v2.target_corner = p.hmx_v2.max_corner = HAP_DCVS_EXP_VCORNER_TUR;
    p.hmx_v2.perf_mode = HAP_CLK_PERF_HIGH;
    return HAP_power_set(&pwr_ctx, &p);
}

static uint16_t f2h(float f) {
    union { float f; uint32_t u; } v = { f };
    uint32_t s = (v.u >> 16) & 0x8000, e = (v.u >> 23) & 0xff, m = v.u & 0x7fffff;
    if (e == 0 && m == 0) return (uint16_t) s;
    int ne = (int) e - 127 + 15;
    if (ne <= 0) return (uint16_t) s;           /* flush tiny (not needed here) */
    if (ne >= 31) return (uint16_t) (s | 0x7c00);
    uint32_t r = m + 0x0fff + ((m >> 13) & 1);  /* round to nearest even */
    if (r & 0x800000) { r = 0; ne++; if (ne >= 31) return (uint16_t) (s | 0x7c00); }
    return (uint16_t) (s | (uint32_t) ne << 10 | r >> 13);
}

/* PRM 3.1 layouts: 2 spatials (act) / 2 input channels (wgt) per 128 B vector */
static void write_act(uint16_t *a) {
    for (int vec = 0; vec < 16; vec++)
        for (int ch = 0; ch < 32; ch++)
            for (int k = 0; k < 2; k++)
                *a++ = f2h((float) (vec * 2 + k) + ch * 0.01f);
}
static void write_wgt(uint16_t *w) {
    for (int vec = 0; vec < 16; vec++)
        for (int out = 0; out < 32; out++)
            for (int k = 0; k < 2; k++) {
                int in = vec * 2 + k;
                *w++ = f2h(in == out ? (float) out : 0.0f);
            }
}
static void write_bias(int32_t *b) {
    for (int i = 0; i < 64; i++) b[i] = i < 32 ? (int32_t) f2h(1.0f) : 0;
}

/* method 3: GEMM throughput, reference-engine deep form.
 * One output tile = 32 rows ("activation", the weights) x 2048 K, multiplied
 * by a 2048 x 32 "weight" (the tokens), accumulated in two 64 KB :deep bursts
 * (16 groups of 32x64 fp16 each), then stored once. Rows are all 1.0 and the
 * token matrix all 1/1024, so every output must be 2048/1024 = 2.0.
 * out: st[0] magic, st[1..3] ticks for 1/4/16 sweeps of `tiles` tiles,
 * st[4] tiles, st[5] bad outputs in the last tile, st[6] first output raw,
 * st[7] acquire ctx, st[8] lock rc, st[9] ticks for one 2048 B scalar read
 * of each A row block (VTCM read rate probe), st[10] stage. */
static int gemm_bench(uint32_t *st, uint32_t tiles) {
    st[0] = 0x484d5833;
    hmx_power(1);
    compute_res_attr_t a;
    HAP_compute_res_attr_init(&a);
    HAP_compute_res_attr_set_vtcm_param(&a, 1024 * 1024, 0);
    HAP_compute_res_attr_set_hmx_param(&a, 1);
    unsigned int ctx = HAP_compute_res_acquire(&a, 100000);
    st[7] = ctx;
    if (!ctx) { hmx_power(0); return AEE_SUCCESS; }
    uint8_t *vt = (uint8_t *) HAP_compute_res_attr_get_vtcm_ptr(&a);
    st[8] = (uint32_t) HAP_compute_res_hmx_lock(ctx);
    if (!vt || st[8]) { HAP_compute_res_release(ctx); hmx_power(0); return AEE_SUCCESS; }
    st[10] = 1;
    /* 64 KB aligned regions (bursts must not straddle a 4 MB VTCM page) */
    uint16_t *A = (uint16_t *) vt;                 /* 128 KB rows   */
    uint16_t *W = (uint16_t *) (vt + 131072);      /* 128 KB tokens */
    uint16_t *Y = (uint16_t *) (vt + 262144);      /* 2 KB out      */
    uint16_t *B = (uint16_t *) (vt + 262144 + 4096);
    for (int i = 0; i < 65536; i++) { A[i] = 0x3c00; W[i] = 0x1400; }
    for (int i = 0; i < 128; i++) B[i] = (i < 64 && !(i & 1)) ? 0x3c00u : 0u;
    for (int i = 0; i < 1024; i++) Y[i] = 0xeeee;
    __asm__ volatile("bias = mxmem2(%0)" :: "r"(B) : "memory");
    const uint32_t rng = 16u * 4096u - 1u;
    st[4] = tiles;
    const uint32_t reps[3] = { 1, 4, 16 };
    for (int r = 0; r < 3; r++) {
        uint64_t t0 = qurt_sysclock_get_hw_ticks();
        for (uint32_t s = 0; s < reps[r]; s++)
            for (uint32_t t = 0; t < tiles; t++) {
                __asm__ volatile("mxclracc.hf" ::: "memory");
                __asm__ volatile("{ activation.hf = mxmem(%0,%2):deep\n  weight.hf = mxmem(%1,%2) }"
                                 :: "r"(A), "r"(W), "r"(rng) : "memory");
                __asm__ volatile("{ activation.hf = mxmem(%0,%2):deep\n  weight.hf = mxmem(%1,%2) }"
                                 :: "r"(A + 32768), "r"(W + 32768), "r"(rng) : "memory");
                __asm__ volatile("mxmem(%0,%1):after.hf = acc" :: "r"(Y), "r"(0) : "memory");
            }
        /* a scalar read of the last store forces the wait */
        volatile uint16_t sink = *(volatile uint16_t *) Y; (void) sink;
        uint64_t t1 = qurt_sysclock_get_hw_ticks();
        st[1 + r] = (uint32_t) (t1 - t0);
    }
    st[10] = 2;
    uint32_t bad = 0;
    for (int i = 0; i < 1024; i++) if (Y[i] != 0x4000) bad++;
    st[5] = bad; st[6] = Y[0];
    HAP_compute_res_hmx_unlock(ctx);
    HAP_compute_res_release(ctx);
    hmx_power(0);
    st[10] = 3;
    return AEE_SUCCESS;
}

__attribute__((visibility("default")))
int hmxprobe_skel_handle_invoke(remote_handle64 handle, uint32_t _sc, remote_arg *_pra) {
    (void) handle;
    const uint32_t method = REMOTE_SCALARS_METHOD(_sc);
    if (method == 0 || method == 1) return AEE_SUCCESS;
    if (method == 3 && REMOTE_SCALARS_OUTBUFS(_sc) == 1 && _pra[0].buf.nLen >= 64) {
        uint32_t *st = (uint32_t *) _pra[0].buf.pv;
        uint32_t tiles = st[15] ? st[15] : 384;
        for (int i = 0; i < 15; i++) st[i] = 0;
        return gemm_bench(st, tiles);
    }
    if (method != 2 || REMOTE_SCALARS_OUTBUFS(_sc) != 1) return AEE_EUNSUPPORTED;
    if (_pra[0].buf.nLen < 64 + 2 * 2048) return AEE_EBADPARM;
    uint32_t *st = (uint32_t *) _pra[0].buf.pv;
    uint8_t *res = (uint8_t *) _pra[0].buf.pv + 64;
    for (int i = 0; i < 16; i++) st[i] = 0;
    st[0] = 0x484d5831;

    st[1] = (uint32_t) hmx_power(1);
    st[11] = 1;
    compute_res_attr_t a;
    st[2] = (uint32_t) HAP_compute_res_attr_init(&a);
    st[3] = (uint32_t) HAP_compute_res_attr_set_vtcm_param(&a, 256 * 1024, 0);
    st[4] = (uint32_t) HAP_compute_res_attr_set_hmx_param(&a, 1);
    st[11] = 2;
    unsigned int ctx = HAP_compute_res_acquire(&a, 100000);
    st[5] = ctx;
    if (!ctx) { hmx_power(0); return AEE_SUCCESS; }
    uint8_t *vt = (uint8_t *) HAP_compute_res_attr_get_vtcm_ptr(&a);
    st[6] = (uint32_t) (uintptr_t) vt;
    st[11] = 3;
    if (!vt) { HAP_compute_res_release(ctx); hmx_power(0); return AEE_SUCCESS; }
    st[7] = (uint32_t) HAP_compute_res_hmx_lock(ctx);
    st[11] = 4;
    if (st[7]) { HAP_compute_res_release(ctx); hmx_power(0); return AEE_SUCCESS; }

    uint8_t *act = vt, *wgt = vt + 2048, *bias = vt + 4096, *outA = vt + 6144, *outB = vt + 8192;
    write_act((uint16_t *) act);
    write_wgt((uint16_t *) wgt);
    write_bias((int32_t *) bias);
    for (int i = 0; i < 2048; i++) { outA[i] = 0xee; outB[i] = 0xee; }

    const uint32_t sp_mask = 0x1c;                  /* YYYXX = 11100 */
    uint32_t act_rt = ((sp_mask >> 1) << 7) | (31u << 2) | ((sp_mask & 1) << 1);
    uint32_t wgt_rt = 2048 - 1;
    uint32_t wr_rt = ((sp_mask >> 1) << 7) | ((sp_mask & 1) << 1);

    /* path A: PRM sequence - multiply, bias load, convert, store convert state */
    __asm__ volatile("mxclracc.hf" ::: "memory");
    __asm__ volatile("{ activation.hf = mxmem(%0,%1)\n  weight.hf = mxmem(%2,%3) }"
                     :: "r"(act), "r"(act_rt), "r"(wgt), "r"(wgt_rt) : "memory");
    __asm__ volatile("bias = mxmem2(%0)" :: "r"(bias) : "memory");
    __asm__ volatile("cvt.hf = acc(%0)" :: "r"(0) : "memory");
    __asm__ volatile("mxmem(%0,%1) = cvt" :: "r"(outA), "r"(wr_rt) : "memory");
    st[11] = 5;
    st[8] = 1;

    /* path B: reference-engine style direct store (:after.hf = acc) */
    __asm__ volatile("mxclracc.hf" ::: "memory");
    __asm__ volatile("{ activation.hf = mxmem(%0,%1)\n  weight.hf = mxmem(%2,%3) }"
                     :: "r"(act), "r"(act_rt), "r"(wgt), "r"(wgt_rt) : "memory");
    __asm__ volatile("mxmem(%0,%1):after.hf = acc" :: "r"(outB), "r"(wr_rt) : "memory");
    st[11] = 6;
    st[9] = 1;

    /* path C: timing, 1000 back-to-back 32x32x32 multiplies into one accumulator */
    __asm__ volatile("mxclracc.hf" ::: "memory");
    uint64_t t0 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
    for (int i = 0; i < 1000; i++)
        __asm__ volatile("{ activation.hf = mxmem(%0,%1)\n  weight.hf = mxmem(%2,%3) }"
                         :: "r"(act), "r"(act_rt), "r"(wgt), "r"(wgt_rt) : "memory");
    __asm__ volatile("mxmem(%0,%1):after.hf = acc" :: "r"(outB + 0), "r"(wr_rt) : "memory");
    uint64_t t1 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
    st[10] = (uint32_t) (t1 - t0);
    st[11] = 7;

    /* path B result was overwritten by C's store only if C ran; copy A and a
     * fresh B run for the host to check */
    __builtin_memcpy(res, outA, 2048);
    __asm__ volatile("mxclracc.hf" ::: "memory");
    __asm__ volatile("{ activation.hf = mxmem(%0,%1)\n  weight.hf = mxmem(%2,%3) }"
                     :: "r"(act), "r"(act_rt), "r"(wgt), "r"(wgt_rt) : "memory");
    __asm__ volatile("mxmem(%0,%1):after.hf = acc" :: "r"(outB), "r"(wr_rt) : "memory");
    __builtin_memcpy(res + 2048, outB, 2048);
    st[11] = 8;

    HAP_compute_res_hmx_unlock(ctx);
    HAP_compute_res_release(ctx);
    hmx_power(0);
    return AEE_SUCCESS;
}
