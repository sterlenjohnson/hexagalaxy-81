/* HMX chunked-WY gated DeltaNet test skel (v81 CDSP, unsigned PD).
 * Wraps the MIT-licensed hexagon-qwen4 DSP library (Copyright (c) 2026
 * Alpaslan Fatih Sozer, ~/refs/hexagon-qwen4) built with Q4_EXPERIMENTAL_HMX,
 * and adds a synchronous FastRPC method that runs one Q4_OP_HMX_DELTANET job:
 *   method 2: reference do_init (in u32[5]: qid=0, io_fd=0, io_sz=0, -, hmx_mode)
 *   method 5: in[0] = q4_cmd_hmx_dn_t, in[1] = arena (Q K V Z S meta),
 *             out[0] = io (Y, S_out, stage timings), out[1] = resp u32[4]
 * base_va / g_io_base are set from the FastRPC buffer VAs on every call. */
#ifndef Q4_EXPERIMENTAL_HMX
#define Q4_EXPERIMENTAL_HMX 1
#endif
/* The v81 CDSP executes the v79 IEEE-output HVX float ops (vadd/vsub/vmpy
 * .sf, vabs .sf) as zero (README 2026-12-19); remap them onto qf32 before the
 * reference source sees the intrinsics. */
#include "ref_tests/v81_hvx_compat.h"
/* hook the thread pool: its unused JOB_DMA_PROBE runs mm_job() of npu_mm.h; the
 * macros rename the definition (int tid) and redirect the call (tid) */
static void mm_job(int tid);
#define exec_dma_probe(a) F8_FN_##a)
#define F8_FN_int ref_dma_probe(int
#define F8_FN_tid mm_job(tid
#include QWEN4_SKEL_C
#include "npu_mm.h"

static int g_dbg_stop = 99;
static uint32_t g_dn_bypass = 0;   /* 1: conv DMA reads DDR directly (mailbox worker) */
static int hmx_dn_cmd_dbg(q4_npu_resp_t *resp) {
    if (!g_hmx_mode || !g_hmx) { resp->status = -2; return 0; }
    const uint32_t B = g_cur_dn.batch;
    if (B < 1u || B > Q4_HMX_FP16_MAX_B || !g_cur_dn.base_va) { resp->status = -3; return 0; }

    const uint8_t *base = (const uint8_t *)(uintptr_t)g_cur_dn.base_va;
    hmx_dn_scratch_t *sc = hmx_dn_sc();
    int h0 = (int)(g_cur_dn.head_range & 0xffffu);
    int h1 = (int)(g_cur_dn.head_range >> 16);
    if (h1 <= h0 || h1 > 32) { h0 = 0; h1 = 32; }
    h0 &= ~1;

    g_hmx_dn_job.Q_f16    = (const uint16_t *)(base + g_cur_dn.q_off);
    g_hmx_dn_job.K_f16    = (const uint16_t *)(base + g_cur_dn.k_off);
    g_hmx_dn_job.V_f16    = (const uint16_t *)(base + g_cur_dn.v_off);
    g_hmx_dn_job.Z_f16    = (const uint16_t *)(base + g_cur_dn.z_off);
    g_hmx_dn_job.S_ddr    = (uint16_t *)(base + g_cur_dn.s_off);
    g_hmx_dn_job.S_export = (g_cur_dn.flags & Q4_DN_F_EXPORT_S)
                            ? (uint16_t *)(g_io_base + g_cur_dn.s_out_io_off) : 0;
    g_hmx_dn_job.meta     = (const hmx_dn_meta_t *)(base + g_cur_dn.meta_off);
    g_hmx_dn_job.Y_out    = (void *)(g_io_base + g_cur_dn.y_off);
    g_hmx_dn_job.B        = (int)B;
    g_hmx_dn_job.h0       = h0;
    g_hmx_dn_job.h1       = h1;
    g_hmx_dn_job.y_fp16   = (g_cur_dn.flags & Q4_DN_F_Y_FP16) ? 1 : 0;

    uint64_t start = qurt_sysclock_get_hw_ticks();
    if (compute_resource_hmx_lock(g_vtcm_rctx)) { resp->status = -6; return 0; }

    /* Optional Step 0: L2-coherent User DMA of qkv_f16 (<=2 MiB) & z_f16 (<=1 MiB) from g_io_base
     * into idle VTCM, then 4xHVX conv1d + SiLU + L2norm -> head-major Q, K, V, Z! */
    if (g_cur_dn.flags & Q4_DN_F_DSP_CONV) {
        g_hmx_dn_job.conv_tile_maj = (g_cur_dn.flags & Q4_DN_F_CONV_TILE_MAJ) ? 1 : 0;
        if (g_hmx_dn_job.conv_tile_maj) {
            /* Tile-major qkv_f16 & z_f16 sit L2-hot in g_io_base -> ZERO 3 MiB User DMA! */
            g_hmx_dn_job.qkv_vtcm = (const uint16_t *)(g_io_base + g_cur_dn.qkv_io_off);
            g_hmx_dn_job.z_vtcm   = (const uint16_t *)(g_io_base + g_cur_dn.z_io_off);
        } else {
            uint8_t *vtcm_base = (uint8_t *)sc;
            uint32_t qkv_bytes = B * 8192u * 2u;
            uint32_t z_bytes   = B * 4096u * 2u;
            /* bypass=0 snoops DSP L2 coherently (qkv_f16 & z_f16 were just produced by la_qkv+la_z on DSP!). */
            hmx_dma_fill_link(&g_hmx_dma_descs[0][0][0], &g_hmx_dma_descs[0][0][1],
                              g_io_base + g_cur_dn.qkv_io_off, vtcm_base, qkv_bytes, g_dn_bypass);
            hmx_dma_fill_link(&g_hmx_dma_descs[0][0][1], 0,
                              g_io_base + g_cur_dn.z_io_off, vtcm_base + 2097152u, z_bytes, g_dn_bypass);
            Q6_dmstart_A(&g_hmx_dma_descs[0][0][0].d);
            (void)Q6_R_dmwait();
            g_hmx_dn_job.qkv_vtcm = (const uint16_t *)vtcm_base;
            g_hmx_dn_job.z_vtcm   = (const uint16_t *)(vtcm_base + 2097152u);
        }
        g_hmx_dn_job.conv_w   = (const float *)(base + g_cur_dn.conv_w_off);
        g_hmx_dn_job.conv_s   = (float *)(base + g_cur_dn.conv_s_off);
        g_hmx_dn_job.conv_exp = (g_cur_dn.flags & Q4_DN_F_EXPORT_S)
                                ? (float *)(g_io_base + g_cur_dn.conv_out_off) : 0;
        dispatch_hvx(JOB_HMX_DN_CONV);
    }

    for (int i = 0; i < 128; i++) {
        sc->bias_1[i] = (i < 64 && !(i & 1)) ? 0x3c00u : 0u;
        sc->la_norm[i] = g_hmx_dn_job.meta->la_norm[i];
    }
    __asm__ volatile("bias = mxmem2(%0)" :: "r"(sc->bias_1) : "memory");

    uint64_t t_st[7] = {0,0,0,0,0,0,0};
    for (int hv0 = h0; hv0 < h1; hv0 += HMX_DN_WAVE) {
        int nh = h1 - hv0;
        if (nh > HMX_DN_WAVE) nh = HMX_DN_WAVE;
        int nk = (nh + 1) >> 1;
        g_hmx_dn_job.wave_hv0 = hv0;
        g_hmx_dn_job.wave_nh  = nh;

        int n_chunks = ((int)B + HMX_DN_C - 1) / HMX_DN_C;
        for (int ci = 0; ci < n_chunks; ci++) {
            int t0 = ci * HMX_DN_C;
            int cb = (int)B - t0; if (cb > HMX_DN_C) cb = HMX_DN_C;
            g_hmx_dn_job.chunk_t0       = t0;
            g_hmx_dn_job.chunk_cb       = cb;
            g_hmx_dn_job.chunk_idx      = ci;
            g_hmx_dn_job.has_next_chunk = (ci + 1 < n_chunks);

            uint64_t c0 = qurt_sysclock_get_hw_ticks();
            dispatch_hvx(JOB_HMX_DN_STEP1);
            if (g_dbg_stop == 1) goto dbg_out;
            uint64_t c1 = qurt_sysclock_get_hw_ticks();
            t_st[0] += c1 - c0;

            /* Step 2 (HMX): KK = K @ K^T, QK = Q @ K^T (per hk), QS = Q @ S^T (per hv) */
            for (int lk = 0; lk < nk; lk++) {
                const uint16_t (*Q_act)[4][1024] = (const uint16_t (*)[4][1024])&sc->A_tiles[2 * lk    ][0][0];
                const uint16_t (*K_act)[4][1024] = (const uint16_t (*)[4][1024])&sc->A_tiles[2 * lk + 1][0][0];
                const uint16_t (*K_wt)[4][1024]  = (const uint16_t (*)[4][1024])&sc->B_tiles[2 * lk    ][0][0];
                for (int mt = 0; mt < 2; mt++) {
                    for (int nt = 0; nt < 2; nt++) {
                        hmx_f16_tile_mac(K_act[mt], K_wt[nt], sc->C_tiles[2 * lk][mt * 2 + nt],     8191u);
                        hmx_f16_tile_mac(Q_act[mt], K_wt[nt], sc->C_tiles[2 * lk][4 + mt * 2 + nt], 8191u);
                    }
                }
            }
            for (int lh = 0; lh < nh; lh++) {
                int lk = lh >> 1;
                const uint16_t (*Q_act)[4][1024] = (const uint16_t (*)[4][1024])&sc->A_tiles[2 * lk][0][0];
                for (int mt = 0; mt < 2; mt++) {
                    for (int nt = 0; nt < 4; nt++) {
                        hmx_f16_tile_mac(Q_act[mt], sc->S_wt[lh][nt], sc->QS_tiles[lh][mt * 4 + nt], 8191u);
                    }
                }
            }
            uint64_t c2 = qurt_sysclock_get_hw_ticks();
            t_st[1] += c2 - c1;

            if (g_dbg_stop == 2) goto dbg_out;
            dispatch_hvx(JOB_HMX_DN_STEP3);
            if (g_dbg_stop == 3) goto dbg_out;
            uint64_t c3 = qurt_sysclock_get_hw_ticks();
            t_st[2] += c3 - c2;

            /* Step 4 (HMX): Schur complement A10 = (-A11/s1 @ L10) @ (A00/s0) -> W_raw = A @ K_s -> WS_raw = W_raw @ S^T & U_raw = A @ V_s! */
            for (int lh = 0; lh < nh; lh++) {
                hmx_f16_tile_mac(sc->A_tiles[lh][4], sc->A_tiles[lh][6], sc->A_tiles[lh][5], 2047u); /* T = (-A11/s1) @ L10 */
                hmx_f16_tile_mac(sc->A_tiles[lh][5], sc->A_tiles[lh][0], sc->A_tiles[lh][2], 2047u); /* A10 = T @ (A00/s0) */
                const uint16_t (*A_act)[2][1024] = (const uint16_t (*)[2][1024])&sc->A_tiles[lh][0][0];
                uint16_t       (*W_act)[4][1024] = (uint16_t (*)[4][1024])&sc->A_tiles[lh][4][0];
                const uint16_t (*Ks_wt)[2][1024] = (const uint16_t (*)[2][1024])&sc->B_tiles[lh][0][0];
                const uint16_t (*Vs_wt)[2][1024] = (const uint16_t (*)[2][1024])&sc->B_tiles[lh][8][0];
                for (int mt = 0; mt < 2; mt++) {
                    for (int nt = 0; nt < 4; nt++) {
                        hmx_f16_tile_mac(A_act[mt], Ks_wt[nt], W_act[mt][nt],                      4095u);
                        hmx_f16_tile_mac(A_act[mt], Vs_wt[nt], sc->C_tiles[lh][8 + mt * 4 + nt],   4095u);
                    }
                    /* W_act[mt][0..3] is ALREADY in exact HMX act-tile layout -> feed straight into WS! */
                    for (int nt = 0; nt < 4; nt++) {
                        hmx_f16_tile_mac(W_act[mt], sc->S_wt[lh][nt], sc->C_tiles[lh][mt * 4 + nt], 8191u);
                    }
                }
            }
            uint64_t c4 = qurt_sysclock_get_hw_ticks();
            t_st[3] += c4 - c3;

            dispatch_hvx(JOB_HMX_DN_STEP5);
            uint64_t c5 = qurt_sysclock_get_hw_ticks();
            t_st[4] += c5 - c4;

            /* Step 6 (HMX): QKd = QK_tril @ delta, dS = delta^T @ Ks */
            for (int lh = 0; lh < nh; lh++) {
                const uint16_t (*qkt_act)[2][1024] = (const uint16_t (*)[2][1024])&sc->A_tiles[lh][12][0];
                const uint16_t (*D_wt)[2][1024]    = (const uint16_t (*)[2][1024])&sc->B_tiles[lh][0][0];
                const uint16_t (*D_act)[2][1024]   = (const uint16_t (*)[2][1024])&sc->A_tiles[lh][0][0];
                const uint16_t (*Ks_wt)[2][1024]   = (const uint16_t (*)[2][1024])&sc->B_tiles[lh][8][0];
                for (int mt = 0; mt < 2; mt++) {
                    for (int nt = 0; nt < 4; nt++) {
                        hmx_f16_tile_mac(qkt_act[mt], D_wt[nt], sc->C_tiles[lh][mt * 4 + nt], 4095u);
                    }
                }
                for (int dv_t = 0; dv_t < 4; dv_t++) {
                    for (int dk_t = 0; dk_t < 4; dk_t++) {
                        hmx_f16_tile_mac(D_act[dv_t], Ks_wt[dk_t], sc->dS_tiles[lh][dv_t * 4 + dk_t], 4095u);
                    }
                }
            }
            uint64_t c6 = qurt_sysclock_get_hw_ticks();
            t_st[5] += c6 - c5;

            dispatch_hvx(JOB_HMX_DN_STEP7);
            uint64_t c7 = qurt_sysclock_get_hw_ticks();
            t_st[6] += c7 - c6;
        }
    }
dbg_out:
    if (!g_hmx_dn_job.y_fp16 && g_hmx_dn_job.S_export) {
        uint32_t *pr = (uint32_t *)(g_io_base + g_cur_dn.s_out_io_off + 1048576u);
        for (int i = 0; i < 7; i++) pr[i] = (uint32_t)((t_st[i] * 1000u) / 19200u);
        __asm__ volatile("dccleana(%0)" :: "r"(pr) : "memory");
    }

    compute_resource_hmx_unlock(g_vtcm_rctx);
    resp->reserved = (uint32_t)(((qurt_sysclock_get_hw_ticks() - start) * 1000u) / 19200u);
    return 1;
}

/* head-major fp16 Q[16][128][128] K[16] V[32] Z[32] for B <= 128 */
static uint8_t g_dn_scr[96u * 128u * 128u * 2u] __attribute__((aligned(4096)));

static void dc_range(void *p, size_t n, int inval) {
    uintptr_t a = (uintptr_t)p & ~(uintptr_t)31, e = (uintptr_t)p + n;
    if (inval) for (; a < e; a += 32) __asm__ volatile("dcinva(%0)" :: "r"(a) : "memory");
    else       for (; a < e; a += 32) __asm__ volatile("dccleana(%0)" :: "r"(a) : "memory");
}

#include "npu_moe.h"
#include "npu_hc.h"

extern int qurt_timer_sleep(unsigned long long us) __attribute__((weak));

/* Runtime DSP power/clock vote: 0 = max (turbo pinned, sleep off),
 * 1 = nom (DCVS on, sleep allowed), 2 = svs (low power, sleep allowed).
 * When the mailbox worker is idle > 50 ms (e.g. during CPU decode), it drops
 * the pinned turbo vote to idle power-saver so the DSP stops burning static
 * power inside the shared SoC thermal budget, then restores on next job. */
static int g_npu_vote_mode = 0;
static int g_npu_vote_cur = 0;

static int npu_apply_vote(int mode) {
    if (!HAP_power_set) return -999;
    if (mode == 0) {
        g_npu_vote_cur = 0;
        return set_turbo_power();
    }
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
    int rc = HAP_power_set(&g_pwr_ctx, &r);
    g_npu_vote_cur = mode;
    return rc;
}

/* Persistent mailbox worker (method 9). pra[0] = arena (rpcmem), pra[1] =
 * mailbox u32[64] (rpcmem). All offsets are arena offsets.
 *   [0] req seq (CPU)  [3] stop
 *   [4] B  [5] layer block (S | conv_s | conv_w)  [6] meta  [7] qkv16  [8] z16  [9] y16
 *   [10] job kind: 0 = GDN (above), 1 = matmul (mm_serve in npu_mm.h),
 *        2 = experts (me_serve in npu_moe.h), 3 = hyper-connections (hc_serve in npu_hc.h)
 *   [16] done seq (DSP) [17] jobs  [18] dsp us of last job  [19] ok
 * The host cleans what it wrote (qkv/z/meta, state on load) before posting
 * and invalidates Y / the state before reading. Here: meta is invalidated,
 * qkv/z are read by cache-bypassing DMA, and S, conv_s and Y are cleaned
 * after each job. An invoke returns after ~2 s (single invokes must stay
 * under ~10 s); the host re-invokes and the done seq carries over. */
static inline void mb_inv(volatile uint32_t *p) { __asm__ volatile("dcinva(%0)" :: "r"(p) : "memory"); }
static int serve_gdn(remote_arg *pra) {
    uint8_t *ar = (uint8_t *)pra[0].buf.pv;
    const uint32_t asz = (uint32_t)pra[0].buf.nLen;
    volatile uint32_t *mb = (volatile uint32_t *)pra[1].buf.pv;
    if (pra[1].buf.nLen < 256 || !g_hmx_mode || !g_hmx || !qurt_sysclock_get_hw_ticks) return -1;
    int hl = qurt_hvx_lock ? qurt_hvx_lock(2) : -1;
    const uint32_t LY_S = 0, LY_CS = 32u * 128u * 128u * 2u, LY_CW = LY_CS + 3u * 8192u * 4u, LY_SZ = LY_CW + 4u * 8192u * 4u;
    const uint32_t scr = (uint32_t)(uintptr_t)g_dn_scr, base = (uint32_t)(uintptr_t)ar;
    const uint64_t EPOCH = 2ull * 19200000ull, IDLE = 96000ull, DEEP_IDLE = 960000ull;   /* 2 s, 5 ms, 50 ms */
    mb_inv(&mb[0]); mb_inv(&mb[16]);
    uint32_t last = mb[16], jobs = 0, spin = 0;
    int idle = 0, deep_idle = 0;
    uint64_t e0 = qurt_sysclock_get_hw_ticks(), tl = e0;
    for (;;) {
        mb_inv(&mb[0]);
        uint32_t r = mb[0];
        if (mb[3]) break;
        if (r == last) {
            if (deep_idle && qurt_timer_sleep) qurt_timer_sleep(500);
            else if (idle && qurt_timer_sleep) qurt_timer_sleep(50);
            else __asm__ volatile("pause(#1)" ::: "memory");
            if (idle || (++spin & 1023) == 0) {
                uint64_t now = qurt_sysclock_get_hw_ticks();
                if (now - e0 > EPOCH) break;
                if (now - tl > IDLE) idle = 1;
                if (!deep_idle && now - tl > DEEP_IDLE) {
                    deep_idle = 1;
                    if (g_npu_vote_cur != 2) npu_apply_vote(2);
                }
            }
            continue;
        }
        if (deep_idle) {
            deep_idle = 0;
            if (g_npu_vote_cur != g_npu_vote_mode) npu_apply_vote(g_npu_vote_mode);
        }
        idle = 0;
        last = r;
        uint32_t B = mb[4], lo = mb[5], mo = mb[6], qo = mb[7], zo = mb[8], yo = mb[9];
        const uint32_t kind = mb[10];
        int ok = kind == 0 && B >= 1 && B <= 128 && lo + LY_SZ <= asz && mo + sizeof(hmx_dn_meta_t) <= asz &&
                 qo + B * 8192u * 2u <= asz && zo + B * 4096u * 2u <= asz && yo + B * 4096u * 2u <= asz;
        q4_npu_resp_t resp = {0};
        if (kind == 1) { uint32_t us = 0; ok = mm_serve(ar, asz, mb, &us); resp.reserved = us; }
        else if (kind == 2 || kind == 3) { uint32_t us = 0; ok = kind == 2 ? me_serve(ar, asz, mb, &us) : hc_serve(ar, asz, mb, &us); resp.reserved = us; }
        else if (ok) {
            dc_range(ar + mo, sizeof(hmx_dn_meta_t), 1);
            for (uint32_t i = 0; i < sizeof g_cur_dn / 4; i++) ((volatile uint32_t *)&g_cur_dn)[i] = 0;
            g_cur_dn.op = 21; g_cur_dn.seq = r; g_cur_dn.batch = B; g_cur_dn.base_va = base;
            g_cur_dn.q_off = scr - base;
            g_cur_dn.k_off = scr - base + 16u * 128u * 128u * 2u;
            g_cur_dn.v_off = scr - base + 32u * 128u * 128u * 2u;
            g_cur_dn.z_off = scr - base + 64u * 128u * 128u * 2u;
            g_cur_dn.meta_off = mo;
            g_cur_dn.s_off = lo + LY_S; g_cur_dn.conv_s_off = lo + LY_CS; g_cur_dn.conv_w_off = lo + LY_CW;
            g_cur_dn.y_off = yo; g_cur_dn.qkv_io_off = qo; g_cur_dn.z_io_off = zo;
            g_cur_dn.flags = Q4_DN_F_DSP_CONV | Q4_DN_F_Y_FP16;
            g_io_base = ar;
            g_dn_bypass = 1; g_dbg_stop = 99;
            ok = hmx_dn_cmd_dbg(&resp) == 1 && resp.status == 0;
            g_dn_bypass = 0;
            dc_range(ar + lo + LY_S, LY_CS, 0);
            dc_range(ar + lo + LY_CS, 3u * 8192u * 4u, 0);
            dc_range(ar + yo, B * 4096u * 2u, 0);
            g_io_base = 0;
        }
        uint64_t t1 = qurt_sysclock_get_hw_ticks();
        jobs++;
        mb[17] = jobs; mb[18] = resp.reserved; mb[19] = (uint32_t)ok;
        __atomic_store_n(&mb[16], r, __ATOMIC_RELEASE);
        __asm__ volatile("dccleana(%0)" :: "r"(&mb[16]) : "memory");
        tl = t1;
        if (t1 - e0 > EPOCH) break;
    }
    if (qurt_hvx_unlock && hl >= 0) qurt_hvx_unlock();
    return 0;
}

__attribute__((visibility("default")))
int hmxgdn_skel_handle_invoke(remote_handle64 _h, uint32_t _sc, remote_arg *_pra) {
    if (REMOTE_SCALARS_METHOD(_sc) == 9) {
        if (REMOTE_SCALARS_INBUFS(_sc) < 2) return -1;
        return serve_gdn(_pra);
    }
    if (REMOTE_SCALARS_METHOD(_sc) == 10) {   /* unpack probe, tools/htp/npu_mm_host.c */
        if (REMOTE_SCALARS_INBUFS(_sc) != 2 || REMOTE_SCALARS_OUTBUFS(_sc) < 1 || !qurt_sysclock_get_hw_ticks) return -1;
        return mm_probe_cmd(_pra, (int)REMOTE_SCALARS_OUTBUFS(_sc));
    }
    if (REMOTE_SCALARS_METHOD(_sc) == 12) {   /* can this library run matmul jobs? */
        if (REMOTE_SCALARS_OUTBUFS(_sc) != 1 || _pra[0].buf.nLen < 4) return -1;
        *(uint32_t *)_pra[0].buf.pv = MM_VERSION;
        return 0;
    }
    if (REMOTE_SCALARS_METHOD(_sc) == 13) {   /* configure DSP threads (2..6) and power vote (0=max,1=nom,2=svs) */
        if (REMOTE_SCALARS_INBUFS(_sc) < 1 || _pra[0].buf.nLen < 8) return -1;
        const uint32_t *in = (const uint32_t *)_pra[0].buf.pv;
        if (in[0] >= 2 && in[0] <= N_HVX_THREADS) g_mm_nthreads = (int)in[0];
        if (in[1] <= 2) {
            g_npu_vote_mode = (int)in[1];
            npu_apply_vote(g_npu_vote_mode);
        }
        if (REMOTE_SCALARS_OUTBUFS(_sc) >= 1 && _pra[1].buf.nLen >= 8) {
            uint32_t *out = (uint32_t *)_pra[1].buf.pv;
            out[0] = (uint32_t)g_mm_nthreads;
            out[1] = (uint32_t)g_npu_vote_mode;
        }
        return 0;
    }
    if (REMOTE_SCALARS_METHOD(_sc) == 11) {   /* one dense multiply, tools/htp/npu_mm_host.c */
        if (REMOTE_SCALARS_INBUFS(_sc) != 3 || REMOTE_SCALARS_OUTBUFS(_sc) != 2 || !qurt_sysclock_get_hw_ticks) return -1;
        return mm_test_cmd(_pra);
    }
    if (REMOTE_SCALARS_METHOD(_sc) == 8) {
        /* engine path: in0 cmd (offsets relative to their own buffers),
         * in1 staging (meta, Q/K/V/Z scratch, qkv_f16, z_f16), in2 layer
         * block (S fp16, conv_s, conv_w; persistent, updated in place),
         * out3 Y f32 [B][4096], out4 resp u32[4]. Offsets are re-based with
         * 32-bit wrap so every pointer lands in its own buffer. */
        if (REMOTE_SCALARS_INBUFS(_sc) < 3 || REMOTE_SCALARS_OUTBUFS(_sc) < 2) return -1;
        q4_npu_resp_t resp = {0};
        const q4_cmd_hmx_dn_t *c = (const q4_cmd_hmx_dn_t *)_pra[0].buf.pv;
        uint32_t st = (uint32_t)(uintptr_t)_pra[1].buf.pv, ly = (uint32_t)(uintptr_t)_pra[2].buf.pv;
        uint32_t yv = (uint32_t)(uintptr_t)_pra[3].buf.pv;
        g_cur_dn = *c;
        g_cur_dn.base_va = st;
        if (c->flags & 0x40000000u) {   /* Q/K/V/Z conv outputs in DSP-private memory */
            uint32_t scr = (uint32_t)(uintptr_t)g_dn_scr;
            g_cur_dn.q_off = scr - st;
            g_cur_dn.k_off = scr - st + 16u * 128u * 128u * 2u;
            g_cur_dn.v_off = scr - st + 32u * 128u * 128u * 2u;
            g_cur_dn.z_off = scr - st + 64u * 128u * 128u * 2u;
        }
        g_cur_dn.s_off = ly - st + c->s_off;
        g_cur_dn.conv_s_off = ly - st + c->conv_s_off;
        g_cur_dn.conv_w_off = ly - st + c->conv_w_off;
        g_cur_dn.qkv_io_off = st - yv + c->qkv_io_off;
        g_cur_dn.z_io_off = st - yv + c->z_io_off;
        g_cur_dn.y_off = 0;
        g_cur_dn.flags = (c->flags | Q4_DN_F_DSP_CONV) & ~(Q4_DN_F_EXPORT_S | Q4_DN_F_CONV_TILE_MAJ | 0xc0000000u);
        g_io_base = (uint8_t *)_pra[3].buf.pv;
        resp.seq = c->seq;
        int hl = qurt_hvx_lock ? qurt_hvx_lock(2) : -99;
        g_dbg_stop = 99;
        int ok = hmx_dn_cmd_dbg(&resp);
        if (qurt_hvx_unlock && hl >= 0) qurt_hvx_unlock();
        /* the state stays in this buffer between calls: write it to DDR so the
         * next call's input-buffer invalidate (and the host) see it */
        dc_range((uint8_t *)(uintptr_t)(st + g_cur_dn.s_off), 32u * 128u * 128u * 2u, 0);
        dc_range((uint8_t *)(uintptr_t)(st + g_cur_dn.conv_s_off), 3u * 8192u * 4u, 0);
        if (c->flags & 0x80000000u) dc_range(_pra[3].buf.pv, _pra[3].buf.nLen, 0);
        uint32_t *o = (uint32_t *)_pra[4].buf.pv;
        o[0] = (uint32_t)ok; o[1] = (uint32_t)resp.status; o[2] = resp.reserved; o[3] = (uint32_t)hl;
        g_io_base = 0;
        return 0;
    }
    if (REMOTE_SCALARS_METHOD(_sc) == 7) {   /* HVX IEEE-float op check */
        uint32_t *o = (uint32_t *)_pra[0].buf.pv;
        qurt_hvx_lock(2);
        static float xin[32] __attribute__((aligned(128)));
        static float r[6][32] __attribute__((aligned(128)));
        for (int i = 0; i < 32; i++) xin[i] = -0.5f * i + 1.0f;
        HVX_Vector x = *(HVX_Vector *)xin;
        *(HVX_Vector *)r[0] = Q6_Vsf_vmpy_VsfVsf(x, x);
        *(HVX_Vector *)r[1] = Q6_Vsf_vadd_VsfVsf(x, x);
        *(HVX_Vector *)r[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, x));
        *(HVX_Vector *)r[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(x, x));
        *(HVX_Vector *)r[4] = Q6_Vsf_vmax_VsfVsf(x, Q6_V_vzero());
        HVX_Vector e0, e1; hvx_fast_exp_sf2(x, x, &e0, &e1);
        *(HVX_Vector *)r[5] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x, Q6_V_vzero()), Q6_V_vsplat_R(0x3f800000), Q6_V_vsplat_R(0x40000000));
        qurt_hvx_unlock();
        for (int k = 0; k < 6; k++) for (int i = 0; i < 2; i++) o[k * 2 + i] = *(uint32_t *)&r[k][i * 3];
        return 0;
    }
    if (REMOTE_SCALARS_METHOD(_sc) == 6) {   /* one known tile MAC in g_hmx scratch */
        uint32_t *o = (uint32_t *)_pra[0].buf.pv;
        hmx_dn_scratch_t *dsc = hmx_dn_sc();
        uint16_t *A = &dsc->A_tiles[0][0][0], *W = &dsc->B_tiles[0][0][0], *Y = &dsc->C_tiles[0][0][0];
        for (int i = 0; i < 2048; i++) { A[i] = 0x3c00; W[i] = 0x1400; }
        for (int i = 0; i < 1024; i++) Y[i] = 0x7777;
        for (int i = 0; i < 128; i++) dsc->bias_1[i] = (i < 64 && !(i & 1)) ? 0x3c00u : 0u;
        o[0] = (uint32_t)qurt_hvx_lock(2);
        o[1] = (uint32_t)compute_resource_hmx_lock(g_vtcm_rctx);
        __asm__ volatile("bias = mxmem2(%0)" :: "r"(dsc->bias_1) : "memory");
        hmx_f16_tile_mac(A, W, Y, 2047u);
        __asm__ volatile("" ::: "memory");
        o[2] = Y[0]; o[3] = Y[1]; o[4] = Y[513]; o[5] = Y[1023];
        hmx_f16_tile_mac(A, W, Y, 8191u);
        o[6] = Y[0]; o[7] = Y[700];
        compute_resource_hmx_unlock(g_vtcm_rctx);
        qurt_hvx_unlock();
        o[8] = (uint32_t)(uintptr_t)dsc; o[9] = g_vtcm_rctx;
        return 0;
    }
    if (REMOTE_SCALARS_METHOD(_sc) != 5) return qwen4_skel_handle_invoke(_h, _sc, _pra);
    if (REMOTE_SCALARS_INBUFS(_sc) < 2 || REMOTE_SCALARS_OUTBUFS(_sc) < 2) return -1;
    q4_npu_resp_t resp = {0};
    const q4_cmd_hmx_dn_t *c = (const q4_cmd_hmx_dn_t *)_pra[0].buf.pv;
    g_cur_dn = *c;
    g_cur_dn.base_va = (uint32_t)(uintptr_t)_pra[1].buf.pv;
    g_io_base = (uint8_t *)_pra[2].buf.pv;
    resp.seq = c->seq;
    dc_range(_pra[1].buf.pv, _pra[1].buf.nLen, 1);
    /* slice 0 of every HVX job runs on this (FastRPC) thread: it needs HVX too */
    int hl = qurt_hvx_lock ? qurt_hvx_lock(2) : -99;
    g_dbg_stop = c->conv_out_off ? (int)c->conv_out_off : 99;
    int ok = hmx_dn_cmd_dbg(&resp);
    if (qurt_hvx_unlock) qurt_hvx_unlock();
    dc_range(_pra[2].buf.pv, _pra[2].buf.nLen, 0);
    uint32_t *o = (uint32_t *)_pra[3].buf.pv;
    o[0] = (uint32_t)ok; o[1] = (uint32_t)resp.status; o[2] = resp.reserved;
    o[3] = (uint32_t)(uintptr_t)g_hmx;
    if (_pra[3].buf.nLen >= 64) {
        hmx_dn_scratch_t *dsc = hmx_dn_sc();
        const uint32_t *q32 = (const uint32_t *)(g_cur_dn.base_va + g_cur_dn.q_off);
        const uint32_t *v32 = (const uint32_t *)(g_cur_dn.base_va + g_cur_dn.v_off);
        const uint32_t *y32 = (const uint32_t *)_pra[2].buf.pv;
        o[4] = q32[0]; o[5] = v32[0]; o[6] = y32[0]; o[7] = y32[1];
        o[8] = *(const uint32_t *)&dsc->S_f16[0][0][0];
        o[9] = *(const uint32_t *)&dsc->delta_f32[0][0][0];
        o[10] = *(const uint32_t *)&dsc->beta[0][0];
        o[11] = *(const uint32_t *)&dsc->expG[0][0];
        o[12] = *(const uint32_t *)&dsc->QS_tiles[0][0][0];
        o[13] = *(const uint32_t *)&dsc->C_tiles[0][0][0];
        o[14] = *(const uint32_t *)&dsc->A_tiles[0][0][0];
        o[15] = (uint32_t)hl;
        o[4] = *(const uint32_t *)&dsc->A_tiles[0][0][0]; o[5] = *(const uint32_t *)&dsc->A_tiles[0][0][100];
        o[6] = *(const uint32_t *)&dsc->B_tiles[0][0][0]; o[7] = *(const uint32_t *)&dsc->B_tiles[0][0][100];
        o[8]  = *(const uint32_t *)&dsc->M_f32[0][5][1];
        o[9]  = *(const uint32_t *)&dsc->QK_f32[0][5][1];
        o[10] = *(const uint32_t *)&dsc->A_inv[0][5][1];
        o[11] = *(const uint32_t *)&dsc->delta_f32[0][5][1];
        o[12] = *(const uint32_t *)&dsc->S_f16[0][5][0];
        o[13] = *(const uint32_t *)&dsc->dS_tiles[0][0][0];
        o[14] = *(const uint32_t *)&dsc->C_tiles[0][0][64];
    }
    g_io_base = 0;
    return 0;
}
