/* Fused experts on the NPU: down(SiLU(gate(x)) * up(x)) for a list of experts, included after npu_mm.h.
 * Fixed shape: gate, up 2048 -> 512, down 512 -> 2048, IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS weights.
 *
 * An item is one expert with at most 128 tokens. Weights go through on-chip slots of 128 KB, a "unit":
 * 32 rows of gate or up, or 128 rows of down. Unit order: GU(0) GU(1) D(0) GU(2) D(1) ... so SiLU of
 * item i can run while HMX multiplies gate and up of item i + 1. Thread 0 drives HMX, the others take, in
 * this order: finished down units (write out), SiLU, token gathering, unpacking. */
enum { ME_IT = 64, ME_CTX = 4, ME_S = 20, ME_G = 128, ME_GU = 32, ME_D = 16, ME_UN = ME_IT * (ME_GU + ME_D),
       ME_XC = 512 << 10, ME_HC = 128 << 10, ME_YS = 32 << 10, ME_WS = 128 << 10 };

typedef struct { uint32_t gw, uw, dw, tok, y, g, pad[2]; } me_item;    /* arena offsets; same as in src/npu_mm.c */

static struct {
    uint8_t *ar; const uint8_t *x; const float *back; me_item it[ME_IT];
    int n, nu, nx, gt, ut, dt;
    uint8_t *xt, *gu, *y, *w, *xraw;              /* on-chip: X tiles, gate/up tiles, down results, weights, row buffers */
    uint16_t u_item[ME_UN], u_idx[ME_UN], dstart[ME_IT];
    uint8_t t_item[ME_IT * 4], t_bt[ME_IT * 4];   /* (item, block of 32 tokens) tasks for gathering and SiLU */
    atomic_uint unp, xnext, snext, hmxd, cons, gu_done, d_done;
    atomic_uint ready[ME_S], freed[ME_S], xready[ME_IT], hready[ME_IT];
} E;
static hvx_dma_desc0_t g_me_rows[N_HVX_THREADS][32] __attribute__((aligned(64)));

static inline int me_nbt(int i) { return ((int)E.it[i].g + 31) / 32; }

static void me_mac(const uint8_t *x, const uint8_t *w, int tiles, uint8_t *y) {
    __asm__ volatile("mxclracc.hf\n" ::: "memory");
    for (int k = 0; k < tiles; k += 32) {
        int n = tiles - k; if (n > 32) n = 32;
        uint32_t r = (uint32_t)n * 2048u - 1u;
        __asm__ volatile("{ activation.hf = mxmem(%0,%2):deep\n  weight.hf = mxmem(%1,%2) }\n"
                         :: "r"(x + k * 2048), "r"(w + k * 2048), "r"(r) : "memory");
    }
    __asm__ volatile("mxmem(%0,%1):after.hf = acc\n" :: "r"(y), "r"(0) : "memory");
}

static void me_hmx(void) {
    unsigned nd = 0;
    for (int u = 0; u < E.nu; u++) {
        const int s = u % ME_S, i = E.u_item[u], q = E.u_idx[u], nbt = me_nbt(i), c = i % ME_CTX;
        const uint8_t *w = E.w + (uint32_t)s * ME_WS;
        uint8_t *h = E.gu + (uint32_t)c * 2 * ME_HC;
        atomic_uint *dep = q < ME_GU ? &E.xready[i] : &E.hready[i];
        while (atomic_load_explicit(&E.freed[s], memory_order_acquire) != (unsigned)(u / ME_S) ||
               !atomic_load_explicit(&E.ready[s], memory_order_acquire)) __asm__ volatile("pause(#8)" ::: "memory");
        while (atomic_load_explicit(dep, memory_order_acquire) != (unsigned)nbt) __asm__ volatile("pause(#8)" ::: "memory");
        if (q < ME_GU) {
            uint8_t *o = h + (q >= 16 ? ME_HC : 0) + (q & 15) * 2048;
            for (int b = 0; b < nbt; b++) me_mac(E.xt + (uint32_t)c * ME_XC + b * 131072, w, 64, o + b * 32768);
            atomic_store_explicit(&E.ready[s], 0, memory_order_relaxed);
            atomic_fetch_add_explicit(&E.freed[s], 1, memory_order_release);
            if (q == ME_GU - 1) {
                hvx_scatter_sync(o + (nbt - 1) * 32768 + 1920); MM_SYNC();
                atomic_store_explicit(&E.gu_done, (unsigned)(i + 1), memory_order_release);
            }
        } else {
            uint8_t *o = E.y + (uint32_t)s * ME_YS;
            for (int r = 0; r < 4; r++)
                for (int b = 0; b < nbt; b++) me_mac(h + b * 32768, w + r * 32768, 16, o + (r * nbt + b) * 2048);
            hvx_scatter_sync(o + (4 * nbt - 1) * 2048 + 1920); MM_SYNC();
            atomic_store_explicit(&E.hmxd, ++nd, memory_order_release);
            if (q == ME_GU + ME_D - 1) atomic_store_explicit(&E.d_done, (unsigned)(i + 1), memory_order_release);
        }
    }
}

/* gather 32 tokens of X into activation tiles */
static void me_gather(int tid, int i, int b) {
    const me_item *it = &E.it[i];
    const uint16_t *tok = (const uint16_t *)(E.ar + it->tok) + b * 32;
    uint8_t *raw = E.xraw + (uint32_t)(tid - 1) * 131072;
    hvx_dma_desc0_t *d = g_me_rows[tid];
    int have = (int)it->g - b * 32; if (have > 32) have = 32;
    for (int t = have - 1; t >= 0; t--)
        hmx_dma_fill_link(&d[t], t + 1 < have ? &d[t + 1] : 0, E.x + (size_t)tok[t] * 4096, raw + t * 4096, 4096, 1u);
    Q6_dmstart_A(&d[0].d); (void)Q6_R_dmwait();
    HVX_Vector *o0 = (HVX_Vector *)(E.xt + (uint32_t)(i % ME_CTX) * ME_XC + b * 131072);
    for (int t = 0; t < 32; t += 2) {
        const HVX_Vector *p = (const HVX_Vector *)(raw + t * 4096), *q = p + 32;
        HVX_Vector *o = o0 + t / 2;
        for (int k = 0; k < 32; k++, o += 32) {
            HVX_VectorPair v = Q6_W_vshuff_VVR(t + 1 < have ? q[k] : Q6_V_vzero(), t < have ? p[k] : Q6_V_vzero(), -2);
            o[0] = Q6_V_lo_W(v); o[16] = Q6_V_hi_W(v);
        }
    }
}

/* gate tiles := SiLU(gate * back) * up. back undoes the token's input scale; up and the result keep it */
static void me_silu(int i, int b) {
    const me_item *it = &E.it[i];
    const uint16_t *tok = (const uint16_t *)(E.ar + it->tok) + b * 32;
    const int have = (int)it->g - b * 32;
    HVX_Vector *G = (HVX_Vector *)(E.gu + (uint32_t)(i % ME_CTX) * 2 * ME_HC + b * 32768), *U = G + ME_HC / 128;
    for (int v = 0; v < 16; v++) {
        float f0 = 2 * v < have ? E.back[tok[2 * v]] : 0, f1 = 2 * v + 1 < have ? E.back[tok[2 * v + 1]] : 0;
        const HVX_Vector b0 = Q6_V_vsplat_R(*(int *)&f0), b1 = Q6_V_vsplat_R(*(int *)&f1);
        for (int c = 0; c < 16; c += 2) {
            HVX_Vector *g0 = G + c * 16 + v, *g1 = g0 + 16;
            HVX_VectorPair p0 = hvx_f16_to_f32_shuff(*g0), p1 = hvx_f16_to_f32_shuff(*g1);
            HVX_VectorPair u0 = hvx_f16_to_f32_shuff(U[c * 16 + v]), u1 = hvx_f16_to_f32_shuff(U[c * 16 + 16 + v]);
            const HVX_Vector x[4] = { FMUL(Q6_V_lo_W(p0), b0), FMUL(Q6_V_hi_W(p0), b1), FMUL(Q6_V_lo_W(p1), b0), FMUL(Q6_V_hi_W(p1), b1) };
            HVX_Vector s[4] = { x[0], x[1], x[2], x[3] };
            mm_sigmoid4(s);
#define SG(k, u) FMUL(FMUL(s[k], x[k]), u)
            *g0 = hvx_f32_to_f16_shuff(SG(0, Q6_V_lo_W(u0)), SG(1, Q6_V_hi_W(u0)));
            *g1 = hvx_f32_to_f16_shuff(SG(2, Q6_V_lo_W(u1)), SG(3, Q6_V_hi_W(u1)));
#undef SG
        }
    }
}

static void me_unpack(int tid, int u, const uint8_t *raw) {
    const int q = E.u_idx[u];
    uint8_t *w = E.w + (uint32_t)(u % ME_S) * ME_WS;
    mm_thr *T = &g_mm_thr[tid];
    if (q < ME_GU) { int t = q < 16 ? E.gt : E.ut; mm_unpack32(t, raw, 8 * mm_block(t), 8, (HVX_Vector *)w, T->g, 0x4c00); }
    else { const uint32_t R = 2 * mm_block(E.dt); for (int r = 0; r < 4; r++) mm_unpack32(E.dt, raw + r * 32 * R, R, 2, (HVX_Vector *)(w + r * 32768), T->g, 0x4c00); }
}

static void me_store(unsigned c) {      /* down unit: 4 x 32 columns -> [64 column tiles][tokens, made even][32] */
    const int i = (int)c / ME_D, q = (int)c % ME_D, u = E.dstart[i] + q, s = u % ME_S, nbt = me_nbt(i), nv = ((int)E.it[i].g + 1) / 2;
    const HVX_Vector *y = (const HVX_Vector *)(E.y + (uint32_t)s * ME_YS);
    uint8_t *out = E.ar + E.it[i].y + (uint32_t)(q * 4 * nv) * 128;
    HVX_Vector *o = (HVX_Vector *)out;
    for (int r = 0; r < 4; r++, y += nbt * 16) for (int v = 0; v < nv; v++) *o++ = Q6_Vh_vdeal_Vh(y[v]);
    MM_SYNC();
    for (uint32_t k = 0; k < (uint32_t)nv * 512; k += 64) __asm__ volatile("dccleaninva(%0)" :: "r"(out + k) : "memory");
    MM_SYNC();
    atomic_store_explicit(&E.ready[s], 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&E.freed[s], 1, memory_order_release);
}

#define ME_CLAIM(ctr, v) atomic_compare_exchange_strong(&E.ctr, &(v), (v) + 1)
static void me_work(int tid) {
    if (tid >= g_mm_nthreads) return;
    if (tid == 0) { me_hmx(); return; }
    mm_thr *T = &g_mm_thr[tid];
    int cur = -1, next = -1, cb = 0, nb = 0;
    for (;;) {
        unsigned c = atomic_load_explicit(&E.cons, memory_order_relaxed);
        if (c < atomic_load_explicit(&E.hmxd, memory_order_acquire)) {
            if (ME_CLAIM(cons, c)) me_store(c);
            continue;
        }
        unsigned s = atomic_load_explicit(&E.snext, memory_order_relaxed);
        if (s < (unsigned)E.nx && E.t_item[s] < atomic_load_explicit(&E.gu_done, memory_order_acquire)) {
            if (ME_CLAIM(snext, s)) { me_silu(E.t_item[s], E.t_bt[s]); MM_SYNC(); atomic_fetch_add_explicit(&E.hready[E.t_item[s]], 1, memory_order_release); }
            continue;
        }
        unsigned x = atomic_load_explicit(&E.xnext, memory_order_relaxed);
        if (x < (unsigned)E.nx && E.t_item[x] < atomic_load_explicit(&E.d_done, memory_order_acquire) + ME_CTX) {
            if (ME_CLAIM(xnext, x)) {
                if (next >= 0) (void)Q6_R_dmwait();
                me_gather(tid, E.t_item[x], E.t_bt[x]); MM_SYNC();
                atomic_fetch_add_explicit(&E.xready[E.t_item[x]], 1, memory_order_release);
            }
            continue;
        }
        if (next < 0) {
            unsigned u = atomic_load_explicit(&E.unp, memory_order_relaxed);
            if (u < (unsigned)E.nu) {
                if (atomic_load_explicit(&E.freed[u % ME_S], memory_order_acquire) == u / ME_S) {
                    if (!ME_CLAIM(unp, u)) continue;
                    const me_item *it = &E.it[E.u_item[u]];
                    const int q = E.u_idx[u];
                    const uint32_t len = 256 * mm_block(q < 16 ? E.gt : q < ME_GU ? E.ut : E.dt);   /* 64K weights either way */
                    const uint32_t src = q < 16 ? it->gw + q * len : q < ME_GU ? it->uw + (q - 16) * len : it->dw + (q - ME_GU) * len;
                    hmx_dma_fill_link(&g_mm_desc[tid][nb], 0, E.ar + src, T->raw[nb], len, 1u);
                    Q6_dmstart_A(&g_mm_desc[tid][nb].d);
                    next = (int)u;
                }
            } else if (cur < 0 && atomic_load_explicit(&E.cons, memory_order_relaxed) >= (unsigned)(E.n * ME_D)) break;
        }
        if (cur >= 0) {
            me_unpack(tid, cur, T->raw[cb]); MM_SYNC();
            atomic_store_explicit(&E.ready[cur % ME_S], 1, memory_order_release);
            cur = -1;
            continue;
        }
        if (next >= 0) { (void)Q6_R_dmwait(); cur = next; cb = nb; nb ^= 1; next = -1; continue; }
        __asm__ volatile("pause(#8)" ::: "memory");
    }
}

/* mailbox job kind 2: mb[4..] = items, item list, types (gate | up << 8 | down << 16), X [T][2048], back [T], T */
static int me_serve(uint8_t *ar, uint32_t asz, const volatile uint32_t *mb, uint32_t *us) {
    const uint32_t n = mb[4], lo = mb[5], ty = mb[6], xo = mb[7], bo = mb[8], T = mb[9];
    uint64_t t0 = qurt_sysclock_get_hw_ticks();
    if (n < 1 || n > ME_IT || lo + n * sizeof(me_item) > asz || !T || T > 65535 || xo + T * 4096 > asz || bo + T * 4 > asz) return 0;
    E.gt = ty & 255; E.ut = (ty >> 8) & 255; E.dt = (ty >> 16) & 255;
    const uint32_t bg = mm_block(E.gt), bu = mm_block(E.ut), bd = mm_block(E.dt);
    if (!bg || !bu || !bd || bg > 110 || bu > 110 || bd > 110) return 0;
    dc_range(ar + lo, n * sizeof(me_item), 1); dc_range(ar + bo, T * 4, 1);
    E.ar = ar; E.x = ar + xo; E.back = (const float *)(ar + bo); E.n = (int)n; E.nx = 0;
    for (uint32_t i = 0; i < n; i++) {
        const me_item *s = (const me_item *)(ar + lo) + i;
        E.it[i] = *s;
        if (!s->g || s->g > ME_G || s->gw + 4096 * bg > asz || s->uw + 4096 * bu > asz || s->dw + 4096 * bd > asz ||
            s->tok + s->g * 2 > asz || (s->y & 127) || s->y + ((s->g + 1) & ~1u) * 4096 > asz) return 0;
        dc_range(ar + s->tok, s->g * 2, 1);
        for (uint32_t t = 0; t < s->g; t++) if (((const uint16_t *)(ar + s->tok))[t] >= T) return 0;
        for (int b = 0; b < me_nbt((int)i); b++) { E.t_item[E.nx] = (uint8_t)i; E.t_bt[E.nx++] = (uint8_t)b; }
        atomic_store(&E.xready[i], 0); atomic_store(&E.hready[i], 0);
    }
    int u = 0;
    for (int i = 0; i <= (int)n; i++) {
        if (i < (int)n) for (int q = 0; q < ME_GU; q++, u++) { E.u_item[u] = (uint16_t)i; E.u_idx[u] = (uint16_t)q; }
        if (i > 0) { E.dstart[i - 1] = (uint16_t)u; for (int q = 0; q < ME_D; q++, u++) { E.u_item[u] = (uint16_t)(i - 1); E.u_idx[u] = (uint16_t)(ME_GU + q); } }
    }
    E.nu = u;
    for (int s = 0; s < ME_S; s++) { atomic_store(&E.ready[s], 0); atomic_store(&E.freed[s], 0); }
    atomic_store(&E.unp, 0); atomic_store(&E.xnext, 0); atomic_store(&E.snext, 0); atomic_store(&E.hmxd, 0);
    atomic_store(&E.cons, 0); atomic_store(&E.gu_done, 0); atomic_store(&E.d_done, 0);
    if (mm_setup()) return 0;
    E.xt = g_mm_x; E.gu = E.xt + ME_CTX * ME_XC; E.w = E.gu + ME_CTX * 2 * ME_HC; E.y = E.w + ME_S * ME_WS; E.xraw = E.y + ME_S * ME_YS;
    if (E.xraw + (N_HVX_THREADS - 1) * 131072 > (uint8_t *)g_sc + g_vtcm_sz) return 0;
    if (compute_resource_hmx_lock(g_vtcm_rctx)) return 0;
    __asm__ volatile("bias = mxmem2(%0)" :: "r"(g_mm_bias) : "memory");
    mm_dispatch(MM_JOB_MOE);
    compute_resource_hmx_unlock(g_vtcm_rctx);
    *us = (uint32_t)(((qurt_sysclock_get_hw_ticks() - t0) * 1000u) / 19200u);
    return 1;
}
