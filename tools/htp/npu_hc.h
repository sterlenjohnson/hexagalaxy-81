/* One hyper-connection step on the NPU, included after npu_mm.h:
 *   l = down(xn) / 4   (260 = 256 low-rank + 4 inject), g = up(SiLU(l[0..255])),
 *   mixed[i] = sum over the 4 streams s of xn[s][i] * sigmoid(g[s][i]) / 4
 * xn [T][4 * 2048] FP16, scaled per token; back[t] undoes the scale. mixed and inject stay scaled.
 * Both multiplies are mm_pipe; only what happens to a finished result column differs (mm_hc_out). */
static struct {
    const float *back; float lb[MM_TMAX] __attribute__((aligned(128)));   /* lb: scale of the low-rank part */
    uint8_t *lo, *mix, *inj;
} H;

/* SiLU of the low-rank part, then a new scale per token so its largest value is in [1, 2) */
static void hc_lo(void) {
    for (int b = 0; b < J.nbt; b++) for (int v = 0; v < 16; v++) {
        HVX_Vector *x = (HVX_Vector *)(H.lo + b * 8 * 2048) + v, r[8][2], mx[2] = { Q6_V_vzero(), Q6_V_vzero() };
        const int t = b * 32 + v * 2;
        const HVX_Vector ab = Q6_V_vsplat_R(0x7fffffff);
        float f[2], s[2];
        for (int k = 0; k < 2; k++) { f[k] = t + k < J.T ? H.back[t + k] * 0.25f : 0; H.lb[t + k] = 1; s[k] = 1; }
        const HVX_Vector b0 = Q6_V_vsplat_R(*(int *)&f[0]), b1 = Q6_V_vsplat_R(*(int *)&f[1]);
        for (int c = 0; c < 8; c += 2) {
            HVX_VectorPair p = hvx_f16_to_f32_shuff(x[c * 16]), q = hvx_f16_to_f32_shuff(x[c * 16 + 16]);
            HVX_Vector y[4] = { FMUL(Q6_V_lo_W(p), b0), FMUL(Q6_V_hi_W(p), b1),
                                FMUL(Q6_V_lo_W(q), b0), FMUL(Q6_V_hi_W(q), b1) }, g[4] = { y[0], y[1], y[2], y[3] };
            mm_sigmoid4(g);
            for (int k = 0; k < 4; k++) {
                HVX_Vector z = FMUL(y[k], g[k]);
                r[c + k / 2][k & 1] = z;
                mx[k & 1] = Q6_Vw_vmax_VwVw(mx[k & 1], Q6_V_vand_VV(z, ab));     /* positive floats order like integers */
            }
        }
        for (int k = 0; k < 2; k++) {
            uint32_t m = 0, w[32] __attribute__((aligned(128)));
            *(HVX_Vector *)w = mx[k];
            for (int i = 0; i < 32; i++) if (w[i] > m) m = w[i];
            const int e = (int)(m >> 23) - 127;
            if (m && e > -60 && e < 60) { uint32_t u = (uint32_t)(127 - e) << 23, d = (uint32_t)(127 + e) << 23; s[k] = *(float *)&u; H.lb[t + k] = *(float *)&d; }
        }
        const HVX_Vector s0 = Q6_V_vsplat_R(*(int *)&s[0]), s1 = Q6_V_vsplat_R(*(int *)&s[1]);
        for (int c = 0; c < 8; c++) x[c * 16] = hvx_f32_to_f16_shuff(FMUL(r[c][0], s0), FMUL(r[c][1], s1));
    }
}

/* finished columns c .. c + J.grp - 1 */
static void hc_out(int c) {
    if (J.mode == 1) {
        const HVX_Vector *y = (const HVX_Vector *)(g_mm_y + (uint32_t)(c % J.S) * MM_YSLOT);
        if (c < 8) { for (int b = 0; b < J.nbt; b++) for (int v = 0; v < 16; v++) ((HVX_Vector *)(H.lo + (b * 8 + c) * 2048))[v] = y[b * 16 + v]; return; }
        mm_out(H.inj, y);
        return;
    }
    HVX_Vector *out = (HVX_Vector *)(H.mix + (uint32_t)(c / 4) * J.ys);
    const HVX_Vector *g[4], *x[4]; const float q = 0.25f;
    const HVX_Vector vq = Q6_V_vsplat_R(*(int *)&q);
    for (int s = 0; s < 4; s++) { g[s] = (const HVX_Vector *)(g_mm_y + (uint32_t)((c + s) % J.S) * MM_YSLOT); x[s] = (const HVX_Vector *)(g_mm_x + (uint32_t)(s * 64 + c / 4) * 2048); }
    for (int v = 0; v < (J.T + 1) / 2; v++) {
        const int xo = (v / 16) * 256 * 16 + (v & 15);
        const HVX_Vector l0 = Q6_V_vsplat_R(*(int *)&H.lb[2 * v]), l1 = Q6_V_vsplat_R(*(int *)&H.lb[2 * v + 1]);
        HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
        for (int s = 0; s < 4; s += 2) {
            HVX_VectorPair p = hvx_f16_to_f32_shuff(g[s][v]), r = hvx_f16_to_f32_shuff(g[s + 1][v]);
            HVX_VectorPair xa = hvx_f16_to_f32_shuff(x[s][xo]), xb = hvx_f16_to_f32_shuff(x[s + 1][xo]);
            HVX_Vector sg[4] = { FMUL(Q6_V_lo_W(p), l0), FMUL(Q6_V_hi_W(p), l1), FMUL(Q6_V_lo_W(r), l0), FMUL(Q6_V_hi_W(r), l1) };
            mm_sigmoid4(sg);
            a0 = FADD(a0, FADD(FMUL(sg[0], Q6_V_lo_W(xa)), FMUL(sg[2], Q6_V_lo_W(xb))));
            a1 = FADD(a1, FADD(FMUL(sg[1], Q6_V_hi_W(xa)), FMUL(sg[3], Q6_V_hi_W(xb))));
        }
        out[v] = Q6_Vh_vdeal_Vh(hvx_f32_to_f16_shuff(FMUL(a0, vq), FMUL(a1, vq)));
    }
    MM_SYNC();
    for (uint32_t i = 0; i < J.ys; i += 64) __asm__ volatile("dccleaninva(%0)" :: "r"((uint8_t *)out + i) : "memory");
}

/* mailbox job kind 3: mb[4..] = T | (up_type << 16), xn, back, mixed [64][T, made even][32], inject [T, made even][32], down, (kind), up */
static int hc_serve(uint8_t *ar, uint32_t asz, const volatile uint32_t *mb, uint32_t *us) {
    const uint32_t T = mb[4] & 0xffffu, ut_raw = mb[4] >> 16, xo = mb[5], bo = mb[6], mo = mb[7], io = mb[8], wd = mb[9], wu = mb[11], ys = ((T + 1) & ~1u) * 64;
    const int ut = ut_raw ? (int)ut_raw : MM_Q4_K;
    if (!T || T > 128 || (ut != MM_Q4_K && ut != MM_Q5_K && ut != MM_Q6_K && ut != MM_Q8_0) || !wd || !wu || xo + T * 16384 > asz || bo + T * 4 > asz || mo + 64 * ys > asz || io + ys > asz || ((mo | io) & 127)) return 0;
    uint64_t t0 = qurt_sysclock_get_hw_ticks();
    dc_range(ar + bo, T * 4, 1);
    H.back = (const float *)(ar + bo); H.mix = ar + mo; H.inj = ar + io;
    if (mm_setup() || compute_resource_hmx_lock(g_vtcm_rctx)) return 0;
    H.lo = g_mm_w; g_mm_w += 128 << 10; g_mm_wsz -= 128 << 10;
    J.mode = 1;
    int rc = mm_run((const uint8_t *)(uintptr_t)wd, MM_Q8_0, 8192, 260, (int)T, ar + xo, H.inj, 1);
    if (!rc) {
        hc_lo();
        J.mode = 2; J.grp = 4; J.xt = H.lo;
        rc = mm_run((const uint8_t *)(uintptr_t)wu, ut, 256, 8192, (int)T, 0, H.mix, 0);
    }
    compute_resource_hmx_unlock(g_vtcm_rctx);
    *us = (uint32_t)(((qurt_sysclock_get_hw_ticks() - t0) * 1000u) / 19200u);
    return rc == 0;
}
