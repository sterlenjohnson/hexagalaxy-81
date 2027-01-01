/* npu_mm.h - prompt-reading kernels for the v81 CDSP (docs/npu-matmul.md).
 * Included by hmx_gdn_skel.c after the reference library, whose thread pool,
 * DMA helpers and VTCM/HMX setup it uses.
 *
 * Unpack: stock row-major GGUF blocks -> FP16 HMX weight tiles. A strip of 32
 * rows is copied to VTCM by DMA. Per tile (32 rows x 32 columns) halfword
 * gathers collect the codes of the 32 rows, a second gather maps every group
 * of 8 weights to a 16-bit word (2 bits per weight) and vlut16 turns codes
 * (plus sign or delta bit) into FP16, times one scale per row.
 * Everything the DSP reads from the host goes through cache-bypassing DMA. */
#pragma once
#include "../../src/quant_tables.h"
#include "../../src/quant_iq2s.h"
#include "../../src/quant_iq3.h"

#define MM_VERSION 6u     /* mailbox job format, checked by src/npu_gdn.c */
enum { MM_Q4_0 = 2, MM_Q8_0 = 8, MM_Q4_K = 12, MM_Q5_K = 13, MM_Q6_K = 14, MM_IQ2_XXS = 16, MM_IQ2_XS = 17,
       MM_IQ3_XXS = 18, MM_IQ1_S = 19, MM_IQ3_S = 21, MM_IQ2_S = 22, MM_IQ1_M = 29 };
enum { MM_RAW = 64 << 10, MM_TMAX = 256, MM_YSLOT = MM_TMAX * 64, MM_SMAX = 24, MM_XAREA = 2 << 20 };

/* fixed lookup data at the start of the area, then per-thread buffers */
typedef struct {
    uint16_t iq1[2048];      /* 2 bits per weight: 0,1,2 = -1,0,1 */
    uint16_t xs[512];        /* 2 bits per weight: 0,1,2 = 8,25,43 */
    uint16_t xxs[256];
    uint16_t sgn[128];       /* bit 2j = sign of weight j */
    uint16_t iq2s[1024];     /* 2 bits per weight: 0,1,2 = 8,25,43 */
    uint16_t sgn8[256];      /* bit 2j = sign of weight j (raw sign byte) */
    uint16_t iq3xxs[256];    /* 4 weights x 3-bit code: c0|(c2<<4)|(c1<<8)|(c3<<12) */
    uint16_t iq3s[512];      /* 4 weights x 3-bit code: c0|(c2<<4)|(c1<<8)|(c3<<12) */
    uint16_t sgn3_7[256];    /* 128 x 2 halfwords: bit 3 of each nibble = sign */
    uint16_t sgn3_8[512];    /* 256 x 2 halfwords: bit 3 of each nibble = sign */
} mm_lut;
typedef struct {
    uint8_t raw[2][MM_RAW];           /* DMA targets */
    HVX_Vector g[256];                /* 32 KB: gather results */
} mm_thr;                             /* 160 KB */
/* VTCM: lookup data + HMX scales 64 KB | threads 960 KB | X 2 MB | Y slots 384 KB | W slots, the rest */

static mm_lut g_mm_lut_ddr __attribute__((aligned(128)));
static int g_mm_lut_ok;
static const mm_lut *g_mm_lut;        /* VTCM */
static mm_thr *g_mm_thr;              /* VTCM */
static uint8_t *g_mm_x, *g_mm_y, *g_mm_w;
static uint32_t g_mm_wsz;
static uint16_t *g_mm_bias;           /* HMX output scale 1/16, takes the weight boost out */
static int g_mm_nthreads = N_HVX_THREADS; /* active DSP threads (2..N_HVX_THREADS; tid 0 = HMX) */
static hvx_dma_desc0_t g_mm_desc[N_HVX_THREADS][2] __attribute__((aligned(64)));

static struct {
    const uint8_t *w, *x; uint8_t *y;
    int type, K, M, T, nbt, ncol, nk, ck, S;
    int mode, grp;                    /* 0: results go to y; 1, 2: hyper-connections (npu_hc.h), grp columns at a time */
    const uint8_t *xt;                /* X tiles */
    uint32_t rb, rc;                  /* row bytes: whole row, one chunk */
    uint32_t slot, xslot, ys;         /* W slot (64KB aligned), X block stride, Y bytes per tile column */
    atomic_uint unp, hmx, cons, xnext;
    atomic_uint ready[MM_SMAX], freed[MM_SMAX];
} J;

static uint8_t *mm_vtcm(void) { return (uint8_t *)(((uintptr_t)g_sc + 65535u) & ~65535u); }

static int mm_setup(void) {
    if (!g_mm_lut_ok) {
        for (int i = 0; i < 2048; i++) { uint32_t v = 0; for (int j = 0; j < 8; j++) v |= (uint32_t)(iq1s_grid_bytes[i][j] + 1) << (2 * j); g_mm_lut_ddr.iq1[i] = (uint16_t)v; }
        for (int i = 0; i < 512; i++) { uint32_t v = 0; for (int j = 0; j < 8; j++) { int b = iq2xs_grid_bytes[i][j]; v |= (uint32_t)(b == 8 ? 0 : b == 25 ? 1 : 2) << (2 * j); } g_mm_lut_ddr.xs[i] = (uint16_t)v; }
        for (int i = 0; i < 256; i++) { uint32_t v = 0; for (int j = 0; j < 8; j++) { int b = iq2xxs_grid_bytes[i][j]; v |= (uint32_t)(b == 8 ? 0 : b == 25 ? 1 : 2) << (2 * j); } g_mm_lut_ddr.xxs[i] = (uint16_t)v; }
        for (int i = 0; i < 128; i++) { uint32_t v = 0; for (int j = 0; j < 8; j++) v |= (uint32_t)((ksigns_iq2xs[i] >> j) & 1) << (2 * j); g_mm_lut_ddr.sgn[i] = (uint16_t)v; }
        for (int i = 0; i < 1024; i++) { uint64_t g = iq2s_grid_u64[i]; uint32_t v = 0; for (int j = 0; j < 8; j++) { int b = (int)((g >> (8 * j)) & 255u); v |= (uint32_t)(b == 8 ? 0 : b == 25 ? 1 : 2) << (2 * j); } g_mm_lut_ddr.iq2s[i] = (uint16_t)v; }
        for (int i = 0; i < 256; i++) { uint32_t v = 0; for (int j = 0; j < 8; j++) v |= (uint32_t)((i >> j) & 1) << (2 * j); g_mm_lut_ddr.sgn8[i] = (uint16_t)v; }
        for (int i = 0; i < 256; i++) { uint32_t g = iq3xxs_grid_u32[i], c[4]; for (int j = 0; j < 4; j++) { uint32_t b = (g >> (8 * j)) & 255u; c[j] = b == 62 ? 7u : ((b - 4u) >> 3); } g_mm_lut_ddr.iq3xxs[i] = (uint16_t)(c[0] | (c[2] << 4) | (c[1] << 8) | (c[3] << 12)); }
        for (int i = 0; i < 512; i++) { uint32_t g = iq3s_grid_u32[i], c[4]; for (int j = 0; j < 4; j++) { uint32_t b = (g >> (8 * j)) & 255u; c[j] = (b - 1u) >> 1; } g_mm_lut_ddr.iq3s[i] = (uint16_t)(c[0] | (c[2] << 4) | (c[1] << 8) | (c[3] << 12)); }
        for (int i = 0; i < 256; i++) {
            uint32_t lo = (uint32_t)i & 15u, hi = (uint32_t)i >> 4;
            g_mm_lut_ddr.sgn3_8[2 * i]     = (uint16_t)(((lo & 1u) << 3) | (((lo >> 2) & 1u) << 7) | (((lo >> 1) & 1u) << 11) | (((lo >> 3) & 1u) << 15));
            g_mm_lut_ddr.sgn3_8[2 * i + 1] = (uint16_t)(((hi & 1u) << 3) | (((hi >> 2) & 1u) << 7) | (((hi >> 1) & 1u) << 11) | (((hi >> 3) & 1u) << 15));
        }
        for (int i = 0; i < 128; i++) {
            uint32_t sg = ksigns_iq2xs[i];
            g_mm_lut_ddr.sgn3_7[2 * i]     = g_mm_lut_ddr.sgn3_8[2 * sg];
            g_mm_lut_ddr.sgn3_7[2 * i + 1] = g_mm_lut_ddr.sgn3_8[2 * sg + 1];
        }
        g_mm_lut_ok = 1;
    }
    uint8_t *b = mm_vtcm();
    uint8_t *e = (uint8_t *)g_sc + g_vtcm_sz;
    g_mm_thr = (mm_thr *)(b + 65536);
    g_mm_x = b + 65536 + 15 * 65536;                /* 6 x 160 KB = 15 x 64 KB */
    g_mm_y = g_mm_x + MM_XAREA; g_mm_w = g_mm_y + MM_SMAX * MM_YSLOT;
    if (!g_sc || g_mm_w + (1 << 20) > e) return -1;
    g_mm_wsz = (uint32_t)(e - g_mm_w);
    J.mode = 0; J.grp = 1; J.xt = g_mm_x;
    HVX_Vector *d = (HVX_Vector *)b; const HVX_Vector *s = (const HVX_Vector *)&g_mm_lut_ddr;
    for (uint32_t i = 0; i < sizeof(mm_lut) / 128; i++) d[i] = s[i];
    g_mm_lut = (const mm_lut *)b;
    g_mm_bias = (uint16_t *)(b + 32768);
    for (int i = 0; i < 128; i++) g_mm_bias[i] = (i < 64 && !(i & 1)) ? 0x2c00u : 0u;
    return 0;
}

/* wait for this thread's stores: DMA and other threads do not see the store queue */
#define MM_SYNC() __asm__ volatile("syncht" ::: "memory")
/* bytes per 256 weights */
static uint32_t mm_block(int type) {
    return type == MM_IQ1_S ? 50 : type == MM_IQ1_M ? 56 : type == MM_IQ2_XXS ? 66 : type == MM_IQ2_XS ? 74 :
           type == MM_IQ2_S ? 82 : type == MM_IQ3_XXS ? 98 : type == MM_IQ3_S ? 110 :
           type == MM_Q4_0 ? 144 : type == MM_Q4_K ? 144 : type == MM_Q5_K ? 176 : type == MM_Q6_K ? 210 : type == MM_Q8_0 ? 272 : 0;
}

#define VSPL(odd, even) Q6_V_vsplat_R((int)(((uint32_t)(uint16_t)(odd) << 16) | (uint16_t)(even)))
#define VAND Q6_V_vand_VV
#define VOR Q6_V_vor_VV
#define VADDH Q6_Vh_vadd_VhVh
#define DUP_E(v) Q6_Vh_vshuffe_VhVh(v, v)
#define DUP_O(v) Q6_Vh_vshuffo_VhVh(v, v)
#define GATH(dst, base, len, off) Q6_vgather_ARMVh((dst), (uint32_t)(uintptr_t)(base), (len) - 1, (off))
#define MULQ(s, x) Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(s, x))

static const uint16_t mm_val_iq1[64] __attribute__((aligned(128))) = {   /* grid + delta; entries at even halfwords */
    0xbb00, 0, 0x3000, 0, 0x3c80, 0, 0, 0, 0xbc80, 0, 0xb000, 0, 0x3b00, 0 };
static const uint16_t mm_val_iq2[64] __attribute__((aligned(128))) = {   /* 1, 3.125, 5.375 */
    0x3c00, 0, 0x4240, 0, 0x4560, 0, 0, 0, 0xbc00, 0, 0xc240, 0, 0xc560, 0 };
static const uint16_t mm_val_iq3xxs[64] __attribute__((aligned(128))) = { /* +/-(1, 3, 5, 7, 9, 11, 13, 15.5) */
    0x3c00, 0, 0x4200, 0, 0x4500, 0, 0x4700, 0, 0x4880, 0, 0x4980, 0, 0x4a80, 0, 0x4bc0, 0,
    0xbc00, 0, 0xc200, 0, 0xc500, 0, 0xc700, 0, 0xc880, 0, 0xc980, 0, 0xca80, 0, 0xcbc0, 0 };
static const uint16_t mm_val_iq3s[64] __attribute__((aligned(128))) = {   /* +/-(1, 3, 5, 7, 9, 11, 13, 15) */
    0x3c00, 0, 0x4200, 0, 0x4500, 0, 0x4700, 0, 0x4880, 0, 0x4980, 0, 0x4a80, 0, 0x4b80, 0,
    0xbc00, 0, 0xc200, 0, 0xc500, 0, 0xc700, 0, 0xc880, 0, 0xc980, 0, 0xca80, 0, 0xcb80, 0 };

/* codes of 8 weights per row (nibble = code | sign << 2) -> 4 weight vectors */
static inline void mm_put8(HVX_Vector *d, HVX_Vector s, HVX_Vector tab, HVX_Vector scq) {
    HVX_VectorPair a = Q6_Wh_vlut16_VbVhR_nomatch(s, tab, 0);
    HVX_VectorPair b = Q6_Wh_vlut16_VbVhR_nomatch(Q6_Vuh_vlsr_VuhR(s, 4), tab, 0);
    d[0] = MULQ(scq, Q6_V_lo_W(a));
    d[1] = MULQ(scq, Q6_V_lo_W(b));
    d[2] = MULQ(scq, Q6_V_hi_W(a));
    d[3] = MULQ(scq, Q6_V_hi_W(b));
}

/* 8 weights per row packed as [w0|w2<<4, w1|w3<<4, w4|w6<<4, w5|w7<<4] -> 4 weight vectors */
static inline void mm_put8_iq3(HVX_Vector *d, HVX_Vector s, HVX_Vector tab, HVX_Vector scq) {
    HVX_VectorPair a = Q6_Wh_vlut16_VbVhR_nomatch(s, tab, 0);
    HVX_VectorPair b = Q6_Wh_vlut16_VbVhR_nomatch(Q6_Vuh_vlsr_VuhR(s, 4), tab, 0);
    HVX_VectorPair p = Q6_Wh_vshuffoe_VhVh(Q6_V_hi_W(a), Q6_V_lo_W(a));
    HVX_VectorPair q = Q6_Wh_vshuffoe_VhVh(Q6_V_hi_W(b), Q6_V_lo_W(b));
    d[0] = MULQ(scq, Q6_V_lo_W(p));
    d[1] = MULQ(scq, Q6_V_lo_W(q));
    d[2] = MULQ(scq, Q6_V_hi_W(p));
    d[3] = MULQ(scq, Q6_V_hi_W(q));
}

static const uint16_t mm_val_q4[64] __attribute__((aligned(128))) = {   /* 0..15 */
    0, 0, 0x3c00, 0, 0x4000, 0, 0x4200, 0, 0x4400, 0, 0x4500, 0, 0x4600, 0, 0x4700, 0,
    0x4800, 0, 0x4880, 0, 0x4900, 0, 0x4980, 0, 0x4a00, 0, 0x4a80, 0, 0x4b00, 0, 0x4b80, 0 };
static const uint16_t mm_val_q4_0[64] __attribute__((aligned(128))) = { /* -8..+7 */
    0xc800, 0, 0xc700, 0, 0xc600, 0, 0xc500, 0, 0xc400, 0, 0xc200, 0, 0xc000, 0, 0xbc00, 0,
    0x0000, 0, 0x3c00, 0, 0x4000, 0, 0x4200, 0, 0x4400, 0, 0x4500, 0, 0x4600, 0, 0x4700, 0 };

/* Q4_0: 18 bytes per 32 weights (2B fp16 d + 16B qs; low nibbles cols 0..15, high nibbles cols 16..31) */
static void mm_unpack32_q4_0(const uint8_t *raw, uint32_t R, int ntile, HVX_Vector *dst, HVX_Vector *g,
                             HVX_Vector row, HVX_Vector row2, HVX_Vector vb) {
    const uint32_t M = 32 * R;
    const HVX_Vector tab = *(const HVX_Vector *)mm_val_q4_0;
    for (int t0 = 0; t0 < ntile; t0 += 4) {
        for (int t = 0; t < 4; t++) {
            const uint8_t *p = raw + 18 * (t0 + t);
            GATH(&g[5 * t], p, M, row);
            for (int i = 0; i < 4; i++) GATH(&g[5 * t + 1 + i], p + 2 + 4 * i, M, row2);
        }
        for (int t = 0; t < 4; t++, dst += 16) {
            HVX_Vector dq = Q6_Vqf16_vmpy_VhfVhf(g[5 * t], vb);
            for (int i = 0; i < 4; i++) {
                HVX_Vector q = g[5 * t + 1 + i];
                HVX_VectorPair a = Q6_Wh_vlut16_VbVhR_nomatch(q, tab, 0);
                HVX_VectorPair b = Q6_Wh_vlut16_VbVhR_nomatch(Q6_Vuh_vlsr_VuhR(q, 4), tab, 0);
                a = Q6_Wh_vshuffoe_VhVh(Q6_V_hi_W(a), Q6_V_lo_W(a));
                b = Q6_Wh_vshuffoe_VhVh(Q6_V_hi_W(b), Q6_V_lo_W(b));
                dst[2 * i]     = MULQ(dq, Q6_V_lo_W(a));
                dst[2 * i + 1] = MULQ(dq, Q6_V_hi_W(a));
                dst[8 + 2 * i]     = MULQ(dq, Q6_V_lo_W(b));
                dst[8 + 2 * i + 1] = MULQ(dq, Q6_V_hi_W(b));
            }
        }
    }
}

/* Q4_K, Q5_K: value = d * scale * q - dmin * min, scale and min per 32 weights */
static void mm_unpack32_k(int type, const uint8_t *raw, uint32_t R, int nsb, HVX_Vector *dst, HVX_Vector *g,
                          HVX_Vector row, HVX_Vector row2, HVX_Vector vb) {
    const int q5 = type == MM_Q5_K;
    const uint32_t M = 32 * R, blk = q5 ? 176 : 144, qo = q5 ? 48 : 16;
    const HVX_Vector tab = *(const HVX_Vector *)mm_val_q4;
    const HVX_Vector m3f = Q6_Vb_vsplat_R(0x3f), m0f = Q6_Vb_vsplat_R(0x0f), m30 = Q6_Vb_vsplat_R(0x30), mff = VSPL(0xff, 0xff), m10 = Q6_Vb_vsplat_R(0x10);
    HVX_Vector *gq = g + 16, *gh = g + 4;
    (void)row;
    for (int sb = 0; sb < nsb; sb++, raw += blk, dst += 128) {
        for (int i = 0; i < 4; i++) GATH(&g[i], raw + 4 * i, M, row2);
        if (q5) for (int i = 0; i < 8; i++) GATH(&gh[i], raw + 16 + 4 * i, M, row2);
        for (int i = 0; i < 32; i++) GATH(&gq[i], raw + qo + 4 * i, M, row2);
        HVX_Vector dq = Q6_Vqf16_vmpy_VhfVhf(DUP_E(g[0]), vb), mq = Q6_Vqf16_vmpy_VhfVhf(DUP_O(g[0]), vb);
        HVX_Vector u0 = g[1], u1 = g[2], u2 = g[3];
        HVX_Vector s4[2] = { VAND(u0, m3f), VOR(VAND(u2, m0f), VAND(Q6_Vuw_vlsr_VuwR(u0, 2), m30)) };
        HVX_Vector n4[2] = { VAND(u1, m3f), VOR(VAND(Q6_Vuw_vlsr_VuwR(u2, 4), m0f), VAND(Q6_Vuw_vlsr_VuwR(u1, 2), m30)) };
        for (int p = 0; p < 4; p++) {          /* 64 columns: low nibbles tile 2p, high nibbles tile 2p + 1 */
            HVX_Vector sc[2], mn[2];
            for (int n = 0; n < 2; n++) {
                HVX_Vector a = s4[p >> 1], b = n4[p >> 1];
                if (n) { a = Q6_Vuh_vlsr_VuhR(a, 8); b = Q6_Vuh_vlsr_VuhR(b, 8); }
                a = VAND(a, mff); b = VAND(b, mff);
                a = (p & 1) ? DUP_O(a) : DUP_E(a); b = (p & 1) ? DUP_O(b) : DUP_E(b);
                sc[n] = Q6_Vqf16_vmpy_Vqf16Vhf(dq, Q6_Vhf_equals_Vh(a));
                mn[n] = Q6_Vqf16_vmpy_Vqf16Vhf(mq, Q6_Vhf_equals_Vh(b));
            }
            HVX_Vector *o0 = dst + 32 * p, *o1 = o0 + 16;
            for (int i = 0; i < 8; i++) {
                HVX_Vector q = gq[8 * p + i];
                HVX_VectorPair a, b;
                if (!q5) {
                    a = Q6_Wh_vlut16_VbVhR_nomatch(q, tab, 0);
                    b = Q6_Wh_vlut16_VbVhR_nomatch(Q6_Vuh_vlsr_VuhR(q, 4), tab, 0);
                } else {
                    HVX_Vector h = gh[i];
                    HVX_Vector ha = p < 3 ? Q6_Vw_vasl_VwR(h, 4 - 2 * p) : Q6_Vuw_vlsr_VuwR(h, 2);
                    HVX_Vector hb = p < 2 ? Q6_Vw_vasl_VwR(h, 3 - 2 * p) : Q6_Vuw_vlsr_VuwR(h, 2 * p - 3);
                    HVX_Vector qa = VOR(VAND(q, m0f), VAND(ha, m10)), qb = VOR(VAND(Q6_Vuw_vlsr_VuwR(q, 4), m0f), VAND(hb, m10));
                    a = Q6_W_vcombine_VV(Q6_Vhf_equals_Vh(Q6_Vuh_vlsr_VuhR(qa, 8)), Q6_Vhf_equals_Vh(VAND(qa, mff)));
                    b = Q6_W_vcombine_VV(Q6_Vhf_equals_Vh(Q6_Vuh_vlsr_VuhR(qb, 8)), Q6_Vhf_equals_Vh(VAND(qb, mff)));
                }
                a = Q6_Wh_vshuffoe_VhVh(Q6_V_hi_W(a), Q6_V_lo_W(a));
                b = Q6_Wh_vshuffoe_VhVh(Q6_V_hi_W(b), Q6_V_lo_W(b));
#define KVAL(x, n) Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(sc[n], x), mn[n]))
                o0[2 * i] = KVAL(Q6_V_lo_W(a), 0); o0[2 * i + 1] = KVAL(Q6_V_hi_W(a), 0);
                o1[2 * i] = KVAL(Q6_V_lo_W(b), 1); o1[2 * i + 1] = KVAL(Q6_V_hi_W(b), 1);
#undef KVAL
            }
        }
    }
}

static void mm_unpack32_q6k(const uint8_t *raw, uint32_t R, int nsb, HVX_Vector *dst, HVX_Vector *g,
                            HVX_Vector row, HVX_Vector row2, HVX_Vector vb) {
    const uint32_t M = 32 * R;
    const HVX_Vector m0f = Q6_Vb_vsplat_R(0x0f), m30 = Q6_Vb_vsplat_R(0x30), mff = VSPL(0xff, 0xff), v32 = Q6_Vh_vsplat_R(32);
    for (int sb = 0; sb < nsb; sb++, raw += 210, dst += 128) {
        GATH(&g[0], raw + 208, M, row);
        for (int i = 0; i < 4; i++) GATH(&g[1 + i], raw + 192 + 4 * i, M, row2);
        HVX_Vector dq = Q6_Vqf16_vmpy_VhfVhf(g[0], vb);
        for (int half = 0; half < 2; half++) {
            for (int i = 0; i < 16; i++) GATH(&g[8 + i], raw + 64 * half + 4 * i, M, row2);
            for (int i = 0; i < 8; i++) GATH(&g[24 + i], raw + 128 + 32 * half + 4 * i, M, row2);
            for (int grp = 0; grp < 4; grp++) {
                const int ib = 4 * half + grp;
                HVX_Vector sv = (ib & 1) ? DUP_O(g[1 + (ib >> 1)]) : DUP_E(g[1 + (ib >> 1)]);
                HVX_Vector s0 = Q6_Vh_vasr_VhR(Q6_Vh_vasl_VhR(sv, 8), 8), s1 = Q6_Vh_vasr_VhR(sv, 8);
                HVX_Vector sc0 = Q6_Vqf16_vmpy_Vqf16Vhf(dq, Q6_Vhf_equals_Vh(s0));
                HVX_Vector sc1 = Q6_Vqf16_vmpy_Vqf16Vhf(dq, Q6_Vhf_equals_Vh(s1));
                HVX_Vector *o0 = dst + 16 * ib;
                for (int i = 0; i < 8; i++) {
                    HVX_Vector sc = i < 4 ? sc0 : sc1;
                    HVX_Vector qlv = g[8 + 8 * (grp & 1) + i], qhv = g[24 + i];
                    if (grp >= 2) qlv = Q6_Vuw_vlsr_VuwR(qlv, 4);
                    HVX_Vector hi2 = grp == 0 ? Q6_Vw_vasl_VwR(qhv, 4) : grp == 1 ? Q6_Vw_vasl_VwR(qhv, 2) :
                                     grp == 2 ? qhv : Q6_Vuw_vlsr_VuwR(qhv, 2);
                    HVX_Vector q6 = VOR(VAND(qlv, m0f), VAND(hi2, m30));
                    HVX_Vector e = Q6_Vh_vsub_VhVh(VAND(q6, mff), v32);
                    HVX_Vector o = Q6_Vh_vsub_VhVh(Q6_Vuh_vlsr_VuhR(q6, 8), v32);
                    HVX_VectorPair a = Q6_Wh_vshuffoe_VhVh(MULQ(sc, Q6_Vhf_equals_Vh(o)), MULQ(sc, Q6_Vhf_equals_Vh(e)));
                    o0[2 * i] = Q6_V_lo_W(a); o0[2 * i + 1] = Q6_V_hi_W(a);
                }
            }
        }
    }
}

static void mm_unpack32_q8(const uint8_t *raw, uint32_t R, int ntile, HVX_Vector *dst, HVX_Vector *g,
                           HVX_Vector row, HVX_Vector row2, HVX_Vector vb) {
    const uint32_t M = 32 * R;
    for (int t0 = 0; t0 < ntile; t0 += 4) {
        for (int t = 0; t < 4; t++) {
            const uint8_t *p = raw + 34 * (t0 + t);
            GATH(&g[9 * t], p, M, row);
            for (int i = 0; i < 8; i++) GATH(&g[9 * t + 1 + i], p + 2 + 4 * i, M, row2);
        }
        for (int t = 0; t < 4; t++, dst += 16) {
            HVX_Vector dq = Q6_Vqf16_vmpy_VhfVhf(g[9 * t], vb);
            for (int i = 0; i < 8; i++) {
                HVX_Vector q = g[9 * t + 1 + i];
                HVX_Vector e = Q6_Vhf_equals_Vh(Q6_Vh_vasr_VhR(Q6_Vh_vasl_VhR(q, 8), 8)), o = Q6_Vhf_equals_Vh(Q6_Vh_vasr_VhR(q, 8));
                HVX_VectorPair a = Q6_Wh_vshuffoe_VhVh(MULQ(dq, o), MULQ(dq, e));
                dst[2 * i] = Q6_V_lo_W(a); dst[2 * i + 1] = Q6_V_hi_W(a);
            }
        }
    }
}

/* Unpack 32 rows x (nsb * 256) columns. raw: VTCM, R bytes per row. dst: nsb * 8
 * tiles. boost: FP16 bits of the factor the caller takes out again after HMX. */
static void mm_unpack32(int type, const uint8_t *raw, uint32_t R, int nsb, HVX_Vector *dst, HVX_Vector *g, uint16_t boost) {
    uint16_t ro[64] __attribute__((aligned(128)));
    for (int r = 0; r < 32; r++) ro[2 * r] = ro[2 * r + 1] = (uint16_t)(r * R);
    const HVX_Vector row = *(HVX_Vector *)ro;
    const HVX_Vector row2 = VADDH(row, VSPL(2, 0));
    const HVX_Vector sh02 = VSPL(2, 0), m33 = VSPL(0x3333, 0x3333), m44 = VSPL(0x4444, 0x4444);
    const HVX_Vector vb = Q6_Vh_vsplat_R(boost), one = Q6_Vh_vsplat_R(1);
    const uint32_t M = 32 * R;
    const uint32_t blk = mm_block(type);
    const HVX_Vector tab = type == MM_IQ1_S || type == MM_IQ1_M ? *(const HVX_Vector *)mm_val_iq1 : *(const HVX_Vector *)mm_val_iq2;
    HVX_Vector *gl = g + 32;
    HVX_Vector H[8], DQ;
    if (type == MM_Q4_0) { mm_unpack32_q4_0(raw, R, nsb * 8, dst, g, row, row2, vb); return; }
    if (type == MM_Q4_K || type == MM_Q5_K) { mm_unpack32_k(type, raw, R, nsb, dst, g, row, row2, vb); return; }
    if (type == MM_Q6_K) { mm_unpack32_q6k(raw, R, nsb, dst, g, row, row2, vb); return; }
    if (type == MM_Q8_0) { mm_unpack32_q8(raw, R, nsb * 8, dst, g, row, row2, vb); return; }

    for (int sb = 0; sb < nsb; sb++, raw += blk, dst += 128) {
        if (type == MM_IQ1_S) {
            GATH(&g[0], raw, M, row);
            for (int t = 0; t < 8; t++) GATH(&g[1 + t], raw + 2 + 4 * t, M, row2);
            for (int t = 0; t < 4; t++) GATH(&g[9 + t], raw + 34 + 4 * t, M, row2);
            const HVX_Vector sA = VSPL(2, 8), sB = VSPL(-1, 5), m7 = VSPL(0x700, 0x700), mb = VSPL(0xff, 0xff);
            for (int t = 0; t < 8; t++) {
                HVX_Vector q = g[1 + t], h = (t & 1) ? DUP_O(g[9 + t / 2]) : DUP_E(g[9 + t / 2]);
                H[t] = h;
                HVX_Vector ia = VOR(VAND(q, mb), VAND(Q6_Vh_vasl_VhVh(h, sA), m7));
                HVX_Vector ib = VOR(Q6_Vuh_vlsr_VuhR(q, 8), VAND(Q6_Vh_vasl_VhVh(h, sB), m7));
                GATH(&gl[2 * t], g_mm_lut->iq1, sizeof g_mm_lut->iq1, VADDH(ia, ia));
                GATH(&gl[2 * t + 1], g_mm_lut->iq1, sizeof g_mm_lut->iq1, VADDH(ib, ib));
            }
            DQ = Q6_Vqf16_vmpy_VhfVhf(g[0], vb);
            for (int t = 0; t < 8; t++) {
                HVX_Vector h = H[t];
                HVX_Vector k = VOR(VAND(Q6_Vuh_vlsr_VuhR(h, 11), VSPL(14, 14)), one);
                HVX_Vector sc = Q6_Vqf16_vmpy_Vqf16Vhf(DQ, Q6_Vhf_equals_Vh(k));
                HVX_Vector dl = VAND(Q6_Vh_vasr_VhR(h, 15), m44);
                HVX_Vector a = gl[2 * t], b = gl[2 * t + 1];
                mm_put8(dst + 16 * t, VOR(VAND(Q6_Vh_vlsr_VhVh(DUP_E(a), sh02), m33), dl), tab, sc);
                mm_put8(dst + 16 * t + 4, VOR(VAND(Q6_Vh_vlsr_VhVh(DUP_E(b), sh02), m33), dl), tab, sc);
                mm_put8(dst + 16 * t + 8, VOR(VAND(Q6_Vh_vlsr_VhVh(DUP_O(a), sh02), m33), dl), tab, sc);
                mm_put8(dst + 16 * t + 12, VOR(VAND(Q6_Vh_vlsr_VhVh(DUP_O(b), sh02), m33), dl), tab, sc);
            }
        } else if (type == MM_IQ1_M) {
            for (int t = 0; t < 8; t++) GATH(&g[t], raw + 4 * t, M, row2);
            for (int t = 0; t < 4; t++) GATH(&g[8 + t], raw + 32 + 4 * t, M, row2);
            GATH(&g[12], raw + 48, M, row2);
            GATH(&g[13], raw + 52, M, row2);
            const HVX_Vector sA = VSPL(0, 8), sB = VSPL(-4, 4), m7 = VSPL(0x700, 0x700), mb = VSPL(0xff, 0xff);
            for (int t = 0; t < 8; t++) {
                HVX_Vector q = g[t], h = (t & 1) ? DUP_O(g[8 + t / 2]) : DUP_E(g[8 + t / 2]);
                H[t] = h;
                HVX_Vector ia = VOR(VAND(q, mb), VAND(Q6_Vh_vasl_VhVh(h, sA), m7));
                HVX_Vector ib = VOR(Q6_Vuh_vlsr_VuhR(q, 8), VAND(Q6_Vh_vasl_VhVh(h, sB), m7));
                GATH(&gl[2 * t], g_mm_lut->iq1, sizeof g_mm_lut->iq1, VADDH(ia, ia));
                GATH(&gl[2 * t + 1], g_mm_lut->iq1, sizeof g_mm_lut->iq1, VADDH(ib, ib));
            }
            HVX_Vector sc4[4] = { DUP_E(g[12]), DUP_O(g[12]), DUP_E(g[13]), DUP_O(g[13]) };
            HVX_Vector d = VOR(VOR(Q6_Vuh_vlsr_VuhR(sc4[0], 12), VAND(Q6_Vuh_vlsr_VuhR(sc4[1], 8), VSPL(0xf0, 0xf0))),
                               VOR(VAND(Q6_Vuh_vlsr_VuhR(sc4[2], 4), VSPL(0xf00, 0xf00)), VAND(sc4[3], VSPL(0xf000, 0xf000))));
            DQ = Q6_Vqf16_vmpy_VhfVhf(d, vb);
            for (int t = 0; t < 8; t++) {
                HVX_Vector h = H[t], s = sc4[t / 2];
                if (t & 1) s = Q6_Vuh_vlsr_VuhR(s, 6);
                HVX_Vector k0 = VOR(VAND(VADDH(s, s), VSPL(14, 14)), one), k1 = VOR(VAND(Q6_Vuh_vlsr_VuhR(s, 2), VSPL(14, 14)), one);
                HVX_Vector c0 = Q6_Vqf16_vmpy_Vqf16Vhf(DQ, Q6_Vhf_equals_Vh(k0)), c1 = Q6_Vqf16_vmpy_Vqf16Vhf(DQ, Q6_Vhf_equals_Vh(k1));
                HVX_Vector a = gl[2 * t], b = gl[2 * t + 1];
#define DL(l) VAND(Q6_Vh_vasr_VhR((l) == 3 ? h : Q6_Vh_vasl_VhR(h, 12 - 4 * (l)), 15), m44)
                mm_put8(dst + 16 * t, VOR(VAND(Q6_Vh_vlsr_VhVh(DUP_E(a), sh02), m33), DL(0)), tab, c0);
                mm_put8(dst + 16 * t + 4, VOR(VAND(Q6_Vh_vlsr_VhVh(DUP_E(b), sh02), m33), DL(1)), tab, c0);
                mm_put8(dst + 16 * t + 8, VOR(VAND(Q6_Vh_vlsr_VhVh(DUP_O(a), sh02), m33), DL(2)), tab, c1);
                mm_put8(dst + 16 * t + 12, VOR(VAND(Q6_Vh_vlsr_VhVh(DUP_O(b), sh02), m33), DL(3)), tab, c1);
#undef DL
            }
        } else if (type == MM_IQ2_S) {
            GATH(&g[0], raw, M, row);
            for (int t = 0; t < 8; t++) GATH(&g[1 + t], raw + 2 + 4 * t, M, row2);
            for (int t = 0; t < 8; t++) GATH(&g[9 + t], raw + 34 + 4 * t, M, row2);
            GATH(&g[17], raw + 66, M, row2); GATH(&g[18], raw + 70, M, row2);
            GATH(&g[19], raw + 74, M, row2); GATH(&g[20], raw + 78, M, row2);
            const HVX_Vector shA = VSPL(5, 9), shB = VSPL(3, 7), m600 = VSPL(0x600, 0x600), m1fe = VSPL(0x1fe, 0x1fe);
            for (int t = 0; t < 8; t++) {
                HVX_Vector p = g[1 + t], sv = g[9 + t];
                HVX_Vector h = (t & 2) ? DUP_O(g[17 + t / 4]) : DUP_E(g[17 + t / 4]);
                if (t & 1) h = Q6_Vuh_vlsr_VuhR(h, 8);
                HVX_Vector ia = VOR(VAND(VADDH(p, p), m1fe), VAND(Q6_Vh_vasl_VhVh(h, shA), m600));
                HVX_Vector ib = VOR(VAND(Q6_Vuh_vlsr_VuhR(p, 7), m1fe), VAND(Q6_Vh_vasl_VhVh(h, shB), m600));
                HVX_Vector ua = VAND(VADDH(sv, sv), m1fe), ub = VAND(Q6_Vuh_vlsr_VuhR(sv, 7), m1fe);
                GATH(&gl[4 * t], g_mm_lut->iq2s, sizeof g_mm_lut->iq2s, ia);
                GATH(&gl[4 * t + 1], g_mm_lut->iq2s, sizeof g_mm_lut->iq2s, ib);
                GATH(&gl[4 * t + 2], g_mm_lut->sgn8, sizeof g_mm_lut->sgn8, ua);
                GATH(&gl[4 * t + 3], g_mm_lut->sgn8, sizeof g_mm_lut->sgn8, ub);
            }
            DQ = Q6_Vqf16_vmpy_VhfVhf(g[0], vb);
            const HVX_Vector sh20 = VSPL(0, 2);
            for (int t = 0; t < 8; t++) {
                HVX_Vector s = (t & 2) ? DUP_O(g[19 + t / 4]) : DUP_E(g[19 + t / 4]);
                if (t & 1) s = Q6_Vuh_vlsr_VuhR(s, 8);
                HVX_Vector k0 = VOR(VAND(VADDH(s, s), VSPL(30, 30)), one), k1 = VOR(VAND(Q6_Vuh_vlsr_VuhR(s, 3), VSPL(30, 30)), one);
                HVX_Vector c0 = Q6_Vqf16_vmpy_Vqf16Vhf(DQ, Q6_Vhf_equals_Vh(k0)), c1 = Q6_Vqf16_vmpy_Vqf16Vhf(DQ, Q6_Vhf_equals_Vh(k1));
                HVX_Vector a = gl[4 * t], b = gl[4 * t + 1], u = gl[4 * t + 2], v = gl[4 * t + 3];
#define CODE2(p, sg) VOR(VAND(Q6_Vh_vlsr_VhVh(p, sh02), m33), VAND(Q6_Vh_vasl_VhVh(sg, sh20), m44))
                mm_put8(dst + 16 * t, CODE2(DUP_E(a), DUP_E(u)), tab, c0);
                mm_put8(dst + 16 * t + 4, CODE2(DUP_E(b), DUP_E(v)), tab, c0);
                mm_put8(dst + 16 * t + 8, CODE2(DUP_O(a), DUP_O(u)), tab, c1);
                mm_put8(dst + 16 * t + 12, CODE2(DUP_O(b), DUP_O(v)), tab, c1);
#undef CODE2
            }
        } else if (type == MM_IQ3_XXS) {
            const HVX_Vector tab3x = *(const HVX_Vector *)mm_val_iq3xxs;
            const HVX_Vector sh08 = VSPL(8, 0), mff = VSPL(0xff, 0xff), m7f = VSPL(0x7f, 0x7f);
            GATH(&g[0], raw, M, row);
            for (int t = 0; t < 8; t++) {
                GATH(&g[1 + 2 * t], raw + 2 + 8 * t, M, row2);
                GATH(&g[2 + 2 * t], raw + 6 + 8 * t, M, row2);
                GATH(&g[17 + t], raw + 66 + 4 * t, M, row2);
            }
            for (int t = 0; t < 8; t++) {
                HVX_Vector p0 = g[1 + 2 * t], p1 = g[2 + 2 * t], aux = g[17 + t];
                HVX_Vector idx[4] = { DUP_E(p0), DUP_O(p0), DUP_E(p1), DUP_O(p1) };
                HVX_Vector sgn[4] = {
                    VAND(DUP_E(aux), m7f),
                    VAND(Q6_Vuh_vlsr_VuhR(DUP_E(aux), 7), m7f),
                    VAND(DUP_E(Q6_Vuw_vlsr_VuwR(aux, 14)), m7f),
                    VAND(Q6_Vuh_vlsr_VuhR(DUP_O(aux), 5), m7f)
                };
                for (int l = 0; l < 4; l++) {
                    HVX_Vector qi = VAND(Q6_Vh_vlsr_VhVh(idx[l], sh08), mff);
                    GATH(&gl[8 * t + l], g_mm_lut->iq3xxs, sizeof g_mm_lut->iq3xxs, VADDH(qi, qi));
                    GATH(&gl[8 * t + 4 + l], g_mm_lut->sgn3_7, sizeof g_mm_lut->sgn3_7, VADDH(Q6_Vh_vasl_VhR(sgn[l], 2), sh02));
                }
            }
            DQ = Q6_Vqf16_vmpy_VhfVhf(g[0], vb);
            for (int t = 0; t < 8; t++) {
                HVX_Vector k0 = VOR(VAND(Q6_Vuh_vlsr_VuhR(DUP_O(g[17 + t]), 11), VSPL(30, 30)), one);
                HVX_Vector c0 = Q6_Vqf16_vmpy_Vqf16Vhf(DQ, Q6_Vhf_equals_Vh(k0));
                for (int l = 0; l < 4; l++) mm_put8_iq3(dst + 16 * t + 4 * l, VOR(gl[8 * t + l], gl[8 * t + 4 + l]), tab3x, c0);
            }
        } else if (type == MM_IQ3_S) {
            const HVX_Vector tab3s = *(const HVX_Vector *)mm_val_iq3s;
            const HVX_Vector sh08 = VSPL(8, 0), sh89 = VSPL(8, 9), mff = VSPL(0xff, 0xff), m200 = VSPL(0x200, 0x200);
            GATH(&g[0], raw, M, row);
            for (int t = 0; t < 8; t++) {
                GATH(&g[1 + 2 * t], raw + 2 + 8 * t, M, row2);
                GATH(&g[2 + 2 * t], raw + 6 + 8 * t, M, row2);
            }
            GATH(&g[17], raw + 66, M, row2); GATH(&g[18], raw + 70, M, row2);
            for (int t = 0; t < 8; t++) GATH(&g[19 + t], raw + 74 + 4 * t, M, row2);
            GATH(&g[27], raw + 106, M, row2);
            for (int t = 0; t < 8; t++) {
                HVX_Vector p0 = g[1 + 2 * t], p1 = g[2 + 2 * t], sgv = g[19 + t];
                HVX_Vector h = (t & 2) ? DUP_O(g[17 + t / 4]) : DUP_E(g[17 + t / 4]);
                if (t & 1) h = Q6_Vuh_vlsr_VuhR(h, 8);
                HVX_Vector idx[4] = { DUP_E(p0), DUP_O(p0), DUP_E(p1), DUP_O(p1) };
                HVX_Vector sgn[4] = {
                    VAND(DUP_E(sgv), mff), Q6_Vuh_vlsr_VuhR(DUP_E(sgv), 8),
                    VAND(DUP_O(sgv), mff), Q6_Vuh_vlsr_VuhR(DUP_O(sgv), 8)
                };
                for (int l = 0; l < 4; l++) {
                    HVX_Vector qi = VAND(Q6_Vh_vlsr_VhVh(idx[l], sh08), mff);
                    HVX_Vector hl = l ? Q6_Vuh_vlsr_VuhR(h, 2 * l) : h;
                    HVX_Vector qo = VOR(VADDH(qi, qi), VAND(Q6_Vh_vasl_VhVh(hl, sh89), m200));
                    GATH(&gl[8 * t + l], g_mm_lut->iq3s, sizeof g_mm_lut->iq3s, qo);
                    GATH(&gl[8 * t + 4 + l], g_mm_lut->sgn3_8, sizeof g_mm_lut->sgn3_8, VADDH(Q6_Vh_vasl_VhR(sgn[l], 2), sh02));
                }
            }
            DQ = Q6_Vqf16_vmpy_VhfVhf(g[0], vb);
            for (int t = 0; t < 8; t++) {
                HVX_Vector sv = (t >= 4) ? DUP_O(g[27]) : DUP_E(g[27]);
                if (t & 3) sv = Q6_Vuh_vlsr_VuhR(sv, 4 * (t & 3));
                HVX_Vector k0 = VOR(VAND(VADDH(sv, sv), VSPL(30, 30)), one);
                HVX_Vector c0 = Q6_Vqf16_vmpy_Vqf16Vhf(DQ, Q6_Vhf_equals_Vh(k0));
                for (int l = 0; l < 4; l++) mm_put8_iq3(dst + 16 * t + 4 * l, VOR(gl[8 * t + l], gl[8 * t + 4 + l]), tab3s, c0);
            }
        } else {   /* IQ2_XXS, IQ2_XS */
            const int xs = type == MM_IQ2_XS;
            const HVX_Vector row4 = VADDH(row, VSPL(4, 0));
            GATH(&g[0], raw, M, row);
            for (int t = 0; t < 8; t++) {
                GATH(&g[1 + 2 * t], raw + 2 + 8 * t, M, xs ? row4 : row2);
                GATH(&g[2 + 2 * t], raw + (xs ? 4 : 6) + 8 * t, M, xs ? row4 : row2);
            }
            if (xs) { GATH(&g[17], raw + 66, M, row2); GATH(&g[18], raw + 70, M, row2); }
            const HVX_Vector m7f2 = VSPL(0xfe, 0xfe), m1ff2 = VSPL(0x3fe, 0x3fe), m1fe = VSPL(0x1fe, 0x1fe);
            for (int t = 0; t < 8; t++) {
                HVX_Vector p = g[1 + 2 * t], q = g[2 + 2 * t], ia, ib, ua, ub;
                if (xs) {        /* p = q0|q2, q = q1|q3: 9 index bits, 7 sign bits */
                    ia = VAND(VADDH(p, p), m1ff2); ib = VAND(VADDH(q, q), m1ff2);
                    ua = VAND(Q6_Vuh_vlsr_VuhR(p, 8), m7f2); ub = VAND(Q6_Vuh_vlsr_VuhR(q, 8), m7f2);
                } else {         /* p = 4 index bytes, q = signs 4 x 7 bits, scale 4 bits */
                    const HVX_Vector wl = Q6_V_vsplat_R(0xfe), wh = Q6_V_vsplat_R(0xfe0000);
                    ia = VAND(VADDH(p, p), m1fe); ib = VAND(Q6_Vuh_vlsr_VuhR(p, 7), m1fe);
                    ua = VOR(VAND(Q6_Vw_vasl_VwR(q, 1), wl), VAND(Q6_Vw_vasl_VwR(q, 3), wh));
                    ub = VOR(VAND(Q6_Vuw_vlsr_VuwR(q, 6), wl), VAND(Q6_Vuw_vlsr_VuwR(q, 4), wh));
                    H[t] = q;
                }
                const uint16_t *lt = xs ? g_mm_lut->xs : g_mm_lut->xxs;
                uint32_t ln = xs ? sizeof g_mm_lut->xs : sizeof g_mm_lut->xxs;
                GATH(&gl[4 * t], lt, ln, ia);
                GATH(&gl[4 * t + 1], lt, ln, ib);
                GATH(&gl[4 * t + 2], g_mm_lut->sgn, sizeof g_mm_lut->sgn, ua);
                GATH(&gl[4 * t + 3], g_mm_lut->sgn, sizeof g_mm_lut->sgn, ub);
            }
            DQ = Q6_Vqf16_vmpy_VhfVhf(g[0], vb);
            const HVX_Vector sh20 = VSPL(0, 2);
            for (int t = 0; t < 8; t++) {
                HVX_Vector k0, k1, c0, c1;
                if (xs) {        /* one scale byte per tile, low nibble first 16 columns */
                    HVX_Vector s = g[17 + t / 4];
                    s = (t & 2) ? DUP_O(s) : DUP_E(s);
                    if (t & 1) s = Q6_Vuh_vlsr_VuhR(s, 8);
                    k0 = VOR(VAND(VADDH(s, s), VSPL(30, 30)), one); k1 = VOR(VAND(Q6_Vuh_vlsr_VuhR(s, 3), VSPL(30, 30)), one);
                    c0 = Q6_Vqf16_vmpy_Vqf16Vhf(DQ, Q6_Vhf_equals_Vh(k0)); c1 = Q6_Vqf16_vmpy_Vqf16Vhf(DQ, Q6_Vhf_equals_Vh(k1));
                } else {
                    k0 = VOR(VAND(Q6_Vuh_vlsr_VuhR(DUP_O(H[t]), 11), VSPL(30, 30)), one);
                    c0 = c1 = Q6_Vqf16_vmpy_Vqf16Vhf(DQ, Q6_Vhf_equals_Vh(k0));
                }
                HVX_Vector a = gl[4 * t], b = gl[4 * t + 1], u = gl[4 * t + 2], v = gl[4 * t + 3];
#define CODE(p, s) VOR(VAND(Q6_Vh_vlsr_VhVh(p, sh02), m33), VAND(Q6_Vh_vasl_VhVh(s, sh20), m44))
                mm_put8(dst + 16 * t, CODE(DUP_E(a), DUP_E(u)), tab, c0);
                mm_put8(dst + 16 * t + 4, CODE(DUP_E(b), DUP_E(v)), tab, c0);
                mm_put8(dst + 16 * t + 8, CODE(DUP_O(a), DUP_O(u)), tab, c1);
                mm_put8(dst + 16 * t + 12, CODE(DUP_O(b), DUP_O(v)), tab, c1);
#undef CODE
            }
        }
    }
}

/* ---- unpack probe (method 10): how fast can all experts of a layer be unpacked ---- */
typedef struct { uint32_t off, type, rows, cols; } mm_mat;
static struct { const uint8_t *base; const mm_mat *m; int n; int threads; atomic_uint next; int nunit; uint8_t *out; } g_mmp;
enum { MM_JOB_NONE, MM_JOB_PROBE, MM_JOB_PACKX, MM_JOB_PIPE, MM_JOB_MOE };
static int g_mm_job;

static void mm_probe(int tid) {
    if (tid >= g_mmp.threads) return;
    mm_thr *T = &g_mm_thr[tid];
    int cur = -1, buf = 0;
    uint32_t cr = 0;
    const mm_mat *cm = 0;
    /* units: 32 rows of 2048 columns or 128 rows of 512 columns */
    for (;;) {
        int u = (int)atomic_fetch_add_explicit(&g_mmp.next, 1, memory_order_relaxed);
        const mm_mat *m = 0; uint32_t row = 0;
        if (u < g_mmp.nunit) {
            int k = u; m = g_mmp.m;
            for (;; m++) { int n = (int)(m->rows * (m->cols / 256) / 256); if (k < n) break; k -= n; }
            uint32_t rp = 8192u * 8u / m->cols; row = (uint32_t)k * rp;
            uint32_t R = m->cols / 256 * mm_block((int)m->type);
            hmx_dma_fill_link(&g_mm_desc[tid][buf], 0, g_mmp.base + m->off + row * R, T->raw[buf], rp * R, 1u);
        }
        if (cur >= 0) (void)Q6_R_dmwait();
        if (m) Q6_dmstart_A(&g_mm_desc[tid][buf].d);
        if (cur >= 0) {
            const uint8_t *raw = T->raw[buf ^ 1];
            uint32_t R = cm->cols / 256 * mm_block((int)cm->type), rp = 65536u / cm->cols;
            HVX_Vector *w = (HVX_Vector *)(g_mm_w + tid * 131072);
            for (uint32_t r = 0; r < rp; r += 32)
                mm_unpack32((int)cm->type, raw + r * R, R, (int)cm->cols / 256, w + r * cm->cols / 64, T->g, 0x3c00);
            if (g_mmp.out) {   /* check mode: tiles back to the host in unit order */
                HVX_Vector *o = (HVX_Vector *)(g_mmp.out + (size_t)cur * 131072u);
                for (int i = 0; i < 1024; i++) o[i] = w[i];
            }
        }
        if (!m) break;
        cur = u; cm = m; cr = row; buf ^= 1;
    }
    (void)cr;
}

/* sigmoid(x) = e / (1 + e) with e = 2^k * 2^r; four at a time to fill the pipeline. Relative error under 1e-5
 * (hvx_fast_sigmoid_sf_fast4 takes the conversion for a rounding one, is up to 1.6e-3 off, and pushed the
 * quality check over its limit) */
#define SF(u) Q6_V_vsplat_R((int)(u))
#define FMUL Q6_Vsf_vmpy_VsfVsf
#define FADD Q6_Vsf_vadd_VsfVsf
#define FSUB Q6_Vsf_vsub_VsfVsf
static inline void mm_sigmoid4(HVX_Vector *x) {
    HVX_Vector k[4], r[4], e[4], d[4], y[4];
    const HVX_Vector lo = SF(0xc1a00000), hi = SF(0x41a00000), l2e = SF(0x3fb8aa3b), one = SF(0x3f800000), two = SF(0x40000000), mag = SF(0x7ef311c3);
    const HVX_Vector c1 = SF(0x3f317096), c2 = SF(0x3e7601bc), c3 = SF(0x3d64fe23), c4 = SF(0x3c1d0166);
#define L4 for (int i = 0; i < 4; i++)
    L4 x[i] = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x[i], lo), hi);
    L4 r[i] = FMUL(x[i], l2e);
    L4 k[i] = Q6_Vw_equals_Vsf(FADD(r[i], VOR(VAND(r[i], SF(0x80000000)), SF(0x3f000000))));     /* the conversion truncates */
    L4 r[i] = FSUB(r[i], Q6_Vsf_equals_Vw(k[i]));
    L4 e[i] = FADD(FMUL(r[i], c4), c3);
    L4 e[i] = FADD(FMUL(r[i], e[i]), c2);
    L4 e[i] = FADD(FMUL(r[i], e[i]), c1);
    L4 e[i] = FADD(FMUL(r[i], e[i]), one);
    L4 e[i] = Q6_Vw_vadd_VwVw(e[i], Q6_Vw_vasl_VwR(k[i], 23));
    L4 d[i] = FADD(e[i], one);
    L4 y[i] = Q6_Vw_vsub_VwVw(mag, d[i]);
    for (int n = 0; n < 3; n++) L4 y[i] = FMUL(y[i], FSUB(two, FMUL(d[i], y[i])));
    L4 x[i] = FMUL(e[i], y[i]);
#undef L4
}

/* ---- dense multiply: Y[T][M] = X[T][K] * W[M][K]^T ----
 * X: FP16 rows in shared memory. Y: FP16, column tile major [M / 32][T, made even][32], so each
 * finished tile column is one run of vectors, 128-byte aligned. T <= 256, T * K <= 1M.
 * Threads 1.. unpack 32-row strips and write results, thread 0 drives HMX. */
static void mm_dma2d(hvx_dma_desc0_t *d, const void *src, uint32_t sstride, void *dst, uint32_t dstride, uint32_t w, uint32_t h) {
    hexagon_udma_descriptor_type1_t *p = (hexagon_udma_descriptor_type1_t *)d;
    uint32_t *z = (uint32_t *)d; for (int i = 0; i < 8; i++) z[i] = 0;
    p->desctype = HEXAGON_UDMA_DESC_DESCTYPE_TYPE1; p->srcbypass = 1; p->src = (void *)src; p->dst = dst;
    p->roiwidth = w; p->roiheight = h; p->srcstride = sstride; p->dststride = dstride;
    __asm__ volatile("dccleana(%0)" :: "r"(d) : "memory");
}


/* X rows -> activation tiles [token block of 32][K / 32][16 vectors], vector = token pair x 32 columns */
static void mm_packx(int tid) {
    if (tid >= g_mm_nthreads) return;
    mm_thr *T = &g_mm_thr[tid];
    const uint32_t rb = (uint32_t)J.K * 2;
    int n = 32; while (n > 2 && (uint32_t)n * rb > 2 * MM_RAW) n >>= 1;
    const int tpad = J.nbt * 32;
    for (;;) {
        int t0 = (int)atomic_fetch_add_explicit(&J.xnext, (unsigned)n, memory_order_relaxed);
        if (t0 >= tpad) break;
        int have = J.T - t0; if (have > n) have = n;
        if (have > 0) { hmx_dma_fill_link(&g_mm_desc[tid][0], 0, J.x + (size_t)t0 * rb, T->raw[0], (uint32_t)have * rb, 1u); Q6_dmstart_A(&g_mm_desc[tid][0].d); (void)Q6_R_dmwait(); }
        for (int t = 0; t < n; t += 2) {
            const HVX_Vector *a = (const HVX_Vector *)(T->raw[0] + (size_t)t * rb), *b = (const HVX_Vector *)(T->raw[0] + (size_t)(t + 1) * rb);
            HVX_Vector *o = (HVX_Vector *)(g_mm_x + (size_t)((t0 + t) / 32) * J.xslot) + ((t0 + t) & 31) / 2;
            for (int k = 0; k < J.K / 64; k++, o += 32) {
                HVX_VectorPair p = Q6_W_vshuff_VVR(t + 1 < have ? b[k] : Q6_V_vzero(), t < have ? a[k] : Q6_V_vzero(), -2);
                o[0] = Q6_V_lo_W(p); o[16] = Q6_V_hi_W(p);
            }
        }
    }
}

static void mm_mult(int c) {
    const uint8_t *w = g_mm_w + (uint32_t)(c % J.S) * J.slot;
    uint8_t *y = g_mm_y + (uint32_t)(c % J.S) * MM_YSLOT;
    for (int bt = 0; bt < J.nbt; bt++) {
        const uint8_t *x = J.xt + (size_t)bt * J.xslot;
        __asm__ volatile("mxclracc.hf\n" ::: "memory");
        for (int k = 0; k < J.K / 32; ) {
            int rem = J.K / 32 - k;
            int n = rem >= 32 ? 32 : rem >= 16 ? 16 : 8;
            uint32_t r = (uint32_t)n * 2048u - 1u;
            __asm__ volatile("{ activation.hf = mxmem(%0,%2):deep\n  weight.hf = mxmem(%1,%2) }\n"
                             :: "r"(x + k * 2048), "r"(w + k * 2048), "r"(r) : "memory");
            k += n;
        }
        __asm__ volatile("mxmem(%0,%1):after.hf = acc\n" :: "r"(y + bt * 2048), "r"(0) : "memory");
    }
}

/* one tile column -> [T, made even][32] in shared memory */
static void mm_out(uint8_t *out, const HVX_Vector *y) {
    /* Stores and a clean, not DMA: DMA out of this slot returned the slot's previous
     * contents for transfers that are not whole 2 KB tiles, whatever the barriers,
     * bypass and order bits (cause unknown). Costs 1-4% on the large matrices. */
    for (int i = 0; i < (J.T + 1) / 2; i++) ((HVX_Vector *)out)[i] = Q6_Vh_vdeal_Vh(y[i]);
    MM_SYNC();
    for (uint32_t i = 0; i < J.ys; i += 64) __asm__ volatile("dccleaninva(%0)" :: "r"(out + i) : "memory");
}
static void hc_out(int c);        /* npu_hc.h */
/* source strip of result column c; the gates of the 4 streams are computed next to each other */
static inline int mm_src(int c) { return J.mode == 2 ? (c & 3) * 64 + c / 4 : c; }

static void mm_pipe(int tid) {
    if (tid >= g_mm_nthreads) return;
    if (tid == 0) {
        for (int c = 0; c < J.ncol; c++) {
            /* freed first: until then ready still belongs to the slot's previous column */
            while (atomic_load_explicit(&J.freed[c % J.S], memory_order_acquire) != (unsigned)(c / J.S) ||
                   atomic_load_explicit(&J.ready[c % J.S], memory_order_acquire) != (unsigned)J.nk) __asm__ volatile("pause(#8)" ::: "memory");
            mm_mult(c);
            /* the store is queued in the coprocessor: read the last tile back before announcing it */
            hvx_scatter_sync(g_mm_y + (uint32_t)(c % J.S) * MM_YSLOT + (uint32_t)(J.nbt - 1) * 2048u + 1920u);
            MM_SYNC();
            atomic_store_explicit(&J.hmx, (unsigned)(c + 1), memory_order_release);
        }
        return;
    }
    mm_thr *T = &g_mm_thr[tid];
    int cur = -1, next = -1, cb = 0, nb = 0;
    const unsigned nu = (unsigned)(J.ncol * J.nk);
    for (;;) {
        unsigned c = atomic_load_explicit(&J.cons, memory_order_relaxed);
        if (c + (unsigned)J.grp <= atomic_load_explicit(&J.hmx, memory_order_acquire)) {
            if (!atomic_compare_exchange_strong(&J.cons, &c, c + (unsigned)J.grp)) continue;
            if (J.mode) hc_out((int)c);
            else mm_out(J.y + (size_t)c * J.ys, (const HVX_Vector *)(g_mm_y + (c % (unsigned)J.S) * MM_YSLOT));
            MM_SYNC();
            for (int i = 0; i < J.grp; i++) {
                int s = ((int)c + i) % J.S;
                atomic_store_explicit(&J.ready[s], 0, memory_order_relaxed);
                atomic_fetch_add_explicit(&J.freed[s], 1, memory_order_release);
            }
            continue;
        }
        if (next < 0) {
            unsigned u = atomic_load_explicit(&J.unp, memory_order_relaxed);
            if (u < nu) {
                int col = (int)u / J.nk, k = (int)u % J.nk;
                if (atomic_load_explicit(&J.freed[col % J.S], memory_order_acquire) == (unsigned)(col / J.S)) {
                    if (!atomic_compare_exchange_strong(&J.unp, &u, u + 1)) continue;
                    int rows = J.M - col * 32; if (rows > 32) rows = 32;
                    uint8_t *raw = T->raw[nb];
                    if (rows < 32) for (HVX_Vector *z = (HVX_Vector *)raw, *e = (HVX_Vector *)(raw + 32 * J.rc + 127); z < e; z++) *z = Q6_V_vzero();
                    const uint8_t *src = J.w + (size_t)mm_src(col) * 32 * J.rb + (size_t)k * J.rc;
                    if (J.nk == 1) hmx_dma_fill_link(&g_mm_desc[tid][nb], 0, src, raw, (uint32_t)rows * J.rb, 1u);
                    else mm_dma2d(&g_mm_desc[tid][nb], src, J.rb, raw, J.rc, J.rc, (uint32_t)rows);
                    Q6_dmstart_A(&g_mm_desc[tid][nb].d);
                    next = (int)u;
                }
            } else if (cur < 0 && atomic_load_explicit(&J.cons, memory_order_relaxed) >= (unsigned)J.ncol) break;
        }
        if (cur >= 0) {
            int col = cur / J.nk, k = cur % J.nk;
            mm_unpack32(J.type, T->raw[cb], J.rc, J.ck / 256, (HVX_Vector *)(g_mm_w + (uint32_t)(col % J.S) * J.slot + (uint32_t)k * (uint32_t)J.ck * 64u), T->g, 0x4c00);
            MM_SYNC();
            atomic_fetch_add_explicit(&J.ready[col % J.S], 1, memory_order_release);
            cur = -1;
            continue;
        }
        if (next >= 0) { (void)Q6_R_dmwait(); cur = next; cb = nb; nb ^= 1; next = -1; continue; }
        __asm__ volatile("pause(#8)" ::: "memory");
    }
}

static void me_work(int tid);     /* npu_moe.h */
static void mm_job(int tid) {
    switch (g_mm_job) {
        case MM_JOB_PROBE: mm_probe(tid); break;
        case MM_JOB_PACKX: mm_packx(tid); break;
        case MM_JOB_PIPE: mm_pipe(tid); break;
        case MM_JOB_MOE: me_work(tid); break;
        default: break;
    }
}
static void mm_dispatch(int job) { g_mm_job = job; dispatch_hvx(JOB_DMA_PROBE); g_mm_job = MM_JOB_NONE; }

/* mm_setup() done, HMX locked. packx = 0: X tiles of the previous call are still valid */
static int mm_run(const uint8_t *w, int type, int K, int M, int T, const uint8_t *x, uint8_t *y, int packx) {
    uint32_t b = mm_block(type);
    if (!b || K < 256 || (K & 255) || M < 1 || T < 1 || T > MM_TMAX || ((T + 31) & ~31) * K > (1 << 20)) return -10;
    if ((uintptr_t)y & 127) return -13;
    J.w = w; J.x = x; J.y = y; J.type = type; J.K = K; J.M = M; J.T = T; J.nbt = (T + 31) / 32; J.ncol = (M + 31) / 32;
    int ck = type == MM_Q8_0 ? 1024 : 2048;
    while (ck > K || (K % ck)) ck -= 256;
    if (ck < 256) return -11;
    J.ck = ck;
    J.nk = K / J.ck; J.rb = (uint32_t)(K / 256) * b; J.rc = (uint32_t)(J.ck / 256) * b;
    J.ys = (uint32_t)((T + 1) & ~1) * 64u;
    J.slot = ((uint32_t)K * 64u + 65535u) & ~65535u;
    J.xslot = (J.mode == 2) ? (uint32_t)K * 64u : J.slot;
    if ((uint32_t)J.nbt * J.xslot > MM_XAREA) return -10;
    J.S = (int)(g_mm_wsz / J.slot); if (J.S > MM_SMAX) J.S = MM_SMAX;
    if (J.S < 2) return -12;
    atomic_store(&J.unp, 0); atomic_store(&J.hmx, 0); atomic_store(&J.cons, 0); atomic_store(&J.xnext, 0);
    for (int i = 0; i < MM_SMAX; i++) { atomic_store(&J.ready[i], 0); atomic_store(&J.freed[i], 0); }
    if (packx) mm_dispatch(MM_JOB_PACKX);
    __asm__ volatile("bias = mxmem2(%0)" :: "r"(g_mm_bias) : "memory");
    mm_dispatch(MM_JOB_PIPE);
    return 0;
}

/* mailbox job kind 1: mb[4..] = type, K, M, T, X offset, Y offset, 1, weight address */
static int mm_serve(uint8_t *ar, uint32_t asz, const volatile uint32_t *mb, uint32_t *us) {
    const uint32_t K = mb[5], M = mb[6], T = mb[7], xo = mb[8], yo = mb[9], w = mb[11];
    if (K > 8192 || M > 12288 || !T || T > MM_TMAX || !w) return 0;
    if (xo + T * K * 2 > asz || yo + ((M + 31) / 32) * ((T + 1) & ~1u) * 64 > asz) return 0;
    uint64_t t0 = qurt_sysclock_get_hw_ticks();
    if (mm_setup() || compute_resource_hmx_lock(g_vtcm_rctx)) return 0;
    int rc = mm_run((const uint8_t *)(uintptr_t)w, (int)mb[4], (int)K, (int)M, (int)T, ar + xo, ar + yo, 1);
    compute_resource_hmx_unlock(g_vtcm_rctx);
    *us = (uint32_t)(((qurt_sysclock_get_hw_ticks() - t0) * 1000u) / 19200u);
    return rc == 0;
}

/* method 11, tests: in0 u32 {type, K, M, T, repeat}, in1 weights, in2 X, out0 u32[4], out1 Y */
static int mm_test_cmd(remote_arg *pra) {
    const uint32_t *in = (const uint32_t *)pra[0].buf.pv;
    uint32_t *o = (uint32_t *)pra[3].buf.pv;
    int hl = qurt_hvx_lock ? qurt_hvx_lock(2) : -1;
    if (in[0] == 255) {      /* sigmoid of in[1] floats, a multiple of 128 */
        const HVX_Vector *x = (const HVX_Vector *)pra[2].buf.pv; HVX_Vector *y = (HVX_Vector *)pra[4].buf.pv, v[4];
        for (uint32_t i = 0; i < in[1] / 32; i += 4) { for (int k = 0; k < 4; k++) v[k] = x[i + k]; mm_sigmoid4(v); for (int k = 0; k < 4; k++) y[i + k] = v[k]; }
        o[0] = 0;
        if (qurt_hvx_unlock && hl >= 0) qurt_hvx_unlock();
        return 0;
    }
    int rc = mm_setup();
    if (!rc && compute_resource_hmx_lock(g_vtcm_rctx)) rc = -6;
    else if (!rc) {
        uint64_t t0 = qurt_sysclock_get_hw_ticks();
        for (uint32_t r = 0; r < in[4] && !rc; r++)
            rc = mm_run((const uint8_t *)pra[1].buf.pv, (int)in[0], (int)in[1], (int)in[2], (int)in[3], (const uint8_t *)pra[2].buf.pv, (uint8_t *)pra[4].buf.pv, 1);
        o[1] = (uint32_t)(((qurt_sysclock_get_hw_ticks() - t0) * 1000u) / 19200u);
        compute_resource_hmx_unlock(g_vtcm_rctx);
    }
    o[0] = (uint32_t)rc;
    if (qurt_hvx_unlock && hl >= 0) qurt_hvx_unlock();
    return 0;
}

/* in0: u32 {n mats, threads, repeat, check} then n mm_mat; in1: weights; out0: u32[4]; out1: tiles (check mode) */
static int mm_probe_cmd(remote_arg *pra, int nout) {
    const uint32_t *in = (const uint32_t *)pra[0].buf.pv;
    uint32_t *o = (uint32_t *)pra[2].buf.pv;
    int hl = qurt_hvx_lock ? qurt_hvx_lock(2) : -1;
    int rc = mm_setup();
    o[0] = (uint32_t)rc; o[1] = 0; o[2] = (uint32_t)hl; o[3] = N_HVX_THREADS;
    if (!rc) {
        g_mmp.base = (const uint8_t *)pra[1].buf.pv; g_mmp.m = (const mm_mat *)(in + 4); g_mmp.n = (int)in[0];
        g_mmp.threads = (int)in[1] > N_HVX_THREADS ? N_HVX_THREADS : (int)in[1];
        g_mmp.out = in[3] && nout > 1 ? (uint8_t *)pra[3].buf.pv : 0;
        g_mmp.nunit = 0;
        for (int i = 0; i < g_mmp.n; i++) g_mmp.nunit += (int)(g_mmp.m[i].rows * (g_mmp.m[i].cols / 256) / 256);
        uint64_t t0 = qurt_sysclock_get_hw_ticks();
        for (uint32_t r = 0; r < in[2]; r++) {
            atomic_store_explicit(&g_mmp.next, 0, memory_order_relaxed);
            mm_dispatch(MM_JOB_PROBE);
        }
        o[1] = (uint32_t)(((qurt_sysclock_get_hw_ticks() - t0) * 1000u) / 19200u);
    }
    if (qurt_hvx_unlock && hl >= 0) qurt_hvx_unlock();
    return 0;
}
