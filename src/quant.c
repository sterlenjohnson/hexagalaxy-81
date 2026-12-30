#include "quant.h"
#include "quant_tables.h"
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <arm_neon.h>

/* ---- Vectorized dequant LUTs (docs/kernel-hw-map.md P2) ----------------
 * f32 copies of the existing grid tables + sign expansions, built once at
 * load. These are constant lookup tables (same category as the int8 grids
 * in quant_tables.h), NOT resident weight copies - ~92 KB total, within the
 * §0 RAM constraint of docs/kernel-hw-map.md. The vectorized dequantizers
 * below are bit-identical to their scalar _ref versions: same f32 operation
 * order per element (IQ1: dl*(grid+delta); IQ2: (db*grid)*sign), verified
 * by tools/test_deq_exact.c on random packed data. FOLD8_DEQ_SCALAR=1
 * restores the scalar paths for A/B. */
static void deq_more(uint32_t type, const uint8_t *p, float *y, uint64_t n);   /* quant_more.h */
static float iq1s_lut_f32[2048][8];
static float iq2xxs_lut_f32[256][8];
static float iq2xs_lut_f32[512][8];
static float iq2_signs_f32[128][8];
/* 1 KB L1-resident int8 sign table (+1 / -1) for IQ2_XXS / IQ2_XS SMMLA
 * kernels: replaces ksigns_iq2xs + vdup + vcombine + vtst + veor + vsub
 * with 2 loads + vmulq_s8 (bit-exact since grid bytes <= 43). */
static int8_t iq2_signs_s8[128][8];
static const float iq1s_sc16[16] = {
    1.0f, 3.0f, 5.0f, 7.0f, 9.0f, 11.0f, 13.0f, 15.0f,
    1.0f, 3.0f, 5.0f, 7.0f, 9.0f, 11.0f, 13.0f, 15.0f
};
static const float iq1s_dl16[16] = {
     0.125f,  0.375f,  0.625f,  0.875f,  1.125f,  1.375f,  1.625f,  1.875f,
    -0.125f, -0.375f, -0.625f, -0.875f, -1.125f, -1.375f, -1.625f, -1.875f
};
/* IQ1_M SMMLA groups: 8*grid +- 1 in int8, indexed by the 11-bit
 * (sign<<10 | grid_idx) built from qs and qh (2026-12-21). */
static int8_t iq1m_grid_bytes[4096][8];

__attribute__((constructor))
static void deq_lut_init(void) {
    for (int i = 0; i < 2048; i++)
        for (int j = 0; j < 8; j++)
            iq1s_lut_f32[i][j] = (float)iq1s_grid_bytes[i][j];
    for (int i = 0; i < 2048; i++)
        for (int j = 0; j < 8; j++) {
            iq1m_grid_bytes[i][j] =
                (int8_t)(8 * (int)iq1s_grid_bytes[i][j] + 1);
            iq1m_grid_bytes[2048 + i][j] =
                (int8_t)(8 * (int)iq1s_grid_bytes[i][j] - 1);
        }
    for (int i = 0; i < 256; i++)
        for (int j = 0; j < 8; j++)
            iq2xxs_lut_f32[i][j] = (float)iq2xxs_grid_bytes[i][j];
    for (int i = 0; i < 512; i++)
        for (int j = 0; j < 8; j++)
            iq2xs_lut_f32[i][j] = (float)iq2xs_grid_bytes[i][j];
    /* the sign MASKS come from ksigns_iq2xs[s], not from the index s */
    for (int s = 0; s < 128; s++)
        for (int j = 0; j < 8; j++) {
            int neg = (ksigns_iq2xs[s] >> j) & 1;
            iq2_signs_f32[s][j] = neg ? -1.0f : 1.0f;
            iq2_signs_s8[s][j]  = neg ? -1 : 1;
        }
}

static int deq_scalar_mode(void) {
    static int v = -1;
    if (v < 0) { const char *s = getenv("FOLD8_DEQ_SCALAR"); v = s && *s && strcmp(s, "0"); }
    return v;
}

#define QK_K 256
#define QK4_NL 32
#define IQ1S_DELTA 0.125f

/* hardware FCVT: bit-identical to the old bit-twiddling version for every
 * non-NaN half (checked exhaustively; only NaN payloads differ) */
static inline float fp16_to_f32(uint16_t h) {
    __fp16 x;
    memcpy(&x, &h, 2);
    return (float)x;
}

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t ld16(const uint8_t *p) {
    uint16_t v; memcpy(&v, p, 2); return v;
}
static inline uint32_t ld32(const uint8_t *p) {
    uint32_t v; memcpy(&v, p, 4); return v;
}

int q4_type_get(uint32_t type, q4_type_info *info) {
    switch (type) {
    case Q4_T_F32:     *info = (q4_type_info){1, 4, "F32"}; return 0;
    case Q4_T_F16:     *info = (q4_type_info){1, 2, "F16"}; return 0;
    case Q4_T_BF16:    *info = (q4_type_info){1, 2, "BF16"}; return 0;
    case Q4_T_Q4_0:    *info = (q4_type_info){32, 18, "Q4_0"}; return 0;
    case Q4_T_Q8_0:    *info = (q4_type_info){32, 34, "Q8_0"}; return 0;
    case Q4_T_Q4_K:    *info = (q4_type_info){256, 144, "Q4_K"}; return 0;
    case Q4_T_Q5_K:    *info = (q4_type_info){256, 176, "Q5_K"}; return 0;
    case Q4_T_IQ2_XXS: *info = (q4_type_info){256, 66, "IQ2_XXS"}; return 0;
    case Q4_T_IQ2_XS:  *info = (q4_type_info){256, 74, "IQ2_XS"}; return 0;
    case Q4_T_IQ3_XXS: *info = (q4_type_info){256, 98, "IQ3_XXS"}; return 0;
    case Q4_T_IQ1_S:   *info = (q4_type_info){256, 50, "IQ1_S"}; return 0;
    case Q4_T_IQ1_M:   *info = (q4_type_info){256, 56, "IQ1_M"}; return 0;
    case Q4_T_IQ4_NL:  *info = (q4_type_info){32, 18, "IQ4_NL"}; return 0;
    case Q4_T_IQ3_S:   *info = (q4_type_info){256, 110, "IQ3_S"}; return 0;
    case Q4_T_IQ4_XS:  *info = (q4_type_info){256, 136, "IQ4_XS"}; return 0;
    case Q4_T_IQ2_S:   *info = (q4_type_info){256, 82, "IQ2_S"}; return 0;
    case Q4_T_Q6_K:    *info = (q4_type_info){256, 210, "Q6_K"}; return 0;
    case Q4_T_Q2_0:    *info = (q4_type_info){64, 18, "Q2_0"}; return 0;
    default: return -1;
    }
}

const char *q4_type_name(uint32_t type) {
    q4_type_info info;
    if (q4_type_get(type, &info) != 0) return "UNKNOWN";
    return info.name;
}

size_t q4_row_bytes(uint32_t type, uint64_t n_elems) {
    q4_type_info info;
    if (q4_type_get(type, &info) != 0) return 0;
    if (info.block_elems == 1) return (size_t)n_elems * info.block_bytes;
    if (n_elems % info.block_elems != 0) return 0;
    return (size_t)(n_elems / info.block_elems) * info.block_bytes;
}

static inline void km_scale_min(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static void deq_q8_0_ref(const uint8_t *p, float *y, uint64_t n) {
    uint64_t nb = n / 32;
    for (uint64_t i = 0; i < nb; i++, p += 34, y += 32) {
        float d = fp16_to_f32(ld16(p));
        const int8_t *qs = (const int8_t *)(p + 2);
        for (int j = 0; j < 32; j++) y[j] = d * (float)qs[j];
    }
}

/* NEON, bit-identical: one f32 multiply per weight, as in _ref. */
static void deq_q8_0(const uint8_t *p, float *y, uint64_t n) {
    uint64_t nb = n / 32;
    for (uint64_t i = 0; i < nb; i++, p += 34, y += 32) {
        float32x4_t d = vdupq_n_f32(fp16_to_f32(ld16(p)));
        for (int h = 0; h < 2; h++) {
            int8x16_t q = vld1q_s8((const int8_t *)(p + 2 + 16 * h));
            int16x8_t lo = vmovl_s8(vget_low_s8(q)), hi = vmovl_s8(vget_high_s8(q));
            float *o = y + 16 * h;
            vst1q_f32(o,      vmulq_f32(d, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)))));
            vst1q_f32(o + 4,  vmulq_f32(d, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo)))));
            vst1q_f32(o + 8,  vmulq_f32(d, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)))));
            vst1q_f32(o + 12, vmulq_f32(d, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi)))));
        }
    }
}

static void deq_q4_k_ref(const uint8_t *p, float *y, uint64_t n) {
    uint64_t nb = n / QK_K;
    for (uint64_t i = 0; i < nb; i++, p += 144, y += QK_K) {
        float d    = fp16_to_f32(ld16(p + 0));
        float dmin = fp16_to_f32(ld16(p + 2));
        const uint8_t *scales = p + 4;
        const uint8_t *q = p + 16;
        int is = 0;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, m;
            km_scale_min(is + 0, scales, &sc, &m);
            float d1 = d * sc, m1 = dmin * m;
            km_scale_min(is + 1, scales, &sc, &m);
            float d2 = d * sc, m2 = dmin * m;
            for (int l = 0; l < 32; l++) y[j + l] = d1 * (q[l] & 15) - m1;
            for (int l = 0; l < 32; l++) y[j + 32 + l] = d2 * (q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
    }
}

static void deq_q5_k_ref(const uint8_t *p, float *y, uint64_t n) {
    uint64_t nb = n / QK_K;
    for (uint64_t i = 0; i < nb; i++, p += 176, y += QK_K) {
        float d    = fp16_to_f32(ld16(p + 0));
        float dmin = fp16_to_f32(ld16(p + 2));
        const uint8_t *scales = p + 4;
        const uint8_t *qh = p + 16;
        const uint8_t *ql = p + 48;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            uint8_t sc, m;
            km_scale_min(is + 0, scales, &sc, &m);
            float d1 = d * sc, m1 = dmin * m;
            km_scale_min(is + 1, scales, &sc, &m);
            float d2 = d * sc, m2 = dmin * m;
            for (int l = 0; l < 32; l++) {
                int v = (ql[l] & 15) + ((qh[l] & u1) ? 16 : 0);
                y[j + l] = d1 * v - m1;
            }
            for (int l = 0; l < 32; l++) {
                int v = (ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                y[j + 32 + l] = d2 * v - m2;
            }
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

/* NEON K-quant dequant (2026-12-18). Bit-identical to the scalar loops it
 * replaced: those compiled to one fused multiply-add per weight
 * (round(d1*q - m1)), reproduced as vfmaq(-m1, d1, q). */
static inline void kq_store16(float *y, uint8x16_t q, float32x4_t vd, float32x4_t vnm) {
    uint16x8_t lo = vmovl_u8(vget_low_u8(q)), hi = vmovl_u8(vget_high_u8(q));
    vst1q_f32(y,      vfmaq_f32(vnm, vd, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo)))));
    vst1q_f32(y + 4,  vfmaq_f32(vnm, vd, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo)))));
    vst1q_f32(y + 8,  vfmaq_f32(vnm, vd, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi)))));
    vst1q_f32(y + 12, vfmaq_f32(vnm, vd, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi)))));
}

static void deq_q4_k(const uint8_t *p, float *y, uint64_t n) {
    const uint8x16_t m4 = vdupq_n_u8(15);
    for (uint64_t i = 0; i < n / QK_K; i++, p += 144, y += QK_K) {
        float d = fp16_to_f32(ld16(p)), dmin = fp16_to_f32(ld16(p + 2));
        const uint8_t *q = p + 16;
        for (int j = 0, is = 0; j < QK_K; j += 64, is += 2, q += 32) {
            uint8_t sc, m;
            km_scale_min(is, p + 4, &sc, &m);
            float32x4_t d1 = vdupq_n_f32(d * sc), nm1 = vdupq_n_f32(-(dmin * m));
            km_scale_min(is + 1, p + 4, &sc, &m);
            float32x4_t d2 = vdupq_n_f32(d * sc), nm2 = vdupq_n_f32(-(dmin * m));
            uint8x16_t q0 = vld1q_u8(q), q1 = vld1q_u8(q + 16);
            kq_store16(y + j,      vandq_u8(q0, m4), d1, nm1);
            kq_store16(y + j + 16, vandq_u8(q1, m4), d1, nm1);
            kq_store16(y + j + 32, vshrq_n_u8(q0, 4), d2, nm2);
            kq_store16(y + j + 48, vshrq_n_u8(q1, 4), d2, nm2);
        }
    }
}

static void deq_q5_k(const uint8_t *p, float *y, uint64_t n) {
    const uint8x16_t m4 = vdupq_n_u8(15), b16 = vdupq_n_u8(16);
    for (uint64_t i = 0; i < n / QK_K; i++, p += 176, y += QK_K) {
        float d = fp16_to_f32(ld16(p)), dmin = fp16_to_f32(ld16(p + 2));
        uint8x16_t h0 = vld1q_u8(p + 16), h1 = vld1q_u8(p + 32);
        const uint8_t *ql = p + 48;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0, is = 0; j < QK_K; j += 64, is += 2, ql += 32, u1 <<= 2, u2 <<= 2) {
            uint8_t sc, m;
            km_scale_min(is, p + 4, &sc, &m);
            float32x4_t d1 = vdupq_n_f32(d * sc), nm1 = vdupq_n_f32(-(dmin * m));
            km_scale_min(is + 1, p + 4, &sc, &m);
            float32x4_t d2 = vdupq_n_f32(d * sc), nm2 = vdupq_n_f32(-(dmin * m));
            uint8x16_t l0 = vld1q_u8(ql), l1 = vld1q_u8(ql + 16);
            uint8x16_t vu1 = vdupq_n_u8(u1), vu2 = vdupq_n_u8(u2);
            kq_store16(y + j,      vorrq_u8(vandq_u8(l0, m4), vandq_u8(vtstq_u8(h0, vu1), b16)), d1, nm1);
            kq_store16(y + j + 16, vorrq_u8(vandq_u8(l1, m4), vandq_u8(vtstq_u8(h1, vu1), b16)), d1, nm1);
            kq_store16(y + j + 32, vorrq_u8(vshrq_n_u8(l0, 4), vandq_u8(vtstq_u8(h0, vu2), b16)), d2, nm2);
            kq_store16(y + j + 48, vorrq_u8(vshrq_n_u8(l1, 4), vandq_u8(vtstq_u8(h1, vu2), b16)), d2, nm2);
        }
    }
}

static void deq_iq2_xxs_ref(const uint8_t *p, float *y, uint64_t n) {
    uint64_t nb = n / QK_K;
    for (uint64_t i = 0; i < nb; i++, p += 66, y += QK_K) {
        float d = fp16_to_f32(ld16(p));
        const uint8_t *qs = p + 2;
        for (int ib32 = 0; ib32 < 8; ib32++) {
            const uint8_t *aux = qs + 8 * ib32;
            uint32_t aux1 = ld32(aux + 4);
            float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                const uint8_t *grid = iq2xxs_grid_bytes[aux[l]];
                uint8_t signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127];
                for (int j = 0; j < 8; j++)
                    y[ib32 * 32 + l * 8 + j] = db * (float)grid[j] * ((signs >> j) & 1 ? -1.f : 1.f);
            }
        }
    }
}

/* Vectorized: per l, one 8-f32 grid row + one 8-f32 sign row. Op order
 * matches _ref exactly ((db*g)*s, f32 mult commutative) so even NaN sign
 * payloads come out bit-identical on pathological random inputs. */
static void deq_iq2_xxs(const uint8_t *p, float *y, uint64_t n) {
    uint64_t nb = n / QK_K;
    for (uint64_t i = 0; i < nb; i++, p += 66, y += QK_K) {
        float d = fp16_to_f32(ld16(p));
        const uint8_t *qs = p + 2;
        for (int ib32 = 0; ib32 < 8; ib32++) {
            const uint8_t *aux = qs + 8 * ib32;
            uint32_t aux1 = ld32(aux + 4);
            float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
            float32x4_t dbv = vdupq_n_f32(db);
            float *yo = y + ib32 * 32;
            for (int l = 0; l < 4; l++) {
                const float *g = iq2xxs_lut_f32[aux[l]];
                const float *s = iq2_signs_f32[(aux1 >> (7 * l)) & 127];
                float *o = yo + l * 8;
                float32x4_t a = vmulq_f32(vld1q_f32(g), dbv);
                float32x4_t b = vmulq_f32(vld1q_f32(g + 4), dbv);
                vst1q_f32(o, vmulq_f32(a, vld1q_f32(s)));
                vst1q_f32(o + 4, vmulq_f32(b, vld1q_f32(s + 4)));
            }
        }
    }
}

static void deq_iq2_xs_ref(const uint8_t *p, float *y, uint64_t n) {
    uint64_t nb = n / QK_K;
    for (uint64_t i = 0; i < nb; i++, p += 74, y += QK_K) {
        float d = fp16_to_f32(ld16(p));
        const uint8_t *qs = p + 2;
        const uint8_t *scales = p + 66;
        for (int ib32 = 0; ib32 < 8; ib32++) {
            float db0 = d * (0.5f + (float)(scales[ib32] & 15)) * 0.25f;
            float db1 = d * (0.5f + (float)(scales[ib32] >> 4)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                uint16_t q = ld16(qs + 8 * ib32 + 2 * l);
                const uint8_t *grid = iq2xs_grid_bytes[q & 511];
                uint8_t signs = ksigns_iq2xs[q >> 9];
                float db = (l < 2) ? db0 : db1;
                for (int j = 0; j < 8; j++)
                    y[ib32 * 32 + l * 8 + j] = db * (float)grid[j] * ((signs >> j) & 1 ? -1.f : 1.f);
            }
        }
    }
}

/* Vectorized, bit-identical to _ref (same op-order argument as
 * deq_iq2_xxs: (db*g)*s with commutative first mult). */
static void deq_iq2_xs(const uint8_t *p, float *y, uint64_t n) {
    uint64_t nb = n / QK_K;
    for (uint64_t i = 0; i < nb; i++, p += 74, y += QK_K) {
        float d = fp16_to_f32(ld16(p));
        const uint8_t *qs = p + 2;
        const uint8_t *scales = p + 66;
        for (int ib32 = 0; ib32 < 8; ib32++) {
            float db0 = d * (0.5f + (float)(scales[ib32] & 15)) * 0.25f;
            float db1 = d * (0.5f + (float)(scales[ib32] >> 4)) * 0.25f;
            float32x4_t db0v = vdupq_n_f32(db0), db1v = vdupq_n_f32(db1);
            for (int l = 0; l < 4; l++) {
                uint16_t q = ld16(qs + 8 * ib32 + 2 * l);
                const float *g = iq2xs_lut_f32[q & 511];
                const float *s = iq2_signs_f32[q >> 9];
                float32x4_t dbv = (l < 2) ? db0v : db1v;
                float *o = y + ib32 * 32 + l * 8;
                float32x4_t a = vmulq_f32(vld1q_f32(g), dbv);
                float32x4_t b = vmulq_f32(vld1q_f32(g + 4), dbv);
                vst1q_f32(o, vmulq_f32(a, vld1q_f32(s)));
                vst1q_f32(o + 4, vmulq_f32(b, vld1q_f32(s + 4)));
            }
        }
    }
}

static void deq_iq1_s_ref(const uint8_t *p, float *y, uint64_t n) {
    uint64_t nb = n / QK_K;
    for (uint64_t i = 0; i < nb; i++, p += 50, y += QK_K) {
        float d = fp16_to_f32(ld16(p));
        const uint8_t *qs = p + 2;
        const uint8_t *qh = p + 34;
        for (int ib = 0; ib < 8; ib++) {
            uint16_t h = ld16(qh + 2 * ib);
            float dl = d * (float)(2 * ((h >> 12) & 7) + 1);
            float delta = (h & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 4; l++) {
                unsigned idx = (unsigned)qs[4 * ib + l] | (((h >> (3 * l)) & 7) << 8);
                const int8_t *grid = iq1s_grid_bytes[idx];
                for (int j = 0; j < 8; j++)
                    y[ib * 32 + l * 8 + j] = dl * ((float)grid[j] + delta);
            }
        }
    }
}

/* Vectorized: the dependent int8 grid-row gather becomes two independent
 * 32B f32 row loads from the 64 KB LUT; add/mul order matches _ref exactly
 * (dl*(grid+delta)), so output is bit-identical. NOTE: the gated-off fused
 * dot_iq1_s() reads four per-l deltas from different qh bits than this
 * dequant's single per-ib delta (h bit 15) - the two disagree by
 * construction; the dequant path is the one validated against the
 * llama.cpp reference, so _ref semantics are the ones preserved here. */
static void deq_iq1_s(const uint8_t *p, float *y, uint64_t n) {
    uint64_t nb = n / QK_K;
    for (uint64_t i = 0; i < nb; i++, p += 50, y += QK_K) {
        float d = fp16_to_f32(ld16(p));
        const uint8_t *qs = p + 2;
        const uint8_t *qh = p + 34;
        for (int ib = 0; ib < 8; ib++) {
            uint16_t h = ld16(qh + 2 * ib);
            float dl = d * (float)(2 * ((h >> 12) & 7) + 1);
            float delta = (h & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
            float32x4_t dll = vdupq_n_f32(dl);
            float32x4_t dd = vdupq_n_f32(delta);
            float *yo = y + ib * 32;
            for (int l = 0; l < 4; l++) {
                unsigned idx = (unsigned)qs[4 * ib + l] | (((h >> (3 * l)) & 7) << 8);
                const float *row = iq1s_lut_f32[idx];
                float *o = yo + l * 8;
                vst1q_f32(o, vmulq_f32(vaddq_f32(vld1q_f32(row), dd), dll));
                vst1q_f32(o + 4, vmulq_f32(vaddq_f32(vld1q_f32(row + 4), dd), dll));
            }
        }
    }
}

static void deq_iq1_m_ref(const uint8_t *p, float *y, uint64_t n) {
    uint64_t nb = n / QK_K;
    for (uint64_t i = 0; i < nb; i++, p += 56, y += QK_K) {
        const uint8_t *qs_base = p;
        const uint8_t *qh_base = p + 32;
        const uint8_t *scales = p + 48;
        uint16_t sc[4];
        for (int k = 0; k < 4; k++) sc[k] = ld16(scales + 2 * k);
        uint16_t su = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                                 ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
        float d = fp16_to_f32(su);
        for (int ib = 0; ib < 8; ib++) {
            const uint8_t *qs = qs_base + 4 * ib;
            const uint8_t *qh = qh_base + 2 * ib;
            float dl1 = d * (float)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 7) + 1);
            float dl2 = d * (float)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1);
            unsigned idx[4];
            idx[0] = qs[0] | (((unsigned)qh[0] & 7) << 8);
            idx[1] = qs[1] | ((((unsigned)qh[0] >> 4) & 7) << 8);
            idx[2] = qs[2] | (((unsigned)qh[1] & 7) << 8);
            idx[3] = qs[3] | ((((unsigned)qh[1] >> 4) & 7) << 8);
            float delta[4];
            delta[0] = (qh[0] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[1] = (qh[0] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[2] = (qh[1] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[3] = (qh[1] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 4; l++) {
                float dl = (l < 2) ? dl1 : dl2;
                const int8_t *grid = iq1s_grid_bytes[idx[l]];
                for (int j = 0; j < 8; j++)
                    y[ib * 32 + l * 8 + j] = dl * ((float)grid[j] + delta[l]);
            }
        }
    }
}

/* NEON, bit-identical to _ref: dl*(grid+delta) via the IQ1_S f32 LUT. */
static void deq_iq1_m(const uint8_t *p, float *y, uint64_t n) {
    uint64_t nb = n / QK_K;
    for (uint64_t i = 0; i < nb; i++, p += 56, y += QK_K) {
        const uint8_t *qs_base = p;
        const uint8_t *qh_base = p + 32;
        const uint8_t *scales = p + 48;
        uint16_t sc[4];
        for (int k = 0; k < 4; k++) sc[k] = ld16(scales + 2 * k);
        uint16_t su = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                                 ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
        float d = fp16_to_f32(su);
        for (int ib = 0; ib < 8; ib++) {
            const uint8_t *qs = qs_base + 4 * ib;
            const uint8_t *qh = qh_base + 2 * ib;
            float dl1 = d * (float)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 7) + 1);
            float dl2 = d * (float)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1);
            unsigned idx[4];
            idx[0] = qs[0] | (((unsigned)qh[0] & 7) << 8);
            idx[1] = qs[1] | ((((unsigned)qh[0] >> 4) & 7) << 8);
            idx[2] = qs[2] | (((unsigned)qh[1] & 7) << 8);
            idx[3] = qs[3] | ((((unsigned)qh[1] >> 4) & 7) << 8);
            float delta[4];
            delta[0] = (qh[0] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[1] = (qh[0] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[2] = (qh[1] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[3] = (qh[1] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 4; l++) {
                float32x4_t dl = vdupq_n_f32((l < 2) ? dl1 : dl2);
                float32x4_t dd = vdupq_n_f32(delta[l]);
                const float *row = iq1s_lut_f32[idx[l]];
                float *o = y + ib * 32 + l * 8;
                vst1q_f32(o, vmulq_f32(vaddq_f32(vld1q_f32(row), dd), dl));
                vst1q_f32(o + 4, vmulq_f32(vaddq_f32(vld1q_f32(row + 4), dd), dl));
            }
        }
    }
}

static float dot_iq1_s(const uint8_t *p, const float *x, uint64_t n) {
    uint64_t nb = n / QK_K;
    float s = 0.0f;
    for (uint64_t i = 0; i < nb; i++, p += 50, x += QK_K) {
        float d = fp16_to_f32(ld16(p));
        const uint8_t *qs = p + 2;
        const uint8_t *qh = p + 34;
        for (int ib = 0; ib < 8; ib++) {
            uint16_t h = ld16(qh + 2 * ib);
            float dl = d * (float)(2 * ((h >> 12) & 7) + 1);
            float delta = (h & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 4; l++) {
                unsigned idx = (unsigned)qs[4 * ib + l] | (((h >> (3 * l)) & 7) << 8);
                const int8_t *grid = iq1s_grid_bytes[idx];
                const float *xp = x + ib * 32 + l * 8;
                for (int j = 0; j < 8; j++)
                    s += dl * ((float)grid[j] + delta) * xp[j];
            }
        }
    }
    return s;
}

static float dot_iq1_m(const uint8_t *p, const float *x, uint64_t n) {
    uint64_t nb = n / QK_K;
    float s = 0.0f;
    for (uint64_t i = 0; i < nb; i++, p += 56, x += QK_K) {
        const uint8_t *qs_base = p;
        const uint8_t *qh_base = p + 32;
        const uint8_t *scales = p + 48;
        uint16_t sc[4];
        for (int k = 0; k < 4; k++) sc[k] = ld16(scales + 2 * k);
        uint16_t su = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                                 ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
        float d = fp16_to_f32(su);
        for (int ib = 0; ib < 8; ib++) {
            const uint8_t *qs = qs_base + 4 * ib;
            const uint8_t *qh = qh_base + 2 * ib;
            float dl1 = d * (float)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 7) + 1);
            float dl2 = d * (float)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1);
            unsigned idx[4];
            idx[0] = qs[0] | (((unsigned)qh[0] & 7) << 8);
            idx[1] = qs[1] | ((((unsigned)qh[0] >> 4) & 7) << 8);
            idx[2] = qs[2] | (((unsigned)qh[1] & 7) << 8);
            idx[3] = qs[3] | ((((unsigned)qh[1] >> 4) & 7) << 8);
            float delta[4];
            delta[0] = (qh[0] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[1] = (qh[0] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[2] = (qh[1] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[3] = (qh[1] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 4; l++) {
                float dl = (l < 2) ? dl1 : dl2;
                const int8_t *grid = iq1s_grid_bytes[idx[l]];
                const float *xp = x + ib * 32 + l * 8;
                for (int j = 0; j < 8; j++)
                    s += dl * ((float)grid[j] + delta[l]) * xp[j];
            }
        }
    }
    return s;
}

static void deq_iq4_nl(const uint8_t *p, float *y, uint64_t n) {    uint64_t nb = n / QK4_NL;
    for (uint64_t i = 0; i < nb; i++, p += 18, y += QK4_NL) {
        float d = fp16_to_f32(ld16(p));
        const uint8_t *qs = p + 2;
        for (int j = 0; j < 16; j++) {
            y[j]      = d * (float)kvalues_iq4nl[qs[j] & 15];
            y[j + 16] = d * (float)kvalues_iq4nl[qs[j] >> 4];
        }
    }
}

void q4_dequant_row(uint32_t type, const void *src, float *dst, uint64_t n) {
    switch (type) {
    case Q4_T_F32: memcpy(dst, src, (size_t)n * 4); break;
    case Q4_T_F16: {
        const uint8_t *p = (const uint8_t *)src;
        for (uint64_t i = 0; i < n; i++) dst[i] = fp16_to_f32(ld16(p + 2 * i));
        break;
    }
    case Q4_T_BF16: {
        const uint8_t *p = (const uint8_t *)src;
        for (uint64_t i = 0; i < n; i++) dst[i] = bf16_to_f32(ld16(p + 2 * i));
        break;
    }
    case Q4_T_Q8_0:
        if (deq_scalar_mode()) deq_q8_0_ref((const uint8_t *)src, dst, n);
        else deq_q8_0((const uint8_t *)src, dst, n);
        break;
    case Q4_T_Q4_K:
        if (deq_scalar_mode()) deq_q4_k_ref((const uint8_t *)src, dst, n);
        else deq_q4_k((const uint8_t *)src, dst, n);
        break;
    case Q4_T_Q5_K:
        if (deq_scalar_mode()) deq_q5_k_ref((const uint8_t *)src, dst, n);
        else deq_q5_k((const uint8_t *)src, dst, n);
        break;
    case Q4_T_IQ2_XXS:
        if (deq_scalar_mode()) deq_iq2_xxs_ref((const uint8_t *)src, dst, n);
        else deq_iq2_xxs((const uint8_t *)src, dst, n);
        break;
    case Q4_T_IQ2_XS:
        if (deq_scalar_mode()) deq_iq2_xs_ref((const uint8_t *)src, dst, n);
        else deq_iq2_xs((const uint8_t *)src, dst, n);
        break;
    case Q4_T_IQ1_S:
        if (deq_scalar_mode()) deq_iq1_s_ref((const uint8_t *)src, dst, n);
        else deq_iq1_s((const uint8_t *)src, dst, n);
        break;
    case Q4_T_IQ1_M:
        if (deq_scalar_mode()) deq_iq1_m_ref((const uint8_t *)src, dst, n);
        else deq_iq1_m((const uint8_t *)src, dst, n);
        break;
    case Q4_T_IQ4_NL:  deq_iq4_nl((const uint8_t *)src, dst, n); break;
    case Q4_T_Q4_0: {
        const uint8_t *p = (const uint8_t *)src;
        for (uint64_t b = 0; b < n / 32; b++, p += 18, dst += 32) {
            const float d = fp16_to_f32(ld16(p));
            for (int j = 0; j < 16; j++) { dst[j] = d * (float)((p[2 + j] & 15) - 8); dst[16 + j] = d * (float)((p[2 + j] >> 4) - 8); }
        }
        break;
    }
    default: deq_more(type, (const uint8_t *)src, dst, n); break;
    }
}

static inline float dot_f32(const float *a, const float *b, uint64_t n) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    uint64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i+1] * b[i+1];
        s2 += a[i+2] * b[i+2];
        s3 += a[i+3] * b[i+3];
    }
    float s = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

/* ---- canonical vectorized f32 dot over dequantized rows (2026-12-18) ----
 * The old generic path summed `s += tmp[j]*x[j]` into ONE scalar: a serial
 * FMA dependency chain (~4 cycles/element) that no-fast-math clang cannot
 * vectorize - ~1 GMAC/s/core, the dominant cost of every Q4_K/Q5_K/IQ*
 * decode matvec. Canonical order instead: element i accumulates into lane
 * (i % 16) of four float32x4 accumulators (16 independent chains), groups
 * of 16 in sequence; reduce (a0+a1)+(a2+a3) then vaddvq; the n%16 tail
 * adds sequentially afterwards. Still exact f32 math (only the summation
 * order changed, ~1e-7 relative). Both the sequential q4_dot_row and the
 * batched-prefill row_dot_exact use this order, so batched == sequential
 * stays bit-identical. FOLD8_DOT_SERIAL=1 restores the old serial chain. */
static inline void dot16_acc(float32x4_t acc[4], const float *w,
                             const float *x, uint64_t n16) {
    float32x4_t a0 = acc[0], a1 = acc[1], a2 = acc[2], a3 = acc[3];
    for (uint64_t i = 0; i < n16; i += 16) {
        a0 = vfmaq_f32(a0, vld1q_f32(w + i),      vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vld1q_f32(w + i + 4),  vld1q_f32(x + i + 4));
        a2 = vfmaq_f32(a2, vld1q_f32(w + i + 8),  vld1q_f32(x + i + 8));
        a3 = vfmaq_f32(a3, vld1q_f32(w + i + 12), vld1q_f32(x + i + 12));
    }
    acc[0] = a0; acc[1] = a1; acc[2] = a2; acc[3] = a3;
}

static inline float dot16_reduce(const float32x4_t acc[4]) {
    return vaddvq_f32(vaddq_f32(vaddq_f32(acc[0], acc[1]),
                                vaddq_f32(acc[2], acc[3])));
}

/* The n%16 tail of the canonical order: sequential s += w[i]*x[i] after the
 * lane reduce. One out-of-line copy so every caller (canon, canon_x4, the
 * q4_dot_row block path) compiles it identically; clang otherwise picked a
 * different fmadd/fmul+fadd split per call site (seen at tail length 3). */
__attribute__((noinline)) static float canon_tail(float s, const float *w, const float *x, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) s += w[i] * x[i];
    return s;
}

int q4_dot_serial_mode(void) {
    static int v = -1;
    if (v < 0) {
        const char *s = getenv("FOLD8_DOT_SERIAL");
        v = s && *s && strcmp(s, "0") != 0;
    }
    return v;
}

float q4_dot_f32_canon(const float *w, const float *x, uint64_t n) {
    if (q4_dot_serial_mode()) {
        float s = 0.0f;
        for (uint64_t i = 0; i < n; i++) s += w[i] * x[i];
        return s;
    }
    float32x4_t acc[4] = { vdupq_n_f32(0), vdupq_n_f32(0),
                           vdupq_n_f32(0), vdupq_n_f32(0) };
    uint64_t n16 = n & ~(uint64_t)15;
    dot16_acc(acc, w, x, n16);
    return canon_tail(dot16_reduce(acc), w + n16, x + n16, n - n16);
}

/* ---- fused K-quant dequant+dot (2026-12-18) ----
 * Q4_K / Q5_K rows were dequantized into tmp[256] and then dotted: two
 * passes, a store+reload of every weight and a scalar dequant loop. These
 * kernels convert 16 weights at a time in registers and feed them straight
 * into the canonical 16-lane accumulators. Bit-identical to the two-pass
 * path: clang contracts deq's `d1*q - m1` into one fused multiply-add
 * (checked in the disassembly; fmadd/fmla), reproduced here as
 * vfmaq(-m1, d1, q), and element i still lands in lane i%16 in increasing
 * order. Only whole-superblock rows (n % 256 == 0) take this path; others
 * fall back. tools/test_dot_canon.c checks the bit-identity per type. */
static inline void kq_acc16(float32x4_t *a, uint8x16_t q, float32x4_t vd,
                            float32x4_t vnm, const float *x) {
    uint16x8_t lo = vmovl_u8(vget_low_u8(q)), hi = vmovl_u8(vget_high_u8(q));
    float32x4_t w0 = vfmaq_f32(vnm, vd, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))));
    float32x4_t w1 = vfmaq_f32(vnm, vd, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo))));
    float32x4_t w2 = vfmaq_f32(vnm, vd, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))));
    float32x4_t w3 = vfmaq_f32(vnm, vd, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi))));
    a[0] = vfmaq_f32(a[0], w0, vld1q_f32(x));
    a[1] = vfmaq_f32(a[1], w1, vld1q_f32(x + 4));
    a[2] = vfmaq_f32(a[2], w2, vld1q_f32(x + 8));
    a[3] = vfmaq_f32(a[3], w3, vld1q_f32(x + 12));
}

static float dot_q4_k_fused(const uint8_t *p, const float *x, uint64_t n) {
    float32x4_t a[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
    const uint8x16_t m4 = vdupq_n_u8(15);
    for (uint64_t i = 0; i < n / QK_K; i++, p += 144, x += QK_K) {
        float d = fp16_to_f32(ld16(p)), dmin = fp16_to_f32(ld16(p + 2));
        const uint8_t *q = p + 16;
        for (int j = 0, is = 0; j < QK_K; j += 64, is += 2, q += 32) {
            uint8_t sc, m;
            km_scale_min(is, p + 4, &sc, &m);
            float32x4_t d1 = vdupq_n_f32(d * sc), nm1 = vdupq_n_f32(-(dmin * m));
            km_scale_min(is + 1, p + 4, &sc, &m);
            float32x4_t d2 = vdupq_n_f32(d * sc), nm2 = vdupq_n_f32(-(dmin * m));
            uint8x16_t q0 = vld1q_u8(q), q1 = vld1q_u8(q + 16);
            kq_acc16(a, vandq_u8(q0, m4), d1, nm1, x + j);
            kq_acc16(a, vandq_u8(q1, m4), d1, nm1, x + j + 16);
            kq_acc16(a, vshrq_n_u8(q0, 4), d2, nm2, x + j + 32);
            kq_acc16(a, vshrq_n_u8(q1, 4), d2, nm2, x + j + 48);
        }
    }
    return dot16_reduce(a);
}

static float dot_q5_k_fused(const uint8_t *p, const float *x, uint64_t n) {
    float32x4_t a[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
    const uint8x16_t m4 = vdupq_n_u8(15), b16 = vdupq_n_u8(16);
    for (uint64_t i = 0; i < n / QK_K; i++, p += 176, x += QK_K) {
        float d = fp16_to_f32(ld16(p)), dmin = fp16_to_f32(ld16(p + 2));
        uint8x16_t h0 = vld1q_u8(p + 16), h1 = vld1q_u8(p + 32);
        const uint8_t *ql = p + 48;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0, is = 0; j < QK_K; j += 64, is += 2, ql += 32, u1 <<= 2, u2 <<= 2) {
            uint8_t sc, m;
            km_scale_min(is, p + 4, &sc, &m);
            float32x4_t d1 = vdupq_n_f32(d * sc), nm1 = vdupq_n_f32(-(dmin * m));
            km_scale_min(is + 1, p + 4, &sc, &m);
            float32x4_t d2 = vdupq_n_f32(d * sc), nm2 = vdupq_n_f32(-(dmin * m));
            uint8x16_t l0 = vld1q_u8(ql), l1 = vld1q_u8(ql + 16);
            uint8x16_t vu1 = vdupq_n_u8(u1), vu2 = vdupq_n_u8(u2);
            /* (qh & u) ? 16 : 0  ==  vtst mask AND 16 */
            kq_acc16(a, vorrq_u8(vandq_u8(l0, m4), vandq_u8(vtstq_u8(h0, vu1), b16)), d1, nm1, x + j);
            kq_acc16(a, vorrq_u8(vandq_u8(l1, m4), vandq_u8(vtstq_u8(h1, vu1), b16)), d1, nm1, x + j + 16);
            kq_acc16(a, vorrq_u8(vshrq_n_u8(l0, 4), vandq_u8(vtstq_u8(h0, vu2), b16)), d2, nm2, x + j + 32);
            kq_acc16(a, vorrq_u8(vshrq_n_u8(l1, 4), vandq_u8(vtstq_u8(h1, vu2), b16)), d2, nm2, x + j + 48);
        }
    }
    return dot16_reduce(a);
}

void q4_dot_f32_canon_x4(const float *w, const float *const x[4], uint64_t n, float out[4]) {
    if (q4_dot_serial_mode()) {
        for (int k = 0; k < 4; k++) out[k] = q4_dot_f32_canon(w, x[k], n);
        return;
    }
    const float *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3];
    float32x4_t z = vdupq_n_f32(0);
    float32x4_t a0[4] = { z, z, z, z }, a1[4] = { z, z, z, z };
    float32x4_t a2[4] = { z, z, z, z }, a3[4] = { z, z, z, z };
    uint64_t n16 = n & ~(uint64_t)15;
    for (uint64_t i = 0; i < n16; i += 16) {
        for (int v = 0; v < 4; v++) {
            float32x4_t wv = vld1q_f32(w + i + 4 * v);
            a0[v] = vfmaq_f32(a0[v], wv, vld1q_f32(x0 + i + 4 * v));
            a1[v] = vfmaq_f32(a1[v], wv, vld1q_f32(x1 + i + 4 * v));
            a2[v] = vfmaq_f32(a2[v], wv, vld1q_f32(x2 + i + 4 * v));
            a3[v] = vfmaq_f32(a3[v], wv, vld1q_f32(x3 + i + 4 * v));
        }
    }
    out[0] = canon_tail(dot16_reduce(a0), w + n16, x0 + n16, n - n16);
    out[1] = canon_tail(dot16_reduce(a1), w + n16, x1 + n16, n - n16);
    out[2] = canon_tail(dot16_reduce(a2), w + n16, x2 + n16, n - n16);
    out[3] = canon_tail(dot16_reduce(a3), w + n16, x3 + n16, n - n16);
}

/* F32 rows x tokens: 4 rows (stride ld floats) against nt <= 3 activation
 * vectors in one pass. Each (row, token) keeps dot_f32's exact arithmetic
 * (lane k of one float32x4 FMA chain = scalar s_k, then (s0+s1)+(s2+s3),
 * sequential tail), so results are bit-identical to q4_dot_row(F32, ...);
 * only the 4*nt independent chains interleave, hiding FMA latency, and
 * each weight vector is loaded once for all tokens (2026-12-22). */
static inline float f32_red4(float32x4_t a) {
    return (vgetq_lane_f32(a, 0) + vgetq_lane_f32(a, 1)) + (vgetq_lane_f32(a, 2) + vgetq_lane_f32(a, 3));
}
#define F32MR_BODY(NT) do { \
    float32x4_t acc[NT][4]; \
    for (int t = 0; t < NT; t++) for (int r = 0; r < 4; r++) acc[t][r] = vdupq_n_f32(0); \
    uint64_t i = 0; \
    for (; i + 4 <= n; i += 4) { \
        float32x4_t w0 = vld1q_f32(w + i), w1 = vld1q_f32(w + ld + i); \
        float32x4_t w2 = vld1q_f32(w + 2 * ld + i), w3 = vld1q_f32(w + 3 * ld + i); \
        for (int t = 0; t < NT; t++) { \
            float32x4_t xv = vld1q_f32(x[t] + i); \
            acc[t][0] = vfmaq_f32(acc[t][0], w0, xv); acc[t][1] = vfmaq_f32(acc[t][1], w1, xv); \
            acc[t][2] = vfmaq_f32(acc[t][2], w2, xv); acc[t][3] = vfmaq_f32(acc[t][3], w3, xv); \
        } \
    } \
    for (int t = 0; t < NT; t++) for (int r = 0; r < 4; r++) { \
        float s = f32_red4(acc[t][r]); \
        const float *wr = w + (size_t)r * ld; \
        for (uint64_t k = i; k < n; k++) s += wr[k] * x[t][k]; \
        out[t * 4 + r] = s; \
    } \
} while (0)
void q4_dot_f32_4r_mt(const float *w, uint64_t ld, const float *const *x, int nt,
                      uint64_t n, float *out) {
    if (nt == 1) F32MR_BODY(1);
    else if (nt == 2) F32MR_BODY(2);
    else F32MR_BODY(3);
}
#undef F32MR_BODY

float q4_dot_row(uint32_t type, const void *row, const float *x, uint64_t n) {
    if (type == Q4_T_F32) return dot_f32((const float *)row, x, n);
    if ((type == Q4_T_Q4_K || type == Q4_T_Q5_K) && (n % QK_K) == 0 &&
        !q4_dot_serial_mode()) {
        return type == Q4_T_Q4_K ? dot_q4_k_fused((const uint8_t *)row, x, n)
                                 : dot_q5_k_fused((const uint8_t *)row, x, n);
    }
    if (type == Q4_T_F16) {
        const uint8_t *p = (const uint8_t *)row;
        float s = 0;
        for (uint64_t i = 0; i < n; i++) s += fp16_to_f32(ld16(p + 2 * i)) * x[i];
        return s;
    }
    if (type == Q4_T_BF16) {
        const uint8_t *p = (const uint8_t *)row;
        float s = 0;
        for (uint64_t i = 0; i < n; i++) s += bf16_to_f32(ld16(p + 2 * i)) * x[i];
        return s;
    }
    static int fused = -1;
    if (fused < 0) {
        const char *s = getenv("FOLD8_IQ1_FUSED");
        fused = s && *s && strcmp(s, "0") != 0;
    }
    if (fused && (n % QK_K) == 0) {
        if (type == Q4_T_IQ1_S) return dot_iq1_s((const uint8_t *)row, x, n);
        if (type == Q4_T_IQ1_M) return dot_iq1_m((const uint8_t *)row, x, n);
    }
    float tmp[QK_K];
    q4_type_info info;
    if (q4_type_get(type, &info) != 0) return 0;
    uint64_t nb = (n + info.block_elems - 1) / info.block_elems;
    const uint8_t *p = (const uint8_t *)row;
    if (!q4_dot_serial_mode() && (info.block_elems % 16) == 0 &&
        info.block_elems <= QK_K) {
        /* Same element->lane order as q4_dot_f32_canon over the whole
         * row: every full block is a multiple of 16, so per-block
         * accumulation equals whole-row accumulation; only the final
         * (partial) block can leave a tail, which is the global tail. */
        float32x4_t acc[4] = { vdupq_n_f32(0), vdupq_n_f32(0),
                               vdupq_n_f32(0), vdupq_n_f32(0) };
        float tw[16], tx[16];
        uint64_t ntail = 0, off = 0;
        for (uint64_t b = 0; b < nb; b++) {
            uint64_t cnt = n - off;
            if (cnt > info.block_elems) cnt = info.block_elems;
            q4_dequant_row(type, p, tmp, info.block_elems);
            uint64_t c16 = cnt & ~(uint64_t)15;
            dot16_acc(acc, tmp, x + off, c16);
            for (uint64_t j = c16; j < cnt; j++) { tw[ntail] = tmp[j]; tx[ntail++] = x[off + j]; }
            off += cnt;
            p += info.block_bytes;
        }
        return canon_tail(dot16_reduce(acc), tw, tx, ntail);
    }
    float s = 0;
    uint64_t off = 0;
    for (uint64_t b = 0; b < nb; b++) {
        uint64_t cnt = n - off;
        if (cnt > info.block_elems) cnt = info.block_elems;
        q4_dequant_row(type, p, tmp, info.block_elems);
        for (uint64_t j = 0; j < cnt; j++) s += tmp[j] * x[off + j];
        off += cnt;
        p += info.block_bytes;
    }
    return s;
}

/* bf16 hi/lo split: hi = rne_bf16(x), lo = rne_bf16(x - hi) (x - hi is
 * exact in f32); hi + lo carries ~16 mantissa bits. */
void q4_f32_to_bf16x2(const float *x, uint16_t *hi, uint16_t *lo, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, &x[i], 4);
        uint32_t h = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
        float hf; memcpy(&hf, &h, 4);
        float r = x[i] - hf;
        uint32_t v; memcpy(&v, &r, 4);
        v += 0x7FFFu + ((v >> 16) & 1u);
        hi[i] = (uint16_t)(h >> 16);
        lo[i] = (uint16_t)(v >> 16);
    }
}

__attribute__((target("bf16")))
void q4_f32_to_bf16(const float *x, uint16_t *out, uint64_t n) {
    uint64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        bfloat16x8_t v = vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(vld1q_f32(x + i)),
                                             vld1q_f32(x + i + 4));
        vst1q_bf16((bfloat16_t *)(out + i), v);
    }
    for (; i < n; i++) {
        uint32_t u;
        memcpy(&u, &x[i], 4);
        u += 0x7FFFu + ((u >> 16) & 1u); /* round-to-nearest-even to bf16 */
        out[i] = (uint16_t)(u >> 16);
    }
}

/* bf16 weights x bf16 activations, 8 elements per vbfdotq_f32 (f32 lane
 * accumulation), scalar f32 tail. 4x unrolled accumulators hide 3-4 cycle
 * vbfdotq_f32 latency. */
__attribute__((target("bf16")))
float q4_dot_row_bf16(const void *row, const uint16_t *xb, uint64_t n) {
    const uint8_t *p = (const uint8_t *)row;
    const uint8_t *x = (const uint8_t *)xb;
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
    uint64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        a0 = vbfdotq_f32(a0, vld1q_bf16((const bfloat16_t *)(p + 2 * i)),      vld1q_bf16((const bfloat16_t *)(x + 2 * i)));
        a1 = vbfdotq_f32(a1, vld1q_bf16((const bfloat16_t *)(p + 2 * i + 16)), vld1q_bf16((const bfloat16_t *)(x + 2 * i + 16)));
        a2 = vbfdotq_f32(a2, vld1q_bf16((const bfloat16_t *)(p + 2 * i + 32)), vld1q_bf16((const bfloat16_t *)(x + 2 * i + 32)));
        a3 = vbfdotq_f32(a3, vld1q_bf16((const bfloat16_t *)(p + 2 * i + 48)), vld1q_bf16((const bfloat16_t *)(x + 2 * i + 48)));
    }
    float32x4_t acc = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
    for (; i + 8 <= n; i += 8) {
        bfloat16x8_t w = vld1q_bf16((const bfloat16_t *)(p + 2 * i));
        bfloat16x8_t xv = vld1q_bf16((const bfloat16_t *)(x + 2 * i));
        acc = vbfdotq_f32(acc, w, xv);
    }
    float s = vaddvq_f32(acc);
    for (; i < n; i++)
        s += bf16_to_f32(ld16(p + 2 * i)) * bf16_to_f32(ld16(x + 2 * i));
    return s;
}

__attribute__((target("bf16")))
void q4_dot_row_bf16_t2(const void *row, const uint16_t *xb0, const uint16_t *xb1,
                        uint64_t n, float *o0, float *o1) {
    const uint8_t *p = (const uint8_t *)row;
    const uint8_t *x0p = (const uint8_t *)xb0, *x1p = (const uint8_t *)xb1;
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, b0 = a0, b1 = a0;
    uint64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        bfloat16x8_t w0 = vld1q_bf16((const bfloat16_t *)(p + 2 * i));
        bfloat16x8_t w1 = vld1q_bf16((const bfloat16_t *)(p + 2 * i + 16));
        a0 = vbfdotq_f32(a0, w0, vld1q_bf16((const bfloat16_t *)(x0p + 2 * i)));
        a1 = vbfdotq_f32(a1, w0, vld1q_bf16((const bfloat16_t *)(x1p + 2 * i)));
        b0 = vbfdotq_f32(b0, w1, vld1q_bf16((const bfloat16_t *)(x0p + 2 * i + 16)));
        b1 = vbfdotq_f32(b1, w1, vld1q_bf16((const bfloat16_t *)(x1p + 2 * i + 16)));
    }
    a0 = vaddq_f32(a0, b0); a1 = vaddq_f32(a1, b1);
    for (; i + 8 <= n; i += 8) {
        bfloat16x8_t w = vld1q_bf16((const bfloat16_t *)(p + 2 * i));
        bfloat16x8_t x0 = vld1q_bf16((const bfloat16_t *)(x0p + 2 * i));
        bfloat16x8_t x1 = vld1q_bf16((const bfloat16_t *)(x1p + 2 * i));
        a0 = vbfdotq_f32(a0, w, x0);
        a1 = vbfdotq_f32(a1, w, x1);
    }
    float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1);
    for (; i < n; i++) {
        float wf = bf16_to_f32(ld16(p + 2 * i));
        s0 += wf * bf16_to_f32(ld16(x0p + 2 * i));
        s1 += wf * bf16_to_f32(ld16(x1p + 2 * i));
    }
    *o0 = s0;
    *o1 = s1;
}

__attribute__((target("bf16")))
void q4_dot_row_bf16_t2x2(const void *row, const uint16_t *xb0, const uint16_t *xl0,
                          const uint16_t *xb1, const uint16_t *xl1,
                          uint64_t n, float *o0, float *o1) {
    const uint8_t *p = (const uint8_t *)row;
    float32x4_t a0 = vdupq_n_f32(0.0f), al0 = vdupq_n_f32(0.0f);
    float32x4_t a1 = vdupq_n_f32(0.0f), al1 = vdupq_n_f32(0.0f);
    uint64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        bfloat16x8_t w = vld1q_bf16((const bfloat16_t *)(p + 2 * i));
        bfloat16x8_t x0 = vld1q_bf16((const bfloat16_t *)((const uint8_t *)xb0 + 2 * i));
        bfloat16x8_t l0 = vld1q_bf16((const bfloat16_t *)((const uint8_t *)xl0 + 2 * i));
        bfloat16x8_t x1 = vld1q_bf16((const bfloat16_t *)((const uint8_t *)xb1 + 2 * i));
        bfloat16x8_t l1 = vld1q_bf16((const bfloat16_t *)((const uint8_t *)xl1 + 2 * i));
        a0  = vbfdotq_f32(a0,  w, x0);
        al0 = vbfdotq_f32(al0, w, l0);
        a1  = vbfdotq_f32(a1,  w, x1);
        al1 = vbfdotq_f32(al1, w, l1);
    }
    float s0 = vaddvq_f32(a0), sl0 = vaddvq_f32(al0);
    float s1 = vaddvq_f32(a1), sl1 = vaddvq_f32(al1);
    for (; i < n; i++) {
        float wf = bf16_to_f32(ld16(p + 2 * i));
        s0  += wf * bf16_to_f32(ld16((const uint8_t *)xb0 + 2 * i));
        sl0 += wf * bf16_to_f32(ld16((const uint8_t *)xl0 + 2 * i));
        s1  += wf * bf16_to_f32(ld16((const uint8_t *)xb1 + 2 * i));
        sl1 += wf * bf16_to_f32(ld16((const uint8_t *)xl1 + 2 * i));
    }
    *o0 = s0 + sl0;
    *o1 = s1 + sl1;
}

/* Per-32-block activation quantization for the P5 int8 path: scale =
 * amax/127, round-to-nearest (same scheme qmat.c uses for its Q8_0 GEMM).
 * n must be a multiple of 32. */
void q4_quant_row_i8(const float *x, int8_t *xq, float *sx, uint64_t n) {
    uint64_t nb = n / 32;
    for (uint64_t b = 0; b < nb; b++) {
        const float *xb = x + b * 32;
        float32x4_t m0 = vdupq_n_f32(0), m1 = m0, m2 = m0, m3 = m0;
        for (int i = 0; i < 32; i += 16) {
            m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(xb + i)));
            m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(xb + i + 4)));
            m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(xb + i + 8)));
            m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(xb + i + 12)));
        }
        float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        float s = amax / 127.0f;
        sx[b] = s;
        float is = s > 0.0f ? 1.0f / s : 0.0f;
        float32x4_t iv = vdupq_n_f32(is);
        for (int i = 0; i < 32; i += 8) {
            int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i), iv));
            int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 4), iv));
            int16x8_t h = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            vst1_s8(xq + b * 32 + i, vqmovn_s16(h));
        }
    }
}

/* Exact f32 sums per 32-element block: the IQ1_S delta-correction term
 * stays quantization-free. n must be a multiple of 32. */
void q4_block_sums_f32(const float *x, float *sums, uint64_t n) {
    uint64_t nb = n / 32;
    for (uint64_t b = 0; b < nb; b++) {
        const float *xb = x + b * 32;
        float32x4_t a = vdupq_n_f32(0);
        for (int i = 0; i < 32; i += 4) a = vaddq_f32(a, vld1q_f32(xb + i));
        sums[b] = vaddvq_f32(a);
    }
}

/* P5: IQ1_S dot with int8 activations via NEON SDOT. The ternary weights
 * {-1,0,1} are exact int8; activations are pre-quantized per 32-element
 * block (q4_quant_row_i8); the delta correction uses exact f32 block sums
 * (q4_block_sums_f32). Decomposition per 32-element ib (dl, delta are
 * constant within an ib):
 *   sum_j dl*(g_j+delta)*x_j = dl*sum(g*xq)*sx_ib + dl*delta*sum_f32(x)_ib
 * The int32 accumulation is exact; activation quantization is the only
 * error source, and only inside the ternary term. Gated FOLD8_IQ1_INT8. */
float q4_dot_row_iq1_s_int8(const uint8_t *p, const int8_t *xq,
                            const float *sx, const float *bs, uint64_t n) {
    uint64_t nb = n / QK_K;
    float s = 0.0f;
    for (uint64_t i = 0; i < nb; i++, p += 50, xq += QK_K, sx += 8, bs += 8) {
        float d = fp16_to_f32(ld16(p));
        const uint8_t *qs = p + 2;
        const uint8_t *qh = p + 34;
        const int8_t *xib = xq;
        for (int ib = 0; ib < 8; ib++, xib += 32) {
            uint16_t h = ld16(qh + 2 * ib);
            float dl = d * (float)(2 * ((h >> 12) & 7) + 1);
            float delta = (h & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
            int32x4_t acc = vdupq_n_s32(0);
            for (int l = 0; l < 4; l += 2) {
                unsigned idx0 = (unsigned)qs[4 * ib + l] |
                                (((h >> (3 * l)) & 7) << 8);
                unsigned idx1 = (unsigned)qs[4 * ib + l + 1] |
                                (((h >> (3 * (l + 1))) & 7) << 8);
                int8x8_t r0 = vld1_s8(iq1s_grid_bytes[idx0]);
                int8x8_t r1 = vld1_s8(iq1s_grid_bytes[idx1]);
                acc = vdotq_s32(acc, vcombine_s8(r0, r1), vld1q_s8(xib + l * 8));
            }
            s += (float)vaddvq_s32(acc) * (dl * sx[ib]);
            s += dl * delta * bs[ib];
        }
    }
    return s;
}

/* 4c: IQ1_S dot with int16-equivalent hi/lo int8 activations (same
 * decomposition as P5, but x = dy*(128*xh + xl) with |xh| <= 127,
 * |xl| <= 64 from q4_quant_row_q8k_i16). The ternary term becomes
 * dy*(128*dot(g,xh) + dot(g,xl)); the delta correction stays exact f32.
 * Two vdots per 8 elements - still cheaper than any float HVX/NEON path. */
float q4_dot_row_iq1_s_i16(const uint8_t *p, const int8_t *xh,
                           const int8_t *xl, const float *dy,
                           const float *bs, uint64_t n) {
    uint64_t nb = n / QK_K;
    float s = 0.0f;
    for (uint64_t i = 0; i < nb; i++, p += 50, xh += QK_K, xl += QK_K,
             dy += 8, bs += 8) {
        float d = fp16_to_f32(ld16(p));
        const uint8_t *qs = p + 2;
        const uint8_t *qh = p + 34;
        for (int ib = 0; ib < 8; ib++) {
            uint16_t h = ld16(qh + 2 * ib);
            float dl = d * (float)(2 * ((h >> 12) & 7) + 1);
            float delta = (h & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
            int32x4_t ah = vdupq_n_s32(0);
            int32x4_t al = vdupq_n_s32(0);
            for (int l = 0; l < 4; l += 2) {
                unsigned idx0 = (unsigned)qs[4 * ib + l] |
                                (((h >> (3 * l)) & 7) << 8);
                unsigned idx1 = (unsigned)qs[4 * ib + l + 1] |
                                (((h >> (3 * (l + 1))) & 7) << 8);
                int8x8_t r0 = vld1_s8(iq1s_grid_bytes[idx0]);
                int8x8_t r1 = vld1_s8(iq1s_grid_bytes[idx1]);
                int8x16_t wv = vcombine_s8(r0, r1);
                ah = vdotq_s32(ah, wv, vld1q_s8(xh + ib * 32 + l * 8));
                al = vdotq_s32(al, wv, vld1q_s8(xl + ib * 32 + l * 8));
            }
            s += dl * dy[ib] * (128.0f * (float)vaddvq_s32(ah)
                               + (float)vaddvq_s32(al));
            s += dl * delta * bs[ib];
        }
    }
    return s;
}

/* IQ1_S x int16 hi/lo via SMMLA, two rows per call (FOLD8_IQ1_INT8=3,
 * 2026-12-19). xhl = q4_quant_row_q8k_hl layout ([xh 8B | xl 8B] per 8).
 * Each 8-weight grid lookup of row 0 and row 1 forms one B operand
 * directly (vcombine), so one smmla = {xh.g0, xh.g1, xl.g0, xl.g1}.
 * Rows never share lanes: a lone row (w1 == w0) matches its paired value. */
void q4_dot_2row_iq1_s_hl(const uint8_t *w0, const uint8_t *w1,
                          const int8_t *xhl, const float *dy, const float *bs,
                          uint64_t n, float *out) {
    uint64_t nb = n / QK_K;
    float32x4_t sv = vdupq_n_f32(0);
    float sd0 = 0.0f, sd1 = 0.0f;
    for (uint64_t i = 0; i < nb; i++, w0 += 50, w1 += 50, xhl += 2 * QK_K,
             dy += 8, bs += 8) {
        float d0 = fp16_to_f32(ld16(w0)), d1 = fp16_to_f32(ld16(w1));
        const uint8_t *qs0 = w0 + 2, *qs1 = w1 + 2;
        const uint8_t *qh0 = w0 + 34, *qh1 = w1 + 34;
        for (int ib = 0; ib < 8; ib += 2) {
            int32x4_t acc[2];
            float dl0[2], dl1[2];
            for (int u = 0; u < 2; u++) {
                int b = ib + u;
                uint16_t h0 = ld16(qh0 + 2 * b), h1 = ld16(qh1 + 2 * b);
                unsigned s0 = h0 >> 12, s1 = h1 >> 12;
                dl0[u] = d0 * iq1s_sc16[s0];
                dl1[u] = d1 * iq1s_sc16[s1];
                sd0 += (d0 * iq1s_dl16[s0]) * bs[b];
                sd1 += (d1 * iq1s_dl16[s1]) * bs[b];
                uint32_t q0 = ld32(qs0 + 4 * b), q1 = ld32(qs1 + 4 * b);
                const int8_t *xa = xhl + 64 * b;
                /* Two independent SMMLA accumulators hide 4-cycle pipeline latency. */
                unsigned i00 = (q0 & 0xffu) | ((h0 & 7u) << 8);
                unsigned i10 = (q1 & 0xffu) | ((h1 & 7u) << 8);
                unsigned i01 = ((q0 >> 8) & 0xffu) | (((h0 >> 3) & 7u) << 8);
                unsigned i11 = ((q1 >> 8) & 0xffu) | (((h1 >> 3) & 7u) << 8);
                unsigned i02 = ((q0 >> 16) & 0xffu) | (((h0 >> 6) & 7u) << 8);
                unsigned i12 = ((q1 >> 16) & 0xffu) | (((h1 >> 6) & 7u) << 8);
                unsigned i03 = ((q0 >> 24) & 0xffu) | (((h0 >> 9) & 7u) << 8);
                unsigned i13 = ((q1 >> 24) & 0xffu) | (((h1 >> 9) & 7u) << 8);
                int8x16_t wv0 = vcombine_s8(vld1_s8(iq1s_grid_bytes[i00]), vld1_s8(iq1s_grid_bytes[i10]));
                int8x16_t wv1 = vcombine_s8(vld1_s8(iq1s_grid_bytes[i01]), vld1_s8(iq1s_grid_bytes[i11]));
                int8x16_t wv2 = vcombine_s8(vld1_s8(iq1s_grid_bytes[i02]), vld1_s8(iq1s_grid_bytes[i12]));
                int8x16_t wv3 = vcombine_s8(vld1_s8(iq1s_grid_bytes[i03]), vld1_s8(iq1s_grid_bytes[i13]));
                int32x4_t a0 = vmmlaq_s32(vdupq_n_s32(0), vld1q_s8(xa), wv0);
                int32x4_t a1 = vmmlaq_s32(vdupq_n_s32(0), vld1q_s8(xa + 16), wv1);
                a0 = vmmlaq_s32(a0, vld1q_s8(xa + 32), wv2);
                a1 = vmmlaq_s32(a1, vld1q_s8(xa + 48), wv3);
                acc[u] = vaddq_s32(a0, a1);
            }
            int32x4_t t = vcombine_s32(vget_low_s32(acc[0]), vget_low_s32(acc[1]));
            int32x4_t v = vcombine_s32(vget_high_s32(acc[0]), vget_high_s32(acc[1]));
            int32x4_t c = vaddq_s32(vshlq_n_s32(t, 7), v);
            float s4[4] = { dl0[0] * dy[ib], dl1[0] * dy[ib],
                            dl0[1] * dy[ib + 1], dl1[1] * dy[ib + 1] };
            sv = vfmaq_f32(sv, vcvtq_f32_s32(c), vld1q_f32(s4));
        }
    }
    out[0] = (vgetq_lane_f32(sv, 0) + vgetq_lane_f32(sv, 2)) + sd0;
    out[1] = (vgetq_lane_f32(sv, 1) + vgetq_lane_f32(sv, 3)) + sd1;
}

/* IQ2_XXS / IQ2_XS x int16 hi/lo via SMMLA, two rows per call
 * (FOLD8_IQ2_HL=1, 2026-12-19). Grid bytes (<= 43) get their signs from
 * the 1 KB iq2_signs_s8 (+1/-1) LUT via vmulq_s8; both rows' 8 weights
 * form one 16-byte B operand. |c| <= 32*43*127*128 + 32*43*64 < 2^31. */
static inline int8x16_t iq2_signed16(const uint8_t *g0, const uint8_t *g1,
                                     unsigned si0, unsigned si1) {
    int8x16_t g = vreinterpretq_s8_u8(vcombine_u8(vld1_u8(g0), vld1_u8(g1)));
    int8x16_t s = vcombine_s8(vld1_s8(iq2_signs_s8[si0]), vld1_s8(iq2_signs_s8[si1]));
    return vmulq_s8(g, s);
}

static const float iq2_sc16[16] = {
    0.125f, 0.375f, 0.625f, 0.875f, 1.125f, 1.375f, 1.625f, 1.875f,
    2.125f, 2.375f, 2.625f, 2.875f, 3.125f, 3.375f, 3.625f, 3.875f
};

void q4_dot_2row_iq2_xxs_hl(const uint8_t *w0, const uint8_t *w1,
                            const int8_t *xhl, const float *dy, const float *bs,
                            uint64_t n, float *out) {
    (void) bs;
    uint64_t nb = n / QK_K;
    float32x4_t sv = vdupq_n_f32(0);
    for (uint64_t i = 0; i < nb; i++, w0 += 66, w1 += 66, xhl += 2 * QK_K, dy += 8) {
        float d0 = fp16_to_f32(ld16(w0)), d1 = fp16_to_f32(ld16(w1));
        const uint8_t *q0 = w0 + 2, *q1 = w1 + 2;
        for (int ib = 0; ib < 8; ib += 2) {
            int32x4_t acc[2];
            float db0[2], db1[2];
            for (int u = 0; u < 2; u++) {
                int b = ib + u;
                const uint8_t *a0 = q0 + 8 * b, *a1 = q1 + 8 * b;
                uint32_t x0 = ld32(a0 + 4), x1 = ld32(a1 + 4);
                db0[u] = d0 * iq2_sc16[x0 >> 28];
                db1[u] = d1 * iq2_sc16[x1 >> 28];
                const int8_t *xa = xhl + 64 * b;
                int8x16_t wv0 = iq2_signed16(iq2xxs_grid_bytes[a0[0]], iq2xxs_grid_bytes[a1[0]], x0 & 127u, x1 & 127u);
                int8x16_t wv1 = iq2_signed16(iq2xxs_grid_bytes[a0[1]], iq2xxs_grid_bytes[a1[1]], (x0 >> 7) & 127u, (x1 >> 7) & 127u);
                int8x16_t wv2 = iq2_signed16(iq2xxs_grid_bytes[a0[2]], iq2xxs_grid_bytes[a1[2]], (x0 >> 14) & 127u, (x1 >> 14) & 127u);
                int8x16_t wv3 = iq2_signed16(iq2xxs_grid_bytes[a0[3]], iq2xxs_grid_bytes[a1[3]], (x0 >> 21) & 127u, (x1 >> 21) & 127u);
                int32x4_t ac0 = vmmlaq_s32(vdupq_n_s32(0), vld1q_s8(xa), wv0);
                int32x4_t ac1 = vmmlaq_s32(vdupq_n_s32(0), vld1q_s8(xa + 16), wv1);
                ac0 = vmmlaq_s32(ac0, vld1q_s8(xa + 32), wv2);
                ac1 = vmmlaq_s32(ac1, vld1q_s8(xa + 48), wv3);
                acc[u] = vaddq_s32(ac0, ac1);
            }
            int32x4_t t = vcombine_s32(vget_low_s32(acc[0]), vget_low_s32(acc[1]));
            int32x4_t v = vcombine_s32(vget_high_s32(acc[0]), vget_high_s32(acc[1]));
            int32x4_t c = vaddq_s32(vshlq_n_s32(t, 7), v);
            float s4[4] = { db0[0] * dy[ib], db1[0] * dy[ib],
                            db0[1] * dy[ib + 1], db1[1] * dy[ib + 1] };
            sv = vfmaq_f32(sv, vcvtq_f32_s32(c), vld1q_f32(s4));
        }
    }
    out[0] = vgetq_lane_f32(sv, 0) + vgetq_lane_f32(sv, 2);
    out[1] = vgetq_lane_f32(sv, 1) + vgetq_lane_f32(sv, 3);
}

void q4_dot_2row_iq2_xs_hl(const uint8_t *w0, const uint8_t *w1,
                           const int8_t *xhl, const float *dy, const float *bs,
                           uint64_t n, float *out) {
    (void) bs;
    uint64_t nb = n / QK_K;
    float32x4_t sv = vdupq_n_f32(0);
    for (uint64_t i = 0; i < nb; i++, w0 += 74, w1 += 74, xhl += 2 * QK_K, dy += 8) {
        float d0 = fp16_to_f32(ld16(w0)), d1 = fp16_to_f32(ld16(w1));
        const uint8_t *q0 = w0 + 2, *q1 = w1 + 2;
        const uint8_t *sc0 = w0 + 66, *sc1 = w1 + 66;
        for (int ib = 0; ib < 8; ib++) {
            int32x4_t acc[2];
            const int8_t *xa = xhl + 64 * ib;
            for (int hh = 0; hh < 2; hh++) {
                int32x4_t a = vdupq_n_s32(0);
                for (int l = 2 * hh; l < 2 * hh + 2; l++) {
                    uint16_t e0 = ld16(q0 + 8 * ib + 2 * l), e1 = ld16(q1 + 8 * ib + 2 * l);
                    int8x16_t wv = iq2_signed16(iq2xs_grid_bytes[e0 & 511], iq2xs_grid_bytes[e1 & 511],
                                                e0 >> 9, e1 >> 9);
                    a = vmmlaq_s32(a, vld1q_s8(xa + 16 * l), wv);
                }
                acc[hh] = a;
            }
            int32x4_t t = vcombine_s32(vget_low_s32(acc[0]), vget_low_s32(acc[1]));
            int32x4_t v = vcombine_s32(vget_high_s32(acc[0]), vget_high_s32(acc[1]));
            int32x4_t c = vaddq_s32(vshlq_n_s32(t, 7), v);
            float s4[4] = { d0 * iq2_sc16[sc0[ib] & 15] * dy[ib],
                            d1 * iq2_sc16[sc1[ib] & 15] * dy[ib],
                            d0 * iq2_sc16[sc0[ib] >> 4] * dy[ib],
                            d1 * iq2_sc16[sc1[ib] >> 4] * dy[ib] };
            sv = vfmaq_f32(sv, vcvtq_f32_s32(c), vld1q_f32(s4));
        }
    }
    out[0] = vgetq_lane_f32(sv, 0) + vgetq_lane_f32(sv, 2);
    out[1] = vgetq_lane_f32(sv, 1) + vgetq_lane_f32(sv, 3);
}

/* Multi-token (gathered) forms of the three expert hl kernels: weight
 * operands (grid lookups, sign expansion, B-operand packing) and row
 * scales are built once per row pair per block and reused for NT <= 4
 * tokens given by pointer (xs[t], dys[t], bss[t] point at each token's
 * row start). Per-token arithmetic matches the single-token kernels
 * expression for expression, so results are bit-identical per token. */
static inline __attribute__((always_inline)) void
iq1_hl_mt(const int NT, const uint8_t *w0, const uint8_t *w1,
          const int8_t *const *xs, const float *const *dys, const float *const *bss,
          uint64_t n, float *out) {
    uint64_t nb = n / QK_K;
    float32x4_t sv[4];
    float sd0[4], sd1[4];
    for (int t = 0; t < NT; t++) { sv[t] = vdupq_n_f32(0); sd0[t] = 0.0f; sd1[t] = 0.0f; }
    for (uint64_t i = 0; i < nb; i++, w0 += 50, w1 += 50) {
        float d0 = fp16_to_f32(ld16(w0)), d1 = fp16_to_f32(ld16(w1));
        const uint8_t *qs0 = w0 + 2, *qs1 = w1 + 2;
        const uint8_t *qh0 = w0 + 34, *qh1 = w1 + 34;
        for (int ib = 0; ib < 8; ib += 2) {
            int8x16_t wv[2][4];
            float dl0[2], dl1[2], de0[2], de1[2];
            for (int u = 0; u < 2; u++) {
                int b = ib + u;
                uint16_t h0 = ld16(qh0 + 2 * b), h1 = ld16(qh1 + 2 * b);
                unsigned s0 = h0 >> 12, s1 = h1 >> 12;
                dl0[u] = d0 * iq1s_sc16[s0];
                dl1[u] = d1 * iq1s_sc16[s1];
                de0[u] = d0 * iq1s_dl16[s0];
                de1[u] = d1 * iq1s_dl16[s1];
                uint32_t q0 = ld32(qs0 + 4 * b), q1 = ld32(qs1 + 4 * b);
                for (int l = 0; l < 4; l++) {
                    unsigned i0 = ((q0 >> (8 * l)) & 0xffu) | (((h0 >> (3 * l)) & 7u) << 8);
                    unsigned i1 = ((q1 >> (8 * l)) & 0xffu) | (((h1 >> (3 * l)) & 7u) << 8);
                    wv[u][l] = vcombine_s8(vld1_s8(iq1s_grid_bytes[i0]),
                                           vld1_s8(iq1s_grid_bytes[i1]));
                }
            }
            for (int t = 0; t < NT; t++) {
                const float *bs = bss[t] + i * 8, *dy = dys[t] + i * 8;
                const int8_t *xhl = xs[t] + i * 2 * QK_K;
                int32x4_t acc[2];
                for (int u = 0; u < 2; u++) {
                    int b = ib + u;
                    sd0[t] += de0[u] * bs[b];
                    sd1[t] += de1[u] * bs[b];
                    const int8_t *xa = xhl + 64 * b;
                    int32x4_t a0 = vmmlaq_s32(vdupq_n_s32(0), vld1q_s8(xa), wv[u][0]);
                    int32x4_t a1 = vmmlaq_s32(vdupq_n_s32(0), vld1q_s8(xa + 16), wv[u][1]);
                    a0 = vmmlaq_s32(a0, vld1q_s8(xa + 32), wv[u][2]);
                    a1 = vmmlaq_s32(a1, vld1q_s8(xa + 48), wv[u][3]);
                    acc[u] = vaddq_s32(a0, a1);
                }
                int32x4_t tt = vcombine_s32(vget_low_s32(acc[0]), vget_low_s32(acc[1]));
                int32x4_t vv = vcombine_s32(vget_high_s32(acc[0]), vget_high_s32(acc[1]));
                int32x4_t c = vaddq_s32(vshlq_n_s32(tt, 7), vv);
                float s4[4] = { dl0[0] * dy[ib], dl1[0] * dy[ib],
                                dl0[1] * dy[ib + 1], dl1[1] * dy[ib + 1] };
                sv[t] = vfmaq_f32(sv[t], vcvtq_f32_s32(c), vld1q_f32(s4));
            }
        }
    }
    for (int t = 0; t < NT; t++) {
        out[2 * t]     = (vgetq_lane_f32(sv[t], 0) + vgetq_lane_f32(sv[t], 2)) + sd0[t];
        out[2 * t + 1] = (vgetq_lane_f32(sv[t], 1) + vgetq_lane_f32(sv[t], 3)) + sd1[t];
    }
}

static inline __attribute__((always_inline)) void
iq2xxs_hl_mt(const int NT, const uint8_t *w0, const uint8_t *w1,
             const int8_t *const *xs, const float *const *dys,
             uint64_t n, float *out) {
    uint64_t nb = n / QK_K;
    float32x4_t sv[4];
    for (int t = 0; t < NT; t++) sv[t] = vdupq_n_f32(0);
    for (uint64_t i = 0; i < nb; i++, w0 += 66, w1 += 66) {
        float d0 = fp16_to_f32(ld16(w0)), d1 = fp16_to_f32(ld16(w1));
        const uint8_t *q0 = w0 + 2, *q1 = w1 + 2;
        for (int ib = 0; ib < 8; ib += 2) {
            int8x16_t wv[2][4];
            float db0[2], db1[2];
            for (int u = 0; u < 2; u++) {
                int b = ib + u;
                const uint8_t *a0 = q0 + 8 * b, *a1 = q1 + 8 * b;
                uint32_t x0 = ld32(a0 + 4), x1 = ld32(a1 + 4);
                db0[u] = d0 * iq2_sc16[x0 >> 28];
                db1[u] = d1 * iq2_sc16[x1 >> 28];
                for (int l = 0; l < 4; l++)
                    wv[u][l] = iq2_signed16(iq2xxs_grid_bytes[a0[l]], iq2xxs_grid_bytes[a1[l]],
                                            (x0 >> (7 * l)) & 127u,
                                            (x1 >> (7 * l)) & 127u);
            }
            for (int t = 0; t < NT; t++) {
                const float *dy = dys[t] + i * 8;
                const int8_t *xhl = xs[t] + i * 2 * QK_K;
                int32x4_t acc[2];
                for (int u = 0; u < 2; u++) {
                    const int8_t *xa = xhl + 64 * (ib + u);
                    int32x4_t a0 = vmmlaq_s32(vdupq_n_s32(0), vld1q_s8(xa), wv[u][0]);
                    int32x4_t a1 = vmmlaq_s32(vdupq_n_s32(0), vld1q_s8(xa + 16), wv[u][1]);
                    a0 = vmmlaq_s32(a0, vld1q_s8(xa + 32), wv[u][2]);
                    a1 = vmmlaq_s32(a1, vld1q_s8(xa + 48), wv[u][3]);
                    acc[u] = vaddq_s32(a0, a1);
                }
                int32x4_t tt = vcombine_s32(vget_low_s32(acc[0]), vget_low_s32(acc[1]));
                int32x4_t vv = vcombine_s32(vget_high_s32(acc[0]), vget_high_s32(acc[1]));
                int32x4_t c = vaddq_s32(vshlq_n_s32(tt, 7), vv);
                float s4[4] = { db0[0] * dy[ib], db1[0] * dy[ib],
                                db0[1] * dy[ib + 1], db1[1] * dy[ib + 1] };
                sv[t] = vfmaq_f32(sv[t], vcvtq_f32_s32(c), vld1q_f32(s4));
            }
        }
    }
    for (int t = 0; t < NT; t++) {
        out[2 * t]     = vgetq_lane_f32(sv[t], 0) + vgetq_lane_f32(sv[t], 2);
        out[2 * t + 1] = vgetq_lane_f32(sv[t], 1) + vgetq_lane_f32(sv[t], 3);
    }
}

static inline __attribute__((always_inline)) void
iq2xs_hl_mt(const int NT, const uint8_t *w0, const uint8_t *w1,
            const int8_t *const *xs, const float *const *dys,
            uint64_t n, float *out) {
    uint64_t nb = n / QK_K;
    float32x4_t sv[4];
    for (int t = 0; t < NT; t++) sv[t] = vdupq_n_f32(0);
    for (uint64_t i = 0; i < nb; i++, w0 += 74, w1 += 74) {
        float d0 = fp16_to_f32(ld16(w0)), d1 = fp16_to_f32(ld16(w1));
        const uint8_t *q0 = w0 + 2, *q1 = w1 + 2;
        const uint8_t *sc0 = w0 + 66, *sc1 = w1 + 66;
        for (int ib = 0; ib < 8; ib++) {
            int8x16_t wv[4];
            for (int l = 0; l < 4; l++) {
                uint16_t e0 = ld16(q0 + 8 * ib + 2 * l), e1 = ld16(q1 + 8 * ib + 2 * l);
                wv[l] = iq2_signed16(iq2xs_grid_bytes[e0 & 511], iq2xs_grid_bytes[e1 & 511],
                                     e0 >> 9, e1 >> 9);
            }
            float k00 = d0 * iq2_sc16[sc0[ib] & 15];
            float k10 = d1 * iq2_sc16[sc1[ib] & 15];
            float k01 = d0 * iq2_sc16[sc0[ib] >> 4];
            float k11 = d1 * iq2_sc16[sc1[ib] >> 4];
            for (int t = 0; t < NT; t++) {
                const float *dy = dys[t] + i * 8;
                const int8_t *xa = xs[t] + i * 2 * QK_K + 64 * ib;
                int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
                a0 = vmmlaq_s32(a0, vld1q_s8(xa), wv[0]);
                a0 = vmmlaq_s32(a0, vld1q_s8(xa + 16), wv[1]);
                a1 = vmmlaq_s32(a1, vld1q_s8(xa + 32), wv[2]);
                a1 = vmmlaq_s32(a1, vld1q_s8(xa + 48), wv[3]);
                int32x4_t tt = vcombine_s32(vget_low_s32(a0), vget_low_s32(a1));
                int32x4_t vv = vcombine_s32(vget_high_s32(a0), vget_high_s32(a1));
                int32x4_t c = vaddq_s32(vshlq_n_s32(tt, 7), vv);
                float s4[4] = { k00 * dy[ib], k10 * dy[ib], k01 * dy[ib], k11 * dy[ib] };
                sv[t] = vfmaq_f32(sv[t], vcvtq_f32_s32(c), vld1q_f32(s4));
            }
        }
    }
    for (int t = 0; t < NT; t++) {
        out[2 * t]     = vgetq_lane_f32(sv[t], 0) + vgetq_lane_f32(sv[t], 2);
        out[2 * t + 1] = vgetq_lane_f32(sv[t], 1) + vgetq_lane_f32(sv[t], 3);
    }
}

#define Q4_MT_DISPATCH(CALL) switch (nt) { \
    case 4: CALL(4); break; case 3: CALL(3); break; \
    case 2: CALL(2); break; default: CALL(1); break; }

void q4_dot_2row_iq1_s_hl_mt(const uint8_t *w0, const uint8_t *w1,
                             const int8_t *const *xs, const float *const *dys,
                             const float *const *bss, uint64_t n, int nt, float *out) {
#define C1(K) iq1_hl_mt(K, w0, w1, xs, dys, bss, n, out)
    Q4_MT_DISPATCH(C1)
#undef C1
}
void q4_dot_2row_iq2_xxs_hl_mt(const uint8_t *w0, const uint8_t *w1,
                               const int8_t *const *xs, const float *const *dys,
                               const float *const *bss, uint64_t n, int nt, float *out) {
    (void) bss;
#define C2(K) iq2xxs_hl_mt(K, w0, w1, xs, dys, n, out)
    Q4_MT_DISPATCH(C2)
#undef C2
}
void q4_dot_2row_iq2_xs_hl_mt(const uint8_t *w0, const uint8_t *w1,
                              const int8_t *const *xs, const float *const *dys,
                              const float *const *bss, uint64_t n, int nt, float *out) {
    (void) bss;
#define C3(K) iq2xs_hl_mt(K, w0, w1, xs, dys, n, out)
    Q4_MT_DISPATCH(C3)
#undef C3
}

/* ---- 5d: Q4_K/Q5_K x Q8_K-style int8 SDOT dots (NEON vdotq_s32) --------
 * Math (ggml superblock scale/min, bit layouts matched to deq_q4_k /
 * deq_q5_k): per 32-weight group g, y_j = (d*s_g)*q_j - (dmin*m_g), so
 *   dot(y, x) = sum_g [ d*s_g*dy_g*SDOT(q_g, xq_g) - dmin*m_g*bs_g ]
 * with xq = per-32-block int8 quantization of x (amax/127, round-to-
 * nearest), dy_g the block scale and bs_g the EXACT f32 block sum (the
 * min-correction term stays quantization-free). Activation quantization
 * is the only error source (~0.4%/element, averages over the dot).
 * Gated FOLD8_KQ8_SDOT behind a logits-cosine >= 0.9999 fidelity gate. */
void q4_quant_row_q8k(const float *x, int8_t *xq, float *dy, float *bs,
                      uint64_t n) {
    uint64_t nb = n / 32;
    for (uint64_t b = 0; b < nb; b++) {
        const float *xb = x + b * 32;
        float32x4_t m0 = vdupq_n_f32(0), m1 = m0, m2 = m0, m3 = m0;
        float32x4_t a = vdupq_n_f32(0);
        for (int i = 0; i < 32; i += 16) {
            float32x4_t x0 = vld1q_f32(xb + i);
            float32x4_t x1 = vld1q_f32(xb + i + 4);
            float32x4_t x2 = vld1q_f32(xb + i + 8);
            float32x4_t x3 = vld1q_f32(xb + i + 12);
            m0 = vmaxq_f32(m0, vabsq_f32(x0));
            m1 = vmaxq_f32(m1, vabsq_f32(x1));
            m2 = vmaxq_f32(m2, vabsq_f32(x2));
            m3 = vmaxq_f32(m3, vabsq_f32(x3));
            a = vaddq_f32(a, x0); a = vaddq_f32(a, x1);
            a = vaddq_f32(a, x2); a = vaddq_f32(a, x3);
        }
        bs[b] = vaddvq_f32(a);
        float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1),
                                          vmaxq_f32(m2, m3)));
        float d = amax > 0.0f ? amax / 127.0f : 1.0f;
        dy[b] = d;
        float32x4_t iv = vdupq_n_f32(1.0f / d);
        for (int i = 0; i < 32; i += 8) {
            int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i), iv));
            int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 4), iv));
            int16x8_t h = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            vst1_s8(xq + b * 32 + i, vqmovn_s16(h));
        }
    }
}

/* Q5_K high-bit plane: bit g of each qh byte -> 0 or 16 (immediate
 * shifts only, so g must be the loop constant 0..7). */
static inline uint8x16_t q5_hi16(uint8x16_t qh16, int g) {
    uint8x16_t b;
    switch (g) {
    case 0: b = vandq_u8(qh16, vdupq_n_u8(1)); break; /* shift-by-0 not in ACLE */
    case 1: b = vshrq_n_u8(qh16, 1); break;
    case 2: b = vshrq_n_u8(qh16, 2); break;
    case 3: b = vshrq_n_u8(qh16, 3); break;
    case 4: b = vshrq_n_u8(qh16, 4); break;
    case 5: b = vshrq_n_u8(qh16, 5); break;
    case 6: b = vshrq_n_u8(qh16, 6); break;
    default: b = vshrq_n_u8(qh16, 7); break;
    }
    return vshlq_n_u8(vandq_u8(b, vdupq_n_u8(1)), 4);
}

float q4_dot_row_kq8(uint32_t type, const uint8_t *w, const int8_t *xq,
                     const float *dy, const float *bs, uint64_t n) {
    const uint8_t m15 = 15;
    float s = 0.0f;
    uint64_t nsb = n / QK_K;
    for (uint64_t i = 0; i < nsb; i++, xq += QK_K, dy += 8, bs += 8) {
        float d, dmin;
        const uint8_t *scales;
        if (type == Q4_T_Q4_K) {
            d = fp16_to_f32(ld16(w));
            dmin = fp16_to_f32(ld16(w + 2));
            scales = w + 4;
            const uint8_t *q = w + 16;
            w += 144;
            for (int j = 0; j < 4; j++) {
                const uint8_t *qb = q + 32 * j;
                uint8x16_t a0 = vld1q_u8(qb), a1 = vld1q_u8(qb + 16);
                for (int half = 0; half < 2; half++) {
                    int g = 2 * j + half;
                    uint8_t sc, mn;
                    km_scale_min(g, scales, &sc, &mn);
                    uint8x16_t q0, q1;
                    if (half) {
                        q0 = vshrq_n_u8(a0, 4);
                        q1 = vshrq_n_u8(a1, 4);
                    } else {
                        q0 = vandq_u8(a0, vdupq_n_u8(m15));
                        q1 = vandq_u8(a1, vdupq_n_u8(m15));
                    }
                    const int8_t *xg = xq + g * 32;
                    int32x4_t acc = vdotq_s32(
                        vdotq_s32(vdupq_n_s32(0),
                                  vreinterpretq_s8_u8(q0), vld1q_s8(xg)),
                        vreinterpretq_s8_u8(q1), vld1q_s8(xg + 16));
                    s += (d * (float)sc * dy[g]) * (float)vaddvq_s32(acc)
                       - (dmin * (float)mn) * bs[g];
                }
            }
        } else { /* Q5_K */
            d = fp16_to_f32(ld16(w));
            dmin = fp16_to_f32(ld16(w + 2));
            scales = w + 4;
            const uint8_t *qh = w + 16;
            const uint8_t *ql = w + 48;
            w += 176;
            uint8x16_t h0 = vld1q_u8(qh), h1 = vld1q_u8(qh + 16);
            for (int j = 0; j < 4; j++) {
                const uint8_t *lb = ql + 32 * j;
                uint8x16_t l0 = vld1q_u8(lb), l1 = vld1q_u8(lb + 16);
                for (int half = 0; half < 2; half++) {
                    int g = 2 * j + half;
                    uint8_t sc, mn;
                    km_scale_min(g, scales, &sc, &mn);
                    /* deq_q5_k packing: ql byte l holds LOW nibble of
                     * weight j+l (half 0) and HIGH nibble of weight
                     * j+32+l (half 1); qh[l] bit g adds 16. */
                    uint8x16_t q0, q1;
                    if (half) {
                        q0 = vorrq_u8(vshrq_n_u8(l0, 4), q5_hi16(h0, g));
                        q1 = vorrq_u8(vshrq_n_u8(l1, 4), q5_hi16(h1, g));
                    } else {
                        q0 = vorrq_u8(vandq_u8(l0, vdupq_n_u8(m15)),
                                      q5_hi16(h0, g));
                        q1 = vorrq_u8(vandq_u8(l1, vdupq_n_u8(m15)),
                                      q5_hi16(h1, g));
                    }
                    const int8_t *xg = xq + g * 32;
                    int32x4_t acc = vdotq_s32(
                        vdotq_s32(vdupq_n_s32(0),
                                  vreinterpretq_s8_u8(q0), vld1q_s8(xg)),
                        vreinterpretq_s8_u8(q1), vld1q_s8(xg + 16));
                    s += (d * (float)sc * dy[g]) * (float)vaddvq_s32(acc)
                       - (dmin * (float)mn) * bs[g];
                }
            }
        }
    }
    return s;
}

/* ---- 5d-int16: hi/lo split int8 activations, ONE weight-read loop -------
 * The per-32 int8 amax/127 path crushes the 31 non-outlier elements when a
 * block has a heavy-tailed peak (TF audit 2026-12-17: +2.4% PPL). Split the
 * per-32 activation scale s = amax/16256 into v = round(x/s) (|v| <= 16256,
 * fits s16), vh = round(v/128) (|vh| <= 127, int8), vl = v - 128*vh
 * (|vl| <= 64, int8) - the reconstruction 128*vh + vl == v is EXACT, so the
 * only error is the single 0.5-LSB rounding of v: 1/128 of the int8 path.
 * Dot per 32-group: s*(128*SDOT(q,vh) + SDOT(q,vl)) - two vdotq chains over
 * the SAME weight lanes, so weights are read once (no second DRAM pass).
 * The f32 conversion happens before the *128 (Q5_K worst case 31*127*32*128
 * = 16.13M < 2^24, exact in f32); the min-correction term stays exact f32. */
void q4_quant_row_q8k_i16(const float *x, int8_t *xh, int8_t *xl,
                          float *dy, float *bs, uint64_t n) {
    uint64_t nb = n / 32;
    for (uint64_t b = 0; b < nb; b++) {
        const float *xb = x + b * 32;
        float32x4_t m0 = vdupq_n_f32(0), m1 = m0, m2 = m0, m3 = m0;
        for (int i = 0; i < 32; i += 16) {
            m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(xb + i)));
            m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(xb + i + 4)));
            m2 = vmaxq_f32(m2, vabsq_f32(vld1q_f32(xb + i + 8)));
            m3 = vmaxq_f32(m3, vabsq_f32(vld1q_f32(xb + i + 12)));
        }
        float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1),
                                          vmaxq_f32(m2, m3)));
        float d = amax > 0.0f ? amax / 16256.0f : 1.0f;
        dy[b] = d;
        float32x4_t iv = vdupq_n_f32(1.0f / d);
        for (int i = 0; i < 32; i += 8) {
            int32x4_t v0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i), iv));
            int32x4_t v1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 4), iv));
            /* vh = round(v/128): v is exact in f32 (|v| <= 16256 < 2^24),
             * scale, round-nearest-even; |vh| <= 127 and |vl| <= 64 both
             * fit int8, and 128*vh + vl == v exactly */
            int32x4_t vh0 = vcvtnq_s32_f32(
                vmulq_f32(vcvtq_f32_s32(v0), vdupq_n_f32(1.0f / 128.0f)));
            int32x4_t vh1 = vcvtnq_s32_f32(
                vmulq_f32(vcvtq_f32_s32(v1), vdupq_n_f32(1.0f / 128.0f)));
            int32x4_t vl0 = vsubq_s32(v0, vshlq_n_s32(vh0, 7));
            int32x4_t vl1 = vsubq_s32(v1, vshlq_n_s32(vh1, 7));
            int16x8_t hh = vcombine_s16(vqmovn_s32(vh0), vqmovn_s32(vh1));
            int16x8_t ll = vcombine_s16(vqmovn_s32(vl0), vqmovn_s32(vl1));
            vst1_s8(xh + b * 32 + i, vqmovn_s16(hh));
            vst1_s8(xl + b * 32 + i, vqmovn_s16(ll));
        }
        float32x4_t a = vdupq_n_f32(0);
        for (int i = 0; i < 32; i += 4) a = vaddq_f32(a, vld1q_f32(xb + i));
        bs[b] = vaddvq_f32(a);
    }
}

float q4_dot_row_kq8_i16(uint32_t type, const uint8_t *w, const int8_t *xh,
                         const int8_t *xl, const float *dy, const float *bs,
                         uint64_t n) {
    const uint8_t m15 = 15;
    float s = 0.0f;
    uint64_t nsb = n / QK_K;
    for (uint64_t i = 0; i < nsb; i++, xh += QK_K, xl += QK_K, dy += 8, bs += 8) {
        float d, dmin;
        const uint8_t *scales;
        if (type == Q4_T_Q4_K) {
            d = fp16_to_f32(ld16(w));
            dmin = fp16_to_f32(ld16(w + 2));
            scales = w + 4;
            const uint8_t *q = w + 16;
            w += 144;
            for (int j = 0; j < 4; j++) {
                const uint8_t *qb = q + 32 * j;
                uint8x16_t a0 = vld1q_u8(qb), a1 = vld1q_u8(qb + 16);
                for (int half = 0; half < 2; half++) {
                    int g = 2 * j + half;
                    uint8_t sc, mn;
                    km_scale_min(g, scales, &sc, &mn);
                    uint8x16_t q0, q1;
                    if (half) {
                        q0 = vshrq_n_u8(a0, 4);
                        q1 = vshrq_n_u8(a1, 4);
                    } else {
                        q0 = vandq_u8(a0, vdupq_n_u8(m15));
                        q1 = vandq_u8(a1, vdupq_n_u8(m15));
                    }
                    const int8_t *xg = xh + g * 32;
                    const int8_t *xgl = xl + g * 32;
                    int32x4_t ah = vdotq_s32(
                        vdotq_s32(vdupq_n_s32(0),
                                  vreinterpretq_s8_u8(q0), vld1q_s8(xg)),
                        vreinterpretq_s8_u8(q1), vld1q_s8(xg + 16));
                    int32x4_t al = vdotq_s32(
                        vdotq_s32(vdupq_n_s32(0),
                                  vreinterpretq_s8_u8(q0), vld1q_s8(xgl)),
                        vreinterpretq_s8_u8(q1), vld1q_s8(xgl + 16));
                    float acc = 128.0f * (float)vaddvq_s32(ah)
                              + (float)vaddvq_s32(al);
                    s += (d * (float)sc * dy[g]) * acc - (dmin * (float)mn) * bs[g];
                }
            }
        } else { /* Q5_K */
            d = fp16_to_f32(ld16(w));
            dmin = fp16_to_f32(ld16(w + 2));
            scales = w + 4;
            const uint8_t *qh = w + 16;
            const uint8_t *ql = w + 48;
            w += 176;
            uint8x16_t h0 = vld1q_u8(qh), h1 = vld1q_u8(qh + 16);
            for (int j = 0; j < 4; j++) {
                const uint8_t *lb = ql + 32 * j;
                uint8x16_t l0 = vld1q_u8(lb), l1 = vld1q_u8(lb + 16);
                for (int half = 0; half < 2; half++) {
                    int g = 2 * j + half;
                    uint8_t sc, mn;
                    km_scale_min(g, scales, &sc, &mn);
                    uint8x16_t q0, q1;
                    if (half) {
                        q0 = vorrq_u8(vshrq_n_u8(l0, 4), q5_hi16(h0, g));
                        q1 = vorrq_u8(vshrq_n_u8(l1, 4), q5_hi16(h1, g));
                    } else {
                        q0 = vorrq_u8(vandq_u8(l0, vdupq_n_u8(m15)),
                                      q5_hi16(h0, g));
                        q1 = vorrq_u8(vandq_u8(l1, vdupq_n_u8(m15)),
                                      q5_hi16(h1, g));
                    }
                    const int8_t *xg = xh + g * 32;
                    const int8_t *xgl = xl + g * 32;
                    int32x4_t ah = vdotq_s32(
                        vdotq_s32(vdupq_n_s32(0),
                                  vreinterpretq_s8_u8(q0), vld1q_s8(xg)),
                        vreinterpretq_s8_u8(q1), vld1q_s8(xg + 16));
                    int32x4_t al = vdotq_s32(
                        vdotq_s32(vdupq_n_s32(0),
                                  vreinterpretq_s8_u8(q0), vld1q_s8(xgl)),
                        vreinterpretq_s8_u8(q1), vld1q_s8(xgl + 16));
                    float acc = 128.0f * (float)vaddvq_s32(ah)
                              + (float)vaddvq_s32(al);
                    s += (d * (float)sc * dy[g]) * acc - (dmin * (float)mn) * bs[g];
                }
            }
        }
    }
    return s;
}

/* KQ8 int16 via SMMLA (FOLD8_KQ8_MODE=int16, 2026-12-19): the hi/lo
 * activation planes are interleaved per 8 elements ([xh 8B | xl 8B]) so one
 * vmmlaq_s32 against two weight rows ([w0 8B | w1 8B]) yields
 * {xh.w0, xh.w1, xl.w0, xl.w1}: int16-equivalent precision for the
 * instruction count of one-row int8 SDOT. Per-lane f32 accumulation, one
 * reduction per row. Lanes of row 0 never mix with row 1, so a single row
 * (w1 == w0) reproduces its paired result bit-exactly: output does not
 * depend on how rows are split across threads. */
void q4_quant_row_q8k_hl(const float *x, int8_t *xhl, float *dy, float *bs,
                         uint64_t n) {
    uint64_t nb = n / 32;
    const float32x4_t c128 = vdupq_n_f32(1.0f / 128.0f);
    for (uint64_t b = 0; b < nb; b++) {
        const float *xb = x + b * 32;
        float32x4_t m0 = vdupq_n_f32(0), m1 = m0, m2 = m0, m3 = m0;
        float32x4_t a = vdupq_n_f32(0);
        for (int i = 0; i < 32; i += 16) {
            float32x4_t x0 = vld1q_f32(xb + i);
            float32x4_t x1 = vld1q_f32(xb + i + 4);
            float32x4_t x2 = vld1q_f32(xb + i + 8);
            float32x4_t x3 = vld1q_f32(xb + i + 12);
            m0 = vmaxq_f32(m0, vabsq_f32(x0));
            m1 = vmaxq_f32(m1, vabsq_f32(x1));
            m2 = vmaxq_f32(m2, vabsq_f32(x2));
            m3 = vmaxq_f32(m3, vabsq_f32(x3));
            a = vaddq_f32(a, x0); a = vaddq_f32(a, x1);
            a = vaddq_f32(a, x2); a = vaddq_f32(a, x3);
        }
        bs[b] = vaddvq_f32(a);
        float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1),
                                          vmaxq_f32(m2, m3)));
        float d = amax > 0.0f ? amax / 16256.0f : 1.0f;
        dy[b] = d;
        float32x4_t iv = vdupq_n_f32(1.0f / d);
        int8_t *o = xhl + b * 64;
        for (int i = 0; i < 32; i += 8) {
            int32x4_t v0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i), iv));
            int32x4_t v1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + i + 4), iv));
            int32x4_t vh0 = vcvtnq_s32_f32(vmulq_f32(vcvtq_f32_s32(v0), c128));
            int32x4_t vh1 = vcvtnq_s32_f32(vmulq_f32(vcvtq_f32_s32(v1), c128));
            int32x4_t vl0 = vsubq_s32(v0, vshlq_n_s32(vh0, 7));
            int32x4_t vl1 = vsubq_s32(v1, vshlq_n_s32(vh1, 7));
            int8x8_t h8 = vqmovn_s16(vcombine_s16(vqmovn_s32(vh0), vqmovn_s32(vh1)));
            int8x8_t l8 = vqmovn_s16(vcombine_s16(vqmovn_s32(vl0), vqmovn_s32(vl1)));
            vst1q_s8(o + 2 * i, vcombine_s8(h8, l8));
        }
    }
}


/* K-quant 12-byte packed scales -> out[0..7] = 6-bit scales, out[8..15] =
 * 6-bit mins (same values as km_scale_min, branch-free) */
static inline __attribute__((unused)) void km_unpack16(const uint8_t *q, uint8_t out[16]) {
    uint32_t u[4];
    memcpy(u, q, 12);
    const uint32_t k1 = 0x3f3f3f3f, k2 = 0x0f0f0f0f, k3 = 0x03030303;
    u[3] = ((u[2] >> 4) & k2) | (((u[1] >> 6) & k3) << 4);
    uint32_t a = u[1] & k1;
    u[1] = (u[2] & k2) | (((u[0] >> 6) & k3) << 4);
    u[2] = a;
    u[0] &= k1;
    memcpy(out, u, 16);
}

/* Public wrapper: decode one superblock's 12-byte packed scales/mins. Used
 * by the FOLD8_KQ_PRE sidecar builder. */
void q4_kq_dec_scales(const uint8_t *q, uint8_t out[16]) {
    km_unpack16(q, out);
}

/* Two-row packed K-quant scale/min decode: same 16-byte scale/min vectors
 * as two km_unpack16 calls, one pair of raw loads/zips (2026-12-21). */
static inline void km_unpack16_pair(const uint8_t *q0, const uint8_t *q1,
                                    uint8x16_t *o0, uint8x16_t *o1) {
    uint32x4_t V0 = vreinterpretq_u32_u8(vld1q_u8(q0));
    uint32x4_t V1 = vreinterpretq_u32_u8(vld1q_u8(q1));
    const uint32x4_t k1 = vdupq_n_u32(0x3f3f3f3f);
    const uint32x4_t k2 = vdupq_n_u32(0x0f0f0f0f);
    const uint32x4_t k3 = vdupq_n_u32(0x03030303);
    uint32x4_t X = vtrn1q_u32(V0, V1);
    uint32x4_t Y = vtrn2q_u32(V0, V1);
    uint32x4_t P = vandq_u32(X, k1);
    uint32x4_t R = vandq_u32(Y, k1);
    uint32x4_t SH = vshlq_n_u32(vandq_u32(vshrq_n_u32(X, 6), k3), 4);
    uint32x4_t MH = vshlq_n_u32(vandq_u32(vshrq_n_u32(Y, 6), k3), 4);
    uint32x4_t T = vandq_u32(X, k2);
    uint32x4_t U = vandq_u32(vshrq_n_u32(X, 4), k2);
    uint32x4_t W1 = vorrq_u32(SH, vextq_u32(T, T, 2));
    uint32x4_t W3 = vorrq_u32(MH, vextq_u32(U, U, 2));
    uint32x4_t Z1 = vzip1q_u32(P, W1);
    uint32x4_t Z2 = vzip1q_u32(R, W3);
    *o0 = vreinterpretq_u8_u32(vcombine_u32(vget_low_u32(Z1), vget_low_u32(Z2)));
    *o1 = vreinterpretq_u8_u32(vcombine_u32(vget_high_u32(Z1), vget_high_u32(Z2)));
}

#define KZ1(a, b) vreinterpretq_u8_u64(vzip1q_u64(vreinterpretq_u64_u8(a), vreinterpretq_u64_u8(b)))
#define KZ2(a, b) vreinterpretq_u8_u64(vzip2q_u64(vreinterpretq_u64_u8(a), vreinterpretq_u64_u8(b)))

/* Q4_K/Q5_K x int16 hi/lo via SMMLA, 1..4 tokens per row pair (v2,
 * 2026-12-19): scales/mins decoded branch-free and applied as vectors; the
 * row pair is zipped on raw bytes before the (elementwise) nibble unpack,
 * halving the shuffle count. The weight unpack runs once per block for all
 * NT tokens. The single-token entry is NT=1 of this body, so batched and
 * decode results stay bit-identical per token. Lanes of row 0 never mix
 * with row 1 (w1 == w0 reproduces the paired result). xs / ds: per-token
 * strides of xhl (bytes) and dy/bs (floats); out[t*2 + r]. */
static inline __attribute__((always_inline)) void
kq8_hl_body_mt(const int q5, const int NT, const uint8_t *w0, const uint8_t *w1,
               const int8_t *xhl, size_t xs, const float *dy, const float *bs, size_t ds,
               uint64_t n, float *out, const uint8_t *dsc0, const uint8_t *dsc1) {
    const uint8x16_t m15 = vdupq_n_u8(15);
    const size_t sbb = q5 ? 176 : 144;
    float32x4_t sv[4], mv0[4], mv1[4];
    for (int t = 0; t < NT; t++) { sv[t] = vdupq_n_f32(0); mv0[t] = sv[t]; mv1[t] = sv[t]; }
    uint64_t nsb = n / QK_K;
    for (uint64_t i = 0; i < nsb; i++) {
        float d0 = fp16_to_f32(ld16(w0)), dm0 = fp16_to_f32(ld16(w0 + 2));
        float d1 = fp16_to_f32(ld16(w1)), dm1 = fp16_to_f32(ld16(w1 + 2));
        uint8x16_t U0, U1;
        if (dsc0) {
            /* pre-decoded scales (FOLD8_KQ_PRE sidecar) */
            U0 = vld1q_u8(dsc0 + 16 * i);
            U1 = vld1q_u8(dsc1 + 16 * i);
        } else {
            km_unpack16_pair(w0 + 4, w1 + 4, &U0, &U1);
        }
        uint16x8_t s0w = vmovl_u8(vget_low_u8(U0)), m0w = vmovl_u8(vget_high_u8(U0));
        uint16x8_t s1w = vmovl_u8(vget_low_u8(U1)), m1w = vmovl_u8(vget_high_u8(U1));
        float32x4_t D0l = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(s0w))), d0);
        float32x4_t D0h = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(s0w))), d0);
        float32x4_t D1l = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(s1w))), d1);
        float32x4_t D1h = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(s1w))), d1);
        float32x4_t M0l = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(m0w))), dm0);
        float32x4_t M0h = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(m0w))), dm0);
        float32x4_t M1l = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(m1w))), dm1);
        float32x4_t M1h = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(m1w))), dm1);
        float32x4_t sc4v[4][4];
        for (int t = 0; t < NT; t++) {
            const float *dyt = dy + (size_t)t * ds + i * 8;
            const float *bst = bs + (size_t)t * ds + i * 8;
            float32x4_t bl = vld1q_f32(bst), bh = vld1q_f32(bst + 4);
            mv0[t] = vfmaq_f32(vfmaq_f32(mv0[t], M0l, bl), M0h, bh);
            mv1[t] = vfmaq_f32(vfmaq_f32(mv1[t], M1l, bl), M1h, bh);
            float32x4_t yl = vld1q_f32(dyt), yh = vld1q_f32(dyt + 4);
            float32x4_t S0l = vmulq_f32(D0l, yl), S0h = vmulq_f32(D0h, yh);
            float32x4_t S1l = vmulq_f32(D1l, yl), S1h = vmulq_f32(D1h, yh);
            sc4v[t][0] = vzip1q_f32(S0l, S1l); sc4v[t][1] = vzip2q_f32(S0l, S1l);
            sc4v[t][2] = vzip1q_f32(S0h, S1h); sc4v[t][3] = vzip2q_f32(S0h, S1h);
        }
        const uint8_t *q0 = w0 + (q5 ? 48 : 16), *q1 = w1 + (q5 ? 48 : 16);
        uint8x16_t hz[4] = { m15, m15, m15, m15 };
        if (q5) {
            uint8x16_t h0a = vld1q_u8(w0 + 16), h0b = vld1q_u8(w0 + 32);
            uint8x16_t h1a = vld1q_u8(w1 + 16), h1b = vld1q_u8(w1 + 32);
            hz[0] = KZ1(h0a, h1a); hz[1] = KZ2(h0a, h1a);
            hz[2] = KZ1(h0b, h1b); hz[3] = KZ2(h0b, h1b);
        }
        w0 += sbb; w1 += sbb;
        for (int j = 0; j < 4; j++) {
            int g0 = 2 * j, g1 = g0 + 1;
            uint8x16_t r0a = vld1q_u8(q0 + 32 * j), r0b = vld1q_u8(q0 + 32 * j + 16);
            uint8x16_t r1a = vld1q_u8(q1 + 32 * j), r1b = vld1q_u8(q1 + 32 * j + 16);
            uint8x16_t z[4] = { KZ1(r0a, r1a), KZ2(r0a, r1a), KZ1(r0b, r1b), KZ2(r0b, r1b) };
            int8x16_t L[4], H[4];
            for (int k = 0; k < 4; k++) {
                uint8x16_t lo = vandq_u8(z[k], m15), hi = vshrq_n_u8(z[k], 4);
                if (q5) { lo = vorrq_u8(lo, q5_hi16(hz[k], g0)); hi = vorrq_u8(hi, q5_hi16(hz[k], g1)); }
                L[k] = vreinterpretq_s8_u8(lo); H[k] = vreinterpretq_s8_u8(hi);
            }
            for (int t = 0; t < NT; t++) {
                const int8_t *xa = xhl + (size_t)t * xs + i * 2 * QK_K + 128 * j;
                int32x4_t accL = vdupq_n_s32(0), accH = vdupq_n_s32(0);
                for (int k = 0; k < 4; k++) {
                    accL = vmmlaq_s32(accL, vld1q_s8(xa + 16 * k), L[k]);
                    accH = vmmlaq_s32(accH, vld1q_s8(xa + 64 + 16 * k), H[k]);
                }
                int32x4_t tt = vcombine_s32(vget_low_s32(accL), vget_low_s32(accH));
                int32x4_t uu = vcombine_s32(vget_high_s32(accL), vget_high_s32(accH));
                int32x4_t c = vaddq_s32(vshlq_n_s32(tt, 7), uu);
                sv[t] = vfmaq_f32(sv[t], vcvtq_f32_s32(c), sc4v[t][j]);
            }
        }
    }
    for (int t = 0; t < NT; t++) {
        out[2 * t]     = (vgetq_lane_f32(sv[t], 0) + vgetq_lane_f32(sv[t], 2)) - vaddvq_f32(mv0[t]);
        out[2 * t + 1] = (vgetq_lane_f32(sv[t], 1) + vgetq_lane_f32(sv[t], 3)) - vaddvq_f32(mv1[t]);
    }
}

static inline __attribute__((always_inline)) void
kq8_hl_body(const int q5, const uint8_t *w0, const uint8_t *w1,
            const int8_t *xhl, const float *dy, const float *bs,
            uint64_t n, float *out) {
    kq8_hl_body_mt(q5, 1, w0, w1, xhl, 0, dy, bs, 0, n, out, NULL, NULL);
}

void q4_dot_2row_kq8_hl_mt(uint32_t type, const uint8_t *w0, const uint8_t *w1,
                           const int8_t *xhl, size_t xs, const float *dy,
                           const float *bs, size_t ds, uint64_t n, int nt, float *out) {
    const int q5 = type == Q4_T_Q5_K;
    switch (nt) {
    case 4: if (q5) kq8_hl_body_mt(1, 4, w0, w1, xhl, xs, dy, bs, ds, n, out, NULL, NULL);
            else    kq8_hl_body_mt(0, 4, w0, w1, xhl, xs, dy, bs, ds, n, out, NULL, NULL); break;
    case 3: if (q5) kq8_hl_body_mt(1, 3, w0, w1, xhl, xs, dy, bs, ds, n, out, NULL, NULL);
            else    kq8_hl_body_mt(0, 3, w0, w1, xhl, xs, dy, bs, ds, n, out, NULL, NULL); break;
    case 2: if (q5) kq8_hl_body_mt(1, 2, w0, w1, xhl, xs, dy, bs, ds, n, out, NULL, NULL);
            else    kq8_hl_body_mt(0, 2, w0, w1, xhl, xs, dy, bs, ds, n, out, NULL, NULL); break;
    default: if (q5) kq8_hl_body_mt(1, 1, w0, w1, xhl, xs, dy, bs, ds, n, out, NULL, NULL);
             else    kq8_hl_body_mt(0, 1, w0, w1, xhl, xs, dy, bs, ds, n, out, NULL, NULL); break;
    }
}

/* Pre-decoded scale/min variant: d0/d1 point at 16-byte scale/min vectors
 * (8 scales, 8 mins) for each superblock of rows w0/w1, as produced by
 * q4_kq_dec_scales. Bit-identical to q4_dot_2row_kq8_hl. */
void q4_dot_2row_kq8_hl_pre(uint32_t type, const uint8_t *w0, const uint8_t *w1,
                            const uint8_t *d0, const uint8_t *d1,
                            const int8_t *xhl, const float *dy, const float *bs,
                            uint64_t n, float *out) {
    if (type == Q4_T_Q5_K) kq8_hl_body_mt(1, 1, w0, w1, xhl, 0, dy, bs, 0, n, out, d0, d1);
    else kq8_hl_body_mt(0, 1, w0, w1, xhl, 0, dy, bs, 0, n, out, d0, d1);
}

void q4_dot_2row_kq8_hl_pre_mt(uint32_t type, const uint8_t *w0, const uint8_t *w1,
                               const uint8_t *d0, const uint8_t *d1,
                               const int8_t *xhl, size_t xs, const float *dy,
                               const float *bs, size_t ds, uint64_t n, int nt, float *out) {
    const int q5 = type == Q4_T_Q5_K;
    switch (nt) {
    case 4: if (q5) kq8_hl_body_mt(1, 4, w0, w1, xhl, xs, dy, bs, ds, n, out, d0, d1);
            else    kq8_hl_body_mt(0, 4, w0, w1, xhl, xs, dy, bs, ds, n, out, d0, d1); break;
    case 3: if (q5) kq8_hl_body_mt(1, 3, w0, w1, xhl, xs, dy, bs, ds, n, out, d0, d1);
            else    kq8_hl_body_mt(0, 3, w0, w1, xhl, xs, dy, bs, ds, n, out, d0, d1); break;
    case 2: if (q5) kq8_hl_body_mt(1, 2, w0, w1, xhl, xs, dy, bs, ds, n, out, d0, d1);
            else    kq8_hl_body_mt(0, 2, w0, w1, xhl, xs, dy, bs, ds, n, out, d0, d1); break;
    default: if (q5) kq8_hl_body_mt(1, 1, w0, w1, xhl, xs, dy, bs, ds, n, out, d0, d1);
             else    kq8_hl_body_mt(0, 1, w0, w1, xhl, xs, dy, bs, ds, n, out, d0, d1); break;
    }
}

/* ---- int8 activations, two tokens per SMMLA (2026-12-23) ----
 * The hl kernel spends the second SMMLA operand row on the low half of the
 * same token. Here it carries the second token instead: per 8 elements the
 * activation buffer is [t0 int8 x8 | t1 int8 x8] (same layout as xhl), so a
 * T=2 row pair costs the SMMLA work of the hl kernel at T=1. Activations:
 * per-32 amax/127 (q4_quant_row_q8k), exact f32 block sums for the mins.
 * dy/bs: token t at dy + t*ds. out[t*2 + r]. NOT bit-identical to hl. */
void q4_quant_2tok_i8(const float *x0, const float *x1, int8_t *xi, float *dy,
                      float *bs, size_t ds, uint64_t n) {
    uint64_t nb = n / 32;
    for (uint64_t b = 0; b < nb; b++) {
        const float *a0 = x0 + b * 32, *a1 = x1 + b * 32;
        float32x4_t m0 = vdupq_n_f32(0), m1 = m0, m2 = m0, m3 = m0, s0 = m0;
        float32x4_t n0 = m0, n1 = m0, n2 = m0, n3 = m0, s1 = m0;
        for (int i = 0; i < 32; i += 16) {
            float32x4_t u0 = vld1q_f32(a0 + i), u1 = vld1q_f32(a0 + i + 4);
            float32x4_t u2 = vld1q_f32(a0 + i + 8), u3 = vld1q_f32(a0 + i + 12);
            m0 = vmaxq_f32(m0, vabsq_f32(u0)); m1 = vmaxq_f32(m1, vabsq_f32(u1));
            m2 = vmaxq_f32(m2, vabsq_f32(u2)); m3 = vmaxq_f32(m3, vabsq_f32(u3));
            s0 = vaddq_f32(s0, u0); s0 = vaddq_f32(s0, u1); s0 = vaddq_f32(s0, u2); s0 = vaddq_f32(s0, u3);
            float32x4_t v0 = vld1q_f32(a1 + i), v1 = vld1q_f32(a1 + i + 4);
            float32x4_t v2 = vld1q_f32(a1 + i + 8), v3 = vld1q_f32(a1 + i + 12);
            n0 = vmaxq_f32(n0, vabsq_f32(v0)); n1 = vmaxq_f32(n1, vabsq_f32(v1));
            n2 = vmaxq_f32(n2, vabsq_f32(v2)); n3 = vmaxq_f32(n3, vabsq_f32(v3));
            s1 = vaddq_f32(s1, v0); s1 = vaddq_f32(s1, v1); s1 = vaddq_f32(s1, v2); s1 = vaddq_f32(s1, v3);
        }
        bs[b] = vaddvq_f32(s0);
        bs[ds + b] = vaddvq_f32(s1);
        float am0 = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3)));
        float am1 = vmaxvq_f32(vmaxq_f32(vmaxq_f32(n0, n1), vmaxq_f32(n2, n3)));
        float d0 = am0 > 0.0f ? am0 / 127.0f : 1.0f;
        float d1 = am1 > 0.0f ? am1 / 127.0f : 1.0f;
        dy[b] = d0; dy[ds + b] = d1;
        float32x4_t iv0 = vdupq_n_f32(1.0f / d0), iv1 = vdupq_n_f32(1.0f / d1);
        int8_t *o = xi + b * 64;
        for (int i = 0; i < 32; i += 8) {
            int32x4_t p0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(a0 + i), iv0));
            int32x4_t p1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(a0 + i + 4), iv0));
            int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(a1 + i), iv1));
            int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(a1 + i + 4), iv1));
            int8x8_t r0 = vqmovn_s16(vcombine_s16(vqmovn_s32(p0), vqmovn_s32(p1)));
            int8x8_t r1 = vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1)));
            vst1q_s8(o + 2 * i, vcombine_s8(r0, r1));
        }
    }
}
static inline __attribute__((always_inline)) void
kq8_i8x2_body(const int q5, const uint8_t *w0, const uint8_t *w1,
              const int8_t *xi, const float *dy, const float *bs, size_t ds,
              uint64_t n, float *out, const uint8_t *dsc0, const uint8_t *dsc1) {
    const uint8x16_t m15 = vdupq_n_u8(15);
    const size_t sbb = q5 ? 176 : 144;
    float32x4_t sv0 = vdupq_n_f32(0), sv1 = vdupq_n_f32(0);
    float32x4_t mv00 = sv0, mv01 = sv0, mv10 = sv0, mv11 = sv0;
    uint64_t nsb = n / QK_K;
    for (uint64_t i = 0; i < nsb; i++) {
        float d0 = fp16_to_f32(ld16(w0)), dm0 = fp16_to_f32(ld16(w0 + 2));
        float d1 = fp16_to_f32(ld16(w1)), dm1 = fp16_to_f32(ld16(w1 + 2));
        uint8x16_t U0, U1;
        if (dsc0) { U0 = vld1q_u8(dsc0 + 16 * i); U1 = vld1q_u8(dsc1 + 16 * i); }
        else km_unpack16_pair(w0 + 4, w1 + 4, &U0, &U1);
        uint16x8_t s0w = vmovl_u8(vget_low_u8(U0)),  m0w = vmovl_u8(vget_high_u8(U0));
        uint16x8_t s1w = vmovl_u8(vget_low_u8(U1)),  m1w = vmovl_u8(vget_high_u8(U1));
        float32x4_t D0l = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(s0w))), d0);
        float32x4_t D0h = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(s0w))), d0);
        float32x4_t D1l = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(s1w))), d1);
        float32x4_t D1h = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(s1w))), d1);
        const float *dy0 = dy + i * 8, *dy1 = dy + ds + i * 8;
        float32x4_t y0l = vld1q_f32(dy0), y0h = vld1q_f32(dy0 + 4);
        float32x4_t y1l = vld1q_f32(dy1), y1h = vld1q_f32(dy1 + 4);
        float32x4_t S00l = vmulq_f32(D0l, y0l), S00h = vmulq_f32(D0h, y0h);
        float32x4_t S10l = vmulq_f32(D1l, y0l), S10h = vmulq_f32(D1h, y0h);
        float32x4_t S01l = vmulq_f32(D0l, y1l), S01h = vmulq_f32(D0h, y1h);
        float32x4_t S11l = vmulq_f32(D1l, y1l), S11h = vmulq_f32(D1h, y1h);
        float32x4_t sc0[4] = { vzip1q_f32(S00l, S10l), vzip2q_f32(S00l, S10l),
                               vzip1q_f32(S00h, S10h), vzip2q_f32(S00h, S10h) };
        float32x4_t sc1[4] = { vzip1q_f32(S01l, S11l), vzip2q_f32(S01l, S11l),
                               vzip1q_f32(S01h, S11h), vzip2q_f32(S01h, S11h) };
        const uint8_t *q0 = w0 + (q5 ? 48 : 16), *q1 = w1 + (q5 ? 48 : 16);
        uint8x16_t hz[4] = { m15, m15, m15, m15 };
        if (q5) {
            uint8x16_t h0a = vld1q_u8(w0 + 16), h0b = vld1q_u8(w0 + 32);
            uint8x16_t h1a = vld1q_u8(w1 + 16), h1b = vld1q_u8(w1 + 32);
            hz[0] = KZ1(h0a, h1a); hz[1] = KZ2(h0a, h1a);
            hz[2] = KZ1(h0b, h1b); hz[3] = KZ2(h0b, h1b);
        }
        w0 += sbb; w1 += sbb;
        const int8_t *xb = xi + i * 2 * QK_K;
        for (int j = 0; j < 4; j++) {
            int g0 = 2 * j, g1 = g0 + 1;
            uint8x16_t r0a = vld1q_u8(q0 + 32 * j), r0b = vld1q_u8(q0 + 32 * j + 16);
            uint8x16_t r1a = vld1q_u8(q1 + 32 * j), r1b = vld1q_u8(q1 + 32 * j + 16);
            uint8x16_t z[4] = { KZ1(r0a, r1a), KZ2(r0a, r1a), KZ1(r0b, r1b), KZ2(r0b, r1b) };
            int32x4_t accL = vdupq_n_s32(0), accH = vdupq_n_s32(0);
            const int8_t *xa = xb + 128 * j;
            for (int k = 0; k < 4; k++) {
                uint8x16_t lo = vandq_u8(z[k], m15), hi = vshrq_n_u8(z[k], 4);
                if (q5) { lo = vorrq_u8(lo, q5_hi16(hz[k], g0)); hi = vorrq_u8(hi, q5_hi16(hz[k], g1)); }
                accL = vmmlaq_s32(accL, vld1q_s8(xa + 16 * k), vreinterpretq_s8_u8(lo));
                accH = vmmlaq_s32(accH, vld1q_s8(xa + 64 + 16 * k), vreinterpretq_s8_u8(hi));
            }
            int32x4_t c0 = vcombine_s32(vget_low_s32(accL), vget_low_s32(accH));
            int32x4_t c1 = vcombine_s32(vget_high_s32(accL), vget_high_s32(accH));
            sv0 = vfmaq_f32(sv0, vcvtq_f32_s32(c0), sc0[j]);
            sv1 = vfmaq_f32(sv1, vcvtq_f32_s32(c1), sc1[j]);
        }
        float32x4_t M0l = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(m0w))), dm0);
        float32x4_t M0h = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(m0w))), dm0);
        float32x4_t M1l = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(m1w))), dm1);
        float32x4_t M1h = vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(m1w))), dm1);
        const float *bs0 = bs + i * 8, *bs1 = bs + ds + i * 8;
        float32x4_t b0l = vld1q_f32(bs0), b0h = vld1q_f32(bs0 + 4);
        mv00 = vfmaq_f32(vfmaq_f32(mv00, M0l, b0l), M0h, b0h);
        mv01 = vfmaq_f32(vfmaq_f32(mv01, M1l, b0l), M1h, b0h);
        float32x4_t b1l = vld1q_f32(bs1), b1h = vld1q_f32(bs1 + 4);
        mv10 = vfmaq_f32(vfmaq_f32(mv10, M0l, b1l), M0h, b1h);
        mv11 = vfmaq_f32(vfmaq_f32(mv11, M1l, b1l), M1h, b1h);
    }
    out[0] = (vgetq_lane_f32(sv0, 0) + vgetq_lane_f32(sv0, 2)) - vaddvq_f32(mv00);
    out[1] = (vgetq_lane_f32(sv0, 1) + vgetq_lane_f32(sv0, 3)) - vaddvq_f32(mv01);
    out[2] = (vgetq_lane_f32(sv1, 0) + vgetq_lane_f32(sv1, 2)) - vaddvq_f32(mv10);
    out[3] = (vgetq_lane_f32(sv1, 1) + vgetq_lane_f32(sv1, 3)) - vaddvq_f32(mv11);
}
void q4_dot_2row_kq8_i8x2(uint32_t type, const uint8_t *w0, const uint8_t *w1,
                          const uint8_t *d0, const uint8_t *d1,
                          const int8_t *xi, const float *dy, const float *bs,
                          size_t ds, uint64_t n, float *out) {
    if (type == Q4_T_Q5_K) kq8_i8x2_body(1, w0, w1, xi, dy, bs, ds, n, out, d0, d1);
    else kq8_i8x2_body(0, w0, w1, xi, dy, bs, ds, n, out, d0, d1);
}

/* Single-token (T=1) Q4_K/Q5_K x int8 via SDOT (vdotq_s32): avoids row-zipping
 * and the wasted duplicate token of i8x2-dup while preserving the exact same
 * lane-level f32 accumulation order (bit-identical to kq8_i8x2 with t0==t1). */
static inline __attribute__((always_inline)) void
kq8_i8_t1_body(const int q5, const uint8_t *w0, const uint8_t *w1,
               const int8_t *xq, const float *dy, const float *bs,
               uint64_t n, float *out, const uint8_t *dsc0, const uint8_t *dsc1) {
    const uint8x16_t m15 = vdupq_n_u8(15);
    const size_t sbb = q5 ? 176 : 144;
    float32x4_t sv0 = vdupq_n_f32(0), mv0 = sv0, mv1 = sv0;
    uint64_t nsb = n / QK_K;
    for (uint64_t i = 0; i < nsb; i++, xq += QK_K, dy += 8, bs += 8) {
        if (i + 1 < nsb) {
            __builtin_prefetch(w0 + sbb);
            __builtin_prefetch(w1 + sbb);
        }
        float d0 = fp16_to_f32(ld16(w0)), dm0 = fp16_to_f32(ld16(w0 + 2));
        float d1 = fp16_to_f32(ld16(w1)), dm1 = fp16_to_f32(ld16(w1 + 2));
        uint8x16_t U0, U1;
        if (dsc0) { U0 = vld1q_u8(dsc0 + 16 * i); U1 = vld1q_u8(dsc1 + 16 * i); }
        else km_unpack16_pair(w0 + 4, w1 + 4, &U0, &U1);
        uint16x8_t m0w = vmovl_u8(vget_high_u8(U0)), m1w = vmovl_u8(vget_high_u8(U1));
        float32x4_t bl = vld1q_f32(bs), bh = vld1q_f32(bs + 4);
        mv0 = vfmaq_n_f32(mv0, vfmaq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(m0w))), bl),
                                         vcvtq_f32_u32(vmovl_u16(vget_high_u16(m0w))), bh), dm0);
        mv1 = vfmaq_n_f32(mv1, vfmaq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(m1w))), bl),
                                         vcvtq_f32_u32(vmovl_u16(vget_high_u16(m1w))), bh), dm1);
        uint16x8_t s0w = vmovl_u8(vget_low_u8(U0)), s1w = vmovl_u8(vget_low_u8(U1));
        float32x4_t yl = vld1q_f32(dy), yh = vld1q_f32(dy + 4);
        float32x4_t S0l = vmulq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(s0w))), d0), yl);
        float32x4_t S0h = vmulq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(s0w))), d0), yh);
        float32x4_t S1l = vmulq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(s1w))), d1), yl);
        float32x4_t S1h = vmulq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(s1w))), d1), yh);
        /* Match vpaddq_s32(p0, p1) lane order [d0_l, d0_h, d1_l, d1_h] directly,
         * eliminating vextq_s32 + vzip1q_s32 inside the inner j=0..3 loop. */
        float32x4_t sc[4] = {
            vcombine_f32(vget_low_f32(S0l),  vget_low_f32(S1l)),
            vcombine_f32(vget_high_f32(S0l), vget_high_f32(S1l)),
            vcombine_f32(vget_low_f32(S0h),  vget_low_f32(S1h)),
            vcombine_f32(vget_high_f32(S0h), vget_high_f32(S1h))
        };
        const uint8_t *q0 = w0 + (q5 ? 48 : 16), *q1 = w1 + (q5 ? 48 : 16);
        uint8x16_t h0a = m15, h0b = m15, h1a = m15, h1b = m15;
        if (q5) {
            h0a = vld1q_u8(w0 + 16); h0b = vld1q_u8(w0 + 32);
            h1a = vld1q_u8(w1 + 16); h1b = vld1q_u8(w1 + 32);
        }
        w0 += sbb; w1 += sbb;
        for (int j = 0; j < 4; j++) {
            int g0 = 2 * j, g1 = g0 + 1;
            int8x16_t xl0 = vld1q_s8(xq + 64 * j), xl1 = vld1q_s8(xq + 64 * j + 16);
            int8x16_t xh0 = vld1q_s8(xq + 64 * j + 32), xh1 = vld1q_s8(xq + 64 * j + 48);
            uint8x16_t a0 = vld1q_u8(q0 + 32 * j), a1 = vld1q_u8(q0 + 32 * j + 16);
            uint8x16_t b0 = vld1q_u8(q1 + 32 * j), b1 = vld1q_u8(q1 + 32 * j + 16);
            uint8x16_t a0l = vandq_u8(a0, m15), a1l = vandq_u8(a1, m15);
            uint8x16_t a0h = vshrq_n_u8(a0, 4), a1h = vshrq_n_u8(a1, 4);
            uint8x16_t b0l = vandq_u8(b0, m15), b1l = vandq_u8(b1, m15);
            uint8x16_t b0h = vshrq_n_u8(b0, 4), b1h = vshrq_n_u8(b1, 4);
            if (q5) {
                a0l = vorrq_u8(a0l, q5_hi16(h0a, g0)); a1l = vorrq_u8(a1l, q5_hi16(h0b, g0));
                a0h = vorrq_u8(a0h, q5_hi16(h0a, g1)); a1h = vorrq_u8(a1h, q5_hi16(h0b, g1));
                b0l = vorrq_u8(b0l, q5_hi16(h1a, g0)); b1l = vorrq_u8(b1l, q5_hi16(h1b, g0));
                b0h = vorrq_u8(b0h, q5_hi16(h1a, g1)); b1h = vorrq_u8(b1h, q5_hi16(h1b, g1));
            }
            int32x4_t c0l = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(a0l), xl0),
                                      vreinterpretq_s8_u8(a1l), xl1);
            int32x4_t c0h = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(a0h), xh0),
                                      vreinterpretq_s8_u8(a1h), xh1);
            int32x4_t c1l = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(b0l), xl0),
                                      vreinterpretq_s8_u8(b1l), xl1);
            int32x4_t c1h = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(b0h), xh0),
                                      vreinterpretq_s8_u8(b1h), xh1);
            int32x4_t p0 = vpaddq_s32(c0l, c0h);
            int32x4_t p1 = vpaddq_s32(c1l, c1h);
            int32x4_t r01 = vpaddq_s32(p0, p1);      /* [d0_l, d0_h, d1_l, d1_h] */
            sv0 = vfmaq_f32(sv0, vcvtq_f32_s32(r01), sc[j]);
        }
    }
    out[0] = (vgetq_lane_f32(sv0, 0) + vgetq_lane_f32(sv0, 1)) - vaddvq_f32(mv0);
    out[1] = (vgetq_lane_f32(sv0, 2) + vgetq_lane_f32(sv0, 3)) - vaddvq_f32(mv1);
}
void q4_dot_2row_kq8_i8_t1(uint32_t type, const uint8_t *w0, const uint8_t *w1,
                           const uint8_t *d0, const uint8_t *d1,
                           const int8_t *xq, const float *dy, const float *bs,
                           uint64_t n, float *out) {
    if (type == Q4_T_Q5_K) kq8_i8_t1_body(1, w0, w1, xq, dy, bs, n, out, d0, d1);
    else kq8_i8_t1_body(0, w0, w1, xq, dy, bs, n, out, d0, d1);
}

void q4_dot_2row_kq8_hl(uint32_t type, const uint8_t *w0, const uint8_t *w1,
                        const int8_t *xhl, const float *dy, const float *bs,
                        uint64_t n, float *out) {
    if (type == Q4_T_Q5_K) kq8_hl_body(1, w0, w1, xhl, dy, bs, n, out);
    else kq8_hl_body(0, w0, w1, xhl, dy, bs, n, out);
}

void q4_matvec(uint32_t type, const void *w, uint64_t n_in, uint64_t n_out,
               const float *x, float *y) {
    size_t rb = q4_row_bytes(type, n_in);
    const uint8_t *p = (const uint8_t *)w;
    for (uint64_t o = 0; o < n_out; o++) {
        y[o] = q4_dot_row(type, p, x, n_in);
        p += rb;
    }
}

/* ---- fused dequant -> SME f16 panel (2026-12-20) ----
 * See quant.h. Row scale: a power of 2 putting an upper bound of |w| into
 * [2^13, 2^14), from block scales only (no pass over the values). The bound
 * keeps every value below 2^14 < f16 max; values stay normal as long as a
 * row's block scales are within ~2^20 of each other (always, in practice).
 * The scale is folded into the per-block multiplier: pow2 scaling commutes
 * with f32 rounding, so (lut+delta)*(dl*s) == round((lut+delta)*dl)*s. */
static float p16_scale(float bound, float *inv) {
    if (!(bound > 0) || !isfinite(bound)) { *inv = 1; return 1; }
    uint32_t bits;
    memcpy(&bits, &bound, 4);
    int raw_e = (int)((bits >> 23) & 0xffu);
    if (__builtin_expect(raw_e > 0 && raw_e < 255, 1)) {
        int e = raw_e - 127;
        int inv_e = e - 13 + 127;
        int sc_e  = 13 - e + 127;
        if (inv_e > 0 && inv_e < 255 && sc_e > 0 && sc_e < 255) {
            uint32_t ib = (uint32_t)inv_e << 23, sb = (uint32_t)sc_e << 23;
            float scv;
            memcpy(inv, &ib, 4);
            memcpy(&scv, &sb, 4);
            return scv;
        }
    }
    int e = ilogbf(bound);
    *inv = ldexpf(1.0f, e - 13);
    return ldexpf(1.0f, 13 - e);
}

static inline void p16_store4(const float32x4_t lo[4], const float32x4_t hi[4], uint32_t *d) {
    uint32x4_t v[4];
    for (int i = 0; i < 4; i++)
        v[i] = vreinterpretq_u32_f16(vcombine_f16(vcvt_f16_f32(lo[i]), vcvt_f16_f32(hi[i])));
    uint32x4_t t0 = vtrn1q_u32(v[0], v[1]), t1 = vtrn2q_u32(v[0], v[1]);
    uint32x4_t t2 = vtrn1q_u32(v[2], v[3]), t3 = vtrn2q_u32(v[2], v[3]);
    vst1q_u32(d,      vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2))));
    vst1q_u32(d + 16, vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3))));
    vst1q_u32(d + 32, vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2))));
    vst1q_u32(d + 48, vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3))));
}

int q4_pack16_f16(uint32_t type, const uint8_t *w, size_t rb, int nrows, int K,
                  uint32_t *dst, float *sw) {
    if (type == Q4_T_Q8_0) {
        if (K % 32) return 0;
        const int nb = K / 32;
        float sc[16];
        for (int r = 0; r < 16; r++) {
            if (r >= nrows) { sc[r] = 0; sw[r] = 0; continue; }
            const uint8_t *p = w + (size_t)r * rb;
            float bound = 0;
            for (int i = 0; i < nb; i++, p += 34) {
                float m = fabsf(fp16_to_f32(ld16(p))) * 128.0f;
                if (m > bound) bound = m;
            }
            sc[r] = p16_scale(bound, &sw[r]);
        }
        for (int g = 0; g < 16; g += 4) {
            const uint8_t *rp[4];
            for (int i = 0; i < 4; i++) rp[i] = g + i < nrows ? w + (size_t)(g + i) * rb : NULL;
            for (int bi = 0; bi < nb; bi++) {
                float32x4_t lo[4][4], hi[4][4];
                for (int i = 0; i < 4; i++) {
                    if (!rp[i]) {
                        for (int c = 0; c < 4; c++) lo[i][c] = hi[i][c] = vdupq_n_f32(0);
                        continue;
                    }
                    const uint8_t *p = rp[i] + (size_t)bi * 34;
                    float32x4_t dv = vdupq_n_f32(fp16_to_f32(ld16(p)) * sc[g + i]);
                    for (int h = 0; h < 2; h++) {
                        int8x16_t q = vld1q_s8((const int8_t *)(p + 2 + 16 * h));
                        int16x8_t ql = vmovl_s8(vget_low_s8(q)), qh = vmovl_s8(vget_high_s8(q));
                        lo[i][2 * h]     = vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_low_s16(ql))));
                        hi[i][2 * h]     = vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_high_s16(ql))));
                        lo[i][2 * h + 1] = vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_low_s16(qh))));
                        hi[i][2 * h + 1] = vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_high_s16(qh))));
                    }
                }
                for (int c = 0; c < 4; c++) {
                    float32x4_t l4[4] = { lo[0][c], lo[1][c], lo[2][c], lo[3][c] };
                    float32x4_t h4[4] = { hi[0][c], hi[1][c], hi[2][c], hi[3][c] };
                    int k = bi * 32 + c * 8;
                    p16_store4(l4, h4, dst + (size_t)(k / 2) * 16 + g);
                }
            }
        }
        return 1;
    }
    if (type == Q4_T_Q4_K) {
        if (K % QK_K) return 0;
        const int nb = K / QK_K;
        const uint8x16_t m4 = vdupq_n_u8(15);
        float sc[16];
        for (int r = 0; r < 16; r++) {
            if (r >= nrows) { sc[r] = 0; sw[r] = 0; continue; }
            const uint8_t *p = w + (size_t)r * rb;
            float bound = 0;
            for (int i = 0; i < nb; i++, p += 144) {
                float d = fabsf(fp16_to_f32(ld16(p))), dm = fabsf(fp16_to_f32(ld16(p + 2)));
                uint8_t sm[16]; km_unpack16(p + 4, sm);
                int smax = 0, mmax = 0;
                for (int j = 0; j < 8; j++) { if (sm[j] > smax) smax = sm[j]; if (sm[8 + j] > mmax) mmax = sm[8 + j]; }
                float m = d * (float)(smax * 15) + dm * (float)mmax;
                if (m > bound) bound = m;
            }
            sc[r] = p16_scale(bound, &sw[r]);
        }
        for (int g = 0; g < 16; g += 4) {
            const uint8_t *rp[4];
            for (int i = 0; i < 4; i++) rp[i] = g + i < nrows ? w + (size_t)(g + i) * rb : NULL;
            for (int bi = 0; bi < nb; bi++) {
                float ds[4], dms[4];
                uint8_t sm[4][16];
                const uint8_t *qp[4];
                for (int i = 0; i < 4; i++) {
                    if (!rp[i]) { ds[i] = dms[i] = 0; qp[i] = NULL; continue; }
                    const uint8_t *p = rp[i] + (size_t)bi * 144;
                    ds[i] = fp16_to_f32(ld16(p)) * sc[g + i];
                    dms[i] = fp16_to_f32(ld16(p + 2)) * sc[g + i];
                    km_unpack16(p + 4, sm[i]);
                    qp[i] = p + 16;
                }
                /* Process one 64-element sub-group at a time (8 vectors across 4 rows)
                 * to keep every accumulator in NEON registers with zero stack spills. */
                for (int j = 0; j < 4; j++) {
                    float32x4_t lo[4][8], hi[4][8];
                    for (int i = 0; i < 4; i++) {
                        if (!qp[i]) {
                            for (int c = 0; c < 8; c++) lo[i][c] = hi[i][c] = vdupq_n_f32(0);
                            continue;
                        }
                        const uint8_t *q = qp[i] + 32 * j;
                        float32x4_t d1 = vdupq_n_f32(ds[i] * sm[i][2 * j]), nm1 = vdupq_n_f32(-(dms[i] * sm[i][8 + 2 * j]));
                        float32x4_t d2 = vdupq_n_f32(ds[i] * sm[i][2 * j + 1]), nm2 = vdupq_n_f32(-(dms[i] * sm[i][8 + 2 * j + 1]));
                        uint8x16_t q0 = vld1q_u8(q), q1 = vld1q_u8(q + 16);
                        uint8x16_t parts[4] = { vandq_u8(q0, m4), vandq_u8(q1, m4), vshrq_n_u8(q0, 4), vshrq_n_u8(q1, 4) };
                        for (int pp = 0; pp < 4; pp++) {
                            float32x4_t dv = pp < 2 ? d1 : d2, nmv = pp < 2 ? nm1 : nm2;
                            uint16x8_t ql = vmovl_u8(vget_low_u8(parts[pp])), qh = vmovl_u8(vget_high_u8(parts[pp]));
                            lo[i][pp * 2]     = vfmaq_f32(nmv, dv, vcvtq_f32_u32(vmovl_u16(vget_low_u16(ql))));
                            hi[i][pp * 2]     = vfmaq_f32(nmv, dv, vcvtq_f32_u32(vmovl_u16(vget_high_u16(ql))));
                            lo[i][pp * 2 + 1] = vfmaq_f32(nmv, dv, vcvtq_f32_u32(vmovl_u16(vget_low_u16(qh))));
                            hi[i][pp * 2 + 1] = vfmaq_f32(nmv, dv, vcvtq_f32_u32(vmovl_u16(vget_high_u16(qh))));
                        }
                    }
                    for (int c = 0; c < 8; c++) {
                        float32x4_t l4[4] = { lo[0][c], lo[1][c], lo[2][c], lo[3][c] };
                        float32x4_t h4[4] = { hi[0][c], hi[1][c], hi[2][c], hi[3][c] };
                        int k = bi * QK_K + (j * 8 + c) * 8;
                        p16_store4(l4, h4, dst + (size_t)(k / 2) * 16 + g);
                    }
                }
            }
        }
        return 1;
    }
    if (type == Q4_T_Q5_K) {
        if (K % QK_K) return 0;
        const int nb = K / QK_K;
        const uint8x16_t m4 = vdupq_n_u8(15);
        float sc[16];
        for (int r = 0; r < 16; r++) {
            if (r >= nrows) { sc[r] = 0; sw[r] = 0; continue; }
            const uint8_t *p = w + (size_t)r * rb;
            float bound = 0;
            for (int i = 0; i < nb; i++, p += 176) {
                float d = fabsf(fp16_to_f32(ld16(p))), dm = fabsf(fp16_to_f32(ld16(p + 2)));
                uint8_t sm[16]; km_unpack16(p + 4, sm);
                int smax = 0, mmax = 0;
                for (int j = 0; j < 8; j++) { if (sm[j] > smax) smax = sm[j]; if (sm[8 + j] > mmax) mmax = sm[8 + j]; }
                float m = d * (float)(smax * 31) + dm * (float)mmax;
                if (m > bound) bound = m;
            }
            sc[r] = p16_scale(bound, &sw[r]);
        }
        for (int g = 0; g < 16; g += 4) {
            const uint8_t *rp[4];
            for (int i = 0; i < 4; i++) rp[i] = g + i < nrows ? w + (size_t)(g + i) * rb : NULL;
            for (int bi = 0; bi < nb; bi++) {
                float32x4_t lo[4][32], hi[4][32];
                for (int i = 0; i < 4; i++) {
                    if (!rp[i]) {
                        for (int c = 0; c < 32; c++) lo[i][c] = hi[i][c] = vdupq_n_f32(0);
                        continue;
                    }
                    const uint8_t *p = rp[i] + (size_t)bi * 176;
                    float ds = fp16_to_f32(ld16(p)) * sc[g + i];
                    float dms = fp16_to_f32(ld16(p + 2)) * sc[g + i];
                    uint8_t sm[16]; km_unpack16(p + 4, sm);
                    uint8x16_t h0 = vld1q_u8(p + 16), h1 = vld1q_u8(p + 32);
                    const uint8_t *ql = p + 48;
                    for (int j = 0; j < 4; j++, ql += 32) {
                        int g0 = 2 * j, g1 = g0 + 1;
                        float32x4_t d1 = vdupq_n_f32(ds * sm[g0]), nm1 = vdupq_n_f32(-(dms * sm[8 + g0]));
                        float32x4_t d2 = vdupq_n_f32(ds * sm[g1]), nm2 = vdupq_n_f32(-(dms * sm[8 + g1]));
                        uint8x16_t q0 = vld1q_u8(ql), q1 = vld1q_u8(ql + 16);
                        uint8x16_t parts[4] = {
                            vorrq_u8(vandq_u8(q0, m4), q5_hi16(h0, g0)),
                            vorrq_u8(vandq_u8(q1, m4), q5_hi16(h1, g0)),
                            vorrq_u8(vshrq_n_u8(q0, 4), q5_hi16(h0, g1)),
                            vorrq_u8(vshrq_n_u8(q1, 4), q5_hi16(h1, g1))
                        };
                        for (int pp = 0; pp < 4; pp++) {
                            float32x4_t dv = pp < 2 ? d1 : d2, nmv = pp < 2 ? nm1 : nm2;
                            uint16x8_t qlo = vmovl_u8(vget_low_u8(parts[pp])), qhi = vmovl_u8(vget_high_u8(parts[pp]));
                            int c = j * 8 + pp * 2;
                            lo[i][c]     = vfmaq_f32(nmv, dv, vcvtq_f32_u32(vmovl_u16(vget_low_u16(qlo))));
                            hi[i][c]     = vfmaq_f32(nmv, dv, vcvtq_f32_u32(vmovl_u16(vget_high_u16(qlo))));
                            lo[i][c + 1] = vfmaq_f32(nmv, dv, vcvtq_f32_u32(vmovl_u16(vget_low_u16(qhi))));
                            hi[i][c + 1] = vfmaq_f32(nmv, dv, vcvtq_f32_u32(vmovl_u16(vget_high_u16(qhi))));
                        }
                    }
                }
                for (int c = 0; c < 32; c++) {
                    float32x4_t l4[4] = { lo[0][c], lo[1][c], lo[2][c], lo[3][c] };
                    float32x4_t h4[4] = { hi[0][c], hi[1][c], hi[2][c], hi[3][c] };
                    int k = bi * QK_K + c * 8;
                    p16_store4(l4, h4, dst + (size_t)(k / 2) * 16 + g);
                }
            }
        }
        return 1;
    }
    if (type != Q4_T_IQ1_S && type != Q4_T_IQ2_XXS) return 0;
    if (K % QK_K) return 0;
    const int nb = K / QK_K;
    const int bsz = type == Q4_T_IQ1_S ? 50 : 66;
    float sc[16];
    for (int r = 0; r < 16; r++) {
        if (r >= nrows) { sc[r] = 0; sw[r] = 0; continue; }
        const uint8_t *p = w + (size_t)r * rb;
        float bound = 0;
        for (int i = 0; i < nb; i++, p += bsz) {
            float d = fabsf(fp16_to_f32(ld16(p)));
            float m;
            if (type == Q4_T_IQ1_S) {
                int smax = 0;
                for (int ib = 0; ib < 8; ib++) { int s = (ld16(p + 34 + 2 * ib) >> 12) & 7; smax = s > smax ? s : smax; }
                m = d * (float)(2 * smax + 1) * 1.125f;
            } else {
                int smax = 0;
                for (int ib = 0; ib < 8; ib++) { int s = (int)(ld32(p + 2 + 8 * ib + 4) >> 28); smax = s > smax ? s : smax; }
                m = d * (0.5f + (float)smax) * 0.25f * 43.0f;   /* grid max 0x2b */
            }
            bound = m > bound ? m : bound;
        }
        sc[r] = p16_scale(bound, &sw[r]);
    }
    for (int g = 0; g < 16; g += 4) {
        const uint8_t *rp[4];
        for (int i = 0; i < 4; i++) rp[i] = g + i < nrows ? w + (size_t)(g + i) * rb : NULL;
        for (int bi = 0; bi < nb; bi++) {
            /* per row: 32 chunks of 8 values for this block */
            float32x4_t lo[4][32], hi[4][32];
            for (int i = 0; i < 4; i++) {
                if (!rp[i]) {
                    for (int c = 0; c < 32; c++) lo[i][c] = hi[i][c] = vdupq_n_f32(0);
                    continue;
                }
                const uint8_t *p = rp[i] + (size_t)bi * bsz;
                float d = fp16_to_f32(ld16(p));
                if (type == Q4_T_IQ1_S) {
                    const uint8_t *qs = p + 2, *qh = p + 34;
                    for (int ib = 0; ib < 8; ib++) {
                        uint16_t h = ld16(qh + 2 * ib);
                        float dl = d * (float)(2 * ((h >> 12) & 7) + 1);
                        float32x4_t dll = vdupq_n_f32(dl * sc[g + i]);
                        float32x4_t dd = vdupq_n_f32((h & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA);
                        for (int l = 0; l < 4; l++) {
                            unsigned idx = (unsigned)qs[4 * ib + l] | (((h >> (3 * l)) & 7) << 8);
                            const float *row = iq1s_lut_f32[idx];
                            lo[i][ib * 4 + l] = vmulq_f32(vaddq_f32(vld1q_f32(row), dd), dll);
                            hi[i][ib * 4 + l] = vmulq_f32(vaddq_f32(vld1q_f32(row + 4), dd), dll);
                        }
                    }
                } else {
                    const uint8_t *qs = p + 2;
                    for (int ib = 0; ib < 8; ib++) {
                        const uint8_t *aux = qs + 8 * ib;
                        uint32_t aux1 = ld32(aux + 4);
                        float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
                        float32x4_t dbv = vdupq_n_f32(db * sc[g + i]);
                        for (int l = 0; l < 4; l++) {
                            const float *gr = iq2xxs_lut_f32[aux[l]];
                            const float *sg = iq2_signs_f32[(aux1 >> (7 * l)) & 127];
                            lo[i][ib * 4 + l] = vmulq_f32(vmulq_f32(vld1q_f32(gr), dbv), vld1q_f32(sg));
                            hi[i][ib * 4 + l] = vmulq_f32(vmulq_f32(vld1q_f32(gr + 4), dbv), vld1q_f32(sg + 4));
                        }
                    }
                }
            }
            for (int c = 0; c < 32; c++) {
                float32x4_t l4[4] = { lo[0][c], lo[1][c], lo[2][c], lo[3][c] };
                float32x4_t h4[4] = { hi[0][c], hi[1][c], hi[2][c], hi[3][c] };
                int k = bi * QK_K + c * 8;
                p16_store4(l4, h4, dst + (size_t)(k / 2) * 16 + g);
            }
        }
    }
    return 1;
}

/* IQ1_M x int16 hi/lo via SMMLA, two rows per call (2026-12-20).
 * IQ1_M differs from IQ1_S by two 3-bit scales per 32-block (one per 16
 * weights) and a +-1/8 delta per 8 weights; per-8 x sums are not in the hl
 * layout, so the delta is folded into the weights instead:
 * 8*(grid + delta) = 8*grid +- 1 in {-9,-7,-1,1,7,9} (exact int8), and the
 * scale becomes dl/8. |c| <= 16*9*127*128 + 16*9*128 < 2^31.
 * Rows never share lanes: a lone row (w1 == w0) matches its paired value. */
static inline void iq1m_unpack(const uint8_t *w, float *d_out, uint16_t sc[4]) {
    const uint8_t *scales = w + 48;
    for (int k = 0; k < 4; k++) sc[k] = ld16(scales + 2 * k);
    uint16_t su = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                             ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    *d_out = fp16_to_f32(su);
}
static inline int8x8_t iq1m_group(const uint8_t *w, int ib, int l) {
    const uint8_t *qs = w + 4 * ib, *qh = w + 32 + 2 * ib;
    unsigned hb = l < 2 ? qh[0] : qh[1];
    unsigned sh = (l & 1) ? 4 : 0;
    unsigned idx = (unsigned)qs[l] | (((hb >> sh) & 0x0f) << 8);
    return vld1_s8(iq1m_grid_bytes[idx]);
}
static inline float iq1m_dl(float d, const uint16_t sc[4], int ib, int half) {
    return d * (float)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3 * half)) & 7) + 1);
}

void q4_dot_2row_iq1_m_hl(const uint8_t *w0, const uint8_t *w1,
                          const int8_t *xhl, const float *dy, const float *bs,
                          uint64_t n, float *out) {
    (void) bs;
    uint64_t nb = n / QK_K;
    float32x4_t sv = vdupq_n_f32(0);
    for (uint64_t i = 0; i < nb; i++, w0 += 56, w1 += 56, xhl += 2 * QK_K, dy += 8) {
        float d0, d1; uint16_t sc0[4], sc1[4];
        iq1m_unpack(w0, &d0, sc0);
        iq1m_unpack(w1, &d1, sc1);
        for (int ib = 0; ib < 8; ib++) {
            const int8_t *xa = xhl + 64 * ib;
            int32x4_t aA = vdupq_n_s32(0), aB = vdupq_n_s32(0);
            for (int l = 0; l < 2; l++)
                aA = vmmlaq_s32(aA, vld1q_s8(xa + 16 * l),
                                vcombine_s8(iq1m_group(w0, ib, l), iq1m_group(w1, ib, l)));
            for (int l = 2; l < 4; l++)
                aB = vmmlaq_s32(aB, vld1q_s8(xa + 16 * l),
                                vcombine_s8(iq1m_group(w0, ib, l), iq1m_group(w1, ib, l)));
            int32x4_t t = vcombine_s32(vget_low_s32(aA), vget_low_s32(aB));
            int32x4_t v = vcombine_s32(vget_high_s32(aA), vget_high_s32(aB));
            int32x4_t c = vaddq_s32(vshlq_n_s32(t, 7), v);
            float k = dy[ib] * 0.125f;
            float s4[4] = { iq1m_dl(d0, sc0, ib, 0) * k, iq1m_dl(d1, sc1, ib, 0) * k,
                            iq1m_dl(d0, sc0, ib, 1) * k, iq1m_dl(d1, sc1, ib, 1) * k };
            sv = vfmaq_f32(sv, vcvtq_f32_s32(c), vld1q_f32(s4));
        }
    }
    out[0] = vgetq_lane_f32(sv, 0) + vgetq_lane_f32(sv, 2);
    out[1] = vgetq_lane_f32(sv, 1) + vgetq_lane_f32(sv, 3);
}

/* Multi-token IQ1_M: weight groups and per-half scales are built once per
 * row pair per block and reused for up to 4 tokens (same arithmetic per
 * token as the single-token kernel, so results are bit-identical). */
static inline __attribute__((always_inline)) void
iq1m_hl_mt(const int NT, const uint8_t *w0, const uint8_t *w1,
           const int8_t *const *xs, const float *const *dys,
           uint64_t n, float *out) {
    uint64_t nb = n / QK_K;
    float32x4_t sv[4];
    for (int t = 0; t < NT; t++) sv[t] = vdupq_n_f32(0);
    for (uint64_t i = 0; i < nb; i++, w0 += 56, w1 += 56) {
        float d0, d1; uint16_t sc0[4], sc1[4];
        iq1m_unpack(w0, &d0, sc0);
        iq1m_unpack(w1, &d1, sc1);
        for (int ib = 0; ib < 8; ib++) {
            int8x16_t wv[4];
            for (int l = 0; l < 4; l++)
                wv[l] = vcombine_s8(iq1m_group(w0, ib, l), iq1m_group(w1, ib, l));
            float base4[4] = { iq1m_dl(d0, sc0, ib, 0), iq1m_dl(d1, sc1, ib, 0),
                               iq1m_dl(d0, sc0, ib, 1), iq1m_dl(d1, sc1, ib, 1) };
            for (int t = 0; t < NT; t++) {
                const float *dy = dys[t] + i * 8;
                const int8_t *xa = xs[t] + i * 2 * QK_K + 64 * ib;
                int32x4_t aA = vdupq_n_s32(0), aB = vdupq_n_s32(0);
                for (int l = 0; l < 2; l++)
                    aA = vmmlaq_s32(aA, vld1q_s8(xa + 16 * l), wv[l]);
                for (int l = 2; l < 4; l++)
                    aB = vmmlaq_s32(aB, vld1q_s8(xa + 16 * l), wv[l]);
                int32x4_t tt = vcombine_s32(vget_low_s32(aA), vget_low_s32(aB));
                int32x4_t vv = vcombine_s32(vget_high_s32(aA), vget_high_s32(aB));
                int32x4_t c = vaddq_s32(vshlq_n_s32(tt, 7), vv);
                float k = dy[ib] * 0.125f;
                float s4[4] = { base4[0] * k, base4[1] * k, base4[2] * k, base4[3] * k };
                sv[t] = vfmaq_f32(sv[t], vcvtq_f32_s32(c), vld1q_f32(s4));
            }
        }
    }
    for (int t = 0; t < NT; t++) {
        out[2 * t]     = vgetq_lane_f32(sv[t], 0) + vgetq_lane_f32(sv[t], 2);
        out[2 * t + 1] = vgetq_lane_f32(sv[t], 1) + vgetq_lane_f32(sv[t], 3);
    }
}

void q4_dot_2row_iq1_m_hl_mt(const uint8_t *w0, const uint8_t *w1,
                             const int8_t *const *xs, const float *const *dys,
                             const float *const *bss, uint64_t n, int nt, float *out) {
    (void) bss;
#define C4(K) iq1m_hl_mt(K, w0, w1, xs, dys, n, out)
    Q4_MT_DISPATCH(C4)
#undef C4
}

/* ---- Routed-expert int8 kernels (SDOT T=1 & SMMLA T=2) -----------------
 * Per-token arithmetic matches between i8 (vdotq_s32) and i8x2 (vmmlaq_s32),
 * so T=2 outputs are bit-identical to two T=1 calls. */

static inline int8x16_t iq2_signed_row16(const uint8_t *g0, const uint8_t *g1,
                                         unsigned si0, unsigned si1) {
    int8x16_t g = vreinterpretq_s8_u8(vcombine_u8(vld1_u8(g0), vld1_u8(g1)));
    int8x16_t s = vcombine_s8(vld1_s8(iq2_signs_s8[si0]), vld1_s8(iq2_signs_s8[si1]));
    return vmulq_s8(g, s);
}

void q4_dot_2row_iq1_s_i8(const uint8_t *w0, const uint8_t *w1, const int8_t *xq,
                          const float *dy, const float *bs, uint64_t n, float *out) {
    uint64_t nb = n / QK_K;
    float32x4_t sv = vdupq_n_f32(0);
    float sd0 = 0.0f, sd1 = 0.0f;
    for (uint64_t i = 0; i < nb; i++, w0 += 50, w1 += 50, xq += QK_K, dy += 8, bs += 8) {
        float d0 = fp16_to_f32(ld16(w0)), d1 = fp16_to_f32(ld16(w1));
        const uint8_t *qs0 = w0 + 2, *qs1 = w1 + 2;
        const uint8_t *qh0 = w0 + 34, *qh1 = w1 + 34;
        for (int ib = 0; ib < 8; ib += 2) {
            int32x4_t acc0[2], acc1[2];
            float dl0[2], dl1[2];
            for (int u = 0; u < 2; u++) {
                int b = ib + u;
                uint16_t h0 = ld16(qh0 + 2 * b), h1 = ld16(qh1 + 2 * b);
                unsigned s0 = h0 >> 12, s1 = h1 >> 12;
                dl0[u] = d0 * iq1s_sc16[s0];
                dl1[u] = d1 * iq1s_sc16[s1];
                sd0 += (d0 * iq1s_dl16[s0]) * bs[b];
                sd1 += (d1 * iq1s_dl16[s1]) * bs[b];
                uint32_t q0 = ld32(qs0 + 4 * b), q1 = ld32(qs1 + 4 * b);
                int8x16_t x0 = vld1q_s8(xq + 32 * b);
                int8x16_t x1 = vld1q_s8(xq + 32 * b + 16);
                unsigned i00 = (q0 & 0xffu) | ((h0 & 7u) << 8);
                unsigned i01 = ((q0 >> 8) & 0xffu) | (((h0 >> 3) & 7u) << 8);
                unsigned i02 = ((q0 >> 16) & 0xffu) | (((h0 >> 6) & 7u) << 8);
                unsigned i03 = ((q0 >> 24) & 0xffu) | (((h0 >> 9) & 7u) << 8);
                unsigned i10 = (q1 & 0xffu) | ((h1 & 7u) << 8);
                unsigned i11 = ((q1 >> 8) & 0xffu) | (((h1 >> 3) & 7u) << 8);
                unsigned i12 = ((q1 >> 16) & 0xffu) | (((h1 >> 6) & 7u) << 8);
                unsigned i13 = ((q1 >> 24) & 0xffu) | (((h1 >> 9) & 7u) << 8);
                int8x16_t w0a = vcombine_s8(vld1_s8(iq1s_grid_bytes[i00]), vld1_s8(iq1s_grid_bytes[i01]));
                int8x16_t w0b = vcombine_s8(vld1_s8(iq1s_grid_bytes[i02]), vld1_s8(iq1s_grid_bytes[i03]));
                int8x16_t w1a = vcombine_s8(vld1_s8(iq1s_grid_bytes[i10]), vld1_s8(iq1s_grid_bytes[i11]));
                int8x16_t w1b = vcombine_s8(vld1_s8(iq1s_grid_bytes[i12]), vld1_s8(iq1s_grid_bytes[i13]));
                int32x4_t d00 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x0, w0a), x1, w0b);
                int32x4_t d10 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x0, w1a), x1, w1b);
                acc0[u] = d00; acc1[u] = d10;
            }
            int32x4_t p0 = vpaddq_s32(acc0[0], acc1[0]);
            int32x4_t p1 = vpaddq_s32(acc0[1], acc1[1]);
            int32x4_t c4 = vpaddq_s32(p0, p1);
            float s4[4] = { dl0[0] * dy[ib], dl1[0] * dy[ib],
                            dl0[1] * dy[ib + 1], dl1[1] * dy[ib + 1] };
            sv = vfmaq_f32(sv, vcvtq_f32_s32(c4), vld1q_f32(s4));
        }
    }
    out[0] = (vgetq_lane_f32(sv, 0) + vgetq_lane_f32(sv, 2)) + sd0;
    out[1] = (vgetq_lane_f32(sv, 1) + vgetq_lane_f32(sv, 3)) + sd1;
}

void q4_dot_2row_iq1_s_i8x2(const uint8_t *w0, const uint8_t *w1, const int8_t *xi,
                            const float *dy0, const float *dy1, const float *bs0,
                            const float *bs1, uint64_t n, float *out) {
    uint64_t nb = n / QK_K;
    float32x4_t sv0 = vdupq_n_f32(0), sv1 = vdupq_n_f32(0);
    float sd00 = 0.0f, sd01 = 0.0f, sd10 = 0.0f, sd11 = 0.0f;
    for (uint64_t i = 0; i < nb; i++, w0 += 50, w1 += 50, xi += 2 * QK_K,
             dy0 += 8, dy1 += 8, bs0 += 8, bs1 += 8) {
        float d0 = fp16_to_f32(ld16(w0)), d1 = fp16_to_f32(ld16(w1));
        const uint8_t *qs0 = w0 + 2, *qs1 = w1 + 2;
        const uint8_t *qh0 = w0 + 34, *qh1 = w1 + 34;
        for (int ib = 0; ib < 8; ib += 2) {
            int32x4_t acc[2];
            float dl0[2], dl1[2];
            for (int u = 0; u < 2; u++) {
                int b = ib + u;
                uint16_t h0 = ld16(qh0 + 2 * b), h1 = ld16(qh1 + 2 * b);
                unsigned s0 = h0 >> 12, s1 = h1 >> 12;
                dl0[u] = d0 * iq1s_sc16[s0];
                dl1[u] = d1 * iq1s_sc16[s1];
                float e0 = d0 * iq1s_dl16[s0], e1 = d1 * iq1s_dl16[s1];
                sd00 += e0 * bs0[b]; sd01 += e1 * bs0[b];
                sd10 += e0 * bs1[b]; sd11 += e1 * bs1[b];
                uint32_t q0 = ld32(qs0 + 4 * b), q1 = ld32(qs1 + 4 * b);
                int32x4_t a = vdupq_n_s32(0);
                const int8_t *xa = xi + 64 * b;
                for (int l = 0; l < 4; l++) {
                    unsigned i0 = ((q0 >> (8 * l)) & 0xffu) | (((h0 >> (3 * l)) & 7u) << 8);
                    unsigned i1 = ((q1 >> (8 * l)) & 0xffu) | (((h1 >> (3 * l)) & 7u) << 8);
                    int8x16_t wv = vcombine_s8(vld1_s8(iq1s_grid_bytes[i0]),
                                               vld1_s8(iq1s_grid_bytes[i1]));
                    a = vmmlaq_s32(a, vld1q_s8(xa + 16 * l), wv);
                }
                acc[u] = a;
            }
            int32x4_t c0 = vcombine_s32(vget_low_s32(acc[0]), vget_low_s32(acc[1]));
            int32x4_t c1 = vcombine_s32(vget_high_s32(acc[0]), vget_high_s32(acc[1]));
            float s04[4] = { dl0[0] * dy0[ib], dl1[0] * dy0[ib],
                             dl0[1] * dy0[ib + 1], dl1[1] * dy0[ib + 1] };
            float s14[4] = { dl0[0] * dy1[ib], dl1[0] * dy1[ib],
                             dl0[1] * dy1[ib + 1], dl1[1] * dy1[ib + 1] };
            sv0 = vfmaq_f32(sv0, vcvtq_f32_s32(c0), vld1q_f32(s04));
            sv1 = vfmaq_f32(sv1, vcvtq_f32_s32(c1), vld1q_f32(s14));
        }
    }
    out[0] = (vgetq_lane_f32(sv0, 0) + vgetq_lane_f32(sv0, 2)) + sd00;
    out[1] = (vgetq_lane_f32(sv0, 1) + vgetq_lane_f32(sv0, 3)) + sd01;
    out[2] = (vgetq_lane_f32(sv1, 0) + vgetq_lane_f32(sv1, 2)) + sd10;
    out[3] = (vgetq_lane_f32(sv1, 1) + vgetq_lane_f32(sv1, 3)) + sd11;
}

void q4_dot_2row_iq1_m_i8(const uint8_t *w0, const uint8_t *w1, const int8_t *xq,
                          const float *dy, const float *bs, uint64_t n, float *out) {
    (void)bs;
    uint64_t nb = n / QK_K;
    float32x4_t sv = vdupq_n_f32(0);
    for (uint64_t i = 0; i < nb; i++, w0 += 56, w1 += 56, xq += QK_K, dy += 8) {
        float d0, d1; uint16_t sc0[4], sc1[4];
        iq1m_unpack(w0, &d0, sc0);
        iq1m_unpack(w1, &d1, sc1);
        for (int ib = 0; ib < 8; ib++) {
            int8x16_t x0 = vld1q_s8(xq + 32 * ib);
            int8x16_t x1 = vld1q_s8(xq + 32 * ib + 16);
            int8x16_t w0a = vcombine_s8(iq1m_group(w0, ib, 0), iq1m_group(w0, ib, 1));
            int8x16_t w0b = vcombine_s8(iq1m_group(w0, ib, 2), iq1m_group(w0, ib, 3));
            int8x16_t w1a = vcombine_s8(iq1m_group(w1, ib, 0), iq1m_group(w1, ib, 1));
            int8x16_t w1b = vcombine_s8(iq1m_group(w1, ib, 2), iq1m_group(w1, ib, 3));
            int32x4_t c4 = vpaddq_s32(
                vpaddq_s32(vdotq_s32(vdupq_n_s32(0), x0, w0a), vdotq_s32(vdupq_n_s32(0), x0, w1a)),
                vpaddq_s32(vdotq_s32(vdupq_n_s32(0), x1, w0b), vdotq_s32(vdupq_n_s32(0), x1, w1b)));
            float k = dy[ib] * 0.125f;
            float s4[4] = { iq1m_dl(d0, sc0, ib, 0) * k, iq1m_dl(d1, sc1, ib, 0) * k,
                            iq1m_dl(d0, sc0, ib, 1) * k, iq1m_dl(d1, sc1, ib, 1) * k };
            sv = vfmaq_f32(sv, vcvtq_f32_s32(c4), vld1q_f32(s4));
        }
    }
    out[0] = vgetq_lane_f32(sv, 0) + vgetq_lane_f32(sv, 2);
    out[1] = vgetq_lane_f32(sv, 1) + vgetq_lane_f32(sv, 3);
}

void q4_dot_2row_iq1_m_i8x2(const uint8_t *w0, const uint8_t *w1, const int8_t *xi,
                            const float *dy0, const float *dy1, uint64_t n, float *out) {
    uint64_t nb = n / QK_K;
    float32x4_t sv0 = vdupq_n_f32(0), sv1 = vdupq_n_f32(0);
    for (uint64_t i = 0; i < nb; i++, w0 += 56, w1 += 56, xi += 2 * QK_K, dy0 += 8, dy1 += 8) {
        float d0, d1; uint16_t sc0[4], sc1[4];
        iq1m_unpack(w0, &d0, sc0);
        iq1m_unpack(w1, &d1, sc1);
        for (int ib = 0; ib < 8; ib++) {
            const int8_t *xa = xi + 64 * ib;
            int32x4_t aA = vdupq_n_s32(0), aB = vdupq_n_s32(0);
            for (int l = 0; l < 2; l++)
                aA = vmmlaq_s32(aA, vld1q_s8(xa + 16 * l),
                                vcombine_s8(iq1m_group(w0, ib, l), iq1m_group(w1, ib, l)));
            for (int l = 2; l < 4; l++)
                aB = vmmlaq_s32(aB, vld1q_s8(xa + 16 * l),
                                vcombine_s8(iq1m_group(w0, ib, l), iq1m_group(w1, ib, l)));
            int32x4_t c0 = vcombine_s32(vget_low_s32(aA), vget_low_s32(aB));
            int32x4_t c1 = vcombine_s32(vget_high_s32(aA), vget_high_s32(aB));
            float k0 = dy0[ib] * 0.125f, k1 = dy1[ib] * 0.125f;
            float l0 = iq1m_dl(d0, sc0, ib, 0), l1 = iq1m_dl(d1, sc1, ib, 0);
            float h0 = iq1m_dl(d0, sc0, ib, 1), h1 = iq1m_dl(d1, sc1, ib, 1);
            float s04[4] = { l0 * k0, l1 * k0, h0 * k0, h1 * k0 };
            float s14[4] = { l0 * k1, l1 * k1, h0 * k1, h1 * k1 };
            sv0 = vfmaq_f32(sv0, vcvtq_f32_s32(c0), vld1q_f32(s04));
            sv1 = vfmaq_f32(sv1, vcvtq_f32_s32(c1), vld1q_f32(s14));
        }
    }
    out[0] = vgetq_lane_f32(sv0, 0) + vgetq_lane_f32(sv0, 2);
    out[1] = vgetq_lane_f32(sv0, 1) + vgetq_lane_f32(sv0, 3);
    out[2] = vgetq_lane_f32(sv1, 0) + vgetq_lane_f32(sv1, 2);
    out[3] = vgetq_lane_f32(sv1, 1) + vgetq_lane_f32(sv1, 3);
}


void q4_dot_2row_iq2_xxs_i8(const uint8_t *w0, const uint8_t *w1, const int8_t *xq,
                            const float *dy, const float *bs, uint64_t n, float *out) {
    (void)bs;
    uint64_t nb = n / QK_K;
    float32x4_t sv = vdupq_n_f32(0);
    for (uint64_t i = 0; i < nb; i++, w0 += 66, w1 += 66, xq += QK_K, dy += 8) {
        float d0 = fp16_to_f32(ld16(w0)), d1 = fp16_to_f32(ld16(w1));
        const uint8_t *q0 = w0 + 2, *q1 = w1 + 2;
        for (int ib = 0; ib < 8; ib += 2) {
            int32x4_t acc0[2], acc1[2];
            float db0[2], db1[2];
            for (int u = 0; u < 2; u++) {
                int b = ib + u;
                const uint8_t *a0 = q0 + 8 * b, *a1 = q1 + 8 * b;
                uint32_t x0v = ld32(a0 + 4), x1v = ld32(a1 + 4);
                db0[u] = d0 * iq2_sc16[x0v >> 28];
                db1[u] = d1 * iq2_sc16[x1v >> 28];
                int8x16_t x0 = vld1q_s8(xq + 32 * b);
                int8x16_t x1 = vld1q_s8(xq + 32 * b + 16);
                int8x16_t w0a = iq2_signed_row16(iq2xxs_grid_bytes[a0[0]], iq2xxs_grid_bytes[a0[1]],
                                                 x0v & 127u, (x0v >> 7) & 127u);
                int8x16_t w0b = iq2_signed_row16(iq2xxs_grid_bytes[a0[2]], iq2xxs_grid_bytes[a0[3]],
                                                 (x0v >> 14) & 127u, (x0v >> 21) & 127u);
                int8x16_t w1a = iq2_signed_row16(iq2xxs_grid_bytes[a1[0]], iq2xxs_grid_bytes[a1[1]],
                                                 x1v & 127u, (x1v >> 7) & 127u);
                int8x16_t w1b = iq2_signed_row16(iq2xxs_grid_bytes[a1[2]], iq2xxs_grid_bytes[a1[3]],
                                                 (x1v >> 14) & 127u, (x1v >> 21) & 127u);
                acc0[u] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x0, w0a), x1, w0b);
                acc1[u] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), x0, w1a), x1, w1b);
            }
            int32x4_t c4 = vpaddq_s32(vpaddq_s32(acc0[0], acc1[0]), vpaddq_s32(acc0[1], acc1[1]));
            float s4[4] = { db0[0] * dy[ib], db1[0] * dy[ib],
                            db0[1] * dy[ib + 1], db1[1] * dy[ib + 1] };
            sv = vfmaq_f32(sv, vcvtq_f32_s32(c4), vld1q_f32(s4));
        }
    }
    out[0] = vgetq_lane_f32(sv, 0) + vgetq_lane_f32(sv, 2);
    out[1] = vgetq_lane_f32(sv, 1) + vgetq_lane_f32(sv, 3);
}

void q4_dot_2row_iq2_xxs_i8x2(const uint8_t *w0, const uint8_t *w1, const int8_t *xi,
                              const float *dy0, const float *dy1, uint64_t n, float *out) {
    uint64_t nb = n / QK_K;
    float32x4_t sv0 = vdupq_n_f32(0), sv1 = vdupq_n_f32(0);
    for (uint64_t i = 0; i < nb; i++, w0 += 66, w1 += 66, xi += 2 * QK_K, dy0 += 8, dy1 += 8) {
        float d0 = fp16_to_f32(ld16(w0)), d1 = fp16_to_f32(ld16(w1));
        const uint8_t *q0 = w0 + 2, *q1 = w1 + 2;
        for (int ib = 0; ib < 8; ib += 2) {
            int32x4_t acc[2];
            float db0[2], db1[2];
            for (int u = 0; u < 2; u++) {
                int b = ib + u;
                const uint8_t *a0 = q0 + 8 * b, *a1 = q1 + 8 * b;
                uint32_t x0 = ld32(a0 + 4), x1 = ld32(a1 + 4);
                db0[u] = d0 * iq2_sc16[x0 >> 28];
                db1[u] = d1 * iq2_sc16[x1 >> 28];
                int32x4_t a = vdupq_n_s32(0);
                const int8_t *xa = xi + 64 * b;
                for (int l = 0; l < 4; l++) {
                    int8x16_t wv = iq2_signed16(iq2xxs_grid_bytes[a0[l]], iq2xxs_grid_bytes[a1[l]],
                                                (x0 >> (7 * l)) & 127u, (x1 >> (7 * l)) & 127u);
                    a = vmmlaq_s32(a, vld1q_s8(xa + 16 * l), wv);
                }
                acc[u] = a;
            }
            int32x4_t c0 = vcombine_s32(vget_low_s32(acc[0]), vget_low_s32(acc[1]));
            int32x4_t c1 = vcombine_s32(vget_high_s32(acc[0]), vget_high_s32(acc[1]));
            float s04[4] = { db0[0] * dy0[ib], db1[0] * dy0[ib],
                             db0[1] * dy0[ib + 1], db1[1] * dy0[ib + 1] };
            float s14[4] = { db0[0] * dy1[ib], db1[0] * dy1[ib],
                             db0[1] * dy1[ib + 1], db1[1] * dy1[ib + 1] };
            sv0 = vfmaq_f32(sv0, vcvtq_f32_s32(c0), vld1q_f32(s04));
            sv1 = vfmaq_f32(sv1, vcvtq_f32_s32(c1), vld1q_f32(s14));
        }
    }
    out[0] = vgetq_lane_f32(sv0, 0) + vgetq_lane_f32(sv0, 2);
    out[1] = vgetq_lane_f32(sv0, 1) + vgetq_lane_f32(sv0, 3);
    out[2] = vgetq_lane_f32(sv1, 0) + vgetq_lane_f32(sv1, 2);
    out[3] = vgetq_lane_f32(sv1, 1) + vgetq_lane_f32(sv1, 3);
}


void q4_dot_2row_iq2_xs_i8(const uint8_t *w0, const uint8_t *w1, const int8_t *xq,
                           const float *dy, const float *bs, uint64_t n, float *out) {
    (void)bs;
    uint64_t nb = n / QK_K;
    float32x4_t sv = vdupq_n_f32(0);
    for (uint64_t i = 0; i < nb; i++, w0 += 74, w1 += 74, xq += QK_K, dy += 8) {
        float d0 = fp16_to_f32(ld16(w0)), d1 = fp16_to_f32(ld16(w1));
        const uint8_t *q0 = w0 + 2, *q1 = w1 + 2;
        const uint8_t *sc0 = w0 + 66, *sc1 = w1 + 66;
        for (int ib = 0; ib < 8; ib++) {
            uint16_t e00 = ld16(q0 + 8 * ib + 0), e01 = ld16(q0 + 8 * ib + 2);
            uint16_t e02 = ld16(q0 + 8 * ib + 4), e03 = ld16(q0 + 8 * ib + 6);
            uint16_t e10 = ld16(q1 + 8 * ib + 0), e11 = ld16(q1 + 8 * ib + 2);
            uint16_t e12 = ld16(q1 + 8 * ib + 4), e13 = ld16(q1 + 8 * ib + 6);
            int8x16_t x0 = vld1q_s8(xq + 32 * ib);
            int8x16_t x1 = vld1q_s8(xq + 32 * ib + 16);
            int8x16_t w0a = iq2_signed_row16(iq2xs_grid_bytes[e00 & 511], iq2xs_grid_bytes[e01 & 511], e00 >> 9, e01 >> 9);
            int8x16_t w0b = iq2_signed_row16(iq2xs_grid_bytes[e02 & 511], iq2xs_grid_bytes[e03 & 511], e02 >> 9, e03 >> 9);
            int8x16_t w1a = iq2_signed_row16(iq2xs_grid_bytes[e10 & 511], iq2xs_grid_bytes[e11 & 511], e10 >> 9, e11 >> 9);
            int8x16_t w1b = iq2_signed_row16(iq2xs_grid_bytes[e12 & 511], iq2xs_grid_bytes[e13 & 511], e12 >> 9, e13 >> 9);
            int32x4_t c4 = vpaddq_s32(
                vpaddq_s32(vdotq_s32(vdupq_n_s32(0), x0, w0a), vdotq_s32(vdupq_n_s32(0), x0, w1a)),
                vpaddq_s32(vdotq_s32(vdupq_n_s32(0), x1, w0b), vdotq_s32(vdupq_n_s32(0), x1, w1b)));
            float s4[4] = { d0 * iq2_sc16[sc0[ib] & 15] * dy[ib],
                            d1 * iq2_sc16[sc1[ib] & 15] * dy[ib],
                            d0 * iq2_sc16[sc0[ib] >> 4] * dy[ib],
                            d1 * iq2_sc16[sc1[ib] >> 4] * dy[ib] };
            sv = vfmaq_f32(sv, vcvtq_f32_s32(c4), vld1q_f32(s4));
        }
    }
    out[0] = vgetq_lane_f32(sv, 0) + vgetq_lane_f32(sv, 2);
    out[1] = vgetq_lane_f32(sv, 1) + vgetq_lane_f32(sv, 3);
}

void q4_dot_2row_iq2_xs_i8x2(const uint8_t *w0, const uint8_t *w1, const int8_t *xi,
                             const float *dy0, const float *dy1, uint64_t n, float *out) {
    uint64_t nb = n / QK_K;
    float32x4_t sv0 = vdupq_n_f32(0), sv1 = vdupq_n_f32(0);
    for (uint64_t i = 0; i < nb; i++, w0 += 74, w1 += 74, xi += 2 * QK_K, dy0 += 8, dy1 += 8) {
        float d0 = fp16_to_f32(ld16(w0)), d1 = fp16_to_f32(ld16(w1));
        const uint8_t *q0 = w0 + 2, *q1 = w1 + 2;
        const uint8_t *sc0 = w0 + 66, *sc1 = w1 + 66;
        for (int ib = 0; ib < 8; ib++) {
            int32x4_t acc[2];
            const int8_t *xa = xi + 64 * ib;
            for (int hh = 0; hh < 2; hh++) {
                int32x4_t a = vdupq_n_s32(0);
                for (int l = 2 * hh; l < 2 * hh + 2; l++) {
                    uint16_t e0 = ld16(q0 + 8 * ib + 2 * l), e1 = ld16(q1 + 8 * ib + 2 * l);
                    int8x16_t wv = iq2_signed16(iq2xs_grid_bytes[e0 & 511], iq2xs_grid_bytes[e1 & 511],
                                                e0 >> 9, e1 >> 9);
                    a = vmmlaq_s32(a, vld1q_s8(xa + 16 * l), wv);
                }
                acc[hh] = a;
            }
            int32x4_t c0 = vcombine_s32(vget_low_s32(acc[0]), vget_low_s32(acc[1]));
            int32x4_t c1 = vcombine_s32(vget_high_s32(acc[0]), vget_high_s32(acc[1]));
            float k00 = d0 * iq2_sc16[sc0[ib] & 15];
            float k10 = d1 * iq2_sc16[sc1[ib] & 15];
            float k01 = d0 * iq2_sc16[sc0[ib] >> 4];
            float k11 = d1 * iq2_sc16[sc1[ib] >> 4];
            float s04[4] = { k00 * dy0[ib], k10 * dy0[ib], k01 * dy0[ib], k11 * dy0[ib] };
            float s14[4] = { k00 * dy1[ib], k10 * dy1[ib], k01 * dy1[ib], k11 * dy1[ib] };
            sv0 = vfmaq_f32(sv0, vcvtq_f32_s32(c0), vld1q_f32(s04));
            sv1 = vfmaq_f32(sv1, vcvtq_f32_s32(c1), vld1q_f32(s14));
        }
    }
    out[0] = vgetq_lane_f32(sv0, 0) + vgetq_lane_f32(sv0, 2);
    out[1] = vgetq_lane_f32(sv0, 1) + vgetq_lane_f32(sv0, 3);
    out[2] = vgetq_lane_f32(sv1, 0) + vgetq_lane_f32(sv1, 2);
    out[3] = vgetq_lane_f32(sv1, 1) + vgetq_lane_f32(sv1, 3);
}

/* ---- 4-row IQ2_XS hl SMMLA kernel (bit-identical to 2x 2row) ----
 * Load xhl/dy once per block and run two independent SMMLA accumulator
 * chains (w0,w1) and (w2,w3). Only IQ2_XS beat 2row on both prime and eff. */
void q4_dot_4row_iq2_xs_hl(const uint8_t *w0, const uint8_t *w1,
                           const uint8_t *w2, const uint8_t *w3,
                           const int8_t *xhl, const float *dy, const float *bs,
                           uint64_t n, float *out) {
    (void)bs;
    uint64_t nb = n / QK_K;
    float32x4_t sv01 = vdupq_n_f32(0), sv23 = vdupq_n_f32(0);
    for (uint64_t i = 0; i < nb; i++, w0 += 74, w1 += 74, w2 += 74, w3 += 74,
             xhl += 2 * QK_K, dy += 8) {
        float d0 = fp16_to_f32(ld16(w0)), d1 = fp16_to_f32(ld16(w1));
        float d2 = fp16_to_f32(ld16(w2)), d3 = fp16_to_f32(ld16(w3));
        const uint8_t *q0 = w0 + 2, *q1 = w1 + 2, *q2 = w2 + 2, *q3 = w3 + 2;
        const uint8_t *sc0 = w0 + 66, *sc1 = w1 + 66, *sc2 = w2 + 66, *sc3 = w3 + 66;
        for (int ib = 0; ib < 8; ib++) {
            int32x4_t a01[2], a23[2];
            const int8_t *xa = xhl + 64 * ib;
            for (int hh = 0; hh < 2; hh++) {
                int32x4_t c01 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
                for (int l = 2 * hh; l < 2 * hh + 2; l++) {
                    int8x16_t xv = vld1q_s8(xa + 16 * l);
                    uint16_t e0 = ld16(q0 + 8 * ib + 2 * l), e1 = ld16(q1 + 8 * ib + 2 * l);
                    uint16_t e2 = ld16(q2 + 8 * ib + 2 * l), e3 = ld16(q3 + 8 * ib + 2 * l);
                    int8x16_t w01 = iq2_signed16(iq2xs_grid_bytes[e0 & 511], iq2xs_grid_bytes[e1 & 511],
                                                 e0 >> 9, e1 >> 9);
                    int8x16_t w23 = iq2_signed16(iq2xs_grid_bytes[e2 & 511], iq2xs_grid_bytes[e3 & 511],
                                                 e2 >> 9, e3 >> 9);
                    c01 = vmmlaq_s32(c01, xv, w01);
                    c23 = vmmlaq_s32(c23, xv, w23);
                }
                a01[hh] = c01; a23[hh] = c23;
            }
            int32x4_t t01 = vcombine_s32(vget_low_s32(a01[0]), vget_low_s32(a01[1]));
            int32x4_t v01 = vcombine_s32(vget_high_s32(a01[0]), vget_high_s32(a01[1]));
            int32x4_t c01 = vaddq_s32(vshlq_n_s32(t01, 7), v01);
            int32x4_t t23 = vcombine_s32(vget_low_s32(a23[0]), vget_low_s32(a23[1]));
            int32x4_t v23 = vcombine_s32(vget_high_s32(a23[0]), vget_high_s32(a23[1]));
            int32x4_t c23 = vaddq_s32(vshlq_n_s32(t23, 7), v23);
            float dyb = dy[ib];
            float s01[4] = { d0 * iq2_sc16[sc0[ib] & 15] * dyb, d1 * iq2_sc16[sc1[ib] & 15] * dyb,
                             d0 * iq2_sc16[sc0[ib] >> 4] * dyb, d1 * iq2_sc16[sc1[ib] >> 4] * dyb };
            float s23[4] = { d2 * iq2_sc16[sc2[ib] & 15] * dyb, d3 * iq2_sc16[sc3[ib] & 15] * dyb,
                             d2 * iq2_sc16[sc2[ib] >> 4] * dyb, d3 * iq2_sc16[sc3[ib] >> 4] * dyb };
            sv01 = vfmaq_f32(sv01, vcvtq_f32_s32(c01), vld1q_f32(s01));
            sv23 = vfmaq_f32(sv23, vcvtq_f32_s32(c23), vld1q_f32(s23));
        }
    }
    out[0] = vgetq_lane_f32(sv01, 0) + vgetq_lane_f32(sv01, 2);
    out[1] = vgetq_lane_f32(sv01, 1) + vgetq_lane_f32(sv01, 3);
    out[2] = vgetq_lane_f32(sv23, 0) + vgetq_lane_f32(sv23, 2);
    out[3] = vgetq_lane_f32(sv23, 1) + vgetq_lane_f32(sv23, 3);
}

#include "quant_more.h"
#include "xpack.h"
