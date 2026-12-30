/* Fast in-memory layouts for the 1-3 bit expert formats (included at the end of quant.c).
 * The GGUF formats are looked up in grids of 8-element groups; here the same weights are
 * stored as plain codes, eight rows interleaved, so eight rows need only shifts and one
 * table per 16 weights. No information is lost.
 * Per 8 rows and 256 columns: d f16[8] | 8 x (32 columns):
 *   IQ1_S           { scale+shift 4 bits x 8 rows, 2-bit codes[64] }
 *   IQ1_M           { scale+2 shifts, one byte x 8 rows x 2 halves, 2-bit codes[64] }
 *   IQ2_XXS         { scale 4 bits x 8, 2-bit magnitudes[64], signs[32] }
 *   IQ2_XS, IQ2_S   { scale 4 bits x 8 x 2 halves, 2-bit magnitudes[64], signs[32] }
 * Q2_0:   per 64 columns { d f16[8], 2-bit codes[128] };  IQ4_NL: per 32 { d f16[8], nibbles[128] }
 * Code bytes of a row pair: byte i holds columns i, 8+i, 16+i, 24+i of the group. */
static uint64_t xp_iq1[2048], xp_xxs[256], xp_xs[512], xp_s[1024], xp_spr[256], xp_c2[256];
__attribute__((constructor)) static void xp_init(void) {
    for (int i = 0; i < 2048; i++) for (int j = 0; j < 8; j++) xp_iq1[i] |= (uint64_t)(iq1s_grid_bytes[i][j] + 1) << (8 * j);
#define XP_MAG(v) ((uint64_t)((v) == 8 ? 0 : (v) == 25 ? 1 : 2))
    for (int i = 0; i < 256; i++) for (int j = 0; j < 8; j++) { xp_xxs[i] |= XP_MAG(iq2xxs_grid_bytes[i][j]) << (8 * j); xp_spr[i] |= (uint64_t)((i >> j) & 1) << (8 * j); }
    for (int i = 0; i < 256; i++) for (int j = 0; j < 4; j++) xp_c2[i] |= (uint64_t)((i >> (2 * j)) & 3) << (8 * j);
    for (int i = 0; i < 512; i++) for (int j = 0; j < 8; j++) xp_xs[i] |= XP_MAG(iq2xs_grid_bytes[i][j]) << (8 * j);
    for (int i = 0; i < 1024; i++) for (int j = 0; j < 8; j++) xp_s[i] |= XP_MAG((iq2s_grid_u64[i] >> (8 * j)) & 255) << (8 * j);
}
size_t xp_bytes(uint32_t type, int n) {
    const size_t b = (size_t)(n / 256);
    switch (type) {
    case Q4_T_IQ1_S: return n % 256 ? 0 : b * 560;
    case Q4_T_IQ1_M: return n % 256 ? 0 : b * 656;
    case Q4_T_IQ2_XXS: return n % 256 ? 0 : b * 816;
    case Q4_T_IQ2_XS: case Q4_T_IQ2_S: return n % 256 ? 0 : b * 848;
    case Q4_T_Q2_0: return n % 64 ? 0 : (size_t)(n / 64) * 144;
    case Q4_T_IQ4_NL: case Q4_T_Q4_0: return n % 32 ? 0 : (size_t)(n / 32) * 144;
    case Q4_T_Q8_0: return n % 32 ? 0 : (size_t)(n / 32) * 272;
    default: return 0;
    }
}
static inline void xp_put(uint8_t *o, uint64_t v) { memcpy(o, &v, 8); }
void xp_pack(uint32_t type, const uint8_t *w, size_t rb, int n, uint8_t *o) {
    if (type == Q4_T_Q8_0) {
        for (int b = 0; b < n / 32; b++) {
            uint8_t *u = o + (size_t)b * 272;
            for (int r = 0; r < 8; r++) {
                const uint8_t *p = w + (size_t)r * rb + (size_t)b * 34;
                memcpy(u + 2 * r, p, 2);
                uint8_t *z = u + 16 + (r / 2) * 64 + (r & 1) * 8;
                memcpy(z,      p + 2,  8);
                memcpy(z + 16, p + 10, 8);
                memcpy(z + 32, p + 18, 8);
                memcpy(z + 48, p + 26, 8);
            }
        }
        return;
    }
    if (type == Q4_T_Q2_0 || type == Q4_T_IQ4_NL || type == Q4_T_Q4_0) {
        const int nl = type != Q4_T_Q2_0, S = nl ? 32 : 64;
        for (int b = 0; b < n / S; b++) for (int r = 0; r < 8; r++) {
            const uint8_t *p = w + (size_t)r * rb + (size_t)b * 18, *q = p + 2; uint8_t *u = o + (size_t)b * 144, *z = u + 16 + (r / 2) * (nl ? 32 : 16) + (r & 1) * 8; memcpy(u + 2 * r, p, 2);
            if (nl) {
                const uint8x16_t v = vld1q_u8(q), l = vandq_u8(v, vdupq_n_u8(15)), h = vshrq_n_u8(v, 4);   /* columns 0-15, 16-31 */
                vst1_u8(z, vsli_n_u8(vget_low_u8(l), vget_high_u8(l), 4)); vst1_u8(z + 16, vsli_n_u8(vget_low_u8(h), vget_high_u8(h), 4));
            } else for (int g = 0; g < 2; g++, q += 8) {
                uint64_t c = 0; for (int k = 0; k < 4; k++) c |= (xp_c2[q[2 * k]] | xp_c2[q[2 * k + 1]] << 32) << (2 * k);
                xp_put(z + g * 64, c);
            }
        }
        if (type == Q4_T_Q4_0) for (int b = 0; b < n / 32; b++) for (int i = 16; i < 144; i += 16) vst1q_u8(o + b * 144 + i, veorq_u8(vld1q_u8(o + b * 144 + i), vdupq_n_u8(0x88)));   /* nibble - 8, two's complement */
        return;
    }
    const size_t bb = q4_row_bytes(type, 256), ob = xp_bytes(type, 256);
    const int t1 = type == Q4_T_IQ1_S || type == Q4_T_IQ1_M, half = type != Q4_T_IQ1_S && type != Q4_T_IQ2_XXS;
    const int sb = type == Q4_T_IQ1_M ? 16 : half ? 8 : 4, gb = sb + (t1 ? 64 : 96);
    memset(o, 0, ob * (size_t)(n / 256));
    for (int b = 0; b < n / 256; b++) for (int r = 0; r < 8; r++) {
        const uint8_t *p = w + (size_t)r * rb + (size_t)b * bb; uint8_t *u = o + (size_t)b * ob, *g = u + 16; const int nib = 4 * (r & 1);
        if (type == Q4_T_IQ1_M) { const uint8_t *s = p + 48; const uint16_t a[4] = { ld16(s), ld16(s + 2), ld16(s + 4), ld16(s + 6) }; const uint16_t d = (uint16_t)((a[0] >> 12) | ((a[1] >> 8) & 0xf0) | ((a[2] >> 4) & 0xf00) | (a[3] & 0xf000)); memcpy(u + 2 * r, &d, 2); }
        else memcpy(u + 2 * r, p, 2);
        for (int k = 0; k < 8; k++, g += gb) {
            uint64_t c[4], s = 0; uint8_t *z = g + sb + (r / 2) * 16 + (r & 1) * 8;
            if (type == Q4_T_IQ1_S) {
                const unsigned qh = ld16(p + 34 + 2 * k); const uint8_t *q = p + 2 + 4 * k; for (int l = 0; l < 4; l++) c[l] = xp_iq1[q[l] | (((qh << 8) >> (3 * l)) & 0x700)];
                g[r / 2] |= (uint8_t)(((qh >> 12) & 15) << nib);
            } else if (type == Q4_T_IQ1_M) {
                const uint8_t *q = p + 4 * k, *h = p + 32 + 2 * k; const unsigned sc = ld16(p + 48 + 2 * (k / 2)) >> (6 * (k & 1));
                c[0] = xp_iq1[q[0] | ((h[0] << 8) & 0x700)]; c[1] = xp_iq1[q[1] | ((h[0] << 4) & 0x700)]; c[2] = xp_iq1[q[2] | ((h[1] << 8) & 0x700)]; c[3] = xp_iq1[q[3] | ((h[1] << 4) & 0x700)];
                for (int j = 0; j < 2; j++) g[8 * j + r] = (uint8_t)(((sc >> (3 * j)) & 7) | (h[j] & 8) | ((h[j] & 0x80) >> 3));
            } else if (type == Q4_T_IQ2_XXS) {
                uint32_t a[2]; memcpy(a, p + 2 + 8 * k, 8);
                for (int l = 0; l < 4; l++) { c[l] = xp_xxs[(a[0] >> (8 * l)) & 255]; s |= xp_spr[ksigns_iq2xs[(a[1] >> (7 * l)) & 127]] << l; }
                g[r / 2] |= (uint8_t)((a[1] >> 28) << nib);
            } else {
                const uint8_t sc = p[(type == Q4_T_IQ2_XS ? 66 : 74) + k];
                for (int l = 0; l < 4; l++) {
                    if (type == Q4_T_IQ2_XS) { const unsigned q = ld16(p + 2 + 8 * k + 2 * l); c[l] = xp_xs[q & 511]; s |= xp_spr[ksigns_iq2xs[q >> 9]] << l; }
                    else { c[l] = xp_s[p[2 + 4 * k + l] | (((unsigned)p[66 + k] << (8 - 2 * l)) & 0x300)]; s |= xp_spr[p[34 + 4 * k + l]] << l; }
                }
                g[r / 2] |= (uint8_t)((sc & 15) << nib); g[4 + r / 2] |= (uint8_t)((sc >> 4) << nib);
            }
            xp_put(z, c[0] | c[1] << 2 | c[2] << 4 | c[3] << 6);
            if (!t1) { uint8_t *sg = g + sb + 64 + (r / 4) * 16 + (r & 1) * 8; uint64_t v; memcpy(&v, sg, 8); v |= s << (4 * ((r / 2) & 1)); xp_put(sg, v); }
        }
    }
}
static const uint8_t xp_dup[4][16] = { { 0,255,255,255,0,255,255,255,1,255,255,255,1,255,255,255 }, { 2,255,255,255,2,255,255,255,3,255,255,255,3,255,255,255 }, { 4,255,255,255,4,255,255,255,5,255,255,255,5,255,255,255 }, { 6,255,255,255,6,255,255,255,7,255,255,255,7,255,255,255 } };
static const uint8_t xp_ls1[16] = { 1,3,5,7,9,11,13,15,1,3,5,7,9,11,13,15 }, xp_ls2[16] = { 1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31 };
static const uint8_t xp_m1[16] = { 7,21,35,49,63,77,91,105, 9,27,45,63,81,99,117,135 };   /* scale * (8 - shift): weight = scale * (code - 1 + shift / 8) */
static const int8_t xp_mag[16] = { 8, 25, 43, 0, -8, -25, -43, 0 };
static inline __attribute__((always_inline)) uint8x16_t xp_nib(const uint8_t *g) { uint8x8_t v = vreinterpret_u8_u32(vld1_dup_u32((const uint32_t *)(const void *)g)); uint8x8_t z = vzip1_u8(vand_u8(v, vdup_n_u8(15)), vshr_n_u8(v, 4)); return vcombine_u8(z, z); }
/* a kernel per kind: 0 IQ1_S, 1 IQ1_M, 2 IQ2_XXS, 3 IQ2_XS/IQ2_S */
static inline __attribute__((always_inline)) void xp_run(int kind, const uint8_t *w, const p8_act *a, int nt, int n, float *out) {
    const int t1 = kind < 2; const uint8x16_t m3 = vdupq_n_u8(3), m4 = vdupq_n_u8(4), ls1 = vld1q_u8(xp_ls1), ls2 = vld1q_u8(xp_ls2), m1 = vld1q_u8(xp_m1); const int8x16_t mag = vld1q_s8(xp_mag);
    const uint8x16_t dup[4] = { vld1q_u8(xp_dup[0]), vld1q_u8(xp_dup[1]), vld1q_u8(xp_dup[2]), vld1q_u8(xp_dup[3]) }; const int32x4_t zero = vdupq_n_s32(0);
    float32x4_t f[4][2]; for (int t = 0; t < nt; t++) f[t][0] = f[t][1] = vdupq_n_f32(0);
    for (int b = 0; b < n / 256; b++) {
        const float32x4_t d0 = vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)w)), d1 = vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)(w + 8))); w += 16;
        int32x4_t s[4][4], mm[4][2]; for (int t = 0; t < nt; t++) { mm[t][0] = mm[t][1] = zero; for (int r = 0; r < 4; r++) s[t][r] = zero; }
        for (int k = 0; k < 8; k++) {
            uint8x16_t z, z2;
            if (kind == 0) {
                const uint8x16_t i = xp_nib(w); z = z2 = vqtbl1q_u8(ls1, i); const uint16x8_t m = vmovl_u8(vget_low_u8(vqtbl1q_u8(m1, i))); w += 4;
                for (int t = 0; t < nt; t++) { const int32_t bs = a[t].b32[b * 8 + k]; mm[t][0] = vmlaq_n_s32(mm[t][0], vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(m))), bs); mm[t][1] = vmlaq_n_s32(mm[t][1], vreinterpretq_s32_u32(vmovl_high_u16(m)), bs); }
            } else if (kind == 1) {
                const uint8x8_t v0 = vld1_u8(w), v1 = vld1_u8(w + 8); const uint8x16_t i0 = vcombine_u8(v0, v0), i1 = vcombine_u8(v1, v1), m7 = vdupq_n_u8(7); z = vqtbl1q_u8(ls1, vandq_u8(i0, m7)); z2 = vqtbl1q_u8(ls1, vandq_u8(i1, m7));
                for (int h = 0; h < 2; h++) {
                    /* shifts apply per 8 columns: sum = scale * (8 * b16 - (+-b8a +-b8b)) */
                    const uint8x8_t v = h ? v1 : v0; const uint16x8_t c = vmovl_u8(vget_low_u8(h ? z2 : z)); const int32x4_t c0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(c))), c1 = vreinterpretq_s32_u32(vmovl_high_u16(c));
                    const uint8x8_t e = vshr_n_u8(v, 3); const uint8x16_t ee = vcombine_u8(e, e);     /* bit 0: first shift negative, bit 1: second */
                    static const uint8_t ex[2][16] = { { 0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3 }, { 4,4,4,4,5,5,5,5,6,6,6,6,7,7,7,7 } }, of[16] = { 0,1,2,3,0,1,2,3,0,1,2,3,0,1,2,3 }; const uint8x16_t vo = vld1q_u8(of);
                    const uint8x16_t j0 = vaddq_u8(vshlq_n_u8(vqtbl1q_u8(ee, vld1q_u8(ex[0])), 2), vo), j1 = vaddq_u8(vshlq_n_u8(vqtbl1q_u8(ee, vld1q_u8(ex[1])), 2), vo);
                    for (int t = 0; t < nt; t++) {
                        const int32_t x = a[t].b8[b * 32 + 4 * k + 2 * h], y = a[t].b8[b * 32 + 4 * k + 2 * h + 1], q = 8 * (x + y); const int32_t lut[4] = { q - x - y, q + x - y, q - x + y, q + x + y }; const uint8x16_t l = vreinterpretq_u8_s32(vld1q_s32(lut));
                        mm[t][0] = vmlaq_s32(mm[t][0], c0, vreinterpretq_s32_u8(vqtbl1q_u8(l, j0))); mm[t][1] = vmlaq_s32(mm[t][1], c1, vreinterpretq_s32_u8(vqtbl1q_u8(l, j1)));
                    }
                }
                w += 16;
            } else { z = vqtbl1q_u8(ls2, xp_nib(w)); w += 4; z2 = z; if (kind == 3) { z2 = vqtbl1q_u8(ls2, xp_nib(w)); w += 4; } }
            for (int r = 0; r < 4; r++) {
                const uint8x16_t p = vld1q_u8(w + 16 * r); const int32x4_t y = vreinterpretq_s32_u8(vqtbl1q_u8(z, dup[r])), y2 = kind & 1 ? vreinterpretq_s32_u8(vqtbl1q_u8(z2, dup[r])) : y;
                uint8x16_t c0 = vandq_u8(p, m3), c1 = vandq_u8(vshrq_n_u8(p, 2), m3), c2 = vandq_u8(vshrq_n_u8(p, 4), m3), c3 = vshrq_n_u8(p, 6);
                if (!t1) {
                    uint8x16_t g = vld1q_u8(w + 64 + 16 * (r / 2)); if (r & 1) g = vshrq_n_u8(g, 4);
                    c0 = vorrq_u8(c0, vandq_u8(vshlq_n_u8(g, 2), m4)); c1 = vorrq_u8(c1, vandq_u8(vshlq_n_u8(g, 1), m4)); c2 = vorrq_u8(c2, vandq_u8(g, m4)); c3 = vorrq_u8(c3, vandq_u8(vshrq_n_u8(g, 1), m4));
                    c0 = vreinterpretq_u8_s8(vqtbl1q_s8(mag, c0)); c1 = vreinterpretq_u8_s8(vqtbl1q_s8(mag, c1)); c2 = vreinterpretq_u8_s8(vqtbl1q_s8(mag, c2)); c3 = vreinterpretq_u8_s8(vqtbl1q_s8(mag, c3));
                }
#define XP_MM(acc, c, x) (t1 ? vusmmlaq_s32(acc, c, vld1q_s8(x)) : vmmlaq_s32(acc, vreinterpretq_s8_u8(c), vld1q_s8(x)))
                for (int t = 0; t < nt; t++) {
                    const int8_t *x = a[t].x + b * 512 + k * 64; int32x4_t u = XP_MM(XP_MM(zero, c0, x), c1, x + 16);
                    if (kind & 1) s[t][r] = vmlaq_s32(vmlaq_s32(s[t][r], u, y), XP_MM(XP_MM(zero, c2, x + 32), c3, x + 48), y2);
                    else s[t][r] = vmlaq_s32(s[t][r], XP_MM(XP_MM(u, c2, x + 32), c3, x + 48), y);
                }
            }
            w += t1 ? 64 : 96;
        }
        for (int t = 0; t < nt; t++) for (int h = 0; h < 2; h++) {
            const int32x4_t *u = s[t] + 2 * h; float32x4_t v = vfmaq_n_f32(vcvtq_f32_s32(vuzp2q_s32(u[0], u[1])), vcvtq_f32_s32(vuzp1q_s32(u[0], u[1])), 128.0f);
            if (t1) v = vfmsq_n_f32(v, vcvtq_f32_s32(mm[t][h]), 0.125f); else v = vmulq_n_f32(v, 0.125f);
            f[t][h] = vfmaq_n_f32(f[t][h], vmulq_f32(v, h ? d1 : d0), a[t].d[b]);
        }
    }
    for (int t = 0; t < nt; t++) { vst1q_f32(out + 8 * t, f[t][0]); vst1q_f32(out + 8 * t + 4, f[t][1]); }
}
/* Q2_0 (64 columns per scale) and IQ4_NL (32) */
static inline __attribute__((always_inline)) void xp_run_d(int nl, const uint8_t *w, const p8_act *a, int nt, int n, float *out) {
    const int S = nl ? 32 : 64; const uint8x16_t m3 = vdupq_n_u8(3), m15 = vdupq_n_u8(15); const int8x16_t lut = vld1q_s8(iq4_lut); const int32x4_t zero = vdupq_n_s32(0);
    float32x4_t f[4][2]; for (int t = 0; t < nt; t++) f[t][0] = f[t][1] = vdupq_n_f32(0);
    for (int b = 0; b < n / S; b++, w += 144) {
        const float32x4_t d0 = vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)w)), d1 = vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)(w + 8)));
        int32x4_t s[4][4]; for (int t = 0; t < nt; t++) for (int r = 0; r < 4; r++) s[t][r] = zero;
        for (int g = 0; g < (nl ? 1 : 2); g++) for (int r = 0; r < 4; r++) {
            uint8x16_t c0, c1, c2, c3;
            if (nl) { const uint8x16_t p = vld1q_u8(w + 16 + 32 * r), q = vld1q_u8(w + 32 + 32 * r); c0 = vreinterpretq_u8_s8(vqtbl1q_s8(lut, vandq_u8(p, m15))); c1 = vreinterpretq_u8_s8(vqtbl1q_s8(lut, vshrq_n_u8(p, 4))); c2 = vreinterpretq_u8_s8(vqtbl1q_s8(lut, vandq_u8(q, m15))); c3 = vreinterpretq_u8_s8(vqtbl1q_s8(lut, vshrq_n_u8(q, 4))); }
            else { const uint8x16_t p = vld1q_u8(w + 16 + 64 * g + 16 * r); c0 = vandq_u8(p, m3); c1 = vandq_u8(vshrq_n_u8(p, 2), m3); c2 = vandq_u8(vshrq_n_u8(p, 4), m3); c3 = vshrq_n_u8(p, 6); }
            for (int t = 0; t < nt; t++) { const int8_t *x = a[t].x + (size_t)(b * S + 32 * g) * 2; const int t1 = !nl; s[t][r] = XP_MM(XP_MM(XP_MM(XP_MM(s[t][r], c0, x), c1, x + 16), c2, x + 32), c3, x + 48); }
        }
        for (int t = 0; t < nt; t++) {
            const float dx = a[t].d[b * S / 256]; const int32x4_t bs = vdupq_n_s32(nl ? 0 : a[t].b32[2 * b] + a[t].b32[2 * b + 1]);
            for (int h = 0; h < 2; h++) { const int32x4_t *u = s[t] + 2 * h; int32x4_t v = vsubq_s32(vmlaq_n_s32(vuzp2q_s32(u[0], u[1]), vuzp1q_s32(u[0], u[1]), 128), bs); f[t][h] = vfmaq_n_f32(f[t][h], vmulq_f32(vcvtq_f32_s32(v), h ? d1 : d0), dx); }
        }
    }
    for (int t = 0; t < nt; t++) { vst1q_f32(out + 8 * t, f[t][0]); vst1q_f32(out + 8 * t + 4, f[t][1]); }
}
/* Q4_0: the nibble stays in the upper half of the byte, i.e. weight * 16 */
static inline __attribute__((always_inline)) void xp_run_q4(int k_, const uint8_t *w, const p8_act *a, int nt, int n, float *out) {
    (void)k_; const uint8x16_t hi = vdupq_n_u8(0xf0); const int32x4_t zero = vdupq_n_s32(0);
    float32x4_t f[4][2]; for (int t = 0; t < nt; t++) f[t][0] = f[t][1] = vdupq_n_f32(0);
    for (int b = 0; b < n / 32; b++, w += 144) {
        const float32x4_t d0 = vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)w)), d1 = vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)(w + 8)));
        int32x4_t s[4][4];
        for (int r = 0; r < 4; r++) {
            const uint8x16_t p = vld1q_u8(w + 16 + 32 * r), q = vld1q_u8(w + 32 + 32 * r);
            const int8x16_t c0 = vreinterpretq_s8_u8(vshlq_n_u8(p, 4)), c1 = vreinterpretq_s8_u8(vandq_u8(p, hi)), c2 = vreinterpretq_s8_u8(vshlq_n_u8(q, 4)), c3 = vreinterpretq_s8_u8(vandq_u8(q, hi));
            for (int t = 0; t < nt; t++) { const int8_t *x = a[t].x + (size_t)b * 64; s[t][r] = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(zero, c0, vld1q_s8(x)), c1, vld1q_s8(x + 16)), c2, vld1q_s8(x + 32)), c3, vld1q_s8(x + 48)); }
        }
        for (int t = 0; t < nt; t++) {
            const float dx = a[t].d[b / 8] * 0.0625f;
            for (int h = 0; h < 2; h++) { const int32x4_t *u = s[t] + 2 * h; f[t][h] = vfmaq_n_f32(f[t][h], vmulq_f32(vcvtq_f32_s32(vmlaq_n_s32(vuzp2q_s32(u[0], u[1]), vuzp1q_s32(u[0], u[1]), 128)), h ? d1 : d0), dx); }
        }
    }
    for (int t = 0; t < nt; t++) { vst1q_f32(out + 8 * t, f[t][0]); vst1q_f32(out + 8 * t + 4, f[t][1]); }
}
/* Q8_0 int16 hi/lo fallback */
static inline __attribute__((always_inline)) void xp_run_q8(int k_, const uint8_t *w, const p8_act *a, int nt, int n, float *out) {
    (void)k_; const int32x4_t zero = vdupq_n_s32(0);
    float32x4_t f[4][2]; for (int t = 0; t < nt; t++) f[t][0] = f[t][1] = vdupq_n_f32(0);
    for (int b = 0; b < n / 32; b++, w += 272) {
        const float32x4_t d0 = vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)w)), d1 = vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)(w + 8)));
        int32x4_t s[4][4];
        for (int r = 0; r < 4; r++) {
            const uint8_t *p = w + 16 + 64 * r;
            const int8x16_t c0 = vld1q_s8((const int8_t *)p), c1 = vld1q_s8((const int8_t *)(p + 16)), c2 = vld1q_s8((const int8_t *)(p + 32)), c3 = vld1q_s8((const int8_t *)(p + 48));
            for (int t = 0; t < nt; t++) { const int8_t *x = a[t].x + (size_t)b * 64; s[t][r] = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(zero, c0, vld1q_s8(x)), c1, vld1q_s8(x + 16)), c2, vld1q_s8(x + 32)), c3, vld1q_s8(x + 48)); }
        }
        for (int t = 0; t < nt; t++) {
            const float dx = a[t].d[b / 8];
            for (int h = 0; h < 2; h++) { const int32x4_t *u = s[t] + 2 * h; f[t][h] = vfmaq_n_f32(f[t][h], vmulq_f32(vcvtq_f32_s32(vmlaq_n_s32(vuzp2q_s32(u[0], u[1]), vuzp1q_s32(u[0], u[1]), 128)), h ? d1 : d0), dx); }
        }
    }
    for (int t = 0; t < nt; t++) { vst1q_f32(out + 8 * t, f[t][0]); vst1q_f32(out + 8 * t + 4, f[t][1]); }
}

/* int8 kernels: Q4_0 and Q8_0 (1..8 tokens in a single pass over weights, per-32 scales) */
static inline __attribute__((always_inline)) void xp_run_q48_i8(int is_q8, const uint8_t *w, const p8_i8_batch *a, int t0, int nt, int n, float *out) {
    const uint8x16_t hi = vdupq_n_u8(0xf0); const int32x4_t zero = vdupq_n_s32(0);
    const size_t stride = is_q8 ? 272 : 144;
    const int nb = n / 32, np = (nt + 1) / 2;
    const int8_t *xq1 = nt == 1 ? a->q + (size_t)t0 * n : NULL;
    const int8_t *xqp = nt >= 2 ? a->qp + (size_t)(t0 / 2) * 2 * n : NULL;
    const float *dp = a->d + (size_t)t0 * a->d_stride;
    const float kscale = is_q8 ? 1.0f : 0.0625f;
    if (nt == 1) {
        float32x4_t f0 = vdupq_n_f32(0), f1 = vdupq_n_f32(0);
        for (int b = 0; b < nb; b++, w += stride) {
            if (b + 2 < nb) __builtin_prefetch(w + 2 * stride);
            const float32x4_t d0 = vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)w));
            const float32x4_t d1 = vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)(w + 8)));
            const int8_t *x = xq1 + (size_t)b * 32;
            const int8x8_t xa = vld1_s8(x), xb = vld1_s8(x + 8), xc = vld1_s8(x + 16), xd = vld1_s8(x + 24);
            const int8x16_t x0 = vcombine_s8(xa, xa), x1 = vcombine_s8(xb, xb), x2 = vcombine_s8(xc, xc), x3 = vcombine_s8(xd, xd);
            const float dx = dp[b] * kscale;
            int32x4_t s[4];
            for (int r = 0; r < 4; r++) {
                int8x16_t c0, c1, c2, c3;
                if (is_q8) { const int8_t *p = (const int8_t *)(w + 16 + 64 * r); c0 = vld1q_s8(p); c1 = vld1q_s8(p + 16); c2 = vld1q_s8(p + 32); c3 = vld1q_s8(p + 48); }
                else { const uint8x16_t p = vld1q_u8(w + 16 + 32 * r), q = vld1q_u8(w + 32 + 32 * r); c0 = vreinterpretq_s8_u8(vshlq_n_u8(p, 4)); c1 = vreinterpretq_s8_u8(vandq_u8(p, hi)); c2 = vreinterpretq_s8_u8(vshlq_n_u8(q, 4)); c3 = vreinterpretq_s8_u8(vandq_u8(q, hi)); }
                /* Split 4-deep serial SDOT chain into two parallel chains. */
                s[r] = vaddq_s32(vdotq_s32(vdotq_s32(zero, c0, x0), c1, x1),
                                 vdotq_s32(vdotq_s32(zero, c2, x2), c3, x3));
            }
            f0 = vfmaq_n_f32(f0, vmulq_f32(vcvtq_f32_s32(vpaddq_s32(s[0], s[1])), d0), dx);
            f1 = vfmaq_n_f32(f1, vmulq_f32(vcvtq_f32_s32(vpaddq_s32(s[2], s[3])), d1), dx);
        }
        vst1q_f32(out, f0);
        vst1q_f32(out + 4, f1);
        return;
    }
    float f[8][8]; memset(f, 0, sizeof(float) * (size_t)nt * 8);
    for (int b = 0; b < nb; b++, w += stride) {
        const float32x4_t d0 = vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)w)), d1 = vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)(w + 8)));
        for (int h = 0; h < 2; h++) {
            int32x4_t s0[4], s1[4];
            for (int r2 = 0; r2 < 2; r2++) {
                const int r = 2 * h + r2; int8x16_t c0, c1, c2, c3;
                if (is_q8) { const int8_t *p = (const int8_t *)(w + 16 + 64 * r); c0 = vld1q_s8(p); c1 = vld1q_s8(p + 16); c2 = vld1q_s8(p + 32); c3 = vld1q_s8(p + 48); }
                else { const uint8x16_t p = vld1q_u8(w + 16 + 32 * r), q = vld1q_u8(w + 32 + 32 * r); c0 = vreinterpretq_s8_u8(vshlq_n_u8(p, 4)); c1 = vreinterpretq_s8_u8(vandq_u8(p, hi)); c2 = vreinterpretq_s8_u8(vshlq_n_u8(q, 4)); c3 = vreinterpretq_s8_u8(vandq_u8(q, hi)); }
                int32x4_t *dst = r2 ? s1 : s0;
                for (int pr = 0; pr < np; pr++) {
                    const int8_t *x = xqp + (size_t)pr * 2 * n + (size_t)b * 64;
                    dst[pr] = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(zero, c0, vld1q_s8(x)), c1, vld1q_s8(x + 16)), c2, vld1q_s8(x + 32)), c3, vld1q_s8(x + 48));
                }
            }
            const float32x4_t dh = h ? d1 : d0;
            for (int pr = 0; pr < np; pr++) {
                const int t = 2 * pr;
                const float dx0 = dp[(size_t)t * a->d_stride + b] * kscale;
                vst1q_f32(f[t] + 4 * h, vfmaq_n_f32(vld1q_f32(f[t] + 4 * h), vmulq_f32(vcvtq_f32_s32(vuzp1q_s32(s0[pr], s1[pr])), dh), dx0));
                if (t + 1 < nt) {
                    const float dx1 = dp[(size_t)(t + 1) * a->d_stride + b] * kscale;
                    vst1q_f32(f[t + 1] + 4 * h, vfmaq_n_f32(vld1q_f32(f[t + 1] + 4 * h), vmulq_f32(vcvtq_f32_s32(vuzp2q_s32(s0[pr], s1[pr])), dh), dx1));
                }
            }
        }
    }
    memcpy(out, f, sizeof(float) * (size_t)nt * 8);
}

/* int8 kernels: Q2_0 (nl=0, 64 cols/scale, per-32 act scale) and IQ4_NL (nl=1, 32 cols/scale) */
static inline __attribute__((always_inline)) void xp_run_d_i8(int nl, const uint8_t *w, const p8_i8_batch *a, int t0, int nt, int n, float *out) {
    const int S = nl ? 32 : 64; const uint8x16_t m3 = vdupq_n_u8(3), m15 = vdupq_n_u8(15);
    const int8x16_t lut = vld1q_s8(iq4_lut); const int32x4_t zero = vdupq_n_s32(0);
    const int np = (nt + 1) / 2;
    const int8_t *xq1 = nt == 1 ? a->q + (size_t)t0 * n : NULL;
    const int8_t *xqp = nt >= 2 ? a->qp + (size_t)(t0 / 2) * 2 * n : NULL;
    const float *dp = a->d + (size_t)t0 * a->d_stride;
    const int32_t *b32p = a->b32 ? a->b32 + (size_t)t0 * a->b32_stride : NULL;
    float f[8][8]; memset(f, 0, sizeof(float) * (size_t)nt * 8);
    for (int b = 0; b < n / S; b++, w += 144) {
        const float32x4_t d0 = vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)w)), d1 = vcvt_f32_f16(vld1_f16((const float16_t *)(const void *)(w + 8)));
        for (int g = 0; g < (nl ? 1 : 2); g++) {
            const int dbi = nl ? b : 2 * b + g;
            if (nt == 1) {
                int32x4_t s[4];
                const int8_t *x = xq1 + (size_t)(b * S + 32 * g);
                const int8x8_t xa = vld1_s8(x), xb = vld1_s8(x + 8), xc = vld1_s8(x + 16), xd = vld1_s8(x + 24);
                const int8x16_t x0 = vcombine_s8(xa, xa), x1 = vcombine_s8(xb, xb), x2 = vcombine_s8(xc, xc), x3 = vcombine_s8(xd, xd);
                for (int r = 0; r < 4; r++) {
                    if (nl) {
                        const uint8x16_t p = vld1q_u8(w + 16 + 32 * r), q = vld1q_u8(w + 32 + 32 * r);
                        s[r] = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(zero, vqtbl1q_s8(lut, vandq_u8(p, m15)), x0), vqtbl1q_s8(lut, vshrq_n_u8(p, 4)), x1), vqtbl1q_s8(lut, vandq_u8(q, m15)), x2), vqtbl1q_s8(lut, vshrq_n_u8(q, 4)), x3);
                    } else {
                        const uint8x16_t p = vld1q_u8(w + 16 + 64 * g + 16 * r);
                        s[r] = vusdotq_s32(vusdotq_s32(vusdotq_s32(vusdotq_s32(zero, vandq_u8(p, m3), x0), vandq_u8(vshrq_n_u8(p, 2), m3), x1), vandq_u8(vshrq_n_u8(p, 4), m3), x2), vshrq_n_u8(p, 6), x3);
                    }
                }
                const float dx = dp[dbi];
                const int32x4_t bs = vdupq_n_s32(nl ? 0 : b32p[dbi]);
                for (int h = 0; h < 2; h++) {
                    int32x4_t v = vsubq_s32(vpaddq_s32(s[2 * h], s[2 * h + 1]), bs);
                    vst1q_f32(f[0] + 4 * h, vfmaq_n_f32(vld1q_f32(f[0] + 4 * h), vmulq_f32(vcvtq_f32_s32(v), h ? d1 : d0), dx));
                }
            } else {
                for (int h = 0; h < 2; h++) {
                    int32x4_t s0[4], s1[4];
                    for (int r2 = 0; r2 < 2; r2++) {
                        const int r = 2 * h + r2; int32x4_t *dst = r2 ? s1 : s0;
                        uint8x16_t c0, c1, c2, c3;
                        if (nl) { const uint8x16_t p = vld1q_u8(w + 16 + 32 * r), q = vld1q_u8(w + 32 + 32 * r); c0 = vreinterpretq_u8_s8(vqtbl1q_s8(lut, vandq_u8(p, m15))); c1 = vreinterpretq_u8_s8(vqtbl1q_s8(lut, vshrq_n_u8(p, 4))); c2 = vreinterpretq_u8_s8(vqtbl1q_s8(lut, vandq_u8(q, m15))); c3 = vreinterpretq_u8_s8(vqtbl1q_s8(lut, vshrq_n_u8(q, 4))); }
                        else { const uint8x16_t p = vld1q_u8(w + 16 + 64 * g + 16 * r); c0 = vandq_u8(p, m3); c1 = vandq_u8(vshrq_n_u8(p, 2), m3); c2 = vandq_u8(vshrq_n_u8(p, 4), m3); c3 = vshrq_n_u8(p, 6); }
                        for (int pr = 0; pr < np; pr++) {
                            const int8_t *x = xqp + (size_t)pr * 2 * n + (size_t)(b * S + 32 * g) * 2;
                            if (nl) dst[pr] = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(zero, vreinterpretq_s8_u8(c0), vld1q_s8(x)), vreinterpretq_s8_u8(c1), vld1q_s8(x + 16)), vreinterpretq_s8_u8(c2), vld1q_s8(x + 32)), vreinterpretq_s8_u8(c3), vld1q_s8(x + 48));
                            else dst[pr] = vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(vusmmlaq_s32(zero, c0, vld1q_s8(x)), c1, vld1q_s8(x + 16)), c2, vld1q_s8(x + 32)), c3, vld1q_s8(x + 48));
                        }
                    }
                    const float32x4_t dh = h ? d1 : d0;
                    for (int pr = 0; pr < np; pr++) {
                        const int tc = 2 * pr + 1 < nt ? 2 : 1;
                        for (int tt = 0; tt < tc; tt++) {
                            const int t = 2 * pr + tt; const float dx = dp[(size_t)t * a->d_stride + dbi];
                            const int32x4_t bs = vdupq_n_s32(nl ? 0 : b32p[(size_t)t * a->b32_stride + dbi]);
                            int32x4_t v = vsubq_s32(tt ? vuzp2q_s32(s0[pr], s1[pr]) : vuzp1q_s32(s0[pr], s1[pr]), bs);
                            vst1q_f32(f[t] + 4 * h, vfmaq_n_f32(vld1q_f32(f[t] + 4 * h), vmulq_f32(vcvtq_f32_s32(v), dh), dx));
                        }
                    }
                }
            }
        }
    }
    memcpy(out, f, sizeof(float) * (size_t)nt * 8);
}

/* Direct unpack of packed-8 Q4_0 / Q8_0 (up to 16 rows) into SME f16 panel layout.
 * w points to the first 8-row block; rows 8..15 live at w + (K/32)*blk8. */
static inline void xp_zero_sme16(uint32_t *wp, int nb, int g) {
    float32x4_t z[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
    for (int b = 0; b < nb; b++) for (int c = 0; c < 4; c++)
        p16_store4(z, z, wp + (size_t)((b * 32 + c * 8) / 2) * 16 + g);
}
int xp_q4_0_to_sme16(const uint8_t *w, int nrows, int K, uint32_t *wp, float *sw) {
    if (K % 32) return 0;
    const int nb = K / 32; const size_t blk8 = (size_t)nb * 144;
    const uint8x16_t hi = vdupq_n_u8(0xf0);
    float sc[16];
    for (int r = 0; r < 16; r++) {
        if (r >= nrows) { sc[r] = 0; sw[r] = 0; continue; }
        const uint8_t *base = w + (size_t)(r / 8) * blk8; const int rr = r & 7;
        float bound = 0;
        for (int b = 0; b < nb; b++) {
            float m = fabsf(fp16_to_f32(ld16(base + (size_t)b * 144 + 2 * rr))) * 128.0f;
            if (m > bound) bound = m;
        }
        sc[r] = p16_scale(bound, &sw[r]);
    }
    for (int g = 0; g < 16; g += 4) {
        if (g >= nrows) { xp_zero_sme16(wp, nb, g); continue; }
        const uint8_t *blk = w + (size_t)(g / 8) * blk8; const int rp = (g & 7) / 2;
        for (int b = 0; b < nb; b++, blk += 144) {
            float32x4_t lo[4][4], hi4[4][4];
            for (int r2 = 0; r2 < 2; r2++) {
                const int p0 = rp + r2;
                const uint8x16_t p = vld1q_u8(blk + 16 + 32 * p0), q = vld1q_u8(blk + 32 + 32 * p0);
                const int8x16_t c0 = vreinterpretq_s8_u8(vshlq_n_u8(p, 4)), c1 = vreinterpretq_s8_u8(vandq_u8(p, hi));
                const int8x16_t c2 = vreinterpretq_s8_u8(vshlq_n_u8(q, 4)), c3 = vreinterpretq_s8_u8(vandq_u8(q, hi));
                for (int ri = 0; ri < 2; ri++) {
                    const int i = 2 * r2 + ri;
                    if (g + i >= nrows) { for (int c = 0; c < 4; c++) lo[i][c] = hi4[i][c] = vdupq_n_f32(0); continue; }
                    const float32x4_t dv = vdupq_n_f32(fp16_to_f32(ld16(blk + 2 * ((g + i) & 7))) * sc[g + i] * 0.0625f);
                    const int8x8_t v0 = ri ? vget_high_s8(c0) : vget_low_s8(c0);
                    const int8x8_t v1 = ri ? vget_high_s8(c1) : vget_low_s8(c1);
                    const int8x8_t v2 = ri ? vget_high_s8(c2) : vget_low_s8(c2);
                    const int8x8_t v3 = ri ? vget_high_s8(c3) : vget_low_s8(c3);
                    const int16x8_t w0 = vmovl_s8(v0), w1 = vmovl_s8(v1), w2 = vmovl_s8(v2), w3 = vmovl_s8(v3);
                    lo[i][0] = vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0))));  hi4[i][0] = vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w0))));
                    lo[i][1] = vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1))));  hi4[i][1] = vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w1))));
                    lo[i][2] = vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w2))));  hi4[i][2] = vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w2))));
                    lo[i][3] = vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w3))));  hi4[i][3] = vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w3))));
                }
            }
            for (int c = 0; c < 4; c++) {
                float32x4_t l4[4] = { lo[0][c], lo[1][c], lo[2][c], lo[3][c] };
                float32x4_t h4[4] = { hi4[0][c], hi4[1][c], hi4[2][c], hi4[3][c] };
                p16_store4(l4, h4, wp + (size_t)((b * 32 + c * 8) / 2) * 16 + g);
            }
        }
    }
    return 1;
}

int xp_q8_0_to_sme16(const uint8_t *w, int nrows, int K, uint32_t *wp, float *sw) {
    if (K % 32) return 0;
    const int nb = K / 32; const size_t blk8 = (size_t)nb * 272;
    float sc[16];
    for (int r = 0; r < 16; r++) {
        if (r >= nrows) { sc[r] = 0; sw[r] = 0; continue; }
        const uint8_t *base = w + (size_t)(r / 8) * blk8; const int rr = r & 7;
        float bound = 0;
        for (int b = 0; b < nb; b++) {
            float m = fabsf(fp16_to_f32(ld16(base + (size_t)b * 272 + 2 * rr))) * 128.0f;
            if (m > bound) bound = m;
        }
        sc[r] = p16_scale(bound, &sw[r]);
    }
    for (int g = 0; g < 16; g += 4) {
        if (g >= nrows) { xp_zero_sme16(wp, nb, g); continue; }
        const uint8_t *blk = w + (size_t)(g / 8) * blk8; const int rp = (g & 7) / 2;
        for (int b = 0; b < nb; b++, blk += 272) {
            float32x4_t lo[4][4], hi4[4][4];
            for (int r2 = 0; r2 < 2; r2++) {
                const int8_t *p = (const int8_t *)(blk + 16 + 64 * (rp + r2));
                const int8x16_t c0 = vld1q_s8(p), c1 = vld1q_s8(p + 16), c2 = vld1q_s8(p + 32), c3 = vld1q_s8(p + 48);
                for (int ri = 0; ri < 2; ri++) {
                    const int i = 2 * r2 + ri;
                    if (g + i >= nrows) { for (int c = 0; c < 4; c++) lo[i][c] = hi4[i][c] = vdupq_n_f32(0); continue; }
                    const float32x4_t dv = vdupq_n_f32(fp16_to_f32(ld16(blk + 2 * ((g + i) & 7))) * sc[g + i]);
                    const int16x8_t w0 = vmovl_s8(ri ? vget_high_s8(c0) : vget_low_s8(c0));
                    const int16x8_t w1 = vmovl_s8(ri ? vget_high_s8(c1) : vget_low_s8(c1));
                    const int16x8_t w2 = vmovl_s8(ri ? vget_high_s8(c2) : vget_low_s8(c2));
                    const int16x8_t w3 = vmovl_s8(ri ? vget_high_s8(c3) : vget_low_s8(c3));
                    lo[i][0] = vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0))));  hi4[i][0] = vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w0))));
                    lo[i][1] = vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1))));  hi4[i][1] = vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w1))));
                    lo[i][2] = vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w2))));  hi4[i][2] = vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w2))));
                    lo[i][3] = vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w3))));  hi4[i][3] = vmulq_f32(dv, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w3))));
                }
            }
            for (int c = 0; c < 4; c++) {
                float32x4_t l4[4] = { lo[0][c], lo[1][c], lo[2][c], lo[3][c] };
                float32x4_t h4[4] = { hi4[0][c], hi4[1][c], hi4[2][c], hi4[3][c] };
                p16_store4(l4, h4, wp + (size_t)((b * 32 + c * 8) / 2) * 16 + g);
            }
        }
    }
    return 1;
}

#define XP_FN(NAME, RUN, KIND) static void NAME(const uint8_t *w, const p8_act *a, int nt, int n, float *out) { \
    if (nt == 1) RUN(KIND, w, a, 1, n, out); else if (nt == 2) RUN(KIND, w, a, 2, n, out); else if (nt == 3) RUN(KIND, w, a, 3, n, out); else RUN(KIND, w, a, 4, n, out); }
#define XP_I8_FN(NAME, RUN, KIND) static void NAME(const uint8_t *w, const p8_i8_batch *a, int t0, int nt, int n, float *out) { \
    switch (nt) { \
    case 1: RUN(KIND, w, a, t0, 1, n, out); break; case 2: RUN(KIND, w, a, t0, 2, n, out); break; \
    case 3: RUN(KIND, w, a, t0, 3, n, out); break; case 4: RUN(KIND, w, a, t0, 4, n, out); break; \
    case 5: RUN(KIND, w, a, t0, 5, n, out); break; case 6: RUN(KIND, w, a, t0, 6, n, out); break; \
    case 7: RUN(KIND, w, a, t0, 7, n, out); break; default: RUN(KIND, w, a, t0, 8, n, out); break; } }
XP_FN(xp_iq1_s, xp_run, 0)
XP_FN(xp_iq1_m, xp_run, 1)
XP_FN(xp_iq2_xxs, xp_run, 2)
XP_FN(xp_iq2_xs, xp_run, 3)
XP_FN(xp_q2_0, xp_run_d, 0)
XP_FN(xp_iq4_nl, xp_run_d, 1)
XP_FN(xp_q4_0, xp_run_q4, 0)
XP_FN(xp_q8_0, xp_run_q8, 0)
XP_I8_FN(xp_i8_q4_0, xp_run_q48_i8, 0)
XP_I8_FN(xp_i8_q8_0, xp_run_q48_i8, 1)
XP_I8_FN(xp_i8_q2_0, xp_run_d_i8, 0)
XP_I8_FN(xp_i8_iq4_nl, xp_run_d_i8, 1)
p8_fn xp_for(uint32_t type) {
    switch (type) { case Q4_T_Q4_0: return xp_q4_0; case Q4_T_Q8_0: return xp_q8_0; case Q4_T_IQ1_S: return xp_iq1_s; case Q4_T_IQ1_M: return xp_iq1_m; case Q4_T_IQ2_XXS: return xp_iq2_xxs; case Q4_T_IQ2_XS: case Q4_T_IQ2_S: return xp_iq2_xs; case Q4_T_Q2_0: return xp_q2_0; case Q4_T_IQ4_NL: return xp_iq4_nl; default: return NULL; }
}
p8_i8_fn xp_i8_for(uint32_t type) {
    switch (type) { case Q4_T_Q4_0: return xp_i8_q4_0; case Q4_T_Q8_0: return xp_i8_q8_0; case Q4_T_Q2_0: return xp_i8_q2_0; case Q4_T_IQ4_NL: return xp_i8_iq4_nl; default: return NULL; }
}
