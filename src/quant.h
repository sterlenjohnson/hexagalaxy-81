#pragma once
#include <stdint.h>
#include <stddef.h>

/* GGML GGUF tensor type ids used by Qwen4-35B-A3B UD-IQ1_S. */
enum {
    Q4_T_F32     = 0,
    Q4_T_F16     = 1,
    Q4_T_Q4_0    = 2,
    Q4_T_Q8_0    = 8,
    Q4_T_Q4_K    = 12,
    Q4_T_Q5_K    = 13,
    Q4_T_Q6_K    = 14,
    Q4_T_IQ2_XXS = 16,
    Q4_T_IQ2_XS  = 17,
    Q4_T_IQ3_XXS = 18,
    Q4_T_IQ1_S   = 19,
    Q4_T_IQ4_NL  = 20,
    Q4_T_IQ3_S   = 21,
    Q4_T_IQ2_S   = 22,
    Q4_T_IQ4_XS  = 23,
    Q4_T_IQ1_M   = 29,
    Q4_T_BF16    = 30,
    Q4_T_Q2_0    = 42,
};

typedef struct {
    uint32_t block_elems;
    uint32_t block_bytes;
    const char *name;
} q4_type_info;

int q4_type_get(uint32_t type, q4_type_info *info);
const char *q4_type_name(uint32_t type);
size_t q4_row_bytes(uint32_t type, uint64_t n_elems);
void q4_dequant_row(uint32_t type, const void *src, float *dst, uint64_t n_elems);
/* Fused dequant + SME f16 pack (IQ1_S, IQ2_XXS): rows [0,nrows) (<=16, the
 * rest zero) of a weight matrix with row stride rb, K elems, written as
 * dst[K/2][16] f16 pairs with power-of-2 row scales (sw = 1/scale), the
 * layout sme_pack_w produces. Values equal sme_pack_w(q4_dequant_row(...))
 * up to an exact power of 2 per row, so SME results are bit-identical.
 * Returns 0 if the type is not supported. */
int q4_pack16_f16(uint32_t type, const uint8_t *w, size_t rb, int nrows, int K,
                  uint32_t *dst, float *sw);
float q4_dot_row(uint32_t type, const void *row, const float *x, uint64_t n_elems);
/* Canonical 16-lane vectorized f32 dot (see quant.c). q4_dot_row's
 * dequant+dot path uses the same element->lane order, so a dequantized
 * row dotted here matches q4_dot_row bit-for-bit (batched == sequential).
 * FOLD8_DOT_SERIAL=1 restores the old single-accumulator order in both. */
float q4_dot_f32_canon(const float *w, const float *x, uint64_t n);
int q4_dot_serial_mode(void);
/* out[k] = q4_dot_f32_canon(w, x[k], n) for k < 4, bit-identical; one pass
 * over w (register-tiled, each w load feeds 4 tokens). */
void q4_dot_f32_canon_x4(const float *w, const float *const x[4], uint64_t n, float out[4]);
/* BF16 fast path (docs/kernel-hw-map.md P1): dot BF16-stored weights against
 * pre-converted BF16 activations with NEON bfdot (f32 accumulation). NOT
 * bit-identical to the q4_dot_row BF16 branch: activations round to BF16
 * (~0.4%) and the accumulation order differs (pairwise lanes vs sequential).
 * Default ON since 2026-12-17 (kernel 9x, logits-gated - see FOLD8_BF16_DOT
 * in qwen4.c; FOLD8_BF16_DOT=0 restores the scalar path). */
float q4_dot_row_bf16(const void *row, const uint16_t *xb, uint64_t n_elems);
void q4_dot_row_bf16_t2(const void *row, const uint16_t *xb0, const uint16_t *xb1,
                        uint64_t n_elems, float *o0, float *o1);
void q4_dot_row_bf16_t2x2(const void *row, const uint16_t *xb0, const uint16_t *xl0,
                          const uint16_t *xb1, const uint16_t *xl1,
                          uint64_t n_elems, float *o0, float *o1);
/* Round-to-nearest-even f32 -> BF16 conversion for activation pre-passes. */
void q4_f32_to_bf16(const float *x, uint16_t *out, uint64_t n);
void q4_f32_to_bf16x2(const float *x, uint16_t *hi, uint16_t *lo, uint64_t n);
/* P5 int8 SDOT path for IQ1_S (docs/kernel-hw-map.md): ternary weights are
 * exact int8; activations quantize per 32-element block (amax/127, RN);
 * the IQ1_S delta correction uses exact f32 block sums. n must be a
 * multiple of 32. NOT bit-identical - engine-gated (FOLD8_IQ1_INT8)
 * behind a logits-cosine gate. */
void q4_quant_row_i8(const float *x, int8_t *xq, float *sx, uint64_t n);
void q4_block_sums_f32(const float *x, float *sums, uint64_t n);
float q4_dot_row_iq1_s_i16(const uint8_t *p, const int8_t *xh,
                           const int8_t *xl, const float *dy,
                           const float *bs, uint64_t n);
float q4_dot_row_iq1_s_int8(const uint8_t *p, const int8_t *xq,
                            const float *sx, const float *bs, uint64_t n);
/* 5d: Q4_K/Q5_K x Q8_K-style int8 SDOT dots (ggml superblock scale/min
 * math, exact-f32 min correction). n multiple of 256. Gated
 * FOLD8_KQ8_SDOT behind a logits-cosine >= 0.9999 fidelity gate. */
void q4_quant_row_q8k(const float *x, int8_t *xq, float *dy, float *bs,
                      uint64_t n);
float q4_dot_row_kq8(uint32_t type, const uint8_t *w, const int8_t *xq,
                     const float *dy, const float *bs, uint64_t n);
/* 5d-int16: hi/lo split int8 activations (exact reconstruction, 1/128 the
 * quantization error), two vdotq chains over the same weight lanes - one
 * weight read. FOLD8_KQ8_MODE=int16. */
void q4_quant_row_q8k_i16(const float *x, int8_t *xh, int8_t *xl,
                          float *dy, float *bs, uint64_t n);
float q4_dot_row_kq8_i16(uint32_t type, const uint8_t *w, const int8_t *xh,
                         const int8_t *xl, const float *dy, const float *bs,
                         uint64_t n);
/* KQ8 int16 via SMMLA: interleaved hi/lo activations ([xh 8B | xl 8B] per 8
 * elements, 2n bytes) and a two-row Q4_K/Q5_K dot; out[0..1] = rows w0, w1.
 * Row results are independent of their pairing (w1 == w0 is legal). */
void q4_dot_2row_iq1_s_hl(const uint8_t *w0, const uint8_t *w1,
                          const int8_t *xhl, const float *dy, const float *bs,
                          uint64_t n, float *out);
void q4_dot_2row_iq2_xxs_hl(const uint8_t *w0, const uint8_t *w1,
                            const int8_t *xhl, const float *dy, const float *bs,
                            uint64_t n, float *out);
void q4_dot_2row_iq2_xs_hl(const uint8_t *w0, const uint8_t *w1,
                           const int8_t *xhl, const float *dy, const float *bs,
                           uint64_t n, float *out);
void q4_quant_row_q8k_hl(const float *x, int8_t *xhl, float *dy, float *bs,
                         uint64_t n);
void q4_dot_2row_iq1_m_hl(const uint8_t *w0, const uint8_t *w1,
                          const int8_t *xhl, const float *dy, const float *bs,
                          uint64_t n, float *out);
void q4_dot_4row_iq2_xs_hl(const uint8_t *w0, const uint8_t *w1,
                           const uint8_t *w2, const uint8_t *w3,
                           const int8_t *xhl, const float *dy, const float *bs,
                           uint64_t n, float *out);
void q4_dot_2row_iq1_m_hl_mt(const uint8_t *w0, const uint8_t *w1,
                             const int8_t *const *xs, const float *const *dys,
                             const float *const *bss, uint64_t n, int nt, float *out);
void q4_dot_2row_iq1_s_hl_mt(const uint8_t *w0, const uint8_t *w1,
                             const int8_t *const *xs, const float *const *dys,
                             const float *const *bss, uint64_t n, int nt, float *out);
void q4_dot_2row_iq2_xxs_hl_mt(const uint8_t *w0, const uint8_t *w1,
                               const int8_t *const *xs, const float *const *dys,
                               const float *const *bss, uint64_t n, int nt, float *out);
void q4_dot_2row_iq2_xs_hl_mt(const uint8_t *w0, const uint8_t *w1,
                              const int8_t *const *xs, const float *const *dys,
                              const float *const *bss, uint64_t n, int nt, float *out);
/* Single-token (SDOT) and two-token (SMMLA) int8-activation expert kernels.
 * xq = q4_quant_row_q8k (n bytes), xi = q4_quant_2tok_i8 (2*n bytes).
 * Per-token results of i8x2 are bit-identical to i8. */
void q4_dot_2row_iq1_s_i8(const uint8_t *w0, const uint8_t *w1, const int8_t *xq,
                          const float *dy, const float *bs, uint64_t n, float *out);
void q4_dot_2row_iq1_m_i8(const uint8_t *w0, const uint8_t *w1, const int8_t *xq,
                          const float *dy, const float *bs, uint64_t n, float *out);
void q4_dot_2row_iq2_xxs_i8(const uint8_t *w0, const uint8_t *w1, const int8_t *xq,
                            const float *dy, const float *bs, uint64_t n, float *out);
void q4_dot_2row_iq2_xs_i8(const uint8_t *w0, const uint8_t *w1, const int8_t *xq,
                           const float *dy, const float *bs, uint64_t n, float *out);
void q4_dot_2row_iq1_s_i8x2(const uint8_t *w0, const uint8_t *w1, const int8_t *xi,
                            const float *dy0, const float *dy1, const float *bs0,
                            const float *bs1, uint64_t n, float *out);
void q4_dot_2row_iq1_m_i8x2(const uint8_t *w0, const uint8_t *w1, const int8_t *xi,
                            const float *dy0, const float *dy1, uint64_t n, float *out);
void q4_dot_2row_iq2_xxs_i8x2(const uint8_t *w0, const uint8_t *w1, const int8_t *xi,
                              const float *dy0, const float *dy1, uint64_t n, float *out);
void q4_dot_2row_iq2_xs_i8x2(const uint8_t *w0, const uint8_t *w1, const int8_t *xi,
                             const float *dy0, const float *dy1, uint64_t n, float *out);
void q4_dot_2row_kq8_hl_mt(uint32_t type, const uint8_t *w0, const uint8_t *w1,
                           const int8_t *xhl, size_t xs, const float *dy,
                           const float *bs, size_t ds, uint64_t n, int nt, float *out);
void q4_dot_2row_kq8_hl(uint32_t type, const uint8_t *w0, const uint8_t *w1,
                        const int8_t *xhl, const float *dy, const float *bs,
                        uint64_t n, float *out);
void q4_dot_2row_kq8_hl_pre(uint32_t type, const uint8_t *w0, const uint8_t *w1,
                            const uint8_t *d0, const uint8_t *d1,
                            const int8_t *xhl, const float *dy, const float *bs,
                            uint64_t n, float *out);
void q4_dot_2row_kq8_hl_pre_mt(uint32_t type, const uint8_t *w0, const uint8_t *w1,
                               const uint8_t *d0, const uint8_t *d1,
                               const int8_t *xhl, size_t xs, const float *dy,
                               const float *bs, size_t ds, uint64_t n, int nt, float *out);
/* int8 activations, two tokens per SMMLA (2026-12-23): xi = per 8 elements
 * [t0 int8 x8 | t1 int8 x8]; dy/bs per 32, token t at +t*ds; out[t*2+r].
 * d0/d1: optional pre-decoded scales (FOLD8_KQ_PRE) or NULL. */
void q4_quant_2tok_i8(const float *x0, const float *x1, int8_t *xi, float *dy,
                      float *bs, size_t ds, uint64_t n);
void q4_dot_2row_kq8_i8x2(uint32_t type, const uint8_t *w0, const uint8_t *w1,
                          const uint8_t *d0, const uint8_t *d1,
                          const int8_t *xi, const float *dy, const float *bs,
                          size_t ds, uint64_t n, float *out);
void q4_dot_2row_kq8_i8_t1(uint32_t type, const uint8_t *w0, const uint8_t *w1,
                           const uint8_t *d0, const uint8_t *d1,
                           const int8_t *xq, const float *dy, const float *bs,
                           uint64_t n, float *out);
void q4_kq_dec_scales(const uint8_t *q, uint8_t out[16]);
/* y[o] = dot(W[o, :], x), where GGUF dims are [n_in, n_out] (ne0 fastest). */
void q4_matvec(uint32_t type, const void *w, uint64_t n_in, uint64_t n_out,
               const float *x, float *y);

/* 4 F32 rows (stride ld) x nt<=3 tokens; out[t*4+r]; bit-identical to q4_dot_row(F32) */
void q4_dot_f32_4r_mt(const float *w, uint64_t ld, const float *const *x, int nt, uint64_t n, float *out);

/* Two rows x nt <= 4 tokens, int16 hi/lo activations (q4_quant_row_q8k_hl):
 * out[2*t + r]. NULL when the type has no such kernel. n: multiple of 32
 * for the block formats of quant_more.h, of 256 for the K / IQ1 / IQ2_X ones. */
typedef void (*q4_hl_mt_fn)(const uint8_t *w0, const uint8_t *w1, const int8_t *const *xs,
                            const float *const *dys, const float *const *bss,
                            uint64_t n, int nt, float *out);
q4_hl_mt_fn q4_hl_mt_for(uint32_t type);
void q4_quant_row_q8_0(const float *x, uint8_t *out, uint64_t n);
/* One row x one token on the planar int16 split (q4_hl_to_planar applied to
 * q4_quant_row_q8k_hl output). NULL: use the two-row kernel. */
typedef float (*q4_row1_fn)(const uint8_t *w, const int8_t *xp, const float *dy, const float *bs, uint64_t n);
q4_row1_fn q4_row1_for(uint32_t type);
void q4_hl_to_planar(int8_t *xhl, uint64_t n);

/* Eight-row layouts (pack8.h: dense matrices, xpack.h: 1-4 bit expert formats).
 * x: int16 activations split hi * 128 + lo per 8 elements; d: scale per 256 elements
 * (the last block may be shorter); b8, b16, b32: sums of 8, 16, 32 elements. */
typedef struct { const int8_t *x; const float *d; const int32_t *b16, *b32, *b8; } p8_act;
typedef void (*p8_fn)(const uint8_t *w, const p8_act *a, int nt, int n, float *out);   /* out[nt][8] */
typedef struct {
    const int8_t *q;      /* [T][n] plain int8 (used when nt == 1) */
    const int8_t *qp;     /* [(T+1)/2][2*n] pair-interleaved ([t0:8B|t1:8B]) (used when nt >= 2) */
    const float *d;       /* [T][nb] scales (nb = n/32 for 32-elem formats, n/256 for K-quants) */
    const int32_t *b16;   /* [T][n/16] sums of 16 elements (Q6_K) */
    const int32_t *b32;   /* [T][n/32] sums of 32 elements (Q4_K, Q5_K, Q2_0) */
    int d_stride;         /* floats per token in d (n/32 or n/256) */
    int b16_stride;       /* int32 per token in b16 */
    int b32_stride;       /* int32 per token in b32 */
} p8_i8_batch;
typedef void (*p8_i8_fn)(const uint8_t *w, const p8_i8_batch *a, int t0, int nt, int n, float *out); /* out[nt][8] */
size_t xp_bytes(uint32_t type, int n);                                /* per 8 rows; 0 = no fast layout */
void xp_pack(uint32_t type, const uint8_t *w, size_t rb, int n, uint8_t *o);   /* 8 rows, rb bytes apart */
p8_fn xp_for(uint32_t type);
p8_i8_fn xp_i8_for(uint32_t type);
int xp_q4_0_to_sme16(const uint8_t *w, int nrows, int K, uint32_t *wp, float *sw);
int xp_q8_0_to_sme16(const uint8_t *w, int nrows, int K, uint32_t *wp, float *sw);
