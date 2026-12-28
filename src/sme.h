#ifndef FOLD8_SME_H
#define FOLD8_SME_H
#include <stdint.h>
#include <stddef.h>

/* SME (Scalable Matrix Extension) f16 outer-product GEMM for prefill.
 * SM8850: SME1, streaming VL 512 bit, one SME unit per CPU cluster
 * (cores 0-5: ~290 GMAC/s f16, cores 6-7: ~720 GMAC/s; tools/sme_probe). */

#define SME_TB 16          /* tokens per ZA tile (SVL 512: 16 x f32) */

int sme_available(void);   /* HWCAP2_SME and SVL == 512 */

/* K must be a multiple of 8.
 * Pack T activation rows (A + idx[t]*K, or A + t*K) to f16 in the FMOPA
 * layout ap[tb][K/2][16][2], tokens padded to a multiple of 32 with zeros.
 * sa[t] = power-of-two scale applied before the f16 conversion.
 * ap must hold sme_ap_elems(T, K) halves; sa must hold T floats. */
size_t sme_ap_elems(int T, int K);
void sme_pack_a(const float *A, const int *idx, int T, int K, uint16_t *ap, float *sa);
void sme_pack_a_range(const float *A, const int *idx, int T, int K, uint16_t *ap, float *sa, int tb0, int tb1);

/* Pack up to 32 f32 weight rows (w[r*K .. ]) into wp[2][K/2][16][2] f16
 * with per-row power-of-two scales sw[32] (missing rows are zero). */
void sme_pack_w(const float *w, int nrows, int K, uint16_t *wp, float *sw);

/* C[t*ldc + r0 + r] = sum_k A[t][k] * W[r][k] for t < T, r < nrows (<= 32),
 * from packed ap / wp and their scales. */
void sme_gemm_panel(const uint16_t *ap, const float *sa, int T, int K,
                    const uint16_t *wp, const float *sw, int nrows,
                    float *C, size_t ldc, size_t r0);

/* f32 FMOPA variant (exact f32 products, no scaling): ap holds
 * sme_ap_elems(T, K) floats, wp 32*K floats. */
void sme_pack_a_f32(const float *A, const int *idx, int T, int K, float *ap);
void sme_pack_a_f32_range(const float *A, const int *idx, int T, int K, float *ap, int tb0, int tb1);
void sme_pack_w_f32(const float *w, int nrows, int K, float *wp);
void sme_gemm_panel_f32(const float *ap, int T, int K, const float *wp, int nrows,
                        float *C, size_t ldc, size_t r0);

/* ---- attention for prefill: 32 query rows (4 tokens x 8 heads of one kv head)
 * against panels of 32 keys, with a running softmax over chunks of panels ---- */
#define SA_ROWS 32
#define SA_PAN 32          /* keys per panel */
#define SA_CHUNK 16        /* panels per sme_attn_chunk call at most */
#define SA_HD 256          /* largest head size; hd must be a multiple of 32 */
#define SA_PANEL_ELEMS(hd) ((size_t)SA_PAN * (hd))   /* halves per packed K or V panel */
typedef struct {
    float mx[SA_ROWS], sum[SA_ROWS], sa[SA_ROWS];    /* running max, sum of exp(score - mx), query scales */
    float acc[SA_ROWS * SA_HD];                      /* [row][hd] sum of exp(score - mx) * V */
    uint16_t q[SA_ROWS * SA_HD];
} sme_attn_state __attribute__((aligned(64)));
/* rows[i] = NULL: no such key. ks gets the key scales. */
void sme_attn_pack_k(const float *const rows[SA_PAN], int hd, uint16_t *kp, float *ks);
/* vscale: one power of two for all panels (max |V| * vscale < 2^15) */
void sme_attn_pack_v(const float *const rows[SA_PAN], int hd, float vscale, uint16_t *vp);
void sme_attn_begin(sme_attn_state *s, const float *const q[SA_ROWS], int hd);
/* panels pan[0..np) of the arrays kp / ks / vp; mask[i*32 + k] bit t: token t (rows 8t..8t+7)
 * attends to key k of panel pan[i]. scale multiplies the scores, vinv = 1 / vscale. */
void sme_attn_chunk(sme_attn_state *s, int hd, const uint16_t *kp, const float *ks, const uint16_t *vp,
                    const int *pan, int np, const uint8_t *mask, float scale, float vinv);

#endif
