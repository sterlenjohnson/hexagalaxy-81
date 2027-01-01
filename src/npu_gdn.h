#pragma once
/* npu_gdn - Qwen4 GDN (gated DeltaNet) prefill on the Hexagon v81 CDSP:
 * DSP conv1d+SiLU+L2norm and the HMX chunked-WY recurrence
 * (tools/htp/hmx_gdn_skel.c, method 8). Fixed shape: 16 k-heads, 32 v-heads,
 * d = 128, conv kernel 4, <= 128 tokens per call.
 *
 * The DSP keeps each layer's recurrent state (fp16 S, fp32 conv window) in a
 * persistent block, in its own head order (v-head p uses k-head p/2; fold8's
 * head h = (p & 1) * 16 + p / 2). npu_gdn_load / npu_gdn_store convert from /
 * to the engine's fp32 state in engine order. */
#include <stddef.h>
#include <stdint.h>

#define NPU_GDN_MAXB 128

typedef struct npu_gdn_layer npu_gdn_layer;

/* open the skel and allocate staging for n_layers recurrent layers plus
 * `extra` bytes for npu_mm; 0 = ok */
int npu_gdn_init(int n_layers, size_t extra);
int npu_gdn_ready(void);
void npu_gdn_shutdown(void);

/* conv_w: engine layout [8192][4]; norm_w: [128] */
npu_gdn_layer *npu_gdn_layer_new(const float *conv_w, const float *norm_w);

/* engine-order fp32 state <-> DSP block (S [32][128][128], conv [3][8192]);
 * load with S = conv = NULL clears the block (all-zero state) */
void npu_gdn_load(npu_gdn_layer *L, const float *S, const float *conv);
void npu_gdn_store(npu_gdn_layer *L, float *S, float *conv);

/* keep a copy of the layer's state / put it back after a failed run */
void npu_gdn_save(npu_gdn_layer *L);
void npu_gdn_undo(npu_gdn_layer *L);

/* engine v-head of DSP v-head p */
static inline int npu_gdn_head(int p) { return (p & 1) * 16 + (p >> 1); }

/* staging the caller fills before npu_gdn_run (B tokens, DSP head order):
 * qkv16 [B][8192] fp16 (q|k|v, v channels in DSP head order),
 * z16 [B][4096] fp16 (DSP head order), g/beta [128][32] (row t, DSP head),
 * y [B][4096] fp16 output (DSP head order) */
typedef struct {
    uint16_t *qkv16, *z16;
    float (*g)[32], (*beta)[32];
    const uint16_t *y;   /* fp16 */
} npu_gdn_io;
void npu_gdn_bufs(npu_gdn_io *io);
/* clean+invalidate host cache lines: call on staged rows after writing them
 * and on y rows before reading them (mailbox mode has no FastRPC maintenance) */
void npu_gdn_cache_flush(const void *p, size_t n);

/* run B tokens for layer L from the staged inputs; 0 = ok (y valid) */
int npu_gdn_run(npu_gdn_layer *L, int B);
double npu_gdn_last_us(void);


/* ---- for npu_mm.c: other jobs for the same worker ----
 * extra: the arena part reserved at init and its arena offset; NULL if there is
 * none or the library / mode cannot run matmul jobs */
void *npu_gdn_extra(uint32_t *off);
/* map a dma-buf into the DSP; the caller has cleaned the host cache */
int npu_gdn_map(const void *va, int fd, size_t size, uint32_t *dsp_va);
/* one job at a time: post mailbox words [4..], then wait; 0 = ok */
void npu_gdn_post(const uint32_t *words, int n);
int npu_gdn_wait(double *dsp_us);
/* configure DSP active HVX+HMX threads (2..6; 0 = unchanged) and clock vote
 * (0 = max, 1 = nom, 2 = svs; <0 = unchanged). Returns 0 on success. */
int npu_gdn_config(int dsp_threads, int vote_mode);
