#define _GNU_SOURCE
#include "qwen4.h"
#include "state.h"
#include "media.h"
#include "gguf.h"
#include "tok.h"
#include "pool.h"
#include "quant.h"
#include "qmat.h"
#include "gpu.h"
#include "npu.h"
#include "npu_mb.h"
#include "npu_gdn.h"
#include "npu_mm.h"
#include "gx.h"
#include "expert_cache.h"
#include "route_cache.h"
#include "async_io.h"
#include "telemetry.h"
#include "sme.h"
#include "prefetch.h"
#include "kv_quant.h"
#include <math.h>

static int g_kv_type = -1;

int qwen4_set_kv_type(const char *type_str) {
    int t = q4_kv_parse(type_str);
    if (t < 0) return -1;
    g_kv_type = t;
    return 0;
}

/* set during a FOLD8_MTP_K verify batch: T = 4..5 then keeps the small-T
 * (verify) kernels and no prefill prefetch, so it matches T <= 3 per token */
static int q4_in_verify;

#include <stdatomic.h>
#include <arm_neon.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <limits.h>
#include <sys/stat.h>
#include <sys/file.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#include <time.h>

#define Q4_MAX_LAYERS 48
#define Q4_MAX_PLE_HEADS 32
#define Q4_HC_MAX 8
#define Q4_MAX_EXPERTS 256

typedef struct {
    gguf_tensor *hc_attn_norm, *hc_attn_down, *hc_attn_up;
    gguf_tensor *hc_ffn_norm,  *hc_ffn_down,  *hc_ffn_up;
    gguf_tensor *qkvz, *ssm_beta_alpha, *ssm_conv1d, *ssm_a, *ssm_dt, *ssm_norm, *ssm_out;
    gguf_tensor *attn_q, *attn_k, *attn_v, *attn_q_norm, *attn_k_norm, *attn_output;
    gguf_tensor *idx_q, *idx_k, *idx_qn, *idx_kn;   /* QSA indexer (qwen4_qsa.h) */
    gguf_tensor *ffn_gate_inp, *ffn_gate_inp_shexp;
    gguf_tensor *gate_exps, *up_exps, *down_exps;
    gguf_tensor *gate_shexp, *up_shexp, *down_shexp;
    /* optional persistent GPU copies of Q4_K/Q5_K attention/SSM weights */
    gpu_tensor *gq_qkvz, *gq_ssm_out, *gq_hc_attn_up;
    gpu_tensor *gq_ssm_beta_alpha, *gq_hc_attn_down;
    gpu_tensor *gq_attn_q, *gq_attn_k, *gq_attn_v, *gq_attn_out;
    gpu_tensor *gq_router;
    int is_recr;
    int full_slot;
    float *ssm_state;              /* [32][128][128] */
    float *conv_state;             /* [3][8192] */
    npu_gdn_layer *ngl;            /* DSP GDN block (FOLD8_NPU_GDN) */
    int ngl_live;                  /* 1: DSP block holds the state, fp32 copy stale */
    int ngl_zero;                  /* 1: state known all-zero (fresh): load = clear */
} q4_layer;

typedef struct {
    int n_vocab, n_embd, n_layer, n_head, n_head_kv, head_dim, n_rot, n_ctx;
    int hc, hc_dim, hc_lr;
    int n_expert, n_expert_used, n_ff_exp, n_ff_shexp;
    int n_expert_used_model;       /* GGUF expert_used_count (8) */
    int ssm_state_dim, ssm_dt_rank, ssm_n_group, ssm_inner, ssm_conv_kernel;
    float rms_eps, rope_theta;
    int ple_layer, ple_n_heads, ple_head_dim, ple_ngram, ple_heads_per_ngram;
    int ple_conv_kernel, ple_eos, ple_image;
    uint64_t ple_mult[8];
    uint32_t ple_off[Q4_MAX_PLE_HEADS], ple_vocab[Q4_MAX_PLE_HEADS];
} q4_cfg;

/* Batched-prefill workspace. One buffer set is shared by every layer (layers
   are processed one at a time), so this is the only extra activation state
   compared with the sequential path. Every buffer is [cap][width]. */
typedef struct {
    int cap;
    float *res;                    /* [cap][hc_dim] */
    float *xn;                     /* [cap][hc_dim] */
    float *mixed;                  /* [cap][n_embd] */
    float *block;                  /* [cap][n_embd] */
    float *inject;                 /* [cap][hc] */
    float *hc_gate;                /* [cap][hc_dim] */
    int hc_pend;                   /* the last residual update is still to be done (hc_flush) */
    float *lo_inject;              /* [cap][hc_lr+hc] */
    float *lo;                     /* [cap][hc_lr] */
    float *x;                      /* [cap][n_embd] */
    /* attention */
    float *qfull;                  /* [cap][2*n_head*head_dim] */
    float *qbuf;                   /* [cap][n_head*head_dim] */
    float *qgate;                  /* [cap][n_head*head_dim] */
    float *kbuf;                   /* [cap][n_head_kv*head_dim] */
    float *vbuf;                   /* [cap][n_head_kv*head_dim] */
    float *att_out;                /* [cap][n_head*head_dim] */
    float *scores;                 /* [n_threads][n_ctx] per-worker scratch */
    /* GDN */
    float *qkvz;                   /* [cap][2*ssm_inner + 2*ssm_dt_rank*ssm_state_dim] */
    float *conv_out;               /* [cap][2*ssm_inner] */
    float *ba;                     /* [cap][2*ssm_dt_rank] */
    float *ssm_final;              /* [cap][ssm_inner] */
    /* PLE */
    float *ple_emb;                /* [cap][ple_n_heads*ple_head_dim] */
    float *ple_key;                /* [cap][hc_dim] */
    float *ple_val;                /* [cap][n_embd] */
    /* MoE */
    float *router;                 /* [cap][n_expert] */
    float *moe_out;                /* [cap][n_embd] */
    int egcap;                     /* cap * n_expert_used */
    float *eg_gate, *eg_up, *eg_hidden; /* [egcap][n_ff_exp] */
    float *eg_down;                /* [egcap][n_embd] */
    int *sel;                      /* [egcap] expert id per selection */
    float *wsel;                   /* [egcap] normalized weight per selection */
    int *eg_tok, *eg_sid, *eg_pos;  /* [egcap] grouping maps */
    /* per-worker dequantized weight row scratch for batched matmul */
    float *wrow;
    int wrow_stride;
    float *wblk;                    /* [n_threads][MM_RB][wrow_stride] */
} q4_batch;

/* draft-layer context fill: residual rows kept per small batch, rows that may
 * wait for the next draft, rows per fill chunk */
#define MTPF_MAX 8
#define MTPF_PEND 16
#define MTPF_ROWS 32

static double mtpf_s[2]; static long mtpf_n[2];   /* draft-context fill: [0] decode, [1] prompt */
struct qwen4_model {
    gguf_file g;
    tokenizer tok;
    q4_cfg c;
    q4_layer L[Q4_MAX_LAYERS];
    gguf_tensor *tok_embd, *out_w;
    gguf_tensor *out_hc_norm, *out_hc_down, *out_hc_up;
    gguf_tensor *ple_table, *ple_key, *ple_value, *ple_conv1d;
    gguf_tensor *ple_norm_key, *ple_norm_query, *ple_norm_conv;
    size_t ple_row_bytes;
    uint64_t ple_rows;
    pool_t *pool;
    int n_threads, n_full;
    q4_batch B;                    /* batched-prefill workspace */
    int batch_cap, batch_ok;
    struct { uint8_t *p; size_t n; } big[48]; int n_big;   /* prefill workspace, see batch_release */
    gpu_head *gpu;              /* optional Adreno output-head offload */
    gpu_tensor *g_ple_key, *g_ple_value;
    int gpu_failed;
    /* attention/SSM offload bookkeeping */
    int gpu_n, gpu_skip_q8, gpu_skip_f32, gpu_skip_other, gpu_fail;
    uint64_t gpu_bytes;
    /* unsupported matvec tensor types seen while offloading */
    int gpu_unsup_n;
    uint32_t gpu_unsup_type[16];
    int gpu_unsup_count[16];
    const char *gpu_unsup_example[16];

    uint8_t *kv_k, *kv_v;          /* [n_full][n_ctx][n_head_kv][kv_row_bytes] */
    int kv_hi;                     /* rows below this may be nonzero (qwen4_reset) */
    /* QSA indexer, see qwen4_qsa.h */
    int idx_on, idx_h, idx_d, idx_topb;
    float *idx_raw;                /* [n_full][QS_RING][idx_d] raw keys by position mod QS_RING */
    float *idx_pool;               /* [n_full][n_ctx/4+1][idx_d] block keys */
    q4_kv_type kv_type;
    size_t kv_row_bytes;           /* bytes per (pos, kvh) vector of head_dim */
    float *ple_hist;               /* [9][8192] */
    int prev1, prev2;

    /* scratch, reused for one token at a time */
    float *res;                    /* [4][2048] */
    float *x;                      /* [2048] */
    float *emb;                    /* [2048] */
    float *ple_emb;                /* [2048] */
    float *ple_key_buf;            /* [8192] */
    float *ple_val_buf;            /* [2048] */
    float *ple_key_norm;           /* [8192] */
    float *ple_query_norm;         /* [8192] */
    float *ple_gated;              /* [8192] */
    float *ple_conv_norm;          /* [8192] */
    float *ple_conv_out;           /* [8192] */
    float *ple_conv_w;             /* [4*8192] */
    float *xn;                     /* [8192] */
    float *lo_inject;              /* [260] */
    float *lo;                     /* [256] */
    float *hc_gate;                /* [8192] */
    float *hc_mixed;               /* [2048] */
    float *block_out;              /* [2048] */
    float *inject;                 /* [4] */
    float *qkvz;                   /* [12288] */
    float *conv_out;               /* [8192] */
    float *ba;                     /* [64] */
    float *ssm_final;              /* [4096] */
    float *qfull;                  /* [8192] */
    float *qbuf;                   /* [16][256] */
    float *qgate;                  /* [16][256] */
    float *kbuf;                   /* [2][256] */
    float *vbuf;                   /* [2][256] */
    float *att_out;                /* [4096] */
    float *att_scores;             /* [16][n_ctx] */
    float *logits;                 /* [n_vocab] */
    float *router;                 /* [256] */
    float *moe_out;                /* [2048] */
    float *expert_gate;            /* [512] */
    float *expert_up;              /* [512] */
    float *expert_hidden;          /* [512] */
    float *expert_down;            /* [2048] */
    float *shexp_gate;             /* [512] */
    float *shexp_up;               /* [512] */
    float *shexp_hidden;           /* [512] */
    float *shexp_down;             /* [2048] */
    float *rope_cos, *rope_sin;    /* [n_ctx][32] */
    /* BF16 activation scratch for the q4_dot_row_bf16 fast path
     * (FOLD8_BF16_DOT): one transient conversion buffer per matvec call,
     * x_bf16_cap elements. Not weights - see docs/kernel-hw-map.md §0. */
    uint16_t *x_bf16;
    uint16_t *x_bf16_lo;      /* FOLD8_BF16_DOT=2 lo plane */
    uint64_t x_bf16_cap;
    /* int8 SDOT scratch for IQ1_S expert matvecs (FOLD8_IQ1_INT8):
     * quantized activations + per-32-block scales and f32 sums.
     * Transient per-matvec scratch, not weights (§0). */
    int8_t *x_i8;
    int8_t *x_i8_lo;          /* 5d-int16: lo plane of the hi/lo split */
    int8_t *x_hl;             /* KQ8 int16 SMMLA: interleaved hi/lo, 2*cap */
    float *x_sx;
    float *x_bsum;
    /* per-32 int8 KQ8 scales, separate from x_sx/x_bsum: a Q8_0 job in the
     * same batch re-quantizes the hl scales (amax/16256) into x_sx */
    float *x_sx8, *x_bsum8;
    int i8_block;          /* inside a T > FOLD8_KQ8_I8_MAXT batch: no int8 activations */
    int8_t *x_i8p;            /* FOLD8_KQ8_I8: token paired with itself, 2*cap */
    uint64_t x_i8_cap;

    /* memory-tier policy: attention in RAM, hot experts in RAM,
       PLE + cold experts streamed from SSD and dropped after use */
    int pol_enabled, pol_hot_hits;
    int pol_expert_drop, pol_ple_drop, pol_expert_prefetch;
    uint16_t expert_hits[Q4_MAX_LAYERS][Q4_MAX_EXPERTS];
    uint64_t pol_ple_drops, pol_expert_drops, pol_expert_keeps, pol_attn_bytes;
    uint64_t pol_prefetch_recs;         /* ghost-score prefetch recommendations */

    /* expert-reuse instrumentation (FOLD8_Q4_TRACE=1): mincore residency at
       the moment of need + reuse-distance histogram, so cache/prefetch
       policies can be evaluated against measured data instead of guesses. */
    int exp_trace;
    uint64_t exp_act;                /* expert-activation counter */
    uint64_t exp_reads;              /* traced expert slice groups */
    uint64_t exp_slice_bytes;        /* expert slice bytes touched */
    uint64_t exp_res_bytes;          /* of those, bytes RAM-resident at need */
    uint64_t exp_reuse_bins[9];      /* first | d=1 | 2-4 | 5-16 | 17-64 |
                                        65-256 | 257-1024 | 1025-4096 | >4096 */
    uint32_t exp_last[Q4_MAX_LAYERS][Q4_MAX_EXPERTS];

    /* History-based expert prefetch (FOLD8_Q4_HIST_PREFETCH=1). Measured
       reuse (FOLD8_Q4_TRACE): 48% of expert activations reuse an expert at
       distance 257-1024 activations - i.e. the previous 1-3 tokens - and
       0% below 257. So at each moe_ffn, MADV_WILLNEED the NEXT layer's
       remembered top-8 set from the previous token: zero-copy async warming
       that overlaps ~110 ms/layer of compute and targets exactly that band. */
    int hist_prefetch;
    int hist_sel[Q4_MAX_LAYERS][16];
    int hist_valid[Q4_MAX_LAYERS];

    /* Explicit expert weight cache (FOLD8_EXPERT_CACHE_MB, default off):
       Strata/Polystrata-style resident copies of routed expert slices under
       a hard byte budget, filled on demand and ranked by reuse. Misses are
       staged through async_io (O_DIRECT when the filesystem allows, so the
       page cache is not polluted) before insertion; hits compute straight
       from RAM. This is the explicitly managed working set the README
       identifies as the main open memory work: it caps the engine's expert
       footprint and keeps frequently routed experts resident even when the
       OS page cache would evict them under RAM pressure. */
    expert_cache *ecache;
    route_cache *rcache, *rcache_snap, *rcache_snap0;
    /* Persistent hot-expert list (2026-12-18): routed-use counts per
       (layer, expert) this session, merged into hot_path at exit; with the
       cache on, the hottest entries are preloaded at startup. */
    uint32_t *hot_use;         /* [n_layer * n_expert] decode/verify (T<=3) uses since last flush */
    uint32_t *hot_pre;         /* [n_layer * n_expert] prefill (T>=4) uses since last flush */
    uint64_t hot_tok_dec, hot_tok_pre; /* tokens routed since last flush */
    int hot_saved_once;        /* this process already counted as a session */
    char hot_path[1024];
    /* Tier-1: NPU-visible rpcmem hot-expert tier (FOLD8_EC_T1_MB, default
       off): the hottest hot-list experts preloaded into pinned DMA memory
       at startup, served before the T2 RAM cache and SSD staging. */
    struct q4_t1 *t1;
    int io_lookahead;      /* 4c: expert k+1 staging lookahead */
    int ec_no_pf_insert;   /* 4d(a): skip cache insert in batched prefill */
    int ec_zcopy;          /* 4a: zero-copy O_DIRECT reads into cache slots */
    /* KQ8 (5d) site-scope diagnostics: mv_scope = which family the current
     * matvec belongs to (1=FFN/shared, 2=ATTN/GDN-SSM glue, 4=HEAD), set by
     * the eval loops; kq8_en_mask = families FOLD8_KQ8_SCOPE allows (default
     * all). The kq8 gate requires (mv_scope & kq8_en_mask). */
    int mv_scope;
    int kq8_en_mask;
    /* Pre-decoded K-quant scale/min sidecar (FOLD8_KQ_PRE, 2026-12-21):
       for each dense Q4_K/Q5_K tensor, 16 bytes per superblock per row
       (the km_unpack16 output), so the hot SMMLA kernel loads instead of
       decoding. ~11% extra RAM over the Q4_K bytes (9% for Q5_K). */
    struct { const uint8_t *wbase; size_t wbytes, rb, nsb; const uint8_t *dsc; }
        kq_dsc[512];
    int n_kq_dsc;
    afio_t *expert_io;         /* async slice reader on the main shard */
    pfq *xpf;                  /* cross-layer expert prefetch reader (FOLD8_XPF) */
    uint8_t *ec_stage;         /* [ec_entry_bytes] staging for a missed expert */
    size_t ec_entry_bytes;     /* max gate+up+down slice across layers */
    size_t ec_budget_bytes;

    /* decode phase timers (FOLD8_Q4_TRACE=1): where the per-forward time
       actually goes - embed, attention/PLE, MoE, output head. */
    uint64_t t_embed_ns, t_attn_ns, t_moe_ns, t_head_ns, t_total_ns;
    uint64_t t_fwd;
    /* Profiler extensions (FOLD8_Q4_TRACE=1), directive 2026-12-17:
     * per-phase UFS read-byte attribution, PLE gather bytes, per-type
     * matvec time/elements for the dequant-vs-dot split. */
    uint64_t prof_io[4];              /* embed / attn+ple / moe / head */
    uint64_t prof_ple_bytes;          /* PLE table row bytes gathered */
    uint64_t prof_ple_gathers;
    uint64_t t_mv_ns[32];             /* matvec time, indexed by type id */
    uint64_t t_mv_elems[32];          /* matvec n_in*n_out, indexed by type id */
    /* Step-1 MoE wall decomposition (instrumentation only, FOLD8_Q4_TRACE).
     * dbg_tel0* baselines telemetry/afio at the FIRST decode token so the
     * printed per-fwd numbers exclude warmup+prefill expert traffic. */
    uint64_t dbg_moe_router_ns, dbg_moe_prefetch_ns, dbg_moe_serve_ns;
    uint64_t dbg_moe_trace_ns, dbg_moe_calc_ns, dbg_moe_shared_ns;
    uint64_t dbg_hc_ffn_ns;           /* hc_mix(ffn) + hc_combine around moe_ffn */
    uint64_t dbg_pool_expert;         /* pool_run dispatches for expert types */
    /* FOLD8_PREGATE_PROBE: next-layer router on this layer's FFN input */
    int pg_pred[64][8]; int pg_valid[64];
    uint64_t pg_hit, pg_tot, pg_hit_miss, pg_tot_miss;
    uint64_t dbg_tel0[TELEM_COUNTER_COUNT], dbg_tel0_t[TELEM_TIMER_COUNT];
    uint64_t dbg_afio0_reads, dbg_afio0_bytes;
    int dbg_tel0_set;
    /* Step-3 diagnostics: per-call-site matvec wall tracking keyed by raw w
     * pointer (tensor names resolved at report time), plus fault counters
     * snapshotted at load for per-forward ru_majflt/minflt deltas. */
    struct mv_site {
        const void *w;
        uint32_t type;
        uint64_t n_in, n_out, ns, elems, calls;
    } mv_sites[4096];
    long ru_majflt0, ru_minflt0;

    /* MTP draft module: blk.<n_layer> (a full-attention transformer layer,
       loaded as L[n_layer]) plus blk.<n_layer>.nextn.* projections. Loaded
       when qwen4exp.nextn_predict_layers >= 1; drafting/verification is not
       wired into generation yet. */
    int mtp_ok;
    gguf_tensor *mtp_eh_proj, *mtp_enorm, *mtp_hnorm;
    gguf_tensor *mtp_hc_head_norm, *mtp_hc_head_down, *mtp_hc_head_up;
    float *mtp_res;       /* [hc_dim] draft residual (eh_proj output) */
    float *mtp_h;         /* [hc_dim] h captured from the main model */
    float *mtp_h_norm;    /* [hc_dim] RMS(hnorm) of mtp_h */
    float *mtp_e_norm;    /* [n_embd] RMS(enorm) of the token embedding */
    float *mtp_eh_in;     /* [hc][2*n_embd] eh_proj input scratch */
    float *mtp_logits;    /* [n_vocab] draft logits */
    float *mtp_h0;        /* [hc_dim] row-0 residual of the last verify batch */
    /* draft-layer context fill (mtp_note / mtp_flush) */
    int mtp_fill;         /* 1 = keep blk.<n_layer>'s KV rows complete */
    float *mtp_st;        /* [MTPF_MAX][hc_dim] residuals of the last batch */
    int mtp_st_pos, mtp_st_n;
    float *mtp_pd;        /* [MTPF_PEND][hc_dim] h of rows waiting for a fill */
    int mtp_pd_n, mtp_pd_tok[16], mtp_pd_pos[16];
    int mtp_drafted;      /* last position the draft wrote itself, -1 = none */
    float *mtp_fr;        /* [MTPF_ROWS][hc_dim] fill residual workspace */
    /* speculative-decoding state snapshot (GDN ssm/conv states + ple_hist
       + the PLE n-gram context prev1/prev2 that ple_layer_batch rewrites),
       used to undo a batched verify that drafted a rejected token */
    float *spec_snap;
    float *spec_snap2;   /* post-row checkpoints written during verify: row r at r*spec_ck_stride */
    int spec_ck_rows;    /* rows checkpointed by the next verify batch (1, or 2 for T=3) */
    int spec_ck_cap;     /* checkpoints spec_snap2 has room for */
    size_t spec_ck_stride;
    float *mtp_h1;       /* row-1 residual of a T=3 verify */
    int spec_prev1, spec_prev2;
};

static int q4_env_trace(void) {
    static int v = -1;
    if (v < 0) { const char *s = getenv("FOLD8_Q4_TRACE"); v = s && *s && strcmp(s, "0"); }
    return v;
}

static int q4_env_trace_all(void) {
    static int v = -1;
    if (v < 0) { const char *s = getenv("FOLD8_TRACE"); v = s && *s && strcmp(s, "0"); }
    return v;
}

/* FOLD8_RES_DUMP=<path>: debug-only residual dump for path bisection.
   Record = int32 pos, int32 layer, int32 stage, then hc_dim floats.
   Stages: 0 after attn combine, 1 after ffn combine. */
static FILE *q4_res_dump_f(void) {
    static int init = 0; static FILE *f = NULL;
    if (!init) { init = 1; const char *p = getenv("FOLD8_RES_DUMP");
        if (p && *p) f = fopen(p, "wb"); }
    return f;
}
static void q4_res_dump(int pos, int layer, int stage, const float *r, int n) {
    FILE *f = q4_res_dump_f();
    if (!f) return;
    int h[4] = { pos, layer, stage, n };
    fwrite(h, 4, 4, f); fwrite(r, 4, (size_t)n, f); fflush(f);
}

static int q4_env_flag(const char *name, int def) {
    const char *s = getenv(name);
    if (!s || !*s) return def;
    return strcmp(s, "0") != 0;
}

static void q4_route_report(void);
static int gx_on, gx_max_t = 8, gx_check;
static double gx_chk_num, gx_chk_den, gx_chk_max; static long gx_chk_n;
static void gx_exit_report(void) {
    gx_report();
    if (gx_chk_n)
        fprintf(stderr, "gx check: %ld slots, rel L2 err %.3e overall, worst slot %.3e\n",
                gx_chk_n, gx_chk_den > 0 ? sqrt(gx_chk_num / gx_chk_den) : 0, gx_chk_max);
}
static int moe_eq4_on(void);

static int q4_env_int(const char *name, int def) {
    const char *s = getenv(name);
    if (!s || !*s) return def;
    return atoi(s);
}

/* Storage bytes actually read from disk this process-wide so far
 * (/proc/self/io read_bytes). ~5-10us per call; used at phase boundaries
 * under FOLD8_Q4_TRACE to attribute UFS traffic to phases. */
static uint64_t q4_io_read_bytes(void) {
    FILE *f = fopen("/proc/self/io", "r");
    if (!f) return 0;
    char line[128];
    uint64_t v = 0;
    while (fgets(line, sizeof(line), f)) {
        if (!strncmp(line, "read_bytes:", 11)) { v = strtoull(line + 11, NULL, 10); break; }
    }
    fclose(f);
    return v;
}

static uint64_t q4_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}

static size_t q4_page_round_down(const void *p) {
    const uintptr_t page = (uintptr_t) sysconf(_SC_PAGESIZE);
    return (size_t) ((uintptr_t) p & ~(page - 1));
}

static size_t q4_page_round_up(const void *p, size_t n) {
    const uintptr_t page = (uintptr_t) sysconf(_SC_PAGESIZE);
    const uintptr_t end = (uintptr_t) p + n;
    return (size_t) (((end + page - 1) & ~(page - 1)) - q4_page_round_down(p));
}

static void q4_mem_drop(const void *p, size_t n) {
    if (!p || !n) return;
    (void) madvise((void *) q4_page_round_down(p), q4_page_round_up(p, n), MADV_DONTNEED);
}

static void q4_mem_willneed(const void *p, size_t n) {
    if (!p || !n) return;
    const uint8_t *q = (const uint8_t *) q4_page_round_down(p);
    size_t left = q4_page_round_up(p, n);
    while (left) {
        size_t chunk = left > (64u << 20) ? (64u << 20) : left;
        (void) madvise((void *) q, chunk, MADV_WILLNEED);
        q += chunk;
        left -= chunk;
    }
}

/* Count the bytes of [p, p+n) that mincore reports resident in RAM right now.
   Page-granular: rounding adds at most two partial pages per slice, which is
   noise next to ~200 KB expert slices. Returns 0 on success, -1 if the slice
   is larger than the scratch vector or mincore fails. */
static int q4_mincore_resident(const void *p, size_t n, size_t *resident) {
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    const uintptr_t start = (uintptr_t) p & ~(uintptr_t) (page - 1);
    const size_t span = (((uintptr_t) p + n + page - 1) & ~(uintptr_t) (page - 1)) - start;
    const size_t npages = span / page;
    unsigned char vec[4096];
    if (!p || !n || npages > sizeof(vec)) return -1;
    if (mincore((void *) start, span, vec) != 0) return -1;
    size_t res = 0;
    for (size_t i = 0; i < npages; i++) res += (vec[i] & 1u);
    *resident = res * page;
    return 0;
}

/* Record one expert activation: how much of its gate/up/down slice is in RAM
   at the moment of need, and how many activations since this expert was last
   used. Decode traces each of the top-8 experts per layer per token; the
   batched path traces each grouped expert once per chunk. */
static void q4_expert_trace(qwen4_model *m, int il, int e,
                            const void *gw, size_t gbytes,
                            const void *uw, size_t ubytes,
                            const void *dw, size_t dbytes) {
    if (!m->exp_trace || il < 0 || il >= Q4_MAX_LAYERS || e < 0 || e >= Q4_MAX_EXPERTS)
        return;
    m->exp_act++;
    m->exp_reads++;
    m->exp_slice_bytes += gbytes + ubytes + dbytes;
    size_t r = 0;
    if (q4_mincore_resident(gw, gbytes, &r) == 0) m->exp_res_bytes += r;
    r = 0;
    if (q4_mincore_resident(uw, ubytes, &r) == 0) m->exp_res_bytes += r;
    r = 0;
    if (q4_mincore_resident(dw, dbytes, &r) == 0) m->exp_res_bytes += r;
    uint32_t *last = &m->exp_last[il][e];
    if (*last == 0) {
        m->exp_reuse_bins[0]++;                    /* first use */
    } else {
        uint64_t d = m->exp_act - *last;           /* activations since last use */
        if (d <= 1) m->exp_reuse_bins[1]++;
        else if (d <= 4) m->exp_reuse_bins[2]++;
        else if (d <= 16) m->exp_reuse_bins[3]++;
        else if (d <= 64) m->exp_reuse_bins[4]++;
        else if (d <= 256) m->exp_reuse_bins[5]++;
        else if (d <= 1024) m->exp_reuse_bins[6]++;
        else if (d <= 4096) m->exp_reuse_bins[7]++;
        else m->exp_reuse_bins[8]++;
    }
    *last = (uint32_t) m->exp_act;
}

static uint64_t q4_tensor_bytes(const gguf_tensor *t) {
    if (!t || !t->ndim) return 0;
    uint64_t rows = 1;
    for (uint32_t i = 1; i < t->ndim; i++) rows *= t->dims[i];
    return (uint64_t) q4_row_bytes(t->type, t->dims[0]) * rows;
}

static void q4_mem_policy_init(qwen4_model *m) {
    m->pol_enabled = q4_env_flag("FOLD8_Q4_POLICY", 1);
    /* Step 3 (4c/4d): both default OFF until the guarded A/B says otherwise */
    /* default on since 2026-12-19: required by the hit-first batched expert
     * path and the fan-out (FOLD8_IO_FANOUT) - decode 4.4 -> 9.0 tok/s */
    m->io_lookahead = q4_env_flag("FOLD8_IO_LOOKAHEAD", 1);
    m->ec_no_pf_insert = q4_env_flag("FOLD8_EC_NO_PF_INSERT", 0);
    m->ec_zcopy = q4_env_flag("FOLD8_EC_ZERO_COPY", 0);
    /* KQ8 scope mask: comma list of ffn/attn/head; default all three */
    m->kq8_en_mask = 7;
    m->mv_scope = 7;
    {
        const char *sc = getenv("FOLD8_KQ8_SCOPE");
        if (sc && *sc) {
            int mask = 0;
            const char *p = sc;
            while (*p) {
                if (!strncmp(p, "ffn", 3)) { mask |= 1; p += 3; }
                else if (!strncmp(p, "attn", 4)) { mask |= 2; p += 4; }
                else if (!strncmp(p, "head", 4)) { mask |= 4; p += 4; }
                else p++;
                if (*p == ',') p++;
            }
            if (mask) m->kq8_en_mask = mask;
        }
    }
    m->exp_trace = q4_env_trace();
    m->hist_prefetch = q4_env_flag("FOLD8_Q4_HIST_PREFETCH", 0);
    m->pol_hot_hits = q4_env_int("FOLD8_Q4_HOT_HITS", 4);
    m->pol_expert_drop = q4_env_flag("FOLD8_Q4_EXPERT_DROP", 0);
    m->pol_ple_drop = q4_env_flag("FOLD8_Q4_PLE_DROP", 1);
    m->pol_expert_prefetch = q4_env_flag("FOLD8_Q4_EXPERT_PREFETCH", 0);
    if (m->pol_hot_hits < 1) m->pol_hot_hits = 1;

    if (!m->pol_enabled || !q4_env_flag("FOLD8_Q4_ATTN_PREFETCH", 1)) return;

    for (int il = 0; il < m->c.n_layer; il++) {
        q4_layer *L = &m->L[il];
        gguf_tensor *ts[] = {
            L->attn_q, L->attn_k, L->attn_v, L->attn_q_norm, L->attn_k_norm,
            L->attn_output, L->qkvz, L->hc_attn_norm, L->hc_attn_down,
            L->hc_attn_up, L->ssm_beta_alpha, L->ssm_conv1d, L->ssm_a,
            L->ssm_dt, L->ssm_norm, L->ssm_out,
        };
        for (size_t i = 0; i < sizeof(ts) / sizeof(ts[0]); i++) {
            uint64_t bytes = q4_tensor_bytes(ts[i]);
            if (!bytes) continue;
            q4_mem_willneed(ts[i]->data, (size_t) bytes);
            m->pol_attn_bytes += bytes;
        }
    }
    gguf_tensor *dense[] = {
        m->tok_embd, m->out_w, m->out_hc_norm, m->out_hc_down, m->out_hc_up,
        m->ple_key, m->ple_value, m->ple_conv1d, m->ple_norm_key,
        m->ple_norm_query, m->ple_norm_conv,
    };
    for (size_t i = 0; i < sizeof(dense) / sizeof(dense[0]); i++) {
        uint64_t bytes = q4_tensor_bytes(dense[i]);
        if (!bytes) continue;
        q4_mem_willneed(dense[i]->data, (size_t) bytes);
        m->pol_attn_bytes += bytes;
    }
    if (q4_env_trace())
        fprintf(stderr, "q4 mem: attention/RAM prefetch %.2f GB, hot expert threshold %d\n",
                (double) m->pol_attn_bytes / 1e9, m->pol_hot_hits);
}

/* ---------- expert weight cache + async slicing ---------- */

/* Read one expert slice through async_io into dst. Only slices of the main
   shard's mapping can be staged (the async reader is opened on the main
   file), and the whole slice must fit inside it. Returns 0 when dst is fully
   filled; -1 otherwise (the caller then falls back to the mapped slice). */
static int q4_slice_off(const qwen4_model *m, const void *src, size_t len,
                        uint64_t *off_out) {
    const uint8_t *q = (const uint8_t *) src;
    if (m->g.n_maps < 1) return -1;
    const uint8_t *base = (const uint8_t *) m->g.maps[0];
    if (!base) return -1;
    size_t sz = m->g.map_sizes[0];
    if (q < base || q >= base + sz) return -1;
    uint64_t off = (uint64_t) (q - base);
    if (len > sz - (size_t) off) return -1;
    *off_out = off;
    return 0;
}

static int q4_read_slice(qwen4_model *m, const void *src, uint8_t *dst, size_t len) {
    if (!m->expert_io || !len) return -1;
    uint64_t off;
    if (q4_slice_off(m, src, len, &off) != 0) return -1;
    if (afio_submit(m->expert_io, off, len) < 0) return -1;
    int slot;
    void *buf;
    size_t got = 0;
    if (afio_wait(m->expert_io, &slot, &buf, &got) != 0) return -1;
    if (got < len) { afio_release(m->expert_io, slot); return -1; }
    memcpy(dst, buf, len);
    afio_release(m->expert_io, slot);
    return 0;
}

/* ---- 4c lookahead staging (FOLD8_IO_LOOKAHEAD=1) -------------------------
 * One expert miss = 3 slice reads (~250 KB each) that the synchronous path
 * serializes ahead of its compute (~162 ms/fwd exposed at -t 4, step-1
 * decomposition). Lookahead submits expert k+1's slices right after expert
 * k's serve resolves, so the reads overlap expert k's matvecs; expert k+1's
 * serve then only waits out whatever did not finish. afio has AFIO_NBUFS=4
 * slots: 3 in flight + 1 spare. On any failure the in-flight slices are
 * drained and the caller falls back to the synchronous path. */
static void q4_expert_drain(qwen4_model *m) {
    int slot;
    void *buf;
    size_t got;
    /* afio_wait returns -1 (EAGAIN) once nothing is queued/reading/ready;
     * a slot_err exit frees that slot, and any residue only degrades to
     * EAGAIN on later submits -> mapped-slice fallback stays correct. */
    while (afio_wait(m->expert_io, &slot, &buf, &got) == 0)
        afio_release(m->expert_io, slot);
}

static int q4_expert_submit(qwen4_model *m, const uint8_t *mgw, const uint8_t *muw,
                            const uint8_t *mdw, size_t gs, size_t us, size_t ds) {
    uint64_t o1, o2, o3;
    if (!m->expert_io || !m->ec_stage) return -1;
    if (q4_slice_off(m, mgw, gs, &o1) != 0 || q4_slice_off(m, muw, us, &o2) != 0 ||
        q4_slice_off(m, mdw, ds, &o3) != 0) return -1;
    if (afio_submit(m->expert_io, o1, gs) < 0) return -1;
    if (afio_submit(m->expert_io, o2, us) < 0) { q4_expert_drain(m); return -1; }
    if (afio_submit(m->expert_io, o3, ds) < 0) { q4_expert_drain(m); return -1; }
    return 0;
}

/* Wait out the pending expert's 3 slices into ec_stage (seq order = submit
 * order: gate, up, down). 0 on success; -1 leaves the caller to drain +
 * synchronous-serve. */
static int q4_expert_wait_stage(qwen4_model *m, size_t gs, size_t us, size_t ds) {
    size_t lens3[3] = { gs, us, ds };
    uint8_t *dst = m->ec_stage;
    for (int i = 0; i < 3; i++) {
        int slot;
        void *buf;
        size_t got = 0;
        if (afio_wait(m->expert_io, &slot, &buf, &got) != 0) return -1;
        if (got < lens3[i]) { afio_release(m->expert_io, slot); return -1; }
        memcpy(dst, buf, lens3[i]);
        afio_release(m->expert_io, slot);
        dst += lens3[i];
    }
    return 0;
}

/* Wait out the pending expert's 3 slices and insert it into the cache
 * straight from the afio buffers (one copy instead of afio->ec_stage->blob).
 * On success the slice pointers point into the cache blob, which is PINNED
 * (*pinned = 1; the caller unpins after compute). If the cache refuses the
 * insert, the slices land in ec_stage as before (*pinned = 0). -1: read
 * failure, nothing consumed beyond the failing slot (caller drains). */
static int zc_fanout_on(void) {
    static int v = -1;
    if (v < 0) v = q4_env_flag("FOLD8_EC_ZC_FANOUT", 0);
    return v;
}
static int wait_insert_on(void) {
    static int v = -1;
    if (v < 0) v = q4_env_flag("FOLD8_EC_WAIT_INSERT", 1);
    return v;
}
static int q4_expert_wait_insert(qwen4_model *m, int il, int e,
                                 size_t gs, size_t us, size_t ds,
                                 const uint8_t **pgw, const uint8_t **puw,
                                 const uint8_t **pdw, int *pinned) {
    size_t lens3[3] = { gs, us, ds };
    int slots[3];
    void *bufs[3];
    *pinned = 0;
    for (int i = 0; i < 3; i++) {
        size_t got = 0;
        if (afio_wait(m->expert_io, &slots[i], &bufs[i], &got) != 0) {
            for (int k = 0; k < i; k++) afio_release(m->expert_io, slots[k]);
            return -1;
        }
        if (got < lens3[i]) {
            for (int k = 0; k <= i; k++) afio_release(m->expert_io, slots[k]);
            return -1;
        }
    }
    const expert_weights *ew = NULL;
    uint64_t i0 = telemetry_timer_begin();
    if (expert_cache_insert(m->ecache, il, e, bufs[0], gs, bufs[1], us, bufs[2], ds) == 0)
        ew = expert_cache_peek_pin(m->ecache, il, e);
    telemetry_timer_end(TELEM_TIMER_INSERT_NS, i0);
    if (ew) {
        *pinned = 1;
        *pgw = (const uint8_t *) ew->gate;
        *puw = (const uint8_t *) ew->up;
        *pdw = (const uint8_t *) ew->down;
    } else {
        uint8_t *dst = m->ec_stage;
        for (int i = 0; i < 3; i++) { memcpy(dst, bufs[i], lens3[i]); dst += lens3[i]; }
        *pgw = m->ec_stage;
        *puw = m->ec_stage + gs;
        *pdw = m->ec_stage + gs + us;
    }
    for (int i = 0; i < 3; i++) afio_release(m->expert_io, slots[i]);
    return 0;
}

/* ---- step 4a zero-copy (FOLD8_EC_ZERO_COPY=1) ----------------------------
 * Reserve 4K-aligned cache slots sized align4k((off&4095)+len), pread each
 * slice DIRECTLY into its slot (head_pad = off & 4095), commit the entry -
 * zero copies, no ec_stage, no insert memcpy. The entry is pinned from
 * reserve (in_flight) until commit, and engine-pinned again across the
 * serve->compute window so a later expert's reserve-eviction can never
 * free a blob whose pointer compute is reading. On any failure the caller
 * falls back to the legacy staging path. */
static int q4_zc_submit(qwen4_model *m, int il, int e,
                        const uint8_t *mgw, const uint8_t *muw,
                        const uint8_t *mdw, size_t gs, size_t us, size_t ds,
                        void **bases, size_t *pads, uint64_t *offs_out) {
    size_t lens[3] = { gs, us, ds };
    const uint8_t *srcs[3] = { mgw, muw, mdw };
    uint64_t offs[3];
    if (!m->expert_io || !m->ecache) return 0;
    for (int i = 0; i < 3; i++)
        if (q4_slice_off(m, srcs[i], lens[i], &offs[i]) != 0) return 0;
    expert_slot slots[3];
    if (expert_cache_reserve(m->ecache, il, e, offs, lens, 3, slots) != 0)
        return 0;
    for (int i = 0; i < 3; i++) {
        if (afio_submit_dst(m->expert_io, offs[i], lens[i], slots[i].base) < 0) {
            static int zc_dbg;
            if (zc_dbg++ < 5)
                fprintf(stderr, "[zc-dbg] submit_dst fail il=%d e=%d i=%d "
                        "off=%llu len=%zu errno=%d (%s)\n",
                        il, e, i, (unsigned long long)offs[i], lens[i],
                        afio_errno(m->expert_io),
                        afio_strerror(m->expert_io));
            q4_expert_drain(m);
            expert_cache_abort(m->ecache, il, e);
            return 0;
        }
    }
    for (int i = 0; i < 3; i++) {
        bases[i] = slots[i].base;
        pads[i] = slots[i].pad;
        if (offs_out) offs_out[i] = offs[i];
    }
    return 1;
}

/* Wait the 3 in-flight dst reads, commit the entry, expose the slice
 * pointers. 1 on success; on failure the caller must use the legacy path
 * (the entry was aborted and afio drained here). */
static int q4_zc_wait(qwen4_model *m, int il, int e, size_t gs, size_t us,
                      size_t ds, void *const *bases, const size_t *pads,
                      const uint64_t *offs, const uint8_t **pgw,
                      const uint8_t **puw, const uint8_t **pdw) {
    size_t lens[3] = { gs, us, ds };
    int slot;
    void *buf;
    size_t got;
    uint64_t t0 = telemetry_timer_begin();
    uint64_t bytes0 = afio_bytes_read(m->expert_io);
    for (int i = 0; i < 3; i++) {
        int rc = afio_wait(m->expert_io, &slot, &buf, &got);
        if (rc != 0 || got < lens[i]) {
            static int zcw_dbg;
            if (zcw_dbg++ < 5)
                fprintf(stderr, "[zcw-dbg] wait fail il=%d e=%d i=%d rc=%d "
                        "got=%zu need=%zu off=%llu pad=%zu errno=%d slot=%d "
                        "buf=%p want=%p match=%d\n",
                        il, e, i, rc, got, lens[i],
                        (unsigned long long)(offs ? offs[i] : 0), pads[i],
                        afio_errno(m->expert_io), slot, buf,
                        (void *)((const uint8_t *)bases[i] + pads[i]),
                        buf == (void *)((const uint8_t *)bases[i] + pads[i]));
            /* rc != 0: afio_wait freed the error slot itself; a short read
             * leaves it HELD - release. Then drain + abort the entry. */
            if (rc == 0) afio_release(m->expert_io, slot);
            q4_expert_drain(m);
            expert_cache_abort(m->ecache, il, e);
            return 0;
        }
        afio_release(m->expert_io, slot);
    }
    telemetry_add(TELEM_SSD_BYTES, afio_bytes_read(m->expert_io) - bytes0);
    telemetry_timer_end(TELEM_TIMER_SSD_NS, t0);
    expert_cache_commit(m->ecache, il, e);
    telemetry_inc(TELEM_EXPERT_MISSES);
    telemetry_inc(TELEM_STALLS);
    telemetry_timer_end(TELEM_TIMER_STALL_NS, t0);
    *pgw = (const uint8_t *)bases[0] + pads[0];
    *puw = (const uint8_t *)bases[1] + pads[1];
    *pdw = (const uint8_t *)bases[2] + pads[2];
    return 1;
}

/* ---- persistent hot-expert profile (v1 2026-12-18, v2 2026-12-22) ----
 * An expert-usage profile that keeps learning across runs.
 * File (text, v2):
 *   fold8-hot 2 <n_layer> <n_expert>
 *   # tokens_dec <D> tokens_pre <P> sessions <S> updated <unix> halflife <H>
 *   <layer> <expert> <decode score> <prefill score>
 * Scores are exponentially decayed routed-use counts: each merge multiplies
 * the stored scores by 0.5^(new tokens / H) (FOLD8_HOT_HALFLIFE, default
 * 8192 tokens) and adds the new uses, so a short run barely moves a profile
 * built over many runs, while a change of workload takes over in about H tokens.
 * Decode and MTP verify (T<=3) are counted apart from prefill (T>=4): prefill
 * I/O is hidden by cross-layer prefetch, while decode misses stall.
 * Preload rank = dec + FOLD8_HOT_PRE_W * pre (default 1.0 = plain total,
 * the v1 ranking).
 * The profile is merged every FOLD8_HOT_FLUSH tokens (default 1024, 0 = at
 * exit only) as well as at exit, so killed runs still contribute. Every merge
 * re-reads the file under flock, so concurrent runs add up instead of
 * overwriting each other. v1 files are read as decode scores.
 * FOLD8_HOT_EXPERTS=<path> overrides the default
 * ~/.cache/fold8/hot-<model file name>.txt; FOLD8_HOT_EXPERTS=0 disables
 * saving and preloading. tools/hot_profile.py summarises a profile. */
/* Hot layers: the n_layer main layers plus, with FOLD8_HOT_MTP=1, the MTP
 * draft layer (blk.n_layer) when loaded (2026-12-22: its experts hit the cache only ~54% of the time
 * without it). Files with n_layer layers are still read. */
static inline int q4_hot_nl(const qwen4_model *m) {
    static int on = -1;   /* FOLD8_HOT_MTP=1 (opt-in: 3-pair A/B -4.6%, within noise) */
    if (on < 0) on = q4_env_flag("FOLD8_HOT_MTP", 0);
    return m->c.n_layer + (on && m->mtp_ok ? 1 : 0);
}
static void q4_hot_init(qwen4_model *m, const char *main_path) {
    const char *env = getenv("FOLD8_HOT_EXPERTS");
    if (env && !strcmp(env, "0")) return;
    if (env && *env) snprintf(m->hot_path, sizeof m->hot_path, "%s", env);
    else {
        const char *home = getenv("HOME");
        const char *base = strrchr(main_path, '/');
        base = base ? base + 1 : main_path;
        if (!home) return;
        snprintf(m->hot_path, sizeof m->hot_path, "%s/.cache/fold8/hot-%s.txt", home, base);
    }
    size_t n = (size_t)q4_hot_nl(m) * m->c.n_expert;
    m->hot_use = (uint32_t *)calloc(n, sizeof(uint32_t));
    m->hot_pre = (uint32_t *)calloc(n, sizeof(uint32_t));
    if (!m->hot_pre) { free(m->hot_use); m->hot_use = NULL; }
}

static void q4_hot_save(qwen4_model *m);
/* Count one routed (layer, expert) use; pre selects the prefill table. */
/* FOLD8_EC_TRACE=<file>: int16 (layer, expert, prefill?) per routed use, after
 * a header of n_layer, n_expert and each layer's expert bytes (int32).
 * tools/ec_sim.c replays it against cache policies. */
static void q4_ec_trace(qwen4_model *m, int il, int e, int pre) {
    static FILE *f; static int st;
    if (!st) {
        const char *p = getenv("FOLD8_EC_TRACE");
        st = p && *p && (f = fopen(p, "wb")) ? 1 : -1;
        if (st == 1) {
            int32_t h[2] = { m->c.n_layer, m->c.n_expert };
            fwrite(h, 4, 2, f);
            for (int l = 0; l < m->c.n_layer; l++) {
                q4_layer *L = &m->L[l];
                int32_t b = (int32_t) ((size_t) m->c.n_ff_exp * (q4_row_bytes(L->gate_exps->type, (uint64_t) m->c.n_embd) +
                             q4_row_bytes(L->up_exps->type, (uint64_t) m->c.n_embd)) +
                             (size_t) m->c.n_embd * q4_row_bytes(L->down_exps->type, (uint64_t) m->c.n_ff_exp));
                fwrite(&b, 4, 1, f);
            }
        }
    }
    if (st == 1 && il < m->c.n_layer) { int16_t r[3] = { (int16_t) il, (int16_t) e, (int16_t) pre }; fwrite(r, 2, 3, f); }
}
static inline void q4_hot_count(qwen4_model *m, int il, int e, int pre) {
    q4_ec_trace(m, il, e, pre);
    if (m->hot_use && il >= 0 && il < q4_hot_nl(m) && e >= 0 && e < m->c.n_expert)
        (pre ? m->hot_pre : m->hot_use)[(size_t)il * m->c.n_expert + e]++;
}
/* Called once per routed batch at layer 0, before its uses are counted:
 * adds T tokens and merges the profile every FOLD8_HOT_FLUSH tokens. */
static inline void q4_hot_tokens(qwen4_model *m, int T) {
    static int every = -1;
    if (!m->hot_use) return;
    if (every < 0) every = q4_env_int("FOLD8_HOT_FLUSH", 1024);
    if (every > 0 && m->hot_tok_dec + m->hot_tok_pre >= (uint64_t)every) q4_hot_save(m);
    if (T >= 4 && !q4_in_verify) m->hot_tok_pre += (uint64_t)T; else m->hot_tok_dec += (uint64_t)T;
}

typedef struct { double tok_dec, tok_pre, sessions, updated, halflife; } q4_hot_meta;
/* Reads hot_path into dec[]/pre[] (n_layer*n_expert, pre may be NULL) and
 * meta (may be NULL); returns 0 if usable. */
static int q4_hot_read2(const qwen4_model *m, double *dec, double *pre, q4_hot_meta *meta) {
    FILE *f = fopen(m->hot_path, "r");
    if (!f) return -1;
    int ver = 0, nl = 0, ne = 0;
    if (fscanf(f, "fold8-hot %d %d %d", &ver, &nl, &ne) != 3 || (ver != 1 && ver != 2) ||
        (nl != m->c.n_layer && nl != q4_hot_nl(m)) || ne != m->c.n_expert) { fclose(f); return -1; }
    q4_hot_meta mt = { 0, 0, 0, 0, 0 };
    char ln[256];
    while (fgets(ln, sizeof ln, f)) {
        if (ln[0] == '#') {
            sscanf(ln, "# tokens_dec %lf tokens_pre %lf sessions %lf updated %lf halflife %lf",
                   &mt.tok_dec, &mt.tok_pre, &mt.sessions, &mt.updated, &mt.halflife);
            continue;
        }
        int il, e; double d = 0, p = 0;
        int k = sscanf(ln, "%d %d %lf %lf", &il, &e, &d, &p);
        if (k < 3) continue;
        if (ver == 1 || k < 4) p = 0;
        if (il >= 0 && il < nl && il < q4_hot_nl(m) && e >= 0 && e < ne) {
            dec[(size_t)il * ne + e] = d;
            if (pre) pre[(size_t)il * ne + e] = p;
        }
    }
    fclose(f);
    if (meta) *meta = mt;
    return 0;
}
/* Preload ranking: score[i] = dec + FOLD8_HOT_PRE_W * pre. */
static int q4_hot_read(const qwen4_model *m, double *score) {
    size_t n = (size_t)q4_hot_nl(m) * m->c.n_expert;
    double *pre = (double *)calloc(n, sizeof(double));
    if (!pre) return -1;
    int rc = q4_hot_read2(m, score, pre, NULL);
    const char *ws = getenv("FOLD8_HOT_PRE_W");
    double w = ws ? atof(ws) : 1.0;
    if (rc == 0) for (size_t i = 0; i < n; i++) score[i] += w * pre[i];
    free(pre);
    return rc;
}

static void q4_hot_save(qwen4_model *m) {
    if (!m->hot_use || !m->hot_path[0]) return;
    size_t n = (size_t)q4_hot_nl(m) * m->c.n_expert;
    uint64_t any = 0;
    for (size_t i = 0; i < n; i++) any += m->hot_use[i] + m->hot_pre[i];
    if (!any) { m->hot_tok_dec = m->hot_tok_pre = 0; return; } /* keep the old file */
    double *dec = (double *)calloc(2 * n, sizeof(double));
    if (!dec) return;
    double *pre = dec + n;
    char dir[1024], tmp[1100], lk[1100];
    snprintf(dir, sizeof dir, "%s", m->hot_path);
    for (char *q = dir + 1; *q; q++)      /* mkdir -p of the parent */
        if (*q == '/') { *q = 0; mkdir(dir, 0700); *q = '/'; }
    snprintf(lk, sizeof lk, "%s.lock", m->hot_path);
    int lfd = open(lk, O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (lfd >= 0) flock(lfd, LOCK_EX);
    q4_hot_meta mt = { 0, 0, 0, 0, 0 };
    const char *hs = getenv("FOLD8_HOT_HALFLIFE");
    double hl = hs ? atof(hs) : 8192.0;
    if (hl < 1) hl = 1;
    double add = (double)(m->hot_tok_dec + m->hot_tok_pre);
    if (q4_hot_read2(m, dec, pre, &mt) == 0) {
        /* v1 files carry no token count: decay them like one old session */
        double f = mt.halflife > 0 ? pow(0.5, add / hl) : 0.5;
        for (size_t i = 0; i < 2 * n; i++) dec[i] *= f;
        mt.tok_dec *= f; mt.tok_pre *= f;
    }
    for (size_t i = 0; i < n; i++) { dec[i] += m->hot_use[i]; pre[i] += m->hot_pre[i]; }
    mt.tok_dec += (double)m->hot_tok_dec;
    mt.tok_pre += (double)m->hot_tok_pre;
    if (!m->hot_saved_once) { mt.sessions += 1; m->hot_saved_once = 1; }
    snprintf(tmp, sizeof tmp, "%s.%d.tmp", m->hot_path, (int)getpid());
    FILE *f = fopen(tmp, "w");
    if (f) {
        fprintf(f, "fold8-hot 2 %d %d\n", q4_hot_nl(m), m->c.n_expert);
        fprintf(f, "# tokens_dec %.1f tokens_pre %.1f sessions %.0f updated %ld halflife %.0f\n",
                mt.tok_dec, mt.tok_pre, mt.sessions, (long)time(NULL), hl);
        for (size_t i = 0; i < n; i++)
            if (dec[i] + pre[i] >= 0.05)
                fprintf(f, "%d %d %.2f %.2f\n", (int)(i / m->c.n_expert), (int)(i % m->c.n_expert),
                        dec[i], pre[i]);
        if (fclose(f) == 0 && rename(tmp, m->hot_path) == 0) {
            fprintf(stderr, "hot experts: merged %llu routed uses (%llu dec + %llu pre tokens) into %s\n",
                        (unsigned long long)any, (unsigned long long)m->hot_tok_dec,
                        (unsigned long long)m->hot_tok_pre, m->hot_path);
            memset(m->hot_use, 0, n * sizeof(uint32_t));
            memset(m->hot_pre, 0, n * sizeof(uint32_t));
            m->hot_tok_dec = m->hot_tok_pre = 0;
        } else unlink(tmp);
    }
    if (lfd >= 0) { flock(lfd, LOCK_UN); close(lfd); }
    free(dec);
}

typedef struct { double v; int idx; } q4_hot_ent;
static int q4_t1_has(const struct q4_t1 *t1, int il, int n_expert, int e);
static int q4_hot_cmp(const void *a, const void *b) {
    double x = ((const q4_hot_ent *)a)->v, y = ((const q4_hot_ent *)b)->v;
    return x < y ? 1 : x > y ? -1 : 0;
}

/* Fill the cache with the hottest experts, up to FOLD8_HOT_FILL percent of
 * the budget (default 90, leaving room for this session's own misses).
 * Batches of 32: MADV_WILLNEED all slices (parallel kernel readahead), copy
 * each into the cache, then drop the mapped pages so the weights are not
 * held twice. Runs before any inference, so nothing else touches the cache. */
static void q4_hot_preload(qwen4_model *m) {
    if (!m->ecache || !m->hot_use || !m->ec_entry_bytes) return;
    size_t n = (size_t)q4_hot_nl(m) * m->c.n_expert;
    double *score = (double *)calloc(n, sizeof(double));
    q4_hot_ent *ord = (q4_hot_ent *)malloc(n * sizeof(q4_hot_ent));
    if (!score || !ord || q4_hot_read(m, score) != 0) { free(score); free(ord); return; }
    size_t k = 0;
    for (size_t i = 0; i < n; i++) if (score[i] > 0) ord[k++] = (q4_hot_ent){ score[i], (int)i };
    qsort(ord, k, sizeof *ord, q4_hot_cmp);
    int fill = q4_env_int("FOLD8_HOT_FILL", 90);
    if (fill < 1) fill = 1;
    if (fill > 100) fill = 100;
    size_t cap = (size_t)((double)m->ec_budget_bytes * fill / 100.0);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    size_t done = 0, bytes = 0;
    int full = 0;
    for (size_t b0 = 0; b0 < k && bytes < cap && !full; b0 += 32) {
        size_t b1 = b0 + 32 < k ? b0 + 32 : k;
        const uint8_t *gp[32], *up[32], *dp[32];
        size_t gs[32], us[32], ds[32];
        for (size_t j = b0; j < b1; j++) {
            int il = ord[j].idx / m->c.n_expert, e = ord[j].idx % m->c.n_expert;
            q4_layer *L = &m->L[il];
            size_t g = (size_t)m->c.n_ff_exp * q4_row_bytes(L->gate_exps->type, (uint64_t)m->c.n_embd);
            size_t u = (size_t)m->c.n_ff_exp * q4_row_bytes(L->up_exps->type, (uint64_t)m->c.n_embd);
            size_t d = (size_t)m->c.n_embd * q4_row_bytes(L->down_exps->type, (uint64_t)m->c.n_ff_exp);
            size_t q = j - b0;
            gp[q] = (const uint8_t *)L->gate_exps->data + (size_t)e * g; gs[q] = g;
            up[q] = (const uint8_t *)L->up_exps->data + (size_t)e * u;   us[q] = u;
            dp[q] = (const uint8_t *)L->down_exps->data + (size_t)e * d; ds[q] = d;
            q4_mem_willneed(gp[q], g); q4_mem_willneed(up[q], u); q4_mem_willneed(dp[q], d);
        }
        for (size_t j = b0; j < b1 && bytes < cap; j++) {
            size_t q = j - b0;
            int il = ord[j].idx / m->c.n_expert, e = ord[j].idx % m->c.n_expert;
            if (q4_t1_has(m->t1, il, m->c.n_expert, e)) continue; /* T1 holds it */
            if (expert_cache_insert(m->ecache, il, e, gp[q], gs[q], up[q], us[q], dp[q], ds[q]) != 0) {
                full = 1; break;          /* budget full */
            }
            bytes += gs[q] + us[q] + ds[q];
            done++;
        }
        for (size_t j = b0; j < b1; j++) {
            size_t q = j - b0;
            q4_mem_drop(gp[q], gs[q]); q4_mem_drop(up[q], us[q]); q4_mem_drop(dp[q], ds[q]);
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double sec = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    fprintf(stderr, "hot experts: preloaded %zu of %zu listed (%.0f MiB) in %.2f s from %s\n",
            done, k, (double)bytes / 1048576.0, sec, m->hot_path);
    free(score); free(ord);
}

/* Pre-decoded K-quant scale sidecar (FOLD8_KQ_PRE, 2026-12-21): decode each
 * dense Q4_K/Q5_K superblock's 12-byte packed scales once at load into the
 * 16-byte vector the SMMLA kernel otherwise builds per row pair per block.
 * Bit-identical (same km_unpack16 values); costs ~11% extra RAM over the
 * Q4_K bytes (9% for Q5_K). */
static void kq_dsc_build(qwen4_model *m) {
    static int on = -1;
    if (on < 0) on = q4_env_int("FOLD8_KQ_PRE", 0);
    m->n_kq_dsc = 0;
    if (!on || !m->g.tensors) return;
    size_t total = 0;
    for (uint64_t t = 0; t < m->g.n_tensors && m->n_kq_dsc < 512; t++) {
        gguf_tensor *tt = &m->g.tensors[t];
        if ((tt->type != Q4_T_Q4_K && tt->type != Q4_T_Q5_K) || tt->ndim != 2)
            continue;
        uint64_t n_in = tt->dims[0], n_out = tt->dims[1];
        if (n_in % 256 || !tt->data) continue;
        /* FOLD8_KQ_PRE=2: only narrow tensors (n_in <= 512, the HC up
         * projections), where each row is 1-2 superblocks and the scale
         * decode is the largest share of the row's work */
        if (on == 2 && n_in > 512) continue;
        size_t rb = q4_row_bytes(tt->type, n_in);
        size_t nsb = n_in / 256;
        size_t sbb = tt->type == Q4_T_Q5_K ? 176 : 144;
        size_t bytes = (size_t) n_out * nsb * 16;
        uint8_t *dsc = NULL;
        if (posix_memalign((void **) &dsc, 64, bytes) != 0 || !dsc) continue;
        const uint8_t *base = (const uint8_t *) tt->data;
        for (uint64_t r = 0; r < n_out; r++) {
            const uint8_t *p = base + (size_t) r * rb;
            uint8_t *o = dsc + (size_t) r * nsb * 16;
            for (size_t i = 0; i < nsb; i++)
                q4_kq_dec_scales(p + 4 + i * sbb, o + 16 * i);
        }
        int e = m->n_kq_dsc++;
        m->kq_dsc[e].wbase = base;
        m->kq_dsc[e].wbytes = rb * (size_t) n_out;
        m->kq_dsc[e].rb = rb;
        m->kq_dsc[e].nsb = nsb;
        m->kq_dsc[e].dsc = dsc;
        total += bytes;
    }
    if (m->n_kq_dsc)
        fprintf(stderr, "kq pre-decoded scales: %d dense tensors, %.0f MiB\n",
                m->n_kq_dsc, (double) total / 1048576.0);
}

/* Default expert cache size from the memory available after the dense weights
   were pinned (pinned_mb of them; unpinned ones still need page cache).
   With plenty the cache is 3 GiB: 3072 vs 2048 at ~6.5 GB available gave hit
   rate 80.5 -> 90.6%, +5.3% sustained MTP decode (3 pairs, 2026-12-22). Every
   MB short of that takes 1.5 MB off the cache, so the memory left over grows
   as the phone gets fuller. Until 2026-12-26 it was 1:1 with a 2 GiB floor,
   which left 0.94 GB on a phone that started with 5.0 GB available. */
enum { Q4_EC_MB_MIN = 256, Q4_EC_MB_MAX = 3072 };
static int q4_expert_cache_default_mb(long avail_mb, long pinned_mb) {
    if (avail_mb <= 0) return 2048;   /* unknown */
    long lack = Q4_EC_MB_MAX + 3400 - pinned_mb - avail_mb;
    long mb = lack > 0 ? Q4_EC_MB_MAX - lack * 3 / 2 : Q4_EC_MB_MAX;
    return mb < Q4_EC_MB_MIN ? Q4_EC_MB_MIN : (int)(mb / 256 * 256);
}

/* Explicit expert weight cache (FOLD8_EXPERT_CACHE_MB overrides the default
   size above; 0 disables). Computes the largest expert slice across
   layers, checks it fits the budget, creates the cache and the async
   staging reader, and allocates the staging buffer. Any failure disables
   the cache cleanly; the engine then runs exactly as before. */
static void npu_split_init(void);
static long q4_dense_pinned_mb;   /* FOLD8_DENSE_PIN, set at load */
static void q4_expert_cache_init(qwen4_model *m, const char *main_path) {
    long avail_kb = -1;
    {
        FILE *mf = fopen("/proc/meminfo", "r");
        char ln[128];
        while (mf && fgets(ln, sizeof ln, mf))
            if (sscanf(ln, "MemAvailable: %ld kB", &avail_kb) == 1) break;
        if (mf) fclose(mf);
    }
    const int mb_def = q4_expert_cache_default_mb(avail_kb / 1024, q4_dense_pinned_mb);
    int mb = q4_env_int("FOLD8_EXPERT_CACHE_MB", mb_def);
    if (mb <= 0) return;
    size_t gate_max = 0, up_max = 0, down_max = 0;
    for (int il = 0; il < m->c.n_layer; il++) {
        q4_layer *L = &m->L[il];
        if (!L->gate_exps || !L->up_exps || !L->down_exps) return;
        size_t g = (size_t) m->c.n_ff_exp * q4_row_bytes(L->gate_exps->type, (uint64_t) m->c.n_embd);
        size_t u = (size_t) m->c.n_ff_exp * q4_row_bytes(L->up_exps->type, (uint64_t) m->c.n_embd);
        size_t d = (size_t) m->c.n_embd * q4_row_bytes(L->down_exps->type, (uint64_t) m->c.n_ff_exp);
        if (g > gate_max) gate_max = g;
        if (u > up_max) up_max = u;
        if (d > down_max) down_max = d;
    }
    m->ec_entry_bytes = gate_max + up_max + down_max;
    m->ec_budget_bytes = (size_t) mb * 1024u * 1024u;
    if (!m->ec_entry_bytes) return;
    if (m->ec_entry_bytes > m->ec_budget_bytes) {
        fprintf(stderr, "expert cache: one expert (%.1f MiB) exceeds the %d MiB budget; disabled\n",
                (double) m->ec_entry_bytes / 1048576.0, mb);
        return;
    }
    m->ecache = expert_cache_create(m->ec_budget_bytes);
    if (!m->ecache) {
        fprintf(stderr, "expert cache: %d MiB budget allocation failed; disabled\n", mb);
        return;
    }
    if (q4_env_flag("FOLD8_ROUTE_DET", 1)) {
        int rcap = q4_env_int("FOLD8_ROUTE_CACHE_CAP", 48);
        m->rcache = (route_cache *)calloc(1, sizeof(*m->rcache));
        m->rcache_snap = (route_cache *)calloc(1, sizeof(*m->rcache_snap));
        m->rcache_snap0 = (route_cache *)calloc(1, sizeof(*m->rcache_snap0));
        if (m->rcache && m->rcache_snap && m->rcache_snap0) {
            rc_init(m->rcache, m->c.n_layer, m->c.n_expert, rcap);
            rc_copy(m->rcache_snap, m->rcache);
            rc_copy(m->rcache_snap0, m->rcache);
        } else {
            free(m->rcache); free(m->rcache_snap); free(m->rcache_snap0);
            m->rcache = m->rcache_snap = m->rcache_snap0 = NULL;
        }
    }
    size_t maxslice = gate_max;
    if (up_max > maxslice) maxslice = up_max;
    if (down_max > maxslice) maxslice = down_max;
    size_t stage_bytes = m->ec_entry_bytes;
    if (m->mtp_ok) {
        q4_layer *Lm = &m->L[m->c.n_layer];
        if (Lm->gate_exps && Lm->up_exps && Lm->down_exps) {
            size_t mg = (size_t) m->c.n_ff_exp * q4_row_bytes(Lm->gate_exps->type, (uint64_t) m->c.n_embd);
            size_t mu = (size_t) m->c.n_ff_exp * q4_row_bytes(Lm->up_exps->type, (uint64_t) m->c.n_embd);
            size_t md = (size_t) m->c.n_embd * q4_row_bytes(Lm->down_exps->type, (uint64_t) m->c.n_ff_exp);
            if (mg > maxslice) maxslice = mg;
            if (mu > maxslice) maxslice = mu;
            if (md > maxslice) maxslice = md;
            if (mg + mu + md > stage_bytes) stage_bytes = mg + mu + md;
        }
    }
    m->expert_io = afio_open(main_path, maxslice, 0);
    if (q4_env_flag("FOLD8_XPF", 1)) {
        const char *e = getenv("FOLD8_XPF_THREADS");
        m->xpf = pfq_open(main_path, e && *e ? atoi(e) : 8);   /* QD8: short prompts are I/O-bound */
        fprintf(stderr, "expert prefetch: %s\n", m->xpf ? "cross-layer pre-gating on" : "open failed");
    }
    if (m->expert_io) {
        m->ec_stage = (uint8_t *) malloc(stage_bytes);
        if (!m->ec_stage) { afio_close(m->expert_io); m->expert_io = NULL; }
    }
    fprintf(stderr, "expert cache: %d MiB budget, %.2f MiB/entry, %s\n",
            mb, (double) m->ec_entry_bytes / 1048576.0,
            m->expert_io ? (afio_is_direct(m->expert_io) ? "async_io O_DIRECT staging"
                                                         : "async_io buffered staging")
                         : "no async reader (mapped-slice fallback)");
    if (mb == mb_def && mb < 2048)
        fprintf(stderr, "expert cache: kept small, %ld MB of memory was available; closing other apps gives a larger, faster one\n",
                avail_kb / 1024);
}

/* ---- Tier-1: NPU-visible rpcmem hot-expert tier (FOLD8_EC_T1_MB) ----
 *
 * rpcmem (DMA-heap) is pinned system memory: pages allocated there can be
 * neither swapped out nor page-cache evicted, and the Hexagon CDSP can map
 * them for zero-copy compute. Tier-1 holds the hottest experts of the
 * persistent hot list (q4_hot_read) as byte copies in rpcmem chunks,
 * preloaded at startup before any inference:
 *
 *   serve order: T1 (rpcmem, pinned) -> T2 (RAM expert cache) -> SSD staging
 *   fill:        startup only, FOLD8_EC_T1_MB budget, FOLD8_T1_FILL percent
 *                (default 100 - T1 is a dedicated tier); q4_hot_preload then
 *                skips the T1-resident keys, so no weight is held twice.
 *
 * No runtime eviction or promotion: the learned hot set is fixed for the
 * process lifetime and session misses populate T2/SSD as before. Entries
 * are byte copies of the mapped slices, so every output is identical to
 * Tier-1 off. If rpcmem is unavailable the tier disables itself silently
 * (reason printed once) and the engine runs exactly as before. T1 works
 * with or without the T2 cache; with T1 only, misses compute from the
 * mapping (no async staging exists unless FOLD8_EXPERT_CACHE_MB is set). */
typedef struct {
    int64_t key;                     /* il * n_expert + e + 1; 0 = empty slot */
    const uint8_t *gate, *up, *down;
} q4_t1_ent;

typedef struct q4_t1 {
    int on;
    size_t budget;                   /* charged entry bytes */
    size_t bytes;
    size_t rpc_bytes;                /* allocated chunk bytes (>= charged) */
    q4_t1_ent *ents;
    size_t n_ents, cap_ents;
    int32_t *tab;                    /* open addressing: slot -> ent index + 1 */
    size_t tab_mask;
    void **chunks;                   /* rpcmem chunks, bump suballocator */
    size_t *chunk_sz;
    int n_chunks, chunks_cap;
    size_t bump;
    int bump_chunk;                  /* -1 until the first chunk */
    uint64_t hits, probes;
} q4_t1;

static size_t q4_t1_slot(int64_t key, size_t mask) {
    uint64_t h = (uint64_t) key;
    h *= 2654435761u;
    h ^= h >> 29;
    h *= 2246822519u;
    h ^= h >> 32;
    return (size_t) h & mask;
}

static const q4_t1_ent *q4_t1_find(const q4_t1 *t1, int64_t key) {
    size_t i = q4_t1_slot(key, t1->tab_mask);
    while (t1->tab[i]) {
        const q4_t1_ent *e = &t1->ents[t1->tab[i] - 1];
        if (e->key == key) return e;
        i = (i + 1) & t1->tab_mask;
    }
    return NULL;
}

static int q4_t1_chunk_add(q4_t1 *t1, size_t want) {
    /* Prefer 256 MiB chunks (proven on this device family by the reference
     * engine's rpcmem Tier-1), halving on failure but never below `want`;
     * the final chunk only takes what the budget leaves. */
    size_t cs = 256u << 20;
    size_t room = t1->budget > t1->rpc_bytes ? t1->budget - t1->rpc_bytes : 0;
    if (room && room < cs) cs = room;
    if (cs < want) cs = want;
    while (cs >= (1u << 20)) {
        if ((size_t) t1->n_chunks >= (size_t) t1->chunks_cap) return -1;
        void *p = npu_rpcmem_alloc(cs);
        if (p) {
            t1->chunks[t1->n_chunks] = p;
            t1->chunk_sz[t1->n_chunks] = cs;
            t1->bump_chunk = t1->n_chunks;
            t1->bump = 0;
            t1->n_chunks++;
            t1->rpc_bytes += cs;
            return 0;
        }
        if (cs == want) break;
        cs >>= 1;
        if (cs < want) cs = want;   /* the caller copies `want` bytes into it */
    }
    return -1;
}

static const uint8_t *q4_t1_bump(q4_t1 *t1, size_t bytes) {
    if (t1->bump_chunk >= 0 &&
        t1->bump + bytes <= t1->chunk_sz[t1->bump_chunk]) {
        const uint8_t *p = (const uint8_t *) t1->chunks[t1->bump_chunk] + t1->bump;
        t1->bump += bytes;
        return p;
    }
    if (bytes > (256u << 20)) return NULL;
    if (q4_t1_chunk_add(t1, bytes) != 0) return NULL;
    const uint8_t *p = (const uint8_t *) t1->chunks[t1->bump_chunk];
    t1->bump = bytes;
    return p;
}

/* Reserve a T1 slot for (il, e); the caller copies the weights in.
   0 on success, -1 on duplicate/full-budget/alloc failure. */
static int q4_t1_reserve(q4_t1 *t1, int il, int n_expert, int e,
                         size_t gs, size_t us, size_t ds,
                         const uint8_t **pg, const uint8_t **pu, const uint8_t **pd) {
    int64_t key = (int64_t) il * n_expert + e + 1;
    if (key <= 0 || gs + us + ds == 0) return -1;
    if (q4_t1_find(t1, key)) return -1;
    if (t1->bytes + gs + us + ds > t1->budget) return -1;
    if (t1->n_ents >= t1->cap_ents) return -1;
    size_t tot = ((gs + us + ds) + 63) & ~(size_t) 63;
    const uint8_t *blk = q4_t1_bump(t1, tot);
    if (!blk) return -1;
    q4_t1_ent *ent = &t1->ents[t1->n_ents++];
    ent->key = key;
    ent->gate = blk;
    ent->up = blk + gs;
    ent->down = blk + gs + us;
    size_t i = q4_t1_slot(key, t1->tab_mask);
    while (t1->tab[i]) i = (i + 1) & t1->tab_mask;
    t1->tab[i] = (int32_t) t1->n_ents;
    t1->bytes += gs + us + ds;
    *pg = blk;
    *pu = blk + gs;
    *pd = blk + gs + us;
    return 0;
}

/* Counted probe (serve paths: once per routed expert). */
static const q4_t1_ent *q4_t1_probe(q4_t1 *t1, int il, int n_expert, int e) {
    if (!t1 || !t1->on) return NULL;
    t1->probes++;
    const q4_t1_ent *ent = q4_t1_find(t1, (int64_t) il * n_expert + e + 1);
    if (ent) t1->hits++;
    return ent;
}

/* Non-counting residency check (la/zc submit gates, classification). */
static int q4_t1_has(const q4_t1 *t1, int il, int n_expert, int e) {
    return t1 && t1->on &&
           q4_t1_find(t1, (int64_t) il * n_expert + e + 1) != NULL;
}

static void q4_t1_init(qwen4_model *m) {
    int mb = q4_env_int("FOLD8_EC_T1_MB", 0);
    if (mb <= 0) return;
    if (npu_rpcmem_init() != 0) return;   /* reason already printed */
    q4_t1 *t1 = (q4_t1 *) calloc(1, sizeof *t1);
    if (!t1) return;
    /* 64 KiB granularity is far below any real entry; it only bounds the
       arrays (the byte budget is the real cap). */
    size_t cap = (size_t) mb * 1024u * 1024u / 65536u + 16;
    size_t tab = 16;
    while (tab < cap * 2) tab <<= 1;
    t1->ents = (q4_t1_ent *) calloc(cap, sizeof *t1->ents);
    t1->tab = (int32_t *) calloc(tab, sizeof *t1->tab);
    t1->chunks_cap = mb / 2 + 16;
    t1->chunks = (void **) calloc((size_t) t1->chunks_cap, sizeof *t1->chunks);
    t1->chunk_sz = (size_t *) calloc((size_t) t1->chunks_cap, sizeof *t1->chunk_sz);
    if (!t1->ents || !t1->tab || !t1->chunks || !t1->chunk_sz) {
        fprintf(stderr, "t1: %d MiB budget allocation failed; Tier-1 disabled\n", mb);
        free(t1->ents); free(t1->tab); free(t1->chunks); free(t1->chunk_sz);
        free(t1);
        return;
    }
    t1->on = 1;
    t1->budget = (size_t) mb * 1024u * 1024u;
    t1->tab_mask = tab - 1;
    t1->cap_ents = cap;
    t1->bump_chunk = -1;
    m->t1 = t1;
    fprintf(stderr, "t1: Tier-1 rpcmem hot tier armed: %d MiB budget\n", mb);
}

/* Preload the hottest hot-list experts into T1 in batches of 32 with
 * parallel readahead (the q4_hot_preload pattern), then drop the mapped
 * pages so no weight is held twice. */
static void q4_t1_preload(qwen4_model *m) {
    q4_t1 *t1 = m->t1;
    /* NB: no ec_entry_bytes guard - T1-only mode (no FOLD8_EXPERT_CACHE_MB)
       is legal; per-entry sizes are derived per layer below and the budget
       check in q4_t1_reserve stops the fill. */
    if (!t1 || !t1->on || !m->hot_use) return;
    size_t n = (size_t) q4_hot_nl(m) * m->c.n_expert;
    double *score = (double *) calloc(n, sizeof(double));
    q4_hot_ent *ord = (q4_hot_ent *) malloc(n * sizeof(q4_hot_ent));
    if (!score || !ord || q4_hot_read(m, score) != 0) {
        free(score); free(ord);
        return;
    }
    size_t k = 0;
    for (size_t i = 0; i < n; i++)
        if (score[i] > 0) ord[k++] = (q4_hot_ent){ score[i], (int) i };
    qsort(ord, k, sizeof *ord, q4_hot_cmp);
    int fill = q4_env_int("FOLD8_T1_FILL", 100);
    if (fill < 1) fill = 1;
    if (fill > 100) fill = 100;
    size_t cap = (size_t) ((double) t1->budget * fill / 100.0);
    struct timespec t0, t1t;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    size_t done = 0, bytes = 0;
    int full = 0;
    for (size_t b0 = 0; b0 < k && bytes < cap && !full; b0 += 32) {
        size_t b1 = b0 + 32 < k ? b0 + 32 : k;
        const uint8_t *gp[32], *up[32], *dp[32];
        size_t gs[32], us[32], ds[32];
        for (size_t j = b0; j < b1; j++) {
            int il = ord[j].idx / m->c.n_expert, e = ord[j].idx % m->c.n_expert;
            q4_layer *L = &m->L[il];
            size_t g = (size_t) m->c.n_ff_exp * q4_row_bytes(L->gate_exps->type, (uint64_t) m->c.n_embd);
            size_t u = (size_t) m->c.n_ff_exp * q4_row_bytes(L->up_exps->type, (uint64_t) m->c.n_embd);
            size_t d = (size_t) m->c.n_embd * q4_row_bytes(L->down_exps->type, (uint64_t) m->c.n_ff_exp);
            size_t q = j - b0;
            gp[q] = (const uint8_t *) L->gate_exps->data + (size_t) e * g; gs[q] = g;
            up[q] = (const uint8_t *) L->up_exps->data + (size_t) e * u;   us[q] = u;
            dp[q] = (const uint8_t *) L->down_exps->data + (size_t) e * d; ds[q] = d;
            q4_mem_willneed(gp[q], g); q4_mem_willneed(up[q], u); q4_mem_willneed(dp[q], d);
        }
        for (size_t j = b0; j < b1 && bytes < cap; j++) {
            size_t q = j - b0;
            int il = ord[j].idx / m->c.n_expert, e = ord[j].idx % m->c.n_expert;
            const uint8_t *rg, *ru, *rd;
            if (q4_t1_reserve(t1, il, m->c.n_expert, e, gs[q], us[q], ds[q],
                              &rg, &ru, &rd) != 0) { full = 1; break; }
            memcpy((void *) rg, gp[q], gs[q]);
            memcpy((void *) ru, up[q], us[q]);
            memcpy((void *) rd, dp[q], ds[q]);
            bytes += gs[q] + us[q] + ds[q];
            done++;
        }
        for (size_t j = b0; j < b1; j++) {
            size_t q = j - b0;
            q4_mem_drop(gp[q], gs[q]); q4_mem_drop(up[q], us[q]); q4_mem_drop(dp[q], ds[q]);
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1t);
    double sec = (t1t.tv_sec - t0.tv_sec) + (t1t.tv_nsec - t0.tv_nsec) * 1e-9;
    fprintf(stderr,
            "t1: preloaded %zu of %zu listed experts (%.0f MiB charged, "
            "%d rpcmem chunks, %.0f MiB pinned) in %.2f s\n",
            done, k, (double) bytes / 1048576.0, t1->n_chunks,
            (double) t1->rpc_bytes / 1048576.0, sec);
    free(score); free(ord);
}

static void q4_t1_free(qwen4_model *m) {
    q4_t1 *t1 = m->t1;
    if (!t1) return;
    for (int i = 0; i < t1->n_chunks; i++) npu_rpcmem_free(t1->chunks[i]);
    free(t1->chunks);
    free(t1->chunk_sz);
    free(t1->ents);
    free(t1->tab);
    free(t1);
    m->t1 = NULL;
}

/* Resolve the weight slices for (il, e) for compute. Cache hit: the resident
   copy. Miss: fill the staging buffer through async_io (page-cache-free),
   insert the slices into the cache, and compute from staging; if staging is
   unavailable (no async reader, slice outside the main shard, read error)
   the mapped slices are inserted and computed from instead. With the cache
   off this is a no-op and the caller keeps its mapped pointers.
   Measured history (2026-12-17): a residency-first variant serving
   already-resident slices from the mapping instead of staging was tried at
   two thresholds (>=90% and 100%) and REVERTED - it lost the always-stage
   design's consistent decode wins (+9.4% avg over 6/6 alternating A/B
   pairs) and its ~25% RSS advantage, while prefill stayed slower (partial
   -slice staging cost plus harness thermal ordering). The cache's value is
   decode reuse, not warm prefill; a future refinement is to skip cache
   insertion in the batched prefill path, where each expert group is read
   once per chunk anyway. */
static void q4_expert_serve(qwen4_model *m, int il, int e,
                            const uint8_t *mgw, const uint8_t *muw, const uint8_t *mdw,
                            size_t gate_stride, size_t up_stride, size_t down_stride,
                            const uint8_t **pgw, const uint8_t **puw, const uint8_t **pdw,
                            int do_insert) {
    *pgw = mgw; *puw = muw; *pdw = mdw;
    /* Tier-1 (rpcmem, pinned) shadows the T2 RAM cache and SSD staging. */
    const q4_t1_ent *t1e = q4_t1_probe(m->t1, il, m->c.n_expert, e);
    if (t1e) {
        telemetry_inc(TELEM_EXPERT_HITS);
        *pgw = t1e->gate;
        *puw = t1e->up;
        *pdw = t1e->down;
        return;
    }
    if (!m->ecache) return;
    uint64_t lk0 = telemetry_timer_begin();
    const expert_weights *ew = expert_cache_lookup(m->ecache, il, e);
    telemetry_timer_end(TELEM_TIMER_LOOKUP_NS, lk0);
    if (ew) {
        telemetry_inc(TELEM_EXPERT_HITS);
        *pgw = (const uint8_t *) ew->gate;
        *puw = (const uint8_t *) ew->up;
        *pdw = (const uint8_t *) ew->down;
        return;
    }
    telemetry_inc(TELEM_EXPERT_MISSES);
    uint64_t t0 = telemetry_timer_begin();
    uint64_t bytes0 = m->expert_io ? afio_bytes_read(m->expert_io) : 0;
    int staged = 0;
    if (m->expert_io && m->ec_stage &&
        q4_read_slice(m, mgw, m->ec_stage, gate_stride) == 0 &&
        q4_read_slice(m, muw, m->ec_stage + gate_stride, up_stride) == 0 &&
        q4_read_slice(m, mdw, m->ec_stage + gate_stride + up_stride, down_stride) == 0) {
        *pgw = m->ec_stage;
        *puw = m->ec_stage + gate_stride;
        *pdw = m->ec_stage + gate_stride + up_stride;
        staged = 1;
    }
    if (m->expert_io) {
        telemetry_add(TELEM_SSD_BYTES, afio_bytes_read(m->expert_io) - bytes0);
        telemetry_timer_end(TELEM_TIMER_SSD_NS, t0);
    }
    if (do_insert) {
        uint64_t ins0 = telemetry_timer_begin();
        (void) expert_cache_insert(m->ecache, il, e, *pgw, gate_stride,
                                   *puw, up_stride, *pdw, down_stride);
        telemetry_timer_end(TELEM_TIMER_INSERT_NS, ins0);
    }
    if (staged) {
        telemetry_inc(TELEM_STALLS);
        telemetry_timer_end(TELEM_TIMER_STALL_NS, t0);
    }
}

/* Exit report for the expert cache: always printed when the cache is on (it
   is the A/B measurement data); the full telemetry dump stays behind
   FOLD8_TRACE. */
static void q4_expert_cache_dump(qwen4_model *m) {
    if (m->t1 && m->t1->on) {
        const q4_t1 *t1 = m->t1;
        double rate = t1->probes ? 100.0 * (double) t1->hits / (double) t1->probes : 0.0;
        fprintf(stderr,
                "expert T1 (rpcmem): budget=%.1f MiB held=%.1f MiB pinned=%.1f MiB "
                "entries=%zu chunks=%d hit_rate=%.2f%% hits=%llu probes=%llu\n",
                (double) t1->budget / 1048576.0, (double) t1->bytes / 1048576.0,
                (double) t1->rpc_bytes / 1048576.0, t1->n_ents, t1->n_chunks, rate,
                (unsigned long long) t1->hits, (unsigned long long) t1->probes);
    }
    if (!m->ecache) return;
    expert_cache_stats st;
    expert_cache_stats_get(m->ecache, &st);
    telemetry_add(TELEM_EXPERT_EVICTIONS, st.evictions);
    uint64_t total = st.hits + st.misses;
    double rate = total ? 100.0 * (double) st.hits / (double) total : 0.0;
    fprintf(stderr,
            "expert cache: budget=%.1f MiB held=%.1f MiB peak=%.1f MiB entries=%zu hit_rate=%.2f%%\n",
            (double) st.budget / 1048576.0, (double) st.bytes / 1048576.0,
            (double) st.peak_bytes / 1048576.0, st.entries, rate);
    fprintf(stderr,
            "expert cache: hits=%llu misses=%llu evictions=%llu insertions=%llu "
            "replacements=%llu rejects=%llu resident_served=%llu\n",
            (unsigned long long) st.hits, (unsigned long long) st.misses,
            (unsigned long long) st.evictions, (unsigned long long) st.insertions,
            (unsigned long long) st.replacements, (unsigned long long) st.rejects,
            (unsigned long long) telemetry_get(TELEM_EXPERT_RESIDENT));
    if (m->expert_io)
        fprintf(stderr,
                "expert async_io: %s reads=%llu bytes=%.1f MiB errors=%llu fallbacks=%llu\n",
                afio_is_direct(m->expert_io) ? "O_DIRECT" : "buffered",
                (unsigned long long) afio_reads(m->expert_io),
                (double) afio_bytes_read(m->expert_io) / 1048576.0,
                (unsigned long long) afio_errors(m->expert_io),
                (unsigned long long) afio_fallbacks(m->expert_io));
    if (q4_env_trace_all()) {
        char buf[2048];
        int n = telemetry_dump(buf, sizeof(buf));
        if (n > 0) fputs(buf, stderr);
    }
}

/* NEON exp: n = rint(x log2e), Cody-Waite r = x - n ln2, degree-6
 * polynomial, scale by 2^n. Max rel err 2.3e-7 over [-87, 88]
 * (scratch vexp_test 2026-12-19); sigmoid 3.0e-7. */
static inline float32x4_t vexpf4(float32x4_t x) {
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.3f)), vdupq_n_f32(88.7f));
    float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504088896341f));
    float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693359375f));
    r = vfmsq_f32(r, n, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t p = vdupq_n_f32(1.0f / 720.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(e));
}
static inline float32x4_t vsigmoid4(float32x4_t x) {
    return vdivq_f32(vdupq_n_f32(1.0f), vaddq_f32(vdupq_n_f32(1.0f), vexpf4(vnegq_f32(x))));
}
static int vsig_on(void) {
    static _Atomic int v = -1;
    int cur = atomic_load_explicit(&v, memory_order_relaxed);
    if (cur < 0) {
        cur = q4_env_flag("FOLD8_VSIGMOID", 1);
        atomic_store_explicit(&v, cur, memory_order_relaxed);
    }
    return cur;
}
/* HC gate mix, shared by the decode and batched paths (same numerics):
 * out[i] = (1/hc) * sum_s xn[s][i] * sigmoid(hg[s][i]) */
static void hc_gate_mix(const float *xn, const float *hg, float *out, int n, int hc);

static inline float sigmoid_f(float x) {
    if (x >= 0.0f) {
        float z = expf(-x);
        return 1.0f / (1.0f + z);
    }
    float z = expf(x);
    return z / (1.0f + z);
}

static inline float silu_f(float x) {
    return x * sigmoid_f(x);
}

static inline void swiglu_vec(float *dst, const float *g, const float *u, int n) {
    int i = 0;
    if (vsig_on())
        for (; i + 4 <= n; i += 4) {
            float32x4_t gv = vld1q_f32(g + i);
            vst1q_f32(dst + i, vmulq_f32(vmulq_f32(gv, vsigmoid4(gv)), vld1q_f32(u + i)));
        }
    for (; i < n; i++) dst[i] = silu_f(g[i]) * u[i];
}

static inline float softplus_f(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

static void rmsnorm_f(const float *x, const float *w, float *y, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    if (w) {
        for (int i = 0; i < n; i++) y[i] = x[i] * inv * w[i];
    } else {
        for (int i = 0; i < n; i++) y[i] = x[i] * inv;
    }
}

static void grouped_rmsnorm(const float *x, const float *w, float *y,
                            int n_embd, int hc, float eps) {
    if (hc == 4) {
        /* the reference loop compiles to fmul + in-order fadd (unfused):
         * keep the product rounded separately here too */
#pragma clang fp contract(off)
        /* the four groups' sum-of-squares chains interleaved: each chain
         * keeps its exact scalar order (bit-identical), 4x the FMA ILP
         * (12.7 -> 3.1 us per 4x2048 call, 2026-12-22) */
        const float *x0 = x, *x1 = x + n_embd, *x2 = x + 2 * (size_t)n_embd, *x3 = x + 3 * (size_t)n_embd;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int i = 0; i < n_embd; i++) {
            s0 += x0[i] * x0[i]; s1 += x1[i] * x1[i];
            s2 += x2[i] * x2[i]; s3 += x3[i] * x3[i];
        }
        float ssv[4] = { s0, s1, s2, s3 };
        for (int s = 0; s < 4; s++) {
            const float *xs = x + (size_t)s * n_embd;
            float *ys = y + (size_t)s * n_embd;
            float inv = 1.0f / sqrtf(ssv[s] / (float)n_embd + eps);
            for (int i = 0; i < n_embd; i++)
                ys[i] = xs[i] * inv * w[(size_t)s * n_embd + i];
        }
        return;
    }
    for (int s = 0; s < hc; s++) {
        const float *xs = x + (size_t)s * n_embd;
        float *ys = y + (size_t)s * n_embd;
        float ss = 0.0f;
        for (int i = 0; i < n_embd; i++) ss += xs[i] * xs[i];
        float inv = 1.0f / sqrtf(ss / (float)n_embd + eps);
        for (int i = 0; i < n_embd; i++)
            ys[i] = xs[i] * inv * w[(size_t)s * n_embd + i];
    }
}

static inline float dot_f32(const float *a, const float *b, int n) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int i = 0;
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

typedef struct {
    uint32_t type;
    const uint8_t *w;
    uint64_t n_in, n_out;
    const float *x;
    float *y;
    const uint16_t *xb;            /* BF16 activations (P1 fast path) or NULL */
    const int8_t *xq;              /* int8 activations (P5/5d) or NULL */
    const int8_t *xlo;             /* 5d-int16: lo plane (kq8==2 only) */
    const float *xsx;              /* per-32-block activation scales */
    const float *xbs;              /* per-32-block exact f32 sums */
    int kq8;                       /* 5d: Q4_K/Q5_K rows via q4_dot_row_kq8 */
    const uint16_t *xblo;          /* BF16 hi/lo split: lo plane or NULL */
    const uint8_t *dsc;            /* FOLD8_KQ_PRE pre-decoded scales or NULL */
    size_t dsc_nsb;               /* 16-byte scale vectors per row */
    int ntok;                      /* F32 multi-token: extra tokens in xt/yt (0..2) */
    const float *xt[2];
    float *yt[2];
} mv_job;

/* F32 rows 4 at a time (and up to 3 tokens per weight pass) through
 * q4_dot_f32_4r_mt: bit-identical to the per-row dot, 4x the FMA ILP.
 * FOLD8_F32_MR=0 restores the one-row loop. */
static int f32mr_on(void) {
    static int v = -1;
    if (v < 0) v = q4_env_flag("FOLD8_F32_MR", 1);
    return v;
}

/* IQ1_M experts through the int16 hi/lo SMMLA kernel (2026-12-20; was the
 * dequant + f32 dot fallback, 13% of decode cycles). FOLD8_IQ1M_HL=0 off. */
static int iq1m_hl_on(void) {
    static int v = -1;
    if (v < 0) v = q4_env_flag("FOLD8_IQ1M_HL", 1);
    return v;
}

static int kq8_i8x2_on(void);
static int iq1_int8_mode(void);
static int exp_i8_on(void) {
    static int v = -1;
    if (v < 0) v = q4_env_flag("FOLD8_EXP_I8", 0); /* opt-in: g==1 i8 SDOT slower than hl SMMLA; HC_FUSED stays default ON */
    return v && kq8_i8x2_on() && iq1_int8_mode() == 3;
}

static int iq_4row_on(void) {
    static int v = -1;
    if (v < 0) v = q4_env_flag("FOLD8_IQ_4ROW", 1);
    return v;
}
typedef void (*hl4_fn)(const uint8_t *, const uint8_t *, const uint8_t *, const uint8_t *,
                       const int8_t *, const float *, const float *, uint64_t, float *);
static hl4_fn hl4_for(uint32_t t) {
    return t == Q4_T_IQ2_XS ? q4_dot_4row_iq2_xs_hl : NULL;
}
static int q4_is_extra_hl(uint32_t t) {
    return t == Q4_T_Q6_K || t == Q4_T_IQ2_S || t == Q4_T_IQ3_XXS ||
           t == Q4_T_IQ3_S || t == Q4_T_IQ4_XS;
}
static int q4_is_exp_i8(uint32_t t) {
    return t == Q4_T_IQ1_S || t == Q4_T_IQ1_M ||
           t == Q4_T_IQ2_XXS || t == Q4_T_IQ2_XS;
}
static int q4_is_npu_moe(uint32_t t) {
    return t == Q4_T_IQ1_S || t == Q4_T_IQ1_M || t == Q4_T_IQ2_XXS ||
           t == Q4_T_IQ2_XS || t == Q4_T_IQ2_S || t == Q4_T_IQ3_XXS ||
           t == Q4_T_IQ3_S;
}

static void mv_range(mv_job *j, uint64_t r0, uint64_t r1) {
    size_t rb = q4_row_bytes(j->type, j->n_in);
    const uint8_t *p = j->w + (size_t)r0 * rb;
    if (j->type == Q4_T_Q8_0 && j->xq) {
        if (j->kq8 == 7) {
            q8_0_dot_range_i8x2(j->w, (uint64_t)rb, (int)(j->n_in / QK8_0),
                                (int)r0, (int)r1, j->xq, j->xsx, 0, 1,
                                j->y, (int)j->n_out);
            return;
        }
        /* batched dense dispatch: Q8_0 hi/lo SMMLA rows share the xhl/dy
         * quantized by mv_prep / the dense batch helper */
        q8_0_dot_range_hl(j->w, (uint64_t)rb, (int)(j->n_in / QK8_0),
                          (int)r0, (int)r1, j->xq, j->xsx, j->y);
        return;
    }
    if (j->xq && j->kq8 == 8 && (j->type == Q4_T_IQ1_S || j->type == Q4_T_IQ1_M ||
        j->type == Q4_T_IQ2_XXS || j->type == Q4_T_IQ2_XS)) {
        void (*k2)(const uint8_t *, const uint8_t *, const int8_t *,
                   const float *, const float *, uint64_t, float *) =
            j->type == Q4_T_IQ1_S ? q4_dot_2row_iq1_s_i8 :
            j->type == Q4_T_IQ1_M ? q4_dot_2row_iq1_m_i8 :
            j->type == Q4_T_IQ2_XXS ? q4_dot_2row_iq2_xxs_i8 : q4_dot_2row_iq2_xs_i8;
        uint64_t r = r0;
        for (; r + 1 < r1; r += 2, p += 2 * rb)
            k2(p, p + rb, j->xq, j->xsx, j->xbs, j->n_in, &j->y[r]);
        if (r < r1) {
            float o[2];
            k2(p, p, j->xq, j->xsx, j->xbs, j->n_in, o);
            j->y[r] = o[0];
        }
        return;
    }
    if (j->xq && j->kq8 == 9) {
        q4_hl_mt_fn kmt = q4_hl_mt_for(j->type);
        if (kmt) {
            const int8_t *xs[1] = { j->xq };
            const float *dys[1] = { j->xsx }, *bss[1] = { j->xbs };
            uint64_t r = r0;
            for (; r + 1 < r1; r += 2, p += 2 * rb) {
                if (r + 3 < r1) {
                    __builtin_prefetch(p + 2 * rb, 0, 0);
                    __builtin_prefetch(p + 3 * rb, 0, 0);
                }
                kmt(p, p + rb, xs, dys, bss, j->n_in, 1, &j->y[r]);
            }
            if (r < r1) {
                float o[2];
                kmt(p, p, xs, dys, bss, j->n_in, 1, o);
                j->y[r] = o[0];
            }
            return;
        }
    }
    if (j->xq && j->kq8 == 4 && (j->type == Q4_T_IQ1_S || j->type == Q4_T_IQ1_M ||
        j->type == Q4_T_IQ2_XXS || j->type == Q4_T_IQ2_XS)) {
        void (*k2)(const uint8_t *, const uint8_t *, const int8_t *,
                   const float *, const float *, uint64_t, float *) =
            j->type == Q4_T_IQ1_S ? q4_dot_2row_iq1_s_hl :
            j->type == Q4_T_IQ1_M ? q4_dot_2row_iq1_m_hl :
            j->type == Q4_T_IQ2_XXS ? q4_dot_2row_iq2_xxs_hl : q4_dot_2row_iq2_xs_hl;
        hl4_fn k4 = iq_4row_on() ? hl4_for(j->type) : NULL;
        uint64_t r = r0;
        if (k4) {
            for (; r + 3 < r1; r += 4, p += 4 * rb) {
                if (r + 7 < r1) {
                    __builtin_prefetch(p + 4 * rb, 0, 0);
                    __builtin_prefetch(p + 5 * rb, 0, 0);
                    __builtin_prefetch(p + 6 * rb, 0, 0);
                    __builtin_prefetch(p + 7 * rb, 0, 0);
                }
                k4(p, p + rb, p + 2 * rb, p + 3 * rb, j->xq, j->xsx, j->xbs, j->n_in, &j->y[r]);
            }
        }
        for (; r + 1 < r1; r += 2, p += 2 * rb) {
            if (!k4 && r + 3 < r1) {
                __builtin_prefetch(p + 2 * rb, 0, 0);
                __builtin_prefetch(p + 3 * rb, 0, 0);
            }
            k2(p, p + rb, j->xq, j->xsx, j->xbs, j->n_in, &j->y[r]);
        }
        if (r < r1) {
            float o[2];
            k2(p, p, j->xq, j->xsx, j->xbs, j->n_in, o);
            j->y[r] = o[0];
        }
        return;
    }
    if (j->type == Q4_T_IQ1_S && j->xq && j->xlo) {
        for (uint64_t r = r0; r < r1; r++) {
            j->y[r] = q4_dot_row_iq1_s_i16(p, j->xq, j->xlo, j->xsx, j->xbs,
                                          j->n_in);
            p += rb;
        }
        return;
    }
    if (j->kq8 == 6) {
        /* single-token int8 SDOT kernel (bit-identical to kq8_i8x2 with t0==t1) */
        const uint8_t *d0 = j->dsc ? j->dsc + (size_t) r0 * j->dsc_nsb * 16 : NULL;
        uint64_t r = r0;
        for (; r + 1 < r1; r += 2, p += 2 * rb) {
            q4_dot_2row_kq8_i8_t1(j->type, p, p + rb, d0, d0 ? d0 + j->dsc_nsb * 16 : NULL,
                                  j->xq, j->xsx, j->xbs, j->n_in, &j->y[r]);
            if (d0) d0 += 2 * j->dsc_nsb * 16;
        }
        if (r < r1) {
            float o[2];
            q4_dot_2row_kq8_i8_t1(j->type, p, p, d0, d0, j->xq, j->xsx, j->xbs, j->n_in, o);
            j->y[r] = o[0];
        }
        return;
    }
    if (j->kq8 == 3) {
        /* SMMLA pairs; a lone row runs paired with itself (same lanes,
         * bit-identical to its paired result) */
        uint64_t r = r0;
        const uint8_t *d0 = j->dsc ? j->dsc + (size_t) r0 * j->dsc_nsb * 16 : NULL;
        const uint8_t *d1 = d0 ? d0 + j->dsc_nsb * 16 : NULL;
        for (; r + 1 < r1; r += 2, p += 2 * rb) {
            if (d0) {
                q4_dot_2row_kq8_hl_pre(j->type, p, p + rb, d0, d1, j->xq, j->xsx,
                                       j->xbs, j->n_in, &j->y[r]);
                d0 += 2 * j->dsc_nsb * 16; d1 += 2 * j->dsc_nsb * 16;
            } else {
                q4_dot_2row_kq8_hl(j->type, p, p + rb, j->xq, j->xsx, j->xbs,
                                   j->n_in, &j->y[r]);
            }
        }
        if (r < r1) {
            float o[2];
            if (d0) q4_dot_2row_kq8_hl_pre(j->type, p, p, d0, d0, j->xq, j->xsx,
                                           j->xbs, j->n_in, o);
            else q4_dot_2row_kq8_hl(j->type, p, p, j->xq, j->xsx, j->xbs, j->n_in, o);
            j->y[r] = o[0];
        }
        return;
    }
    if (j->kq8 == 2) {
        for (uint64_t r = r0; r < r1; r++) {
            j->y[r] = q4_dot_row_kq8_i16(j->type, p, j->xq, j->xlo,
                                         j->xsx, j->xbs, j->n_in);
            p += rb;
        }
        return;
    }
    if (j->kq8 == 1) {
        for (uint64_t r = r0; r < r1; r++) {
            j->y[r] = q4_dot_row_kq8(j->type, p, j->xq, j->xsx, j->xbs, j->n_in);
            p += rb;
        }
        return;
    }
    if (j->xq) {
        for (uint64_t r = r0; r < r1; r++) {
            j->y[r] = q4_dot_row_iq1_s_int8(p, j->xq, j->xsx, j->xbs, j->n_in);
            p += rb;
        }
        return;
    }
    if (j->xb) {
        for (uint64_t r = r0; r < r1; r++) {
            j->y[r] = j->xblo ? q4_dot_row_bf16(p, j->xb, j->n_in) +
                                q4_dot_row_bf16(p, j->xblo, j->n_in)
                              : q4_dot_row_bf16(p, j->xb, j->n_in);
            p += rb;
        }
        return;
    }
    if (j->type == Q4_T_F32 && (j->ntok || f32mr_on())) {
        const float *xs[3] = { j->x, j->xt[0], j->xt[1] };
        float *ys[3] = { j->y, j->yt[0], j->yt[1] };
        int nt = 1 + j->ntok;
        uint64_t r = r0;
        if (f32mr_on())
            for (; r + 4 <= r1; r += 4, p += 4 * rb) {
                float o[12];
                q4_dot_f32_4r_mt((const float *)p, j->n_in, xs, nt, j->n_in, o);
                for (int t = 0; t < nt; t++)
                    for (int k = 0; k < 4; k++) ys[t][r + k] = o[t * 4 + k];
            }
        for (; r < r1; r++, p += rb)
            for (int t = 0; t < nt; t++) ys[t][r] = q4_dot_row(j->type, p, xs[t], j->n_in);
        return;
    }
    for (uint64_t r = r0; r < r1; r++) {
        j->y[r] = q4_dot_row(j->type, p, j->x, j->n_in);
        p += rb;
    }
}

/* Dynamic row chunks (2026-12-19): this SoC's cores 6-7 run the SMMLA
 * kernels ~2.6x faster than cores 0-5, so equal static splits idle the fast
 * cores. Workers pull even-sized chunks from an atomic counter; every row's
 * result is independent of its range (kernels are pairing-independent), so
 * output is bit-identical to the static split. FOLD8_DYN_ROWS=0 restores
 * the static split. */
static int io_fanout_on(void) {
    static int v = -1;
    if (v < 0) v = q4_env_flag("FOLD8_IO_FANOUT", 1);
    return v;
}
static int dyn_rows_on(void) {
    static int v = -1;
    if (v < 0) v = q4_env_flag("FOLD8_DYN_ROWS", 1);
    return v;
}
static uint64_t dyn_chunk(uint64_t n, int nt) {
    static int maxr = -1;
    if (maxr < 0) {
        const char *s = getenv("FOLD8_DYN_CHUNK_MAX");
        maxr = s && *s ? atoi(s) : 1024;   /* cap tails on huge n (head) */
    }
    uint64_t c = n / ((uint64_t)nt * 8);
    if (c < 16) c = 16;
    if (maxr > 0 && c > (uint64_t)maxr) c = (uint64_t)maxr;
    return (c + 1) & ~(uint64_t)1;
}
typedef struct { mv_job *j; _Atomic uint64_t next; uint64_t n, chunk; } mv_dyn;
static void mv_dyn_worker(void *arg, int tid, int nt, int n) {
    mv_dyn *d = (mv_dyn *)arg; (void)tid; (void)nt; (void)n;
    for (;;) {
        uint64_t r0 = atomic_fetch_add_explicit(&d->next, d->chunk, memory_order_relaxed);
        if (r0 >= d->n) break;
        uint64_t r1 = r0 + d->chunk < d->n ? r0 + d->chunk : d->n;
        mv_range(d->j, r0, r1);
    }
}
static void mv_worker(void *arg, int tid, int nt, int n) {
    mv_range((mv_job *)arg, (uint64_t)n * (uint64_t)tid / (uint64_t)nt,
             (uint64_t)n * (uint64_t)(tid + 1) / (uint64_t)nt);
}
static void pool_run_mv(pool_t *pool, mv_job *j, int n) {
    if (!dyn_rows_on()) { pool_run(pool, mv_worker, j, n); return; }
    mv_dyn d = { j, 0, (uint64_t)n, dyn_chunk((uint64_t)n, pool_size(pool)) };
    pool_run(pool, mv_dyn_worker, &d, n);
}

/* 4b: several independent matvecs in ONE pool dispatch. The global row
 * space is the concatenation of each job's rows (prefix `start`); each
 * thread gets one contiguous global range, so per-job row math is exactly
 * mv_range's - only the number of barriers drops (one per batch instead
 * of one per matvec). */
#define MV_BATCH_MAX 32
typedef struct {
    mv_job jobs[MV_BATCH_MAX];
    int n;
    uint64_t start[MV_BATCH_MAX + 1];
    _Atomic uint64_t dyn_next;     /* dynamic chunks (pool_run_mvb) */
    uint64_t dyn_chunk;            /* 0 = static split */
} mv_batch;

static void mvb_range(mv_batch *b, uint64_t g0, uint64_t g1) {
    int j = 0;
    while (j < b->n && b->start[j + 1] <= g0) j++;
    for (; j < b->n && b->start[j] < g1; j++) {
        uint64_t s = b->start[j], e = b->start[j + 1];
        uint64_t a = g0 > s ? g0 : s;
        uint64_t z = g1 < e ? g1 : e;
        if (a < z) mv_range(&b->jobs[j], a - s, z - s);
    }
}
static void mvb_worker(void *arg, int tid, int nt, int n);
static void pool_run_mvb(pool_t *pool, mv_batch *b, int n) {
    atomic_store_explicit(&b->dyn_next, 0, memory_order_relaxed);
    b->dyn_chunk = dyn_rows_on() ? dyn_chunk((uint64_t)n, pool_size(pool)) : 0;
    pool_run(pool, mvb_worker, b, n);
}
static void mvb_worker(void *arg, int tid, int nt, int n) {
    mv_batch *b = (mv_batch *)arg;
    if (b->dyn_chunk) {
        for (;;) {
            uint64_t g0 = atomic_fetch_add_explicit(&b->dyn_next, b->dyn_chunk, memory_order_relaxed);
            if (g0 >= (uint64_t)n) break;
            uint64_t g1 = g0 + b->dyn_chunk < (uint64_t)n ? g0 + b->dyn_chunk : (uint64_t)n;
            mvb_range(b, g0, g1);
        }
        return;
    }
    mvb_range(b, (uint64_t)n * (uint64_t)tid / (uint64_t)nt,
              (uint64_t)n * (uint64_t)(tid + 1) / (uint64_t)nt);
}

/* FOLD8_IQ1_INT8: IQ1_S expert matvecs dot int8-quantized activations via
 * NEON SDOT (P5, docs/kernel-hw-map.md). Default OFF - re-gate closed
 * negative 2026-12-17: 14.45x in isolation but no model-level moe gain
 * (+2% noise, pooled dots are ~6% of an I/O-bound phase) and greedy text
 * diverges at n=16 (argmax flips from activation-quantization noise).
 * Kept as an opt-in experiment. Decode sequential path only; batched
 * prefill keeps dequant+f32. */
static int iq1_int8_mode(void) {
    static int v = -1;
    if (v < 0) {
        const char *s = getenv("FOLD8_IQ1_INT8");
        /* default 3 since 2026-12-19 (SMMLA hl experts: TF KL 0.0047 vs
         * 0.0074 without, i.e. no measurable fidelity cost) */
        v = (!s || !*s) ? 3 : strcmp(s, "0") == 0 ? 0
          : (atoi(s) >= 3 ? 3 : atoi(s) >= 2 ? 2 : 1);
        /* 1 = int8 SDOT, 2 = int16 hi/lo SDOT, 3 = int16 hi/lo SMMLA pairs */
    }
    return v;
}
static int iq1_int8_on(void) { return iq1_int8_mode() != 0; }

/* BF16 matvecs (PLE key/value projections) dot raw BF16 weights against
 * BF16-converted activations via NEON bfdot instead of the scalar
 * convert-each-weight loop. DEFAULT ON since 2026-12-17, measured:
 * kernel 8.97-9.03x (tools/bench_fastpaths.c: ple_key 10.03 -> 1.12 ms,
 * ple_value 2.51 -> 0.28 ms per pass), logits cosine 0.99999999 with
 * top-10 10/10 vs the scalar path, greedy text byte-identical; unit
 * relative error 1.4e-5 (tools/test_bf16_dot.c). Activations round to
 * BF16 (~0.4% per element, averages out over the dot). Disable with
 * FOLD8_BF16_DOT=0. */
static int bf16_dot_on(void) {
    static int v = -1;
    /* 1 = bf16 activations (default), 2 = bf16 hi+lo split (two bfdots,
     * ~16-bit activation mantissa), 0 = f32 */
    if (v < 0) { const char *s = getenv("FOLD8_BF16_DOT");
                 v = !s ? 1 : !strcmp(s, "0") ? 0 : !strcmp(s, "2") ? 2 : 1; }
    return v;
}

static uint64_t pool_min_macs(void); /* defined below, near the NPU flags */
static int q8_sdot_on(void);   /* defined below, near the pool gates */
static int kq8_sdot_on(void);
static int kq8_nohead_on(void);
static int kq8_i16_mode(void);
/* FOLD8_KQ8_I8_MAXT (default 4): batches larger than this keep the hi/lo
 * multi-token / SME kernels - with int8 everywhere an 862-token prefill
 * was 11% slower (70-76 vs 80-85 tok/s, cooled pairs, 2026-12-23). */
static int kq8_i8_maxt(void) { static int v = -1; if (v < 0) v = q4_env_int("FOLD8_KQ8_I8_MAXT", 4); return q4_in_verify && v == 4 ? 5 : v; }
/* FOLD8_KQ8_I8_SCOPE=ffn,attn,head (2026-12-23): sites that use per-32 int8
 * activations while the rest stay int16 hi/lo. Default none. */
static int kq8_i8x2_on(void) {
    static int v = -1;
    /* FOLD8_KQ8_I8 (default 1 since 2026-12-23; =0 restores int16): every Q4_K/Q5_K site on per-32 int8
     * activations through the two-token SMMLA kernel (T=1 runs the token
     * paired with itself, bit-identical per token to the batched pairs) */
    if (v < 0) v = q4_env_flag("FOLD8_KQ8_I8", 1);
    return v;
}
static int kq8_i8_scope(void) {
    static int v = -1;
    if (v < 0) {
        const char *p = getenv("FOLD8_KQ8_I8_SCOPE");
        v = 0;
        while (p && *p) {
            if (!strncmp(p, "ffn", 3)) { v |= 1; p += 3; }
            else if (!strncmp(p, "attn", 4)) { v |= 2; p += 4; }
            else if (!strncmp(p, "head", 4)) { v |= 4; p += 4; }
            else p++;
        }
    }
    return v;
}

/* Pre-decoded K-quant scale sidecar lookup: returns the 16-byte scale vector
 * array for the dense tensor containing w, or NULL. */
static const uint8_t *kq_dsc_find(qwen4_model *m, const void *w, size_t *nsb_out) {
    if (!m->n_kq_dsc) return NULL;
    const uint8_t *wb = (const uint8_t *) w;
    for (int e = 0; e < m->n_kq_dsc; e++)
        if (wb >= m->kq_dsc[e].wbase && wb < m->kq_dsc[e].wbase + m->kq_dsc[e].wbytes) {
            *nsb_out = m->kq_dsc[e].nsb;
            return m->kq_dsc[e].dsc;
        }
    return NULL;
}

static void mv_prep(qwen4_model *m, mv_job *j, uint32_t type, const void *w,
                    uint64_t n_in, uint64_t n_out, const float *x, float *y,
                    int qhl_done) {
    *j = (mv_job){ type, (const uint8_t *)w, n_in, n_out, x, y,
                   NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, 0, 0, { NULL, NULL }, { NULL, NULL } };
    if (type == Q4_T_BF16 && bf16_dot_on() && n_in <= m->x_bf16_cap) {
        /* one transient conversion pass per call; rows then dot natively */
        if (bf16_dot_on() == 2) {
            q4_f32_to_bf16x2(x, m->x_bf16, m->x_bf16_lo, n_in);
            j->xblo = m->x_bf16_lo;
        } else {
            q4_f32_to_bf16(x, m->x_bf16, n_in);
        }
        j->xb = m->x_bf16;
    } else if ((type == Q4_T_IQ2_XXS || type == Q4_T_IQ2_XS ||
                (type == Q4_T_IQ1_M && iq1m_hl_on())) &&
               iq1_int8_mode() == 3 && n_in <= m->x_i8_cap && (n_in % 256) == 0) {
        /* expert family: int8 SDOT (FOLD8_EXP_I8=1) or int16 hi/lo SMMLA */
        if (exp_i8_on() && !m->i8_block) {
            if (!(qhl_done & 2))
                q4_quant_row_q8k(x, m->x_i8, m->x_sx8, m->x_bsum8, n_in);
            j->xq = m->x_i8; j->kq8 = 8;
            j->xsx = m->x_sx8; j->xbs = m->x_bsum8;
            return;
        }
        if (!(qhl_done & 1))
            q4_quant_row_q8k_hl(x, m->x_hl, m->x_sx, m->x_bsum, n_in);
        j->xq = m->x_hl; j->kq8 = 4;
        j->xsx = m->x_sx; j->xbs = m->x_bsum;
    } else if (type == Q4_T_IQ1_S && iq1_int8_on() && n_in <= m->x_i8_cap &&
               (n_in % 32) == 0) {
        /* one transient quantization pass per call (P5 / 4c-i16) */
        if (iq1_int8_mode() == 3) {
            if (exp_i8_on() && !m->i8_block && (n_in % 256) == 0) {
                if (!(qhl_done & 2))
                    q4_quant_row_q8k(x, m->x_i8, m->x_sx8, m->x_bsum8, n_in);
                j->xq = m->x_i8; j->kq8 = 8;
                j->xsx = m->x_sx8; j->xbs = m->x_bsum8;
                return;
            }
            if (!(qhl_done & 1))
                q4_quant_row_q8k_hl(x, m->x_hl, m->x_sx, m->x_bsum, n_in);
            j->xq = m->x_hl; j->kq8 = 4;
            j->xsx = m->x_sx; j->xbs = m->x_bsum;
            return;
        } else if (iq1_int8_mode() >= 2) {
            q4_quant_row_q8k_i16(x, m->x_i8, m->x_i8_lo, m->x_sx, m->x_bsum, n_in);
            j->xq = m->x_i8; j->xlo = m->x_i8_lo;
        } else {
            q4_quant_row_i8(x, m->x_i8, m->x_sx, n_in);
            j->xq = m->x_i8;
        }
        q4_block_sums_f32(x, m->x_bsum, n_in);
        j->xsx = m->x_sx; j->xbs = m->x_bsum;
    } else if ((type == Q4_T_Q4_K || type == Q4_T_Q5_K) && kq8_sdot_on() &&
               (m->mv_scope & m->kq8_en_mask) &&
               !(kq8_nohead_on() && n_out == (uint64_t)m->c.n_vocab) &&
               n_in <= m->x_i8_cap && (n_in % 256) == 0) {
        /* 5d: one transient quantization pass per call; rows then SDOT.
         * kq8: 1 = per-32 int8 amax/127, 2 = hi/lo split (int16-equivalent
         * precision, two vdotq chains, FOLD8_KQ8_MODE=int16). */
        j->xq = m->x_i8;
        if (kq8_i16_mode() == 1 && kq8_i8x2_on() && !m->i8_block) {
            if (!(qhl_done & 2))
                q4_quant_row_q8k(x, m->x_i8, m->x_sx8, m->x_bsum8, n_in);
            j->xq = m->x_i8; j->kq8 = 6; j->xsx = m->x_sx8; j->xbs = m->x_bsum8;
            j->dsc = kq_dsc_find(m, w, &j->dsc_nsb);
            return;
        } else if (kq8_i16_mode() == 1 && (m->mv_scope & kq8_i8_scope()) && !m->i8_block) {
            /* FOLD8_KQ8_I8_SCOPE: per-32 int8 activations at these sites */
            q4_quant_row_q8k(x, m->x_i8, m->x_sx8, m->x_bsum8, n_in);
            j->kq8 = 1; j->xsx = m->x_sx8; j->xbs = m->x_bsum8;
            return;
        } else if (kq8_i16_mode() == 1) {
            if (!(qhl_done & 1))
                q4_quant_row_q8k_hl(x, m->x_hl, m->x_sx, m->x_bsum, n_in);
            j->xq = m->x_hl; j->kq8 = 3;
        } else if (kq8_i16_mode() == 2) {
            q4_quant_row_q8k_i16(x, m->x_i8, m->x_i8_lo, m->x_sx, m->x_bsum, n_in);
            j->xlo = m->x_i8_lo; j->kq8 = 2;
        } else {
            q4_quant_row_q8k(x, m->x_i8, m->x_sx8, m->x_bsum8, n_in);
            j->kq8 = 1; j->xsx = m->x_sx8; j->xbs = m->x_bsum8;
            return;
        }
        j->xsx = m->x_sx; j->xbs = m->x_bsum;
    } else if (q4_is_extra_hl(type) && iq1_int8_mode() == 3 &&
               !(kq8_nohead_on() && n_out == (uint64_t)m->c.n_vocab) &&
               n_in <= m->x_i8_cap && (n_in % 256) == 0) {
        if (!(qhl_done & 1))
            q4_quant_row_q8k_hl(x, m->x_hl, m->x_sx, m->x_bsum, n_in);
        j->xq = m->x_hl; j->kq8 = 9;
        j->xsx = m->x_sx; j->xbs = m->x_bsum;
    }
    /* pre-decoded K-quant scale sidecar (FOLD8_KQ_PRE): find this tensor */
    if (type == Q4_T_Q4_K || type == Q4_T_Q5_K)
        j->dsc = kq_dsc_find(m, w, &j->dsc_nsb);
}

/* FOLD8_NPU_SPLIT=f (2026-12-22): batched (T=2..4, MTP verify) dense Q4_K
 * matmuls give the last fraction f of their rows to the persistent NPU
 * mailbox worker (src/npu_mb.c, tools/htp/f8npu_skel.c) while the CPU pool
 * computes the rest. The NPU moves weights at ~1.7x less skin heat per GB
 * than the CPU (60 s sustained probe: 30 GB/s for +2.1 C vs 63 GB/s for
 * +7.0 C). Rows are repacked into the NPU arena on first use (budget
 * FOLD8_NPU_MB, default 512). NPU numerics: hi/lo activations per 256
 * (x = dy*(64*xh + xl)), rel rms 3-4e-4 vs the CPU kernel, so outputs
 * are not bit-identical to the CPU-only run. Off by default. */
static double npu_split_frac(void) {
    static double v = -1;
    if (v < 0) { const char *s = getenv("FOLD8_NPU_SPLIT"); v = s && *s ? atof(s) : 0; if (v < 0 || v > 0.95) v = 0; }
    return v;
}
#define NPU_MAP 1024
static struct { const void *w; npu_q4k *h; long calls; uint64_t n_in, n_out; } npu_map[NPU_MAP];
static int npu_full;
static double npu_t_wait, npu_t_cpu; static long npu_jobs, npu_fail;
static void npu_split_report(void) {
    if (npu_jobs || npu_fail)
        fprintf(stderr, "npu split: %ld jobs, %ld fallbacks, arena %.0f MB, cpu part %.3f s, extra wait for npu %.3f s\n",
                npu_jobs, npu_fail, npu_mb_used() / 1048576.0, npu_t_cpu, npu_t_wait);
    if (getenv("FOLD8_NPU_STATS")) {
        long tot[8] = {0}; int nt[8] = {0}; uint64_t sh[8][2] = {{0}}; int ns = 0;
        for (int i = 0; i < NPU_MAP; i++) if (npu_map[i].w) {
            int k = 0; while (k < ns && (sh[k][0] != npu_map[i].n_in || sh[k][1] != npu_map[i].n_out)) k++;
            if (k == ns && ns < 8) { sh[ns][0] = npu_map[i].n_in; sh[ns][1] = npu_map[i].n_out; ns++; }
            if (k < 8) { tot[k] += npu_map[i].calls; nt[k]++; }
        }
        for (int k = 0; k < ns; k++) fprintf(stderr, "  npu shape %llux%llu: %d tensors, %ld calls\n",
            (unsigned long long) sh[k][0], (unsigned long long) sh[k][1], nt[k], tot[k]);
    }
}
static void npu_split_init(void) {
    if (npu_split_frac() <= 0 || npu_mb_ready()) return;
    size_t mb = (size_t) q4_env_int("FOLD8_NPU_MB", 512);
    if (npu_mb_init(mb << 20)) {
        fprintf(stderr, "npu split: worker failed to start, staying on the CPU\n");
        npu_full = 1;
        return;
    }
    fprintf(stderr, "npu split: persistent NPU worker up, frac %.2f, arena %zu MB\n", npu_split_frac(), mb);
    atexit(npu_split_report);
}
static npu_q4k *npu_split_get(const void *w, uint64_t n_in, uint64_t n_out) {
    size_t i = ((uintptr_t) w >> 6) % NPU_MAP;
    for (int k = 0; k < NPU_MAP; k++, i = (i + 1) % NPU_MAP) {
        if (npu_map[i].w == w) { npu_map[i].calls++; return npu_map[i].h; }
        if (!npu_map[i].w) break;
    }
    if (npu_full || npu_map[i].w != NULL) return NULL;   /* off, or table full */
    uint64_t split = (uint64_t) ((double) n_out * (1.0 - npu_split_frac())) & ~(uint64_t) 31;
    npu_q4k *h = split < n_out ? npu_q4k_register(w, n_in, split, n_out) : NULL;
    if (!h) npu_full = 1;
    npu_map[i].w = w; npu_map[i].h = h; npu_map[i].calls = 1; npu_map[i].n_in = n_in; npu_map[i].n_out = n_out;
    return h;
}

static int q8_i8x2_on(void);
static void matvec_cpu(qwen4_model *m, uint32_t type, const void *w,
                       uint64_t n_in, uint64_t n_out, const float *x, float *y);
/* FOLD8_NPU_T1=1 also splits single-token Q4_K matvecs (plain decode and the
 * teacher-forced fidelity harness; combine with FOLD8_DENSE_BATCH=0 so the
 * stacked dense dispatch does not bypass this). The CPU runs the row prefix
 * [0, r0) - a row prefix of a weight is itself a valid matrix. */
static void matvec(qwen4_model *m, uint32_t type, const void *w,
                   uint64_t n_in, uint64_t n_out, const float *x, float *y) {
    static int t1 = -1;
    if (t1 < 0) { const char *e = getenv("FOLD8_NPU_T1"); t1 = e && atoi(e) > 0; }
    if (t1 && type == Q4_T_Q4_K && n_out >= 1024 && npu_mb_ready()) {
        npu_q4k *h = npu_split_get(w, n_in, n_out);
        if (h && npu_q4k_submit(h, x, NULL, 1, y, n_out) == 0) {
            uint64_t r0 = npu_q4k_r0(h);
            matvec_cpu(m, type, w, n_in, r0, x, y);
            if (npu_q4k_wait() != 0) {
                npu_fail++;
                matvec_cpu(m, type, (const uint8_t *) w + r0 * q4_row_bytes(type, n_in), n_in, n_out - r0, x, y + r0);
            } else npu_jobs++;
            return;
        }
    }
    matvec_cpu(m, type, w, n_in, n_out, x, y);
}
static int q8_i8x2_on(void);
static void matvec_cpu(qwen4_model *m, uint32_t type, const void *w,
                       uint64_t n_in, uint64_t n_out, const float *x, float *y) {
    mv_job j;
    mv_prep(m, &j, type, w, n_in, n_out, x, y, 0);
    uint64_t p0 = 0;
    int timed = m->exp_trace && type < 32;
    if (timed) p0 = q4_now_ns();
    if (type == Q4_T_Q8_0 && q8_sdot_on() && (n_in % QK8_0) == 0) {
        /* 5c: SDOT Q8_0. FOLD8_Q8_SDOT=1 (default): int8 activations via
         * q8_0_gemm; =2: int16 hi/lo SMMLA matvec (q8_0_matvec_hl) */
        if (q8_sdot_on() == 2) {
            if (q8_i8x2_on() && !m->i8_block)
                q8_0_matmul_i8x2(w, (int)n_out, (int)n_in, x, NULL, 1, y, m->pool);
            else
                q8_0_matvec_hl(w, (int)n_out, (int)n_in, x, y, m->pool);
        }
        else
            q8_0_gemm(w, (int)n_out, (int)n_in, x, 1, y, m->pool);
    } else if (m->pool && pool_size(m->pool) > 1 && n_out >= 32 &&
        (uint64_t)n_in * n_out >= 65536 &&
        (uint64_t)n_in * n_out >= pool_min_macs()) {
        if (m->exp_trace && (q4_is_exp_i8(type) || q4_is_extra_hl(type)))
            m->dbg_pool_expert++; /* step 1d: expert-type pool dispatches */
        pool_run_mv(m->pool, &j, (int)n_out);
    } else {
        mv_worker(&j, 0, 1, (int)n_out);
    }
    if (timed) {
        uint64_t dt = q4_now_ns() - p0;
        m->t_mv_ns[type] += dt;
        m->t_mv_elems[type] += n_in * n_out;
        /* per-call-site wall: multiplicative hash on the weight pointer
         * (plain (w>>4)&4095 collided hard: gate/up tensors sit exactly
         * 51 MB apart, so their expert pointers landed in the same buckets
         * and ~96% of expert calls were dropped at 8 probes). Regularly
         * spaced pointers alias even after the multiply, so finish with a
         * splitmix-style finalizer; 64 probes cover the residual clusters
         * (expert slice pointers dominate the ~0.5-0.7 load factor). */
        uint64_t h64 = ((uintptr_t)w >> 4) * 2654435761u;
        h64 ^= h64 >> 29;
        h64 *= 0xBF58476D1CE4E5B9ull;
        h64 ^= h64 >> 32;
        uintptr_t h = h64 & 4095u;
        for (int probe = 0; probe < 64; probe++) {
            struct mv_site *s = &m->mv_sites[(h + (uintptr_t)probe) & 4095u];
            if (!s->w) {
                s->w = w; s->type = type; s->n_in = n_in; s->n_out = n_out;
                s->ns = dt; s->elems = n_in * n_out; s->calls = 1;
                break;
            }
            if (s->w == w) {
                s->ns += dt; s->elems += n_in * n_out; s->calls++;
                break;
            }
        }
    }
}

/* Routed-expert matvec with three backends:
   - GPU expert cache (opt-in, FOLD8_GPU_EXPERTS=1): IQ1_S/IQ1_M expert slices
     go through the persistent Adreno expert cache. Measured 2026-12-16: the
     cache works (57% hits, 0 evictions on a short run) but one OpenCL dispatch
     per expert matvec costs ~2-4 ms, which halved decode speed (0.45 -> 0.22
     tok/s) versus CPU experts. It only pays once expert work is batched
     (multiple experts/tokens per dispatch, EXPDEC-style), so it is opt-in.
   - NPU (when --npu): IQ1_S rows via FastRPC method 4 of libfold8_skel.so.
   - CPU: everything else (IQ2_XXS/IQ2_XS experts, all glue work), plus any
     rows the NPU declined and the GPU could not serve.
   npu_matvec_iq1_s returns how many leading rows it computed; the rest always
   runs on the CPU, so an NPU failure is invisible apart from being slower. */
static int gpu_experts_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *s = getenv("FOLD8_GPU_EXPERTS");
        on = (s && *s && strcmp(s, "0") != 0) ? 1 : 0;
    }
    return on;
}

/* FOLD8_Q8_SDOT (5c): Q8_0 matvecs through qmat's SDOT GEMM (T=1 -> vdotq
 * path; smmla is M>=2 only). FOLD8_KQ8_SDOT (5d): Q4_K/Q5_K matvecs via
 * int8 SDOT on per-32-block quantized activations (ggml superblock
 * scale/min math). Both NOT bit-identical (activation int8 quantization,
 * ~0.4%/element) - gated behind the logits-cosine >= 0.9999 fidelity gate
 * before any default flip.
 * 5c PASSED the gate (cos 0.99998, top-10 10/10, n=16 text identical;
 * hc_inject 5.6x) -> default ON 2026-12-17. 5d FAILED cosine (0.99912:
 * int8 activation noise is coherent across the 248K head logits) despite
 * top-10/text passing -> stays OFF; the 2.3-2.5x decode win needs
 * FOLD8_KQ8_SDOT=1 with that caveat on record. */
static int q8_sdot_on(void) {
    static int v = -1;
    if (v < 0) { const char *s = getenv("FOLD8_Q8_SDOT");
                 /* default 2 (int16 hi/lo SMMLA, 2026-12-19 TF+speed gate);
                  * 1 = int8 q8_0_gemm, 0 = f32 */
                 v = !s ? 2 : !strcmp(s, "0") ? 0 : !strcmp(s, "1") ? 1 : 2; }
    return v;
}
static int kq8_sdot_on(void) {
    static int v = -1;
    /* default ON since 2026-12-19 with the int16 SMMLA kernel (TF KL 0.0074
     * all-int vs 0.0213 for the old default; decode +31-34% in 3/3 pairs) */
    if (v < 0) { const char *s = getenv("FOLD8_KQ8_SDOT"); v = !s || !*s || strcmp(s, "0"); }
    return v;
}
/* Step-2 scope ablation: keep the vocab head (n_out == n_vocab) on the f32
 * path while 5d serves every other Q4_K/Q5_K site. The head's int8
 * activation noise is coherent across 248K logits, so excluding it is the
 * cheapest fidelity lever short of int16 activations. */
static int kq8_nohead_on(void) {
    static int v = -1;
    if (v < 0) { const char *s = getenv("FOLD8_KQ8_NOHEAD"); v = s && *s && strcmp(s, "0"); }
    return v;
}
/* FOLD8_KQ8_MODE=int16: hi/lo split activations (exact reconstruction,
 * 1/128 the per-32 int8 quantization error), two vdotq chains per group
 * over the same weight lanes - one weight read, no second DRAM pass. */
static int kq8_i16_mode(void) {
    static int v = -1;
    if (v < 0) {
        /* int16 = SMMLA two-row kernel (2026-12-19); int16old = the
         * original two-vdotq single-row kernel, kept for A/B */
        const char *s = getenv("FOLD8_KQ8_MODE");
        v = !s ? 1 : !strcmp(s, "int8") ? 0 : !strcmp(s, "int16old") ? 2 : 1;
    }
    return v;
}

/* FOLD8_POOL_MIN_MACS: matvecs below this element count run inline instead
 * of through the pool. Measured 2026-12-17 (t1-vs-t4 site scaling): router
 * (0.5M), expert gate/up/down (1M) and ssm_beta (0.13M) scale at 0.69-1.02x
 * on 4 threads - the barrier costs more than the parallelism saves - while
 * head (508M), hc_inject (2.1M, 2.4-2.6x) and ple_key (16.7M, 2.6x) scale.
 * Default 0 keeps the legacy gate; 2097152 is the measured candidate. */
static uint64_t pool_min_macs(void) {
    static uint64_t v;
    static int set;
    if (!set) {
        const char *s = getenv("FOLD8_POOL_MIN_MACS");
        v = (s && *s) ? strtoull(s, NULL, 10) : 0;
        set = 1;
    }
    return v;
}

/* NPU experiment flags (both default off, so --npu behavior is unchanged
   until they are set). Measured 2026-12-17 (tools/htp/npu_bench.c): batched
   method 7 is ~150x faster per row than the per-row method 4 (2.1-2.8 vs
   340-450 us/row at 2048x512) but still ~1.6-2x slower than the CPU at
   expert shapes; the fused method 8 replaces three dispatches plus the
   host-side silu loop with one invoke (~4.2 ms vs ~2.1 ms CPU at 512^2).
   FOLD8_NPU_BATCHED=1: matvec_expert tries method 7 first for IQ1_S.
   FOLD8_NPU_FUSED=1: moe_ffn computes IQ1_S experts through method 8, and
   per-row method 4 is suppressed for IQ1_S so a fused miss cannot storm
   through the slow per-row path. NOTE for the real model: its experts mix
   types (gate/up IQ1_S x24 / IQ1_M x8 / IQ2_XXS x8 / Q4_K x1; down is
   IQ2_XXS/IQ2_XS/Q4_K everywhere, never IQ1_S), so method 8's all-IQ1_S
   requirement matches no expert and fused mode is a no-op on this model
   unless the skeleton gains IQ2 down support. */
static int npu_batched_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *s = getenv("FOLD8_NPU_BATCHED");
        on = (s && *s && strcmp(s, "0") != 0) ? 1 : 0;
    }
    return on;
}

static int npu_fused_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *s = getenv("FOLD8_NPU_FUSED");
        on = (s && *s && strcmp(s, "0") != 0) ? 1 : 0;
    }
    return on;
}

static void matvec_expert(qwen4_model *m, uint32_t type, const void *w,
                          uint64_t n_in, uint64_t n_out, const float *x, float *y) {
    uint64_t done = 0;
    int gpu_on = (m->gpu != NULL) && gpu_experts_on();
    if (type == Q4_T_IQ1_M && gpu_on &&
        gpu_expert_matvec(w, type, n_in, n_out, x, y) == 0)
        return;
    if (type == Q4_T_IQ1_S) {
        if (npu_batched_on() && npu_available()) {
            /* Batched method 7: one invoke for every row. All-or-nothing; on
               failure (invoke error or budget spent) the per-row path would
               not do better, so fall through to the GPU/CPU paths below. */
            if (npu_matvec_iq1_s_batch(w, n_in, n_out, x, y) == n_out)
                return;
        } else if (!npu_fused_on() && (!gpu_on || npu_available())) {
            /* Per-row method 4 is the default --npu path, but fused mode
               replaces it for IQ1_S: without this guard a fused miss/failure
               falls into the 0.33 ms/row per-row path (measured 2026-12-17:
               ~66 s/forward storm at 24 IQ1_S layers x 8 experts x 1024 rows).
               In fused mode an expert that method 8 cannot serve goes
               straight to the CPU. */
            done = npu_matvec_iq1_s(w, n_in, n_out, x, y);
            if (done == n_out) return;
        }
        /* NPU took nothing (unavailable, budget spent, or the batch failed):
           with the GPU on the resident expert cache computes the whole slice
           instead. */
        if (done == 0 && gpu_on &&
            gpu_expert_matvec(w, type, n_in, n_out, x, y) == 0)
            return;
    }
    if (done < n_out) {
        size_t rb = q4_row_bytes(type, n_in);
        matvec(m, type, (const uint8_t *)w + (size_t)done * rb,
               n_in, n_out - done, x, y + done);
    }
}

/* 4b-1: gate and up are independent experts' matvecs over the same x -
 * run them as ONE pool dispatch (mv_batch) instead of two barriers.
 * Any non-CPU path (NPU/GPU/5c-GEMM) keeps the original per-job calls so
 * behavior is unchanged where an accelerator could take the job. */
static void matvec_expert2(qwen4_model *m,
                           uint32_t tg, const void *wg, uint32_t tu,
                           const void *wu, uint64_t n_in, uint64_t n_out,
                           const float *x, float *yg, float *yu) {
    int gpu_on = (m->gpu != NULL) && gpu_experts_on();
    int special =
        (npu_available() && (npu_batched_on() || !npu_fused_on()) &&
         (tg == Q4_T_IQ1_S || tu == Q4_T_IQ1_S)) ||
        (gpu_on && (tg == Q4_T_IQ1_M || tu == Q4_T_IQ1_M)) ||
        ((tg == Q4_T_Q8_0 || tu == Q4_T_Q8_0) && q8_sdot_on());
    if (special) {
        matvec_expert(m, tg, wg, n_in, n_out, x, yg);
        matvec_expert(m, tu, wu, n_in, n_out, x, yu);
        return;
    }
    mv_batch b;
    b.n = 2;
    mv_prep(m, &b.jobs[0], tg, wg, n_in, n_out, x, yg, 0);
    mv_prep(m, &b.jobs[1], tu, wu, n_in, n_out, x, yu,
            b.jobs[0].xq == m->x_hl);
    b.start[0] = 0;
    b.start[1] = n_out;
    b.start[2] = 2 * n_out;
    if (m->pool && pool_size(m->pool) > 1 && n_out >= 32 &&
        n_in * n_out >= 65536 && n_in * n_out >= pool_min_macs()) {
        if (m->exp_trace && (q4_is_exp_i8(tg) || q4_is_extra_hl(tg)))
            m->dbg_pool_expert++; /* one dispatch for both jobs */
        pool_run_mvb(m->pool, &b, (int)(2 * n_out));
    } else {
        mv_range(&b.jobs[0], 0, n_out);
        mv_range(&b.jobs[1], 0, n_out);
    }
}

/* Speed heuristic: a GPU dispatch costs a host->device write, a launch and a
   device->host read (roughly 0.1-0.3 ms), so a matvec with very few MACs is
   faster on the CPU. Default threshold is 262144 MACs; override with
   FOLD8_GPU_MIN_MACS. The first skipped matvec is logged so the choice is
   never silent. */
static uint64_t gpu_min_macs;
static int gpu_min_macs_set, gpu_heur_logged, gpu_heur_skips;

static int gpu_prefer_cpu(uint64_t n_in, uint64_t n_out) {
    if (!gpu_min_macs_set) {
        const char *s = getenv("FOLD8_GPU_MIN_MACS");
        gpu_min_macs = (s && *s) ? strtoull(s, NULL, 10) : 262144u;
        gpu_min_macs_set = 1;
    }
    return n_in && n_out && n_in * n_out < gpu_min_macs;
}

static void gpu_note_unsupported(qwen4_model *m, const gguf_tensor *t) {
    if (!t || gpu_tensor_supported(t->type)) return;
    for (int i = 0; i < m->gpu_unsup_n; i++) {
        if (m->gpu_unsup_type[i] == t->type) { m->gpu_unsup_count[i]++; return; }
    }
    if (m->gpu_unsup_n < 16) {
        int i = m->gpu_unsup_n++;
        m->gpu_unsup_type[i] = t->type;
        m->gpu_unsup_count[i] = 1;
        m->gpu_unsup_example[i] = t->name;
    }
}

/* Try the persistent GPU copy first; any failure falls back to the CPU path
   for that tensor. In strict mode a dispatch failure is fatal instead. */
static void matvec_gpu(qwen4_model *m, gpu_tensor *gt, uint32_t type, const void *w,
                       uint64_t n_in, uint64_t n_out, const float *x, float *y) {
    if (gt && gpu_prefer_cpu(n_in, n_out)) {
        gpu_heur_skips++;
        if (gpu_heur_logged++ == 0)
            fprintf(stderr, "qwen4: GPU skip: %s %llux%llu matvec is below %llu MACs, CPU is faster\n",
                    q4_type_name(type), (unsigned long long) n_in,
                    (unsigned long long) n_out, (unsigned long long) gpu_min_macs);
        matvec(m, type, w, n_in, n_out, x, y);
        return;
    }
    if (gt && gpu_tensor_matvec(gt, x, y) == 0) return;
    if (gt && gpu_strict()) {
        fprintf(stderr, "gpu-strict: %s %llux%llu matvec dispatch failed; refusing CPU fallback\n",
                q4_type_name(type), (unsigned long long) n_in, (unsigned long long) n_out);
        exit(1);
    }
    matvec(m, type, w, n_in, n_out, x, y);
}

/* Several independent dense projections over the SAME input vector in one
 * pool dispatch (FOLD8_DENSE_BATCH=1, default). The global row space is
 * concatenated like mv_batch, so each row runs exactly the same kernel as
 * its standalone matvec and output is bit-identical; only one barrier is
 * paid instead of one per projection. Falls back to the per-tensor path
 * (GPU tensors, tracing instrumentation, Q8_0 non-hl modes, single thread). */
typedef struct {
    gpu_tensor *gt;
    uint32_t type;
    const void *w;
    uint64_t n_in, n_out;
    const float *x;
    float *y;
} dense_mv;

static int dense_batch_on(void) {
    static int v = -1;
    if (v < 0) v = q4_env_flag("FOLD8_DENSE_BATCH", 1);
    return v;
}

/* Fold the shared expert's gate/up and down matvecs into the hit-expert
 * mvb batches (same activation quantization, bit-identical) to remove two
 * pool dispatches per layer. FOLD8_SH_BATCH=0 restores the separate path. */
static int sh_batch_on(void) {
    static int v = -1;
    if (v < 0) v = q4_env_flag("FOLD8_SH_BATCH", 1);
    return v;
}

static void matvec_gpu_batch(qwen4_model *m, int nj, const dense_mv *j) {
    int ok = nj >= 2 && nj <= MV_BATCH_MAX && dense_batch_on() &&
             m->pool && pool_size(m->pool) > 1 && !m->exp_trace;
    if (ok) {
        for (int i = 0; i < nj; i++) {
            if (j[i].gt) { ok = 0; break; }
            if (i && (j[i].x != j[0].x || j[i].n_in != j[0].n_in)) {
                /* mv_prep shares per-call quant scratch: only identical x
                 * and k can share one batch */
                ok = 0; break;
            }
            if (j[i].type == Q4_T_Q8_0) {
                if (q8_sdot_on() != 2 || j[i].n_in > m->x_i8_cap ||
                    (j[i].n_in % QK8_0) != 0) { ok = 0; break; }
            }
        }
    }
    if (!ok) {
        for (int i = 0; i < nj; i++)
            matvec_gpu(m, j[i].gt, j[i].type, j[i].w, j[i].n_in, j[i].n_out,
                       j[i].x, j[i].y);
        return;
    }
    mv_batch b;
    b.n = nj;
    b.start[0] = 0;
    int qhl = 0;
    for (int i = 0; i < nj; i++) {
        mv_prep(m, &b.jobs[i], j[i].type, j[i].w, j[i].n_in, j[i].n_out,
                j[i].x, j[i].y, qhl);
        /* every job in this batch shares x and n_in, so the first quantization
         * of each format serves all matching jobs (bit-identical values) */
        if (b.jobs[i].xq == m->x_hl) qhl |= 1;
        if (b.jobs[i].xq == m->x_i8 && b.jobs[i].kq8 == 6) qhl |= 2;
        if (j[i].type == Q4_T_Q8_0) {
            if (q8_i8x2_on() && !m->i8_block) {
                if (!(qhl & 4)) {
                    q4_quant_2tok_i8(j[i].x, j[i].x, m->x_i8p, m->x_sx8,
                                     m->x_bsum8, 0, j[i].n_in);
                    qhl |= 4;
                }
                b.jobs[i].xq = m->x_i8p;
                b.jobs[i].xsx = m->x_sx8;
                b.jobs[i].xbs = m->x_bsum8;
                b.jobs[i].kq8 = 7;
            } else {
                if (!(qhl & 1)) {
                    q4_quant_row_q8k_hl(j[i].x, m->x_hl, m->x_sx, m->x_bsum,
                                        j[i].n_in);
                    qhl |= 1;
                }
                b.jobs[i].xq = m->x_hl;
                b.jobs[i].xsx = m->x_sx;
                b.jobs[i].xbs = m->x_bsum;
                b.jobs[i].kq8 = 5;
            }
        }
        b.start[i + 1] = b.start[i] + j[i].n_out;
    }
    pool_run_mvb(m->pool, &b, (int)b.start[b.n]);
}

/* Upload a tensor once. Unsupported types are recorded (and are fatal in
   strict mode). */
static gpu_tensor *gpu_offload(qwen4_model *m, gguf_tensor *t) {
    if (!t) return NULL;
    if (!gpu_tensor_supported(t->type)) {
        gpu_note_unsupported(m, t);
        if (t->type == Q4_T_Q8_0) m->gpu_skip_q8++;
        else if (t->type == Q4_T_F32) m->gpu_skip_f32++;
        else m->gpu_skip_other++;
        return NULL;
    }
    if (t->ndim != 2) { m->gpu_skip_other++; return NULL; }
    gpu_tensor *g = gpu_tensor_create(t->data, t->type, t->dims[0], t->dims[1]);
    if (!g) {
        if (m->gpu_fail++ == 0)
            fprintf(stderr, "qwen4: GPU tensor %s (%s) unavailable, using CPU for it\n",
                    t->name, q4_type_name(t->type));
        return NULL;
    }
    m->gpu_n++;
    m->gpu_bytes += (uint64_t) q4_row_bytes(t->type, t->dims[0]) * t->dims[1];
    return g;
}

static gguf_tensor *need_t(gguf_file *g, const char *fmt, int il) {
    char name[160];
    if (il >= 0) snprintf(name, sizeof(name), fmt, il);
    else snprintf(name, sizeof(name), "%s", fmt);
    gguf_tensor *t = gguf_find(g, name);
    if (!t) fprintf(stderr, "qwen4: missing tensor %s\n", name);
    return t;
}

static int kv_i64(const gguf_kv *kv, uint64_t i, int64_t *out) {
    if (!kv || !kv->data || i >= kv->n) return -1;
    const uint8_t *p = (const uint8_t *)kv->data;
    switch (kv->etype) {
    case 0: *out = p[i]; return 0;
    case 1: *out = (int8_t)p[i]; return 0;
    case 2: { uint16_t v; memcpy(&v, p + 2*i, 2); *out = v; return 0; }
    case 3: { int16_t v; memcpy(&v, p + 2*i, 2); *out = v; return 0; }
    case 4: { uint32_t v; memcpy(&v, p + 4*i, 4); *out = v; return 0; }
    case 5: { int32_t v; memcpy(&v, p + 4*i, 4); *out = v; return 0; }
    case 6: { float v; memcpy(&v, p + 4*i, 4); *out = (int64_t)v; return 0; }
    case 7: *out = p[i] != 0; return 0;
    case 10: { uint64_t v; memcpy(&v, p + 8*i, 8); *out = (int64_t)v; return 0; }
    case 11: { int64_t v; memcpy(&v, p + 8*i, 8); *out = v; return 0; }
    default: return -1;
    }
}

static int read_cfg(qwen4_model *m) {
    q4_cfg *c = &m->c;
    const char *arch = gguf_str(&m->g, "general.architecture", "");
    if (strcmp(arch, "qwen4exp") != 0) {
        fprintf(stderr, "qwen4: architecture is '%s', not qwen4exp\n", arch);
        return -1;
    }
    int64_t block_count = (int64_t)gguf_u64(&m->g, "qwen4exp.block_count", 0);
    int64_t nextn = (int64_t)gguf_u64(&m->g, "qwen4exp.nextn_predict_layers", 0);
    c->n_layer = (int)(block_count - nextn);
    c->n_embd = (int)gguf_u64(&m->g, "qwen4exp.embedding_length", 0);
    c->n_head = (int)gguf_u64(&m->g, "qwen4exp.attention.head_count", 0);
    c->n_head_kv = (int)gguf_u64(&m->g, "qwen4exp.attention.head_count_kv", 0);
    c->head_dim = (int)gguf_u64(&m->g, "qwen4exp.attention.key_length", 0);
    int vdim = (int)gguf_u64(&m->g, "qwen4exp.attention.value_length", 0);
    c->n_rot = (int)gguf_u64(&m->g, "qwen4exp.rope.dimension_count", 64);
    c->rope_theta = gguf_f32(&m->g, "qwen4exp.rope.freq_base", 10000000.0f);
    c->rms_eps = gguf_f32(&m->g, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    c->n_expert = (int)gguf_u64(&m->g, "qwen4exp.expert_count", 0);
    c->n_expert_used = (int)gguf_u64(&m->g, "qwen4exp.expert_used_count", 0);
    c->n_ff_exp = (int)gguf_u64(&m->g, "qwen4exp.expert_feed_forward_length", 0);
    c->n_ff_shexp = (int)gguf_u64(&m->g, "qwen4exp.expert_shared_feed_forward_length", 0);
    c->ssm_conv_kernel = (int)gguf_u64(&m->g, "qwen4exp.ssm.conv_kernel", 0);
    c->ssm_state_dim = (int)gguf_u64(&m->g, "qwen4exp.ssm.state_size", 0);
    c->ssm_dt_rank = (int)gguf_u64(&m->g, "qwen4exp.ssm.time_step_rank", 0);
    c->ssm_n_group = (int)gguf_u64(&m->g, "qwen4exp.ssm.group_count", 0);
    c->ssm_inner = (int)gguf_u64(&m->g, "qwen4exp.ssm.inner_size", 0);
    c->hc = (int)gguf_u64(&m->g, "qwen4exp.hyper_connection.count", 0);
    c->hc_lr = (int)gguf_u64(&m->g, "qwen4exp.hyper_connection.low_rank", 0);
    c->hc_dim = c->hc * c->n_embd;
    c->n_vocab = (int)m->tok.n_vocab;

    if (c->n_layer <= 0 || c->n_layer > Q4_MAX_LAYERS ||
        c->n_embd != 2048 || c->head_dim != 256 || vdim != 256 ||
        c->n_head != 16 || c->n_head_kv != 2 || c->hc != 4 ||
        c->hc_lr != 256 || c->n_expert != 256 || c->n_expert_used != 8 ||
        c->n_ff_exp != 512 || c->n_ff_shexp != 512 ||
        c->ssm_conv_kernel != 4 || c->ssm_state_dim != 128 ||
        c->ssm_dt_rank != 32 || c->ssm_n_group != 16 || c->ssm_inner != 4096) {
        fprintf(stderr, "qwen4: unsupported configuration (not Qwen4-35B-A3B)\n");
        return -1;
    }
    c->n_expert_used_model = c->n_expert_used;
    {
        const char *tk = getenv("FOLD8_MOE_TOPK");
        int k = tk ? atoi(tk) : 0;
        if (k >= 1 && k < c->n_expert_used) {
            c->n_expert_used = k;
            fprintf(stderr, "qwen4: routed experts top-%d (model %d)%s%s\n", k,
                    c->n_expert_used_model, moe_eq4_on() ? ", Eq.4 rescale" : "",
                    "");
        }
    }
    if (c->n_rot != 64) {
        fprintf(stderr, "qwen4: unsupported rope dimension_count %d\n", c->n_rot);
        return -1;
    }

    gguf_kv *ple_layers = gguf_find_kv(&m->g, "qwen4exp.ple.layers");
    if (!ple_layers || ple_layers->n != 1) {
        fprintf(stderr, "qwen4: expected exactly one PLE layer\n");
        return -1;
    }
    int64_t pl = 0;
    if (kv_i64(ple_layers, 0, &pl) != 0) return -1;
    c->ple_layer = (int)pl;
    c->ple_ngram = (int)gguf_u64(&m->g, "qwen4exp.ple.ngram_size", 0);
    c->ple_heads_per_ngram = (int)gguf_u64(&m->g, "qwen4exp.ple.heads_per_ngram", 0);
    c->ple_conv_kernel = (int)gguf_u64(&m->g, "qwen4exp.ple.conv_kernel", 0);
    c->ple_eos = (int)gguf_u64(&m->g, "qwen4exp.ple.eos_token_id", 0);
    c->ple_image = (int)gguf_u64(&m->g, "qwen4exp.ple.image_token_id", c->ple_eos);
    c->ple_head_dim = (int)gguf_u64(&m->g, "qwen4exp.embedding_length_per_layer_input", 0);
    c->ple_n_heads = (c->ple_ngram - 1) * c->ple_heads_per_ngram;
    if (c->ple_ngram != 3 || c->ple_heads_per_ngram != 8 ||
        c->ple_conv_kernel != 4 || c->ple_head_dim != 128 ||
        c->ple_n_heads <= 0 || c->ple_n_heads > Q4_MAX_PLE_HEADS) {
        fprintf(stderr, "qwen4: unsupported PLE configuration\n");
        return -1;
    }
    gguf_kv *mult = gguf_find_kv(&m->g, "qwen4exp.ple.layer_multipliers");
    gguf_kv *off = gguf_find_kv(&m->g, "qwen4exp.ple.head_offsets");
    gguf_kv *vs = gguf_find_kv(&m->g, "qwen4exp.ple.head_vocab_sizes");
    if (!mult || !off || !vs || mult->n < (uint64_t)c->ple_ngram ||
        off->n < (uint64_t)c->ple_n_heads || vs->n < (uint64_t)c->ple_n_heads) {
        fprintf(stderr, "qwen4: missing PLE hash metadata\n");
        return -1;
    }
    for (int i = 0; i < c->ple_ngram; i++) {
        int64_t v;
        if (kv_i64(mult, (uint64_t)i, &v) != 0) return -1;
        c->ple_mult[i] = (uint64_t)v;
    }
    for (int i = 0; i < c->ple_n_heads; i++) {
        int64_t v;
        if (kv_i64(off, (uint64_t)i, &v) != 0) return -1;
        c->ple_off[i] = (uint32_t)v;
        if (kv_i64(vs, (uint64_t)i, &v) != 0) return -1;
        c->ple_vocab[i] = (uint32_t)v;
        if (c->ple_vocab[i] == 0) return -1;
    }
    return 0;
}

/* Load one layer's tensors: a base layer (il < n_layer) or the MTP draft
   layer (il == n_layer). is_recr_hint >= 0 forces the recurrent/attention
   branch (the MTP block is full attention and may not be covered by the
   recurrent_layers map); hint < 0 consults the map. The MTP layer takes its
   own KV slot via n_full++. */
static int load_layer(qwen4_model *m, gguf_kv *recr, int il, int is_recr_hint) {
    gguf_file *g = &m->g;
    q4_cfg *c = &m->c;
    q4_layer *L = &m->L[il];
    if (is_recr_hint >= 0) {
        L->is_recr = is_recr_hint;
    } else {
        int64_t r = 0;
        if (kv_i64(recr, (uint64_t)il, &r) != 0) return -1;
        L->is_recr = (int)r;
    }
    L->full_slot = -1;
    L->hc_attn_norm = need_t(g, "blk.%d.hc_attn_norm.weight", il);
    L->hc_attn_down = need_t(g, "blk.%d.hc_attn_down_inject.weight", il);
    L->hc_attn_up   = need_t(g, "blk.%d.hc_attn_up.weight", il);
    L->hc_ffn_norm  = need_t(g, "blk.%d.hc_ffn_norm.weight", il);
    L->hc_ffn_down  = need_t(g, "blk.%d.hc_ffn_down_inject.weight", il);
    L->hc_ffn_up    = need_t(g, "blk.%d.hc_ffn_up.weight", il);
    L->ffn_gate_inp = need_t(g, "blk.%d.ffn_gate_inp.weight", il);
    L->ffn_gate_inp_shexp = need_t(g, "blk.%d.ffn_gate_inp_shexp.weight", il);
    L->gate_exps = need_t(g, "blk.%d.ffn_gate_exps.weight", il);
    L->up_exps   = need_t(g, "blk.%d.ffn_up_exps.weight", il);
    L->down_exps = need_t(g, "blk.%d.ffn_down_exps.weight", il);
    L->gate_shexp = need_t(g, "blk.%d.ffn_gate_shexp.weight", il);
    L->up_shexp   = need_t(g, "blk.%d.ffn_up_shexp.weight", il);
    L->down_shexp = need_t(g, "blk.%d.ffn_down_shexp.weight", il);
    if (!L->hc_attn_norm || !L->hc_attn_down || !L->hc_attn_up ||
        !L->hc_ffn_norm || !L->hc_ffn_down || !L->hc_ffn_up ||
        !L->ffn_gate_inp || !L->ffn_gate_inp_shexp ||
        !L->gate_exps || !L->up_exps || !L->down_exps ||
        !L->gate_shexp || !L->up_shexp || !L->down_shexp) return -1;

    if (L->is_recr) {
        L->qkvz = need_t(g, "blk.%d.attn_qkv_gate.weight", il);
        L->ssm_beta_alpha = need_t(g, "blk.%d.ssm_beta_alpha.weight", il);
        L->ssm_conv1d = need_t(g, "blk.%d.ssm_conv1d.weight", il);
        L->ssm_a = need_t(g, "blk.%d.ssm_a", il);
        L->ssm_dt = need_t(g, "blk.%d.ssm_dt.bias", il);
        L->ssm_norm = need_t(g, "blk.%d.ssm_norm.weight", il);
        L->ssm_out = need_t(g, "blk.%d.ssm_out.weight", il);
        if (!L->qkvz || !L->ssm_beta_alpha || !L->ssm_conv1d ||
            !L->ssm_a || !L->ssm_dt || !L->ssm_norm || !L->ssm_out) return -1;
    } else {
        L->full_slot = m->n_full++;
        L->attn_q = need_t(g, "blk.%d.attn_q.weight", il);
        L->attn_k = need_t(g, "blk.%d.attn_k.weight", il);
        L->attn_v = need_t(g, "blk.%d.attn_v.weight", il);
        L->attn_q_norm = need_t(g, "blk.%d.attn_q_norm.weight", il);
        L->attn_k_norm = need_t(g, "blk.%d.attn_k_norm.weight", il);
        L->attn_output = need_t(g, "blk.%d.attn_output.weight", il);
        if (!L->attn_q || !L->attn_k || !L->attn_v ||
            !L->attn_q_norm || !L->attn_k_norm || !L->attn_output) return -1;
    }
    if (il == c->ple_layer) {
        m->ple_key = need_t(g, "blk.%d.ple_key.weight", il);
        m->ple_value = need_t(g, "blk.%d.ple_value.weight", il);
        m->ple_conv1d = need_t(g, "blk.%d.ple_conv1d.weight", il);
        m->ple_norm_key = need_t(g, "blk.%d.ple_norm_key.weight", il);
        m->ple_norm_query = need_t(g, "blk.%d.ple_norm_query.weight", il);
        m->ple_norm_conv = need_t(g, "blk.%d.ple_norm_conv.weight", il);
        if (!m->ple_key || !m->ple_value || !m->ple_conv1d ||
            !m->ple_norm_key || !m->ple_norm_query || !m->ple_norm_conv) return -1;
    }
    return 0;
}

static int bind_tensors(qwen4_model *m) {
    gguf_file *g = &m->g;
    q4_cfg *c = &m->c;
    m->tok_embd = need_t(g, "token_embd.weight", -1);
    m->out_w = need_t(g, "output.weight", -1);
    m->out_hc_norm = need_t(g, "output_hc_norm.weight", -1);
    m->out_hc_down = need_t(g, "output_hc_down.weight", -1);
    m->out_hc_up = need_t(g, "output_hc_up.weight", -1);
    if (!m->tok_embd || !m->out_w || !m->out_hc_norm || !m->out_hc_down || !m->out_hc_up) return -1;
    if (!q4_row_bytes(m->tok_embd->type, (uint64_t)c->n_embd) || !q4_row_bytes(m->out_w->type, (uint64_t)c->n_embd)) {
        fprintf(stderr, "qwen4: unsupported embedding/output quant type (%s / %s)\n",
                q4_type_name(m->tok_embd->type), q4_type_name(m->out_w->type));
        return -1;
    }

    gguf_kv *recr = gguf_find_kv(g, "qwen4exp.attention.recurrent_layers");
    if (!recr) { fprintf(stderr, "qwen4: missing recurrent layer map\n"); return -1; }

    for (int il = 0; il < c->n_layer; il++)
        if (load_layer(m, recr, il, -1) != 0) return -1;

    /* MTP draft layer (blk.<n_layer> + blk.<n_layer>.nextn.*) when the model
       carries one. Loading it allocates its KV slot via n_full++, so
       alloc_state sizes the caches accordingly. Drafting is not wired up yet. */
    int64_t nx = (int64_t) gguf_u64(g, "qwen4exp.nextn_predict_layers", 0);
    if (nx >= 1 && c->n_layer + 1 <= Q4_MAX_LAYERS) {
        int mil = c->n_layer;
        if (load_layer(m, recr, mil, 0) == 0) {
            m->mtp_eh_proj      = need_t(g, "blk.%d.nextn.eh_proj.weight", mil);
            m->mtp_enorm        = need_t(g, "blk.%d.nextn.enorm.weight", mil);
            m->mtp_hnorm        = need_t(g, "blk.%d.nextn.hnorm.weight", mil);
            m->mtp_hc_head_norm = need_t(g, "blk.%d.nextn.hc_head_norm.weight", mil);
            m->mtp_hc_head_down = need_t(g, "blk.%d.nextn.hc_head_down.weight", mil);
            m->mtp_hc_head_up   = need_t(g, "blk.%d.nextn.hc_head_up.weight", mil);
            if (m->mtp_eh_proj && m->mtp_enorm && m->mtp_hnorm &&
                m->mtp_hc_head_norm && m->mtp_hc_head_down && m->mtp_hc_head_up) {
                m->mtp_ok = 1;
                fprintf(stderr, "qwen4: MTP draft layer blk.%d + nextn loaded\n", mil);
            }
        } else {
            fprintf(stderr, "qwen4: nextn_predict_layers=%lld but blk.%d load "
                            "failed; running without MTP\n",
                    (long long) nx, mil);
        }
    }
    m->ple_table = gguf_find(g, "per_layer_token_embd.weight");
    if (!m->ple_table) { fprintf(stderr, "qwen4: missing per_layer_token_embd.weight (Engram sidecar)\n"); return -1; }
    if (m->ple_table->type != Q4_T_IQ4_NL || m->ple_table->dims[0] != (uint64_t)c->ple_head_dim) {
        fprintf(stderr, "qwen4: unexpected Engram table type/shape\n");
        return -1;
    }
    m->ple_rows = m->ple_table->dims[1];
    m->ple_row_bytes = q4_row_bytes(m->ple_table->type, m->ple_table->dims[0]);
    if (!m->ple_row_bytes) return -1;
    uint64_t maxrow = 0;
    for (int h = 0; h < c->ple_n_heads; h++) {
        uint64_t end = (uint64_t)c->ple_off[h] + c->ple_vocab[h];
        if (end > maxrow) maxrow = end;
    }
    if (maxrow > m->ple_rows) {
        fprintf(stderr, "qwen4: Engram table has %llu rows, need %llu\n",
                (unsigned long long)m->ple_rows, (unsigned long long)maxrow);
        return -1;
    }
    return 0;
}

static void *xcalloc(size_t n, size_t s) {
    void *p = calloc(n ? n : 1, s ? s : 1);
    if (!p) { fprintf(stderr, "qwen4: out of memory allocating %zu x %zu bytes\n", n, s); exit(1); }
    return p;
}

/* prefill workspace: ~480 KB per token once touched. batch_release() returns
 * the pages after a long prefill (all but the first rows, which decode and
 * MTP use), so 2048-token batches do not cost memory while writing. */
#define BATCH_KEEP (512u << 10)
static void *batch_alloc(qwen4_model *m, size_t n, size_t s) {
    void *p = xcalloc(n, s);
    if (n * s > BATCH_KEEP + 65536 && m->n_big < (int)(sizeof(m->big) / sizeof(m->big[0]))) {
        m->big[m->n_big].p = (uint8_t *)p; m->big[m->n_big++].n = n * s;
    }
    return p;
}
static void batch_release(qwen4_model *m) {
    for (int i = 0; i < m->n_big; i++) {
        uintptr_t a = ((uintptr_t)m->big[i].p + BATCH_KEEP + 16383) & ~(uintptr_t)16383;
        uintptr_t e = ((uintptr_t)m->big[i].p + m->big[i].n) & ~(uintptr_t)16383;
        if (e > a) madvise((void *)a, e - a, MADV_DONTNEED);
    }
}
static void qs_init(qwen4_model *m);
static int alloc_state(qwen4_model *m) {
    q4_cfg *c = &m->c;
    int n_recr = 0;
    for (int il = 0; il < c->n_layer; il++) if (m->L[il].is_recr) n_recr++;
    if (n_recr == 0) return -1;
    size_t ssm_elems = (size_t)c->ssm_dt_rank * c->ssm_state_dim * c->ssm_state_dim;
    int qk_dim = c->ssm_n_group * c->ssm_state_dim;
    int v_dim = c->ssm_dt_rank * c->ssm_state_dim;
    size_t conv_elems = (size_t)(c->ssm_conv_kernel - 1) * (size_t)(2 * qk_dim + v_dim);
    for (int il = 0; il < c->n_layer; il++) {
        if (!m->L[il].is_recr) continue;
        m->L[il].ssm_state = (float *)xcalloc(ssm_elems, sizeof(float));
        m->L[il].conv_state = (float *)xcalloc(conv_elems, sizeof(float));
        m->L[il].ngl_zero = 1;
    }
    m->ple_hist = (float *)xcalloc((size_t)(c->ple_conv_kernel - 1) * c->ple_ngram, c->hc_dim * sizeof(float));
    if (g_kv_type >= 0) {
        m->kv_type = (q4_kv_type)g_kv_type;
    } else {
        const char *kve = getenv("FOLD8_KV_TYPE");
        int pt = kve && *kve ? q4_kv_parse(kve) : -1;
        m->kv_type = pt >= 0 ? (q4_kv_type)pt : Q4_KV_F32;
    }
    m->kv_row_bytes = q4_kv_row_bytes(m->kv_type, c->head_dim);
    size_t kv_bytes = (size_t)m->n_full * (size_t)c->n_ctx * (size_t)c->n_head_kv * m->kv_row_bytes;
    m->kv_k = (uint8_t *)xcalloc(kv_bytes, 1);
    m->kv_v = (uint8_t *)xcalloc(kv_bytes, 1);
    fprintf(stderr, "qwen4: kv cache %s (%zu B/vec, %.1f MiB total for ctx=%d, %d full layers)\n",
            q4_kv_name(m->kv_type), m->kv_row_bytes,
            (double)(2u * kv_bytes) / 1048576.0, c->n_ctx, m->n_full);

    m->res = (float *)xcalloc(c->hc_dim, 4);
    m->x = (float *)xcalloc(c->n_embd, 4);
    m->emb = (float *)xcalloc(c->n_embd, 4);
    m->ple_emb = (float *)xcalloc(c->ple_n_heads * c->ple_head_dim, 4);
    m->ple_key_buf = (float *)xcalloc(c->hc_dim, 4);
    m->ple_val_buf = (float *)xcalloc(c->n_embd, 4);
    m->ple_key_norm = (float *)xcalloc(c->hc_dim, 4);
    m->ple_query_norm = (float *)xcalloc(c->hc_dim, 4);
    m->ple_gated = (float *)xcalloc(c->hc_dim, 4);
    m->ple_conv_norm = (float *)xcalloc(c->hc_dim, 4);
    m->ple_conv_out = (float *)xcalloc(c->hc_dim, 4);
    m->ple_conv_w = (float *)xcalloc((size_t)c->ple_conv_kernel * c->hc_dim, 4);
    m->xn = (float *)xcalloc(c->hc_dim, 4);
    m->lo_inject = (float *)xcalloc(c->hc_lr + c->hc, 4);
    m->lo = (float *)xcalloc(c->hc_lr, 4);
    m->hc_gate = (float *)xcalloc(c->hc_dim, 4);
    m->hc_mixed = (float *)xcalloc(c->n_embd, 4);
    m->block_out = (float *)xcalloc(c->n_embd, 4);
    m->inject = (float *)xcalloc(c->hc, 4);
    m->qkvz = (float *)xcalloc(2 * c->ssm_inner + 2 * c->ssm_dt_rank * c->ssm_state_dim, 4);
    m->conv_out = (float *)xcalloc(2 * c->ssm_inner, 4);
    m->ba = (float *)xcalloc(2 * c->ssm_dt_rank, 4);
    m->ssm_final = (float *)xcalloc(c->ssm_inner, 4);
    m->qfull = (float *)xcalloc(c->n_head * c->head_dim * 2, 4);
    m->qbuf = (float *)xcalloc(c->n_head * c->head_dim, 4);
    m->qgate = (float *)xcalloc(c->n_head * c->head_dim, 4);
    m->kbuf = (float *)xcalloc(c->n_head_kv * c->head_dim, 4);
    m->vbuf = (float *)xcalloc(c->n_head_kv * c->head_dim, 4);
    m->att_out = (float *)xcalloc(c->n_head * c->head_dim, 4);
    m->att_scores = (float *)xcalloc((size_t)c->n_head * c->n_ctx, 4);
    m->logits = (float *)xcalloc(c->n_vocab, 4);
    m->router = (float *)xcalloc(c->n_expert, 4);
    m->moe_out = (float *)xcalloc(c->n_embd, 4);
    m->expert_gate = (float *)xcalloc(c->n_ff_exp, 4);
    m->expert_up = (float *)xcalloc(c->n_ff_exp, 4);
    m->expert_hidden = (float *)xcalloc(c->n_ff_exp, 4);
    m->expert_down = (float *)xcalloc(c->n_embd, 4);
    m->shexp_gate = (float *)xcalloc(c->n_ff_shexp, 4);
    m->shexp_up = (float *)xcalloc(c->n_ff_shexp, 4);
    m->shexp_hidden = (float *)xcalloc(c->n_ff_shexp, 4);
    m->shexp_down = (float *)xcalloc(c->n_embd, 4);
    m->rope_cos = (float *)xcalloc((size_t)c->n_ctx * (c->n_rot / 2), 4);
    m->rope_sin = (float *)xcalloc((size_t)c->n_ctx * (c->n_rot / 2), 4);
    m->x_bf16_cap = (uint64_t)c->hc_dim;
    m->x_bf16 = (uint16_t *)xcalloc(m->x_bf16_cap, 2);
    m->x_bf16_lo = (uint16_t *)xcalloc(m->x_bf16_cap, 2);
    m->x_i8_cap = (uint64_t)c->hc_dim;
    m->x_i8 = (int8_t *)xcalloc(m->x_i8_cap, 1);
    m->x_i8_lo = (int8_t *)xcalloc(m->x_i8_cap, 1);
    m->x_hl = (int8_t *)xcalloc(m->x_i8_cap * 2, 1);
    m->x_sx = (float *)xcalloc(m->x_i8_cap / 32, 4);
    m->x_bsum = (float *)xcalloc(m->x_i8_cap / 32, 4);
    m->x_sx8 = (float *)xcalloc(m->x_i8_cap / 32, 4);
    m->x_i8p = (int8_t *)xcalloc(m->x_i8_cap * 2, 1);
    m->x_bsum8 = (float *)xcalloc(m->x_i8_cap / 32, 4);

    /* MTP draft module scratch (only when the draft layer loaded) */
    if (m->mtp_ok) {
        m->mtp_res = (float *)xcalloc(c->hc_dim, 4);
        m->mtp_h = (float *)xcalloc(c->hc_dim, 4);
        m->mtp_h0 = (float *)xcalloc(c->hc_dim, 4);
        m->mtp_h_norm = (float *)xcalloc(c->hc_dim, 4);
        m->mtp_e_norm = (float *)xcalloc(c->n_embd, 4);
        m->mtp_eh_in = (float *)xcalloc((size_t)c->hc * 2 * c->n_embd, 4);
        m->mtp_logits = (float *)xcalloc(c->n_vocab, 4);
        size_t snap_elems = (size_t)(c->ple_conv_kernel - 1) * c->ple_ngram * c->hc_dim;
        for (int il = 0; il < c->n_layer; il++)
            if (m->L[il].is_recr) snap_elems += ssm_elems + conv_elems;
        m->spec_snap = (float *)xcalloc(snap_elems ? snap_elems : 1, 4);
        {   /* one checkpoint per guess that can be rejected late (FOLD8_MTP_K) */
            const char *ks = getenv("FOLD8_MTP_K");
            int gk = ks && !strcmp(ks, "auto") ? 4 : q4_env_int("FOLD8_MTP_K", 1);
            size_t nck = gk > 4 ? 4 : gk < 2 ? 2 : (size_t) gk;
            m->spec_snap2 = (float *)xcalloc(snap_elems ? nck * snap_elems : 1, 4);
            m->spec_ck_cap = (int)nck;
        }
        m->spec_ck_stride = snap_elems;
        m->spec_ck_rows = 1;
        m->mtp_h1 = (float *)xcalloc(c->hc_dim, 4);
        m->mtp_st = (float *)xcalloc((size_t)MTPF_MAX * c->hc_dim, 4);
        m->mtp_pd = (float *)xcalloc((size_t)MTPF_PEND * c->hc_dim, 4);
        m->mtp_fr = (float *)xcalloc((size_t)MTPF_ROWS * c->hc_dim, 4);
        m->mtp_drafted = -1;
        if (!m->mtp_st || !m->mtp_pd || !m->mtp_fr) return -1;
        if (!m->mtp_res || !m->mtp_h || !m->mtp_h0 || !m->mtp_h_norm ||
            !m->mtp_e_norm || !m->mtp_eh_in || !m->mtp_logits || !m->spec_snap ||
            !m->spec_snap2)
            return -1;
    }

    /* batched-prefill workspace (only when the batched path is usable) */
    if (!m->batch_ok || m->batch_cap <= 1) return 0;
    q4_batch *B = &m->B;
    int cap = m->batch_cap;
    B->cap = cap;
    B->wrow_stride = c->hc_dim;
    B->res = (float *)batch_alloc(m, (size_t)cap * c->hc_dim, 4);
    B->xn = (float *)batch_alloc(m, (size_t)cap * c->hc_dim, 4);
    B->mixed = (float *)batch_alloc(m, (size_t)cap * c->n_embd, 4);
    B->block = (float *)batch_alloc(m, (size_t)cap * c->n_embd, 4);
    B->inject = (float *)batch_alloc(m, (size_t)cap * c->hc, 4);
    B->hc_gate = (float *)batch_alloc(m, (size_t)cap * c->hc_dim, 4);
    B->lo_inject = (float *)batch_alloc(m, (size_t)cap * (c->hc_lr + c->hc), 4);
    B->lo = (float *)batch_alloc(m, (size_t)cap * c->hc_lr, 4);
    B->x = (float *)batch_alloc(m, (size_t)cap * c->n_embd, 4);
    B->qfull = (float *)batch_alloc(m, (size_t)cap * c->n_head * c->head_dim * 2, 4);
    B->qbuf = (float *)batch_alloc(m, (size_t)cap * c->n_head * c->head_dim, 4);
    B->qgate = (float *)batch_alloc(m, (size_t)cap * c->n_head * c->head_dim, 4);
    B->kbuf = (float *)batch_alloc(m, (size_t)cap * c->n_head_kv * c->head_dim, 4);
    B->vbuf = (float *)batch_alloc(m, (size_t)cap * c->n_head_kv * c->head_dim, 4);
    B->att_out = (float *)batch_alloc(m, (size_t)cap * c->n_head * c->head_dim, 4);
    B->scores = (float *)batch_alloc(m, (size_t)m->n_threads * c->n_ctx, 4);
    B->qkvz = (float *)batch_alloc(m, (size_t)cap * (2 * c->ssm_inner + 2 * c->ssm_dt_rank * c->ssm_state_dim), 4);
    B->conv_out = (float *)batch_alloc(m, (size_t)cap * 2 * c->ssm_inner, 4);
    B->ba = (float *)batch_alloc(m, (size_t)cap * 2 * c->ssm_dt_rank, 4);
    B->ssm_final = (float *)batch_alloc(m, (size_t)cap * c->ssm_inner, 4);
    B->ple_emb = (float *)batch_alloc(m, (size_t)cap * c->ple_n_heads * c->ple_head_dim, 4);
    B->ple_key = (float *)batch_alloc(m, (size_t)cap * c->hc_dim, 4);
    B->ple_val = (float *)batch_alloc(m, (size_t)cap * c->n_embd, 4);
    B->router = (float *)batch_alloc(m, (size_t)cap * c->n_expert, 4);
    B->moe_out = (float *)batch_alloc(m, (size_t)cap * c->n_embd, 4);
    B->egcap = cap * c->n_expert_used;
    B->eg_gate = (float *)batch_alloc(m, (size_t)B->egcap * c->n_ff_exp, 4);
    B->eg_up = (float *)batch_alloc(m, (size_t)B->egcap * c->n_ff_exp, 4);
    B->eg_hidden = (float *)batch_alloc(m, (size_t)B->egcap * c->n_ff_exp, 4);
    B->eg_down = (float *)batch_alloc(m, (size_t)B->egcap * c->n_embd, 4);
    B->sel = (int *)batch_alloc(m, (size_t)B->egcap, sizeof(int));
    B->wsel = (float *)batch_alloc(m, (size_t)B->egcap, 4);
    B->eg_tok = (int *)batch_alloc(m, (size_t)B->egcap, sizeof(int));
    B->eg_sid = (int *)batch_alloc(m, (size_t)B->egcap, sizeof(int));
    B->eg_pos = (int *)batch_alloc(m, (size_t)B->egcap, sizeof(int));
    B->wrow = (float *)batch_alloc(m, (size_t)m->n_threads * B->wrow_stride, 4);
    B->wblk = (float *)batch_alloc(m, (size_t)m->n_threads * 8 * B->wrow_stride, 4); /* MM_RB */
    return 0;
}

static void build_rope_tables(qwen4_model *m) {
    q4_cfg *c = &m->c;
    int half = c->n_rot / 2;
    float theta_scale = powf(c->rope_theta, -2.0f / (float)c->n_rot);
    for (int pos = 0; pos < c->n_ctx; pos++) {
        float theta = (float)pos;
        for (int i = 0; i < half; i++) {
            m->rope_cos[(size_t)pos * half + i] = cosf(theta);
            m->rope_sin[(size_t)pos * half + i] = sinf(theta);
            theta *= theta_scale;
        }
    }
}

static int guess_sidecar(const char *main_path, char *out, size_t outsz) {
    const char *slash = strrchr(main_path, '/');
    const char *base = slash ? slash + 1 : main_path;
    const char *p = strstr(base, "00001-of-00002.gguf");
    if (p) {
        size_t dir = slash ? (size_t)(slash - main_path + 1) : 0;
        size_t pre = (size_t)(p - base);
        if (dir + pre + strlen("00002-of-00002.gguf") + 1 < outsz) {
            memcpy(out, main_path, dir);
            memcpy(out + dir, base, pre);
            strcpy(out + dir + pre, "00002-of-00002.gguf");
            struct stat st;
            if (stat(out, &st) == 0) return 0;
        }
    }
    if (slash) {
        size_t dir = (size_t)(slash - main_path + 1);
        const char *cand = "Qwen4-35B-A3B-engram-IQ4_NL.gguf";
        if (dir + strlen(cand) + 1 < outsz) {
            memcpy(out, main_path, dir);
            strcpy(out + dir, cand);
            struct stat st;
            if (stat(out, &st) == 0) return 0;
        }
    }
    return -1;
}

/* FOLD8_DENSE_PIN=1 (2026-12-23): copy every non-expert tensor of the main
 * file (attention/GDN/HC/shared expert/head/MTP, ~1.4 GB; not token_embd,
 * which is read one row per token, unless FOLD8_DENSE_PIN_EMBD=1) into
 * /dev/dma_heap/system dma-bufs and repoint the tensors there. dma-buf pages
 * are unswappable and unreclaimable (app RLIMIT_MEMLOCK is 64 KiB, so mlock
 * is not an option), so the per-token dense stream can no longer be evicted
 * from the page cache into mmap re-faults. The file's cached pages are
 * dropped afterwards (POSIX_FADV_DONTNEED). Must run right after
 * bind_tensors, before anything snapshots tensor data pointers. Expert
 * slices stay in the file (O_DIRECT / expert cache). */
#include <sys/ioctl.h>
#include <errno.h>
struct q4_dma_heap_alloc { uint64_t len; uint32_t fd; uint32_t fd_flags; uint64_t heap_flags; };
#define Q4_DMA_HEAP_IOCTL_ALLOC _IOWR('H', 0x0, struct q4_dma_heap_alloc)
static unsigned char *q4_dma_alloc(int hfd, size_t n) {   /* the fd stays open for the NPU */
    struct q4_dma_heap_alloc ad = { .len = n, .fd_flags = O_RDWR | O_CLOEXEC };
    if (ioctl(hfd, Q4_DMA_HEAP_IOCTL_ALLOC, &ad)) {
        fprintf(stderr, "dense pin: dma-heap alloc %zu MB: %s\n", n >> 20, strerror(errno));
        return NULL;
    }
    void *p = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_SHARED, (int) ad.fd, 0);
    if (p == MAP_FAILED) { close((int) ad.fd); return NULL; }
    npu_mm_region(p, (int) ad.fd, n);
    return (unsigned char *) p;
}
static void q4_dense_pin(qwen4_model *m, const char *main_path) {
    /* default on since 2026-12-23: short-prompt pp 27 -> 55 tok/s, decode
     * neutral, output identical; FOLD8_DENSE_PIN=0 keeps the mmap path */
    if (!q4_env_flag("FOLD8_DENSE_PIN", 1)) return;
    int with_embd = q4_env_flag("FOLD8_DENSE_PIN_EMBD", 0);
    const uint8_t *base = (const uint8_t *) m->g.maps[0];
    size_t msz = m->g.map_sizes[0];
    size_t seg_max = (size_t) q4_env_int("FOLD8_DENSE_PIN_SEG_MB", 512) << 20;
    int nt = (int) m->g.n_tensors;
    int *sel = (int *) calloc((size_t) nt, sizeof(int));
    int nsel = 0;
    for (int i = 0; i < nt; i++) {
        gguf_tensor *t = &m->g.tensors[i];
        const uint8_t *d = (const uint8_t *) t->data;
        uint64_t b = q4_tensor_bytes(t);
        if (!b || d < base || d >= base + msz) continue;       /* sidecar shard */
        if (strstr(t->name, "_exps")) continue;                 /* routed experts */
        if (!with_embd && !strcmp(t->name, "token_embd.weight")) continue;
        if (b > seg_max) { fprintf(stderr, "dense pin: %s (%llu MB) > segment, left mapped\n",
                                   t->name, (unsigned long long)(b >> 20)); continue; }
        sel[nsel++] = i;
    }
    int hfd = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
    if (hfd < 0) { fprintf(stderr, "dense pin: /dev/dma_heap/system: %s\n", strerror(errno)); free(sel); return; }
    struct timespec ts0, ts1; clock_gettime(CLOCK_MONOTONIC, &ts0);
    unsigned char *seg = NULL; size_t seg_used = 0, seg_cap = 0, pinned = 0;
    int fd = open(main_path, O_RDONLY | O_CLOEXEC);
    for (int k = 0; k < nsel; k++) {
        gguf_tensor *t = &m->g.tensors[sel[k]];
        size_t b = (size_t) q4_tensor_bytes(t), ab = (b + 4095) & ~(size_t) 4095;
        if (!seg || seg_used + ab > seg_cap) {
            size_t left = 0;
            for (int j = k; j < nsel; j++) left += ((size_t) q4_tensor_bytes(&m->g.tensors[sel[j]]) + 4095) & ~(size_t) 4095;
            seg_cap = left < seg_max ? left : seg_max;
            if (seg_cap < ab) seg_cap = ab;
            seg = q4_dma_alloc(hfd, seg_cap); seg_used = 0;
            if (!seg) break;   /* the rest stays mapped */
        }
        const uint8_t *src = (const uint8_t *) t->data;
        memcpy(seg + seg_used, src, b);
        if (fd >= 0) posix_fadvise(fd, (off_t)(src - base), (off_t) b, POSIX_FADV_DONTNEED);
        t->data = seg + seg_used;
        seg_used += ab; pinned += b;
    }
    if (fd >= 0) close(fd);
    close(hfd);
    free(sel);
    q4_dense_pinned_mb = (long)(pinned >> 20);
    fprintf(stderr, "dense pin: %d tensors, %.2f GB in dma-buf (unswappable) in %.2f s\n",
            nsel, (double) pinned / 1e9,
            (clock_gettime(CLOCK_MONOTONIC, &ts1), (ts1.tv_sec - ts0.tv_sec) + (ts1.tv_nsec - ts0.tv_nsec) * 1e-9));
}

static void ace_init(qwen4_model *m);
static uint64_t draft_nv(qwen4_model *m);
static int draft_head_offload(qwen4_model *m, uint64_t nv, int setup);
qwen4_model *qwen4_load(const char *main_path, const char *sidecar_path,
                        int n_ctx, int n_threads, int use_gpu) {
    if (n_ctx < 16) n_ctx = 16;
    if (n_ctx > 131072) {
        fprintf(stderr, "qwen4: ctx clamped to 131072\n");
        n_ctx = 131072;
    }
    if (n_ctx > 2048) {
        /* qs_init reports whether attention past 2048 is sparse or dense */
    }
    qwen4_model *m = (qwen4_model *)xcalloc(1, sizeof(*m));
    m->prev1 = m->prev2 = -1;
    m->c.n_ctx = n_ctx;
    if (gguf_open(&m->g, main_path) != 0) { qwen4_free(m); return NULL; }
    if (tok_load(&m->tok, &m->g) != 0) { qwen4_free(m); return NULL; }

    char scbuf[4096];
    if (!sidecar_path || !*sidecar_path) {
        if (guess_sidecar(main_path, scbuf, sizeof(scbuf)) == 0) sidecar_path = scbuf;
    }
    if (!sidecar_path) {
        fprintf(stderr, "qwen4: no Engram sidecar found; pass --engram <file>\n");
        qwen4_free(m); return NULL;
    }
    if (gguf_add_shard(&m->g, sidecar_path) != 0) {
        fprintf(stderr, "qwen4: failed to load Engram sidecar %s\n", sidecar_path);
        qwen4_free(m); return NULL;
    }
    if (read_cfg(m) != 0) { qwen4_free(m); return NULL; }
    if (bind_tensors(m) != 0) { qwen4_free(m); return NULL; }
    q4_dense_pin(m, main_path);
    q4_mem_policy_init(m);
    kq_dsc_build(m);
    if (gx_requested()) {
        /* before the expert cache: it builds its arena from gx dma-bufs */
        if (gx_init() == 0) {
            gx_on = 1;
            const char *e = getenv("FOLD8_GX_MAX_T");
            if (e && *e) gx_max_t = atoi(e);
            gx_check = q4_env_flag("FOLD8_GX_CHECK", 0);
            atexit(gx_exit_report);
        } else fprintf(stderr, "gx: GPU experts unavailable; CPU only\n");
    }
    atexit(q4_route_report);
    npu_split_init();   /* before the expert cache: its arena counts against MemAvailable */
    q4_expert_cache_init(m, main_path);
    q4_hot_init(m, main_path);
    q4_t1_init(m);
    q4_t1_preload(m);
    q4_hot_preload(m);
    m->n_threads = n_threads > 0 ? n_threads : 1;
    m->pool = pool_create(m->n_threads);
    if (!m->pool) { qwen4_free(m); return NULL; }
    /* 256 since 2026-12-19: each chunk streams most of the expert set from
     * UFS, so bigger chunks amortize it (pp256 18.7 -> 30.8 tok/s, +113 MB) */
    /* 1024 since 2026-12-22: an 867-token prompt in one batch instead of
     * 512 + 355 gives more tokens per expert (better SME tile use, one
     * dequant pass per expert): 75 -> 84 tok/s, 2 alternating pairs */
    /* 2048 unpacks experts half as often but was not reliably faster (docs/long-prompts.md) */
    /* with the NPU it is (4K: 221 -> 266 tok/s): prefill_lim() */
    m->batch_cap = q4_env_int("FOLD8_Q4_PREFILL_B", 2048);
    if (m->batch_cap < 1) m->batch_cap = 1;
    if (m->batch_cap > m->c.n_ctx) m->batch_cap = m->c.n_ctx;
    /* The batched path does not use per-layer GPU matvecs or NPU-IQ1 offloads;
       head-only and attention-only GPU modes work cleanly with batched prefill. */
    const int gm_load = gpu_mode();
    const int gpu_head_only = q4_env_flag("FOLD8_GPU_HEAD_ONLY", 0) || gm_load == GPU_MODE_HEAD;
    const int gpu_attn_only = (gm_load == GPU_MODE_ATTN || gm_load == GPU_MODE_PREFILL);
    m->batch_ok = q4_env_flag("FOLD8_Q4_PREFILL", 1) &&
                  !(gpu_requested(use_gpu) && !gpu_head_only && !gpu_attn_only) && !npu_available();
    if (alloc_state(m) != 0) { qwen4_free(m); return NULL; }
    qs_init(m);
    build_rope_tables(m);

    /* Optional GPU offload: the output head plus every attention/SSM matvec,
       the PLE key/value projections and the per-layer router. Weights are
       uploaded once and stay resident; only activations move per token.
       Default mode falls back to CPU per tensor, --gpu-strict does not. */
    if (gpu_requested(use_gpu)) {
        if (gpu_attn_only) {
            if (!gpu_init() && gpu_strict()) {
                fprintf(stderr, "gpu-strict: Adreno GPU unavailable\n");
                qwen4_free(m); return NULL;
            }
        } else {
        if (m->out_w->type == Q4_T_Q4_K)
            m->gpu = gpu_head_create(m->out_w->data, m->out_w->dims[0], m->out_w->dims[1]);
        if (!m->gpu && !gpu_strict())
            fprintf(stderr, "qwen4: GPU output head unavailable, falling back to CPU\n");
        /* FOLD8_GPU_HEAD_ONLY=1: only the output head goes to the GPU; the
         * per-layer offloads replace the CPU's batched matvecs with single
         * synchronous dispatches (~0.19 ms floor each, 2026-12-20) */
        int head_only = gpu_head_only;
        for (int il = 0; il < m->c.n_layer && !head_only; il++) {
            q4_layer *L = &m->L[il];
            if (L->is_recr) {
                L->gq_qkvz = gpu_offload(m, L->qkvz);
                L->gq_ssm_out = gpu_offload(m, L->ssm_out);
                L->gq_ssm_beta_alpha = gpu_offload(m, L->ssm_beta_alpha);
            } else {
                L->gq_attn_q = gpu_offload(m, L->attn_q);
                L->gq_attn_k = gpu_offload(m, L->attn_k);
                L->gq_attn_v = gpu_offload(m, L->attn_v);
                L->gq_attn_out = gpu_offload(m, L->attn_output);
            }
            L->gq_hc_attn_up = gpu_offload(m, L->hc_attn_up);
            L->gq_hc_attn_down = gpu_offload(m, L->hc_attn_down);
            L->gq_router = gpu_offload(m, L->ffn_gate_inp);
            /* MoE experts are 3D: report their types instead of hiding them. */
            gpu_note_unsupported(m, L->gate_exps);
            gpu_note_unsupported(m, L->up_exps);
            gpu_note_unsupported(m, L->down_exps);
        }
        if (!head_only) {
            m->g_ple_key = gpu_offload(m, m->ple_key);
            m->g_ple_value = gpu_offload(m, m->ple_value);
        }

        if (gpu_strict()) {
            int bad = (!m->gpu || m->gpu_fail || m->gpu_unsup_n);
            if (!m->gpu) {
                fprintf(stderr, "gpu-strict: output head (%s) unavailable; refusing CPU fallback\n",
                        q4_type_name(m->out_w->type));
            } else if (m->gpu_fail) {
                fprintf(stderr, "gpu-strict: %d tensor(s) failed to become GPU-resident; "
                        "refusing CPU fallback\n", m->gpu_fail);
            } else if (m->gpu_unsup_n) {
                char list[512] = {0};
                size_t off = 0;
                for (int i = 0; i < m->gpu_unsup_n && off < sizeof(list); i++)
                    off += (size_t) snprintf(list + off, sizeof(list) - off, "%s%s x%d",
                                            i ? ", " : "", q4_type_name(m->gpu_unsup_type[i]),
                                            m->gpu_unsup_count[i]);
                fprintf(stderr, "gpu-strict: no OpenCL kernel for %s (e.g. %s); "
                        "refusing CPU fallback\n", list, m->gpu_unsup_example[0]);
            }
            if (bad) { qwen4_free(m); return NULL; }
        } else {
            fprintf(stderr, "qwen4: GPU resident: %d tensors, %.0f MiB; "
                    "CPU fallback: Q8_0 x%d, F32 x%d, other x%d, create-failures %d\n",
                    m->gpu_n, (double) m->gpu_bytes / 1048576.0,
                    m->gpu_skip_q8, m->gpu_skip_f32, m->gpu_skip_other, m->gpu_fail);
            if (m->gpu_unsup_n) {
                char list[512] = {0};
                size_t off = 0;
                for (int i = 0; i < m->gpu_unsup_n && off < sizeof(list); i++)
                    off += (size_t) snprintf(list + off, sizeof(list) - off, "%s%s x%d",
                                            i ? ", " : "", q4_type_name(m->gpu_unsup_type[i]),
                                            m->gpu_unsup_count[i]);
                fprintf(stderr, "qwen4: GPU unsupported types kept on CPU: %s\n", list);
            }
        }
        } /* !gpu_attn_only */
    }

    /* F16 PLE depthwise convolution weights -> float, layout [channel][tap]. */
    q4_dequant_row(m->ple_conv1d->type, m->ple_conv1d->data, m->ple_conv_w,
                   (uint64_t)m->c.ple_conv_kernel * m->c.hc_dim);
    /* fault-counter baseline for the per-forward deltas (step-1 diagnostic) */
    {
        struct rusage ru0;
        getrusage(RUSAGE_SELF, &ru0);
        m->ru_majflt0 = ru0.ru_majflt;
        m->ru_minflt0 = ru0.ru_minflt;
    }
    ace_init(m);
    if (m->mtp_ok) draft_head_offload(m, draft_nv(m), 1);   /* setup only */
    return m;
}

/* ---- refault diagnostic (FOLD8_DIAG_REF=1, directive 4a) ---- */
static uint64_t q4_resident_pages(const void *p, uint64_t bytes) {
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    unsigned char vec[4096];
    uint64_t res = 0;
    /* mincore needs a page-aligned start (unaligned fails -> the first
     * version of this helper silently reported 0% everywhere). Round down;
     * leading/trailing partial pages count whole, like q4_mincore_resident. */
    const uintptr_t start = (uintptr_t) p & ~(uintptr_t) (page - 1);
    const uintptr_t end = ((uintptr_t) p + bytes + page - 1) & ~(uintptr_t) (page - 1);
    uintptr_t off = 0;
    while (start + off < end) {
        uintptr_t span = (uintptr_t) end - (start + off);
        if (span > (16u << 20)) span = 16u << 20;
        if (mincore((void *) (start + off), span, vec) != 0) break;
        uint64_t np = span / page;
        for (uint64_t i = 0; i < np; i++) res += (vec[i] & 1u);
        off += span;
    }
    return res;
}

struct ref_role { char name[64]; uint64_t bytes, pages; };

static void ref_add(struct ref_role *roles, int *nroles, const char *tname,
                    const void *data, uint64_t bytes) {
    if (!data || !bytes) return;
    char base[64];
    const char *s = tname ? tname : "?";
    if (!strncmp(s, "blk.", 4) && s[4] >= '0' && s[4] <= '9') {
        const char *d = s + 4;
        while (*d >= '0' && *d <= '9') d++;
        if (*d == '.') s = d + 1;
    }
    snprintf(base, sizeof(base), "%s", s);
    uint64_t res = q4_resident_pages(data, bytes);
    for (int i = 0; i < *nroles; i++) {
        if (!strcmp(roles[i].name, base)) {
            roles[i].bytes += bytes;
            roles[i].pages += res;
            return;
        }
    }
    if (*nroles < 64) {
        snprintf(roles[*nroles].name, sizeof(roles[*nroles].name), "%s", base);
        roles[*nroles].bytes = bytes;
        roles[*nroles].pages = res;
        (*nroles)++;
    }
}

void qwen4_diag_refault(qwen4_model *m, const char *phase) {
    if (!m) return;
    q4_cfg *c = &m->c;
    struct ref_role roles[64];
    int nroles = 0;
    for (int il = 0; il < c->n_layer; il++) {
        q4_layer *L = &m->L[il];
        gguf_tensor *ts[] = {
            L->hc_attn_norm, L->hc_attn_down, L->hc_attn_up,
            L->hc_ffn_norm, L->hc_ffn_down, L->hc_ffn_up,
            L->ssm_beta_alpha, L->ssm_conv1d, L->ssm_a, L->ssm_dt,
            L->ssm_norm, L->ssm_out,
            L->attn_q, L->attn_k, L->attn_v, L->attn_q_norm, L->attn_k_norm,
            L->attn_output, L->qkvz,
            L->ffn_gate_inp, L->ffn_gate_inp_shexp,
            L->gate_exps, L->up_exps, L->down_exps,
        };
        for (size_t i = 0; i < sizeof(ts) / sizeof(ts[0]); i++)
            if (ts[i])
                ref_add(roles, &nroles, ts[i]->name, ts[i]->data,
                        q4_tensor_bytes(ts[i]));
    }
    gguf_tensor *dense[] = { m->tok_embd, m->out_w, m->out_hc_norm,
                             m->out_hc_down, m->out_hc_up, m->ple_key,
                             m->ple_value, m->ple_conv1d, m->ple_norm_key,
                             m->ple_norm_query, m->ple_norm_conv };
    for (size_t i = 0; i < sizeof(dense) / sizeof(dense[0]); i++)
        if (dense[i])
            ref_add(roles, &nroles, dense[i]->name, dense[i]->data,
                    q4_tensor_bytes(dense[i]));
    fprintf(stderr, "q4 refault [%s]:\n", phase ? phase : "?");
    uint64_t tb = 0, tp = 0;
    for (int i = 0; i < nroles; i++) {
        double rb = (double) roles[i].pages * 4096.0;
        fprintf(stderr, "  %-30s %8.2f MB  resident %7.2f MB (%5.1f%%)\n",
                roles[i].name, (double) roles[i].bytes / 1e6, rb / 1e6,
                roles[i].bytes ? 100.0 * rb / (double) roles[i].bytes : 0.0);
        tb += roles[i].bytes;
        tp += roles[i].pages;
    }
    double rb = (double) tp * 4096.0;
    fprintf(stderr, "  %-30s %8.2f MB  resident %7.2f MB (%5.1f%%)\n",
            "TOTAL", (double) tb / 1e6, rb / 1e6, tb ? 100.0 * rb / (double) tb : 0.0);
}

static double xpf_wait_s; static long xpf_issued, xpf_committed, xpf_used;
static uint8_t xpf_mark[128][512];   /* [layer][expert]: prefetched, not yet routed */
static void xpf_commit_all(qwen4_model *m);
static void xpf_issue(qwen4_model *m, int il, const float *x, int T);
static void xpf_demote_layer(qwen4_model *m, int l);
static int xpf_dec_on(void) {
    static int v = -1;
    if (v < 0) v = q4_env_flag("FOLD8_XPF_DEC", 0);
    return v;
}
static int xpf_dec_k(void) {
    static int v = -2;
    if (v == -2) {
        const char *e = getenv("FOLD8_XPF_DEC_K");
        v = e && *e ? atoi(e) : 1;
    }
    return v;
}

void qwen4_free(qwen4_model *m) {
    if (!m) return;
    if (getenv("FOLD8_DIAG_REF")) qwen4_diag_refault(m, "after");
    if (m->pool) pool_destroy(m->pool);
    for (int il = 0; il < m->c.n_layer; il++) {
        q4_layer *L = &m->L[il];
        gpu_tensor_free(L->gq_qkvz);
        gpu_tensor_free(L->gq_ssm_out);
        gpu_tensor_free(L->gq_hc_attn_up);
        gpu_tensor_free(L->gq_ssm_beta_alpha);
        gpu_tensor_free(L->gq_hc_attn_down);
        gpu_tensor_free(L->gq_attn_q);
        gpu_tensor_free(L->gq_attn_k);
        gpu_tensor_free(L->gq_attn_v);
        gpu_tensor_free(L->gq_attn_out);
        gpu_tensor_free(L->gq_router);
    }
    gpu_tensor_free(m->g_ple_key);
    gpu_tensor_free(m->g_ple_value);
    gpu_head_free(m->gpu);
    for (int il = 0; il < m->c.n_layer; il++) {
        free(m->L[il].ssm_state);
        free(m->L[il].conv_state);
    }
    free(m->ple_hist);
    free(m->kv_k); free(m->kv_v);
    free(m->res); free(m->x); free(m->emb);
    free(m->ple_emb); free(m->ple_key_buf); free(m->ple_val_buf);
    free(m->ple_key_norm); free(m->ple_query_norm); free(m->ple_gated);
    free(m->ple_conv_norm); free(m->ple_conv_out); free(m->ple_conv_w);
    free(m->xn); free(m->lo_inject); free(m->lo); free(m->hc_gate);
    free(m->hc_mixed); free(m->block_out); free(m->inject);
    free(m->qkvz); free(m->conv_out); free(m->ba); free(m->ssm_final);
    free(m->qfull); free(m->qbuf); free(m->qgate); free(m->kbuf); free(m->vbuf);
    free(m->att_out); free(m->att_scores); free(m->logits); free(m->router);
    free(m->moe_out); free(m->expert_gate); free(m->expert_up);
    free(m->expert_hidden); free(m->expert_down);
    free(m->shexp_gate); free(m->shexp_up); free(m->shexp_hidden); free(m->shexp_down);
    free(m->rope_cos); free(m->rope_sin);
    free(m->x_bf16); free(m->x_bf16_lo);
    free(m->x_i8); free(m->x_i8_lo); free(m->x_hl); free(m->x_sx); free(m->x_bsum); free(m->x_sx8); free(m->x_bsum8); free(m->x_i8p);
    for (int e = 0; e < m->n_kq_dsc; e++) free((void *) m->kq_dsc[e].dsc);
    free(m->mtp_res); free(m->mtp_h); free(m->mtp_h0); free(m->mtp_h_norm);
    free(m->mtp_e_norm); free(m->mtp_eh_in); free(m->mtp_logits);
    free(m->spec_snap); free(m->spec_snap2); free(m->mtp_h1);
    free(m->mtp_st); free(m->mtp_pd); free(m->mtp_fr);
    free(m->idx_raw); free(m->idx_pool);
    q4_batch *B = &m->B;
    free(B->res); free(B->xn); free(B->mixed); free(B->block);
    free(B->inject); free(B->hc_gate); free(B->lo_inject); free(B->lo);
    free(B->x); free(B->qfull); free(B->qbuf); free(B->qgate);
    free(B->kbuf); free(B->vbuf); free(B->att_out); free(B->scores);
    free(B->qkvz); free(B->conv_out); free(B->ba); free(B->ssm_final);
    free(B->ple_emb); free(B->ple_key); free(B->ple_val);
    free(B->router); free(B->moe_out);
    free(B->eg_gate); free(B->eg_up); free(B->eg_hidden); free(B->eg_down);
    free(B->sel); free(B->wsel); free(B->eg_tok); free(B->eg_sid); free(B->eg_pos);
    free(B->wrow); free(B->wblk);
    if (m->pol_enabled && q4_env_trace())
        fprintf(stderr, "q4 mem: attn_prefetch=%.2f GB ple_drops=%llu expert_drops=%llu expert_keeps=%llu prefetch_recs=%llu\n",
                (double) m->pol_attn_bytes / 1e9,
                (unsigned long long) m->pol_ple_drops,
                (unsigned long long) m->pol_expert_drops,
                (unsigned long long) m->pol_expert_keeps,
                (unsigned long long) m->pol_prefetch_recs);
    if (m->exp_trace && m->exp_reads) {
        double sb = (double) m->exp_slice_bytes;
        /* adjacent slices share boundary pages, so mincore can over-count;
           clamp the displayed share at 100% */
        double pct = sb > 0 ? 100.0 * (double) m->exp_res_bytes / sb : 0.0;
        if (pct > 100.0) pct = 100.0;
        fprintf(stderr,
                "q4 expert: %llu activations, %.1f MB slice bytes touched, "
                "%.1f MB (%.1f%%) RAM-resident at need, %.1f MB cold\n",
                (unsigned long long) m->exp_reads, sb / 1e6,
                (double) m->exp_res_bytes / 1e6, pct,
                sb > (double) m->exp_res_bytes ? (sb - (double) m->exp_res_bytes) / 1e6 : 0.0);
        double tot = (double) m->exp_reads;
        fprintf(stderr,
                "q4 expert reuse: first %.1f%% | d=1 %.1f%% | 2-4 %.1f%% | "
                "5-16 %.1f%% | 17-64 %.1f%% | 65-256 %.1f%% | 257-1024 %.1f%% | "
                "1025-4096 %.1f%% | >4096 %.1f%%\n",
                100.0 * (double) m->exp_reuse_bins[0] / tot,
                100.0 * (double) m->exp_reuse_bins[1] / tot,
                100.0 * (double) m->exp_reuse_bins[2] / tot,
                100.0 * (double) m->exp_reuse_bins[3] / tot,
                100.0 * (double) m->exp_reuse_bins[4] / tot,
                100.0 * (double) m->exp_reuse_bins[5] / tot,
                100.0 * (double) m->exp_reuse_bins[6] / tot,
                100.0 * (double) m->exp_reuse_bins[7] / tot,
                100.0 * (double) m->exp_reuse_bins[8] / tot);
    }
    if (m->exp_trace && m->t_fwd) {
        double f = (double) m->t_fwd;
        double tt = (double) m->t_total_ns;
        fprintf(stderr,
                "q4 phase: %llu forwards | per-fwd ms: total %.1f = embed %.1f + "
                "attn/ple %.1f + moe %.1f + head %.1f | shares: embed %.0f%% "
                "attn %.0f%% moe %.0f%% head %.0f%%\n",
                (unsigned long long) m->t_fwd, tt / f / 1e6,
                (double) m->t_embed_ns / f / 1e6, (double) m->t_attn_ns / f / 1e6,
                (double) m->t_moe_ns / f / 1e6, (double) m->t_head_ns / f / 1e6,
                tt > 0 ? 100.0 * (double) m->t_embed_ns / tt : 0.0,
                tt > 0 ? 100.0 * (double) m->t_attn_ns / tt : 0.0,
                tt > 0 ? 100.0 * (double) m->t_moe_ns / tt : 0.0,
                tt > 0 ? 100.0 * (double) m->t_head_ns / tt : 0.0);
        /* Profiler extension (directive 2026-12-17 step 1): UFS read-byte
         * attribution per phase, PLE gather traffic, and the per-type
         * matvec dequant-vs-dot split. Dequant estimates use single-thread
         * bench_deq.c rates (ns/elem); matvec wall time is pool-parallel,
         * so the "residual" column is dot+pool overhead at thread count,
         * not a pure dot measurement. ~ = estimated rate, rest measured. */
        static const struct { uint32_t type; const char *name; double deq_ns; } prates[] = {
            { Q4_T_IQ1_S,   "IQ1_S",   0.15 },
            { Q4_T_IQ1_M,   "IQ1_M~",  0.20 },
            { Q4_T_IQ2_XXS, "IQ2_XXS", 0.16 },
            { Q4_T_IQ2_XS,  "IQ2_XS",  0.19 },
            { Q4_T_IQ2_S,   "IQ2_S~",  0.22 },
            { Q4_T_IQ3_XXS, "IQ3_XXS~",0.22 },
            { Q4_T_IQ3_S,   "IQ3_S~",  0.25 },
            { Q4_T_IQ4_XS,  "IQ4_XS~", 0.20 },
            { Q4_T_Q4_K,    "Q4_K",    0.17 },
            { Q4_T_Q5_K,    "Q5_K",    0.13 },
            { Q4_T_Q6_K,    "Q6_K~",   0.18 },
            { Q4_T_IQ4_NL,  "IQ4_NL",  0.21 },
            { Q4_T_BF16,    "BF16",    0.03 },
            { Q4_T_Q8_0,    "Q8_0~",   0.08 },
            { Q4_T_F16,     "F16~",    0.05 },
        };
        fprintf(stderr,
                "q4 prof: %llu fwd | UFS read/fwd: embed %.1f KB attn/ple %.2f MB "
                "moe %.2f MB head %.2f MB | ple gathers/fwd %.1f (%.2f MB rows)\n",
                (unsigned long long) m->t_fwd,
                (double) m->prof_io[0] / f / 1e3,
                (double) m->prof_io[1] / f / 1e6,
                (double) m->prof_io[2] / f / 1e6,
                (double) m->prof_io[3] / f / 1e6,
                (double) m->prof_ple_gathers / f,
                (double) m->prof_ple_bytes / f / 1e6);
        for (size_t pi = 0; pi < sizeof(prates) / sizeof(prates[0]); pi++) {
            uint32_t t = prates[pi].type;
            if (!m->t_mv_elems[t]) continue;
            double mv_ms = (double) m->t_mv_ns[t] / 1e6 / f;
            double deq_ms = (double) m->t_mv_elems[t] * prates[pi].deq_ns / 1e6 / f;
            fprintf(stderr,
                    "  mv %-8s %7.1f ms/fwd  %6llu M-elem/fwd  dequant-est %5.1f  "
                    "dot+pool residual %6.1f\n",
                    prates[pi].name, mv_ms,
                    (unsigned long long) (m->t_mv_elems[t] / f / 1e6),
                    deq_ms, mv_ms - deq_ms);
        }
        /* Step-1: decode-only MoE wall decomposition (5 buckets). Baseline
         * taken at the first decode token; serve splits into lookup /
         * O_DIRECT read+wait / insert memcpy via telemetry timers; calc is
         * the expert matvec+silu+accumulate wall (pool-parallel, per-type
         * split in the mv table above); trace is the q4_expert_trace
         * mincore instrumentation tax; resid = loop glue + policy blocks. */
        if (m->dbg_tel0_set) {
            uint64_t hits = telemetry_get(TELEM_EXPERT_HITS) - m->dbg_tel0[TELEM_EXPERT_HITS];
            uint64_t miss = telemetry_get(TELEM_EXPERT_MISSES) - m->dbg_tel0[TELEM_EXPERT_MISSES];
            uint64_t lk = telemetry_timer_get(TELEM_TIMER_LOOKUP_NS) - m->dbg_tel0_t[TELEM_TIMER_LOOKUP_NS];
            uint64_t ssd = telemetry_timer_get(TELEM_TIMER_SSD_NS) - m->dbg_tel0_t[TELEM_TIMER_SSD_NS];
            uint64_t ins = telemetry_timer_get(TELEM_TIMER_INSERT_NS) - m->dbg_tel0_t[TELEM_TIMER_INSERT_NS];
            uint64_t afr = (m->expert_io ? afio_reads(m->expert_io) : 0) - m->dbg_afio0_reads;
            uint64_t afb = (m->expert_io ? afio_bytes_read(m->expert_io) : 0) - m->dbg_afio0_bytes;
            double moe = (double) m->t_moe_ns / 1e6 / f;
            double hc = (double) m->dbg_hc_ffn_ns / 1e6 / f;
            double rt = (double) m->dbg_moe_router_ns / 1e6 / f;
            double pf = (double) m->dbg_moe_prefetch_ns / 1e6 / f;
            double sv = (double) m->dbg_moe_serve_ns / 1e6 / f;
            double tr = (double) m->dbg_moe_trace_ns / 1e6 / f;
            double cl = (double) m->dbg_moe_calc_ns / 1e6 / f;
            double sh = (double) m->dbg_moe_shared_ns / 1e6 / f;
            double resid = moe - hc - rt - pf - sv - tr - cl - sh;
            fprintf(stderr,
                    "q4 moe-decomp (decode-only ms/fwd): moe %.1f = hc_mix/comb %.1f + "
                    "router+sel %.2f + prefetch %.2f + serve %.2f + trace %.2f + "
                    "calc %.2f + shared %.2f + resid %.2f\n",
                    moe, hc, rt, pf, sv, tr, cl, sh, resid);
            fprintf(stderr,
                    "  serve: lookup %.3f + ssd(read+wait) %.2f + insert(memcpy) %.2f | "
                    "misses %.0f/fwd hits %.0f/fwd (hit %.1f%%) | afio %.1f reads/fwd "
                    "%.2f MB/fwd %s | expert pool dispatches %.0f/fwd\n",
                    (double) lk / 1e6 / f, (double) ssd / 1e6 / f,
                    (double) ins / 1e6 / f, (double) miss / f, (double) hits / f,
                    (hits + miss) ? 100.0 * (double) hits / (double)(hits + miss) : 0.0,
                    (double) afr / f, (double) afb / f / 1e6,
                    m->expert_io ? (afio_is_direct(m->expert_io) ? "O_DIRECT" : "buffered") : "no-io",
                    (double) m->dbg_pool_expert / f);
        }
        /* Step 3: top matvec call sites by wall (barrier-to-barrier), raw w
         * pointers resolved to tensor names via address ranges. */
        if (m->pg_tot)
            fprintf(stderr, "q4 pregate probe: recall %.1f%% (%llu/%llu), on cache misses %.1f%% (%llu/%llu)\n",
                    100.0 * m->pg_hit / m->pg_tot, (unsigned long long)m->pg_hit, (unsigned long long)m->pg_tot,
                    m->pg_tot_miss ? 100.0 * m->pg_hit_miss / m->pg_tot_miss : 0.0,
                    (unsigned long long)m->pg_hit_miss, (unsigned long long)m->pg_tot_miss);
        {
            struct rusage ru;
            getrusage(RUSAGE_SELF, &ru);
            fprintf(stderr,
                    "q4 sites: pool=%d threads | ru_majflt/fwd=%.0f ru_minflt/fwd=%.0f (since load)\n",
                    pool_size(m->pool),
                    (double)(ru.ru_majflt - m->ru_majflt0) / f,
                    (double)(ru.ru_minflt - m->ru_minflt0) / f);
            {   /* regime diagnostics: worker CPU placement + migrations */
                int cpu[32];
                uint64_t migr[32];
                int nt = pool_size(m->pool);
                pool_cpu_info(m->pool, cpu, migr, 32);
                fprintf(stderr, "  worker cpu (migr):");
                for (int i = 0; i < nt && i < 32; i++)
                    fprintf(stderr, " %d(%llu)", cpu[i],
                            (unsigned long long) migr[i]);
                fprintf(stderr, "\n");
            }
            struct rng { const void *base; uint64_t bytes; char name[48]; };
            static struct rng ranges[1200];
            int nr = 0;
            for (int il = 0; il < m->c.n_layer && nr < 1200; il++) {
                q4_layer *L = &m->L[il];
                gguf_tensor *ts[] = {
                    L->hc_attn_norm, L->hc_attn_down, L->hc_attn_up,
                    L->hc_ffn_norm, L->hc_ffn_down, L->hc_ffn_up,
                    L->ssm_beta_alpha, L->ssm_conv1d, L->ssm_a, L->ssm_dt,
                    L->ssm_norm, L->ssm_out, L->attn_q, L->attn_k, L->attn_v,
                    L->attn_q_norm, L->attn_k_norm, L->attn_output, L->qkvz,
                    L->ffn_gate_inp, L->ffn_gate_inp_shexp,
                    L->gate_exps, L->up_exps, L->down_exps,
                };
                for (size_t i = 0; i < sizeof(ts) / sizeof(ts[0]); i++) {
                    if (!ts[i] || !ts[i]->data) continue;
                    snprintf(ranges[nr].name, sizeof(ranges[nr].name), "%s", ts[i]->name);
                    ranges[nr].base = ts[i]->data;
                    ranges[nr].bytes = q4_tensor_bytes(ts[i]);
                    nr++;
                }
            }
            gguf_tensor *dense[] = { m->tok_embd, m->out_w, m->out_hc_norm,
                                     m->out_hc_down, m->out_hc_up, m->ple_key,
                                     m->ple_value, m->ple_conv1d, m->ple_norm_key,
                                     m->ple_norm_query, m->ple_norm_conv };
            for (size_t i = 0; i < sizeof(dense) / sizeof(dense[0]) && nr < 1200; i++) {
                if (!dense[i] || !dense[i]->data) continue;
                snprintf(ranges[nr].name, sizeof(ranges[nr].name), "%s", dense[i]->name);
                ranges[nr].base = dense[i]->data;
                ranges[nr].bytes = q4_tensor_bytes(dense[i]);
                nr++;
            }
            /* aggregate per-tensor-name (expert sites are per (layer,
             * expert) pointers that share one tensor name) */
            struct agg { char name[48]; uint32_t type; uint64_t n_in, n_out;
                         uint64_t ns, elems, calls; };
            static struct agg aggs[256];
            int nag = 0;
            for (int i = 0; i < 4096; i++) {
                struct mv_site *s = &m->mv_sites[i];
                if (!s->w || !s->ns) continue;
                const char *nm = NULL;
                for (int r = 0; r < nr; r++) {
                    const uint8_t *b = (const uint8_t *)ranges[r].base;
                    if ((const uint8_t *)s->w >= b &&
                        (const uint8_t *)s->w < b + ranges[r].bytes) {
                        nm = ranges[r].name;
                        break;
                    }
                }
                char fam[48];
                if (nm) {
                    /* strip the "blk.<digits>." prefix so per-layer expert and
                     * hc tensors aggregate into tensor-family totals */
                    snprintf(fam, sizeof(fam), "%s", nm);
                    if (!strncmp(fam, "blk.", 4) && fam[4] >= '0' && fam[4] <= '9') {
                        char *d = fam + 4;
                        while (*d >= '0' && *d <= '9') d++;
                        if (*d == '.') memmove(fam, d + 1, strlen(d + 1) + 1);
                    }
                } else {
                    /* unresolved pointers aggregate per-pointer, NOT merged
                     * under one "?" (merging hid ~6.5K calls of real wall
                     * behind a single mislabeled entry) */
                    snprintf(fam, sizeof(fam), "unres:%p", (const void *)s->w);
                }
                nm = fam;
                int ai = -1;
                for (int a = 0; a < nag; a++)
                    if (!strcmp(aggs[a].name, nm)) { ai = a; break; }
                if (ai < 0 && nag < 256) {
                    ai = nag++;
                    snprintf(aggs[ai].name, sizeof(aggs[ai].name), "%s", nm);
                    aggs[ai].type = s->type;
                    aggs[ai].n_in = s->n_in;
                    aggs[ai].n_out = s->n_out;
                    aggs[ai].ns = aggs[ai].elems = aggs[ai].calls = 0;
                }
                if (ai < 0) continue;
                aggs[ai].ns += s->ns;
                aggs[ai].elems += s->elems;
                aggs[ai].calls += s->calls;
            }
            static uint8_t agg_done[256];
            memset(agg_done, 0, sizeof(agg_done));
            for (int top = 0; top < 15; top++) {
                int bi = -1;
                uint64_t bv = 0;
                for (int i = 0; i < nag; i++)
                    if (!agg_done[i] && aggs[i].ns > bv) { bv = aggs[i].ns; bi = i; }
                if (bi < 0 || !bv) break;
                agg_done[bi] = 1;
                struct agg *s = &aggs[bi];
                double rb = (double)q4_row_bytes(s->type, s->n_in);
                double bytes_fwd = rb * (double)s->n_out * ((double)s->calls / f);
                /* ms/call is the unambiguous normalization: ms/fwd divides
                 * by t_fwd, but sites also span prefill calls (eval_batch
                 * head matvec shares the out_w pointer with decode head) */
                fprintf(stderr,
                        "  site %-36s %-8s %5ux%-6u %6.2f ms/call %5.2f cl/fwd "
                        "%7.1f ms/fwd %5.2f GMAC/s %6.2f GB/s\n",
                        s->name, q4_type_name(s->type), (unsigned)s->n_in,
                        (unsigned)s->n_out,
                        s->calls ? (double)s->ns / 1e6 / (double)s->calls : 0.0,
                        (double)s->calls / f,
                        (double)s->ns / 1e6 / f,
                        s->ns ? (double)s->elems / (double)s->ns : 0.0,
                        bytes_fwd / 1e9 / ((double)s->ns / 1e9 / f));
            }
        }
    }
    q4_hot_save(m);
    free(m->hot_use);
    free(m->hot_pre);
    q4_expert_cache_dump(m);
    q4_t1_free(m);
    if (m->xpf) { xpf_commit_all(m); pfq_close(m->xpf); m->xpf = NULL; }
    expert_cache_free(m->ecache);
    free(m->rcache); free(m->rcache_snap); free(m->rcache_snap0);
    afio_close(m->expert_io);
    free(m->ec_stage);
    gguf_close(&m->g);
    tok_free(&m->tok);
    free(m);
}

void qwen4_reset(qwen4_model *m) {
    if (!m) return;
    m->prev1 = m->prev2 = -1;
    m->mtp_st_n = m->mtp_pd_n = 0; m->mtp_drafted = -1;
    if (m->rcache) rc_reset(m->rcache);
    memset(m->res, 0, (size_t)m->c.hc_dim * sizeof(float));
    memset(m->ple_hist, 0, (size_t)(m->c.ple_conv_kernel - 1) * m->c.ple_ngram * m->c.hc_dim * sizeof(float));
    {
        /* only the rows in use: clearing the whole cache would commit every
         * page of it (0.8-5.8 GB at ctx 131072) */
        size_t row = (size_t)m->c.n_head_kv * m->kv_row_bytes;
        for (int s = 0; s < m->n_full; s++) {
            size_t o = (size_t)s * (size_t)m->c.n_ctx * row;
            memset(m->kv_k + o, 0, (size_t)m->kv_hi * row);
            memset(m->kv_v + o, 0, (size_t)m->kv_hi * row);
        }
        m->kv_hi = 0;
    }
    for (int il = 0; il < m->c.n_layer; il++) {
        if (!m->L[il].is_recr) continue;
        m->L[il].ngl_live = 0;   /* DSP block reloads from the zeroed state */
        m->L[il].ngl_zero = 1;
        memset(m->L[il].ssm_state, 0, (size_t)m->c.ssm_dt_rank * m->c.ssm_state_dim * m->c.ssm_state_dim * sizeof(float));
        int qk_dim = m->c.ssm_n_group * m->c.ssm_state_dim;
        int v_dim = m->c.ssm_dt_rank * m->c.ssm_state_dim;
        memset(m->L[il].conv_state, 0, (size_t)(m->c.ssm_conv_kernel - 1) * (size_t)(2 * qk_dim + v_dim) * sizeof(float));
    }
}

int qwen4_n_ctx(const qwen4_model *m) { return m ? m->c.n_ctx : 0; }
const char *qwen4_kv_type_name(const qwen4_model *m) { return m ? q4_kv_name(m->kv_type) : "f32"; }
size_t qwen4_kv_bytes(const qwen4_model *m) {
    if (!m) return 0;
    return 2u * (size_t)m->n_full * (size_t)m->c.n_ctx * (size_t)m->c.n_head_kv * m->kv_row_bytes;
}
int qwen4_n_vocab(const qwen4_model *m) { return m ? m->c.n_vocab : 0; }
int qwen4_n_layer(const qwen4_model *m) { return m ? m->c.n_layer : 0; }
int qwen4_threads(const qwen4_model *m) { return m ? m->n_threads : 0; }
const tokenizer *qwen4_tokenizer(const qwen4_model *m) { return m ? &m->tok : NULL; }
float *qwen4_logits(qwen4_model *m) { return m ? m->logits : NULL; }

/* ---------- Engram / PLE ---------- */

/* Pictures (2026-12-26). Ids from MEDIA_ID on are rows of media_row(). A picture of w x h tokens
 * takes one step in time and max(w, h) steps of the position counter; its tokens turn by row and
 * column. The rotary pairs belong to time, row, column in turn (sections 11, 11, 10), and for
 * text all three are equal. mm_pos is only made when a picture is first read. */
typedef struct { int t, h, w, next; } mm_place;
static mm_place *mm_pos;
static void mm_note(qwen4_model *m, const int *tok, int T, int pos0) {
    if (!mm_pos) {
        int any = 0; for (int t = 0; t < T; t++) any |= tok[t] >= MEDIA_ID;
        if (!any) return;
        mm_pos = (mm_place *)xcalloc((size_t)m->c.n_ctx + 1, sizeof *mm_pos);
        for (int p = 0; p < m->c.n_ctx; p++) mm_pos[p] = (mm_place){ p, p, p, p + 1 };
    }
    for (int t = 0; t < T; t++) {
        const int p = pos0 + t; if (p >= m->c.n_ctx) return;
        int b = p > 0 ? mm_pos[p - 1].next : 0;
        if (tok[t] < MEDIA_ID) { mm_pos[p] = (mm_place){ b, b, b, b + 1 }; continue; }
        int w, h, i = media_place(tok[t] - MEDIA_ID, &w, &h); if (i > 0 && p > 0) b = mm_pos[p - 1].t;
        /* inside the picture `next` already points past it */
        mm_pos[p] = (mm_place){ b, b + i / w, b + i % w, b + (w > h ? w : h) };
    }
}
static inline int ple_id(const qwen4_model *m, int tok) { return tok >= MEDIA_ID ? m->c.ple_image : tok; }
static void embed_id(qwen4_model *m, int tok, float *x) {
    const size_t E = (size_t)m->c.n_embd;
    if (tok >= MEDIA_ID) { memcpy(x, media_row(tok - MEDIA_ID), E * sizeof(float)); return; }
    q4_dequant_row(m->tok_embd->type, (const uint8_t *)m->tok_embd->data + (size_t)tok * q4_row_bytes(m->tok_embd->type, E), x, E);
}

static void rope_vec(qwen4_model *m, float *v, int pos) {
    int half = m->c.n_rot / 2;
    if (mm_pos && mm_pos[pos].t != pos) {
        const int q[3] = { mm_pos[pos].t, mm_pos[pos].h, mm_pos[pos].w };
        for (int i = 0; i < half; i++) {
            const size_t o = (size_t)q[i % 3] * half + i; float c = m->rope_cos[o], n = m->rope_sin[o], x0 = v[i], x1 = v[i + half];
            v[i] = x0 * c - x1 * n; v[i + half] = x0 * n + x1 * c;
        }
        return;
    }
    const float *cs = m->rope_cos + (size_t)pos * half;
    const float *sn = m->rope_sin + (size_t)pos * half;
    for (int i = 0; i < half; i++) {
        float x0 = v[i], x1 = v[i + half];
        v[i] = x0 * cs[i] - x1 * sn[i];
        v[i + half] = x0 * sn[i] + x1 * cs[i];
    }
}

static void ple_layer(qwen4_model *m, int tok) {
    q4_cfg *c = &m->c;
    /* n-gram hash rows, exactly as qwen4exp builds them */
    int ctxv[3];
    ctxv[0] = ple_id(m, tok);
    int cut = 0;
    int prev[2] = { m->prev1, m->prev2 };
    for (int s = 1; s < c->ple_ngram; s++) {
        int t = prev[s - 1];
        cut = cut || t < 0 || t == c->ple_eos;
        ctxv[s] = cut ? c->ple_eos : ple_id(m, t);
    }
    for (int n = 2; n <= c->ple_ngram; n++) {
        uint64_t mixed = (uint64_t)(uint32_t)ctxv[0] * c->ple_mult[0];
        for (int j = 1; j < n; j++)
            mixed ^= (uint64_t)(uint32_t)ctxv[j] * c->ple_mult[j];
        int base = (n - 2) * c->ple_heads_per_ngram;
        for (int g = 0; g < c->ple_heads_per_ngram; g++) {
            int h = base + g;
            uint64_t row = mixed % (uint64_t)c->ple_vocab[h] + c->ple_off[h];
            const uint8_t *src = (const uint8_t *)m->ple_table->data + (size_t)row * m->ple_row_bytes;
            if (m->exp_trace) { m->prof_ple_bytes += m->ple_row_bytes; m->prof_ple_gathers++; }
            q4_dequant_row(m->ple_table->type, src, m->ple_emb + (size_t)h * c->ple_head_dim,
                           (uint64_t)c->ple_head_dim);
            if (m->pol_enabled && m->pol_ple_drop) {
                q4_mem_drop(src, m->ple_row_bytes);
                m->pol_ple_drops++;
            }
        }
    }

    /* key = Wk * emb; value = Wv * emb */
    dense_mv pj[2] = {
        { m->g_ple_key, m->ple_key->type, m->ple_key->data, c->n_embd,
          c->hc_dim, m->ple_emb, m->ple_key_buf },
        { m->g_ple_value, m->ple_value->type, m->ple_value->data, c->n_embd,
          c->n_embd, m->ple_emb, m->ple_val_buf },
    };
    matvec_gpu_batch(m, 2, pj);

    grouped_rmsnorm(m->ple_key_buf, (const float *)m->ple_norm_key->data, m->ple_key_norm,
                    c->n_embd, c->hc, c->rms_eps);
    grouped_rmsnorm(m->res, (const float *)m->ple_norm_query->data, m->ple_query_norm,
                    c->n_embd, c->hc, c->rms_eps);

    float gate[Q4_HC_MAX];
    for (int s = 0; s < c->hc; s++) {
        float d = dot_f32(m->ple_key_norm + (size_t)s * c->n_embd,
                          m->ple_query_norm + (size_t)s * c->n_embd, c->n_embd);
        float sv = d * (1.0f / sqrtf((float)c->n_embd));
        float mag = sqrtf(fmaxf(fabsf(sv), 1e-6f));
        float sgn = sv > 0.0f ? 1.0f : (sv < 0.0f ? -1.0f : 0.0f);
        gate[s] = sigmoid_f(sgn * mag);
    }
    for (int s = 0; s < c->hc; s++) {
        float g = gate[s];
        for (int i = 0; i < c->n_embd; i++)
            m->ple_gated[(size_t)s * c->n_embd + i] = m->ple_val_buf[i] * g;
    }
    grouped_rmsnorm(m->ple_gated, (const float *)m->ple_norm_conv->data, m->ple_conv_norm,
                    c->n_embd, c->hc, c->rms_eps);

    /* depthwise causal conv, kernel 4, dilation 3, then SiLU */
    int hist_rows = (c->ple_conv_kernel - 1) * c->ple_ngram;
    for (int ch = 0; ch < c->hc_dim; ch++) {
        float sum = 0.0f;
        for (int k = 0; k < c->ple_conv_kernel - 1; k++) {
            float xv = m->ple_hist[(size_t)(k * c->ple_ngram) * c->hc_dim + ch];
            sum += m->ple_conv_w[(size_t)ch * c->ple_conv_kernel + k] * xv;
        }
        sum += m->ple_conv_w[(size_t)ch * c->ple_conv_kernel + (c->ple_conv_kernel - 1)] *
               m->ple_conv_norm[ch];
        m->ple_conv_out[ch] = silu_f(sum);
    }
    for (int ch = 0; ch < c->hc_dim; ch++)
        m->res[ch] += m->ple_gated[ch] + m->ple_conv_out[ch];

    memmove(m->ple_hist, m->ple_hist + (size_t)c->hc_dim,
            (size_t)(hist_rows - 1) * c->hc_dim * sizeof(float));
    memcpy(m->ple_hist + (size_t)(hist_rows - 1) * c->hc_dim,
           m->ple_conv_norm, (size_t)c->hc_dim * sizeof(float));
}

/* ---------- hyper-connections ---------- */

static void hc_mix(qwen4_model *m, gguf_tensor *w_norm, gguf_tensor *w_down,
                   gguf_tensor *w_up, gpu_tensor *g_down, gpu_tensor *g_up,
                   float *res, float *mixed_out,
                   float *inject_out) {
    q4_cfg *c = &m->c;
    grouped_rmsnorm(res, (const float *)w_norm->data, m->xn, c->n_embd, c->hc, c->rms_eps);

    if (inject_out) {
        matvec_gpu(m, g_down, w_down->type, w_down->data, c->hc_dim,
                   (uint64_t)c->hc_lr + c->hc, m->xn, m->lo_inject);
        for (int i = 0; i < c->hc_lr + c->hc; i++) m->lo_inject[i] *= 1.0f / (float)c->hc;
        for (int i = 0; i < c->hc_lr; i++) m->lo[i] = silu_f(m->lo_inject[i]);
        for (int s = 0; s < c->hc; s++) inject_out[s] = m->lo_inject[c->hc_lr + s];
    } else {
        matvec_gpu(m, g_down, w_down->type, w_down->data, c->hc_dim,
                   (uint64_t)c->hc_lr, m->xn, m->lo);
        for (int i = 0; i < c->hc_lr; i++) m->lo[i] = silu_f(m->lo[i] * (1.0f / (float)c->hc));
    }
    matvec_gpu(m, g_up, w_up->type, w_up->data, (uint64_t)c->hc_lr, c->hc_dim, m->lo, m->hc_gate);
    hc_gate_mix(m->xn, m->hc_gate, mixed_out, c->n_embd, c->hc);
}

static void hc_gate_mix(const float *xn, const float *hg, float *out, int n, int hc) {
    const float inv = 1.0f / (float)hc;
    int i = 0;
    if (vsig_on()) {
        for (; i + 4 <= n; i += 4) {
            float32x4_t sum = vdupq_n_f32(0.0f);
            for (int s = 0; s < hc; s++)
                sum = vaddq_f32(sum, vmulq_f32(vld1q_f32(xn + (size_t)s * n + i),
                                               vsigmoid4(vld1q_f32(hg + (size_t)s * n + i))));
            vst1q_f32(out + i, vmulq_n_f32(sum, inv));
        }
    }
    for (; i < n; i++) {
        float sum = 0.0f;
        for (int s = 0; s < hc; s++)
            sum += xn[(size_t)s * n + i] * sigmoid_f(hg[(size_t)s * n + i]);
        out[i] = sum * inv;
    }
}

static void hc_combine_res(qwen4_model *m, float *res, float *block_out,
                           const float *inject) {
    q4_cfg *c = &m->c;
    float w[Q4_HC_MAX];
    for (int s = 0; s < c->hc; s++) w[s] = 2.0f * sigmoid_f(inject[s]);
    for (int s = 0; s < c->hc; s++) {
        float ws = w[s];
        float *r = res + (size_t)s * c->n_embd;
        for (int i = 0; i < c->n_embd; i++) r[i] += ws * block_out[i];
    }
}

static void hc_combine(qwen4_model *m, float *block_out, const float *inject) {
    hc_combine_res(m, m->res, block_out, inject);
}

/* ---------- GDN linear attention ---------- */

typedef struct {
    qwen4_model *m;
    q4_layer *L;
    float *q, *k, *v, *z;
    float *beta, *gate;
    float *out;
} gdn_job;

static int gdn_neon_on(void) {
    static int v = -1;
    if (v < 0) v = q4_env_flag("FOLD8_GDN_NEON", 1);
    return v;
}

/* one head, one token of the gated delta rule; shared by the decode
 * worker and the batched (heads x tokens) worker so both are identical */
static inline __attribute__((always_inline)) void
gdn_head(qwen4_model *m, q4_layer *L, int h, const float *q, const float *k,
         const float *v, const float *z, float beta_h, float gate_h, float *outv) {
    q4_cfg *c = &m->c;
    const float qscale = 1.0f / sqrtf((float)c->ssm_state_dim);
    {
        int hk = h % c->ssm_n_group;
        const float *qh = q + (size_t)hk * c->ssm_state_dim;
        const float *kh = k + (size_t)hk * c->ssm_state_dim;
        const float *vh = v + (size_t)h * c->ssm_state_dim;
        const float *zh = z + (size_t)h * c->ssm_state_dim;
        float *S = L->ssm_state + (size_t)h * c->ssm_state_dim * c->ssm_state_dim;
        float expg = expf(gate_h);
        float out[128];
        if (gdn_neon_on() && (c->ssm_state_dim % 16) == 0 && c->ssm_state_dim <= 128) {
            /* Single-pass row-fused NEON: each 128-float row (512 B) stays in
             * L1D across decay -> k-dot -> rank-1 update -> q-dot, cutting
             * 64 KB state reads/writes in half vs two passes (bit-identical). */
            const int d = c->ssm_state_dim;
            const float32x4_t g4 = vdupq_n_f32(expg);
            float sr[128];
            for (int r = 0; r < d; r++) {
                float *Sr = S + (size_t)r * d;
                float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
                for (int i = 0; i < d; i += 16) {
                    float32x4_t s0 = vmulq_f32(vld1q_f32(Sr + i), g4);
                    float32x4_t s1 = vmulq_f32(vld1q_f32(Sr + i + 4), g4);
                    float32x4_t s2 = vmulq_f32(vld1q_f32(Sr + i + 8), g4);
                    float32x4_t s3 = vmulq_f32(vld1q_f32(Sr + i + 12), g4);
                    vst1q_f32(sr + i, s0); vst1q_f32(sr + i + 4, s1);
                    vst1q_f32(sr + i + 8, s2); vst1q_f32(sr + i + 12, s3);
                    a0 = vfmaq_f32(a0, s0, vld1q_f32(kh + i));
                    a1 = vfmaq_f32(a1, s1, vld1q_f32(kh + i + 4));
                    a2 = vfmaq_f32(a2, s2, vld1q_f32(kh + i + 8));
                    a3 = vfmaq_f32(a3, s3, vld1q_f32(kh + i + 12));
                }
                float sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
                const float32x4_t dr = vdupq_n_f32((vh[r] - sum) * beta_h);
                a0 = vdupq_n_f32(0); a1 = a0; a2 = a0; a3 = a0;
                for (int i = 0; i < d; i += 16) {
                    float32x4_t s0 = vfmaq_f32(vld1q_f32(sr + i), dr, vld1q_f32(kh + i));
                    float32x4_t s1 = vfmaq_f32(vld1q_f32(sr + i + 4), dr, vld1q_f32(kh + i + 4));
                    float32x4_t s2 = vfmaq_f32(vld1q_f32(sr + i + 8), dr, vld1q_f32(kh + i + 8));
                    float32x4_t s3 = vfmaq_f32(vld1q_f32(sr + i + 12), dr, vld1q_f32(kh + i + 12));
                    vst1q_f32(Sr + i, s0); vst1q_f32(Sr + i + 4, s1);
                    vst1q_f32(Sr + i + 8, s2); vst1q_f32(Sr + i + 12, s3);
                    a0 = vfmaq_f32(a0, s0, vld1q_f32(qh + i));
                    a1 = vfmaq_f32(a1, s1, vld1q_f32(qh + i + 4));
                    a2 = vfmaq_f32(a2, s2, vld1q_f32(qh + i + 8));
                    a3 = vfmaq_f32(a3, s3, vld1q_f32(qh + i + 12));
                }
                out[r] = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))) * qscale;
            }
            goto gdn_tail;
        }
        for (int i = 0; i < c->ssm_state_dim * c->ssm_state_dim; i++) S[i] *= expg;
        float delta[128];
        for (int r = 0; r < c->ssm_state_dim; r++) {
            float sum = 0.0f;
            const float *Sr = S + (size_t)r * c->ssm_state_dim;
            for (int i = 0; i < c->ssm_state_dim; i++) sum += Sr[i] * kh[i];
            delta[r] = (vh[r] - sum) * beta_h;
        }
        for (int r = 0; r < c->ssm_state_dim; r++) {
            float dr = delta[r];
            float *Sr = S + (size_t)r * c->ssm_state_dim;
            for (int i = 0; i < c->ssm_state_dim; i++) Sr[i] += dr * kh[i];
        }
        for (int r = 0; r < c->ssm_state_dim; r++) {
            const float *Sr = S + (size_t)r * c->ssm_state_dim;
            float sum = 0.0f;
            for (int i = 0; i < c->ssm_state_dim; i++) sum += Sr[i] * qh[i];
            out[r] = sum * qscale;
        }
gdn_tail:
        rmsnorm_f(out, (const float *)L->ssm_norm->data, out, c->ssm_state_dim, c->rms_eps);
        {
            int i = 0;
            float *dst = outv + (size_t)h * c->ssm_state_dim;
            if (vsig_on())
                for (; i + 4 <= c->ssm_state_dim; i += 4)
                    vst1q_f32(dst + i, vmulq_f32(vld1q_f32(out + i), vsigmoid4(vld1q_f32(zh + i))));
            for (; i < c->ssm_state_dim; i++) dst[i] = out[i] * sigmoid_f(zh[i]);
        }
    }
}

static void gdn_worker(void *arg, int tid, int nt, int n) {
    gdn_job *j = (gdn_job *)arg;
    int r0 = n * tid / nt;
    int r1 = n * (tid + 1) / nt;
    for (int h = r0; h < r1; h++)
        gdn_head(j->m, j->L, h, j->q, j->k, j->v, j->z, j->beta[h], j->gate[h], j->out);
}

/* batched GDN: each worker owns a head range and walks all T tokens, so
 * a head's 64 KB state stays cache-resident across tokens and a layer
 * costs one dispatch instead of T. ckpt (if set): head states after
 * token 0 (speculative-reject checkpoint). */
typedef struct {
    qwen4_model *m; q4_layer *L; int T;
    const float *co; size_t co_stride;     /* conv out rows: q | k | v */
    const float *qz; size_t qz_stride;     /* z = qz + z_off */
    size_t qk_dim, z_off;
    const float *beta, *gate;              /* [T][dt_rank] */
    float *out; size_t out_stride;
    float *ckpt; int ck_rows; size_t ck_stride;
    _Atomic int next_h;            /* dynamic head assignment */
} gdnb_job;
/* Row-fused T=2 GDN head with optional post-token-0 checkpoint: loads each
 * 128-float row of S ONCE, runs token 0 (streaming checkpoint row out if
 * requested) and token 1 in L1D, and writes S ONCE. Bit-identical to two
 * gdn_head calls + memcpy(ckpt, S). */
static void gdn_head_t2(qwen4_model *m, q4_layer *L, int h,
                        const float *q0, const float *k0, const float *v0, const float *z0,
                        float beta0, float gate0, float *outv0,
                        const float *q1, const float *k1, const float *v1, const float *z1,
                        float beta1, float gate1, float *outv1,
                        float *ckpt_h) {
    q4_cfg *c = &m->c;
    const int d = c->ssm_state_dim;
    const float qscale = 1.0f / sqrtf((float)d);
    const int hk = h % c->ssm_n_group;
    const float *qh0 = q0 + (size_t)hk * d, *kh0 = k0 + (size_t)hk * d;
    const float *vh0 = v0 + (size_t)h * d,  *zh0 = z0 + (size_t)h * d;
    const float *qh1 = q1 + (size_t)hk * d, *kh1 = k1 + (size_t)hk * d;
    const float *vh1 = v1 + (size_t)h * d,  *zh1 = z1 + (size_t)h * d;
    float *S = L->ssm_state + (size_t)h * d * d;
    const float32x4_t g0 = vdupq_n_f32(expf(gate0));
    const float32x4_t g1 = vdupq_n_f32(expf(gate1));
    float out0[128], out1[128], sr[128];
    for (int r = 0; r < d; r++) {
        float *Sr = S + (size_t)r * d;
        float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
        for (int i = 0; i < d; i += 16) {
            float32x4_t s0 = vmulq_f32(vld1q_f32(Sr + i), g0);
            float32x4_t s1 = vmulq_f32(vld1q_f32(Sr + i + 4), g0);
            float32x4_t s2 = vmulq_f32(vld1q_f32(Sr + i + 8), g0);
            float32x4_t s3 = vmulq_f32(vld1q_f32(Sr + i + 12), g0);
            vst1q_f32(sr + i, s0); vst1q_f32(sr + i + 4, s1);
            vst1q_f32(sr + i + 8, s2); vst1q_f32(sr + i + 12, s3);
            a0 = vfmaq_f32(a0, s0, vld1q_f32(kh0 + i));
            a1 = vfmaq_f32(a1, s1, vld1q_f32(kh0 + i + 4));
            a2 = vfmaq_f32(a2, s2, vld1q_f32(kh0 + i + 8));
            a3 = vfmaq_f32(a3, s3, vld1q_f32(kh0 + i + 12));
        }
        float sum0 = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        const float32x4_t dr0 = vdupq_n_f32((vh0[r] - sum0) * beta0);
        float32x4_t b0 = vdupq_n_f32(0), b1 = b0, b2 = b0, b3 = b0;
        a0 = b0; a1 = b0; a2 = b0; a3 = b0;
        float *Cr = ckpt_h ? ckpt_h + (size_t)r * d : NULL;
        for (int i = 0; i < d; i += 16) {
            float32x4_t s0 = vfmaq_f32(vld1q_f32(sr + i), dr0, vld1q_f32(kh0 + i));
            float32x4_t s1 = vfmaq_f32(vld1q_f32(sr + i + 4), dr0, vld1q_f32(kh0 + i + 4));
            float32x4_t s2 = vfmaq_f32(vld1q_f32(sr + i + 8), dr0, vld1q_f32(kh0 + i + 8));
            float32x4_t s3 = vfmaq_f32(vld1q_f32(sr + i + 12), dr0, vld1q_f32(kh0 + i + 12));
            if (Cr) {
                vst1q_f32(Cr + i, s0); vst1q_f32(Cr + i + 4, s1);
                vst1q_f32(Cr + i + 8, s2); vst1q_f32(Cr + i + 12, s3);
            }
            a0 = vfmaq_f32(a0, s0, vld1q_f32(qh0 + i));
            a1 = vfmaq_f32(a1, s1, vld1q_f32(qh0 + i + 4));
            a2 = vfmaq_f32(a2, s2, vld1q_f32(qh0 + i + 8));
            a3 = vfmaq_f32(a3, s3, vld1q_f32(qh0 + i + 12));
            /* immediately decay for token 1 and dot with k1 */
            float32x4_t t0 = vmulq_f32(s0, g1);
            float32x4_t t1 = vmulq_f32(s1, g1);
            float32x4_t t2 = vmulq_f32(s2, g1);
            float32x4_t t3 = vmulq_f32(s3, g1);
            vst1q_f32(sr + i, t0); vst1q_f32(sr + i + 4, t1);
            vst1q_f32(sr + i + 8, t2); vst1q_f32(sr + i + 12, t3);
            b0 = vfmaq_f32(b0, t0, vld1q_f32(kh1 + i));
            b1 = vfmaq_f32(b1, t1, vld1q_f32(kh1 + i + 4));
            b2 = vfmaq_f32(b2, t2, vld1q_f32(kh1 + i + 8));
            b3 = vfmaq_f32(b3, t3, vld1q_f32(kh1 + i + 12));
        }
        out0[r] = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))) * qscale;
        float sum1 = vaddvq_f32(vaddq_f32(vaddq_f32(b0, b1), vaddq_f32(b2, b3)));
        const float32x4_t dr1 = vdupq_n_f32((vh1[r] - sum1) * beta1);
        a0 = vdupq_n_f32(0); a1 = a0; a2 = a0; a3 = a0;
        for (int i = 0; i < d; i += 16) {
            float32x4_t s0 = vfmaq_f32(vld1q_f32(sr + i), dr1, vld1q_f32(kh1 + i));
            float32x4_t s1 = vfmaq_f32(vld1q_f32(sr + i + 4), dr1, vld1q_f32(kh1 + i + 4));
            float32x4_t s2 = vfmaq_f32(vld1q_f32(sr + i + 8), dr1, vld1q_f32(kh1 + i + 8));
            float32x4_t s3 = vfmaq_f32(vld1q_f32(sr + i + 12), dr1, vld1q_f32(kh1 + i + 12));
            vst1q_f32(Sr + i, s0); vst1q_f32(Sr + i + 4, s1);
            vst1q_f32(Sr + i + 8, s2); vst1q_f32(Sr + i + 12, s3);
            a0 = vfmaq_f32(a0, s0, vld1q_f32(qh1 + i));
            a1 = vfmaq_f32(a1, s1, vld1q_f32(qh1 + i + 4));
            a2 = vfmaq_f32(a2, s2, vld1q_f32(qh1 + i + 8));
            a3 = vfmaq_f32(a3, s3, vld1q_f32(qh1 + i + 12));
        }
        out1[r] = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))) * qscale;
    }
    rmsnorm_f(out0, (const float *)L->ssm_norm->data, out0, d, c->rms_eps);
    rmsnorm_f(out1, (const float *)L->ssm_norm->data, out1, d, c->rms_eps);
    {
        int i = 0;
        float *d0 = outv0 + (size_t)h * d, *d1 = outv1 + (size_t)h * d;
        if (vsig_on())
            for (; i + 4 <= d; i += 4) {
                vst1q_f32(d0 + i, vmulq_f32(vld1q_f32(out0 + i), vsigmoid4(vld1q_f32(zh0 + i))));
                vst1q_f32(d1 + i, vmulq_f32(vld1q_f32(out1 + i), vsigmoid4(vld1q_f32(zh1 + i))));
            }
        for (; i < d; i++) {
            d0[i] = out0[i] * sigmoid_f(zh0[i]);
            d1[i] = out1[i] * sigmoid_f(zh1[i]);
        }
    }
}

static void gdnb_worker(void *arg, int tid, int nt, int n) {
    gdnb_job *j = (gdnb_job *)arg;
    q4_cfg *c = &j->m->c;
    (void)tid; (void)nt;
    size_t dd = (size_t)c->ssm_state_dim * c->ssm_state_dim;
    /* heads pulled dynamically: 32 heads over fast + slow cores (a static
     * split waits for the slowest core); per-head math is unchanged */
    for (;;) {
        int h = atomic_fetch_add_explicit(&j->next_h, 1, memory_order_relaxed);
        if (h >= n) break;
        if (j->T == 2 && gdn_neon_on() && c->ssm_state_dim == 128) {
            const float *co0 = j->co, *co1 = j->co + j->co_stride;
            gdn_head_t2(j->m, j->L, h,
                        co0, co0 + j->qk_dim, co0 + 2 * j->qk_dim, j->qz + j->z_off,
                        j->beta[h], j->gate[h], j->out,
                        co1, co1 + j->qk_dim, co1 + 2 * j->qk_dim, j->qz + j->qz_stride + j->z_off,
                        j->beta[c->ssm_dt_rank + h], j->gate[c->ssm_dt_rank + h], j->out + j->out_stride,
                        (j->ckpt && j->ck_rows >= 1) ? j->ckpt + (size_t)h * dd : NULL);
            continue;
        }
        for (int t = 0; t < j->T; t++) {
            const float *co = j->co + (size_t)t * j->co_stride;
            gdn_head(j->m, j->L, h, co, co + j->qk_dim, co + 2 * j->qk_dim,
                     j->qz + (size_t)t * j->qz_stride + j->z_off,
                     j->beta[(size_t)t * c->ssm_dt_rank + h],
                     j->gate[(size_t)t * c->ssm_dt_rank + h],
                     j->out + (size_t)t * j->out_stride);
            if (j->ckpt && t < j->ck_rows)
                memcpy(j->ckpt + (size_t)t * j->ck_stride + (size_t)h * dd,
                       j->L->ssm_state + (size_t)h * dd, dd * sizeof(float));
        }
    }
}

/* ---------- GDN prefill on the Hexagon CDSP (FOLD8_NPU_GDN=1) ----------
 * (default on since 2026-12-23; =0 keeps GDN on the CPU)
 * DSP conv1d+SiLU+L2norm + HMX chunked-WY recurrence (src/npu_gdn.c,
 * tools/htp/hmx_gdn_skel.c) for batched GDN with T >= FOLD8_NPU_GDN_MINT and
 * no speculative checkpoint. The DSP block becomes the authoritative state
 * (L->ngl_live); gdn_sync() copies it back before any CPU use. */
static int gdn_npu_lost;   /* the DSP session died: CPU from here on */
static int gdn_npu_on(void) {
    static int v = -1;
    if (gdn_npu_lost) return 0;
    if (v < 0) v = q4_env_flag("FOLD8_NPU_GDN", 1);
    return v;
}
/* The rest of a prompt batch on the NPU too, from this many tokens on (0 = FOLD8_NPU_MM=0: no) */
static int npu_mm_mint(void) {
    static int v = -1;
    if (v < 0) v = q4_env_flag("FOLD8_NPU_MM", 1) ? q4_env_int("FOLD8_NPU_MM_MINT", 16) : 0;
    return v;
}
static int gdn_npu_mint(void) {
    static int v = -1;
    if (v < 0) { v = q4_env_int("FOLD8_NPU_GDN_MINT", 16); if (v < 1) v = 1; }
    return v;
}
static void gdn_sync(q4_layer *L) {
    L->ngl_zero = 0;   /* callers are about to use (and change) the fp32 state */
    if (L->ngl_live) {
        npu_gdn_store(L->ngl, L->ssm_state, L->conv_state);
        L->ngl_live = 0;
    }
}
static void gdn_sync_all(qwen4_model *m) {
    for (int il = 0; il < m->c.n_layer; il++)
        if (m->L[il].is_recr) gdn_sync(&m->L[il]);
}
/* 1 if the DSP path is usable (lazy init on first call) */
static int gdn_npu_setup(qwen4_model *m) {
    static int st = 0;   /* 0 untried, 1 ok, -1 failed */
    if (st) return st > 0;
    st = -1;
    q4_cfg *c = &m->c;
    if (c->ssm_n_group != 16 || c->ssm_dt_rank != 32 || c->ssm_state_dim != 128 ||
        c->ssm_conv_kernel != 4) {
        fprintf(stderr, "npu gdn: unsupported GDN shape, staying on the CPU\n");
        return 0;
    }
    struct timespec su_t; clock_gettime(CLOCK_MONOTONIC, &su_t);
    double su0 = su_t.tv_sec + su_t.tv_nsec * 1e-9;
    int n = 0;
    for (int il = 0; il < c->n_layer; il++) n += m->L[il].is_recr;
    const int mm = npu_mm_mint() > 0;   /* src/npu_mm.c */
    if (npu_gdn_init(n, mm ? npu_mm_arena() : 0)) { fprintf(stderr, "npu gdn: DSP unavailable, staying on the CPU\n"); return 0; }
    for (int il = 0; il < c->n_layer; il++) {
        q4_layer *L = &m->L[il];
        if (!L->is_recr) continue;
        if (L->ssm_conv1d->type != 0 || L->ssm_norm->type != 0) {
            fprintf(stderr, "npu gdn: conv/norm weights not f32, staying on the CPU\n");
            return 0;
        }
        L->ngl = npu_gdn_layer_new((const float *)L->ssm_conv1d->data, (const float *)L->ssm_norm->data);
        if (!L->ngl) return 0;
    }
    fprintf(stderr, "npu gdn: DSP GDN prefill on for %d layers (T >= %d), setup %.0f ms\n", n, gdn_npu_mint(),
            ((clock_gettime(CLOCK_MONOTONIC, &su_t), su_t.tv_sec + su_t.tv_nsec * 1e-9) - su0) * 1e3);
    if (mm) npu_mm_init();
    st = 1;
    return 1;
}
static int gconv_v_on(void);
static void gdn_layer(qwen4_model *m, q4_layer *L, const float *x, float *out) {
    gdn_sync(L);
    q4_cfg *c = &m->c;
    int qk_dim = c->ssm_n_group * c->ssm_state_dim;       /* 16 * 128 = 2048 */
    int v_dim  = c->ssm_dt_rank * c->ssm_state_dim;       /* 32 * 128 = 4096 */
    int qkv_n  = 2 * qk_dim + v_dim;                      /* 8192 */
    dense_mv gj[2] = {
        { L->gq_qkvz, L->qkvz->type, L->qkvz->data, c->n_embd,
          (uint64_t)qkv_n + (uint64_t)v_dim, x, m->qkvz },
        { L->gq_ssm_beta_alpha, L->ssm_beta_alpha->type,
          L->ssm_beta_alpha->data, c->n_embd,
          (uint64_t)2 * c->ssm_dt_rank, x, m->ba },
    };
    matvec_gpu_batch(m, 2, gj);
    float *z = m->qkvz + qkv_n;

    const float *cw = (const float *)L->ssm_conv1d->data; /* [channel][tap] */
    int hist = c->ssm_conv_kernel - 1;
    if (c->ssm_conv_kernel == 4 && hist == 3 && gconv_v_on() && (qkv_n % 4) == 0) {
        float *cs = L->conv_state;
        for (int ch = 0; ch < qkv_n; ch += 4) {
            float32x4x4_t W = vld4q_f32(cw + (size_t)ch * 4);
            float32x4_t h0 = vld1q_f32(cs + ch), h1 = vld1q_f32(cs + qkv_n + ch),
                        h2 = vld1q_f32(cs + 2 * (size_t)qkv_n + ch);
            float32x4_t xv = vld1q_f32(m->qkvz + ch);
            float32x4_t sum = vfmaq_f32(vdupq_n_f32(0.0f), W.val[0], h0);
            sum = vfmaq_f32(sum, W.val[1], h1);
            sum = vfmaq_f32(sum, W.val[2], h2);
            sum = vfmaq_f32(sum, W.val[3], xv);
            if (vsig_on()) {
                vst1q_f32(m->conv_out + ch, vmulq_f32(sum, vsigmoid4(sum)));
            } else {
                float sv[4]; vst1q_f32(sv, sum);
                m->conv_out[ch + 0] = silu_f(sv[0]); m->conv_out[ch + 1] = silu_f(sv[1]);
                m->conv_out[ch + 2] = silu_f(sv[2]); m->conv_out[ch + 3] = silu_f(sv[3]);
            }
            vst1q_f32(cs + ch, h1);
            vst1q_f32(cs + qkv_n + ch, h2);
            vst1q_f32(cs + 2 * (size_t)qkv_n + ch, xv);
        }
    } else {
        for (int ch = 0; ch < qkv_n; ch++) {
            float sum = 0.0f;
            for (int k = 0; k < hist; k++)
                sum += cw[(size_t)ch * c->ssm_conv_kernel + k] *
                       L->conv_state[(size_t)k * qkv_n + ch];
            sum += cw[(size_t)ch * c->ssm_conv_kernel + hist] * m->qkvz[ch];
            m->conv_out[ch] = silu_f(sum);
        }
        memmove(L->conv_state, L->conv_state + qkv_n, (size_t)(hist - 1) * qkv_n * sizeof(float));
        memcpy(L->conv_state + (size_t)(hist - 1) * qkv_n, m->qkvz, (size_t)qkv_n * sizeof(float));
    }

    float *q = m->conv_out;
    float *k = m->conv_out + qk_dim;
    float *v = m->conv_out + 2 * qk_dim;
    int nk = c->ssm_n_group;   /* 16 */
    for (int h = 0; h < nk; h++) {
        float *qh = q + (size_t)h * c->ssm_state_dim;
        float ss = c->rms_eps;
        for (int i = 0; i < c->ssm_state_dim; i++) ss += qh[i] * qh[i];
        float inv = 1.0f / sqrtf(ss);
        for (int i = 0; i < c->ssm_state_dim; i++) qh[i] *= inv;
    }
    for (int h = 0; h < nk; h++) {
        float *kh = k + (size_t)h * c->ssm_state_dim;
        float ss = c->rms_eps;
        for (int i = 0; i < c->ssm_state_dim; i++) ss += kh[i] * kh[i];
        float inv = 1.0f / sqrtf(ss);
        for (int i = 0; i < c->ssm_state_dim; i++) kh[i] *= inv;
    }

    float beta[32], gate[32];
    const float *ssm_a = (const float *)L->ssm_a->data;
    const float *dt = (const float *)L->ssm_dt->data;
    for (int h = 0; h < c->ssm_dt_rank; h++) {
        beta[h] = sigmoid_f(m->ba[h]);
        gate[h] = ssm_a[h] * softplus_f(m->ba[c->ssm_dt_rank + h] + dt[h]);
    }
    gdn_job j = { m, L, q, k, v, z, beta, gate, m->ssm_final };
    if (m->pool && pool_size(m->pool) > 1) pool_run(m->pool, gdn_worker, &j, c->ssm_dt_rank);
    else gdn_worker(&j, 0, 1, c->ssm_dt_rank);
    matvec_gpu(m, L->gq_ssm_out, L->ssm_out->type, L->ssm_out->data, (uint64_t)v_dim, c->n_embd,
               m->ssm_final, out);
}

/* ---------- QSA dense attention ---------- */

typedef struct {
    qwen4_model *m;
    q4_layer *L;
    int pos;
    float *q, *gate, *k, *v, *out;
} attn_job;

static void attn_worker(void *arg, int tid, int nt, int n) {
    attn_job *j = (attn_job *)arg;
    qwen4_model *m = j->m;
    q4_cfg *c = &m->c;
    int r0 = n * tid / nt;
    int r1 = n * (tid + 1) / nt;
    int slot = j->L->full_slot;
    const float scale = 1.0f / sqrtf((float)c->head_dim);
    int group = c->n_head / c->n_head_kv;
    for (int h = r0; h < r1; h++) {
        int kvh = h / group;
        const float *qh = j->q + (size_t)h * c->head_dim;
        float *scores = m->att_scores + (size_t)h * c->n_ctx;
        float mx = -FLT_MAX;
        if (m->kv_type == Q4_KV_F32) {
            const float *kvk_f = (const float *)m->kv_k;
            for (int t = 0; t <= j->pos; t++) {
                const float *kt = kvk_f +
                    (((size_t)slot * c->n_ctx + t) * c->n_head_kv + kvh) * c->head_dim;
                float s = dot_f32(qh, kt, c->head_dim) * scale;
                scores[t] = s;
                if (s > mx) mx = s;
            }
        } else {
            size_t rb = m->kv_row_bytes;
            size_t pstr = (size_t)c->n_head_kv * rb;
            const uint8_t *kb = m->kv_k + (size_t)slot * c->n_ctx * pstr + (size_t)kvh * rb;
            float tmp[256];
            for (int t = 0; t <= j->pos; t++) {
                q4_kv_dequant_vec(m->kv_type, kb + (size_t)t * pstr, tmp, c->head_dim);
                float s = dot_f32(qh, tmp, c->head_dim) * scale;
                scores[t] = s;
                if (s > mx) mx = s;
            }
        }
        float32x4_t vsum = vdupq_n_f32(0.0f), vmx = vdupq_n_f32(mx);
        int t = 0;
        const int npos = j->pos + 1;
        for (; t + 4 <= npos; t += 4) {
            float32x4_t e = vexpf4(vsubq_f32(vld1q_f32(scores + t), vmx));
            vst1q_f32(scores + t, e);
            vsum = vaddq_f32(vsum, e);
        }
        float sum = vaddvq_f32(vsum);
        for (; t < npos; t++) {
            float e = expf(scores[t] - mx);
            scores[t] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        float acc[256];
        memset(acc, 0, (size_t)c->head_dim * sizeof(float));
        if (m->kv_type == Q4_KV_F32) {
            const float *kvv_f = (const float *)m->kv_v;
            for (int ti = 0; ti <= j->pos; ti++) {
                float w = scores[ti] * inv;
                const float *vt = kvv_f +
                    (((size_t)slot * c->n_ctx + ti) * c->n_head_kv + kvh) * c->head_dim;
                int i = 0;
                for (; i + 4 <= c->head_dim; i += 4)
                    vst1q_f32(acc + i, vfmaq_n_f32(vld1q_f32(acc + i), vld1q_f32(vt + i), w));
                for (; i < c->head_dim; i++) acc[i] += w * vt[i];
            }
        } else {
            size_t rb = m->kv_row_bytes;
            size_t pstr = (size_t)c->n_head_kv * rb;
            const uint8_t *vb = m->kv_v + (size_t)slot * c->n_ctx * pstr + (size_t)kvh * rb;
            float tmp[256];
            for (int ti = 0; ti <= j->pos; ti++) {
                float w = scores[ti] * inv;
                q4_kv_dequant_vec(m->kv_type, vb + (size_t)ti * pstr, tmp, c->head_dim);
                int i = 0;
                for (; i + 4 <= c->head_dim; i += 4)
                    vst1q_f32(acc + i, vfmaq_n_f32(vld1q_f32(acc + i), vld1q_f32(tmp + i), w));
                for (; i < c->head_dim; i++) acc[i] += w * tmp[i];
            }
        }
        const float *gh = j->gate + (size_t)h * c->head_dim;
        float *o = j->out + (size_t)h * c->head_dim;
        int i = 0;
        if (vsig_on()) {
            for (; i + 4 <= c->head_dim; i += 4)
                vst1q_f32(o + i, vmulq_f32(vld1q_f32(acc + i), vsigmoid4(vld1q_f32(gh + i))));
        }
        for (; i < c->head_dim; i++) o[i] = acc[i] * sigmoid_f(gh[i]);
    }
}

static int attn_split_ok(const q4_cfg *c, int T);
static void attn_split_t1(qwen4_model *m, q4_layer *L, int pos, float *q, float *gate, float *out);
static int qs_first_sparse(const qwen4_model *m);
static void qs_store_keys(qwen4_model *m, q4_layer *L, const int *pos, int T, const float *x);
static void qs_attention(qwen4_model *m, q4_layer *L, int pos0, int T, const float *x,
                         const float *q, const float *gate, float *out);
static void qsa_layer(qwen4_model *m, q4_layer *L, int pos, const float *x, float *out) {
    q4_cfg *c = &m->c;
    dense_mv qj[3] = {
        { L->gq_attn_q, L->attn_q->type, L->attn_q->data, c->n_embd,
          (uint64_t)c->n_head * c->head_dim * 2, x, m->qfull },
        { L->gq_attn_k, L->attn_k->type, L->attn_k->data, c->n_embd,
          (uint64_t)c->n_head_kv * c->head_dim, x, m->kbuf },
        { L->gq_attn_v, L->attn_v->type, L->attn_v->data, c->n_embd,
          (uint64_t)c->n_head_kv * c->head_dim, x, m->vbuf },
    };
    matvec_gpu_batch(m, 3, qj);

    for (int h = 0; h < c->n_head; h++) {
        float *q = m->qbuf + (size_t)h * c->head_dim;
        float *g = m->qgate + (size_t)h * c->head_dim;
        memcpy(q, m->qfull + (size_t)h * c->head_dim * 2, (size_t)c->head_dim * sizeof(float));
        memcpy(g, m->qfull + (size_t)h * c->head_dim * 2 + c->head_dim,
               (size_t)c->head_dim * sizeof(float));
        rmsnorm_f(q, (const float *)L->attn_q_norm->data, q, c->head_dim, c->rms_eps);
        rope_vec(m, q, pos);
    }
    for (int h = 0; h < c->n_head_kv; h++) {
        float *k = m->kbuf + (size_t)h * c->head_dim;
        rmsnorm_f(k, (const float *)L->attn_k_norm->data, k, c->head_dim, c->rms_eps);
        rope_vec(m, k, pos);
    }
    int slot = L->full_slot;
    size_t rb = m->kv_row_bytes;
    size_t pstr = (size_t)c->n_head_kv * rb;
    uint8_t *kc = m->kv_k + ((size_t)slot * c->n_ctx + (size_t)pos) * pstr;
    uint8_t *vc = m->kv_v + ((size_t)slot * c->n_ctx + (size_t)pos) * pstr;
    for (int h = 0; h < c->n_head_kv; h++) {
        q4_kv_quant_vec(m->kv_type, kc + (size_t)h * rb,
                        m->kbuf + (size_t)h * c->head_dim, c->head_dim);
        q4_kv_quant_vec(m->kv_type, vc + (size_t)h * rb,
                        m->vbuf + (size_t)h * c->head_dim, c->head_dim);
    }

    if (pos >= m->kv_hi) m->kv_hi = pos + 1;
    if (m->idx_on) qs_store_keys(m, L, &pos, 1, x);
    if (pos >= qs_first_sparse(m)) {
        qs_attention(m, L, pos, 1, x, m->qbuf, m->qgate, m->att_out);
    } else if (attn_split_ok(c, 1)) {   /* same per-token math as the T<=8 batched verify */
        attn_split_t1(m, L, pos, m->qbuf, m->qgate, m->att_out);
    } else {
        attn_job j = { m, L, pos, m->qbuf, m->qgate, m->kbuf, m->vbuf, m->att_out };
        if (m->pool && pool_size(m->pool) > 1) pool_run(m->pool, attn_worker, &j, c->n_head);
        else attn_worker(&j, 0, 1, c->n_head);
    }

    matvec_gpu(m, L->gq_attn_out, L->attn_output->type, L->attn_output->data,
               (uint64_t)c->n_head * c->head_dim, c->n_embd, m->att_out, out);
}

/* ---------- MoE ---------- */

/* 4b-2 hit-first batched dispatch: per-slot scratch for the hit batches
 * (gate/up -> silu -> down), 8 experts x (2*1408 + 2048) floats. Sized
 * for Qwen4 decode shapes; moe_ffn falls back to the sequential loop when
 * dims exceed the caps. */
#define Q4_B2_DIM 2048
#define Q4_B2_NFF 1408
#define Q4_B2_MAX 8

/* ---- batched routed-expert prefill (2026-12-18) ----
 * The per-expert loop issued 3 pool dispatches (gate, up, down) plus a
 * serial SiLU per active expert: ~200 experts x 40 layers x 3 = ~24k
 * barriers per 128-token prefill, most of them for 1-4 tokens of work.
 * Batched: gather every active expert first, then ONE dispatch computes all
 * gate+up rows and the SiLU product, and ONE computes all down rows. Units
 * (expert, row chunk) are taken from an atomic counter, so experts with
 * more tokens do not stall a static split.
 * Bit-identical to the per-expert loop: each (row, token) runs the same
 * kernel it did there - g == 1 is matmul -> matvec -> q4_dot_row (valid
 * while none of matvec's opt-in fast paths applies; moe_batch_ok checks),
 * g >= 2 is mm_row - and the outputs land in the same eg_* slots.
 * Expert cache (FOLD8_EXPERT_CACHE_MB): hot experts are served from RAM and
 * PINNED for the layer, so nothing can evict them while units are pending;
 * cold experts compute from the mapping, with MADV_WILLNEED issued for all
 * of them up front so UFS reads stream while the hot (cached) experts
 * compute first. Misses are inserted only after compute and unpinning
 * (none when ec_no_pf_insert), so no served pointer ever goes stale. The
 * cache holds byte copies, so results are identical either way.
 * FOLD8_MOE_BATCH=0 restores the per-expert loop. */
static void mm_row(uint32_t type, const uint8_t *p, uint64_t n_in, uint64_t n_out,
                   const float *A, const int *idx, int T, float *C, uint64_t r, float *ws);

typedef struct {
    const uint8_t *gw, *uw, *dw;
    int pos, g;
    int e, hit;              /* expert id; 1 = served from the RAM cache (pinned) */
} moe_ex;

typedef struct {
    const moe_ex *ex;
    int nex;
    uint32_t gt, ut, dt;
    size_t grb, urb, drb;
    uint64_t n_embd, n_ff;
    const float *x;          /* [T][n_embd] layer input */
    const int *tok;          /* [pos] token of each slot (eg_tok) */
    float *gate, *up, *hid, *down;
    float *scratch; int scratch_stride;
    int chunk;               /* rows per unit */
    int upe;                 /* units per expert */
    _Atomic int next;
    /* SMMLA hl experts (FOLD8_IQ1_INT8=3): hl=1 hi/lo, hl=2 int8 (FOLD8_EXP_I8=1) */
    int hl;
    const int8_t *xhl; const int8_t *xi8p; const float *xdy, *xbs;
    int8_t *hhl; float *hdy, *hbs;
    /* SME experts (FOLD8_SME_MOE): ex[k] with g >= sme_min get f16-packed
     * activations (sap/ssa for gate/up, sdp/sds for down); NULL = not SME */
    int sme_min;
    uint16_t **sap, **sdp; float **ssa, **sds;
    int npu_T, npu_x;        /* experts on the NPU: tokens of the batch (0 = no), x converted */
} moe_job;

/* rows [r0, r1) of a quantized matrix times packed activations via SME:
 * C[t*ldc + r] for t < T. Thread-local f32/f16 panel buffers. */
static int sme_fused_on(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("FOLD8_SME_FUSED"); v = e && *e ? atoi(e) != 0 : 1; }
    return v;
}
static _Atomic uint64_t smr_ns[3];   /* dequant, pack, gemm (FOLD8_SMR_PROF) */
static int smr_prof = -1;
static inline uint64_t smr_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }
static void sme_rows(uint32_t type, const uint8_t *w, size_t rb, uint64_t r0, uint64_t r1,
                     int K, const uint16_t *ap, const float *sa, int T, float *C, size_t ldc) {
    if (smr_prof < 0) smr_prof = getenv("FOLD8_SMR_PROF") != NULL;
    static __thread float *wf; static __thread uint16_t *wp; static __thread size_t cap;
    size_t need = (size_t)32 * (size_t)K;
    if (cap < need) {
        free(wf); free(wp);
        wf = (float *)malloc(need * sizeof(float));
        wp = (uint16_t *)malloc(need * sizeof(uint16_t));
        cap = wf && wp ? need : 0;
        if (!cap) abort();
    }
    for (uint64_t p0 = r0; p0 < r1; p0 += 32) {
        int nr = r1 - p0 < 32 ? (int)(r1 - p0) : 32;
        uint64_t a0 = smr_prof ? smr_now() : 0, a1, a2;
        float sw[32];
        if (sme_fused_on() &&
            q4_pack16_f16(type, w + (size_t)p0 * rb, rb, nr < 16 ? nr : 16, K, (uint32_t *)wp, sw)) {
            /* fused dequant -> f16 panel, bit-identical (tools/test_pack16.c) */
            if (nr > 16)
                q4_pack16_f16(type, w + (size_t)(p0 + 16) * rb, rb, nr - 16, K,
                              (uint32_t *)wp + (size_t)(K / 2) * 16, sw + 16);
            else
                for (int r = 16; r < 32; r++) sw[r] = 0;
            a1 = a2 = smr_prof ? smr_now() : 0;
        } else {
            for (int r = 0; r < nr; r++)
                q4_dequant_row(type, w + (size_t)(p0 + r) * rb, wf + (size_t)r * K, (uint64_t)K);
            a1 = smr_prof ? smr_now() : 0;
            sme_pack_w(wf, nr, K, wp, sw);
            a2 = smr_prof ? smr_now() : 0;
        }
        sme_gemm_panel(ap, sa, T, K, wp, sw, nr, C, ldc, (size_t)p0);
        if (smr_prof) {
            uint64_t a3 = smr_now();
            atomic_fetch_add_explicit(&smr_ns[0], a1 - a0, memory_order_relaxed);
            atomic_fetch_add_explicit(&smr_ns[1], a2 - a1, memory_order_relaxed);
            atomic_fetch_add_explicit(&smr_ns[2], a3 - a2, memory_order_relaxed);
        }
    }
}

typedef void (*hl2_fn)(const uint8_t *, const uint8_t *, const int8_t *,
                       const float *, const float *, uint64_t, float *);
static hl2_fn hl2_for(uint32_t t) {
    return t == Q4_T_IQ1_S ? q4_dot_2row_iq1_s_hl :
           (t == Q4_T_IQ1_M && iq1m_hl_on()) ? q4_dot_2row_iq1_m_hl :
           t == Q4_T_IQ2_XXS ? q4_dot_2row_iq2_xxs_hl :
           t == Q4_T_IQ2_XS ? q4_dot_2row_iq2_xs_hl : NULL;
}

/* rows [r0, r1) of one expert matrix against g token vectors (hl layout),
 * pairs of rows per call; out[t*ldo + r] */
typedef void (*hl2mt_fn)(const uint8_t *, const uint8_t *, const int8_t *const *,
                         const float *const *, const float *const *, uint64_t, int, float *);
static hl2mt_fn hl2mt_for(hl2_fn k2) {
    return k2 == q4_dot_2row_iq1_s_hl ? q4_dot_2row_iq1_s_hl_mt :
           k2 == q4_dot_2row_iq1_m_hl ? q4_dot_2row_iq1_m_hl_mt :
           k2 == q4_dot_2row_iq2_xxs_hl ? q4_dot_2row_iq2_xxs_hl_mt :
           k2 == q4_dot_2row_iq2_xs_hl ? q4_dot_2row_iq2_xs_hl_mt : NULL;
}
static void hl_rows(hl2_fn k2, const uint8_t *w, size_t rb, uint64_t r0, uint64_t r1,
                    uint64_t n_in, const int8_t *xhl, const float *dy, const float *bs,
                    const int *tk, int g, float *out, uint64_t ldo) {
    uint64_t nb = n_in / 32;
    hl2mt_fn kmt = g > 1 ? hl2mt_for(k2) : NULL;
    if (kmt) {
        /* multi-token: weight operands built once per row pair per block
         * for up to 4 tokens (bit-identical per token) */
        for (uint64_t r = r0; r < r1; r += 2) {
            const uint8_t *w0 = w + r * rb;
            const uint8_t *w1 = r + 1 < r1 ? w0 + rb : w0;
            if (r + 3 < r1) {
                __builtin_prefetch(w0 + 2 * rb, 0, 0);
                __builtin_prefetch(w1 + 2 * rb, 0, 0);
            }
            for (int t0 = 0; t0 < g; t0 += 4) {
                int nt = g - t0 < 4 ? g - t0 : 4;
                const int8_t *xs[4]; const float *dys[4], *bss[4];
                for (int t = 0; t < nt; t++) {
                    int ti = tk ? tk[t0 + t] : t0 + t;
                    xs[t] = xhl + (size_t)ti * 2 * n_in;
                    dys[t] = dy + (size_t)ti * nb;
                    bss[t] = bs + (size_t)ti * nb;
                }
                float o[8];
                kmt(w0, w1, xs, dys, bss, n_in, nt, o);
                for (int t = 0; t < nt; t++) {
                    out[(size_t)(t0 + t) * ldo + r] = o[2 * t];
                    if (r + 1 < r1) out[(size_t)(t0 + t) * ldo + r + 1] = o[2 * t + 1];
                }
            }
        }
        return;
    }
    hl4_fn k4 = (g == 1 && iq_4row_on() && k2 == q4_dot_2row_iq2_xs_hl)
        ? q4_dot_4row_iq2_xs_hl : NULL;
    uint64_t r = r0;
    if (k4) {
        int ti = tk ? tk[0] : 0;
        const int8_t *xt = xhl + (size_t)ti * 2 * n_in;
        const float *dt = dy + (size_t)ti * nb;
        const float *bt = bs + (size_t)ti * nb;
        for (; r + 3 < r1; r += 4) {
            const uint8_t *w0 = w + r * rb;
            const uint8_t *w1 = w0 + rb;
            const uint8_t *w2 = w0 + 2 * rb;
            const uint8_t *w3 = w0 + 3 * rb;
            if (r + 7 < r1) {
                __builtin_prefetch(w0 + 4 * rb, 0, 0);
                __builtin_prefetch(w1 + 4 * rb, 0, 0);
                __builtin_prefetch(w2 + 4 * rb, 0, 0);
                __builtin_prefetch(w3 + 4 * rb, 0, 0);
            }
            k4(w0, w1, w2, w3, xt, dt, bt, n_in, out + r);
        }
    }
    for (; r < r1; r += 2) {
        const uint8_t *w0 = w + r * rb;
        const uint8_t *w1 = r + 1 < r1 ? w0 + rb : w0;
        if (!k4 && r + 3 < r1) {
            __builtin_prefetch(w0 + 2 * rb, 0, 0);
            __builtin_prefetch(w1 + 2 * rb, 0, 0);
        }
        for (int t = 0; t < g; t++) {
            int ti = tk ? tk[t] : t;
            float o[2];
            k2(w0, w1, xhl + (size_t)ti * 2 * n_in, dy + (size_t)ti * nb,
               bs + (size_t)ti * nb, n_in, o);
            out[(size_t)t * ldo + r] = o[0];
            if (r + 1 < r1) out[(size_t)t * ldo + r + 1] = o[1];
        }
    }
}

static int hl_ok(uint32_t t) {
    return hl2_for(t) != NULL || q4_is_extra_hl(t);
}
static void hl_rows_t(uint32_t type, const uint8_t *w, size_t rb, uint64_t r0, uint64_t r1,
                      uint64_t n_in, const int8_t *xhl, const float *dy, const float *bs,
                      const int *tk, int g, float *out, uint64_t ldo) {
    hl2_fn k2 = hl2_for(type);
    if (k2) {
        hl_rows(k2, w, rb, r0, r1, n_in, xhl, dy, bs, tk, g, out, ldo);
        return;
    }
    q4_hl_mt_fn kmt = q4_hl_mt_for(type);
    uint64_t nb = n_in / 32;
    for (uint64_t r = r0; r < r1; r += 2) {
        const uint8_t *w0 = w + r * rb;
        const uint8_t *w1 = r + 1 < r1 ? w0 + rb : w0;
        if (r + 3 < r1) {
            __builtin_prefetch(w0 + 2 * rb, 0, 0);
            __builtin_prefetch(w1 + 2 * rb, 0, 0);
        }
        for (int t0 = 0; t0 < g; t0 += 4) {
            int nt = g - t0 < 4 ? g - t0 : 4;
            const int8_t *xs[4]; const float *dys[4], *bss[4];
            for (int t = 0; t < nt; t++) {
                int ti = tk ? tk[t0 + t] : t0 + t;
                xs[t] = xhl + (size_t)ti * 2 * n_in;
                dys[t] = dy + (size_t)ti * nb;
                bss[t] = bs + (size_t)ti * nb;
            }
            float o[8];
            kmt(w0, w1, xs, dys, bss, n_in, nt, o);
            for (int t = 0; t < nt; t++) {
                out[(size_t)(t0 + t) * ldo + r] = o[2 * t];
                if (r + 1 < r1) out[(size_t)(t0 + t) * ldo + r + 1] = o[2 * t + 1];
            }
        }
    }
}

static void i8_rows(uint32_t type, const uint8_t *w, size_t rb, uint64_t r0, uint64_t r1,
                    uint64_t n_in, const int8_t *xq, const int8_t *xi8p,
                    const float *dy, const float *bs, const int *tk, int g,
                    float *out, uint64_t ldo) {
    uint64_t nb = n_in / 32;
    if (g == 2 && ((!tk && xq) || (tk && tk[0] == 0 && tk[1] == 1 && xi8p))) {
        const int8_t *xi = tk ? xi8p : xq;
        const float *dy0 = tk ? dy : dy;
        const float *dy1 = dy + nb;
        const float *bs0 = tk ? bs : bs;
        const float *bs1 = bs + nb;
        for (uint64_t r = r0; r < r1; r += 2) {
            const uint8_t *w0 = w + r * rb;
            const uint8_t *w1 = r + 1 < r1 ? w0 + rb : w0;
            float o[4];
            if (type == Q4_T_IQ1_S) q4_dot_2row_iq1_s_i8x2(w0, w1, xi, dy0, dy1, bs0, bs1, n_in, o);
            else if (type == Q4_T_IQ1_M) q4_dot_2row_iq1_m_i8x2(w0, w1, xi, dy0, dy1, n_in, o);
            else if (type == Q4_T_IQ2_XXS) q4_dot_2row_iq2_xxs_i8x2(w0, w1, xi, dy0, dy1, n_in, o);
            else q4_dot_2row_iq2_xs_i8x2(w0, w1, xi, dy0, dy1, n_in, o);
            out[r] = o[0];
            out[ldo + r] = o[2];
            if (r + 1 < r1) {
                out[r + 1] = o[1];
                out[ldo + r + 1] = o[3];
            }
        }
        return;
    }
    void (*k1)(const uint8_t *, const uint8_t *, const int8_t *,
               const float *, const float *, uint64_t, float *) =
        type == Q4_T_IQ1_S ? q4_dot_2row_iq1_s_i8 :
        type == Q4_T_IQ1_M ? q4_dot_2row_iq1_m_i8 :
        type == Q4_T_IQ2_XXS ? q4_dot_2row_iq2_xxs_i8 : q4_dot_2row_iq2_xs_i8;
    for (uint64_t r = r0; r < r1; r += 2) {
        const uint8_t *w0 = w + r * rb;
        const uint8_t *w1 = r + 1 < r1 ? w0 + rb : w0;
        for (int t = 0; t < g; t++) {
            int ti = tk ? tk[t] : t;
            float o[2];
            k1(w0, w1, xq + (size_t)ti * n_in, dy + (size_t)ti * nb,
               bs + (size_t)ti * nb, n_in, o);
            out[(size_t)t * ldo + r] = o[0];
            if (r + 1 < r1) out[(size_t)t * ldo + r + 1] = o[1];
        }
    }
}

static void moe_gu_worker(void *arg, int tid, int nt, int n) {
    moe_job *j = (moe_job *)arg; (void)nt;
    float *ws = j->scratch + (size_t)tid * j->scratch_stride;
    for (;;) {
        int u = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed);
        if (u >= n) break;
        const moe_ex *e = &j->ex[u / j->upe];
        uint64_t r0 = (uint64_t)(u % j->upe) * j->chunk, r1 = r0 + j->chunk;
        if (r1 > j->n_ff) r1 = j->n_ff;
        const int *tk = j->tok + e->pos;
        float *G = j->gate + (size_t)e->pos * j->n_ff, *U = j->up + (size_t)e->pos * j->n_ff;
        if (j->sme_min && j->sap && j->sap[u / j->upe]) {
            int k = u / j->upe;
            sme_rows(j->gt, e->gw, j->grb, r0, r1, (int)j->n_embd, j->sap[k], j->ssa[k], e->g, G, j->n_ff);
            sme_rows(j->ut, e->uw, j->urb, r0, r1, (int)j->n_embd, j->sap[k], j->ssa[k], e->g, U, j->n_ff);
            float *H = j->hid + (size_t)e->pos * j->n_ff;
            for (int t = 0; t < e->g; t++)
                swiglu_vec(H + (size_t)t * j->n_ff + r0, G + (size_t)t * j->n_ff + r0,
                           U + (size_t)t * j->n_ff + r0, (int)(r1 - r0));
            continue;
        }
        if (j->hl) {
            if (j->hl == 2) {
                i8_rows(j->gt, e->gw, j->grb, r0, r1, j->n_embd, j->xhl, j->xi8p, j->xdy, j->xbs, tk, e->g, G, j->n_ff);
                i8_rows(j->ut, e->uw, j->urb, r0, r1, j->n_embd, j->xhl, j->xi8p, j->xdy, j->xbs, tk, e->g, U, j->n_ff);
            } else {
                hl_rows_t(j->gt, e->gw, j->grb, r0, r1, j->n_embd, j->xhl, j->xdy,
                          j->xbs, tk, e->g, G, j->n_ff);
                hl_rows_t(j->ut, e->uw, j->urb, r0, r1, j->n_embd, j->xhl, j->xdy,
                          j->xbs, tk, e->g, U, j->n_ff);
            }
            float *H = j->hid + (size_t)e->pos * j->n_ff;
            for (int t = 0; t < e->g; t++)
                swiglu_vec(H + (size_t)t * j->n_ff + r0, G + (size_t)t * j->n_ff + r0,
                           U + (size_t)t * j->n_ff + r0, (int)(r1 - r0));
            continue;
        }
        for (uint64_t r = r0; r < r1; r++) {
            const uint8_t *gp = e->gw + r * j->grb, *up = e->uw + r * j->urb;
            if (e->g == 1) {
                const float *xr = j->x + (size_t)tk[0] * j->n_embd;
                G[r] = q4_dot_row(j->gt, gp, xr, j->n_embd);
                U[r] = q4_dot_row(j->ut, up, xr, j->n_embd);
            } else {
                mm_row(j->gt, gp, j->n_embd, j->n_ff, j->x, tk, e->g, G, r, ws);
                mm_row(j->ut, up, j->n_embd, j->n_ff, j->x, tk, e->g, U, r, ws);
            }
            float *H = j->hid + (size_t)e->pos * j->n_ff;
            for (int t = 0; t < e->g; t++) {
                size_t i = (size_t)t * j->n_ff + r;
                H[i] = silu_f(G[i]) * U[i];
            }
        }
    }
}

static void moe_down_worker(void *arg, int tid, int nt, int n) {
    moe_job *j = (moe_job *)arg; (void)nt;
    float *ws = j->scratch + (size_t)tid * j->scratch_stride;
    for (;;) {
        int u = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed);
        if (u >= n) break;
        const moe_ex *e = &j->ex[u / j->upe];
        uint64_t r0 = (uint64_t)(u % j->upe) * j->chunk, r1 = r0 + j->chunk;
        if (r1 > j->n_embd) r1 = j->n_embd;
        const float *H = j->hid + (size_t)e->pos * j->n_ff;
        float *D = j->down + (size_t)e->pos * j->n_embd;
        if (j->sme_min && j->sdp && j->sdp[u / j->upe]) {
            int k = u / j->upe;
            sme_rows(j->dt, e->dw, j->drb, r0, r1, (int)j->n_ff, j->sdp[k], j->sds[k], e->g, D, j->n_embd);
            continue;
        }
        if (j->hl) {
            uint64_t nb = j->n_ff / 32;
            if (j->hl == 2) {
                i8_rows(j->dt, e->dw, j->drb, r0, r1, j->n_ff,
                        j->hhl + (size_t)e->pos * j->n_ff, NULL,
                        j->hdy + (size_t)e->pos * nb, j->hbs + (size_t)e->pos * nb,
                        NULL, e->g, D, j->n_embd);
            } else {
                hl_rows_t(j->dt, e->dw, j->drb, r0, r1, j->n_ff,
                          j->hhl + (size_t)e->pos * 2 * j->n_ff, j->hdy + (size_t)e->pos * nb,
                          j->hbs + (size_t)e->pos * nb, NULL, e->g, D, j->n_embd);
            }
            continue;
        }
        for (uint64_t r = r0; r < r1; r++) {
            const uint8_t *dp = e->dw + r * j->drb;
            if (e->g == 1) D[r] = q4_dot_row(j->dt, dp, H, j->n_ff);
            else mm_row(j->dt, dp, j->n_ff, j->n_embd, H, NULL, e->g, D, r, ws);
        }
    }
}

/* matvec's opt-in fast paths that would change the g == 1 kernel. */
static int moe_type_plain(uint32_t t) {
    if (t == Q4_T_BF16 || t == Q4_T_Q8_0) return 0;
    if (t == Q4_T_IQ1_S && iq1_int8_on() && iq1_int8_mode() != 3) return 0;
    if ((t == Q4_T_Q4_K || t == Q4_T_Q5_K) && kq8_sdot_on()) return 0;
    return 1;
}
static int moe_batch_ok(qwen4_model *m, const q4_layer *L) {
    static int v = -1;
    if (v < 0) { const char *s = getenv("FOLD8_MOE_BATCH"); v = s ? strcmp(s, "0") != 0 : 1; }
    (void)m;
    return v && moe_type_plain(L->gate_exps->type) &&
           moe_type_plain(L->up_exps->type) && moe_type_plain(L->down_exps->type);
}

/* Routing (2026-12-19). probs = softmax(router) over n_expert. Picks
 * c->n_expert_used experts (FOLD8_MOE_TOPK, default the model's 8).
 * FOLD8_MOE_EQ4 (default 1 when top-k < 8; "Watch Your Norms" Eq. 4, as in
 * hexagon-qwen4-v75 --eq4): weights = p / sum(true top-8 p) instead of
 * renormalizing the kept k to 1. FOLD8_ROUTER_BIAS=<b> (default 0): selection
 * score log(p) + b for T1-resident, + b/2 for T2-resident experts; weights
 * stay the true probabilities (v75 --router-bias). Default config (k=8,
 * bias 0) is bit-identical to the previous selection loop. */
static long q4_route_swaps, q4_route_skips;
static void q4_route_report(void) {
    if (q4_route_swaps || q4_route_skips)
        fprintf(stderr, "route: %ld cache swaps, %ld cold skips\n", q4_route_swaps, q4_route_skips);
}
static float moe_router_bias(void) {
    static float v = -1.0f;
    if (v < 0.0f) { const char *s = getenv("FOLD8_ROUTER_BIAS"); v = s ? (float)atof(s) : 0.0f; if (v < 0.0f) v = 0.0f; }
    return v;
}
static int moe_eq4_on(void) {
    static int v = -1;
    if (v < 0) v = q4_env_flag("FOLD8_MOE_EQ4", 1);
    return v;
}
/* ACE-style adaptive expert skipping (2026-12-23, opt-in, changes output;
 * arXiv 2609.05228). FOLD8_MOE_SKIP=<tau>: a routed slot (never the top-1)
 * is skipped when c = max(pGSP, pRCR) < tau, where
 *   pGSP_k = p_k * A_gsp(e_k) / sum_j p_j * A_gsp(e_j)   (same for RCR)
 * over the slots still routed. Kept weights keep the full top-8
 * denominator (Eq. 4, FOLD8_MOE_SKIP_EQ4=1, default: TF KL 0.043 vs 0.098
 * at 21% skipped); FOLD8_MOE_SKIP_EQ4=0 renormalizes as the paper does.
 * FOLD8_MOE_SKIP_MIN (default 2) keeps at least that many slots.
 * A_gsp / A_rcr are static per-expert tables, layer-mean normalized, from
 * FOLD8_ACE_TABLE (built by FOLD8_ACE_BUILD=<path>, see ace_build). Without
 * a table the rule is router-share only (the paper's "Score" baseline).
 * A skipped slot duplicates the top-1 pick with weight 0; the batched and
 * the T=1 expert paths drop weight-0 slots, so nothing is computed or read. */
static float *ace_gsp, *ace_rcr; static int ace_nl, ace_ne;
static float ace_tau; static int ace_min = 2, ace_eq4;
static long ace_slots, ace_skips;
static void ace_report(void) {
    if (ace_slots)
        fprintf(stderr, "moe skip: %ld of %ld routed slots skipped (%.1f%%), tau %.3f, %s\n", ace_skips, ace_slots,
                100.0 * ace_skips / ace_slots, ace_tau, ace_gsp ? "ACE table" : "router share only");
}
static void matmul(qwen4_model *m, uint32_t type, const void *w, uint64_t n_in, uint64_t n_out,
                   const float *A, const int *idx, int T, float *C);
static float q4_silu_scalar(float v) { return v / (1.0f + expf(-v)); }

/* Offline table build: GSP via Hutchinson probes (z ~ N(0, I), x = Gamma z,
 * Gamma = mean |hc_ffn_norm| over the HC streams, R probes shared by all
 * experts of a layer): ||U G||_F^2 ~ sum_r ||U x_r||^2 etc.;
 * a_up = ||Gamma U|| ||D Gamma G||, a_gate = ||Gamma G|| ||D Gamma U||,
 * A_gsp = sqrt(a_up a_gate). RCR: q_e = centered router row, RMS-normalized
 * to rho = 0.5 rms(Gamma) (the HC gate mix averages sigmoid-gated streams),
 * A_rcr = ||f_e(q_e)|| / ||q_e||. Both divided by their layer mean. */
static int ace_build(qwen4_model *m, const char *path) {
    q4_cfg *c = &m->c;
    int nl = c->n_layer + (m->mtp_ok ? 1 : 0), ne = c->n_expert, d = c->n_embd, ff = c->n_ff_exp, R = q4_env_int("FOLD8_ACE_PROBES", 32);
    if (R < 4) R = 4;
    float *gsp = calloc((size_t)nl * ne, 4), *rcr = calloc((size_t)nl * ne, 4);
    float *X = malloc((size_t)(R + 1) * d * 4), *G = malloc((size_t)(R + 1) * ff * 4), *U = malloc((size_t)(R + 1) * ff * 4);
    float *H = malloc((size_t)(2 * R + 1) * ff * 4), *Y = malloc((size_t)(2 * R + 1) * d * 4);
    float *nw = malloc((size_t)c->hc * d * 4), *gam = malloc((size_t)d * 4), *rw = malloc((size_t)ne * d * 4), *mu = malloc((size_t)d * 4);
    if (!gsp || !rcr || !X || !G || !U || !H || !Y || !nw || !gam || !rw || !mu) return -1;
    struct timespec t0; clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int il = 0; il < nl; il++) {
        q4_layer *L = &m->L[il];
        q4_dequant_row(L->hc_ffn_norm->type, L->hc_ffn_norm->data, nw, (uint64_t)c->hc * d);
        double g2 = 0;
        for (int j = 0; j < d; j++) {
            float a = 0; for (int h = 0; h < c->hc; h++) a += fabsf(nw[(size_t)h * d + j]);
            gam[j] = a / c->hc; g2 += (double)gam[j] * gam[j];
        }
        float rho = 0.5f * (float)sqrt(g2 / d);
        uint64_t st = 0x9e3779b97f4a7c15ull;
        for (int r = 0; r < R; r++)
            for (int j = 0; j < d; j += 2) {   /* Box-Muller */
                st = st * 6364136223846793005ull + 1442695040888963407ull; double u1 = ((st >> 11) + 1.0) / 9007199254740993.0;
                st = st * 6364136223846793005ull + 1442695040888963407ull; double u2 = (st >> 11) / 9007199254740992.0;
                double rr = sqrt(-2.0 * log(u1));
                X[(size_t)r * d + j] = gam[j] * (float)(rr * cos(6.283185307179586 * u2));
                if (j + 1 < d) X[(size_t)r * d + j + 1] = gam[j + 1] * (float)(rr * sin(6.283185307179586 * u2));
            }
        size_t rrb = q4_row_bytes(L->ffn_gate_inp->type, d);
        for (int e = 0; e < ne; e++)
            q4_dequant_row(L->ffn_gate_inp->type, (const uint8_t *)L->ffn_gate_inp->data + (size_t)e * rrb, rw + (size_t)e * d, d);
        for (int j = 0; j < d; j++) { double a = 0; for (int e = 0; e < ne; e++) a += rw[(size_t)e * d + j]; mu[j] = (float)(a / ne); }
        size_t gs = (size_t)ff * q4_row_bytes(L->gate_exps->type, d), us = (size_t)ff * q4_row_bytes(L->up_exps->type, d);
        size_t ds = (size_t)d * q4_row_bytes(L->down_exps->type, ff);
        double sg = 0, sr = 0;
        for (int e = 0; e < ne; e++) {
            float *q = X + (size_t)R * d; double qq = 0;
            for (int j = 0; j < d; j++) { q[j] = rw[(size_t)e * d + j] - mu[j]; qq += (double)q[j] * q[j]; }
            float sc = rho / ((float)sqrt(qq / d) + 1e-12f); qq = 0;
            for (int j = 0; j < d; j++) { q[j] *= sc; qq += (double)q[j] * q[j]; }
            const uint8_t *gw = (const uint8_t *)L->gate_exps->data + (size_t)e * gs;
            const uint8_t *uw = (const uint8_t *)L->up_exps->data + (size_t)e * us;
            const uint8_t *dw = (const uint8_t *)L->down_exps->data + (size_t)e * ds;
            matmul(m, L->gate_exps->type, gw, d, ff, X, NULL, R + 1, G);
            matmul(m, L->up_exps->type, uw, d, ff, X, NULL, R + 1, U);
            memcpy(H, G, (size_t)R * ff * 4);
            memcpy(H + (size_t)R * ff, U, (size_t)R * ff * 4);
            for (int i = 0; i < ff; i++) H[(size_t)2 * R * ff + i] = q4_silu_scalar(G[(size_t)R * ff + i]) * U[(size_t)R * ff + i];
            matmul(m, L->down_exps->type, dw, ff, d, H, NULL, 2 * R + 1, Y);
            double nG = 0, nU = 0, nDG = 0, nDU = 0, ny = 0;
            for (size_t i = 0; i < (size_t)R * ff; i++) { nG += (double)G[i] * G[i]; nU += (double)U[i] * U[i]; }
            for (size_t i = 0; i < (size_t)R * d; i++) { nDG += (double)Y[i] * Y[i]; nDU += (double)Y[(size_t)R * d + i] * Y[(size_t)R * d + i]; }
            for (int i = 0; i < d; i++) { float v = Y[(size_t)2 * R * d + i]; ny += (double)v * v; }
            double aup = sqrt(nU * nDG), agate = sqrt(nG * nDU);
            gsp[(size_t)il * ne + e] = (float)sqrt(aup * agate);
            rcr[(size_t)il * ne + e] = (float)(sqrt(ny) / (sqrt(qq) + 1e-12));
            sg += gsp[(size_t)il * ne + e]; sr += rcr[(size_t)il * ne + e];
            q4_mem_drop(gw, gs); q4_mem_drop(uw, us); q4_mem_drop(dw, ds);
        }
        float mn_g = 1e30f, mx_g = 0, mn_r = 1e30f, mx_r = 0;
        for (int e = 0; e < ne; e++) {
            float *a = &gsp[(size_t)il * ne + e], *b = &rcr[(size_t)il * ne + e];
            *a = (float)(*a / (sg / ne + 1e-30)); *b = (float)(*b / (sr / ne + 1e-30));
            if (*a < mn_g) mn_g = *a; if (*a > mx_g) mx_g = *a; if (*b < mn_r) mn_r = *b; if (*b > mx_r) mx_r = *b;
        }
        struct timespec t1; clock_gettime(CLOCK_MONOTONIC, &t1);
        fprintf(stderr, "ace build: layer %d/%d  gsp %.2f..%.2f  rcr %.2f..%.2f  (%.0f s)\n", il + 1, nl, mn_g, mx_g, mn_r, mx_r,
                (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9);
    }
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    uint32_t hd[4] = { 0x31454341u, (uint32_t)nl, (uint32_t)ne, (uint32_t)R };
    int ok = fwrite(hd, sizeof hd, 1, f) == 1 && fwrite(gsp, 4, (size_t)nl * ne, f) == (size_t)nl * ne &&
             fwrite(rcr, 4, (size_t)nl * ne, f) == (size_t)nl * ne;
    if (fclose(f) || !ok) return -1;
    fprintf(stderr, "ace build: wrote %s (%d layers x %d experts, %d probes)\n", path, nl, ne, R);
    free(gsp); free(rcr); free(X); free(G); free(U); free(H); free(Y); free(nw); free(gam); free(rw); free(mu);
    return 0;
}

/* called once from qwen4_load (single-threaded, before any routing) */
static void ace_init(qwen4_model *m) {
    const char *b = getenv("FOLD8_ACE_BUILD");
    if (b && *b) exit(ace_build(m, b) ? 1 : 0);
    const char *t = getenv("FOLD8_MOE_SKIP");
    ace_tau = t && *t ? (float)atof(t) : 0.0f;
    if (ace_tau <= 0.0f) { ace_tau = 0.0f; return; }
    ace_min = q4_env_int("FOLD8_MOE_SKIP_MIN", 2);
    ace_eq4 = q4_env_flag("FOLD8_MOE_SKIP_EQ4", 1);   /* TF: halves the KL vs renormalizing */
    const char *path = getenv("FOLD8_ACE_TABLE");
    if (path && *path) {
        FILE *f = fopen(path, "rb");
        uint32_t hd[4];
        if (f && fread(hd, sizeof hd, 1, f) == 1 && hd[0] == 0x31454341u && (int)hd[2] == m->c.n_expert) {
            size_t n = (size_t)hd[1] * hd[2];
            ace_gsp = malloc(n * 4); ace_rcr = malloc(n * 4);
            if (ace_gsp && ace_rcr && fread(ace_gsp, 4, n, f) == n && fread(ace_rcr, 4, n, f) == n) {
                ace_nl = (int)hd[1]; ace_ne = (int)hd[2];
            } else { free(ace_gsp); free(ace_rcr); ace_gsp = ace_rcr = NULL; }
        }
        if (f) fclose(f);
        if (!ace_gsp) fprintf(stderr, "moe skip: cannot read ACE table %s, using router share\n", path);
    }
    fprintf(stderr, "moe skip: tau %.3f, min %d, %s%s\n", ace_tau, ace_min, ace_gsp ? "ACE table" : "router share only",
            ace_eq4 ? ", Eq.4 weights" : ", renormalized");
    atexit(ace_report);
}

static void moe_route_x(qwen4_model *m, int il, const float *p, int *sel, float *w, int count);
static void moe_route(qwen4_model *m, int il, const float *p, int *sel, float *w) {
    moe_route_x(m, il, p, sel, w, 1);
}

/* batched router softmax + top-k, parallel over tokens (2026-12-20: was a
 * serial 0.1-0.2 s per pp512). Bit-identical: each token is computed by the
 * same code; the hot-use counters are updated serially afterwards. */
typedef struct { qwen4_model *m; int il, T, softmax_only; float *router; int *sel; float *wsel; } route_job;
static void route_worker(void *arg, int tid, int nt, int n) {
    route_job *j = (route_job *)arg;
    q4_cfg *c = &j->m->c;
    int used = c->n_expert_used;
    int t0 = (int)((int64_t)n * tid / nt), t1 = (int)((int64_t)n * (tid + 1) / nt);
    for (int t = t0; t < t1; t++) {
        float *rt = j->router + (size_t)t * c->n_expert;
        float mx = -FLT_MAX;
        for (int e = 0; e < c->n_expert; e++) if (rt[e] > mx) mx = rt[e];
        float sum = 0.0f;
        for (int e = 0; e < c->n_expert; e++) {
            float v = expf(rt[e] - mx);
            rt[e] = v;
            sum += v;
        }
        float inv = 1.0f / sum;
        for (int e = 0; e < c->n_expert; e++) rt[e] *= inv;
        if (!j->softmax_only)
            moe_route_x(j->m, j->il, rt, j->sel + (size_t)t * used, j->wsel + (size_t)t * used, 0);
    }
}

static void moe_route_x(qwen4_model *m, int il, const float *p, int *sel, float *w, int count) {
    q4_cfg *c = &m->c;
    if (count && il == 0) q4_hot_tokens(m, 1);
    int used = c->n_expert_used;
    float rb = moe_router_bias();
    float score[Q4_MAX_EXPERTS];
    const float *sc = p;
    if (rb > 0.0f && (m->t1 || m->ecache)) {
        for (int e = 0; e < c->n_expert; e++) {
            float b = 0.0f;
            if (q4_t1_has(m->t1, il, c->n_expert, e)) b = rb;
            else if (m->ecache && expert_cache_contains(m->ecache, il, e)) b = 0.5f * rb;
            score[e] = logf(p[e] > 1e-30f ? p[e] : 1e-30f) + b;
        }
        sc = score;
    }
    for (int k = 0; k < used; k++) {
        int best = -1;
        float bv = -FLT_MAX;
        for (int e = 0; e < c->n_expert; e++) {
            int u = 0;
            for (int q = 0; q < k; q++) if (sel[q] == e) { u = 1; break; }
            if (!u && sc[e] > bv) { bv = sc[e]; best = e; }
        }
        sel[k] = best;
        w[k] = p[best];
        if (count) q4_hot_count(m, il, best, 0);
    }
    /* Cache-aware routing (2026-12-22, TF-gated; swap default on 2026-12-23).
     * FOLD8_ROUTE_SWAP=<d> (default 1.0; -1 = off): from rank FOLD8_ROUTE_SWAP_RANK (default 5, i.e.
     * the last 3 of 8) a non-resident pick is replaced by the most probable
     * unselected resident expert if its log p is within d of the pick's
     * (Skliar et al. 2412.00099, restricted to the tail). Weight = true p.
     * FOLD8_MOE_SKIP_COLD=<tau>: a still non-resident pick whose share of the
     * top-k mass is below tau is dropped (weight 0; the dropped mass is not
     * redistributed, Eq. 4 style, unless FOLD8_MOE_SKIP_RENORM=1). The slot
     * then duplicates a resident pick so every path keeps k slots; it costs
     * one extra hit-expert row, no I/O. */
    int skipped[16] = {0};
    {
        static float sw = -2.0f, tau = -1.0f; static int srank = 5;
        static float dsw = -2.0f; static int dsrank = 3;
        if (sw < -1.5f) {
            const char *e1 = getenv("FOLD8_ROUTE_SWAP"), *e2 = getenv("FOLD8_MOE_SKIP_COLD"), *e3 = getenv("FOLD8_ROUTE_SWAP_RANK");
            sw = e1 && *e1 ? (float)atof(e1) : 1.0f;  /* default on since 2026-12-23 (+7.9% sustained, KL 0.036); FOLD8_ROUTE_SWAP=-1 disables */ tau = e2 && *e2 ? (float)atof(e2) : 0.0f;
            if (e3 && *e3) srank = atoi(e3);
            const char *e4 = getenv("FOLD8_DRAFT_SWAP"), *e5 = getenv("FOLD8_DRAFT_SWAP_RANK");
            dsw = e4 && *e4 ? (float)atof(e4) : -1.0f; /* opt-in: rank-3 swap can cost MTP acceptance */
            if (e5 && *e5) dsrank = atoi(e5);
        }
        const int is_draft = (il == c->n_layer);
        const float eff_sw = is_draft ? dsw : sw;
        const int eff_rank = is_draft ? dsrank : srank;
        const int use_rc = !is_draft && m->rcache != NULL;
        if ((eff_sw >= 0.0f || tau > 0.0f) && used <= 16 && (use_rc || m->t1 || m->ecache)) {
#define Q4_RES(e) (use_rc ? rc_has(m->rcache, il, (e)) : (q4_t1_has(m->t1, il, c->n_expert, (e)) || (m->ecache && expert_cache_contains(m->ecache, il, (e)))))
            int res[16];
            for (int k = 0; k < used; k++) res[k] = Q4_RES(sel[k]);
            if (eff_sw >= 0.0f)
                for (int k = eff_rank; k < used; k++) {
                    if (res[k]) continue;
                    float pk = p[sel[k]] > 1e-30f ? p[sel[k]] : 1e-30f;
                    float plim = pk * expf(-eff_sw);
                    int best = -1; float bv = -FLT_MAX;
                    for (int e = 0; e < c->n_expert; e++) {
                        if (p[e] <= bv || p[e] < plim) continue;
                        int u = 0;
                        for (int q = 0; q < used; q++) if (sel[q] == e) { u = 1; break; }
                        if (u || !Q4_RES(e)) continue;
                        bv = p[e]; best = e;
                    }
                    if (best >= 0) { sel[k] = best; w[k] = p[best]; res[k] = 1; if (!is_draft) __atomic_fetch_add(&q4_route_swaps, 1, __ATOMIC_RELAXED); }
                }
            if (tau > 0.0f) {
                float mass = 0.0f; int anyres = -1;
                for (int k = 0; k < used; k++) { mass += w[k]; if (res[k] && anyres < 0) anyres = k; }
                if (anyres >= 0)
                    for (int k = 0; k < used; k++)
                        if (!res[k] && w[k] < tau * mass) { skipped[k] = 1; __atomic_fetch_add(&q4_route_skips, 1, __ATOMIC_RELAXED); }
            }
            for (int k = 0; k < used; k++)
                if (skipped[k]) { int a = 0; while (!res[a]) a++; sel[k] = sel[a]; }
#undef Q4_RES
        }
    }
    if (ace_tau > 0.0f && used <= 16) {
        /* ACE rule: top-1 by p always kept; lowest c skipped first */
        int top = -1; float tp = -1.0f, sg = 0.0f, sr = 0.0f, ss = 0.0f;
        const float *tg = ace_gsp && il < ace_nl ? ace_gsp + (size_t)il * ace_ne : NULL;
        const float *tr = ace_rcr && il < ace_nl ? ace_rcr + (size_t)il * ace_ne : NULL;
        int kept = 0;
        for (int k = 0; k < used; k++) {
            if (skipped[k]) continue;
            kept++;
            if (w[k] > tp) { tp = w[k]; top = k; }
            ss += w[k];
            if (tg) { sg += w[k] * tg[sel[k]]; sr += w[k] * tr[sel[k]]; }
        }
        float cc[16];
        for (int k = 0; k < used; k++) {
            if (skipped[k] || k == top) { cc[k] = FLT_MAX; continue; }
            if (tg) {
                float pg = w[k] * tg[sel[k]] / (sg + 1e-30f), pr = w[k] * tr[sel[k]] / (sr + 1e-30f);
                cc[k] = pg > pr ? pg : pr;
            } else cc[k] = w[k] / (ss + 1e-30f);
        }
        if (top >= 0) {
            int nsk = 0;
            while (kept > ace_min) {
                int lo = -1; float lv = ace_tau;
                for (int k = 0; k < used; k++) if (cc[k] < lv) { lv = cc[k]; lo = k; }
                if (lo < 0) break;
                skipped[lo] = 2; cc[lo] = FLT_MAX; sel[lo] = sel[top]; kept--; nsk++;
            }
            __atomic_fetch_add(&ace_slots, used, __ATOMIC_RELAXED);
            if (nsk) __atomic_fetch_add(&ace_skips, nsk, __ATOMIC_RELAXED);
        }
    }
    float wsum = 0.0f;
    if (used < c->n_expert_used_model && moe_eq4_on()) {
        /* Eq. 4 denominator: the true top-n_expert_used_model mass */
        int t8[Q4_MAX_EXPERTS > 16 ? 16 : Q4_MAX_EXPERTS];
        int n8 = c->n_expert_used_model < 16 ? c->n_expert_used_model : 16;
        for (int k = 0; k < n8; k++) {
            int best = -1; float bv = -FLT_MAX;
            for (int e = 0; e < c->n_expert; e++) {
                int u = 0;
                for (int q = 0; q < k; q++) if (t8[q] == e) { u = 1; break; }
                if (!u && p[e] > bv) { bv = p[e]; best = e; }
            }
            t8[k] = best; wsum += bv;
        }
    } else {
        static int rn = -1;
        if (rn < 0) rn = q4_env_flag("FOLD8_MOE_SKIP_RENORM", 0);
        for (int k = 0; k < used; k++)
            if (!(k < 16 && ((rn && skipped[k] == 1) || (skipped[k] == 2 && !ace_eq4)))) wsum += w[k];
    }
    if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
    for (int k = 0; k < used; k++) w[k] = (k < 16 && skipped[k]) ? 0.0f : w[k] / wsum;
    if (m->rcache && il < m->rcache->n_layer) rc_touch_list(m->rcache, il, sel, w, used);
}

static int dpf_on; static long dpf_sel, dpf_hit;
static void moe_ffn(qwen4_model *m, int il, q4_layer *L, const float *x, float *out) {
    q4_cfg *c = &m->c;
    int xdec = xpf_dec_on() && il >= 0 && il < c->n_layer;
    if (xdec && m->xpf) {
        xpf_commit_all(m);
        if (il < 128) xpf_demote_layer(m, il > 0 ? il - 1 : c->n_layer - 1);
    }
    int dbg = m->exp_trace;
    uint64_t d0 = dbg ? q4_now_ns() : 0;
    matvec_gpu(m, L->gq_router, L->ffn_gate_inp->type, L->ffn_gate_inp->data, c->n_embd,
               (uint64_t)c->n_expert, x, m->router);

    float mx = -FLT_MAX;
    for (int e = 0; e < c->n_expert; e++) if (m->router[e] > mx) mx = m->router[e];
    float sum = 0.0f;
    for (int e = 0; e < c->n_expert; e++) {
        float v = expf(m->router[e] - mx);
        m->router[e] = v;
        sum += v;
    }
    float inv = 1.0f / sum;
    for (int e = 0; e < c->n_expert; e++) m->router[e] *= inv;

    int sel[8];
    float w[8];
    moe_route(m, il, m->router, sel, w);
    if (il == c->n_layer && dpf_on > 0 && m->ecache)
        for (int k = 0; k < c->n_expert_used; k++) {
            dpf_sel++;
            dpf_hit += expert_cache_contains(m->ecache, il, sel[k]) ? 1 : 0;
        }
    if (xdec && il < 128)
        for (int k = 0; k < c->n_expert_used; k++) {
            int e = sel[k];
            if (xpf_mark[il][e]) { xpf_used++; xpf_mark[il][e] = 0; }
        }
    {
        static int probe = -1;
        if (probe < 0) probe = q4_env_flag("FOLD8_PREGATE_PROBE", 0);
        if (probe && il < 64) {
            int K = c->n_expert_used;
            if (m->pg_valid[il]) {
                for (int k = 0; k < K; k++) {
                    int f = 0;
                    for (int q = 0; q < K; q++) if (m->pg_pred[il][q] == sel[k]) f = 1;
                    m->pg_tot++; m->pg_hit += f;
                    if (m->ecache && !expert_cache_contains(m->ecache, il, sel[k])) {
                        m->pg_tot_miss++; m->pg_hit_miss += f;
                    }
                }
            }
            if (il + 1 < c->n_layer && il + 1 < 64) {
                q4_layer *Ln = &m->L[il + 1];
                float *pr = (float *)malloc((size_t)c->n_expert * sizeof(float));
                matvec(m, Ln->ffn_gate_inp->type, Ln->ffn_gate_inp->data, c->n_embd,
                       (uint64_t)c->n_expert, x, pr);
                float pmx = -FLT_MAX, psum = 0.0f;
                for (int e = 0; e < c->n_expert; e++) if (pr[e] > pmx) pmx = pr[e];
                for (int e = 0; e < c->n_expert; e++) { pr[e] = expf(pr[e] - pmx); psum += pr[e]; }
                for (int e = 0; e < c->n_expert; e++) pr[e] /= psum;
                int ps[8]; float pw[8];
                moe_route(m, il + 1, pr, ps, pw);
                for (int k = 0; k < K; k++) m->pg_pred[il + 1][k] = ps[k];
                m->pg_valid[il + 1] = 1;
                free(pr);
            }
        }
    }
    if (dbg) { m->dbg_moe_router_ns += q4_now_ns() - d0; d0 = q4_now_ns(); }
    /* weight-0 (skipped) slots: compact them away for this call */
    const int used_keep = c->n_expert_used;
    {
        int nk = 0;
        for (int k = 0; k < used_keep; k++) if (w[k] != 0.0f) { sel[nk] = sel[k]; w[nk] = w[k]; nk++; }
        if (nk >= 1) c->n_expert_used = nk;
    }

    if (m->hist_prefetch && c->n_expert_used <= 16) {
        for (int k = 0; k < c->n_expert_used; k++) m->hist_sel[il][k] = sel[k];
        m->hist_valid[il] = 1;
    }

    memset(m->moe_out, 0, (size_t)c->n_embd * sizeof(float));
    size_t gate_rb = q4_row_bytes(L->gate_exps->type, c->n_embd);
    size_t up_rb = q4_row_bytes(L->up_exps->type, c->n_embd);
    size_t down_rb = q4_row_bytes(L->down_exps->type, c->n_ff_exp);
    size_t gate_stride = (size_t)c->n_ff_exp * gate_rb;
    size_t up_stride = (size_t)c->n_ff_exp * up_rb;
    size_t down_stride = (size_t)c->n_embd * down_rb;
    /* Warm the NEXT layer's expert set remembered from the previous token.
       Measured reuse peaks at distance 257-1024 activations (the previous
       1-3 tokens, FOLD8_Q4_TRACE), and this warming overlaps the rest of
       this layer's expert/shared-expert work plus the next layer's
       projections. For the wrap case (il == n_layer-1 -> 0) the remembered
       set is this token's layer-0 selection, warmed a full forward ahead -
       still the previous-token overlap pattern for layer 0. */
    if (m->hist_prefetch) {
        int nxt = (il + 1 < c->n_layer) ? il + 1 : 0;
        q4_layer *Ln = &m->L[nxt];
        if (m->hist_valid[nxt] && Ln->gate_exps && Ln->up_exps && Ln->down_exps) {
            size_t ng = (size_t)c->n_ff_exp * q4_row_bytes(Ln->gate_exps->type, c->n_embd);
            size_t nu = (size_t)c->n_ff_exp * q4_row_bytes(Ln->up_exps->type, c->n_embd);
            size_t nd = (size_t)c->n_embd * q4_row_bytes(Ln->down_exps->type, c->n_ff_exp);
            for (int k = 0; k < c->n_expert_used && k < 16; k++) {
                int e = m->hist_sel[nxt][k];
                q4_mem_willneed((const uint8_t *)Ln->gate_exps->data + (size_t)e * ng, ng);
                q4_mem_willneed((const uint8_t *)Ln->up_exps->data + (size_t)e * nu, nu);
                q4_mem_willneed((const uint8_t *)Ln->down_exps->data + (size_t)e * nd, nd);
            }
        }
    }
    int cache_on = m->ecache != NULL;
    /* Ghost-score prefetch recommendations: with the cache on, warm the
       non-resident routed keys the ghost history predicts will be reused
       again (highest score first). With the cache off, keep the plain
       per-expert willneed below. */
    if (cache_on && m->pol_enabled && m->pol_expert_prefetch) {
        expert_key routed[16], rec[16];
        int nr = c->n_expert_used < 16 ? c->n_expert_used : 16;
        for (int k = 0; k < nr; k++) {
            routed[k].layer = il;
            routed[k].expert = sel[k];
        }
        size_t nrec = expert_cache_prefetch(m->ecache, routed, (size_t)nr, rec, 16);
        for (size_t r = 0; r < nrec; r++) {
            int e = rec[r].expert;
            q4_mem_willneed((const uint8_t *)L->gate_exps->data + (size_t)e * gate_stride, gate_stride);
            q4_mem_willneed((const uint8_t *)L->up_exps->data + (size_t)e * up_stride, up_stride);
            q4_mem_willneed((const uint8_t *)L->down_exps->data + (size_t)e * down_stride, down_stride);
        }
        m->pol_prefetch_recs += nrec;
    }
    if (dbg) { m->dbg_moe_prefetch_ns += q4_now_ns() - d0; }
    /* 4b-2 hit-first batched dispatch (FOLD8_MOE_BATCH4B2=1, la path, zc
     * excluded): split the routed experts into cache-resident (hit) and
     * I/O (miss) sets. Hits compute in two pool_run batches (gate+up,
     * then down) over per-slot scratch; misses keep the sequential la
     * pipeline. The FIRST miss's slices are submitted before the hit
     * batches so the read hides behind hit compute. Each expert's down
     * result lands in its own b2_down[k] slot and the final reduce walks
     * k=0..7 in exact router order - the float accumulation is therefore
     * bit-identical to the sequential loop (no fidelity gate needed).
     * Falls back to the sequential loop when: zc on, no la/cache, single
     * thread, an accelerator could take a hit expert (GPU resident /
     * non-fused NPU), a hit type is outside the integer-dot family, or
     * dims exceed the static scratch caps. */
    static float b2_gate[Q4_B2_MAX][Q4_B2_NFF];
    static float b2_up[Q4_B2_MAX][Q4_B2_NFF];
    static float b2_hid[Q4_B2_MAX][Q4_B2_NFF];
    static float b2_down[Q4_B2_MAX][Q4_B2_DIM];
    /* per-slot activation quant scratch for the down batch: the sequential
     * path's matvec() quantizes IQ1_S inputs when FOLD8_IQ1_INT8 is on, so
     * the batched downs must do the same per hidden vector (shared scratch
     * would race across the batch's 8 different x vectors) */
    static int8_t b2xq[Q4_B2_MAX][Q4_B2_NFF];
    static int8_t b2xl[Q4_B2_MAX][Q4_B2_NFF];
    static int8_t b2xhl[Q4_B2_MAX][2 * Q4_B2_NFF];
    static float b2xsx[Q4_B2_MAX][Q4_B2_NFF / 32];
    static float b2xbs[Q4_B2_MAX][Q4_B2_NFF / 32];
    int hit_k[Q4_B2_MAX], miss_k[Q4_B2_MAX], nh = 0, nm = 0;
    /* Hit weight pointers, resolved once the batch is confirmed: T1 rpcmem
     * copies and T2 cache copies. The first 4b-2 pass computed "hits" from
     * the MAPPING, which faults from UFS whenever the mapped pages were
     * dropped (hot/T1 preload drops them by design) - the cache then saved
     * nothing on the batch path. Classification stays non-mutating
     * (has/contains) so falling back to the sequential loop preserves the
     * exact hit/miss/ghost bookkeeping; the counting lookups below run
     * only when the batch is actually taken (hit bookkeeping parity with
     * the sequential serve lookup; TELEM hit counter too, or the
     * decode-only table reads 0 hits/fwd). */
    const uint8_t *hg[Q4_B2_MAX], *hu[Q4_B2_MAX], *hd[Q4_B2_MAX];
    int hsrc[Q4_B2_MAX];             /* 1 = T1 rpcmem, 2 = T2 cache */
    int batched = 0;
    int sh_batch = 0;                /* shared expert folded into batched MoE */
    if (q4_env_flag("FOLD8_MOE_BATCH4B2", 1) &&
        cache_on && m->io_lookahead && m->expert_io && !m->ec_zcopy &&
        m->pool && pool_size(m->pool) > 1 &&
        (m->gpu == NULL || !gpu_experts_on()) &&
        (!npu_available() || npu_fused_on()) &&
        c->n_embd <= Q4_B2_DIM && c->n_ff_exp <= Q4_B2_NFF &&
        c->n_expert_used <= Q4_B2_MAX) {
        for (int k = 0; k < c->n_expert_used; k++) {
            if (q4_t1_has(m->t1, il, c->n_expert, sel[k])) {
                hit_k[nh] = k; hsrc[nh] = 1; nh++;
            } else if (expert_cache_contains(m->ecache, il, sel[k])) {
                hit_k[nh] = k; hsrc[nh] = 2; nh++;
            } else {
                miss_k[nm++] = k;
            }
        }
        /* FOLD8_IO_FANOUT (default 1): all of the layer's misses go in
         * flight before the hit batches, so the batched path also serves
         * an all-miss layer */
        batched = (nh > 0) || (io_fanout_on() && nm > 0);
        for (int h = 0; h < nh; h++) {
            uint32_t gt = L->gate_exps->type, ut = L->up_exps->type,
                     dt = L->down_exps->type;
            int ok = (q4_is_exp_i8(gt) || q4_is_extra_hl(gt) || gt == Q4_T_Q4_K || gt == Q4_T_Q5_K) &&
                     (q4_is_exp_i8(ut) || q4_is_extra_hl(ut) || ut == Q4_T_Q4_K || ut == Q4_T_Q5_K) &&
                     (q4_is_exp_i8(dt) || q4_is_extra_hl(dt) || dt == Q4_T_Q4_K || dt == Q4_T_Q5_K);
            if (!ok) { batched = 0; break; }
        }
        if (batched) {
            /* Resolve + record the hits. Cannot fail: a hit key is resident
             * and nothing inserts/evicts between classification and here
             * (single-threaded, no I/O in between). */
            for (int h = 0; h < nh; h++) {
                int e = sel[hit_k[h]];
                if (hsrc[h] == 1) {
                    const q4_t1_ent *t1e = q4_t1_probe(m->t1, il, c->n_expert, e);
                    hg[h] = t1e->gate; hu[h] = t1e->up; hd[h] = t1e->down;
                } else {
                    const expert_weights *ew = expert_cache_lookup_pin(m->ecache, il, e);
                    hg[h] = (const uint8_t *) ew->gate;
                    hu[h] = (const uint8_t *) ew->up;
                    hd[h] = (const uint8_t *) ew->down;
                }
                telemetry_inc(TELEM_EXPERT_HITS);
            }
        }
    }
    if (batched) {
        mv_batch b;
        mv_job qref;
        int qset = 0;
        /* fan-out: submit every miss now (strict submit order = consume
         * order). The UFS serves ~0.65 GB/s at queue depth 1 but several
         * GB/s at depth >= 8; submits are cache-free, so issuing them
         * before the hit batches is eviction-safe. */
        int nsub = 0;
        /* zero-copy fan-out (FOLD8_EC_ZC_FANOUT): reserve the cache slots
         * and read straight into them - no staging, no insert copy. Hits
         * are pinned above, so the reserve's eviction cannot free them. */
        int zcf = zc_fanout_on() && m->ecache && !m->ec_no_pf_insert;
        void *zb[32][3]; size_t zp[32][3]; uint64_t zo[32][3]; int zm[32];
        if (io_fanout_on()) {
            while (nsub < nm && nsub < 32 && (nsub + 1) * 3 <= AFIO_NBUFS) {
                int e0 = sel[miss_k[nsub]];
                zm[nsub] = 0;
                if (zcf && q4_zc_submit(m, il, e0,
                        (const uint8_t *)L->gate_exps->data + (size_t)e0 * gate_stride,
                        (const uint8_t *)L->up_exps->data + (size_t)e0 * up_stride,
                        (const uint8_t *)L->down_exps->data + (size_t)e0 * down_stride,
                        gate_stride, up_stride, down_stride,
                        zb[nsub], zp[nsub], zo[nsub])) {
                    zm[nsub] = 1;
                    nsub++;
                    continue;
                }
                /* a failed zc submit may have drained the queue: stop
                 * here so waits stay paired with submits (the rest are
                 * served synchronously) */
                if (zcf) break;
                if (q4_expert_submit(m,
                        (const uint8_t *)L->gate_exps->data + (size_t)e0 * gate_stride,
                        (const uint8_t *)L->up_exps->data + (size_t)e0 * up_stride,
                        (const uint8_t *)L->down_exps->data + (size_t)e0 * down_stride,
                        gate_stride, up_stride, down_stride) != 0) break;
                expert_cache_touch(m->ecache, il, e0);
                nsub++;
            }
        }
        b.n = 0;
        b.start[0] = 0;
        /* --- hit gate+up: one mv_batch; bit 0 = x_hl quantized, bit 1 = x_i8 quantized --- */
        int qhl = 0;
        for (int h = 0; h < nh; h++) {
            int s;
            s = b.n;
            mv_prep(m, &b.jobs[s], L->gate_exps->type, hg[h],
                    c->n_embd, c->n_ff_exp, x, b2_gate[h], qhl);
            if (b.jobs[s].xq == m->x_hl) qhl |= 1;
            if (b.jobs[s].xq == m->x_i8 && (b.jobs[s].kq8 == 6 || b.jobs[s].kq8 == 8)) qhl |= 2;
            b.n++;
            b.start[b.n] = b.start[b.n - 1] + c->n_ff_exp;
            if ((L->gate_exps->type == Q4_T_IQ1_S || L->gate_exps->type == Q4_T_IQ1_M) &&
                b.jobs[s].xq) {
                if (!qset) { qref = b.jobs[s]; qset = 1; }
            } else if (qset && (L->gate_exps->type == Q4_T_IQ1_S ||
                                 (L->gate_exps->type == Q4_T_IQ1_M && qref.kq8 == 4))) {
                b.jobs[s].xq = qref.xq;  b.jobs[s].xlo = qref.xlo;
                b.jobs[s].xsx = qref.xsx; b.jobs[s].xbs = qref.xbs;
                b.jobs[s].kq8 = qref.kq8;
            }
            s = b.n;
            mv_prep(m, &b.jobs[s], L->up_exps->type, hu[h],
                    c->n_embd, c->n_ff_exp, x, b2_up[h], qhl);
            if (b.jobs[s].xq == m->x_hl) qhl |= 1;
            if (b.jobs[s].xq == m->x_i8 && (b.jobs[s].kq8 == 6 || b.jobs[s].kq8 == 8)) qhl |= 2;
            b.n++;
            b.start[b.n] = b.start[b.n - 1] + c->n_ff_exp;
            if ((L->up_exps->type == Q4_T_IQ1_S || L->up_exps->type == Q4_T_IQ1_M) &&
                b.jobs[s].xq) {
                if (!qset) { qref = b.jobs[s]; qset = 1; }
            } else if (qset && (L->up_exps->type == Q4_T_IQ1_S ||
                                 (L->up_exps->type == Q4_T_IQ1_M && qref.kq8 == 4))) {
                b.jobs[s].xq = qref.xq;  b.jobs[s].xlo = qref.xlo;
                b.jobs[s].xsx = qref.xsx; b.jobs[s].xbs = qref.xbs;
                b.jobs[s].kq8 = qref.kq8;
            }
        }
        int sh_gu = sh_batch_on() && !dbg && iq1_int8_mode() == 3 &&
                    kq8_i16_mode() == 1 && kq8_sdot_on() &&
                    (L->gate_shexp->type == Q4_T_Q4_K || L->gate_shexp->type == Q4_T_Q5_K) &&
                    (L->up_shexp->type == Q4_T_Q4_K || L->up_shexp->type == Q4_T_Q5_K) &&
                    (L->down_shexp->type == Q4_T_Q4_K || L->down_shexp->type == Q4_T_Q5_K);
        if (sh_gu) {
            /* fold shared gate+up into the same dispatch */
            mv_prep(m, &b.jobs[b.n], L->gate_shexp->type, L->gate_shexp->data,
                    c->n_embd, c->n_ff_shexp, x, m->shexp_gate, qhl);
            if (b.jobs[b.n].xq == m->x_hl) qhl |= 1;
            if (b.jobs[b.n].xq == m->x_i8 && (b.jobs[b.n].kq8 == 6 || b.jobs[b.n].kq8 == 8)) qhl |= 2;
            b.n++;
            b.start[b.n] = b.start[b.n - 1] + c->n_ff_shexp;
            mv_prep(m, &b.jobs[b.n], L->up_shexp->type, L->up_shexp->data,
                    c->n_embd, c->n_ff_shexp, x, m->shexp_up, qhl);
            b.n++;
            b.start[b.n] = b.start[b.n - 1] + c->n_ff_shexp;
        }
        uint64_t t0 = dbg ? q4_now_ns() : 0;
        if (b.n > 0) pool_run_mvb(m->pool, &b, (int)b.start[b.n]);
        if (dbg) m->dbg_moe_calc_ns += q4_now_ns() - t0;
        for (int h = 0; h < nh; h++)
            swiglu_vec(b2_hid[h], b2_gate[h], b2_up[h], c->n_ff_exp);
        if (sh_gu)
            swiglu_vec(m->shexp_hidden, m->shexp_gate, m->shexp_up, c->n_ff_shexp);
        /* --- hit down: one mv_batch. Each expert quantizes its own hidden
         * into per-slot scratch (b2xhl/b2xq). --- */
        b.n = 0;
        b.start[0] = 0;
        int dq = iq1_int8_on() && (c->n_ff_exp % 32) == 0 &&
                 (uint64_t)c->n_ff_exp <= m->x_i8_cap; /* mirror mv_prep's gate */
        for (int h = 0; h < nh; h++) {
            mv_job dj = { L->down_exps->type, hd[h], c->n_ff_exp,
                          c->n_embd, b2_hid[h], b2_down[hit_k[h]],
                          NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, 0, 0, { NULL, NULL }, { NULL, NULL } };
            uint32_t dt = L->down_exps->type;
            if ((dt == Q4_T_Q4_K || dt == Q4_T_Q5_K) && kq8_sdot_on() &&
                (c->n_ff_exp % 256) == 0 && (uint64_t)c->n_ff_exp <= m->x_i8_cap) {
                if (kq8_i16_mode() == 1 && kq8_i8x2_on() && !m->i8_block) {
                    q4_quant_row_q8k(b2_hid[h], b2xq[h], b2xsx[h], b2xbs[h], c->n_ff_exp);
                    dj.xq = b2xq[h]; dj.kq8 = 6;
                } else if (kq8_i16_mode() == 1) {
                    q4_quant_row_q8k_hl(b2_hid[h], b2xhl[h], b2xsx[h], b2xbs[h], c->n_ff_exp);
                    dj.xq = b2xhl[h]; dj.kq8 = 3;
                }
                dj.xsx = b2xsx[h]; dj.xbs = b2xbs[h];
            } else if (dq && (dt == Q4_T_IQ1_S || (iq1_int8_mode() == 3 &&
                       (dt == Q4_T_IQ2_XXS || dt == Q4_T_IQ2_XS) &&
                       (c->n_ff_exp % 256) == 0))) {
                if (iq1_int8_mode() == 3 && exp_i8_on() && !m->i8_block) {
                    q4_quant_row_q8k(b2_hid[h], b2xq[h], b2xsx[h], b2xbs[h],
                                     c->n_ff_exp);
                    dj.xq = b2xq[h];
                    dj.kq8 = 8;
                } else if (iq1_int8_mode() == 3) {
                    q4_quant_row_q8k_hl(b2_hid[h], b2xhl[h], b2xsx[h], b2xbs[h],
                                        c->n_ff_exp);
                    dj.xq = b2xhl[h];
                    dj.kq8 = 4;
                } else if (iq1_int8_mode() >= 2) {
                    q4_quant_row_q8k_i16(b2_hid[h], b2xq[h], b2xl[h],
                                         b2xsx[h], b2xbs[h], c->n_ff_exp);
                    dj.xq = b2xq[h];
                    dj.xlo = b2xl[h];
                } else {
                    q4_quant_row_i8(b2_hid[h], b2xq[h], b2xsx[h], c->n_ff_exp);
                    q4_block_sums_f32(b2_hid[h], b2xbs[h], c->n_ff_exp);
                    dj.xq = b2xq[h];
                }
                dj.xsx = b2xsx[h];
                dj.xbs = b2xbs[h];
            } else if (iq1_int8_mode() == 3 && q4_is_extra_hl(dt) &&
                       (c->n_ff_exp % 256) == 0 && (uint64_t)c->n_ff_exp <= m->x_i8_cap) {
                q4_quant_row_q8k_hl(b2_hid[h], b2xhl[h], b2xsx[h], b2xbs[h], c->n_ff_exp);
                dj.xq = b2xhl[h];
                dj.kq8 = 9;
                dj.xsx = b2xsx[h];
                dj.xbs = b2xbs[h];
            }
            b.jobs[b.n] = dj;
            b.n++;
            b.start[b.n] = b.start[b.n - 1] + c->n_embd;
        }
        if (sh_gu) {
            mv_prep(m, &b.jobs[b.n], L->down_shexp->type, L->down_shexp->data,
                    c->n_ff_shexp, c->n_embd, m->shexp_hidden, m->shexp_down, 0);
            b.n++;
            b.start[b.n] = b.start[b.n - 1] + c->n_embd;
        }
        t0 = dbg ? q4_now_ns() : 0;
        if (b.n > 0) pool_run_mvb(m->pool, &b, (int)b.start[b.n]);
        if (dbg) m->dbg_moe_calc_ns += q4_now_ns() - t0;
        sh_batch = sh_gu;
        /* compute window closed: release the T2 pins taken at resolution
         * (T1 rpcmem blobs are never freed, so they need no guard) */
        for (int h = 0; h < nh; h++)
            if (hsrc[h] == 2) expert_cache_unpin(m->ecache, il, sel[hit_k[h]]);
        /* --- misses: sequential la pipeline; the first miss is already
         * in flight (submitted above the hit batches) --- */
        int la_e = -1;
        if (nm > 0 && !io_fanout_on()) {
            int e0 = sel[miss_k[0]];
            const uint8_t *mgw = (const uint8_t *)L->gate_exps->data + (size_t)e0 * gate_stride;
            const uint8_t *muw = (const uint8_t *)L->up_exps->data + (size_t)e0 * up_stride;
            const uint8_t *mdw = (const uint8_t *)L->down_exps->data + (size_t)e0 * down_stride;
            if (q4_expert_submit(m, mgw, muw, mdw,
                                 gate_stride, up_stride, down_stride) == 0) {
                expert_cache_touch(m->ecache, il, e0);
                la_e = e0;
            }
        }
        for (int j = 0; j < nm; j++) {
            int k = miss_k[j];
            int e = sel[k];
            const uint8_t *mgw = (const uint8_t *)L->gate_exps->data + (size_t)e * gate_stride;
            const uint8_t *muw = (const uint8_t *)L->up_exps->data + (size_t)e * up_stride;
            const uint8_t *mdw = (const uint8_t *)L->down_exps->data + (size_t)e * down_stride;
            const uint8_t *gw = mgw, *uw = muw, *dw = mdw;
            uint64_t s0 = dbg ? q4_now_ns() : 0;
            int wpin = 0;
            if (j < nsub && zm[j]) {
                if (q4_zc_wait(m, il, e, gate_stride, up_stride, down_stride,
                               zb[j], zp[j], zo[j], &gw, &uw, &dw)) {
                    expert_cache_pin(m->ecache, il, e);  /* across compute */
                    wpin = 1;
                } else {
                    /* drained + this entry aborted: abort the later
                     * reservations whose reads the drain cancelled */
                    for (int q = j + 1; q < nsub; q++)
                        if (zm[q]) expert_cache_abort(m->ecache, il, sel[miss_k[q]]);
                    nsub = j + 1;
                    gw = mgw; uw = muw; dw = mdw;
                    q4_expert_serve(m, il, e, mgw, muw, mdw, gate_stride,
                                    up_stride, down_stride, &gw, &uw, &dw, 1);
                }
            } else if ((j < nsub || la_e == e) && wait_insert_on()) {
                la_e = -1;
                uint64_t w0 = telemetry_timer_begin();
                uint64_t bytes0 = afio_bytes_read(m->expert_io);
                if (q4_expert_wait_insert(m, il, e, gate_stride, up_stride, down_stride,
                                          &gw, &uw, &dw, &wpin) == 0) {
                    telemetry_add(TELEM_SSD_BYTES,
                                  afio_bytes_read(m->expert_io) - bytes0);
                    telemetry_timer_end(TELEM_TIMER_SSD_NS, w0);
                    telemetry_inc(TELEM_EXPERT_MISSES);
                    telemetry_inc(TELEM_STALLS);
                    telemetry_timer_end(TELEM_TIMER_STALL_NS, w0);
                } else {
                    q4_expert_drain(m);
                    for (int q = j + 1; q < nsub; q++)
                        if (zm[q]) expert_cache_abort(m->ecache, il, sel[miss_k[q]]);
                    nsub = j + 1; /* the drain cancelled the rest */
                    gw = mgw; uw = muw; dw = mdw;
                    q4_expert_serve(m, il, e, mgw, muw, mdw, gate_stride,
                                    up_stride, down_stride, &gw, &uw, &dw, 1);
                }
            } else if (j < nsub || la_e == e) {
                la_e = -1;
                uint64_t w0 = telemetry_timer_begin();
                uint64_t bytes0 = afio_bytes_read(m->expert_io);
                if (q4_expert_wait_stage(m, gate_stride, up_stride,
                                         down_stride) == 0) {
                    telemetry_add(TELEM_SSD_BYTES,
                                  afio_bytes_read(m->expert_io) - bytes0);
                    telemetry_timer_end(TELEM_TIMER_SSD_NS, w0);
                    gw = m->ec_stage;
                    uw = m->ec_stage + gate_stride;
                    dw = m->ec_stage + gate_stride + up_stride;
                    telemetry_inc(TELEM_EXPERT_MISSES);
                    uint64_t i0 = telemetry_timer_begin();
                    (void) expert_cache_insert(m->ecache, il, e, gw, gate_stride,
                                               uw, up_stride, dw, down_stride);
                    telemetry_timer_end(TELEM_TIMER_INSERT_NS, i0);
                    telemetry_inc(TELEM_STALLS);
                    telemetry_timer_end(TELEM_TIMER_STALL_NS, w0);
                } else {
                    q4_expert_drain(m);
                    for (int q = j + 1; q < nsub; q++)
                        if (zm[q]) expert_cache_abort(m->ecache, il, sel[miss_k[q]]);
                    nsub = j + 1; /* the drain cancelled the rest */
                    q4_expert_serve(m, il, e, mgw, muw, mdw, gate_stride,
                                    up_stride, down_stride, &gw, &uw, &dw, 1);
                }
            } else {
                q4_expert_serve(m, il, e, mgw, muw, mdw, gate_stride, up_stride,
                                down_stride, &gw, &uw, &dw, 1);
            }
            /* next miss's read overlaps this miss's compute */
            if (j + 1 < nm && j + 1 >= nsub) {
                int e1 = sel[miss_k[j + 1]];
                const uint8_t *n_g = (const uint8_t *)L->gate_exps->data + (size_t)e1 * gate_stride;
                const uint8_t *n_u = (const uint8_t *)L->up_exps->data + (size_t)e1 * up_stride;
                const uint8_t *n_d = (const uint8_t *)L->down_exps->data + (size_t)e1 * down_stride;
                if (q4_expert_submit(m, n_g, n_u, n_d,
                                     gate_stride, up_stride, down_stride) == 0) {
                    expert_cache_touch(m->ecache, il, e1);
                    la_e = e1;
                }
            }
            if (dbg) m->dbg_moe_serve_ns += q4_now_ns() - s0;
            s0 = dbg ? q4_now_ns() : 0;
            matvec_expert2(m, L->gate_exps->type, gw, L->up_exps->type, uw,
                           c->n_embd, c->n_ff_exp, x, b2_gate[0], b2_up[0]);
            swiglu_vec(b2_hid[0], b2_gate[0], b2_up[0], c->n_ff_exp);
            matvec(m, L->down_exps->type, dw, c->n_ff_exp, c->n_embd,
                   b2_hid[0], b2_down[k]);
            if (wpin) expert_cache_unpin(m->ecache, il, e);
            if (dbg) m->dbg_moe_calc_ns += q4_now_ns() - s0;
        }
        /* trace + page policy for every expert, then the router-order
         * reduce (bit-identical to the sequential accumulation) */
        for (int k = 0; k < c->n_expert_used; k++) {
            int e = sel[k];
            const uint8_t *mgw = (const uint8_t *)L->gate_exps->data + (size_t)e * gate_stride;
            const uint8_t *muw = (const uint8_t *)L->up_exps->data + (size_t)e * up_stride;
            const uint8_t *mdw = (const uint8_t *)L->down_exps->data + (size_t)e * down_stride;
            if (dbg) {
                uint64_t t0 = q4_now_ns();
                q4_expert_trace(m, il, e, mgw, gate_stride, muw, up_stride,
                                mdw, down_stride);
                m->dbg_moe_trace_ns += q4_now_ns() - t0;
            }
            if (m->pol_enabled && m->pol_expert_drop) {
                uint16_t *hits = &m->expert_hits[il][e];
                if (*hits < 0xffffu) (*hits)++;
                if (*hits >= (uint16_t) m->pol_hot_hits) {
                    q4_mem_willneed(mgw, gate_stride);
                    q4_mem_willneed(muw, up_stride);
                    q4_mem_willneed(mdw, down_stride);
                    m->pol_expert_keeps++;
                } else {
                    q4_mem_drop(mgw, gate_stride);
                    q4_mem_drop(muw, up_stride);
                    q4_mem_drop(mdw, down_stride);
                    m->pol_expert_drops++;
                }
            }
        }
        for (int k = 0; k < c->n_expert_used; k++) {
            float wk = w[k];
            for (int i = 0; i < c->n_embd; i++)
                m->moe_out[i] += wk * b2_down[k][i];
        }
    } else {
    /* 4c lookahead: submit sel[0]'s slices now if it misses, so experts
     * 1..7 read in flight behind the previous expert's matvecs; only
     * expert 0's read stays exposed.
     * 4a zero-copy (FOLD8_EC_ZERO_COPY=1): misses go through
     * reserve+dst-pread+commit instead of ec_stage+insert (zero copies).
     * zc composes with la (it replaces the staging submit at the same two
     * points); it requires the la submit/consume structure, so non-la runs
     * ignore it - the A/B is la2 vs la2+zc. Ghost parity is intrinsic to
     * reserve() (miss + bump), so zc needs no touch call. */
    int la = m->io_lookahead && cache_on && m->expert_io && m->ec_stage;
    int zc = m->ec_zcopy && cache_on && m->expert_io && m->io_lookahead;
    int la_expert = -1;
    struct {
        int valid;
        int e;
        void *base[3];
        size_t pad[3];
        uint64_t off[3];
    } zpend = { 0, -1, { NULL, NULL, NULL }, { 0, 0, 0 }, { 0, 0, 0 } };
    int pinned_e = -1; /* cache-resident entry whose blob compute is reading */
    /* Ghost-score parity (staging la path): the sync path's
     * expert_cache_lookup() miss bumps the prefetch ghost score (which
     * seeds re-insert admission); the la path probes with non-mutating
     * contains(), so mirror the bookkeeping with expert_cache_touch() on
     * every submitted (miss) expert - first-pass measurement showed la
     * drifting +16 misses/fwd without it. */
#define Q4_LAEXPERT_PTRS(EXPR) \
        (const uint8_t *)L->gate_exps->data + (size_t)(EXPR) * gate_stride, \
        (const uint8_t *)L->up_exps->data + (size_t)(EXPR) * up_stride, \
        (const uint8_t *)L->down_exps->data + (size_t)(EXPR) * down_stride
    if (c->n_expert_used > 0 &&
        !q4_t1_has(m->t1, il, c->n_expert, sel[0]) &&
        !expert_cache_contains(m->ecache, il, sel[0])) {
        int e0 = sel[0];
        if (zc) {
            if (q4_zc_submit(m, il, e0, Q4_LAEXPERT_PTRS(e0),
                             gate_stride, up_stride, down_stride,
                             zpend.base, zpend.pad, zpend.off)) {
                zpend.valid = 1;
                zpend.e = e0;
            }
        }
        if (!zpend.valid && la &&
            q4_expert_submit(m, Q4_LAEXPERT_PTRS(e0),
                             gate_stride, up_stride, down_stride) == 0) {
            expert_cache_touch(m->ecache, il, e0);
            la_expert = e0;
        }
    }
    for (int k = 0; k < c->n_expert_used; k++) {
        int e = sel[k];
        const uint8_t *mgw = (const uint8_t *)L->gate_exps->data + (size_t)e * gate_stride;
        const uint8_t *muw = (const uint8_t *)L->up_exps->data + (size_t)e * up_stride;
        const uint8_t *mdw = (const uint8_t *)L->down_exps->data + (size_t)e * down_stride;
        const uint8_t *gw = mgw, *uw = muw, *dw = mdw;
        uint64_t s0 = dbg ? q4_now_ns() : 0;
        if (cache_on) {
            if (zc && zpend.valid && zpend.e == e) {
                /* consume the zero-copy read: wait + commit; the blob
                 * pointer is pinned across the compute window */
                zpend.valid = 0;
                if (q4_zc_wait(m, il, e, gate_stride, up_stride, down_stride,
                               zpend.base, zpend.pad, zpend.off,
                               &gw, &uw, &dw)) {
                    pinned_e = e;
                    expert_cache_pin(m->ecache, il, e);
                } else {
                    q4_expert_serve(m, il, e, mgw, muw, mdw, gate_stride,
                                    up_stride, down_stride, &gw, &uw, &dw, 1);
                }
            } else if (la && la_expert == e) {
                /* consume the in-flight staging read (it overlapped expert
                 * k-1's compute; only the unfinished tail is exposed) */
                la_expert = -1;
                uint64_t t0 = telemetry_timer_begin();
                uint64_t bytes0 = afio_bytes_read(m->expert_io);
                if (q4_expert_wait_stage(m, gate_stride, up_stride,
                                         down_stride) == 0) {
                    telemetry_add(TELEM_SSD_BYTES,
                                  afio_bytes_read(m->expert_io) - bytes0);
                    telemetry_timer_end(TELEM_TIMER_SSD_NS, t0);
                    gw = m->ec_stage;
                    uw = m->ec_stage + gate_stride;
                    dw = m->ec_stage + gate_stride + up_stride;
                    telemetry_inc(TELEM_EXPERT_MISSES);
                    uint64_t i0 = telemetry_timer_begin();
                    (void) expert_cache_insert(m->ecache, il, e, gw, gate_stride,
                                               uw, up_stride, dw, down_stride);
                    telemetry_timer_end(TELEM_TIMER_INSERT_NS, i0);
                    telemetry_inc(TELEM_STALLS);
                    telemetry_timer_end(TELEM_TIMER_STALL_NS, t0);
                } else {
                    q4_expert_drain(m);
                    q4_expert_serve(m, il, e, mgw, muw, mdw, gate_stride,
                                    up_stride, down_stride, &gw, &uw, &dw, 1);
                }
            } else {
                int was_hit = expert_cache_contains(m->ecache, il, e);
                q4_expert_serve(m, il, e, mgw, muw, mdw, gate_stride, up_stride,
                                down_stride, &gw, &uw, &dw, 1);
                if (was_hit && zc) {
                    /* hit blob pointer is live during compute: guard it
                     * against the next expert's reserve-eviction */
                    pinned_e = e;
                    expert_cache_pin(m->ecache, il, e);
                }
            }
            /* submit expert k+1's slices: the reads overlap expert k's
             * matvecs (3 afio slots in flight, NBUFS=4 leaves 1 spare) */
            if (k + 1 < c->n_expert_used && !zpend.valid && la_expert < 0 &&
                !q4_t1_has(m->t1, il, c->n_expert, sel[k + 1]) &&
                !expert_cache_contains(m->ecache, il, sel[k + 1])) {
                int e1 = sel[k + 1];
                if (zc && q4_zc_submit(m, il, e1, Q4_LAEXPERT_PTRS(e1),
                                       gate_stride, up_stride, down_stride,
                                       zpend.base, zpend.pad, zpend.off)) {
                    zpend.valid = 1;
                    zpend.e = e1;
                } else if (la &&
                           q4_expert_submit(m, Q4_LAEXPERT_PTRS(e1),
                                            gate_stride, up_stride,
                                            down_stride) == 0) {
                    expert_cache_touch(m->ecache, il, e1);
                    la_expert = e1;
                }
            }
        } else if (m->pol_enabled && m->pol_expert_prefetch) {
            q4_mem_willneed(mgw, gate_stride);
            q4_mem_willneed(muw, up_stride);
            q4_mem_willneed(mdw, down_stride);
        }
        if (dbg) { m->dbg_moe_serve_ns += q4_now_ns() - s0; s0 = q4_now_ns(); }
        /* Trace always reports the MAPPED slice: with the cache on, that is
           exactly the residency the cache saves us from paying for. */
        q4_expert_trace(m, il, e, mgw, gate_stride, muw, up_stride, mdw, down_stride);
        int fused = npu_fused_on() && npu_available() &&
                    L->gate_exps->type == Q4_T_IQ1_S &&
                    L->up_exps->type == Q4_T_IQ1_S &&
                    L->down_exps->type == Q4_T_IQ1_S &&
                    (c->n_embd % 256) == 0 && (c->n_ff_exp % 256) == 0;
        {   /* one-shot guard diagnostic while FOLD8_NPU_FUSED is on */
            static int fused_dbg;
            if (!fused_dbg && npu_fused_on()) {
                fused_dbg = 1;
                fprintf(stderr,
                        "[fused-dbg] il=%d e=%d avail=%d types=%u/%u/%u want=%u "
                        "dims=%d/%d fused=%d\n",
                        il, e, npu_available(),
                        L->gate_exps->type, L->up_exps->type, L->down_exps->type,
                        (unsigned) Q4_T_IQ1_S, c->n_embd, c->n_ff_exp, fused);
            }
        }
        if (dbg) { m->dbg_moe_trace_ns += q4_now_ns() - s0; s0 = q4_now_ns(); }
        if (fused &&
            npu_expert_fused_iq1_s(gw, uw, dw, x, (uint64_t) c->n_embd,
                                   (uint64_t) c->n_ff_exp, m->expert_down) ==
                (uint64_t) c->n_embd) {
            /* whole expert FFN done on the NPU in one invoke */
        } else {
            matvec_expert2(m, L->gate_exps->type, gw, L->up_exps->type, uw,
                           c->n_embd, c->n_ff_exp, x, m->expert_gate, m->expert_up);
            swiglu_vec(m->expert_hidden, m->expert_gate, m->expert_up, c->n_ff_exp);
            matvec_expert(m, L->down_exps->type, dw, c->n_ff_exp, c->n_embd,
                          m->expert_hidden, m->expert_down);
        }
        float wk = w[k];
        for (int i = 0; i < c->n_embd; i++) m->moe_out[i] += wk * m->expert_down[i];
        if (dbg) { m->dbg_moe_calc_ns += q4_now_ns() - s0; }
        /* compute window closed: the pinned blob (if any) may be evicted
         * again by the next expert's reserve */
        if (pinned_e >= 0) {
            expert_cache_unpin(m->ecache, il, pinned_e);
            pinned_e = -1;
        }

        if (m->pol_enabled && m->pol_expert_drop) {
            uint16_t *hits = &m->expert_hits[il][e];
            if (*hits < 0xffffu) (*hits)++;
            if (*hits >= (uint16_t) m->pol_hot_hits) {
                /* hot expert: keep its mapped pages resident in RAM */
                q4_mem_willneed(mgw, gate_stride);
                q4_mem_willneed(muw, up_stride);
                q4_mem_willneed(mdw, down_stride);
                m->pol_expert_keeps++;
            } else {
                /* cold expert: give the mapped pages back; with the cache on
                   the resident copy already lives in ecache */
                q4_mem_drop(mgw, gate_stride);
                q4_mem_drop(muw, up_stride);
                q4_mem_drop(mdw, down_stride);
                m->pol_expert_drops++;
            }
        }
    }
    }
#undef Q4_LAEXPERT_PTRS

    if (dbg) d0 = q4_now_ns();
    if (!sh_batch) {
        dense_mv sj[2] = {
            { NULL, L->gate_shexp->type, L->gate_shexp->data, c->n_embd,
              c->n_ff_shexp, x, m->shexp_gate },
            { NULL, L->up_shexp->type, L->up_shexp->data, c->n_embd,
              c->n_ff_shexp, x, m->shexp_up },
        };
        matvec_gpu_batch(m, 2, sj);
        swiglu_vec(m->shexp_hidden, m->shexp_gate, m->shexp_up, c->n_ff_shexp);
        matvec(m, L->down_shexp->type, L->down_shexp->data, c->n_ff_shexp,
               c->n_embd, m->shexp_hidden, m->shexp_down);
    }
    float sg = sigmoid_f(dot_f32((const float *)L->ffn_gate_inp_shexp->data, x, c->n_embd));
    for (int i = 0; i < c->n_embd; i++) out[i] = m->moe_out[i] + sg * m->shexp_down[i];
    if (dbg) m->dbg_moe_shared_ns += q4_now_ns() - d0;
    c->n_expert_used = used_keep;
    if (xdec && m->xpf && il + 1 < c->n_layer)
        xpf_issue(m, il + 1, x, 1);
}

/* ---------- MTP draft (speculative decoding) ---------- */

/* One MTP draft forward: given the main model's captured HC-wide residual h
   (after the last layer, before the output mixer) and the most recently
   emitted token `tok` (whose position is `pos`), produce logits for the token
   after `tok`. Mirrors llama.cpp qwen4exp graph_mtp:
     e  = RMSNorm(enorm, emb(tok))
     hn = RMSNorm(hnorm, h)            [hnorm spans the whole hc_dim vector]
     per stream s: res[s] = eh_proj @ [e; hn_s]
     blk.40 layer: hc_mix(attn) -> dense causal attention (its own KV slot)
                   -> hc_combine -> hc_mix(ffn) -> moe_ffn -> hc_combine
     head: hc_mix(nextn.hc_head_*, no inject) -> shared output head
   The post-FFN residual is left in m->mtp_h as the chained h of the next
   draft step. Returns m->mtp_logits, or NULL when MTP is not loaded. */
static void matmul(qwen4_model *m, uint32_t type, const void *w, uint64_t n_in, uint64_t n_out,
                   const float *A, const int *idx, int T, float *C);
static double dpf_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static double dpf_t[8]; static int dpf_n;
static void dpf_report(void) {
    const char *nm[] = {"embed+norm", "eh_proj", "attn", "ffn-mix", "moe", "head-mix", "head"};
    fprintf(stderr, "draft prof (%d drafts, ms each):", dpf_n);
    for (int i = 0; i < 7; i++) fprintf(stderr, " %s %.3f", nm[i], dpf_n ? dpf_t[i] * 1e3 / dpf_n : 0);
    fprintf(stderr, " | mtp-layer cache hit %ld/%ld\n", dpf_hit, dpf_sel);
}
#define DPF(k) do { if (dpf_on > 0) { double _t = dpf_now(); dpf_t[k] += _t - dpf_l; dpf_l = _t; } } while (0)
/* FOLD8_DRAFT_HEAD=cpu|gpu|npu (default cpu, 2026-12-24): where the draft's
 * output head (nv rows, ~47% of a draft) runs. gpu: its own OpenCL copy of
 * the rows; npu: the npu_mb mailbox worker with the last FOLD8_DRAFT_FRAC
 * (default 1) of the rows, the CPU pool doing the rest at the same time.
 * Verify always scores on the CPU, so only acceptance can move. */
static long dho_jobs, dho_fail; static double dho_us;
static const char *dho_name = "cpu";
static void dho_report(void) { fprintf(stderr, "draft head: %s, %ld jobs, %.2f ms each, %ld fallbacks\n", dho_name, dho_jobs, dho_jobs ? dho_us / dho_jobs / 1e3 : 0.0, dho_fail); }
static uint64_t draft_nv(qwen4_model *m) {
    static int dv = -1;
    if (dv < 0) { const char *e = getenv("FOLD8_MTP_DRAFT_VOCAB"); dv = e ? atoi(e) : 131072; if (dv < 0) dv = 0; }
    return dv > 0 && dv < m->c.n_vocab ? (uint64_t) dv : (uint64_t) m->c.n_vocab;
}
static int draft_head_offload(qwen4_model *m, uint64_t nv, int setup) {
    static int mode = -1; static gpu_head *g; static npu_q4k *h;
    const uint64_t ni = (uint64_t) m->c.n_embd;
    if (mode < 0) {
        const char *e = getenv("FOLD8_DRAFT_HEAD");
        mode = 0;
        if (e && !strcmp(e, "gpu") && m->out_w->type == Q4_T_Q4_K) {
            g = gpu_head_create(m->out_w->data, ni, nv);
            if (g) mode = 1;
        } else if (e && !strcmp(e, "npu") && m->out_w->type == Q4_T_Q4_K) {
            const char *f = getenv("FOLD8_DRAFT_FRAC");
            double fr = f && *f ? atof(f) : 1.0;
            if (!(fr > 0 && fr <= 1)) fr = 1.0;
            uint64_t r0 = (uint64_t) ((double) nv * (1.0 - fr)) & ~(uint64_t) 31;
            size_t need = (size_t) ((nv - r0 + 31) / 32) * (ni / 256) * 4864 + (8u << 20);
            if (npu_mb_ready() || npu_mb_init(need) == 0) h = npu_q4k_register(m->out_w->data, ni, r0, nv);
            if (h) mode = 2;
        }
        if (e && *e && strcmp(e, "cpu")) {
            dho_name = mode == 1 ? "gpu" : mode == 2 ? "npu" : "cpu (offload unavailable)";
            atexit(dho_report);
        }
    }
    if (setup || !mode) return 0;
    uint64_t t0 = q4_now_ns();
    if (mode == 1) {
        if (gpu_head_matvec(g, m->hc_mixed, m->mtp_logits) == 0) { dho_jobs++; dho_us += (q4_now_ns() - t0) / 1e3; return 1; }
        dho_fail++; return 0;
    }
    if (mode == 2) {
        if (npu_q4k_submit(h, m->hc_mixed, NULL, 1, m->mtp_logits, (size_t) nv) != 0) { dho_fail++; return 0; }
        uint64_t r0 = npu_q4k_r0(h);
        if (r0) matvec_cpu(m, m->out_w->type, m->out_w->data, ni, r0, m->hc_mixed, m->mtp_logits);
        if (npu_q4k_wait() != 0) { dho_fail++; return 0; }
        dho_jobs++; dho_us += (q4_now_ns() - t0) / 1e3; return 1;
    }
    return 0;
}
static void mtp_flush(qwen4_model *m, int pos_lt);
static void mtp_fill_check(qwen4_model *m, int tok, int pos, const float *h);
float *qwen4_mtp_draft(qwen4_model *m, int tok, const float *h_in, int pos) {
    q4_cfg *c = &m->c;
    if (dpf_on == 0) { dpf_on = getenv("FOLD8_DRAFT_PROF") ? 1 : -1; if (dpf_on > 0) atexit(dpf_report); }
    double dpf_l = dpf_on > 0 ? dpf_now() : 0;
    if (dpf_on > 0) dpf_n++;
    q4_layer *L = &m->L[c->n_layer];
    if (!m->mtp_ok || !h_in || !L->hc_attn_norm) return NULL;
    if (pos < 0 || pos >= c->n_ctx) return NULL;

    if (mm_pos) mm_note(m, &tok, 1, pos);
    if (m->mtp_fill) { mtp_flush(m, pos); m->mtp_drafted = pos; }

    /* 1. token embedding -> enorm */
    size_t rb = q4_row_bytes(m->tok_embd->type, c->n_embd);
    q4_dequant_row(m->tok_embd->type,
                   (const uint8_t *) m->tok_embd->data + (size_t) tok * rb,
                   m->x, (uint64_t) c->n_embd);
    rmsnorm_f(m->x, (const float *) m->mtp_enorm->data, m->mtp_e_norm,
              c->n_embd, c->rms_eps);

    /* 2. hnorm: one RMS over the full HC-wide vector */
    rmsnorm_f(h_in, (const float *) m->mtp_hnorm->data, m->mtp_h_norm,
              c->hc_dim, c->rms_eps);
    DPF(0);

    /* 3. eh_proj per stream: [e; hn_s] -> res[s] */
    static int ehb = -1;
    if (ehb < 0) ehb = q4_env_flag("FOLD8_MTP_EH_BATCH", 1);
    for (int s = 0; s < c->hc; s++) {
        float *ein = m->mtp_eh_in + (size_t) s * 2 * c->n_embd;
        memcpy(ein, m->mtp_e_norm, (size_t) c->n_embd * sizeof(float));
        memcpy(ein + c->n_embd, m->mtp_h_norm + (size_t) s * c->n_embd,
               (size_t) c->n_embd * sizeof(float));
        if (!ehb)
            matvec(m, m->mtp_eh_proj->type, m->mtp_eh_proj->data,
                   (uint64_t) 2 * c->n_embd, (uint64_t) c->n_embd, ein,
                   m->mtp_res + (size_t) s * c->n_embd);
    }
    /* one batched pass over eh_proj for all hc streams (weights streamed
     * once instead of hc times); draft-only, so it can only move acceptance */
    if (ehb)
        matmul(m, m->mtp_eh_proj->type, m->mtp_eh_proj->data, (uint64_t) 2 * c->n_embd,
               (uint64_t) c->n_embd, m->mtp_eh_in, NULL, c->hc, m->mtp_res);
    DPF(1);

    /* 4. attention half-block (blk.40, own KV slot) */
    hc_mix(m, L->hc_attn_norm, L->hc_attn_down, L->hc_attn_up, NULL, NULL,
           m->mtp_res, m->hc_mixed, m->inject);
    qsa_layer(m, L, pos, m->hc_mixed, m->block_out);
    hc_combine_res(m, m->mtp_res, m->block_out, m->inject);
    DPF(2);

    /* 5. FFN half-block */
    hc_mix(m, L->hc_ffn_norm, L->hc_ffn_down, L->hc_ffn_up, NULL, NULL,
           m->mtp_res, m->hc_mixed, m->inject);
    DPF(3);
    {   /* FOLD8_DRAFT_TOPK=<k>: the draft's MoE uses only its top-k
         * experts (renormalized as FOLD8_MOE_TOPK does). Only the draft
         * guess changes - verify scores every token at full top-8, so
         * output is unchanged; acceptance can move. */
        static int dk = -1;
        if (dk < 0) dk = q4_env_int("FOLD8_DRAFT_TOPK", 0);
        int keep = c->n_expert_used;
        if (dk >= 1 && dk < keep) c->n_expert_used = dk;
        moe_ffn(m, c->n_layer, L, m->hc_mixed, m->block_out);
        c->n_expert_used = keep;
    }
    hc_combine_res(m, m->mtp_res, m->block_out, m->inject);
    DPF(4);

    {
        static int ck = -1;
        if (ck < 0) ck = q4_env_flag("FOLD8_MTP_FILL_CHECK", 0);
        if (ck && m->mtp_fill) mtp_fill_check(m, tok, pos, h_in);
    }
    /* 6. chained h for the next draft step */
    memcpy(m->mtp_h, m->mtp_res, (size_t) c->hc_dim * sizeof(float));

    /* 7. head: nextn hc_head mix (no inject) + shared output head */
    hc_mix(m, m->mtp_hc_head_norm, m->mtp_hc_head_down, m->mtp_hc_head_up,
           NULL, NULL, m->mtp_res, m->hc_mixed, NULL);
    if (!(m->gpu && !m->gpu_failed &&
          gpu_head_matvec(m->gpu, m->hc_mixed, m->mtp_logits) == 0)) {
        DPF(5);
        /* FOLD8_MTP_DRAFT_VOCAB=<n> (default 131072, PolyStrata's drafter
         * prefix; 0 = full vocab): the draft only guesses among the first n
         * token ids (contiguous head rows, ~half the head bytes). The verify
         * forward always scores the full vocabulary, so output is unchanged;
         * only acceptance can move. */
        uint64_t nv = draft_nv(m);
        if (!draft_head_offload(m, nv, 0))
        matvec(m, m->out_w->type, m->out_w->data, c->n_embd,
               nv, m->hc_mixed, m->mtp_logits);
        for (uint64_t i = nv; i < (uint64_t) c->n_vocab; i++) m->mtp_logits[i] = -1e30f;
        DPF(6);
    }
    return m->mtp_logits;
}

void qwen4_mtp_fill_report(void) {
    if (mtpf_n[0] + mtpf_n[1])
        fprintf(stderr, "[mtp] draft context: prompt %ld rows %.0f ms, decode %ld rows %.2f ms each\n",
                mtpf_n[1], 1e3 * mtpf_s[1], mtpf_n[0], mtpf_n[0] ? 1e3 * mtpf_s[0] / mtpf_n[0] : 0.0);
}
int qwen4_mtp_ok(const qwen4_model *m) { return m ? m->mtp_ok : 0; }
const float *qwen4_mtp_h(const qwen4_model *m) { return m ? m->mtp_h : NULL; }
float *qwen4_mtp_logits(const qwen4_model *m) {
    return (float *) (m ? m->mtp_logits : NULL);
}

/* ---------- batched prefill ---------- */

/* Same accumulation order as q4_dot_row's generic path (since 2026-12-18
   the canonical 16-lane NEON order, previously one running float sum) over
   the dequantized row (F32 rows use dot_f32, exactly like
   q4_dot_row). Keeping this identical is what makes a batched projection
   match the sequential matvec. */
static float row_dot_exact(uint32_t type, const float *w, const float *x, uint64_t n) {
    if (type == Q4_T_F32) return dot_f32(w, x, (int)n);
    /* q4_dot_row's canonical 16-lane order (quant.c); serial under
     * FOLD8_DOT_SERIAL=1, exactly like q4_dot_row. */
    return q4_dot_f32_canon(w, x, n);
}

typedef struct {
    uint32_t type;
    const uint8_t *w;
    uint64_t n_in, n_out;
    const float *A;      /* [rows][n_in] */
    const int *idx;      /* optional: A row for token t is idx[t] */
    float *C;            /* [T][n_out] */
    int T;
    float *scratch;      /* [nt][scratch_stride], dequantized weight row */
    int scratch_stride;
    float *blk;          /* [nt][MM_RB][scratch_stride] row block, or NULL */
} mm_job;

/* One weight row r against T tokens (C[t*n_out + r]); ws = scratch row.
 * Shared by mm_worker and the batched-MoE workers so both stay identical. */
static void mm_row(uint32_t type, const uint8_t *p, uint64_t n_in, uint64_t n_out,
                   const float *A, const int *idx, int T, float *C, uint64_t r, float *ws) {
    q4_dequant_row(type, p, ws, n_in);   /* once per weight row */
    int t = 0;
    if (type != Q4_T_F32) {
        /* 4 tokens per pass over ws: each weight load feeds 4 dots.
         * Bit-identical to row_dot_exact per token (quant.c). */
        for (; t + 4 <= T; t += 4) {
            const float *xp[4];
            for (int k = 0; k < 4; k++)
                xp[k] = A + (size_t)(idx ? idx[t + k] : t + k) * n_in;
            float o[4];
            q4_dot_f32_canon_x4(ws, xp, n_in, o);
            for (int k = 0; k < 4; k++) C[(size_t)(t + k) * n_out + r] = o[k];
        }
    }
    for (; t < T; t++) {
        const float *x = A + (size_t)(idx ? idx[t] : t) * n_in;
        C[(size_t)t * n_out + r] = row_dot_exact(type, ws, x, n_in);
    }
}

/* Cache blocking (2026-12-18): MM_RB weight rows are dequantized together
 * and every 4-token tile is dotted against all of them while it is in L1.
 * Per-row streaming re-read the whole activation block (T x n_in f32, ~1 MB
 * at T=128) once per weight row, so 6 threads saturated the shared cache
 * (~30 GMAC/s total vs ~25 for one thread). Each (row, token) dot is still
 * q4_dot_f32_canon_x4 / row_dot_exact over the same dequantized row, so the
 * result is bit-identical; only the loop order across rows/tokens changed. */
#define MM_RB 8
static void mm_worker(void *arg, int tid, int nt, int n) {
    mm_job *j = (mm_job *)arg;
    uint64_t r0 = (uint64_t)n * (uint64_t)tid / (uint64_t)nt;
    uint64_t r1 = (uint64_t)n * (uint64_t)(tid + 1) / (uint64_t)nt;
    size_t rb = q4_row_bytes(j->type, j->n_in);
    const uint8_t *p = j->w + (size_t)r0 * rb;
    if (j->type == Q4_T_F32 || !j->blk || j->T < 4) {
        float *ws = j->scratch + (size_t)tid * j->scratch_stride;
        for (uint64_t r = r0; r < r1; r++, p += rb)
            mm_row(j->type, p, j->n_in, j->n_out, j->A, j->idx, j->T, j->C, r, ws);
        return;
    }
    const uint64_t K = j->n_in;
    float *wb = j->blk + (size_t)tid * MM_RB * j->scratch_stride;
    for (uint64_t rr = r0; rr < r1; rr += MM_RB) {
        int nb = (int)(r1 - rr < MM_RB ? r1 - rr : MM_RB);
        for (int k = 0; k < nb; k++, p += rb)
            q4_dequant_row(j->type, p, wb + (size_t)k * K, K);
        int t = 0;
        for (; t + 4 <= j->T; t += 4) {
            const float *xp[4];
            for (int q = 0; q < 4; q++)
                xp[q] = j->A + (size_t)(j->idx ? j->idx[t + q] : t + q) * K;
            for (int k = 0; k < nb; k++) {
                float o[4];
                q4_dot_f32_canon_x4(wb + (size_t)k * K, xp, K, o);
                for (int q = 0; q < 4; q++) j->C[(size_t)(t + q) * j->n_out + rr + k] = o[q];
            }
        }
        for (; t < j->T; t++) {
            const float *x = j->A + (size_t)(j->idx ? j->idx[t] : t) * K;
            for (int k = 0; k < nb; k++)
                j->C[(size_t)t * j->n_out + rr + k] = row_dot_exact(j->type, wb + (size_t)k * K, x, K);
        }
    }
}

/* FOLD8_MM_BLOCK=0 restores per-row streaming in mm_worker. */
static int mm_blk_on(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("FOLD8_MM_BLOCK"); v = e ? strcmp(e, "0") != 0 : 1; }
    return v;
}

/* FOLD8_PF_PROF=1: wall time and MACs of batched (T>=2) matmuls per weight
 * type, printed at exit. Diagnostic only; off by default. */
static double pf_sec[32], pf_macs[32];
static long pf_calls[32];
enum { PFS_EMBED, PFS_PLE, PFS_HC, PFS_GDN, PFS_QSA, PFS_MOE, PFS_MOE_ROUTED, PFS_HEAD,
       PFS_MOE_LOAD, PFS_MOE_GU, PFS_MOE_DOWN, PFS_GDN_IN, PFS_GDN_PRE, PFS_GDN_REC, PFS_GDN_OUT,
       PFS_QSA_IN, PFS_QSA_PREP, PFS_QSA_SEL, PFS_QSA_ATT, PFS_QSA_OUT, PFS_N };
static double pf_stage[PFS_N];
/* prefill expert-load stats (FOLD8_PF_PROF): hot/cold experts, slots,
 * bytes read, time blocked in the cold waits, layers */
static double pfx_wait, pfx_bytes; static long pfx_hot, pfx_cold, pfx_layers, pfx_slots;
static struct { uint32_t type; uint64_t n_in, n_out; int T; long calls; double sec; } pf_shape[64];
static void pf_shape_add(uint32_t type, uint64_t n_in, uint64_t n_out, int T, double sec) {
    for (int i = 0; i < 64; i++) {
        if (!pf_shape[i].calls) { pf_shape[i].type = type; pf_shape[i].n_in = n_in; pf_shape[i].n_out = n_out; pf_shape[i].T = T; }
        if (pf_shape[i].type == type && pf_shape[i].n_in == n_in && pf_shape[i].n_out == n_out && pf_shape[i].T == T) {
            pf_shape[i].calls++; pf_shape[i].sec += sec; return; }
    }
}
static double pfv_wait, pfv_load; static double pfv_t[10], pfv_r[2]; static double pf_pool[32]; static long pf_flt[32];
#include <sys/resource.h>
static long pf_majflt(void) { struct rusage r; getrusage(RUSAGE_THREAD, &r); return r.ru_majflt; } static long pfv_hot, pfv_cold, pfv_layers;
/* routed-expert overhead breakdown (FOLD8_PF_PROF) */
static double pfo_i_mm, pfo_i_topk, pfo_i_res, pfo_r_mm;
static double pfo_route, pfo_gather, pfo_xq, pfo_issue, pfo_hq, pfo_pack, pfo_accum, pfo_tail;
static const char *pf_stage_name[PFS_N] = { "embed", "ple", "hc mix/combine", "linear-attn (gdn)",
    "full-attn (qsa)", "moe total", "  routed experts", "head",
    "    expert load", "    gate+up", "    down",
    "  gdn in-proj", "  gdn conv/norm", "  gdn recurrence", "  gdn out-proj",
    "  qsa in-proj", "  qsa norm/rope/kv", "  qsa index", "  qsa attention", "  qsa out-proj" };
static double pf_now(void);
static double pf_t0;
#define PF_LAP(stage) do { if (pf_on()) { double n_ = pf_now(); if ((stage) >= 0) pf_stage[(stage) >= 0 ? (stage) : 0] += n_ - pf_t0; pf_t0 = n_; } } while (0)
static double pf_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void pf_report(void) {
    double st = 0;
    for (int i = 0; i < PFS_N; i++) if (i != PFS_MOE_ROUTED && i < PFS_MOE_LOAD) st += pf_stage[i];
    fprintf(stderr, "pf prof: batched prefill stages total %.2f s\n", st);
    for (int i = 0; i < PFS_N; i++)
        fprintf(stderr, "  %-20s %7.2f s  (pool %.2f, serial %.2f, main majflt %ld)\n", pf_stage_name[i], pf_stage[i], pf_pool[i], pf_stage[i] - pf_pool[i], pf_flt[i]);
    double tot = 0;
    for (int i = 0; i < 32; i++) tot += pf_sec[i];
    if (pfx_layers)
        fprintf(stderr, "pf prof: experts %ld layers, %.1f distinct/layer (%.1f hot, %.1f cold), %.1f slots/expert; "
                "read %.0f MiB, blocked %.2f s (%.2f GB/s while blocked)\n",
                pfx_layers, (double)(pfx_hot + pfx_cold) / pfx_layers, (double)pfx_hot / pfx_layers,
                (double)pfx_cold / pfx_layers, (double)pfx_slots / (pfx_hot + pfx_cold + !(pfx_hot + pfx_cold)),
                pfx_bytes / 1048576.0, pfx_wait, pfx_wait > 0 ? pfx_bytes / pfx_wait / 1e9 : 0);
    if (pfv_layers)
        fprintf(stderr, "pf prof: small-T (verify) %ld layers, %.2f hot %.2f cold/layer, load %.2f s, cold wait %.2f s\n",
                pfv_layers, (double)pfv_hot / pfv_layers, (double)pfv_cold / pfv_layers, pfv_load, pfv_wait);
    if (pfv_layers)
        fprintf(stderr, "pf prof: small-T moe s: router %.2f gather %.2f submit %.2f hot %.2f coldloop %.2f final %.2f tail %.2f accum %.2f shared %.2f\n",
                pfv_t[0], pfv_t[1], pfv_t[2], pfv_t[3], pfv_t[4], pfv_t[5], pfv_t[6], pfv_t[7], pfv_t[8]);
    if (pfv_layers) fprintf(stderr, "pf prof: small-T router matmul %.2f s, xquant %.2f s\n", pfv_r[0], pfv_t[9]);
    if (smr_prof > 0)
        fprintf(stderr, "pf prof: sme_rows thread-time: dequant(+fused pack) %.2f pack %.2f gemm %.2f s\n",
                smr_ns[0] * 1e-9, smr_ns[1] * 1e-9, smr_ns[2] * 1e-9);
    fprintf(stderr, "pf prof: routed overhead: route %.2f gather %.2f xq %.2f xpf-issue %.2f hq %.2f "
            "sme-pack %.2f accum %.2f tail(unpin/insert) %.2f s\n",
            pfo_route, pfo_gather, pfo_xq, pfo_issue, pfo_hq, pfo_pack, pfo_accum, pfo_tail);
    fprintf(stderr, "pf prof: xpf-issue = matmul %.2f topk %.2f reserve/submit %.2f s; route matmul %.2f s\n", pfo_i_mm, pfo_i_topk, pfo_i_res, pfo_r_mm);
    if (xpf_issued)
        fprintf(stderr, "pf prof: xpf issued %ld committed %ld used %ld (%.0f%%), commit wait %.2f s\n",
                xpf_issued, xpf_committed, xpf_used, 100.0 * xpf_used / xpf_issued, xpf_wait_s);
    fprintf(stderr, "pf prof: batched matmul total %.2f s\n", tot);
    for (int i = 0; i < 64 && pf_shape[i].calls; i++) if (pf_shape[i].T <= 3) {
        double by = (double)q4_row_bytes(pf_shape[i].type, pf_shape[i].n_in) * pf_shape[i].n_out;
        fprintf(stderr, "  shape type %2u %6llu x %6llu T=%d: %6ld calls %6.3f s  %6.1f us/call  %5.1f GB/s\n",
                pf_shape[i].type, (unsigned long long)pf_shape[i].n_in, (unsigned long long)pf_shape[i].n_out, pf_shape[i].T,
                pf_shape[i].calls, pf_shape[i].sec, pf_shape[i].sec / pf_shape[i].calls * 1e6,
                by * pf_shape[i].calls / pf_shape[i].sec / 1e9);
    }
    for (int i = 0; i < 32; i++) if (pf_calls[i]) {
        q4_type_info ti; const char *nm = q4_type_get((uint32_t)i, &ti) == 0 ? ti.name : "?";
        fprintf(stderr, "  %-8s %6ld calls %7.2f s  %6.2f GMAC/s\n", nm, pf_calls[i], pf_sec[i],
                pf_macs[i] / pf_sec[i] / 1e9);
    }
}
static int pf_on(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("FOLD8_PF_PROF"); v = e && *e && strcmp(e, "0"); if (v) atexit(pf_report); }
    return v;
}

/* C[t][o] = dot(W[o], A[row(t)]) for W [n_in, n_out]. The weight row is
   dequantized once and reused for all T tokens. */
/* Batched KQ8 int16 (SMMLA) for T > 1: tokens quantized to interleaved
 * hi/lo once; each row pair is dotted against every token while it is in
 * L1. Per token bit-identical to the T=1 matvec kq8==3 path, so batched
 * prefill / MTP verify share decode's numerics. FOLD8_KQ8_BATCH=0 keeps
 * the f32 mm_worker. */
typedef struct {
    uint32_t type; const uint8_t *w; uint64_t n_in, n_out;
    const int8_t *xhl; const float *dy, *bs; float *C; int T;
    _Atomic uint64_t next; uint64_t chunk;
    const uint8_t *dsc; size_t dsc_nsb;   /* FOLD8_KQ_PRE scales or NULL */
    int i8;   /* FOLD8_KQ8_I8: xhl holds int8 token pairs (q4_quant_2tok_i8) */
} mmhl_job;

static void mmhl_range(mmhl_job *j, uint64_t r0, uint64_t r1);
static void mmhl_worker(void *arg, int tid, int nt, int n) {
    mmhl_job *j = (mmhl_job *)arg;
    if (j->chunk) {
        for (;;) {
            uint64_t a = atomic_fetch_add_explicit(&j->next, j->chunk, memory_order_relaxed);
            if (a >= (uint64_t)n) break;
            mmhl_range(j, a, a + j->chunk < (uint64_t)n ? a + j->chunk : (uint64_t)n);
        }
        return;
    }
    mmhl_range(j, (uint64_t)n * (uint64_t)tid / (uint64_t)nt,
               (uint64_t)n * (uint64_t)(tid + 1) / (uint64_t)nt);
}
static int q8_i8x2_on(void) {
    static int v = -1;
    if (v < 0) v = q4_env_flag("FOLD8_Q8_I8", 1);
    return v && kq8_i8x2_on();
}

static void mmhl_range(mmhl_job *j, uint64_t r0, uint64_t r1) {
    size_t rb = q4_row_bytes(j->type, j->n_in);
    uint64_t nb = j->n_in / 32;
    if (j->type == Q4_T_Q8_0 && j->i8) {
        q8_0_dot_range_i8x2(j->w, (uint64_t)rb, (int)nb, (int)r0, (int)r1,
                            j->xhl, j->dy, (size_t)nb, j->T, j->C, (int)j->n_out);
        return;
    }
    if (q4_is_extra_hl(j->type)) {
        q4_hl_mt_fn kmt = q4_hl_mt_for(j->type);
        for (uint64_t r = r0; r < r1; r += 2) {
            const uint8_t *w0 = j->w + (size_t)r * rb;
            const uint8_t *w1 = r + 1 < r1 ? w0 + rb : w0;
            for (int t0 = 0; t0 < j->T; t0 += 4) {
                int nt = j->T - t0 < 4 ? j->T - t0 : 4;
                const int8_t *xs[4]; const float *dys[4], *bss[4];
                for (int t = 0; t < nt; t++) {
                    xs[t] = j->xhl + (size_t)(t0 + t) * 2 * j->n_in;
                    dys[t] = j->dy + (size_t)(t0 + t) * nb;
                    bss[t] = j->bs + (size_t)(t0 + t) * nb;
                }
                float o[8];
                kmt(w0, w1, xs, dys, bss, j->n_in, nt, o);
                for (int t = 0; t < nt; t++) {
                    j->C[(size_t)(t0 + t) * j->n_out + r] = o[2 * t];
                    if (r + 1 < r1) j->C[(size_t)(t0 + t) * j->n_out + r + 1] = o[2 * t + 1];
                }
            }
        }
        return;
    }
    for (uint64_t r = r0; r < r1; r += 2) {
        const uint8_t *w0 = j->w + (size_t)r * rb;
        const uint8_t *w1 = r + 1 < r1 ? w0 + rb : w0;
        const uint8_t *d0 = j->dsc ? j->dsc + (size_t) r * j->dsc_nsb * 16 : NULL;
        const uint8_t *d1 = d0 ? (r + 1 < r1 ? d0 + j->dsc_nsb * 16 : d0) : NULL;
        if (j->i8) {
            /* token pairs: pair p at xhl + p*2*n_in, dy/bs of token t at t*nb */
            for (int t0 = 0; t0 < j->T; t0 += 2) {
                float o[4];
                q4_dot_2row_kq8_i8x2(j->type, w0, w1, d0, d1, j->xhl + (size_t)t0 * j->n_in,
                                     j->dy + (size_t)t0 * nb, j->bs + (size_t)t0 * nb,
                                     nb, j->n_in, o);
                int nt = j->T - t0 < 2 ? 1 : 2;
                for (int t = 0; t < nt; t++) {
                    j->C[(size_t)(t0 + t) * j->n_out + r] = o[2 * t];
                    if (r + 1 < r1) j->C[(size_t)(t0 + t) * j->n_out + r + 1] = o[2 * t + 1];
                }
            }
            continue;
        }
        /* multi-token kernel: weights unpacked once per row pair per block
         * for up to 4 tokens (bit-identical per token to the T=1 kernel) */
        for (int t0 = 0; t0 < j->T; t0 += 4) {
            int nt = j->T - t0 < 4 ? j->T - t0 : 4;
            float o[8];
            if (d0)
                q4_dot_2row_kq8_hl_pre_mt(j->type, w0, w1, d0, d1,
                                          j->xhl + (size_t)t0 * 2 * j->n_in,
                                          2 * j->n_in, j->dy + (size_t)t0 * nb,
                                          j->bs + (size_t)t0 * nb, nb, j->n_in, nt, o);
            else
                q4_dot_2row_kq8_hl_mt(j->type, w0, w1, j->xhl + (size_t)t0 * 2 * j->n_in,
                                      2 * j->n_in, j->dy + (size_t)t0 * nb,
                                      j->bs + (size_t)t0 * nb, nb, j->n_in, nt, o);
            for (int t = 0; t < nt; t++) {
                j->C[(size_t)(t0 + t) * j->n_out + r] = o[2 * t];
                if (r + 1 < r1) j->C[(size_t)(t0 + t) * j->n_out + r + 1] = o[2 * t + 1];
            }
        }
    }
}

/* int8 pairs for T tokens: xi [(T+1)/2 * 2 * n_in], dy/bs [(T+1) * nb];
 * an odd last token is paired with itself */
static void mm_quant_i8(const float *A, const int *idx, int T, uint64_t n_in,
                        int8_t *xi, float *dy, float *bs) {
    uint64_t nb = n_in / 32;
    for (int t = 0; t < T; t += 2) {
        const float *a0 = A + (size_t)(idx ? idx[t] : t) * n_in;
        const float *a1 = t + 1 < T ? A + (size_t)(idx ? idx[t + 1] : t + 1) * n_in : a0;
        q4_quant_2tok_i8(a0, a1, xi + (size_t)t * n_in, dy + (size_t)t * nb,
                         bs + (size_t)t * nb, nb, n_in);
    }
}
static int mm_int16_batch_on(void) {
    static int v = -1;
    if (v < 0) v = q4_env_flag("FOLD8_KQ8_BATCH", 1);
    return v;
}

/* BF16 batched rows via bfdot (same kernel as the T=1 matvec P1 path), so
 * batched PLE projections equal decode's numerics. */
typedef struct {
    const uint8_t *w; size_t rb; uint64_t n_in, n_out;
    const uint16_t *xb, *xblo; float *C; int T;
    _Atomic uint64_t next; uint64_t chunk;
} mmbf_job;
static void mmbf_worker(void *arg, int tid, int nt, int n) {
    mmbf_job *j = (mmbf_job *)arg; (void)tid; (void)nt;
    for (;;) {
        uint64_t r0 = atomic_fetch_add_explicit(&j->next, j->chunk, memory_order_relaxed);
        if (r0 >= (uint64_t)n) break;
        uint64_t r1 = r0 + j->chunk < (uint64_t)n ? r0 + j->chunk : (uint64_t)n;
        if (j->T == 2) {
            for (uint64_t r = r0; r < r1; r++) {
                float o0, o1;
                if (j->xblo)
                    q4_dot_row_bf16_t2x2(j->w + r * j->rb,
                                         j->xb, j->xblo,
                                         j->xb + j->n_in, j->xblo + j->n_in,
                                         j->n_in, &o0, &o1);
                else
                    q4_dot_row_bf16_t2(j->w + r * j->rb,
                                       j->xb, j->xb + j->n_in,
                                       j->n_in, &o0, &o1);
                j->C[r] = o0;
                j->C[j->n_out + r] = o1;
            }
        } else {
            for (uint64_t r = r0; r < r1; r++)
                for (int t = 0; t < j->T; t++)
                    j->C[(size_t)t * j->n_out + r] = j->xblo
                        ? q4_dot_row_bf16(j->w + r * j->rb, j->xb + (size_t)t * j->n_in, j->n_in) +
                          q4_dot_row_bf16(j->w + r * j->rb, j->xblo + (size_t)t * j->n_in, j->n_in)
                        : q4_dot_row_bf16(j->w + r * j->rb, j->xb + (size_t)t * j->n_in, j->n_in);
        }
    }
}

static int matmul_int16(qwen4_model *m, uint32_t type, const void *w,
                        uint64_t n_in, uint64_t n_out,
                        const float *A, const int *idx, int T, float *C) {
    if (!mm_int16_batch_on()) return 0;
    if (type == Q4_T_BF16 && bf16_dot_on()) {
        int two = bf16_dot_on() == 2;
        static uint16_t *xb_buf; static size_t xb_cap;
        size_t need = (size_t)T * n_in * (two ? 2 : 1);
        if (need > xb_cap) {
            uint16_t *p = (uint16_t *)realloc(xb_buf, need * sizeof(uint16_t));
            if (!p) return 0;
            xb_buf = p; xb_cap = need;
        }
        uint16_t *xb = xb_buf;
        uint16_t *xl = two ? xb + (size_t)T * n_in : NULL;
        for (int t = 0; t < T; t++) {
            const float *a = A + (size_t)(idx ? idx[t] : t) * n_in;
            if (two) q4_f32_to_bf16x2(a, xb + (size_t)t * n_in, xl + (size_t)t * n_in, n_in);
            else q4_f32_to_bf16(a, xb + (size_t)t * n_in, n_in);
        }
        mmbf_job j = { (const uint8_t *)w, q4_row_bytes(type, n_in), n_in, n_out, xb, xl, C, T, 0,
                       m->pool ? dyn_chunk(n_out, pool_size(m->pool)) : n_out };
        if (m->pool && pool_size(m->pool) > 1 && n_out >= 64)
            pool_run(m->pool, mmbf_worker, &j, (int)n_out);
        else
            mmbf_worker(&j, 0, 1, (int)n_out);
        return 1;
    }
    if (type == Q4_T_Q8_0 && q8_sdot_on() == 2 && (n_in % QK8_0) == 0) {
        if (q8_i8x2_on() && T <= kq8_i8_maxt())
            q8_0_matmul_i8x2(w, (int)n_out, (int)n_in, A, idx, T, C, m->pool);
        else
            q8_0_matmul_hl(w, (int)n_out, (int)n_in, A, idx, T, C, m->pool);
        return 1;
    }
    const int extra_hl = q4_is_extra_hl(type) && iq1_int8_mode() == 3 &&
                         !(kq8_nohead_on() && n_out == (uint64_t)m->c.n_vocab) &&
                         (n_in % 256) == 0;
    if (!extra_hl &&
        !((type == Q4_T_Q4_K || type == Q4_T_Q5_K) && kq8_sdot_on() &&
          kq8_i16_mode() == 1 && m->kq8_en_mask == 7 && !kq8_nohead_on() &&
          (n_in % 256) == 0))
        return 0;
    uint64_t nb = n_in / 32;
    const int i8 = !extra_hl && kq8_i8x2_on() && T <= kq8_i8_maxt();
    static int8_t *s_xhl; static size_t s_xhl_cap;
    static float *s_dy, *s_bs; static size_t s_f_cap;
    size_t need_x = (size_t)(T + 1) * 2 * n_in;
    size_t need_f = (size_t)(T + 1) * nb;
    if (need_x > s_xhl_cap) {
        int8_t *p = (int8_t *)realloc(s_xhl, need_x);
        if (!p) return 0;
        s_xhl = p; s_xhl_cap = need_x;
    }
    if (need_f > s_f_cap) {
        float *p1 = (float *)realloc(s_dy, need_f * sizeof(float));
        float *p2 = (float *)realloc(s_bs, need_f * sizeof(float));
        if (!p1 || !p2) { if (p1) s_dy = p1; if (p2) s_bs = p2; return 0; }
        s_dy = p1; s_bs = p2; s_f_cap = need_f;
    }
    int8_t *xhl = s_xhl; float *dy = s_dy, *bs = s_bs;
    if (i8) mm_quant_i8(A, idx, T, n_in, xhl, dy, bs);
    else
    for (int t = 0; t < T; t++)
        q4_quant_row_q8k_hl(A + (size_t)(idx ? idx[t] : t) * n_in,
                            xhl + (size_t)t * 2 * n_in, dy + (size_t)t * nb,
                            bs + (size_t)t * nb, n_in);
    size_t dnsb = 0;
    const uint8_t *dsc = kq_dsc_find(m, w, &dnsb);
    uint64_t cpu_rows = n_out;
    npu_q4k *nh = NULL;
    if (type == Q4_T_Q4_K && T <= 4 && n_out >= 1024 && !i8 && npu_mb_ready()) {
        nh = npu_split_get(w, n_in, n_out);
        if (nh && npu_q4k_submit(nh, A, idx, T, C, n_out) == 0) cpu_rows = npu_q4k_r0(nh);
        else { if (nh) npu_fail++; nh = NULL; }
    }
    mmhl_job j = { type, (const uint8_t *)w, n_in, n_out, xhl, dy, bs, C, T, 0,
                   dyn_rows_on() && m->pool ? dyn_chunk(cpu_rows, pool_size(m->pool)) : 0,
                   dsc, dnsb, i8 };
    struct timespec n0, n1, n2;
    if (nh) clock_gettime(CLOCK_MONOTONIC, &n0);
    if (m->pool && pool_size(m->pool) > 1 && cpu_rows >= 64)
        pool_run(m->pool, mmhl_worker, &j, (int)cpu_rows);
    else
        mmhl_worker(&j, 0, 1, (int)cpu_rows);
    if (nh) {
        clock_gettime(CLOCK_MONOTONIC, &n1);
        if (npu_q4k_wait() != 0) {           /* NPU job rejected: CPU does its rows */
            npu_fail++;
            mmhl_job k = j; k.next = 0; k.chunk = 0;
            mmhl_range(&k, cpu_rows, n_out);
        } else npu_jobs++;
        clock_gettime(CLOCK_MONOTONIC, &n2);
        npu_t_cpu += (n1.tv_sec - n0.tv_sec) + (n1.tv_nsec - n0.tv_nsec) * 1e-9;
        npu_t_wait += (n2.tv_sec - n1.tv_sec) + (n2.tv_nsec - n1.tv_nsec) * 1e-9;
    }
    return 1;
}

/* Grouped KQ8 batched matmul (2026-12-22): several Q4_K/Q5_K weights over
 * the same activations A (T tokens) share one hi/lo quantization and ONE
 * pool dispatch; the concatenated row space is split into even dynamic
 * chunks. Taken only where matmul() itself would choose matmul_int16
 * (2 <= T < SME min, not seq-T), so every row is bit-identical. Returns 0
 * when the group is not eligible (caller falls back to matmul per job).
 * FOLD8_MM_GROUP=0 disables. */
#define MMG_MAX 4
typedef struct { mmhl_job j[MMG_MAX]; uint64_t start[MMG_MAX + 1]; int nj; _Atomic uint64_t next; uint64_t chunk; } mmg_job;
static void mmg_worker(void *arg, int tid, int nt, int n) {
    mmg_job *g = (mmg_job *)arg; (void)tid; (void)nt;
    for (;;) {
        uint64_t a = atomic_fetch_add_explicit(&g->next, g->chunk, memory_order_relaxed);
        if (a >= (uint64_t)n) break;
        uint64_t b = a + g->chunk < (uint64_t)n ? a + g->chunk : (uint64_t)n;
        for (int k = 0; k < g->nj; k++) {
            uint64_t s0 = g->start[k], e0 = g->start[k + 1];
            uint64_t lo = a > s0 ? a : s0, hi = b < e0 ? b : e0;
            if (lo < hi) mmhl_range(&g->j[k], lo - s0, hi - s0);
        }
    }
}
static int mm_group_on(void) {
    static int v = -1;
    if (v < 0) v = q4_env_flag("FOLD8_MM_GROUP", 1);
    return v;
}
static int sme_cfg(int *min_t, uint32_t *types);
static int matmul_group(qwen4_model *m, int nj, const uint32_t *types, const void *const *ws,
                        const uint64_t *n_outs, float *const *Cs,
                        uint64_t n_in, const float *A, int T) {
    if (!mm_group_on() || nj < 2 || nj > MMG_MAX || T < 2 || pf_on()) return 0;
    static int seqT = -1;
    if (seqT < 0) { const char *e = getenv("FOLD8_MM_SEQ_T"); seqT = e ? atoi(e) : 0; }
    if (T <= seqT) return 0;
    int min_t; uint32_t sty;
    int sme = sme_cfg(&min_t, &sty);
    if (!mm_int16_batch_on() || !kq8_sdot_on() || kq8_i16_mode() != 1 || m->kq8_en_mask != 7 ||
        kq8_nohead_on() || (n_in % 256) != 0)
        return 0;
    const int i8 = kq8_i8x2_on() && T <= kq8_i8_maxt();
    for (int k = 0; k < nj; k++) {
        int is_q8 = (types[k] == Q4_T_Q8_0 && i8 && q8_i8x2_on() && q8_sdot_on() == 2);
        if (!is_q8 && types[k] != Q4_T_Q4_K && types[k] != Q4_T_Q5_K) return 0;
        if (n_outs[k] & 1) return 0;
        if (sme && T >= min_t && types[k] < 32 && (sty >> types[k] & 1) && n_outs[k] >= 32) return 0;
    }
    uint64_t nb = n_in / 32;
    static int8_t *g_xhl; static size_t g_xhl_cap;
    static float *g_dy, *g_bs; static size_t g_f_cap;
    size_t need_x = (size_t)(T + 1) * 2 * n_in;
    size_t need_f = (size_t)(T + 1) * nb;
    if (need_x > g_xhl_cap) {
        int8_t *p = (int8_t *)realloc(g_xhl, need_x);
        if (!p) return 0;
        g_xhl = p; g_xhl_cap = need_x;
    }
    if (need_f > g_f_cap) {
        float *p1 = (float *)realloc(g_dy, need_f * sizeof(float));
        float *p2 = (float *)realloc(g_bs, need_f * sizeof(float));
        if (!p1 || !p2) { if (p1) g_dy = p1; if (p2) g_bs = p2; return 0; }
        g_dy = p1; g_bs = p2; g_f_cap = need_f;
    }
    int8_t *xhl = g_xhl; float *dy = g_dy, *bs = g_bs;
    if (i8) mm_quant_i8(A, NULL, T, n_in, xhl, dy, bs);
    else
    for (int t = 0; t < T; t++)
        q4_quant_row_q8k_hl(A + (size_t)t * n_in, xhl + (size_t)t * 2 * n_in,
                            dy + (size_t)t * nb, bs + (size_t)t * nb, n_in);
    mmg_job g; memset(&g, 0, sizeof g);
    g.nj = nj;
    for (int k = 0; k < nj; k++) {
        size_t dnsb = 0;
        const uint8_t *dsc = kq_dsc_find(m, ws[k], &dnsb);
        g.j[k] = (mmhl_job){ types[k], (const uint8_t *)ws[k], n_in, n_outs[k], xhl, dy, bs, Cs[k], T, 0, 0,
                             dsc, dnsb, i8 };
        g.start[k + 1] = g.start[k] + n_outs[k];
    }
    uint64_t tot = g.start[nj];
    g.chunk = m->pool ? dyn_chunk(tot, pool_size(m->pool)) : tot;
    atomic_store(&g.next, 0);
    if (m->pool && pool_size(m->pool) > 1) pool_run(m->pool, mmg_worker, &g, (int)tot);
    else mmg_worker(&g, 0, 1, (int)tot);
    return 1;
}
static void matmul(qwen4_model *m, uint32_t type, const void *w, uint64_t n_in, uint64_t n_out,
                   const float *A, const int *idx, int T, float *C);
/* matmul over nj weights sharing A: grouped when eligible, else one by one */
static void matmul_n(qwen4_model *m, int nj, const uint32_t *types, const void *const *ws,
                     const uint64_t *n_outs, float *const *Cs, uint64_t n_in, const float *A, int T) {
    if (matmul_group(m, nj, types, ws, n_outs, Cs, n_in, A, T)) return;
    for (int k = 0; k < nj; k++) matmul(m, types[k], ws[k], n_in, n_outs[k], A, NULL, T, Cs[k]);
}

/* SME f16 outer-product path (src/sme.c) for batched prefill: activations
 * packed to f16 once, each worker dequantizes a 32-row weight panel to f32,
 * packs it to f16 (power-of-two row scales) and runs FMOPA over all tokens.
 * FOLD8_SME=0 disables (default on when HWCAP2_SME); FOLD8_SME_MIN_T (default 16) is the smallest batch;
 * FOLD8_SME_TYPES is a bitmask of ggml types (default: all dense types the
 * dequantizer handles: F32 F16 BF16 Q8_0 Q4_K Q5_K). */
typedef struct {
    uint32_t type; const uint8_t *w; size_t rb; int K; int n_out; int T;
    const uint16_t *ap; const float *sa; float *C;
    _Atomic int next;
    int f32;                 /* exact f32 FMOPA (F32 weights unless forced f16) */
    int ntc, tchunk;         /* token chunks per 32-row panel (narrow matrices) */
} sme_job;

static void sme_worker(void *arg, int tid, int nt, int n) {
    (void)tid; (void)nt;
    sme_job *j = (sme_job *)arg;
    if (j->ntc > 1) {
        /* (panel, token chunk) tasks: a narrow matrix (few 32-row panels)
         * otherwise leaves threads idle. Each C element's K accumulation is
         * independent of the other tokens, so results are unchanged. */
        static __thread float *wp; static __thread size_t cap;
        int npan = (n + 31) / 32;
        for (;;) {
            int task = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed);
            if (task >= npan * j->ntc) break;
            int pnl = task / j->ntc, tc = task % j->ntc;
            int r0 = pnl * 32, nr = n - r0 < 32 ? n - r0 : 32;
            int t0 = tc * j->tchunk;
            if (t0 >= j->T) continue;
            int tn = j->T - t0 < j->tchunk ? j->T - t0 : j->tchunk;
            if (j->f32) {
                size_t need = (size_t)32 * (size_t)j->K;
                if (cap < need) { free(wp); wp = (float *)malloc(need * 4); cap = wp ? need : 0; if (!cap) abort(); }
                sme_pack_w_f32((const float *)j->w + (size_t)r0 * j->K, nr, j->K, wp);
                sme_gemm_panel_f32((const float *)j->ap + (size_t)t0 * j->K, tn, j->K, wp, nr,
                                   j->C + (size_t)t0 * j->n_out, (size_t)j->n_out, (size_t)r0);
            } else {
                sme_rows(j->type, j->w, j->rb, (uint64_t)r0, (uint64_t)(r0 + nr), j->K,
                         j->ap + (size_t)t0 * j->K, j->sa + t0, tn, j->C + (size_t)t0 * j->n_out,
                         (size_t)j->n_out);
            }
        }
        return;
    }
    if (j->f32) {                     /* exact-product f32 FMOPA */
        static __thread float *wp; static __thread size_t cap;
        size_t need = (size_t)32 * (size_t)j->K;
        if (cap < need) { free(wp); wp = (float *)malloc(need * 4); cap = wp ? need : 0; if (!cap) abort(); }
        for (;;) {
            int r0 = atomic_fetch_add_explicit(&j->next, 32, memory_order_relaxed);
            if (r0 >= n) break;
            int nr = n - r0 < 32 ? n - r0 : 32;
            sme_pack_w_f32((const float *)j->w + (size_t)r0 * j->K, nr, j->K, wp);
            sme_gemm_panel_f32((const float *)j->ap, j->T, j->K, wp, nr, j->C, (size_t)j->n_out, (size_t)r0);
        }
        return;
    }
    for (;;) {
        int r0 = atomic_fetch_add_explicit(&j->next, 32, memory_order_relaxed);
        if (r0 >= n) break;
        int r1 = r0 + 32 < n ? r0 + 32 : n;
        sme_rows(j->type, j->w, j->rb, (uint64_t)r0, (uint64_t)r1, j->K, j->ap, j->sa, j->T,
                 j->C, (size_t)j->n_out);
    }
}

static int sme_cfg(int *min_t, uint32_t *types) {
    static int on = -1, mt; static uint32_t ty;
    if (on < 0) {
        on = q4_env_flag("FOLD8_SME", 1) && sme_available();
        const char *e = getenv("FOLD8_SME_MIN_T");
        mt = e && *e ? atoi(e) : 16;
        e = getenv("FOLD8_SME_TYPES");
        ty = e && *e ? (uint32_t)strtoul(e, NULL, 0)
                     : (1u << Q4_T_F32) | (1u << Q4_T_F16) | (1u << Q4_T_BF16) |
                       (1u << Q4_T_Q8_0) | (1u << Q4_T_Q4_K) | (1u << Q4_T_Q5_K) |
                       (1u << Q4_T_Q6_K);
        if (on) fprintf(stderr, "fold8: SME f16 prefill matmul on (min T %d, types 0x%x)\n", mt, ty);
    }
    *min_t = mt; *types = ty;
    return on;
}

typedef struct {
    const float *A; const int *idx; int T, K, f32;
    void *ap; float *sa;
} sme_pa_job;

static void sme_pa_worker(void *arg, int tid, int nt, int n) {
    sme_pa_job *j = (sme_pa_job *)arg;
    int tb0 = n * tid / nt, tb1 = n * (tid + 1) / nt;
    if (tb0 >= tb1) return;
    if (j->f32) sme_pack_a_f32_range(j->A, j->idx, j->T, j->K, (float *)j->ap, tb0, tb1);
    else sme_pack_a_range(j->A, j->idx, j->T, j->K, (uint16_t *)j->ap, j->sa, tb0, tb1);
}

/* force16: f16 FMOPA even for F32 weights (approximate; used for the
 * expert prefetch predictor, never for model outputs) */
static int matmul_sme_x(qwen4_model *m, uint32_t type, const void *w,
                        uint64_t n_in, uint64_t n_out,
                        const float *A, const int *idx, int T, float *C, int force16) {
    int min_t; uint32_t types;
    if (!sme_cfg(&min_t, &types) || T < min_t || type >= 32 ||
        (!force16 && !(types >> type & 1)) ||
        (n_in % 8) || n_in > (1u << 20) || n_out < 32)
        return 0;
    size_t na = sme_ap_elems(T, (int)n_in);
    int f32 = type == Q4_T_F32 && !force16;
    static void *sme_ap_buf; static size_t sme_ap_cap;
    static float *sme_sa_buf; static size_t sme_sa_cap;
    size_t need_ap = na * (f32 ? sizeof(float) : sizeof(uint16_t));
    if (need_ap > sme_ap_cap) {
        void *p = realloc(sme_ap_buf, need_ap);
        if (!p) return 0;
        sme_ap_buf = p; sme_ap_cap = need_ap;
    }
    if ((size_t)T > sme_sa_cap) {
        float *p = (float *)realloc(sme_sa_buf, (size_t)T * sizeof(float));
        if (!p) return 0;
        sme_sa_buf = p; sme_sa_cap = (size_t)T;
    }
    uint16_t *ap = (uint16_t *)sme_ap_buf;
    float *sa = sme_sa_buf;
    int ntb = (int)(na / (size_t)n_in) / 16;
    if (m->pool && pool_size(m->pool) > 1 && ntb >= 4 && (size_t)T * n_in >= 65536) {
        sme_pa_job paj = { A, idx, T, (int)n_in, f32, ap, sa };
        pool_run(m->pool, sme_pa_worker, &paj, ntb);
    } else if (f32) sme_pack_a_f32(A, idx, T, (int)n_in, (float *)ap);
    else sme_pack_a(A, idx, T, (int)n_in, ap, sa);
    sme_job j = { type, (const uint8_t *)w, q4_row_bytes(type, n_in), (int)n_in, (int)n_out, T,
                  ap, sa, C, 0, f32, 1, T };
    {   /* split tokens when there are fewer than ~3 panels per thread */
        static int tsplit = -1;
        if (tsplit < 0) tsplit = q4_env_flag("FOLD8_SME_TSPLIT", 1);
        int npan = ((int)n_out + 31) / 32, nth = m->pool ? pool_size(m->pool) : 1;
        if (tsplit && nth > 1 && npan < 3 * nth && T >= 64) {
            int ntc = (3 * nth + npan - 1) / npan;
            int maxc = (T + 31) / 32;
            if (ntc > maxc) ntc = maxc;
            int tch = ((T + ntc - 1) / ntc + 31) / 32 * 32;
            j.ntc = (T + tch - 1) / tch; j.tchunk = tch;
        }
    }
    if (m->pool && pool_size(m->pool) > 1 && n_out >= 64)
        pool_run(m->pool, sme_worker, &j, (int)n_out);
    else
        sme_worker(&j, 0, 1, (int)n_out);
    return 1;
}

static int matmul_sme(qwen4_model *m, uint32_t type, const void *w,
                      uint64_t n_in, uint64_t n_out,
                      const float *A, const int *idx, int T, float *C) {
    return matmul_sme_x(m, type, w, n_in, n_out, A, idx, T, C, 0);
}

/* FOLD8_NPU_MM=1: large dense matrices on the NPU, from FOLD8_NPU_MM_MINT tokens */
/* FOLD8_NPU_CHECK=1: the CPU repeats the NPU's experts and hyper-connection steps; relative errors are reported at exit */
static struct { double num, den, max; long rows; } npu_err[3];     /* experts, mixed, inject */
static int npu_checking;                                           /* the CPU's turn: matmul_npu stays out */
static void npu_check_report(void) {
    static const char *nm[3] = { "experts", "hc mixed", "hc inject" };
    for (int i = 0; i < 3; i++)
        if (npu_err[i].rows) fprintf(stderr, "npu check: %-9s %8ld rows, rel err %.2e, worst row %.2e\n", nm[i], npu_err[i].rows,
                                     sqrt(npu_err[i].num / (npu_err[i].den > 0 ? npu_err[i].den : 1)), npu_err[i].max);
}
static int npu_check_on(void) {
    static int v = -1;
    if (v < 0 && (v = q4_env_flag("FOLD8_NPU_CHECK", 0))) atexit(npu_check_report);
    return v;
}
static void npu_check_row(int what, const float *npu, const float *cpu, int n) {
    double num = 0, den = 0;
    for (int i = 0; i < n; i++) { double d = npu[i] - cpu[i]; num += d * d; den += (double)cpu[i] * cpu[i]; }
    const double e = den > 0 ? sqrt(num / den) : 0;
    if (e > npu_err[what].max) npu_err[what].max = e;
    npu_err[what].num += num; npu_err[what].den += den; npu_err[what].rows++;
}

static int matmul_npu(qwen4_model *m, uint32_t type, const void *w, uint64_t n_in, uint64_t n_out,
                      const float *A, const int *idx, int T, float *C) {
    const int mint = npu_mm_mint();
    if (!mint || T < mint || q4_in_verify || npu_checking || n_in * n_out < 512u << 10 || n_in > 8192 || n_out > 12288) return 0;
    if (!gdn_npu_on() || !gdn_npu_setup(m)) return 0;
    return npu_mm_run(m->pool, type, w, (int)n_in, (int)n_out, A, idx, T, C);
}

static void matmul(qwen4_model *m, uint32_t type, const void *w,
                   uint64_t n_in, uint64_t n_out,
                   const float *A, const int *idx, int T, float *C) {
    if (T <= 1) {
        int row = idx ? idx[0] : 0;
        matvec(m, type, w, n_in, n_out, A + (size_t)row * n_in, C);
        return;
    }
    if (q4_in_verify && type == Q4_T_F32 && T > 3) {   /* exact per-token rule, 3 rows at a time */
        for (int t = 0; t < T; t += 3)
            matmul(m, type, w, n_in, n_out, idx ? A : A + (size_t)t * n_in, idx ? idx + t : NULL,
                   T - t < 3 ? T - t : 3, C + (size_t)t * n_out);
        return;
    }
    {   /* experiment: small T as T separate decode matvecs */
        static int seqT = -1;
        if (seqT < 0) { const char *e = getenv("FOLD8_MM_SEQ_T"); seqT = e ? atoi(e) : 0; }
        if (T <= seqT || (type == Q4_T_F32 && T <= 3)) {
            struct timespec h0, h1;
            int hprof = pf_on() && type < 32;
            if (hprof) clock_gettime(CLOCK_MONOTONIC, &h0);
            if (type == Q4_T_F32 && T <= 3 && f32mr_on() && !m->exp_trace) {
                /* one weight pass for all T tokens, per-token results
                 * bit-identical to T separate matvecs */
                mv_job j;
                mv_prep(m, &j, type, w, n_in, n_out, A + (size_t)(idx ? idx[0] : 0) * n_in, C, 0);
                j.ntok = T - 1;
                for (int t = 1; t < T; t++) {
                    j.xt[t - 1] = A + (size_t)(idx ? idx[t] : t) * n_in;
                    j.yt[t - 1] = C + (size_t)t * n_out;
                }
                if (m->pool && pool_size(m->pool) > 1 && n_out >= 32 &&
                    (uint64_t)n_in * n_out >= 65536 && (uint64_t)n_in * n_out >= pool_min_macs())
                    pool_run_mv(m->pool, &j, (int)n_out);
                else
                    mv_worker(&j, 0, 1, (int)n_out);
            } else
            for (int t = 0; t < T; t++)
                matvec(m, type, w, n_in, n_out, A + (size_t)(idx ? idx[t] : t) * n_in,
                       C + (size_t)t * n_out);
            if (hprof) {
                clock_gettime(CLOCK_MONOTONIC, &h1);
                pf_sec[type] += (h1.tv_sec - h0.tv_sec) + (h1.tv_nsec - h0.tv_nsec) * 1e-9;
                pf_macs[type] += (double)n_in * n_out * T;
                pf_calls[type]++;
                pf_shape_add(type, n_in, n_out, T, (h1.tv_sec - h0.tv_sec) + (h1.tv_nsec - h0.tv_nsec) * 1e-9);
            }
            return;
        }
    }
    {
        struct timespec h0, h1;
        int hprof = pf_on() && type < 32;
        if (hprof) clock_gettime(CLOCK_MONOTONIC, &h0);
        if (matmul_npu(m, type, w, n_in, n_out, A, idx, T, C) ||
            matmul_sme(m, type, w, n_in, n_out, A, idx, T, C) ||
            matmul_int16(m, type, w, n_in, n_out, A, idx, T, C)) {
            if (hprof) {
                clock_gettime(CLOCK_MONOTONIC, &h1);
                pf_sec[type] += (h1.tv_sec - h0.tv_sec) + (h1.tv_nsec - h0.tv_nsec) * 1e-9;
                pf_macs[type] += (double)n_in * n_out * T;
                pf_calls[type]++;
                pf_shape_add(type, n_in, n_out, T, (h1.tv_sec - h0.tv_sec) + (h1.tv_nsec - h0.tv_nsec) * 1e-9);
            }
            return;
        }
    }
    q4_batch *B = &m->B;
    mm_job j = { type, (const uint8_t *)w, n_in, n_out, A, idx, C, T,
                 B->wrow, B->wrow_stride, mm_blk_on() ? B->wblk : NULL };
    struct timespec t0, t1;
    int prof = pf_on() && type < 32;
    if (prof) clock_gettime(CLOCK_MONOTONIC, &t0);
    if (m->pool && pool_size(m->pool) > 1 && n_out >= 2 &&
        (uint64_t)n_in * n_out * (uint64_t)T >= 65536) {
        pool_run(m->pool, mm_worker, &j, (int)n_out);
    } else {
        mm_worker(&j, 0, 1, (int)n_out);
    }
    if (prof) {
        clock_gettime(CLOCK_MONOTONIC, &t1);
        pf_sec[type] += (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
        pf_macs[type] += (double)n_in * n_out * T;
        pf_calls[type]++;
    }
}

static void embed_batch(qwen4_model *m, const int *tokens, int T) {
    q4_cfg *c = &m->c;
    q4_batch *B = &m->B;
    for (int t = 0; t < T; t++) {
        float *x = B->x + (size_t)t * c->n_embd;
        embed_id(m, tokens[t], x);
        for (int s = 0; s < c->hc; s++)
            memcpy(B->res + (size_t)t * c->hc_dim + (size_t)s * c->n_embd, x,
                   (size_t)c->n_embd * sizeof(float));
    }
}

/* Per-token HC loops over the pool for prefill (2026-12-23: they ran serial,
 * ~1 s of the 1.66 s "hc mix/combine" stage at pp929). Each token runs the
 * same code as before, so output is bit-identical. */
typedef struct { qwen4_model *m; const float *wn; int T, stage; } hcb_job;
static void hc_combine_tok(qwen4_model *m, int t);
static void hcb_worker(void *arg, int tid, int nt, int n) {
    hcb_job *j = (hcb_job *)arg;
    q4_cfg *c = &j->m->c;
    q4_batch *B = &j->m->B;
    int t0 = (int)((int64_t)n * tid / nt), t1 = (int)((int64_t)n * (tid + 1) / nt);
    for (int t = t0; t < t1; t++) {
        if (j->stage == 0)
            grouped_rmsnorm(B->res + (size_t)t * c->hc_dim, j->wn,
                            B->xn + (size_t)t * c->hc_dim, c->n_embd, c->hc, c->rms_eps);
        else if (j->stage == 1)
            hc_gate_mix(B->xn + (size_t)t * c->hc_dim, B->hc_gate + (size_t)t * c->hc_dim,
                        B->mixed + (size_t)t * c->n_embd, c->n_embd, c->hc);
        else hc_combine_tok(j->m, t);
    }
}
static void hcb_run(qwen4_model *m, const float *wn, int T, int stage) {
    hcb_job j = { m, wn, T, stage };
    static int on = -1;
    if (on < 0) on = q4_env_flag("FOLD8_HC_PAR", 1);
    if (on && T >= 8 && m->pool && pool_size(m->pool) > 1) pool_run(m->pool, hcb_worker, &j, T);
    else hcb_worker(&j, 0, 1, T);
}

static void hc_mix_batch(qwen4_model *m, gguf_tensor *w_norm, gguf_tensor *w_down,
                         gguf_tensor *w_up, int T);
static int hc_fused_on(void) {
    static int v = -1;
    if (v < 0) v = q4_env_flag("FOLD8_HC_FUSED", 1);
    return v;
}
typedef struct {
    qwen4_model *m;
    const float *wn;
    const uint8_t *wd, *wu, *wu_dsc;
    uint32_t up_type;
    size_t rb_dn, rb_up, wu_nsb;
    int8_t xi_xn[2 * 8192];
    float dy_xn[2 * 256], bs_xn[2 * 256];
    int8_t xi_lo[2 * 256];
    float dy_lo[2 * 8], bs_lo[2 * 8];
    _Atomic int norm_next, norm_rem;
    _Atomic int down_next, down_rem, down_done;
    _Atomic int up_next;
} hc_t2_job;

static void hc_t2_fused_worker(void *arg, int tid, int nt, int n) {
    (void)tid; (void)nt; (void)n;
    hc_t2_job *j = (hc_t2_job *)arg;
    qwen4_model *m = j->m;
    q4_cfg *c = &m->c;
    q4_batch *B = &m->B;
    /* Phase 0: per-stream RMSNorm + 2-token int8 quant (4 streams) */
    for (;;) {
        int s = atomic_fetch_add_explicit(&j->norm_next, 1, memory_order_relaxed);
        if (s >= 4) break;
        float *x0 = B->xn + (size_t)s * 2048;
        float *x1 = B->xn + 8192 + (size_t)s * 2048;
        rmsnorm_f(B->res + (size_t)s * 2048, j->wn + (size_t)s * 2048, x0, 2048, c->rms_eps);
        rmsnorm_f(B->res + 8192 + (size_t)s * 2048, j->wn + (size_t)s * 2048, x1, 2048, c->rms_eps);
        q4_quant_2tok_i8(x0, x1, j->xi_xn + (size_t)s * 4096,
                         j->dy_xn + (size_t)s * 64, j->bs_xn + (size_t)s * 64, 256, 2048);
        atomic_fetch_sub_explicit(&j->norm_rem, 1, memory_order_acq_rel);
    }
    while (atomic_load_explicit(&j->norm_rem, memory_order_acquire) > 0)
        __asm__ volatile("yield" ::: "memory");
    /* Phase 1: hc_down (Q8_0 i8x2, 260 rows in chunks of 32 = 9 tasks) */
    for (;;) {
        int ch = atomic_fetch_add_explicit(&j->down_next, 1, memory_order_relaxed);
        if (ch >= 9) break;
        int r0 = ch * 32, r1 = r0 + 32 < 260 ? r0 + 32 : 260;
        q8_0_dot_range_i8x2(j->wd, j->rb_dn, 256, r0, r1,
                            j->xi_xn, j->dy_xn, 256, 2, B->lo_inject, 260);
        if (atomic_fetch_sub_explicit(&j->down_rem, 1, memory_order_acq_rel) == 1) {
            for (int t = 0; t < 2; t++) {
                float *li = B->lo_inject + (size_t)t * 260;
                for (int i = 0; i < 260; i++) li[i] *= 0.25f;
                float *lo = B->lo + (size_t)t * 256;
                for (int i = 0; i < 256; i++) lo[i] = silu_f(li[i]);
                for (int s = 0; s < 4; s++) B->inject[(size_t)t * 4 + s] = li[256 + s];
            }
            q4_quant_2tok_i8(B->lo, B->lo + 256, j->xi_lo, j->dy_lo, j->bs_lo, 8, 256);
            atomic_store_explicit(&j->down_done, 1, memory_order_release);
        }
    }
    while (!atomic_load_explicit(&j->down_done, memory_order_acquire))
        __asm__ volatile("yield" ::: "memory");
    /* Phase 2: hc_up (Q4_K/Q5_K/Q8_0 i8x2) + fused hc_gate_mix (2048 cols in chunks of 64 = 32 tasks) */
    for (;;) {
        int ch = atomic_fetch_add_explicit(&j->up_next, 1, memory_order_relaxed);
        if (ch >= 32) break;
        int c0 = ch * 64;
        float hg[2][4][64];
        if (j->up_type == Q4_T_Q8_0) {
            for (int s = 0; s < 4; s++) {
                const uint8_t *ws = j->wu + ((size_t)s * 2048 + (size_t)c0) * j->rb_up;
                q8_0_dot_range_i8x2(ws, j->rb_up, 8, 0, 64, j->xi_lo, j->dy_lo, 8, 2, hg[0][s], 256);
            }
        } else {
            for (int s = 0; s < 4; s++) {
                for (int r = 0; r < 64; r += 2) {
                    uint64_t row = (uint64_t)s * 2048 + (uint64_t)(c0 + r);
                    const uint8_t *w0 = j->wu + row * j->rb_up;
                    const uint8_t *w1 = w0 + j->rb_up;
                    const uint8_t *d0 = j->wu_dsc ? j->wu_dsc + row * j->wu_nsb * 16 : NULL;
                    const uint8_t *d1 = d0 ? d0 + j->wu_nsb * 16 : NULL;
                    float o[4];
                    q4_dot_2row_kq8_i8x2(j->up_type, w0, w1, d0, d1, j->xi_lo, j->dy_lo, j->bs_lo, 8, 256, o);
                    hg[0][s][r]     = o[0]; hg[0][s][r + 1] = o[1];
                    hg[1][s][r]     = o[2]; hg[1][s][r + 1] = o[3];
                }
            }
        }
        for (int t = 0; t < 2; t++) {
            const float *xnt = B->xn + (size_t)t * 8192 + c0;
            float *dst = B->mixed + (size_t)t * 2048 + c0;
            int i = 0;
            if (vsig_on()) {
                for (; i + 4 <= 64; i += 4) {
                    float32x4_t sum = vdupq_n_f32(0.0f);
                    for (int s = 0; s < 4; s++)
                        sum = vaddq_f32(sum, vmulq_f32(vld1q_f32(xnt + (size_t)s * 2048 + i),
                                                       vsigmoid4(vld1q_f32(&hg[t][s][i]))));
                    vst1q_f32(dst + i, vmulq_n_f32(sum, 0.25f));
                }
            }
            for (; i < 64; i++) {
                float sum = 0.0f;
                for (int s = 0; s < 4; s++)
                    sum += xnt[(size_t)s * 2048 + i] * sigmoid_f(hg[t][s][i]);
                dst[i] = sum * 0.25f;
            }
        }
    }
}

/* The NPU does the whole step (FOLD8_NPU_HC=0: only its matrices). The residual update of the
 * step before is then left pending (B->hc_pend) and done together with the norm, token by token */
static int hc_npu_on(qwen4_model *m, int T) {
    static int on = -1;
    const q4_cfg *c = &m->c;
    if (on < 0) on = q4_env_flag("FOLD8_NPU_HC", 1);
    const int mint = on ? npu_mm_mint() : 0;
    return mint && T >= mint && !q4_in_verify && !npu_checking && c->hc == 4 && c->n_embd == 2048 && c->hc_lr == 256 &&
           !q4_res_dump_f() && !q4_env_trace() && gdn_npu_on() && gdn_npu_setup(m);
}
typedef struct { qwen4_model *m; const float *wn; int pend; } hc_prep_ctx;
static void hc_prep(void *arg, int t, float *x) {
    const hc_prep_ctx *p = arg; const q4_cfg *c = &p->m->c;
    if (p->pend) hc_combine_tok(p->m, t);
    grouped_rmsnorm(p->m->B.res + (size_t)t * c->hc_dim, p->wn, x, c->n_embd, c->hc, c->rms_eps);
}
static void hc_flush(qwen4_model *m, int T) {
    if (m->B.hc_pend) hcb_run(m, NULL, T, 2);
    m->B.hc_pend = 0;
}

static void hc_mix_batch(qwen4_model *m, gguf_tensor *w_norm, gguf_tensor *w_down,
                         gguf_tensor *w_up, int T) {
    q4_cfg *c = &m->c;
    q4_batch *B = &m->B;
    const int up_ok = w_up->type == Q4_T_Q4_K || w_up->type == Q4_T_Q5_K || w_up->type == Q4_T_Q8_0;
    if (T == 2 && !hc_npu_on(m, T) && hc_fused_on() && !pf_on() && !m->i8_block &&
        w_down->type == Q4_T_Q8_0 && up_ok &&
        q8_i8x2_on() && (w_up->type == Q4_T_Q8_0 || (kq8_i8x2_on() && kq8_sdot_on() && kq8_i16_mode() == 1 && m->kq8_en_mask == 7)) &&
        m->pool && pool_size(m->pool) > 1 &&
        c->hc == 4 && c->n_embd == 2048 && c->hc_lr == 256) {
        size_t wu_nsb = 0;
        const uint8_t *wu_dsc = w_up->type == Q4_T_Q8_0 ? NULL : kq_dsc_find(m, w_up->data, &wu_nsb);
        hc_t2_job hj;
        hj.m = m;
        hj.wn = (const float *)w_norm->data;
        hj.wd = (const uint8_t *)w_down->data;
        hj.wu = (const uint8_t *)w_up->data;
        hj.wu_dsc = wu_dsc;
        hj.up_type = w_up->type;
        hj.rb_dn = q4_row_bytes(Q4_T_Q8_0, 8192);
        hj.rb_up = q4_row_bytes(w_up->type, 256);
        hj.wu_nsb = wu_nsb;
        atomic_init(&hj.norm_next, 0);
        atomic_init(&hj.norm_rem, 4);
        atomic_init(&hj.down_next, 0);
        atomic_init(&hj.down_rem, 9);
        atomic_init(&hj.down_done, 0);
        atomic_init(&hj.up_next, 0);
        pool_run(m->pool, hc_t2_fused_worker, &hj, 32);
        return;
    }
    if (w_down->type == Q4_T_Q8_0 && (up_ok || w_up->type == Q4_T_Q6_K) && hc_npu_on(m, T)) {
        hc_prep_ctx p = { m, (const float *)w_norm->data, B->hc_pend };
        const int rc = npu_hc_run(m->pool, w_down->data, w_up->type, w_up->data, T, hc_prep, &p, B->mixed, B->inject);
        if (rc >= 0) B->hc_pend = 0;
        if (rc == 1 && !npu_checking && npu_check_on()) {
            const size_t nm = (size_t)T * c->n_embd, ni = (size_t)T * 4;
            float *a = (float *)malloc((nm + ni) * 4);
            if (!a) return;
            memcpy(a, B->mixed, nm * 4); memcpy(a + nm, B->inject, ni * 4);
            npu_checking = 1; hc_mix_batch(m, w_norm, w_down, w_up, T); npu_checking = 0;
            for (int t = 0; t < T; t++) {
                npu_check_row(1, a + (size_t)t * c->n_embd, B->mixed + (size_t)t * c->n_embd, c->n_embd);
                npu_check_row(2, a + nm + (size_t)t * 4, B->inject + (size_t)t * 4, 4);
            }
            memcpy(B->mixed, a, nm * 4); memcpy(B->inject, a + nm, ni * 4); free(a);
        }
        if (rc == 1) return;
    }
    hc_flush(m, T);
    hcb_run(m, (const float *)w_norm->data, T, 0);
    matmul(m, w_down->type, w_down->data, c->hc_dim, (uint64_t)c->hc_lr + c->hc,
           B->xn, NULL, T, B->lo_inject);
    for (int t = 0; t < T; t++) {
        float *li = B->lo_inject + (size_t)t * (c->hc_lr + c->hc);
        for (int i = 0; i < c->hc_lr + c->hc; i++) li[i] *= 1.0f / (float)c->hc;
        float *lo = B->lo + (size_t)t * c->hc_lr;
        for (int i = 0; i < c->hc_lr; i++) lo[i] = silu_f(li[i]);
        for (int s = 0; s < c->hc; s++) B->inject[(size_t)t * c->hc + s] = li[c->hc_lr + s];
    }
    matmul(m, w_up->type, w_up->data, (uint64_t)c->hc_lr, c->hc_dim,
           B->lo, NULL, T, B->hc_gate);
    hcb_run(m, NULL, T, 1);
}

static void hc_combine_batch(qwen4_model *m, int T) { if (hc_npu_on(m, T)) m->B.hc_pend = 1; else hcb_run(m, NULL, T, 2); }
static void hc_combine_tok(qwen4_model *m, int t) {
    q4_cfg *c = &m->c;
    q4_batch *B = &m->B;
    {
        float w[Q4_HC_MAX];
        const float *inj = B->inject + (size_t)t * c->hc;
        for (int s = 0; s < c->hc; s++) w[s] = 2.0f * sigmoid_f(inj[s]);
        const float *bo = B->block + (size_t)t * c->n_embd;
        for (int s = 0; s < c->hc; s++) {
            float ws = w[s];
            float *r = B->res + (size_t)t * c->hc_dim + (size_t)s * c->n_embd;
            int i = 0;
            for (; i + 16 <= c->n_embd; i += 16) {
                vst1q_f32(r + i + 0,  vfmaq_n_f32(vld1q_f32(r + i + 0),  vld1q_f32(bo + i + 0),  ws));
                vst1q_f32(r + i + 4,  vfmaq_n_f32(vld1q_f32(r + i + 4),  vld1q_f32(bo + i + 4),  ws));
                vst1q_f32(r + i + 8,  vfmaq_n_f32(vld1q_f32(r + i + 8),  vld1q_f32(bo + i + 8),  ws));
                vst1q_f32(r + i + 12, vfmaq_n_f32(vld1q_f32(r + i + 12), vld1q_f32(bo + i + 12), ws));
            }
            for (; i < c->n_embd; i++) r[i] += ws * bo[i];
        }
    }
}

typedef struct {
    qwen4_model *m;
    q4_layer *L;
    int T, pos0;
    const float *q, *gate;
    float *out;
    float *scores;   /* [nt][n_ctx] */
} attn_batch_job;

/* Attention scores for prefill (2026-12-22): 4 keys x up to 4 query heads
 * per pass. dot_f32 compiles here to a vector fmul + in-order per-lane fadd
 * (unfused), so lane k of acc = s_k exactly; (s0+s1)+(s2+s3) as dot_f32.
 * Bit-identical scores, 16 independent chains instead of one. */
static inline float attn_red4(float32x4_t a) {
    return (vgetq_lane_f32(a, 0) + vgetq_lane_f32(a, 1)) + (vgetq_lane_f32(a, 2) + vgetq_lane_f32(a, 3));
}
static void attn_dots_4k(const float *k0, size_t kld, const float *const *q, int nq, int d, float *out /*[nq][4]*/) {
#pragma clang fp contract(off)
    float32x4_t acc[4][4];
    for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) acc[a][b] = vdupq_n_f32(0);
    for (int i = 0; i < d; i += 4) {
        float32x4_t kv0 = vld1q_f32(k0 + i), kv1 = vld1q_f32(k0 + kld + i);
        float32x4_t kv2 = vld1q_f32(k0 + 2 * kld + i), kv3 = vld1q_f32(k0 + 3 * kld + i);
        for (int a = 0; a < nq; a++) {
            float32x4_t qv = vld1q_f32(q[a] + i);
            acc[a][0] = vaddq_f32(acc[a][0], vmulq_f32(qv, kv0));
            acc[a][1] = vaddq_f32(acc[a][1], vmulq_f32(qv, kv1));
            acc[a][2] = vaddq_f32(acc[a][2], vmulq_f32(qv, kv2));
            acc[a][3] = vaddq_f32(acc[a][3], vmulq_f32(qv, kv3));
        }
    }
    for (int a = 0; a < nq; a++) for (int b = 0; b < 4; b++) out[a * 4 + b] = attn_red4(acc[a][b]);
}
/* fused variant for the split path (already not bit-exact): one fmla per
 * MAC instead of fmul+fadd */
static void attn_dots_4k_fma(const float *k0, size_t kld, const float *const *q, int nq, int d, float *out) {
    float32x4_t acc[4][4];
    for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) acc[a][b] = vdupq_n_f32(0);
    for (int i = 0; i < d; i += 4) {
        float32x4_t kv0 = vld1q_f32(k0 + i), kv1 = vld1q_f32(k0 + kld + i);
        float32x4_t kv2 = vld1q_f32(k0 + 2 * kld + i), kv3 = vld1q_f32(k0 + 3 * kld + i);
        for (int a = 0; a < nq; a++) {
            float32x4_t qv = vld1q_f32(q[a] + i);
            acc[a][0] = vfmaq_f32(acc[a][0], qv, kv0);
            acc[a][1] = vfmaq_f32(acc[a][1], qv, kv1);
            acc[a][2] = vfmaq_f32(acc[a][2], qv, kv2);
            acc[a][3] = vfmaq_f32(acc[a][3], qv, kv3);
        }
    }
    for (int a = 0; a < nq; a++) for (int b = 0; b < 4; b++) out[a * 4 + b] = vaddvq_f32(acc[a][b]);
}
static int attn_fma_on(void) { static int v = -1; if (v < 0) v = q4_env_flag("FOLD8_ATTN_FMA", 1); return v; }
static float attn_dot1(const float *k, const float *q, int d) {
#pragma clang fp contract(off)
    float32x4_t acc = vdupq_n_f32(0);
    for (int i = 0; i < d; i += 4) acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(q + i), vld1q_f32(k + i)));
    return attn_red4(acc);
}
static void attn_dots_4k_f16(const float16_t *k0, size_t kld, const float *const *q, int nq, int d, float *out) {
    float32x4_t acc[4][4];
    for (int a = 0; a < 4; a++) for (int b = 0; b < 4; b++) acc[a][b] = vdupq_n_f32(0);
    for (int i = 0; i < d; i += 4) {
        float32x4_t kv0 = vcvt_f32_f16(vld1_f16(k0 + i));
        float32x4_t kv1 = vcvt_f32_f16(vld1_f16(k0 + kld + i));
        float32x4_t kv2 = vcvt_f32_f16(vld1_f16(k0 + 2 * kld + i));
        float32x4_t kv3 = vcvt_f32_f16(vld1_f16(k0 + 3 * kld + i));
        for (int a = 0; a < nq; a++) {
            float32x4_t qv = vld1q_f32(q[a] + i);
            acc[a][0] = vfmaq_f32(acc[a][0], qv, kv0);
            acc[a][1] = vfmaq_f32(acc[a][1], qv, kv1);
            acc[a][2] = vfmaq_f32(acc[a][2], qv, kv2);
            acc[a][3] = vfmaq_f32(acc[a][3], qv, kv3);
        }
    }
    for (int a = 0; a < nq; a++) for (int b = 0; b < 4; b++) out[a * 4 + b] = vaddvq_f32(acc[a][b]);
}
static float attn_dot1_f16(const float16_t *k, const float *q, int d) {
    float32x4_t acc = vdupq_n_f32(0);
    for (int i = 0; i < d; i += 4)
        acc = vfmaq_f32(acc, vld1q_f32(q + i), vcvt_f32_f16(vld1_f16(k + i)));
    return vaddvq_f32(acc);
}

static void attn_batch_worker(void *arg, int tid, int nt, int n) {
    attn_batch_job *j = (attn_batch_job *)arg;
    qwen4_model *m = j->m;
    q4_cfg *c = &m->c;
    int r0 = n * tid / nt;
    int r1 = n * (tid + 1) / nt;
    int slot = j->L->full_slot;
    const float scale = 1.0f / sqrtf((float)c->head_dim);
    int group = c->n_head / c->n_head_kv;
    float *scores = j->scores + (size_t)tid * c->n_ctx;
    for (int task = r0; task < r1; task++) {
        int t = task / c->n_head;
        int h = task % c->n_head;
        int kvh = h / group;
        int pos = j->pos0 + t;
        const float *qh = j->q + ((size_t)t * c->n_head + h) * c->head_dim;
        float mx = -FLT_MAX;
        if (m->kv_type == Q4_KV_F32) {
            const float *kvk_f = (const float *)m->kv_k;
            for (int u = 0; u <= pos; u++) {
                const float *kt = kvk_f +
                    (((size_t)slot * c->n_ctx + u) * c->n_head_kv + kvh) * c->head_dim;
                float s = dot_f32(qh, kt, c->head_dim) * scale;
                scores[u] = s;
                if (s > mx) mx = s;
            }
        } else {
            size_t rb = m->kv_row_bytes;
            size_t pstr = (size_t)c->n_head_kv * rb;
            const uint8_t *kb = m->kv_k + (size_t)slot * c->n_ctx * pstr + (size_t)kvh * rb;
            float tmp[256];
            for (int u = 0; u <= pos; u++) {
                q4_kv_dequant_vec(m->kv_type, kb + (size_t)u * pstr, tmp, c->head_dim);
                float s = dot_f32(qh, tmp, c->head_dim) * scale;
                scores[u] = s;
                if (s > mx) mx = s;
            }
        }
        float sum = 0.0f;
        for (int u = 0; u <= pos; u++) {
            float e = expf(scores[u] - mx);
            scores[u] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        float acc[256];
        memset(acc, 0, (size_t)c->head_dim * sizeof(float));
        if (m->kv_type == Q4_KV_F32) {
            const float *kvv_f = (const float *)m->kv_v;
            for (int u = 0; u <= pos; u++) {
                float w = scores[u] * inv;
                const float *vt = kvv_f +
                    (((size_t)slot * c->n_ctx + u) * c->n_head_kv + kvh) * c->head_dim;
                for (int i = 0; i < c->head_dim; i++) acc[i] += w * vt[i];
            }
        } else {
            size_t rb = m->kv_row_bytes;
            size_t pstr = (size_t)c->n_head_kv * rb;
            const uint8_t *vb = m->kv_v + (size_t)slot * c->n_ctx * pstr + (size_t)kvh * rb;
            float tmp[256];
            for (int u = 0; u <= pos; u++) {
                float w = scores[u] * inv;
                q4_kv_dequant_vec(m->kv_type, vb + (size_t)u * pstr, tmp, c->head_dim);
                for (int i = 0; i < c->head_dim; i++) acc[i] += w * tmp[i];
            }
        }
        const float *gh = j->gate + ((size_t)t * c->n_head + h) * c->head_dim;
        float *o = j->out + ((size_t)t * c->n_head + h) * c->head_dim;
        for (int i = 0; i < c->head_dim; i++) o[i] = acc[i] * sigmoid_f(gh[i]);
    }
}

/* prefill attention by (token, kv head): all query heads of a GQA group
 * share one pass over the keys; tasks pulled dynamically, latest tokens
 * (most keys) first. Softmax and PV per head exactly as attn_batch_worker. */
typedef struct { attn_batch_job *j; _Atomic int next; int ntask; } attn_grp_job;
static void attn_grp_worker(void *arg, int tid, int nt, int n) {
    (void)nt; (void)n;
    attn_grp_job *g = (attn_grp_job *)arg;
    attn_batch_job *j = g->j;
    qwen4_model *m = j->m;
    q4_cfg *c = &m->c;
    int slot = j->L->full_slot;
    const float scale = 1.0f / sqrtf((float)c->head_dim);
    int group = c->n_head / c->n_head_kv;
    static __thread float *sc; static __thread size_t sc_cap;
    size_t need = (size_t)group * c->n_ctx;
    if (sc_cap < need) { free(sc); sc = (float *)malloc(need * sizeof(float)); sc_cap = sc ? need : 0; if (!sc) abort(); }
    (void)tid;
    size_t kld = (size_t)c->n_head_kv * c->head_dim;
    for (;;) {
        int task = atomic_fetch_add_explicit(&g->next, 1, memory_order_relaxed);
        if (task >= g->ntask) break;
        int t = j->T - 1 - task / c->n_head_kv;
        int kvh = task % c->n_head_kv;
        int pos = j->pos0 + t;
        const int hd = c->head_dim;
        const float *qs[16];
        for (int a = 0; a < group && a < 16; a++)
            qs[a] = j->q + ((size_t)t * c->n_head + kvh * group + a) * hd;
        if (m->kv_type == Q4_KV_F32) {
            const float *kb = (const float *)m->kv_k + ((size_t)slot * c->n_ctx * c->n_head_kv + kvh) * hd;
            int u = 0;
            for (; u + 4 <= pos + 1; u += 4) {
                for (int a0 = 0; a0 < group; a0 += 4) {
                    int nq = group - a0 < 4 ? group - a0 : 4;
                    float o[16];
                    attn_dots_4k(kb + (size_t)u * kld, kld, qs + a0, nq, hd, o);
                    for (int a = 0; a < nq; a++)
                        for (int b = 0; b < 4; b++) sc[(size_t)(a0 + a) * c->n_ctx + u + b] = o[a * 4 + b] * scale;
                }
            }
            for (; u <= pos; u++)
                for (int a = 0; a < group; a++)
                    sc[(size_t)a * c->n_ctx + u] = attn_dot1(kb + (size_t)u * kld, qs[a], hd) * scale;
        } else if (m->kv_type == Q4_KV_F16) {
            const float16_t *kb = (const float16_t *)m->kv_k + ((size_t)slot * c->n_ctx * c->n_head_kv + kvh) * hd;
            int u = 0;
            for (; u + 4 <= pos + 1; u += 4) {
                for (int a0 = 0; a0 < group; a0 += 4) {
                    int nq = group - a0 < 4 ? group - a0 : 4;
                    float o[16];
                    attn_dots_4k_f16(kb + (size_t)u * kld, kld, qs + a0, nq, hd, o);
                    for (int a = 0; a < nq; a++)
                        for (int b = 0; b < 4; b++) sc[(size_t)(a0 + a) * c->n_ctx + u + b] = o[a * 4 + b] * scale;
                }
            }
            for (; u <= pos; u++)
                for (int a = 0; a < group; a++)
                    sc[(size_t)a * c->n_ctx + u] = attn_dot1_f16(kb + (size_t)u * kld, qs[a], hd) * scale;
        } else {
            size_t rb = m->kv_row_bytes;
            size_t pstr = (size_t)c->n_head_kv * rb;
            const uint8_t *kb = m->kv_k + (size_t)slot * c->n_ctx * pstr + (size_t)kvh * rb;
            float ktmp[4][256];
            int u = 0;
            for (; u + 4 <= pos + 1; u += 4) {
                for (int b = 0; b < 4; b++)
                    q4_kv_dequant_vec(m->kv_type, kb + (size_t)(u + b) * pstr, ktmp[b], hd);
                for (int a0 = 0; a0 < group; a0 += 4) {
                    int nq = group - a0 < 4 ? group - a0 : 4;
                    float o[16];
                    attn_dots_4k_fma(ktmp[0], 256, qs + a0, nq, hd, o);
                    for (int a = 0; a < nq; a++)
                        for (int b = 0; b < 4; b++) sc[(size_t)(a0 + a) * c->n_ctx + u + b] = o[a * 4 + b] * scale;
                }
            }
            for (; u <= pos; u++) {
                q4_kv_dequant_vec(m->kv_type, kb + (size_t)u * pstr, ktmp[0], hd);
                for (int a = 0; a < group; a++)
                    sc[(size_t)a * c->n_ctx + u] = attn_dot1(ktmp[0], qs[a], hd) * scale;
            }
        }
        for (int a = 0; a < group; a++) {
            float *scores = sc + (size_t)a * c->n_ctx;
            float mx = -FLT_MAX;
            for (int v = 0; v <= pos; v++) if (scores[v] > mx) mx = scores[v];
            float sum = 0.0f;
            for (int v = 0; v <= pos; v++) {
                float e = expf(scores[v] - mx);
                scores[v] = e;
                sum += e;
            }
            float inv = 1.0f / sum;
            for (int v = 0; v <= pos; v++) scores[v] = scores[v] * inv;   /* w, as before */
        }
        if (m->kv_type == Q4_KV_F32) {
            /* PV register-blocked: 4 heads x 16 dims per pass, each V vector
             * loaded once for 4 heads; per element the fused acc += w*v runs in
             * position order exactly like the scalar loop (which compiles to
             * fmla by element). */
            const float *vb = (const float *)m->kv_v + ((size_t)slot * c->n_ctx * c->n_head_kv + kvh) * hd;
            for (int a0 = 0; a0 < group; a0 += 4) {
                int na = group - a0 < 4 ? group - a0 : 4;
                for (int i0 = 0; i0 < hd; i0 += 16) {
                    float32x4_t acc[4][4];
                    for (int a = 0; a < 4; a++) for (int q = 0; q < 4; q++) acc[a][q] = vdupq_n_f32(0);
                    for (int v = 0; v <= pos; v++) {
                        const float *vt = vb + (size_t)v * kld + i0;
                        float32x4_t V0 = vld1q_f32(vt), V1 = vld1q_f32(vt + 4), V2 = vld1q_f32(vt + 8), V3 = vld1q_f32(vt + 12);
                        for (int a = 0; a < na; a++) {
                            float w = sc[(size_t)(a0 + a) * c->n_ctx + v];
                            acc[a][0] = vfmaq_n_f32(acc[a][0], V0, w);
                            acc[a][1] = vfmaq_n_f32(acc[a][1], V1, w);
                            acc[a][2] = vfmaq_n_f32(acc[a][2], V2, w);
                            acc[a][3] = vfmaq_n_f32(acc[a][3], V3, w);
                        }
                    }
                    for (int a = 0; a < na; a++) {
                        int h = kvh * group + a0 + a;
                        const float *gh = j->gate + ((size_t)t * c->n_head + h) * hd + i0;
                        float *o = j->out + ((size_t)t * c->n_head + h) * hd + i0;
                        float tmp[16];
                        for (int q = 0; q < 4; q++) vst1q_f32(tmp + 4 * q, acc[a][q]);
                        for (int i = 0; i < 16; i++) o[i] = tmp[i] * sigmoid_f(gh[i]);
                    }
                }
            }
        } else if (m->kv_type == Q4_KV_F16) {
            const float16_t *vb = (const float16_t *)m->kv_v + ((size_t)slot * c->n_ctx * c->n_head_kv + kvh) * hd;
            for (int a0 = 0; a0 < group; a0 += 4) {
                int na = group - a0 < 4 ? group - a0 : 4;
                for (int i0 = 0; i0 < hd; i0 += 16) {
                    float32x4_t acc[4][4];
                    for (int a = 0; a < 4; a++) for (int q = 0; q < 4; q++) acc[a][q] = vdupq_n_f32(0);
                    for (int v = 0; v <= pos; v++) {
                        const float16_t *vt = vb + (size_t)v * kld + i0;
                        float16x8_t h0 = vld1q_f16(vt), h1 = vld1q_f16(vt + 8);
                        float32x4_t V0 = vcvt_f32_f16(vget_low_f16(h0));
                        float32x4_t V1 = vcvt_f32_f16(vget_high_f16(h0));
                        float32x4_t V2 = vcvt_f32_f16(vget_low_f16(h1));
                        float32x4_t V3 = vcvt_f32_f16(vget_high_f16(h1));
                        for (int a = 0; a < na; a++) {
                            float w = sc[(size_t)(a0 + a) * c->n_ctx + v];
                            acc[a][0] = vfmaq_n_f32(acc[a][0], V0, w);
                            acc[a][1] = vfmaq_n_f32(acc[a][1], V1, w);
                            acc[a][2] = vfmaq_n_f32(acc[a][2], V2, w);
                            acc[a][3] = vfmaq_n_f32(acc[a][3], V3, w);
                        }
                    }
                    for (int a = 0; a < na; a++) {
                        int h = kvh * group + a0 + a;
                        const float *gh = j->gate + ((size_t)t * c->n_head + h) * hd + i0;
                        float *o = j->out + ((size_t)t * c->n_head + h) * hd + i0;
                        float tmp[16];
                        for (int q = 0; q < 4; q++) vst1q_f32(tmp + 4 * q, acc[a][q]);
                        for (int i = 0; i < 16; i++) o[i] = tmp[i] * sigmoid_f(gh[i]);
                    }
                }
            }
        } else {
            size_t rb = m->kv_row_bytes;
            size_t pstr = (size_t)c->n_head_kv * rb;
            const uint8_t *vb = m->kv_v + (size_t)slot * c->n_ctx * pstr + (size_t)kvh * rb;
            float acc[16][256];
            for (int a = 0; a < group; a++) memset(acc[a], 0, (size_t)hd * sizeof(float));
            float vtmp[4][256];
            int v = 0;
            for (; v + 4 <= pos + 1; v += 4) {
                for (int b = 0; b < 4; b++)
                    q4_kv_dequant_vec(m->kv_type, vb + (size_t)(v + b) * pstr, vtmp[b], hd);
                for (int a0 = 0; a0 < group; a0 += 4) {
                    int na = group - a0 < 4 ? group - a0 : 4;
                    for (int i0 = 0; i0 < hd; i0 += 16) {
                        float32x4_t r[4][4];
                        for (int a = 0; a < na; a++) {
                            const float *ac = acc[a0 + a] + i0;
                            r[a][0] = vld1q_f32(ac + 0);
                            r[a][1] = vld1q_f32(ac + 4);
                            r[a][2] = vld1q_f32(ac + 8);
                            r[a][3] = vld1q_f32(ac + 12);
                        }
                        for (int b = 0; b < 4; b++) {
                            const float *vt = vtmp[b] + i0;
                            float32x4_t V0 = vld1q_f32(vt + 0), V1 = vld1q_f32(vt + 4);
                            float32x4_t V2 = vld1q_f32(vt + 8), V3 = vld1q_f32(vt + 12);
                            for (int a = 0; a < na; a++) {
                                float w = sc[(size_t)(a0 + a) * c->n_ctx + v + b];
                                r[a][0] = vfmaq_n_f32(r[a][0], V0, w);
                                r[a][1] = vfmaq_n_f32(r[a][1], V1, w);
                                r[a][2] = vfmaq_n_f32(r[a][2], V2, w);
                                r[a][3] = vfmaq_n_f32(r[a][3], V3, w);
                            }
                        }
                        for (int a = 0; a < na; a++) {
                            float *ac = acc[a0 + a] + i0;
                            vst1q_f32(ac + 0,  r[a][0]);
                            vst1q_f32(ac + 4,  r[a][1]);
                            vst1q_f32(ac + 8,  r[a][2]);
                            vst1q_f32(ac + 12, r[a][3]);
                        }
                    }
                }
            }
            for (; v <= pos; v++) {
                q4_kv_dequant_vec(m->kv_type, vb + (size_t)v * pstr, vtmp[0], hd);
                for (int a = 0; a < group; a++) {
                    float w = sc[(size_t)a * c->n_ctx + v];
                    float *ac = acc[a];
                    for (int i = 0; i < hd; i += 16) {
                        vst1q_f32(ac + i + 0,  vfmaq_n_f32(vld1q_f32(ac + i + 0),  vld1q_f32(vtmp[0] + i + 0),  w));
                        vst1q_f32(ac + i + 4,  vfmaq_n_f32(vld1q_f32(ac + i + 4),  vld1q_f32(vtmp[0] + i + 4),  w));
                        vst1q_f32(ac + i + 8,  vfmaq_n_f32(vld1q_f32(ac + i + 8),  vld1q_f32(vtmp[0] + i + 8),  w));
                        vst1q_f32(ac + i + 12, vfmaq_n_f32(vld1q_f32(ac + i + 12), vld1q_f32(vtmp[0] + i + 12), w));
                    }
                }
            }
            for (int a = 0; a < group; a++) {
                int h = kvh * group + a;
                const float *gh = j->gate + ((size_t)t * c->n_head + h) * hd;
                float *o = j->out + ((size_t)t * c->n_head + h) * hd;
                for (int i = 0; i < hd; i++) o[i] = acc[a][i] * sigmoid_f(gh[i]);
            }
        }
    }
}
/* split-K grouped attention (2026-12-23): at T=2 the grouped path has only
 * T*n_head_kv = 4 tasks for a 6-thread pool, and the T=1 per-head path
 * reads each kv head's K/V once per query head. Each (token, kv head) is
 * split into fixed key chunks [ci*chunk, (ci+1)*chunk); a chunk writes its
 * per-head max, exp-sum and unnormalised PV (flash-decoding partials),
 * merged in chunk order after the pool run. Chunk bounds are absolute
 * positions, so a token's result does not depend on T: decode (T=1) and
 * MTP verify (T=2/3) stay identical to each other. Not bit-identical to
 * the unsplit paths (sum order, fused QK). */
typedef struct { attn_batch_job *j; _Atomic int next; int ntask, ns, chunk; float *part; } attn_split_job;
static void attn_split_worker(void *arg, int tid, int nt, int n) {
    (void)tid; (void)nt; (void)n;
    attn_split_job *g = (attn_split_job *)arg;
    attn_batch_job *j = g->j;
    qwen4_model *m = j->m;
    q4_cfg *c = &m->c;
    int slot = j->L->full_slot;
    const float scale = 1.0f / sqrtf((float)c->head_dim);
    int group = c->n_head / c->n_head_kv;
    const int hd = c->head_dim, ps = hd + 2;
    static __thread float *sc; static __thread size_t sc_cap;
    size_t need = (size_t)group * (size_t)g->chunk;
    if (sc_cap < need) { free(sc); sc = (float *)malloc(need * sizeof(float)); sc_cap = sc ? need : 0; if (!sc) abort(); }
    size_t kld = (size_t)c->n_head_kv * hd;
    size_t rb = m->kv_row_bytes;
    size_t pstr = (size_t)c->n_head_kv * rb;
    for (;;) {
        int task = atomic_fetch_add_explicit(&g->next, 1, memory_order_relaxed);
        if (task >= g->ntask) break;
        int tk = task / g->ns, ci = task % g->ns;
        int t = j->T - 1 - tk / c->n_head_kv;
        int kvh = tk % c->n_head_kv;
        int pos = j->pos0 + t, nk = pos + 1;
        int u0 = ci * g->chunk, u1 = u0 + g->chunk < nk ? u0 + g->chunk : nk;
        float *pp = g->part + ((size_t)(t * c->n_head + kvh * group) * g->ns + ci) * ps;
        /* layout: part[t][h][ci][ps], head stride ns*ps */
        if (u0 >= u1) {
            for (int a = 0; a < group; a++) { float *q = pp + (size_t)a * g->ns * ps; q[0] = -FLT_MAX; q[1] = 0; }
            continue;
        }
        int len = u1 - u0;
        const float *qs[16];
        for (int a = 0; a < group && a < 16; a++)
            qs[a] = j->q + ((size_t)t * c->n_head + kvh * group + a) * hd;
        if (m->kv_type == Q4_KV_F32) {
            const float *kb = (const float *)m->kv_k + ((size_t)slot * c->n_ctx * c->n_head_kv + kvh) * hd + (size_t)u0 * kld;
            int u = 0;
            for (; u + 4 <= len; u += 4) {
                for (int a0 = 0; a0 < group; a0 += 4) {
                    int nq = group - a0 < 4 ? group - a0 : 4;
                    float o[16];
                    (attn_fma_on() ? attn_dots_4k_fma : attn_dots_4k)(kb + (size_t)u * kld, kld, qs + a0, nq, hd, o);
                    for (int a = 0; a < nq; a++)
                        for (int b = 0; b < 4; b++) sc[(size_t)(a0 + a) * g->chunk + u + b] = o[a * 4 + b] * scale;
                }
            }
            for (; u < len; u++)
                for (int a = 0; a < group; a++)
                    sc[(size_t)a * g->chunk + u] = attn_dot1(kb + (size_t)u * kld, qs[a], hd) * scale;
        } else if (m->kv_type == Q4_KV_F16) {
            const float16_t *kb = (const float16_t *)m->kv_k + ((size_t)slot * c->n_ctx + (size_t)u0) * kld + (size_t)kvh * hd;
            int u = 0;
            for (; u + 4 <= len; u += 4) {
                for (int a0 = 0; a0 < group; a0 += 4) {
                    int nq = group - a0 < 4 ? group - a0 : 4;
                    float o[16];
                    attn_dots_4k_f16(kb + (size_t)u * kld, kld, qs + a0, nq, hd, o);
                    for (int a = 0; a < nq; a++)
                        for (int b = 0; b < 4; b++) sc[(size_t)(a0 + a) * g->chunk + u + b] = o[a * 4 + b] * scale;
                }
            }
            for (; u < len; u++)
                for (int a = 0; a < group; a++)
                    sc[(size_t)a * g->chunk + u] = attn_dot1_f16(kb + (size_t)u * kld, qs[a], hd) * scale;
        } else {
            const uint8_t *kb = m->kv_k + ((size_t)slot * c->n_ctx + (size_t)u0) * pstr + (size_t)kvh * rb;
            float ktmp[4][256];
            int u = 0;
            for (; u + 4 <= len; u += 4) {
                for (int b = 0; b < 4; b++)
                    q4_kv_dequant_vec(m->kv_type, kb + (size_t)(u + b) * pstr, ktmp[b], hd);
                for (int a0 = 0; a0 < group; a0 += 4) {
                    int nq = group - a0 < 4 ? group - a0 : 4;
                    float o[16];
                    attn_dots_4k_fma(ktmp[0], 256, qs + a0, nq, hd, o);
                    for (int a = 0; a < nq; a++)
                        for (int b = 0; b < 4; b++) sc[(size_t)(a0 + a) * g->chunk + u + b] = o[a * 4 + b] * scale;
                }
            }
            for (; u < len; u++) {
                q4_kv_dequant_vec(m->kv_type, kb + (size_t)u * pstr, ktmp[0], hd);
                for (int a = 0; a < group; a++)
                    sc[(size_t)a * g->chunk + u] = attn_dot1(ktmp[0], qs[a], hd) * scale;
            }
        }
        for (int a = 0; a < group; a++) {
            float *scores = sc + (size_t)a * g->chunk;
            float mx = -FLT_MAX;
            for (int v = 0; v < len; v++) if (scores[v] > mx) mx = scores[v];
            float sum = 0.0f;
            for (int v = 0; v < len; v++) { float e = expf(scores[v] - mx); scores[v] = e; sum += e; }
            float *q = pp + (size_t)a * g->ns * ps; q[0] = mx; q[1] = sum;
        }
        if (m->kv_type == Q4_KV_F32) {
            const float *vb = (const float *)m->kv_v + ((size_t)slot * c->n_ctx * c->n_head_kv + kvh) * hd + (size_t)u0 * kld;
            for (int a0 = 0; a0 < group; a0 += 4) {
                int na = group - a0 < 4 ? group - a0 : 4;
                for (int i0 = 0; i0 < hd; i0 += 16) {
                    float32x4_t acc[4][4];
                    for (int a = 0; a < 4; a++) for (int q = 0; q < 4; q++) acc[a][q] = vdupq_n_f32(0);
                    for (int v = 0; v < len; v++) {
                        const float *vt = vb + (size_t)v * kld + i0;
                        float32x4_t V0 = vld1q_f32(vt), V1 = vld1q_f32(vt + 4), V2 = vld1q_f32(vt + 8), V3 = vld1q_f32(vt + 12);
                        for (int a = 0; a < na; a++) {
                            float w = sc[(size_t)(a0 + a) * g->chunk + v];
                            acc[a][0] = vfmaq_n_f32(acc[a][0], V0, w);
                            acc[a][1] = vfmaq_n_f32(acc[a][1], V1, w);
                            acc[a][2] = vfmaq_n_f32(acc[a][2], V2, w);
                            acc[a][3] = vfmaq_n_f32(acc[a][3], V3, w);
                        }
                    }
                    for (int a = 0; a < na; a++) {
                        float *o = pp + (size_t)(a0 + a) * g->ns * ps + 2 + i0;
                        for (int q = 0; q < 4; q++) vst1q_f32(o + 4 * q, acc[a][q]);
                    }
                }
            }
        } else if (m->kv_type == Q4_KV_F16) {
            const float16_t *vb = (const float16_t *)m->kv_v + ((size_t)slot * c->n_ctx + (size_t)u0) * kld + (size_t)kvh * hd;
            for (int a0 = 0; a0 < group; a0 += 4) {
                int na = group - a0 < 4 ? group - a0 : 4;
                for (int i0 = 0; i0 < hd; i0 += 16) {
                    float32x4_t acc[4][4];
                    for (int a = 0; a < 4; a++) for (int q = 0; q < 4; q++) acc[a][q] = vdupq_n_f32(0);
                    for (int v = 0; v < len; v++) {
                        const float16_t *vt = vb + (size_t)v * kld + i0;
                        float16x8_t h0 = vld1q_f16(vt), h1 = vld1q_f16(vt + 8);
                        float32x4_t V0 = vcvt_f32_f16(vget_low_f16(h0));
                        float32x4_t V1 = vcvt_f32_f16(vget_high_f16(h0));
                        float32x4_t V2 = vcvt_f32_f16(vget_low_f16(h1));
                        float32x4_t V3 = vcvt_f32_f16(vget_high_f16(h1));
                        for (int a = 0; a < na; a++) {
                            float w = sc[(size_t)(a0 + a) * g->chunk + v];
                            acc[a][0] = vfmaq_n_f32(acc[a][0], V0, w);
                            acc[a][1] = vfmaq_n_f32(acc[a][1], V1, w);
                            acc[a][2] = vfmaq_n_f32(acc[a][2], V2, w);
                            acc[a][3] = vfmaq_n_f32(acc[a][3], V3, w);
                        }
                    }
                    for (int a = 0; a < na; a++) {
                        float *o = pp + (size_t)(a0 + a) * g->ns * ps + 2 + i0;
                        for (int q = 0; q < 4; q++) vst1q_f32(o + 4 * q, acc[a][q]);
                    }
                }
            }
        } else {
            const uint8_t *vb = m->kv_v + ((size_t)slot * c->n_ctx + (size_t)u0) * pstr + (size_t)kvh * rb;
            float acc[16][256];
            for (int a = 0; a < group; a++) memset(acc[a], 0, (size_t)hd * sizeof(float));
            float vtmp[256];
            for (int v = 0; v < len; v++) {
                q4_kv_dequant_vec(m->kv_type, vb + (size_t)v * pstr, vtmp, hd);
                for (int a = 0; a < group; a++) {
                    float w = sc[(size_t)a * g->chunk + v];
                    float *ac = acc[a];
                    for (int i = 0; i < hd; i += 16) {
                        vst1q_f32(ac + i + 0,  vfmaq_n_f32(vld1q_f32(ac + i + 0),  vld1q_f32(vtmp + i + 0),  w));
                        vst1q_f32(ac + i + 4,  vfmaq_n_f32(vld1q_f32(ac + i + 4),  vld1q_f32(vtmp + i + 4),  w));
                        vst1q_f32(ac + i + 8,  vfmaq_n_f32(vld1q_f32(ac + i + 8),  vld1q_f32(vtmp + i + 8),  w));
                        vst1q_f32(ac + i + 12, vfmaq_n_f32(vld1q_f32(ac + i + 12), vld1q_f32(vtmp + i + 12), w));
                    }
                }
            }
            for (int a = 0; a < group; a++)
                memcpy(pp + (size_t)a * g->ns * ps + 2, acc[a], (size_t)hd * sizeof(float));
        }
    }
}
static void attn_split_merge(attn_split_job *g) {
    attn_batch_job *j = g->j;
    q4_cfg *c = &j->m->c;
    const int hd = c->head_dim, ps = hd + 2, ns = g->ns;
    for (int t = 0; t < j->T; t++)
        for (int h = 0; h < c->n_head; h++) {
            const float *pp = g->part + (size_t)(t * c->n_head + h) * ns * ps;
            float M = -FLT_MAX;
            for (int ci = 0; ci < ns; ci++) if (pp[(size_t)ci * ps + 1] > 0 && pp[(size_t)ci * ps] > M) M = pp[(size_t)ci * ps];
            float acc[256], L = 0;
            memset(acc, 0, (size_t)hd * sizeof(float));
            for (int ci = 0; ci < ns; ci++) {
                const float *q = pp + (size_t)ci * ps;
                if (q[1] <= 0) continue;
                float f = expf(q[0] - M);
                L += f * q[1];
                for (int i = 0; i < hd; i++) acc[i] += f * q[2 + i];
            }
            float inv = 1.0f / L;
            const float *gh = j->gate + ((size_t)t * c->n_head + h) * hd;
            float *o = j->out + ((size_t)t * c->n_head + h) * hd;
            for (int i = 0; i < hd; i++) o[i] = acc[i] * inv * sigmoid_f(gh[i]);
        }
}
/* FOLD8_ATTN_SPLIT=<chunk keys> (multiple of 4; 0 = off), used for
 * T <= 8 batches and T=1 decode. Default 64 (2026-12-23; split/grouped
 * time ratio at pos ~370/700/1030: 64 0.79-0.81/0.66/0.61-0.64, 128
 * 0.85/0.70/0.66, 32 0.81/0.70/0.65, 256 1.03/0.71/0.67). First measured at 128: paired
 * in-call timing (FOLD8_ATTN_BENCH) split vs grouped per layer at T=2
 * 222/278 us at pos 377, 496/727 at 714, 737/1105 at 1047; max |diff| vs
 * the grouped path ~6e-7 (FOLD8_ATTN_SPLIT_CHECK). */
static int attn_split_chunk(void) {
    static int v = -1;
    if (v < 0) { v = q4_env_int("FOLD8_ATTN_SPLIT", 64); if (v < 0) v = 0; v = (v + 3) & ~3; }
    return v;
}
static void attn_split_run(qwen4_model *m, attn_batch_job *j) {
    q4_cfg *c = &m->c;
    int chunk = attn_split_chunk();
    int ns = (j->pos0 + j->T + chunk - 1) / chunk;
    static float *part; static size_t part_cap;
    size_t need = (size_t)j->T * c->n_head * ns * (c->head_dim + 2);
    if (part_cap < need) { free(part); part = (float *)malloc(need * sizeof(float)); if (!part) abort(); part_cap = need; }
    attn_split_job sg = { j, 0, j->T * c->n_head_kv * ns, ns, chunk, part };
    if (m->pool && pool_size(m->pool) > 1) pool_run(m->pool, attn_split_worker, &sg, sg.ntask);
    else attn_split_worker(&sg, 0, 1, sg.ntask);
    attn_split_merge(&sg);
}
static void attn_split_t1(qwen4_model *m, q4_layer *L, int pos, float *q, float *gate, float *out) {
    attn_batch_job bj = { m, L, 1, pos, q, gate, out, NULL };
    attn_split_run(m, &bj);
}
static int attn_split_ok(const q4_cfg *c, int T) {
    return attn_split_chunk() > 0 && T <= 8 && (c->head_dim % 16) == 0 &&
           c->head_dim <= 256 && c->n_head / c->n_head_kv <= 16;
}
static int attn_grp_min_t(void) {
    static int v = -1;
    /* default 2 since 2026-12-23 (was 8): MTP verify (T=2) attention at
     * pos 1544 30 -> 18-20 ms/token, 1500-token essay +5% (paired, same
     * start skin), output identical (lane-exact with the per-head path) */
    if (v < 0) v = q4_env_int("FOLD8_ATTN_GRP_T", 2);   /* 0 = off */
    return v;
}

/* norm + rotate K row t of the batch buffers and store K/V at pos */
static void kv_store_row(qwen4_model *m, q4_layer *L, int t, int pos) {
    q4_cfg *c = &m->c;
    q4_batch *B = &m->B;
    size_t rb = m->kv_row_bytes;
    size_t row = ((size_t)L->full_slot * c->n_ctx + (size_t)pos) * c->n_head_kv * rb;
    if (pos >= m->kv_hi) m->kv_hi = pos + 1;
    for (int h = 0; h < c->n_head_kv; h++) {
        float *k = B->kbuf + ((size_t)t * c->n_head_kv + h) * c->head_dim;
        float *v = B->vbuf + ((size_t)t * c->n_head_kv + h) * c->head_dim;
        rmsnorm_f(k, (const float *)L->attn_k_norm->data, k, c->head_dim, c->rms_eps);
        rope_vec(m, k, pos);
        q4_kv_quant_vec(m->kv_type, m->kv_k + row + (size_t)h * rb, k, c->head_dim);
        q4_kv_quant_vec(m->kv_type, m->kv_v + row + (size_t)h * rb, v, c->head_dim);
    }
}
static void kv_store_rows(qwen4_model *m, q4_layer *L, const int *pos, int T) {
    for (int t = 0; t < T; t++) kv_store_row(m, L, t, pos[t]);
}
#include "qwen4_qsa.h"

static int qwen4_gpu_attn_prefill(qwen4_model *m, q4_layer *L, int pos0, int T,
                                  const float *q, const float *qgate, float *out) {
    if (!gpu_requested(0)) return 0;
    const int gm = gpu_mode();
    if (gm != GPU_MODE_ATTN && gm != GPU_MODE_PREFILL && gm != GPU_MODE_ALL) return 0;
    static int attn_mint = -1;
    if (attn_mint < 0) attn_mint = q4_env_int("FOLD8_GPU_ATTN_MINT", 32);
    q4_cfg *c = &m->c;
    const int H = c->n_head, KV = c->n_head_kv, D = c->head_dim;
    if (T < attn_mint || (D != 64 && D != 128 && D != 256 && D != 512)) return 0;
    const int klen = pos0 + T;
    if (klen < 1) return 0;
    const size_t kv_elems = (size_t)KV * (size_t)klen * (size_t)D;
    static uint16_t *kh_buf, *vh_buf;
    static size_t kv_cap;
    static int *lo_buf, *cnt_buf;
    static int t_cap;
    if (kv_cap < kv_elems) {
        uint16_t *nk = (uint16_t *)realloc(kh_buf, kv_elems * sizeof(uint16_t));
        uint16_t *nv = (uint16_t *)realloc(vh_buf, kv_elems * sizeof(uint16_t));
        if (!nk || !nv) return 0;
        kh_buf = nk; vh_buf = nv; kv_cap = kv_elems;
    }
    if (t_cap < T) {
        int *nl = (int *)realloc(lo_buf, (size_t)T * sizeof(int));
        int *nc = (int *)realloc(cnt_buf, (size_t)T * sizeof(int));
        if (!nl || !nc) return 0;
        lo_buf = nl; cnt_buf = nc; t_cap = T;
    }
    for (int t = 0; t < T; t++) { lo_buf[t] = 0; cnt_buf[t] = pos0 + t + 1; }
    const int slot = L->full_slot;
    if (m->kv_type == Q4_KV_F32) {
        const float *kvk_f = (const float *)m->kv_k;
        const float *kvv_f = (const float *)m->kv_v;
        for (int p = 0; p < klen; p++) {
            for (int kh = 0; kh < KV; kh++) {
                const float *ks = kvk_f + (((size_t)slot * c->n_ctx + (size_t)p) * KV + kh) * D;
                const float *vs = kvv_f + (((size_t)slot * c->n_ctx + (size_t)p) * KV + kh) * D;
                __fp16 *kd = (__fp16 *)(kh_buf + ((size_t)kh * klen + (size_t)p) * D);
                __fp16 *vd = (__fp16 *)(vh_buf + ((size_t)kh * klen + (size_t)p) * D);
                for (int i = 0; i < D; i += 4) {
                    vst1_f16(kd + i, vcvt_f16_f32(vld1q_f32(ks + i)));
                    vst1_f16(vd + i, vcvt_f16_f32(vld1q_f32(vs + i)));
                }
            }
        }
    } else if (m->kv_type == Q4_KV_F16) {
        const size_t rb = m->kv_row_bytes;
        const size_t pstr = (size_t)KV * rb;
        const uint8_t *kb = m->kv_k + (size_t)slot * c->n_ctx * pstr;
        const uint8_t *vb = m->kv_v + (size_t)slot * c->n_ctx * pstr;
        for (int p = 0; p < klen; p++) {
            for (int kh = 0; kh < KV; kh++) {
                memcpy(kh_buf + ((size_t)kh * klen + (size_t)p) * D, kb + (size_t)p * pstr + (size_t)kh * rb, (size_t)D * 2);
                memcpy(vh_buf + ((size_t)kh * klen + (size_t)p) * D, vb + (size_t)p * pstr + (size_t)kh * rb, (size_t)D * 2);
            }
        }
    } else {
        const size_t rb = m->kv_row_bytes;
        const size_t pstr = (size_t)KV * rb;
        const uint8_t *kb = m->kv_k + (size_t)slot * c->n_ctx * pstr;
        const uint8_t *vb = m->kv_v + (size_t)slot * c->n_ctx * pstr;
        float tmp[512];
        for (int p = 0; p < klen; p++) {
            for (int kh = 0; kh < KV; kh++) {
                q4_kv_dequant_vec(m->kv_type, kb + (size_t)p * pstr + (size_t)kh * rb, tmp, D);
                __fp16 *kd = (__fp16 *)(kh_buf + ((size_t)kh * klen + (size_t)p) * D);
                for (int i = 0; i < D; i += 4) vst1_f16(kd + i, vcvt_f16_f32(vld1q_f32(tmp + i)));
                q4_kv_dequant_vec(m->kv_type, vb + (size_t)p * pstr + (size_t)kh * rb, tmp, D);
                __fp16 *vd = (__fp16 *)(vh_buf + ((size_t)kh * klen + (size_t)p) * D);
                for (int i = 0; i < D; i += 4) vst1_f16(vd + i, vcvt_f16_f32(vld1q_f32(tmp + i)));
            }
        }
    }
    if (!gpu_attn_prefill(q, kh_buf, vh_buf, out, T, H, KV, D, klen, lo_buf, cnt_buf, 1.0f / sqrtf((float)D)))
        return 0;
    const size_t total = (size_t)T * (size_t)H * (size_t)D;
    const float32x4_t one = vdupq_n_f32(1.0f);
    for (size_t i = 0; i + 4 <= total; i += 4) {
        float32x4_t g = vld1q_f32(qgate + i);
        float32x4_t s = vdivq_f32(one, vaddq_f32(one, vexpf4(vnegq_f32(g))));
        vst1q_f32(out + i, vmulq_f32(vld1q_f32(out + i), s));
    }
    return 1;
}

static void qsa_layer_batch(qwen4_model *m, q4_layer *L, int pos0, int T,
                            const float *x, float *out) {
    q4_cfg *c = &m->c;
    q4_batch *B = &m->B;
    PF_LAP(-1);
    {
        uint32_t ty[3] = { L->attn_q->type, L->attn_k->type, L->attn_v->type };
        const void *wp[3] = { L->attn_q->data, L->attn_k->data, L->attn_v->data };
        uint64_t no[3] = { (uint64_t)c->n_head * c->head_dim * 2, (uint64_t)c->n_head_kv * c->head_dim,
                           (uint64_t)c->n_head_kv * c->head_dim };
        float *cs[3] = { B->qfull, B->kbuf, B->vbuf };
        matmul_n(m, 3, ty, wp, no, cs, c->n_embd, x, T);
    }
    PF_LAP(PFS_QSA_IN);
    for (int t = 0; t < T; t++) {
        int pos = pos0 + t;
        float *qf = B->qfull + (size_t)t * c->n_head * c->head_dim * 2;
        for (int h = 0; h < c->n_head; h++) {
            float *q = B->qbuf + ((size_t)t * c->n_head + h) * c->head_dim;
            float *g = B->qgate + ((size_t)t * c->n_head + h) * c->head_dim;
            memcpy(q, qf + (size_t)h * c->head_dim * 2, (size_t)c->head_dim * sizeof(float));
            memcpy(g, qf + (size_t)h * c->head_dim * 2 + c->head_dim,
                   (size_t)c->head_dim * sizeof(float));
            rmsnorm_f(q, (const float *)L->attn_q_norm->data, q, c->head_dim, c->rms_eps);
            rope_vec(m, q, pos);
        }
        kv_store_row(m, L, t, pos);
    }
    PF_LAP(PFS_QSA_PREP);
    const int Tall = T;
    if (m->idx_on) {
        int ps[QS_SUB];
        for (int o = 0; o < T; o += QS_SUB) {
            int n = T - o < QS_SUB ? T - o : QS_SUB;
            for (int t = 0; t < n; t++) ps[t] = pos0 + o + t;
            qs_store_keys(m, L, ps, n, x + (size_t)o * c->n_embd);
        }
        PF_LAP(PFS_QSA_SEL);
        /* rows from qs_first_sparse on drop blocks; the ones before are dense */
        int T0 = qs_first_sparse(m) - pos0;
        T0 = T0 < 0 ? 0 : T0 > T ? T : T0;
        if (T0 < T) {
            const size_t nd = (size_t)c->n_head * c->head_dim;
            qs_attention(m, L, pos0 + T0, T - T0, x + (size_t)T0 * c->n_embd, B->qbuf + (size_t)T0 * nd,
                         B->qgate + (size_t)T0 * nd, B->att_out + (size_t)T0 * nd);
            T = T0;
        }
    }
    attn_batch_job j = { m, L, T, pos0, B->qbuf, B->qgate, B->att_out, B->scores };
    int tasks = T * c->n_head;
    if (T == 0) {
    } else if (qwen4_gpu_attn_prefill(m, L, pos0, T, B->qbuf, B->qgate, B->att_out)) {
    } else if (sa_on(m, T)) {
        sa_attention(m, L, pos0, T, NULL, B->qbuf, B->qgate, B->att_out);
    } else if (attn_split_ok(c, T) ||
        (attn_grp_min_t() > 0 && T >= attn_grp_min_t() && (c->head_dim % 16) == 0 &&
         c->n_head / c->n_head_kv <= 16 && c->head_dim <= 256)) {
        if (attn_split_ok(c, T)) {
            attn_split_run(m, &j);
            static int abench = -1;
            if (abench < 0) abench = getenv("FOLD8_ATTN_BENCH") != NULL;
            static int acheck = -1;
            if (acheck < 0) acheck = getenv("FOLD8_ATTN_SPLIT_CHECK") != NULL;
            if (abench || acheck) {   /* paired timing / max |split - grouped|, same call */
                static double ts, tg; static long nc;
                size_t no = (size_t)T * c->n_head * c->head_dim;
                static float *keep; static size_t kc;
                if (kc < no) { free(keep); keep = (float *)malloc(no * sizeof(float)); kc = no; }
                double t0 = pf_now();
                attn_split_run(m, &j);
                double t1 = pf_now();
                memcpy(keep, j.out, no * sizeof(float));
                attn_grp_job g = { &j, 0, T * c->n_head_kv };
                if (m->pool) pool_run(m->pool, attn_grp_worker, &g, g.ntask); else attn_grp_worker(&g, 0, 1, g.ntask);
                double t2 = pf_now();
                ts += t1 - t0; tg += t2 - t1; nc++;
                if (acheck) {
                    double md = 0, mx = 0;
                    for (size_t i = 0; i < no; i++) { double d = fabs(keep[i] - j.out[i]); if (d > md) md = d; if (fabs(j.out[i]) > mx) mx = fabs(j.out[i]); }
                    fprintf(stderr, "[asplit] pos %d T %d maxdiff %.3g max %.3g\n", pos0, T, md, mx);
                }
                memcpy(j.out, keep, no * sizeof(float));
                if (abench && (nc % 2000) == 0) fprintf(stderr, "[abench] pos %d calls %ld split %.1f us grp %.1f us\n", pos0, nc, ts / nc * 1e6, tg / nc * 1e6), ts = tg = 0, nc = 0;
            }
        } else {
        attn_grp_job g = { &j, 0, T * c->n_head_kv };   /* head_dim % 16 == 0 required by the PV block */
        if (m->pool && pool_size(m->pool) > 1) pool_run(m->pool, attn_grp_worker, &g, g.ntask);
        else attn_grp_worker(&g, 0, 1, g.ntask);
        }
    } else if (m->pool && pool_size(m->pool) > 1) pool_run(m->pool, attn_batch_worker, &j, tasks);
    else attn_batch_worker(&j, 0, 1, tasks);
    PF_LAP(PFS_QSA_ATT);
    matmul(m, L->attn_output->type, L->attn_output->data,
           (uint64_t)c->n_head * c->head_dim, c->n_embd, B->att_out, NULL, Tall, out);
    PF_LAP(PFS_QSA_OUT);
}

/* batched causal conv over channels: each channel walks all T tokens with
 * its window in registers - same per-channel sum order as the per-token
 * loop. ckpt_conv (if set) receives the window after token 0. */
typedef struct {
    q4_layer *L; const float *cw; int kern, hist, qkv_n, T;
    const float *qz; size_t qz_stride; float *co; float *ckpt_conv;
    int ck_rows; size_t ck_stride;
} gconv_job;
/* kernel 4 / history 3 fast path (2026-12-22): 4 adjacent channels per
 * NEON lane group, so each token's inputs are one contiguous load instead
 * of a 48 KB-strided scalar walk. Per channel the arithmetic is the scalar
 * loop's fused chain fma(w0,h0,0) -> fma(w1,h1) -> fma(w2,h2) -> fma(w3,x),
 * then silu_f per element (bit-identical). FOLD8_GCONV_V=0 disables. */
static int gconv_v_on(void) {
    static int v = -1;
    if (v < 0) v = q4_env_flag("FOLD8_GCONV_V", 1);
    return v;
}
static void gconv_worker(void *arg, int tid, int nt, int n) {
    gconv_job *j = (gconv_job *)arg;
    int c0 = n * tid / nt, c1 = n * (tid + 1) / nt;
    if (j->kern == 4 && j->hist == 3 && gconv_v_on()) {
        c0 &= ~3; c1 = tid == nt - 1 ? n : (c1 & ~3);
        int ch = c0;
        for (; ch + 4 <= c1; ch += 4) {
            float32x4x4_t W = vld4q_f32(j->cw + (size_t)ch * 4);
            float *cs = j->L->conv_state;
            float32x4_t h0 = vld1q_f32(cs + ch), h1 = vld1q_f32(cs + j->qkv_n + ch),
                        h2 = vld1q_f32(cs + 2 * (size_t)j->qkv_n + ch);
            for (int t = 0; t < j->T; t++) {
                float32x4_t xv = vld1q_f32(j->qz + (size_t)t * j->qz_stride + ch);
                float32x4_t sum = vfmaq_f32(vdupq_n_f32(0.0f), W.val[0], h0);
                sum = vfmaq_f32(sum, W.val[1], h1);
                sum = vfmaq_f32(sum, W.val[2], h2);
                sum = vfmaq_f32(sum, W.val[3], xv);
                float *co = j->co + (size_t)t * j->qkv_n + ch;
                if (vsig_on()) {
                    vst1q_f32(co, vmulq_f32(sum, vsigmoid4(sum)));
                } else {
                    float sv[4]; vst1q_f32(sv, sum);
                    co[0] = silu_f(sv[0]); co[1] = silu_f(sv[1]); co[2] = silu_f(sv[2]); co[3] = silu_f(sv[3]);
                }
                h0 = h1; h1 = h2; h2 = xv;
                if (t < j->ck_rows && j->ckpt_conv) {
                    float *ck = j->ckpt_conv + (size_t)t * j->ck_stride;
                    vst1q_f32(ck + ch, h0); vst1q_f32(ck + j->qkv_n + ch, h1);
                    vst1q_f32(ck + 2 * (size_t)j->qkv_n + ch, h2);
                }
            }
            vst1q_f32(cs + ch, h0); vst1q_f32(cs + j->qkv_n + ch, h1);
            vst1q_f32(cs + 2 * (size_t)j->qkv_n + ch, h2);
        }
        c0 = ch;   /* leftover channels (n % 4) take the scalar loop */
    }
    for (int ch = c0; ch < c1; ch++) {
        float win[8];
        for (int k = 0; k < j->hist; k++) win[k] = j->L->conv_state[(size_t)k * j->qkv_n + ch];
        const float *w = j->cw + (size_t)ch * j->kern;
        for (int t = 0; t < j->T; t++) {
            float xv = j->qz[(size_t)t * j->qz_stride + ch];
            float sum = 0.0f;
            for (int k = 0; k < j->hist; k++) sum += w[k] * win[k];
            sum += w[j->hist] * xv;
            j->co[(size_t)t * j->qkv_n + ch] = silu_f(sum);
            for (int k = 0; k + 1 < j->hist; k++) win[k] = win[k + 1];
            if (j->hist > 0) win[j->hist - 1] = xv;
            if (t < j->ck_rows && j->ckpt_conv)
                for (int k = 0; k < j->hist; k++)
                    j->ckpt_conv[(size_t)t * j->ck_stride + (size_t)k * j->qkv_n + ch] = win[k];
        }
        for (int k = 0; k < j->hist; k++) j->L->conv_state[(size_t)k * j->qkv_n + ch] = win[k];
    }
}

typedef struct {
    const float *qkvz; size_t row; const float *ba; const float *ssm_a, *dt;
    int t0; npu_gdn_io io; float *out; size_t out_stride; int drain;
} gdn_npu_job;
static void gdn_npu_worker(void *arg, int tid, int nt, int n) {
    gdn_npu_job *j = (gdn_npu_job *)arg;
    int r0 = n * tid / nt, r1 = n * (tid + 1) / nt;
    for (int r = r0; r < r1; r++) {
        int t = j->t0 + r;
        if (j->drain) {
            const uint16_t *y = j->io.y + (size_t)r * 4096;
            npu_gdn_cache_flush(y, 4096 * 2);
            float *o = j->out + (size_t)t * j->out_stride;
            for (int p = 0; p < 32; p++) {
                const __fp16 *ys = (const __fp16 *)(y + (size_t)p * 128);
                float *od = o + (size_t)npu_gdn_head(p) * 128;
                for (int i = 0; i < 128; i += 8) {
                    float16x8_t v = vld1q_f16(ys + i);
                    vst1q_f32(od + i, vcvt_f32_f16(vget_low_f16(v)));
                    vst1q_f32(od + i + 4, vcvt_f32_f16(vget_high_f16(v)));
                }
            }
            continue;
        }
        const float *src = j->qkvz + (size_t)t * j->row;
        uint16_t *q16 = j->io.qkv16 + (size_t)r * 8192, *z16 = j->io.z16 + (size_t)r * 4096;
        for (int i = 0; i < 4096; i += 8)
            vst1q_f16((__fp16 *)(q16 + i), vcombine_f16(vcvt_f16_f32(vld1q_f32(src + i)),
                                                      vcvt_f16_f32(vld1q_f32(src + i + 4))));
        for (int p = 0; p < 32; p++) {
            int h = npu_gdn_head(p);
            const float *vs = src + 4096 + (size_t)h * 128, *zs = src + 8192 + (size_t)h * 128;
            uint16_t *vd = q16 + 4096 + (size_t)p * 128, *zd = z16 + (size_t)p * 128;
            for (int i = 0; i < 128; i += 8) {
                vst1q_f16((__fp16 *)(vd + i), vcombine_f16(vcvt_f16_f32(vld1q_f32(vs + i)),
                                                          vcvt_f16_f32(vld1q_f32(vs + i + 4))));
                vst1q_f16((__fp16 *)(zd + i), vcombine_f16(vcvt_f16_f32(vld1q_f32(zs + i)),
                                                          vcvt_f16_f32(vld1q_f32(zs + i + 4))));
            }
            const float *bat = j->ba + (size_t)t * 64;
            j->io.beta[r][p] = sigmoid_f(bat[h]);
            j->io.g[r][p] = j->ssm_a[h] * softplus_f(bat[32 + h] + j->dt[h]);
        }
        npu_gdn_cache_flush(q16, 8192 * 2);
        npu_gdn_cache_flush(z16, 4096 * 2);
    }
}
/* run conv + recurrence of T tokens on the DSP; out [T][4096] engine order.
 * -1: the DSP went away (another app can take the whole CDSP down); every
 * layer's state is back on the CPU as it was before this call */
static int gdn_npu_batch(qwen4_model *m, q4_layer *L, int T, float *out, size_t out_stride, double *pg0) {
    q4_batch *B = &m->B;
    if (!L->ngl_live) {
        npu_gdn_load(L->ngl, L->ngl_zero ? NULL : L->ssm_state, L->ngl_zero ? NULL : L->conv_state);
        L->ngl_live = 1; L->ngl_zero = 0;
    }
    gdn_npu_job j = { B->qkvz, 12288, B->ba, (const float *)L->ssm_a->data, (const float *)L->ssm_dt->data,
                      0, { 0 }, out, out_stride, 0 };
    npu_gdn_bufs(&j.io);
    npu_gdn_save(L->ngl);
    for (int t0 = 0; t0 < T; t0 += NPU_GDN_MAXB) {
        int b = T - t0 < NPU_GDN_MAXB ? T - t0 : NPU_GDN_MAXB;
        j.t0 = t0; j.drain = 0;
        if (m->pool && pool_size(m->pool) > 1) pool_run(m->pool, gdn_npu_worker, &j, b);
        else gdn_npu_worker(&j, 0, 1, b);
        if (pf_on()) { double t1 = pf_now(); pf_stage[PFS_GDN_PRE] += t1 - *pg0; *pg0 = t1; }
        if (npu_gdn_run(L->ngl, b)) {
            fprintf(stderr, "npu gdn: DSP lost, continuing on the CPU\n");
            npu_gdn_undo(L->ngl);
            gdn_sync_all(m);
            gdn_npu_lost = 1;
            return -1;
        }
        if (pf_on()) { double t1 = pf_now(); pf_stage[PFS_GDN_REC] += t1 - *pg0; *pg0 = t1; }
        j.drain = 1;
        if (m->pool && pool_size(m->pool) > 1) pool_run(m->pool, gdn_npu_worker, &j, b);
        else gdn_npu_worker(&j, 0, 1, b);
        if (pf_on()) { double t1 = pf_now(); pf_stage[PFS_GDN_PRE] += t1 - *pg0; *pg0 = t1; }
    }
    return 0;
}

/* Fused single-dispatch GDN (conv1d+SiLU + Q/K L2-norm + beta/gate +
 * recurrence) for small-T batches (MTP verify): eliminates the barrier
 * between gconv_worker and gdnb_worker, the serial L2-norm loop, and the
 * per-layer malloc/free. Bit-identical to the two-dispatch path. */
typedef struct {
    qwen4_model *m; q4_layer *L;
    const float *cw, *ssm_a, *dt;
    int qkv_n, qk_dim, v_dim, row, T;
    const float *qz, *ba;
    float *co, *out;
    float *ckpt_ssm, *ckpt_conv;
    int ck_rows; size_t ck_stride;
    _Atomic int next_task;
    _Atomic int qk_done[16];
} gdn_fused_job;

static inline void gconv_ch4_span(q4_layer *L, const float *cw, int qkv_n, int T,
                                  const float *qz, size_t qz_stride, float *co,
                                  float *ckpt_conv, int ck_rows, size_t ck_stride,
                                  int ch0, int ch1) {
    float *cs = L->conv_state;
    for (int ch = ch0; ch < ch1; ch += 4) {
        float32x4x4_t W = vld4q_f32(cw + (size_t)ch * 4);
        float32x4_t h0 = vld1q_f32(cs + ch), h1 = vld1q_f32(cs + qkv_n + ch),
                    h2 = vld1q_f32(cs + 2 * (size_t)qkv_n + ch);
        for (int t = 0; t < T; t++) {
            float32x4_t xv = vld1q_f32(qz + (size_t)t * qz_stride + ch);
            float32x4_t sum = vfmaq_f32(vdupq_n_f32(0.0f), W.val[0], h0);
            sum = vfmaq_f32(sum, W.val[1], h1);
            sum = vfmaq_f32(sum, W.val[2], h2);
            sum = vfmaq_f32(sum, W.val[3], xv);
            float *dst = co + (size_t)t * qkv_n + ch;
            if (vsig_on()) {
                vst1q_f32(dst, vmulq_f32(sum, vsigmoid4(sum)));
            } else {
                float sv[4]; vst1q_f32(sv, sum);
                dst[0] = silu_f(sv[0]); dst[1] = silu_f(sv[1]);
                dst[2] = silu_f(sv[2]); dst[3] = silu_f(sv[3]);
            }
            h0 = h1; h1 = h2; h2 = xv;
            if (t < ck_rows && ckpt_conv) {
                float *ck = ckpt_conv + (size_t)t * ck_stride;
                vst1q_f32(ck + ch, h0); vst1q_f32(ck + qkv_n + ch, h1);
                vst1q_f32(ck + 2 * (size_t)qkv_n + ch, h2);
            }
        }
        vst1q_f32(cs + ch, h0); vst1q_f32(cs + qkv_n + ch, h1);
        vst1q_f32(cs + 2 * (size_t)qkv_n + ch, h2);
    }
}

static void gdn_fused_worker(void *arg, int tid, int nt, int n) {
    (void)tid; (void)nt; (void)n;
    gdn_fused_job *j = (gdn_fused_job *)arg;
    q4_cfg *c = &j->m->c;
    const int d = c->ssm_state_dim;
    const size_t dd = (size_t)d * d;
    for (;;) {
        int task = atomic_fetch_add_explicit(&j->next_task, 1, memory_order_relaxed);
        if (task >= 48) break;
        if (task < 16) {
            /* Q[hk] and K[hk] conv1d+SiLU + L2-norm */
            int hk = task;
            int q0 = hk * d, k0 = j->qk_dim + hk * d;
            gconv_ch4_span(j->L, j->cw, j->qkv_n, j->T, j->qz, (size_t)j->row,
                           j->co, j->ckpt_conv, j->ck_rows, j->ck_stride, q0, q0 + d);
            gconv_ch4_span(j->L, j->cw, j->qkv_n, j->T, j->qz, (size_t)j->row,
                           j->co, j->ckpt_conv, j->ck_rows, j->ck_stride, k0, k0 + d);
            for (int t = 0; t < j->T; t++) {
                float *qh = j->co + (size_t)t * j->qkv_n + q0;
                float ss = c->rms_eps;
                for (int i = 0; i < d; i++) ss += qh[i] * qh[i];
                float inv = 1.0f / sqrtf(ss);
                for (int i = 0; i < d; i++) qh[i] *= inv;
                float *kh = j->co + (size_t)t * j->qkv_n + k0;
                ss = c->rms_eps;
                for (int i = 0; i < d; i++) ss += kh[i] * kh[i];
                inv = 1.0f / sqrtf(ss);
                for (int i = 0; i < d; i++) kh[i] *= inv;
            }
            atomic_store_explicit(&j->qk_done[hk], 1, memory_order_release);
        } else {
            int h = task - 16;
            int v0 = 2 * j->qk_dim + h * d;
            gconv_ch4_span(j->L, j->cw, j->qkv_n, j->T, j->qz, (size_t)j->row,
                           j->co, j->ckpt_conv, j->ck_rows, j->ck_stride, v0, v0 + d);
            float b_loc[8], g_loc[8];
            for (int t = 0; t < j->T; t++) {
                const float *bat = j->ba + (size_t)t * 2 * c->ssm_dt_rank;
                b_loc[t] = sigmoid_f(bat[h]);
                g_loc[t] = j->ssm_a[h] * softplus_f(bat[c->ssm_dt_rank + h] + j->dt[h]);
            }
            int hk = h % 16;
            while (!atomic_load_explicit(&j->qk_done[hk], memory_order_acquire))
                __asm__ volatile("yield" ::: "memory");
            if (j->T == 2 && gdn_neon_on()) {
                const float *co0 = j->co, *co1 = j->co + j->qkv_n;
                gdn_head_t2(j->m, j->L, h,
                            co0, co0 + j->qk_dim, co0 + 2 * j->qk_dim, j->qz + j->qkv_n,
                            b_loc[0], g_loc[0], j->out,
                            co1, co1 + j->qk_dim, co1 + 2 * j->qk_dim, j->qz + j->row + j->qkv_n,
                            b_loc[1], g_loc[1], j->out + j->v_dim,
                            (j->ckpt_ssm && j->ck_rows >= 1) ? j->ckpt_ssm + (size_t)h * dd : NULL);
            } else {
                for (int t = 0; t < j->T; t++) {
                    const float *co = j->co + (size_t)t * j->qkv_n;
                    gdn_head(j->m, j->L, h, co, co + j->qk_dim, co + 2 * j->qk_dim,
                             j->qz + (size_t)t * j->row + j->qkv_n,
                             b_loc[t], g_loc[t], j->out + (size_t)t * j->v_dim);
                    if (j->ckpt_ssm && t < j->ck_rows)
                        memcpy(j->ckpt_ssm + (size_t)t * j->ck_stride + (size_t)h * dd,
                               j->L->ssm_state + (size_t)h * dd, dd * sizeof(float));
                }
            }
        }
    }
}

static void gdn_layer_batch(qwen4_model *m, q4_layer *L, int T,
                            const float *x, float *out,
                            float *ckpt, size_t ckpt_off) {
    q4_cfg *c = &m->c;
    q4_batch *B = &m->B;
    int qk_dim = c->ssm_n_group * c->ssm_state_dim;
    int v_dim = c->ssm_dt_rank * c->ssm_state_dim;
    int qkv_n = 2 * qk_dim + v_dim;
    int row = qkv_n + v_dim;
    double pg0 = pf_on() ? pf_now() : 0;
    {
        uint32_t ty[2] = { L->qkvz->type, L->ssm_beta_alpha->type };
        const void *wp[2] = { L->qkvz->data, L->ssm_beta_alpha->data };
        uint64_t no[2] = { (uint64_t)row, (uint64_t)2 * c->ssm_dt_rank };
        float *cs[2] = { B->qkvz, B->ba };
        matmul_n(m, 2, ty, wp, no, cs, c->n_embd, x, T);
    }
    if (pf_on()) { double t1 = pf_now(); pf_stage[PFS_GDN_IN] += t1 - pg0; pg0 = t1; }
    if (!ckpt && T >= gdn_npu_mint() && gdn_npu_on() && row == 12288 && gdn_npu_setup(m) &&
        gdn_npu_batch(m, L, T, B->ssm_final, (size_t)v_dim, &pg0) == 0) {
        matmul(m, L->ssm_out->type, L->ssm_out->data, (uint64_t)v_dim, c->n_embd,
               B->ssm_final, NULL, T, out);
        if (pf_on()) pf_stage[PFS_GDN_OUT] += pf_now() - pg0;
        return;
    }
    gdn_sync(L);
    const float *cw = (const float *)L->ssm_conv1d->data;
    int hist = c->ssm_conv_kernel - 1;
    const float *ssm_a = (const float *)L->ssm_a->data;
    const float *dt = (const float *)L->ssm_dt->data;
    if (T <= 8 && c->ssm_conv_kernel == 4 && hist == 3 && gconv_v_on() &&
        c->ssm_n_group == 16 && c->ssm_dt_rank == 32 && c->ssm_state_dim == 128) {
        size_t ssm_elems = (size_t)c->ssm_dt_rank * c->ssm_state_dim * c->ssm_state_dim;
        gdn_fused_job fj = {
            m, L, cw, ssm_a, dt, qkv_n, qk_dim, v_dim, row, T,
            B->qkvz, B->ba, B->conv_out, B->ssm_final,
            ckpt ? ckpt + ckpt_off : NULL,
            ckpt ? ckpt + ckpt_off + ssm_elems : NULL,
            m->spec_ck_rows, m->spec_ck_stride, 0, { 0 }
        };
        if (m->pool && pool_size(m->pool) > 1) pool_run(m->pool, gdn_fused_worker, &fj, 48);
        else gdn_fused_worker(&fj, 0, 1, 48);
        if (pf_on()) { double t1 = pf_now(); pf_stage[PFS_GDN_REC] += t1 - pg0; pg0 = t1; }
        matmul(m, L->ssm_out->type, L->ssm_out->data, (uint64_t)v_dim, c->n_embd,
               B->ssm_final, NULL, T, out);
        if (pf_on()) pf_stage[PFS_GDN_OUT] += pf_now() - pg0;
        return;
    }
    static float *gb_buf; static size_t gb_cap;
    size_t gb_need = 2 * (size_t)T * c->ssm_dt_rank;
    if (gb_need > gb_cap) {
        float *p = (float *)realloc(gb_buf, gb_need * sizeof(float));
        if (!p) abort();
        gb_buf = p; gb_cap = gb_need;
    }
    float *gb_beta = gb_buf;
    float *gb_gate = gb_beta + (size_t)T * c->ssm_dt_rank;
    {
        size_t ssm_elems = (size_t) c->ssm_dt_rank * c->ssm_state_dim * c->ssm_state_dim;
        gconv_job cj = { L, cw, c->ssm_conv_kernel, hist, qkv_n, T, B->qkvz, (size_t)row,
                         B->conv_out, ckpt ? ckpt + ckpt_off + ssm_elems : NULL,
                         m->spec_ck_rows, m->spec_ck_stride };
        if (m->pool && pool_size(m->pool) > 1 && hist <= 8)
            pool_run(m->pool, gconv_worker, &cj, qkv_n);
        else
            gconv_worker(&cj, 0, 1, qkv_n);
    }
    for (int t = 0; t < T; t++) {
        float *qz = B->qkvz + (size_t)t * row;
        float *co = B->conv_out + (size_t)t * qkv_n;

        float *q = co;
        float *k = co + qk_dim;   /* v = co + 2 * qk_dim: read by gdnb_worker */
        float *z = qz + qkv_n;
        int nk = c->ssm_n_group;
        for (int h = 0; h < nk; h++) {
            float *qh = q + (size_t)h * c->ssm_state_dim;
            float ss = c->rms_eps;
            for (int i = 0; i < c->ssm_state_dim; i++) ss += qh[i] * qh[i];
            float inv = 1.0f / sqrtf(ss);
            for (int i = 0; i < c->ssm_state_dim; i++) qh[i] *= inv;
        }
        for (int h = 0; h < nk; h++) {
            float *kh = k + (size_t)h * c->ssm_state_dim;
            float ss = c->rms_eps;
            for (int i = 0; i < c->ssm_state_dim; i++) ss += kh[i] * kh[i];
            float inv = 1.0f / sqrtf(ss);
            for (int i = 0; i < c->ssm_state_dim; i++) kh[i] *= inv;
        }
        (void) z;
        const float *bat = B->ba + (size_t)t * 2 * c->ssm_dt_rank;
        for (int h = 0; h < c->ssm_dt_rank; h++) {
            gb_beta[(size_t)t * c->ssm_dt_rank + h] = sigmoid_f(bat[h]);
            gb_gate[(size_t)t * c->ssm_dt_rank + h] =
                ssm_a[h] * softplus_f(bat[c->ssm_dt_rank + h] + dt[h]);
        }
    }
    if (pf_on()) { double t1 = pf_now(); pf_stage[PFS_GDN_PRE] += t1 - pg0; pg0 = t1; }
    {
        gdnb_job gj = { m, L, T, B->conv_out, (size_t)qkv_n, B->qkvz, (size_t)row,
                        (size_t)qk_dim, (size_t)qkv_n, gb_beta, gb_gate,
                        B->ssm_final, (size_t)v_dim, ckpt ? ckpt + ckpt_off : NULL,
                        m->spec_ck_rows, m->spec_ck_stride, 0 };
        if (m->pool && pool_size(m->pool) > 1) pool_run(m->pool, gdnb_worker, &gj, c->ssm_dt_rank);
        else gdnb_worker(&gj, 0, 1, c->ssm_dt_rank);
    }
    if (pf_on()) { double t1 = pf_now(); pf_stage[PFS_GDN_REC] += t1 - pg0; pg0 = t1; }
    matmul(m, L->ssm_out->type, L->ssm_out->data, (uint64_t)v_dim, c->n_embd,
           B->ssm_final, NULL, T, out);
    if (pf_on()) pf_stage[PFS_GDN_OUT] += pf_now() - pg0;
}

static int moe_cold_group(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("FOLD8_MOE_COLD_GROUP"); v = e ? atoi(e) : 2; if (v < 0) v = 0; }
    return v;
}

static int moe_overlap_on(void) {
    static int v = -1;
    if (v < 0) v = q4_env_flag("FOLD8_MOE_OVERLAP", 1);
    return v;
}

/* gate+up, hidden requant, down for the experts ex[0..n) of a batched MoE
 * layer (each expert writes only its own slot rows, so splitting the set
 * into calls does not change any result) */
/* SME expert packing: phase 0 packs each eligible expert's token rows of
 * the layer input (gate/up), phase 1 its hidden rows (down). Buffers grow
 * and persist; pointer tables live in static arrays (one layer at a time). */
typedef struct { moe_job *mj; const moe_ex *ex; int phase; } sme_pack_job;
static void sme_pack_worker(void *arg, int tid, int nt, int n) {
    sme_pack_job *pj = (sme_pack_job *)arg;
    moe_job *j = pj->mj;
    for (int k = tid; k < n; k += nt) {
        const moe_ex *e = &pj->ex[k];
        if (pj->phase == 0 && j->sap[k])
            sme_pack_a(j->x, j->tok + e->pos, e->g, (int)j->n_embd, j->sap[k], j->ssa[k]);
        if (pj->phase == 1 && j->sdp[k])
            sme_pack_a(j->hid + (size_t)e->pos * j->n_ff, NULL, e->g, (int)j->n_ff, j->sdp[k], j->sds[k]);
    }
}
static void sme_moe_pack(qwen4_model *m, moe_job *mj, const moe_ex *ex, int n, int phase) {
    static uint16_t *sap[512], *sdp[512]; static float *ssa[512], *sds[512];
    static uint16_t *abuf, *dbuf; static float *fbuf; static size_t acap, dcap, fcap;
    if (phase == 0) {
        size_t na = 0, nd = 0, nf = 0;
        for (int k = 0; k < n && k < 512; k++)
            if (ex[k].g >= mj->sme_min) {
                na += sme_ap_elems(ex[k].g, (int)mj->n_embd);
                nd += sme_ap_elems(ex[k].g, (int)mj->n_ff);
                nf += 2 * (size_t)ex[k].g;
            }
        if (na == 0) {
            mj->sap = NULL; mj->sdp = NULL; mj->ssa = NULL; mj->sds = NULL;
            return;
        }
        if (na > acap) { free(abuf); abuf = (uint16_t *)malloc(na * 2); acap = abuf ? na : 0; }
        if (nd > dcap) { free(dbuf); dbuf = (uint16_t *)malloc(nd * 2); dcap = dbuf ? nd : 0; }
        if (nf > fcap) { free(fbuf); fbuf = (float *)malloc(nf * 4); fcap = fbuf ? nf : 0; }
        int ok = acap >= na && dcap >= nd && fcap >= nf;
        if (!ok) {
            mj->sap = NULL; mj->sdp = NULL; mj->ssa = NULL; mj->sds = NULL;
            return;
        }
        size_t oa = 0, od = 0, of = 0;
        for (int k = 0; k < n && k < 512; k++) {
            sap[k] = sdp[k] = NULL; ssa[k] = sds[k] = NULL;
            if (ex[k].g < mj->sme_min) continue;
            sap[k] = abuf + oa; oa += sme_ap_elems(ex[k].g, (int)mj->n_embd);
            sdp[k] = dbuf + od; od += sme_ap_elems(ex[k].g, (int)mj->n_ff);
            ssa[k] = fbuf + of; sds[k] = fbuf + of + ex[k].g; of += 2 * (size_t)ex[k].g;
        }
        mj->sap = sap; mj->sdp = sdp; mj->ssa = ssa; mj->sds = sds;
    } else if (!mj->sdp) {
        return;
    }
    sme_pack_job pj = { mj, ex, phase };
    if (m->pool) pool_run(m->pool, sme_pack_worker, &pj, n < 512 ? n : 512);
    else sme_pack_worker(&pj, 0, 1, n < 512 ? n : 512);
}

/* Fused single-dispatch MoE worker for HL path (no SME): runs gate+up+SiLU,
 * quantizes each finished expert's hidden vector in-worker while L1-warm,
 * and seamlessly flows into down chunks without an intermediate pool barrier.
 * Bit-identical to the two-dispatch path. */
typedef struct {
    moe_job *mj;
    int nex, gu_chunk, gu_upe, dn_chunk, dn_upe;
    _Atomic int gu_next;
    _Atomic int dn_next;
    _Atomic int ready_w;
    _Atomic int gu_rem[512];
    _Atomic int ready_q[512];
} moe_fused_job;

static void moe_hl_fused_worker(void *arg, int tid, int nt, int n) {
    (void)tid; (void)nt; (void)n;
    moe_fused_job *fj = (moe_fused_job *)arg;
    moe_job *j = fj->mj;
    const int gu_tot = fj->nex * fj->gu_upe;
    const int dn_tot = fj->nex * fj->dn_upe;
    const uint64_t nbh = j->n_ff / 32;
    /* Phase 1: steal gate+up chunks; last chunk of an expert quantizes hid and publishes */
    for (;;) {
        int u = atomic_fetch_add_explicit(&fj->gu_next, 1, memory_order_relaxed);
        if (u >= gu_tot) break;
        int k = u / fj->gu_upe;
        const moe_ex *e = &j->ex[k];
        uint64_t r0 = (uint64_t)(u % fj->gu_upe) * fj->gu_chunk, r1 = r0 + fj->gu_chunk;
        if (r1 > j->n_ff) r1 = j->n_ff;
        const int *tk = j->tok + e->pos;
        float *G = j->gate + (size_t)e->pos * j->n_ff;
        float *U = j->up + (size_t)e->pos * j->n_ff;
        if (j->hl == 2) {
            i8_rows(j->gt, e->gw, j->grb, r0, r1, j->n_embd, j->xhl, j->xi8p, j->xdy, j->xbs, tk, e->g, G, j->n_ff);
            i8_rows(j->ut, e->uw, j->urb, r0, r1, j->n_embd, j->xhl, j->xi8p, j->xdy, j->xbs, tk, e->g, U, j->n_ff);
        } else {
            hl_rows_t(j->gt, e->gw, j->grb, r0, r1, j->n_embd, j->xhl, j->xdy, j->xbs, tk, e->g, G, j->n_ff);
            hl_rows_t(j->ut, e->uw, j->urb, r0, r1, j->n_embd, j->xhl, j->xdy, j->xbs, tk, e->g, U, j->n_ff);
        }
        float *H = j->hid + (size_t)e->pos * j->n_ff;
        for (int t = 0; t < e->g; t++) {
            size_t base = (size_t)t * j->n_ff;
            swiglu_vec(H + base + r0, G + base + r0, U + base + r0, (int)(r1 - r0));
        }
        if (atomic_fetch_sub_explicit(&fj->gu_rem[k], 1, memory_order_acq_rel) == 1) {
            if (j->hl == 2) {
                if (e->g == 2) {
                    q4_quant_2tok_i8(j->hid + (size_t)e->pos * j->n_ff,
                                     j->hid + (size_t)(e->pos + 1) * j->n_ff,
                                     j->hhl + (size_t)e->pos * j->n_ff,
                                     j->hdy + (size_t)e->pos * nbh,
                                     j->hbs + (size_t)e->pos * nbh,
                                     nbh, j->n_ff);
                } else {
                    for (int i = e->pos; i < e->pos + e->g; i++)
                        q4_quant_row_q8k(j->hid + (size_t)i * j->n_ff,
                                         j->hhl + (size_t)i * j->n_ff,
                                         j->hdy + (size_t)i * nbh, j->hbs + (size_t)i * nbh,
                                         j->n_ff);
                }
            } else {
                for (int i = e->pos; i < e->pos + e->g; i++)
                    q4_quant_row_q8k_hl(j->hid + (size_t)i * j->n_ff,
                                        j->hhl + (size_t)i * 2 * j->n_ff,
                                        j->hdy + (size_t)i * nbh, j->hbs + (size_t)i * nbh,
                                        j->n_ff);
            }
            int slot = atomic_fetch_add_explicit(&fj->ready_w, 1, memory_order_relaxed);
            atomic_store_explicit(&fj->ready_q[slot], k, memory_order_release);
        }
    }
    /* Phase 2: steal down chunks from published experts (wait-free progress) */
    for (;;) {
        int du = atomic_fetch_add_explicit(&fj->dn_next, 1, memory_order_relaxed);
        if (du >= dn_tot) break;
        int slot = du / fj->dn_upe;
        int k;
        while ((k = atomic_load_explicit(&fj->ready_q[slot], memory_order_acquire)) < 0)
            __asm__ volatile("yield" ::: "memory");
        const moe_ex *e = &j->ex[k];
        uint64_t r0 = (uint64_t)(du % fj->dn_upe) * fj->dn_chunk, r1 = r0 + fj->dn_chunk;
        if (r1 > j->n_embd) r1 = j->n_embd;
        float *D = j->down + (size_t)e->pos * j->n_embd;
        if (j->hl == 2) {
            i8_rows(j->dt, e->dw, j->drb, r0, r1, j->n_ff,
                    j->hhl + (size_t)e->pos * j->n_ff, NULL,
                    j->hdy + (size_t)e->pos * nbh, j->hbs + (size_t)e->pos * nbh,
                    NULL, e->g, D, j->n_embd);
        } else {
            hl_rows_t(j->dt, e->dw, j->drb, r0, r1, j->n_ff,
                      j->hhl + (size_t)e->pos * 2 * j->n_ff, j->hdy + (size_t)e->pos * nbh,
                      j->hbs + (size_t)e->pos * nbh, NULL, e->g, D, j->n_embd);
        }
    }
}

static void moe_batch_compute(qwen4_model *m, moe_job *mj, const moe_ex *ex, int n, int pos);
static int moe_npu_compute(qwen4_model *m, moe_job *mj, const moe_ex *ex, int n, int pos) {
    npu_moe_ex ne[512];
    if (n > 512) return 0;
    for (int k = 0; k < n; k++) ne[k] = (npu_moe_ex){ ex[k].gw, ex[k].uw, ex[k].dw, ex[k].pos, ex[k].g };
    if (!npu_moe_run(m->pool, mj->gt, mj->ut, mj->dt, mj->x, mj->npu_T, &mj->npu_x, ne, n, mj->tok, mj->down)) return 0;
    if (!npu_check_on()) return 1;
    const size_t E = mj->n_embd;
    float *a = (float *)malloc((size_t)pos * E * 4);
    if (!a) return 1;
    memcpy(a, mj->down, (size_t)pos * E * 4);
    const int T = mj->npu_T; mj->npu_T = 0; moe_batch_compute(m, mj, ex, n, pos); mj->npu_T = T;
    for (int k = 0; k < n; k++)
        for (int s = ex[k].pos; s < ex[k].pos + ex[k].g; s++) npu_check_row(0, a + (size_t)s * E, mj->down + (size_t)s * E, (int)E);
    memcpy(mj->down, a, (size_t)pos * E * 4); free(a);
    return 1;
}

static void moe_batch_compute(qwen4_model *m, moe_job *mj, const moe_ex *ex, int n, int pos) {
    if (n <= 0) return;
    if (mj->npu_T) {
        double t0 = pf_on() ? pf_now() : 0;
        const int ok = moe_npu_compute(m, mj, ex, n, pos);
        if (pf_on()) pf_stage[PFS_MOE_GU] += pf_now() - t0;
        if (ok) return;
    }
    (void) pos;
    mj->ex = ex; mj->nex = n;
    if (mj->hl && !mj->sme_min && n <= 512 && m->pool && pool_size(m->pool) > 1) {
        int gu_chunk = 32, gu_upe = (int)((mj->n_ff + gu_chunk - 1) / gu_chunk);
        int dn_chunk = 64, dn_upe = (int)((mj->n_embd + dn_chunk - 1) / dn_chunk);
        moe_fused_job fj;
        fj.mj = mj; fj.nex = n;
        fj.gu_chunk = gu_chunk; fj.gu_upe = gu_upe;
        fj.dn_chunk = dn_chunk; fj.dn_upe = dn_upe;
        atomic_init(&fj.gu_next, 0);
        atomic_init(&fj.dn_next, 0);
        atomic_init(&fj.ready_w, 0);
        for (int k = 0; k < n; k++) {
            atomic_init(&fj.gu_rem[k], gu_upe);
            atomic_init(&fj.ready_q[k], -1);
        }
        double pfg0 = pf_on() ? pf_now() : 0;
        pool_run(m->pool, moe_hl_fused_worker, &fj, n * (gu_upe + dn_upe));
        if (pf_on()) pf_stage[PFS_MOE_GU] += pf_now() - pfg0;
        return;
    }
    double tpk = pf_on() ? pf_now() : 0;
    if (mj->sme_min) sme_moe_pack(m, mj, ex, n, 0);
    if (pf_on()) pfo_pack += pf_now() - tpk;
    mj->chunk = 32;
    mj->upe = (int)((mj->n_ff + mj->chunk - 1) / mj->chunk);
    atomic_store(&mj->next, 0);
    double pfg0 = pf_on() ? pf_now() : 0;
    if (m->pool) pool_run(m->pool, moe_gu_worker, mj, n * mj->upe);
    else moe_gu_worker(mj, 0, 1, n * mj->upe);
    if (pf_on()) pf_stage[PFS_MOE_GU] += pf_now() - pfg0;
    tpk = pf_on() ? pf_now() : 0;
    if (mj->sme_min) sme_moe_pack(m, mj, ex, n, 1);
    if (pf_on()) { double t = pf_now(); pfo_pack += t - tpk; tpk = t; }
    if (mj->hl) {
        uint64_t nbh = mj->n_ff / 32;
        for (int k = 0; k < n; k++)
            if (!(mj->sme_min && mj->sdp && mj->sdp[k])) {
                if (mj->hl == 2 && ex[k].g == 2) {
                    q4_quant_2tok_i8(mj->hid + (size_t)ex[k].pos * mj->n_ff,
                                     mj->hid + (size_t)(ex[k].pos + 1) * mj->n_ff,
                                     mj->hhl + (size_t)ex[k].pos * mj->n_ff,
                                     mj->hdy + (size_t)ex[k].pos * nbh,
                                     mj->hbs + (size_t)ex[k].pos * nbh, nbh, mj->n_ff);
                } else if (mj->hl == 2) {
                    for (int i = ex[k].pos; i < ex[k].pos + ex[k].g; i++)
                        q4_quant_row_q8k(mj->hid + (size_t)i * mj->n_ff,
                                         mj->hhl + (size_t)i * mj->n_ff,
                                         mj->hdy + (size_t)i * nbh, mj->hbs + (size_t)i * nbh,
                                         mj->n_ff);
                } else {
                    for (int i = ex[k].pos; i < ex[k].pos + ex[k].g; i++)
                        q4_quant_row_q8k_hl(mj->hid + (size_t)i * mj->n_ff,
                                            mj->hhl + (size_t)i * 2 * mj->n_ff,
                                            mj->hdy + (size_t)i * nbh, mj->hbs + (size_t)i * nbh,
                                            mj->n_ff);
                }
            }
    }
    if (pf_on()) pfo_hq += pf_now() - tpk;
    mj->chunk = 64;
    mj->upe = (int)((mj->n_embd + mj->chunk - 1) / mj->chunk);
    atomic_store(&mj->next, 0);
    double pfd0 = pf_on() ? pf_now() : 0;
    if (m->pool) pool_run(m->pool, moe_down_worker, mj, n * mj->upe);
    else moe_down_worker(mj, 0, 1, n * mj->upe);
    if (pf_on()) pf_stage[PFS_MOE_DOWN] += pf_now() - pfd0;
}

/* ---- cross-layer expert prefetch (FOLD8_XPF=1) ----------------------
 * Pre-gating: once layer il's own expert reads are done, layer il+1's
 * router is applied to layer il's MoE input x, and each token's top
 * FOLD8_XPF_K experts (union over the batch) that are not cached are read
 * by the pfq threads straight into reserved (in_flight, pinned) cache
 * slots, overlapping the rest of layer il and layer il+1's attention.
 * Every pending read is committed at the start of the next batched MoE,
 * before any lookup (lookup would otherwise see in-flight slots). */
typedef struct { int il, e; int tk[3]; } xpf_ent;
static xpf_ent xpf_pend[512];
static int xpf_n;

static void xpf_commit_all(qwen4_model *m) {
    if (!xpf_n) return;
    double t0 = pf_on() ? pf_now() : 0;
    for (int i = 0; i < xpf_n; i++) {
        xpf_ent *p = &xpf_pend[i];
        int bad = 0;
        for (int k = 0; k < 3; k++) if (pfq_wait(m->xpf, p->tk[k]) != 0) bad = 1;
        if (bad) expert_cache_abort(m->ecache, p->il, p->e);
        else { expert_cache_commit(m->ecache, p->il, p->e); xpf_committed++; }
    }
    xpf_n = 0;
    if (pf_on()) xpf_wait_s += pf_now() - t0;
}

static void xpf_issue(qwen4_model *m, int il, const float *x, int T) {
    q4_cfg *c = &m->c;
    if (!m->xpf || !m->ecache || il < 0 || il >= c->n_layer) return;
    q4_layer *L = &m->L[il];
    if (!L->ffn_gate_inp || !L->gate_exps || !moe_batch_ok(m, L)) return;
    /* experts predicted per token. Short batches are I/O-bound (compute per
     * layer < the read time of a K=16 over-prediction), so they prefetch only
     * the most confident ranks: K=6 up to T=64, linear to 16 at T=128
     * (pp32 19 -> 30, pp64 30 -> 45 tok/s). FOLD8_XPF_K forces a fixed K. */
    static int Kenv = -1;
    if (Kenv < 0) { const char *e = getenv("FOLD8_XPF_K"); Kenv = e && *e ? atoi(e) : 0; }
    static int Kv = -1;   /* MTP verify (T <= 3) prefetch depth, FOLD8_XPF_VK */
    if (Kv < 0) { const char *e = getenv("FOLD8_XPF_VK"); Kv = e && *e ? atoi(e) : 6; }
    int K = T <= 1 ? xpf_dec_k() : T <= 3 ? Kv : Kenv > 0 ? Kenv : T <= 64 ? 6 : T >= 128 ? 16 : 6 + (T - 64) * 10 / 64;
    if (K <= 0) return;
    if (K > 32) K = 32;
    static int MINC = -1;   /* skip experts voted by fewer tokens (scaled to T=512) */
    if (MINC < 0) { const char *e = getenv("FOLD8_XPF_MINCNT"); MINC = e && *e ? atoi(e) : 8; }
    int minc = (int)((int64_t)MINC * T / 512); if (minc < 1) minc = 1;
    int ne = c->n_expert;
    float *lg = (float *)malloc((size_t)T * ne * sizeof(float));
    if (!lg) return;
    double q0 = pf_now();
    if (!matmul_sme_x(m, L->ffn_gate_inp->type, L->ffn_gate_inp->data, c->n_embd, (uint64_t)ne,
                      x, NULL, T, lg, 1))
        matmul(m, L->ffn_gate_inp->type, L->ffn_gate_inp->data, c->n_embd, (uint64_t)ne, x, NULL, T, lg);
    double q1 = pf_now(); pfo_i_mm += q1 - q0;
    int cnt[512] = {0};
    for (int t = 0; t < T; t++) {
        const float *r = lg + (size_t)t * ne;
        int top[32]; int nt = 0;
        for (int e = 0; e < ne; e++) {      /* insertion top-K */
            if (nt < K) { int j = nt++; while (j > 0 && r[top[j - 1]] < r[e]) { top[j] = top[j - 1]; j--; } top[j] = e; }
            else if (r[e] > r[top[K - 1]]) { int j = K - 1; while (j > 0 && r[top[j - 1]] < r[e]) { top[j] = top[j - 1]; j--; } top[j] = e; }
        }
        for (int k = 0; k < nt; k++) cnt[top[k]]++;
    }
    free(lg);
    double q2 = pf_now(); pfo_i_topk += q2 - q1;
    size_t gs = q4_row_bytes(L->gate_exps->type, c->n_embd) * (size_t)c->n_ff_exp;
    size_t us = q4_row_bytes(L->up_exps->type, c->n_embd) * (size_t)c->n_ff_exp;
    size_t ds = q4_row_bytes(L->down_exps->type, c->n_ff_exp) * (size_t)c->n_embd;
    /* most-requested first */
    for (;;) {
        int best = -1;
        for (int e = 0; e < ne; e++) if (cnt[e] > 0 && (best < 0 || cnt[e] > cnt[best])) best = e;
        if (best < 0 || xpf_n >= 512 || cnt[best] < minc) break;
        int e = best; cnt[e] = 0;
        if (expert_cache_contains(m->ecache, il, e)) continue;
        const uint8_t *src[3] = { (const uint8_t *)L->gate_exps->data + (size_t)e * gs,
                                  (const uint8_t *)L->up_exps->data + (size_t)e * us,
                                  (const uint8_t *)L->down_exps->data + (size_t)e * ds };
        size_t lens[3] = { gs, us, ds };
        uint64_t offs[3];
        int ok = 1;
        for (int k = 0; k < 3; k++) if (q4_slice_off(m, src[k], lens[k], &offs[k]) != 0) ok = 0;
        if (!ok) continue;
        expert_slot sl[3];
        if (expert_cache_reserve_nr(m->ecache, il, e, offs, lens, 3, sl) != 0) break;  /* cache full of pins */
        xpf_ent *p = &xpf_pend[xpf_n];
        p->il = il; p->e = e;
        int k = 0;
        for (; k < 3; k++) {
            p->tk[k] = pfq_submit(m->xpf, offs[k], lens[k], sl[k].base);
            if (p->tk[k] < 0) break;
        }
        if (k < 3) {
            for (int q = 0; q < k; q++) pfq_wait(m->xpf, p->tk[q]);
            expert_cache_abort(m->ecache, il, e);
            break;
        }
        xpf_n++; xpf_issued++;
        if (il < 128) xpf_mark[il][e] = 1;
    }
    pfo_i_res += pf_now() - q2;
}

/* unused prefetches of layer l (still marked after its routing) become the
 * first eviction candidates, so speculation does not push out the hot set
 * decode relies on (FOLD8_XPF_DEMOTE) */
static void xpf_demote_layer(qwen4_model *m, int l) {
    static int on = -1;
    if (on < 0) on = q4_env_flag("FOLD8_XPF_DEMOTE", 1);
    if (l < 0 || l >= 128) return;
    for (int k = 0; k < 512; k++) {
        if (!xpf_mark[l][k]) continue;
        if (on && m->ecache) expert_cache_demote(m->ecache, l, k);
        xpf_mark[l][k] = 0;
    }
}
static inline int c_nl_last(const qwen4_model *m) { return m->c.n_layer - 1 < 127 ? m->c.n_layer - 1 : 127; }
/* Shared expert of a batch into its own scratch (so it can run while
 * routed cold reads are in flight; 2026-12-22, FOLD8_SH_EARLY=1 default).
 * Same matmuls and order as the tail of moe_ffn_batch -> bit-identical. */
static float *sh_early_buf; static size_t sh_early_cap;
static int sh_early_on(void) {
    static int v = -1;
    if (v < 0) v = q4_env_flag("FOLD8_SH_EARLY", 1);
    return v;
}
static int sh_fused_on(void) {
    static int v = -1;
    if (v < 0) v = q4_env_flag("FOLD8_SH_FUSED", 1);
    return v;
}
typedef struct {
    uint32_t gt, ut, dt;
    const uint8_t *wg, *wu, *wd;
    const uint8_t *dg, *du, *dd;
    size_t rbg, rbu, rbd, nsb_g, nsb_u, nsb_d;
    uint64_t n_embd, n_ff, nbx, nbh;
    const int8_t *xi_x; const float *dy_x, *bs_x;
    int8_t *xi_h; float *dy_h, *bs_h;
    float *sh_gate, *sh_up, *sh_hid, *sh_down;
    int gu_chunk, gu_upe, dn_chunk, dn_upe;
    _Atomic int gu_next, gu_rem, gu_done, dn_next;
} sh_t2_job;
static void sh_t2_fused_worker(void *arg, int tid, int nt, int n) {
    (void)tid; (void)nt; (void)n;
    sh_t2_job *j = (sh_t2_job *)arg;
    for (;;) {
        int u = atomic_fetch_add_explicit(&j->gu_next, 1, memory_order_relaxed);
        if (u >= j->gu_upe) break;
        uint64_t r0 = (uint64_t)u * j->gu_chunk;
        uint64_t r1 = r0 + j->gu_chunk < j->n_ff ? r0 + j->gu_chunk : j->n_ff;
        for (uint64_t r = r0; r < r1; r += 2) {
            float o[4];
            const uint8_t *g0 = j->wg + r * j->rbg, *g1 = r + 1 < r1 ? g0 + j->rbg : g0;
            const uint8_t *dg0 = j->dg ? j->dg + r * j->nsb_g * 16 : NULL;
            const uint8_t *dg1 = dg0 ? (r + 1 < r1 ? dg0 + j->nsb_g * 16 : dg0) : NULL;
            q4_dot_2row_kq8_i8x2(j->gt, g0, g1, dg0, dg1, j->xi_x, j->dy_x, j->bs_x, j->nbx, j->n_embd, o);
            j->sh_gate[r] = o[0]; j->sh_gate[j->n_ff + r] = o[2];
            if (r + 1 < r1) { j->sh_gate[r + 1] = o[1]; j->sh_gate[j->n_ff + r + 1] = o[3]; }
            const uint8_t *u0 = j->wu + r * j->rbu, *u1 = r + 1 < r1 ? u0 + j->rbu : u0;
            const uint8_t *du0 = j->du ? j->du + r * j->nsb_u * 16 : NULL;
            const uint8_t *du1 = du0 ? (r + 1 < r1 ? du0 + j->nsb_u * 16 : du0) : NULL;
            q4_dot_2row_kq8_i8x2(j->ut, u0, u1, du0, du1, j->xi_x, j->dy_x, j->bs_x, j->nbx, j->n_embd, o);
            j->sh_up[r] = o[0]; j->sh_up[j->n_ff + r] = o[2];
            if (r + 1 < r1) { j->sh_up[r + 1] = o[1]; j->sh_up[j->n_ff + r + 1] = o[3]; }
        }
        swiglu_vec(j->sh_hid + r0, j->sh_gate + r0, j->sh_up + r0, (int)(r1 - r0));
        swiglu_vec(j->sh_hid + j->n_ff + r0, j->sh_gate + j->n_ff + r0, j->sh_up + j->n_ff + r0, (int)(r1 - r0));
        if (atomic_fetch_sub_explicit(&j->gu_rem, 1, memory_order_acq_rel) == 1) {
            q4_quant_2tok_i8(j->sh_hid, j->sh_hid + j->n_ff, j->xi_h, j->dy_h, j->bs_h, j->nbh, j->n_ff);
            atomic_store_explicit(&j->gu_done, 1, memory_order_release);
        }
    }
    while (!atomic_load_explicit(&j->gu_done, memory_order_acquire))
        __asm__ volatile("yield" ::: "memory");
    for (;;) {
        int du = atomic_fetch_add_explicit(&j->dn_next, 1, memory_order_relaxed);
        if (du >= j->dn_upe) break;
        uint64_t r0 = (uint64_t)du * j->dn_chunk;
        uint64_t r1 = r0 + j->dn_chunk < j->n_embd ? r0 + j->dn_chunk : j->n_embd;
        for (uint64_t r = r0; r < r1; r += 2) {
            float o[4];
            const uint8_t *d0 = j->wd + r * j->rbd, *d1 = r + 1 < r1 ? d0 + j->rbd : d0;
            const uint8_t *dd0 = j->dd ? j->dd + r * j->nsb_d * 16 : NULL;
            const uint8_t *dd1 = dd0 ? (r + 1 < r1 ? dd0 + j->nsb_d * 16 : dd0) : NULL;
            q4_dot_2row_kq8_i8x2(j->dt, d0, d1, dd0, dd1, j->xi_h, j->dy_h, j->bs_h, j->nbh, j->n_ff, o);
            j->sh_down[r] = o[0]; j->sh_down[j->n_embd + r] = o[2];
            if (r + 1 < r1) { j->sh_down[r + 1] = o[1]; j->sh_down[j->n_embd + r + 1] = o[3]; }
        }
    }
}
static int sh_t2_fused_run(qwen4_model *m, q4_layer *L, int T, const float *x,
                           float *sh_gate, float *sh_up, float *sh_hid, float *sh_down) {
    q4_cfg *c = &m->c;
    if (T != 2 || !sh_fused_on() || pf_on() || m->i8_block ||
        !kq8_i8x2_on() || !kq8_sdot_on() || kq8_i16_mode() != 1 || m->kq8_en_mask != 7 ||
        !m->pool || pool_size(m->pool) <= 1 ||
        (c->n_embd % 256) != 0 || (c->n_ff_shexp % 256) != 0 ||
        (c->n_embd & 1) || (c->n_ff_shexp & 1))
        return 0;
    uint32_t gt = L->gate_shexp->type, ut = L->up_shexp->type, dt = L->down_shexp->type;
    if ((gt != Q4_T_Q4_K && gt != Q4_T_Q5_K) ||
        (ut != Q4_T_Q4_K && ut != Q4_T_Q5_K) ||
        (dt != Q4_T_Q4_K && dt != Q4_T_Q5_K))
        return 0;
    uint64_t ne = (uint64_t)c->n_embd, nf = (uint64_t)c->n_ff_shexp;
    uint64_t nbx = ne / 32, nbh = nf / 32;
    static int8_t *xi_buf; static size_t xi_cap;
    static float *f_buf; static size_t f_cap;
    size_t need_x = (size_t)2 * (ne + nf);
    size_t need_f = (size_t)4 * (nbx + nbh);
    if (need_x > xi_cap) {
        int8_t *p = (int8_t *)realloc(xi_buf, need_x);
        if (!p) return 0;
        xi_buf = p; xi_cap = need_x;
    }
    if (need_f > f_cap) {
        float *p = (float *)realloc(f_buf, need_f * sizeof(float));
        if (!p) return 0;
        f_buf = p; f_cap = need_f;
    }
    int8_t *xi_x = xi_buf, *xi_h = xi_buf + 2 * ne;
    float *dy_x = f_buf, *bs_x = f_buf + 2 * nbx;
    float *dy_h = bs_x + 2 * nbx, *bs_h = dy_h + 2 * nbh;
    q4_quant_2tok_i8(x, x + ne, xi_x, dy_x, bs_x, nbx, ne);
    size_t nsb_g = 0, nsb_u = 0, nsb_d = 0;
    const uint8_t *dg = kq_dsc_find(m, L->gate_shexp->data, &nsb_g);
    const uint8_t *du = kq_dsc_find(m, L->up_shexp->data, &nsb_u);
    const uint8_t *dd = kq_dsc_find(m, L->down_shexp->data, &nsb_d);
    int gu_chunk = 32, gu_upe = (int)((nf + gu_chunk - 1) / gu_chunk);
    int dn_chunk = 64, dn_upe = (int)((ne + dn_chunk - 1) / dn_chunk);
    sh_t2_job sj = {
        gt, ut, dt,
        (const uint8_t *)L->gate_shexp->data,
        (const uint8_t *)L->up_shexp->data,
        (const uint8_t *)L->down_shexp->data,
        dg, du, dd,
        q4_row_bytes(gt, ne), q4_row_bytes(ut, ne), q4_row_bytes(dt, nf),
        nsb_g, nsb_u, nsb_d,
        ne, nf, nbx, nbh,
        xi_x, dy_x, bs_x, xi_h, dy_h, bs_h,
        sh_gate, sh_up, sh_hid, sh_down,
        gu_chunk, gu_upe, dn_chunk, dn_upe,
        0, 0, 0, 0
    };
    atomic_init(&sj.gu_next, 0);
    atomic_init(&sj.gu_rem, gu_upe);
    atomic_init(&sj.gu_done, 0);
    atomic_init(&sj.dn_next, 0);
    pool_run(m->pool, sh_t2_fused_worker, &sj, gu_upe + dn_upe);
    return 1;
}
static float *moe_shared_batch(qwen4_model *m, q4_layer *L, int T, const float *x) {
    q4_cfg *c = &m->c;
    size_t need = (size_t)T * (3 * (size_t)c->n_ff_shexp + (size_t)c->n_embd);
    if (need > sh_early_cap) {
        free(sh_early_buf);
        sh_early_buf = (float *)malloc(need * sizeof(float));
        sh_early_cap = sh_early_buf ? need : 0;
        if (!sh_early_buf) return NULL;
    }
    float *sh_gate = sh_early_buf;
    float *sh_up = sh_gate + (size_t)T * c->n_ff_shexp;
    float *sh_hidden = sh_gate + (size_t)T * 2 * c->n_ff_shexp;
    float *sh_down = sh_gate + (size_t)T * 3 * c->n_ff_shexp;
    if (sh_t2_fused_run(m, L, T, x, sh_gate, sh_up, sh_hidden, sh_down))
        return sh_down;
    {
        uint32_t ty[2] = { L->gate_shexp->type, L->up_shexp->type };
        const void *wp[2] = { L->gate_shexp->data, L->up_shexp->data };
        uint64_t no[2] = { (uint64_t)c->n_ff_shexp, (uint64_t)c->n_ff_shexp };
        float *cs[2] = { sh_gate, sh_up };
        matmul_n(m, 2, ty, wp, no, cs, c->n_embd, x, T);
    }
    swiglu_vec(sh_hidden, sh_gate, sh_up, T * c->n_ff_shexp);
    matmul(m, L->down_shexp->type, L->down_shexp->data, c->n_ff_shexp,
           c->n_embd, sh_hidden, NULL, T, sh_down);
    return sh_down;
}

/* GPU routed experts (FOLD8_GPU_EXPERTS=1, src/gx.c): pinned cache hits
 * whose slices lie in the gx dma-buf arena run on the GPU while the CPU
 * computes t1/cold experts and the shared expert. FOLD8_GX_MAX_T (default
 * 8) caps the batch size sent to the GPU; FOLD8_GX_CHECK=1 recomputes the
 * GPU experts on the CPU and reports the relative error (CPU result kept). */
/* per token: sum of the routed experts (sh == NULL), then plus the gated shared expert */
typedef struct { qwen4_model *m; q4_layer *L; const float *x, *sh; float *out; int used; } moe_sum_job;
static void moe_sum_worker(void *arg, int tid, int nt, int n) {
    moe_sum_job *j = arg; q4_batch *B = &j->m->B;
    const int ne = j->m->c.n_embd;
    for (int t = (int)((int64_t)n * tid / nt), t1 = (int)((int64_t)n * (tid + 1) / nt); t < t1; t++) {
        float *mo = B->moe_out + (size_t)t * ne;
        if (!j->sh) {
            memset(mo, 0, (size_t)ne * sizeof(float));
            for (int s = t * j->used; s < (t + 1) * j->used; s++) {
                const float wk = B->wsel[s];
                if (wk == 0.0f) continue;   /* skipped slot (never computed) */
                const float *src = B->eg_down + (size_t)B->eg_pos[s] * ne;
                for (int i = 0; i < ne; i++) mo[i] += wk * src[i];
            }
            continue;
        }
        const float sg = sigmoid_f(dot_f32((const float *)j->L->ffn_gate_inp_shexp->data, j->x + (size_t)t * ne, ne));
        const float *sd = j->sh + (size_t)t * ne;
        float *ot = j->out + (size_t)t * ne;
        for (int i = 0; i < ne; i++) ot[i] = mo[i] + sg * sd[i];
    }
}

static void moe_ffn_batch(qwen4_model *m, int il, q4_layer *L, int T,
                          const float *x, float *out) {
    if (m->xpf) xpf_commit_all(m);
    if (il < 128) xpf_demote_layer(m, il > 0 ? il - 1 : c_nl_last(m));
    q4_cfg *c = &m->c;
    q4_batch *B = &m->B;
    int used = c->n_expert_used;
    double pft = pf_on() ? pf_now() : 0;
    double pv0 = pft, pv1;
#define PFV(k) do { if (pf_on() && T < 16) { pv1 = pf_now(); pfv_t[k] += pv1 - pv0; pv0 = pv1; } } while (0)
    matmul(m, L->ffn_gate_inp->type, L->ffn_gate_inp->data, c->n_embd,
           (uint64_t)c->n_expert, x, NULL, T, B->router);
    if (pf_on() && T >= 16) pfo_r_mm += pf_now() - pft;

    if (pf_on() && T < 16) { pv1 = pf_now(); pfv_r[0] += pv1 - pv0; }
    {
        const int det = m->rcache != NULL && il < m->rcache->n_layer;
        route_job rj = { m, il, T, det, B->router, B->sel, B->wsel };
        if (m->pool && pool_size(m->pool) > 1 && T >= 16) pool_run(m->pool, route_worker, &rj, T);
        else route_worker(&rj, 0, 1, T);
        if (det) {
            for (int t = 0; t < T; t++) {
                moe_route_x(m, il, B->router + (size_t)t * c->n_expert,
                            B->sel + (size_t)t * used, B->wsel + (size_t)t * used, 0);
                if (t == 0 && m->rcache_snap0)
                    m->rcache_snap0->L[il] = m->rcache->L[il];
            }
        }
        if (m->hot_use) {
            if (il == 0) q4_hot_tokens(m, T);
            for (int i = 0; i < T * used; i++) q4_hot_count(m, il, B->sel[i], T >= 4 && !q4_in_verify);
        }
    }

    size_t gate_rb = q4_row_bytes(L->gate_exps->type, c->n_embd);
    size_t up_rb = q4_row_bytes(L->up_exps->type, c->n_embd);
    size_t down_rb = q4_row_bytes(L->down_exps->type, c->n_ff_exp);
    size_t gate_stride = (size_t)c->n_ff_exp * gate_rb;
    size_t up_stride = (size_t)c->n_ff_exp * up_rb;
    size_t down_stride = (size_t)c->n_embd * down_rb;
    int nsel = T * used;
    int pos = 0;
    const float *sh_done = NULL;   /* shared expert output if computed early */
    double pf_r0 = pf_on() ? pf_now() : 0;
    double ttl = 0;
    if (pf_on() && T >= 16) { pfo_route += pf_r0 - pft; pft = pf_r0; }
    if (moe_batch_ok(m, L)) {
        /* gather: slot lists + weight slices for every active expert.
         * Hot (cache hit) experts go first in ex[], cold ones last, so the
         * work-stealing units compute RAM-resident weights while the cold
         * slices are still streaming in from UFS. */
        moe_ex ex[512], cold[512];
        int nex = 0, ncold = 0, cnt[512] = { 0 }, at[512];
        for (int s = 0; s < nsel; s++) if (B->wsel[s] != 0.0f) cnt[B->sel[s]]++;     /* 0: skipped slot, not computed */
        for (int e = 0, p = 0; e < c->n_expert; e++) { at[e] = p; p += cnt[e]; }
        for (int s = 0; s < nsel; s++) {
            if (B->wsel[s] == 0.0f) continue;
            const int p = at[B->sel[s]]++;
            B->eg_tok[p] = s / used; B->eg_pos[s] = p;
        }
        for (int e = 0; e < c->n_expert; e++) {
            const int g = cnt[e];
            if (!g) continue;
            if (il < 128 && xpf_mark[il][e]) { xpf_used++; xpf_mark[il][e] = 0; }
            const uint8_t *mgw = (const uint8_t *)L->gate_exps->data + (size_t)e * gate_stride;
            const uint8_t *muw = (const uint8_t *)L->up_exps->data + (size_t)e * up_stride;
            const uint8_t *mdw = (const uint8_t *)L->down_exps->data + (size_t)e * down_stride;
            q4_expert_trace(m, il, e, mgw, gate_stride, muw, up_stride, mdw, down_stride);
            const q4_t1_ent *t1e = q4_t1_probe(m->t1, il, c->n_expert, e);
            const expert_weights *ew =
                (!t1e && m->ecache) ? expert_cache_lookup(m->ecache, il, e) : NULL;
            if (t1e) {
                telemetry_inc(TELEM_EXPERT_HITS);
                ex[nex++] = (moe_ex){ t1e->gate, t1e->up, t1e->down, pos, g, e, 2 };
            } else if (ew) {
                telemetry_inc(TELEM_EXPERT_HITS);
                expert_cache_pin(m->ecache, il, e);
                ex[nex++] = (moe_ex){ (const uint8_t *)ew->gate, (const uint8_t *)ew->up,
                                      (const uint8_t *)ew->down, pos, g, e, 1 };
            } else {
                if (m->ecache) {
                    telemetry_inc(TELEM_EXPERT_MISSES);
                    if (!(m->expert_io && m->io_lookahead && io_fanout_on() &&
                          !m->ec_no_pf_insert && !m->ec_zcopy)) {
                        q4_mem_willneed(mgw, gate_stride);  /* start the UFS stream now */
                        q4_mem_willneed(muw, up_stride);
                        q4_mem_willneed(mdw, down_stride);
                    }
                }
                cold[ncold++] = (moe_ex){ mgw, muw, mdw, pos, g, e, 0 };
            }
            pos += g;
        }
        PFV(0);
        /* fan-out serve for the batched path (prefill + MTP verify): read
         * cold experts through afio in waves (all slices of a wave in
         * flight), insert, pin, and compute from the cache copy - instead
         * of page-faulting the mapping inside the workers. A cold expert
         * that cannot be staged/inserted keeps its mapped pointers. */
        if (pf_on() && T >= 16) { double t = pf_now(); pfo_gather += t - pft; pft = t; }
        moe_job mj = { .ex = ex, .nex = 0,
                       .gt = L->gate_exps->type, .ut = L->up_exps->type, .dt = L->down_exps->type,
                       .grb = gate_rb, .urb = up_rb, .drb = down_rb,
                       .n_embd = c->n_embd, .n_ff = c->n_ff_exp, .x = x, .tok = B->eg_tok,
                       .gate = B->eg_gate, .up = B->eg_up, .hid = B->eg_hidden, .down = B->eg_down,
                       .scratch = B->wrow, .scratch_stride = B->wrow_stride };
        {
            static int on = -1;    /* FOLD8_NPU_MOE=0: the experts stay on the CPU */
            if (on < 0) on = q4_env_flag("FOLD8_NPU_MOE", 1);
            const int mint = on ? npu_mm_mint() : 0;
            if (mint && T >= mint && !q4_in_verify && c->n_embd == 2048 && c->n_ff_exp == 512 &&
                q4_is_npu_moe(mj.gt) && q4_is_npu_moe(mj.ut) && q4_is_npu_moe(mj.dt) &&
                gdn_npu_on() && gdn_npu_setup(m)) mj.npu_T = T;
        }
        static int8_t *moe_hl_buf; static size_t moe_hl_cap;
        static float *moe_hl_f; static size_t moe_hl_fcap;
        if (!mj.npu_T && iq1_int8_mode() == 3 && hl_ok(mj.gt) && hl_ok(mj.ut) && hl_ok(mj.dt) &&
            (c->n_embd % 256) == 0 && (c->n_ff_exp % 256) == 0) {
            uint64_t nbx = c->n_embd / 32, nbh = c->n_ff_exp / 32;
            size_t need_b = (size_t)T * 2 * c->n_embd + (size_t)pos * 2 * c->n_ff_exp;
            size_t need_f = (size_t)T * 2 * nbx + (size_t)pos * 2 * nbh;
            if (need_b > moe_hl_cap) {
                int8_t *p = (int8_t *)realloc(moe_hl_buf, need_b);
                if (p) { moe_hl_buf = p; moe_hl_cap = need_b; }
            }
            if (need_f > moe_hl_fcap) {
                float *p = (float *)realloc(moe_hl_f, need_f * sizeof(float));
                if (p) { moe_hl_f = p; moe_hl_fcap = need_f; }
            }
            if (moe_hl_cap >= need_b && moe_hl_fcap >= need_f) {
                int8_t *xq = moe_hl_buf; float *xd = moe_hl_f, *xb = moe_hl_f + (size_t)T * nbx;
                if (exp_i8_on() && !m->i8_block && T <= kq8_i8_maxt() &&
                    q4_is_exp_i8(mj.gt) && q4_is_exp_i8(mj.ut) && q4_is_exp_i8(mj.dt)) {
                    static int8_t xi8p_buf[2 * 2048];
                    for (int t = 0; t < T; t++)
                        q4_quant_row_q8k(x + (size_t)t * c->n_embd, xq + (size_t)t * c->n_embd,
                                         xd + (size_t)t * nbx, xb + (size_t)t * nbx, c->n_embd);
                    if (T == 2 && c->n_embd <= 2048) {
                        q4_quant_2tok_i8(x, x + c->n_embd, xi8p_buf, xd, xb, nbx, c->n_embd);
                        mj.xi8p = xi8p_buf;
                    }
                    mj.hl = 2; mj.xhl = xq; mj.xdy = xd; mj.xbs = xb;
                    mj.hhl = moe_hl_buf + (size_t)T * c->n_embd;
                } else {
                    for (int t = 0; t < T; t++)
                        q4_quant_row_q8k_hl(x + (size_t)t * c->n_embd, xq + (size_t)t * 2 * c->n_embd,
                                            xd + (size_t)t * nbx, xb + (size_t)t * nbx, c->n_embd);
                    mj.hl = 1; mj.xhl = xq; mj.xdy = xd; mj.xbs = xb;
                    mj.hhl = moe_hl_buf + (size_t)T * 2 * c->n_embd;
                }
                mj.hdy = moe_hl_f + (size_t)T * 2 * nbx;
                mj.hbs = mj.hdy + (size_t)pos * nbh;
            }
        }
        if (pf_on() && T >= 16) { double t = pf_now(); pfo_xq += t - pft; pft = t; }
        PFV(9);
        {
            int smt; uint32_t sty;
            static int sme_moe = -1;
            if (sme_moe < 0) {
                const char *e = getenv("FOLD8_SME_MOE");
                sme_moe = e && *e ? atoi(e) : 16;  /* min tokens per expert; 0 = off */
            }
            if (sme_moe > 0 && T >= sme_moe && sme_cfg(&smt, &sty) && (c->n_embd % 8) == 0 && (c->n_ff_exp % 8) == 0)
                mj.sme_min = sme_moe;
        }
        int fan = ncold && m->ecache && m->expert_io && m->io_lookahead && io_fanout_on() &&
                  !m->ec_no_pf_insert && !m->ec_zcopy;
        int overlap = fan && nex && moe_overlap_on();
        static gx_expert gxe[512]; static moe_ex gxm[512];
        int ngx = 0;
        if (gx_on && T <= gx_max_t && gx_types_ok(mj.gt, mj.ut, mj.dt)) {
            /* the CPU keeps the first share of the hot experts: with cold
             * experts in flight that work hides the UFS read latency (all
             * on the GPU exposed it: cold wait 0.2 -> 0.73 s per 64 tok).
             * FOLD8_GX_CPU_COLD / FOLD8_GX_CPU_HOT: CPU fraction with / without cold experts. */
            static double fc = -1, fh = -1;
            if (fc < 0) {
                const char *e1 = getenv("FOLD8_GX_CPU_COLD"), *e2 = getenv("FOLD8_GX_CPU_HOT");
                fc = e1 && *e1 ? atof(e1) : 0.5; fh = e2 && *e2 ? atof(e2) : 0.3;
            }
            int keep = (int)((ncold ? fc : fh) * nex + 0.5);
            for (int k = keep; k < nex; k++)
                if (ex[k].hit == 1 && gx_in_arena(ex[k].gw) && gx_in_arena(ex[k].uw) && gx_in_arena(ex[k].dw)) {
                    gxm[ngx] = ex[k];
                    gxe[ngx] = (gx_expert){ ex[k].gw, ex[k].uw, ex[k].dw, ex[k].pos, ex[k].g };
                    ngx++;
                }
            if (ngx && gx_moe_submit(mj.gt, mj.ut, mj.dt, c->n_embd, c->n_ff_exp, gxe, ngx,
                                     x, T, B->eg_tok, pos) == 0) {
                int w = keep;
                for (int k = keep; k < nex; k++)
                    if (!(ex[k].hit == 1 && gx_in_arena(ex[k].gw) && gx_in_arena(ex[k].uw) && gx_in_arena(ex[k].dw)))
                        ex[w++] = ex[k];
                nex = w;
            } else ngx = 0;
        }
        if (pf_on() && T >= 16) { pfx_layers++; pfx_hot += nex; pfx_cold += ncold; pfx_slots += pos; }
        uint64_t pfx_b0 = m->expert_io ? afio_bytes_read(m->expert_io) : 0;
        double pfl0 = pf_on() ? pf_now() : 0;
        int cdone = 0;   /* cold[0..cdone) already computed */
        int xpf_early = 0;   /* next layer's prefetch already issued */
        static int xmin = -1;
        if (xmin < 0) { const char *e = getenv("FOLD8_XPF_MIN_T"); xmin = e && *e ? atoi(e) : 4; }   /* >= 4: MTP verify (T=2/3) untouched */
        static int xearly = -1;   /* max T for early issue (I/O-bound short batches;
                                   * at pp512 it cost 4%: pp32 +10%) */
        if (xearly < 0) { const char *e = getenv("FOLD8_XPF_EARLY_MAX_T"); xearly = e && *e ? atoi(e) : 96; }
        static int xdem = -1;
        if (xdem < 0) xdem = q4_env_flag("FOLD8_XPF_DEMAND", 1);
        if (fan && m->xpf && xdem) {
            /* demand reads through the prefetch queue: every cold expert
             * is reserved (zero-copy, pinned in_flight) and submitted at
             * once - no afio window - then the hot experts compute while
             * the reads stream, and cold experts commit + compute in
             * arrival groups. Experts that cannot be reserved keep their
             * mapped pointers (page-fault path). */
            static int tk[512][3]; static char ok[512];
            for (int i = 0; i < ncold; i++) {
                moe_ex *ce = &cold[i];
                const uint8_t *src[3] = { ce->gw, ce->uw, ce->dw };
                size_t lens[3] = { gate_stride, up_stride, down_stride };
                uint64_t offs[3];
                ok[i] = 0;
                int good = 1;
                for (int k = 0; k < 3; k++) if (q4_slice_off(m, src[k], lens[k], &offs[k]) != 0) good = 0;
                expert_slot sl[3];
                if (!good || expert_cache_reserve_nr(m->ecache, il, ce->e, offs, lens, 3, sl) != 0) continue;
                int k = 0;
                for (; k < 3; k++) { tk[i][k] = pfq_submit(m->xpf, offs[k], lens[k], sl[k].base); if (tk[i][k] < 0) break; }
                if (k < 3) {
                    for (int q = 0; q < k; q++) pfq_wait(m->xpf, tk[i][q]);
                    expert_cache_abort(m->ecache, il, ce->e);
                    continue;
                }
                ok[i] = 1;
                ce->gw = (const uint8_t *)sl[0].base + sl[0].pad;
                ce->uw = (const uint8_t *)sl[1].base + sl[1].pad;
                ce->dw = (const uint8_t *)sl[2].base + sl[2].pad;
            }
            PFV(1);
            if (T <= xearly && T >= xmin && !q4_in_verify) {
                /* queue the next layer's prefetch behind this layer's demand
                 * reads (FIFO) so the reader threads never idle while this
                 * layer computes; short prompts are I/O-bound */
                double ti = pf_on() ? pf_now() : 0;
                xpf_issue(m, il + 1, x, T);
                if (pf_on() && T >= 16) pfo_issue += pf_now() - ti;
                xpf_early = 1;
            }
            PFV(2);
            if (overlap) moe_batch_compute(m, &mj, ex, nex, pos);
            if (ncold && sh_early_on() && !sh_done) sh_done = moe_shared_batch(m, L, T, x);
            PFV(3);
            int grp = moe_cold_group();
            if (grp < 1) grp = 1;
            if (ncold / 8 > grp) grp = ncold / 8;
            double pw0 = pf_on() ? pf_now() : 0;
            for (int i = 0; i < ncold; i++) {
                moe_ex *ce = &cold[i];
                if (ok[i]) {
                    int bad = 0;
                    for (int k = 0; k < 3; k++) if (pfq_wait(m->xpf, tk[i][k]) != 0) bad = 1;
                    if (bad) {
                        expert_cache_abort(m->ecache, il, ce->e);
                        /* fall back to the mapping */
                        ce->gw = (const uint8_t *)L->gate_exps->data + (size_t)ce->e * gate_stride;
                        ce->uw = (const uint8_t *)L->up_exps->data + (size_t)ce->e * up_stride;
                        ce->dw = (const uint8_t *)L->down_exps->data + (size_t)ce->e * down_stride;
                    } else {
                        expert_cache_commit(m->ecache, il, ce->e);
                        expert_cache_pin(m->ecache, il, ce->e);
                        ce->hit = 1;
                    }
                }
                if (overlap && i + 1 - cdone >= grp) {
                    if (pf_on() && T >= 16) pfx_wait += pf_now() - pw0;
                    if (pf_on() && T < 16) pfv_wait += pf_now() - pw0;
                    moe_batch_compute(m, &mj, cold + cdone, i + 1 - cdone, pos);
                    cdone = i + 1;
                    pw0 = pf_on() ? pf_now() : 0;
                }
            }
            if (pf_on() && T >= 16) pfx_wait += pf_now() - pw0;
            if (pf_on() && T < 16) pfv_wait += pf_now() - pw0;
            if (pf_on() && T >= 16) pfx_bytes += (double)ncold * (gate_stride + up_stride + down_stride);
        } else if (fan) {
            /* rolling window: keep up to W experts (3W slices) in flight;
             * each consumed expert frees its slots for the next submit */
            const int W = AFIO_NBUFS / 3;
            int next = 0;
            while (next < ncold && next < W) {
                moe_ex *ce = &cold[next];
                if (q4_expert_submit(m, ce->gw, ce->uw, ce->dw,
                                     gate_stride, up_stride, down_stride) != 0) break;
                next++;
            }
            /* overlap: the cached experts compute while the cold reads
             * stream in on the I/O threads */
            if (overlap) moe_batch_compute(m, &mj, ex, nex, pos);
            /* pipeline: cold experts compute in groups as they arrive,
             * overlapping the reads still in flight */
            int grp = moe_cold_group();
            if (grp > 0 && ncold / 8 > grp) grp = ncold / 8;
            for (int i = 0; i < next; i++) {
                if (overlap && grp > 0 && i > cdone && i - cdone >= grp) {
                    moe_batch_compute(m, &mj, cold + cdone, i - cdone, pos);
                    cdone = i;
                }
                moe_ex *ce = &cold[i];
                uint64_t w0t = telemetry_timer_begin();
                uint64_t bytes0 = afio_bytes_read(m->expert_io);
                if (wait_insert_on()) {
                    const uint8_t *g2, *u2, *d2;
                    int pin2 = 0;
                    double pw0 = pf_on() ? pf_now() : 0;
                    int wrc = q4_expert_wait_insert(m, il, ce->e, gate_stride, up_stride, down_stride,
                                                    &g2, &u2, &d2, &pin2);
                    if (pf_on() && T >= 16) pfx_wait += pf_now() - pw0;
                    if (wrc != 0) {
                        q4_expert_drain(m);
                        break;
                    }
                    telemetry_add(TELEM_SSD_BYTES, afio_bytes_read(m->expert_io) - bytes0);
                    telemetry_timer_end(TELEM_TIMER_SSD_NS, w0t);
                    if (next < ncold) {
                        moe_ex *ne = &cold[next];
                        if (q4_expert_submit(m, ne->gw, ne->uw, ne->dw,
                                             gate_stride, up_stride, down_stride) == 0)
                            next++;
                    }
                    if (pin2) {   /* computed from the pinned cache copy */
                        ce->gw = g2; ce->uw = u2; ce->dw = d2;
                        ce->hit = 1;
                    }
                    /* refused insert: keep the mapped pointers (ec_stage is
                     * reused by the next wait) */
                    continue;
                }
                if (q4_expert_wait_stage(m, gate_stride, up_stride, down_stride) != 0) {
                    q4_expert_drain(m);
                    break;
                }
                telemetry_add(TELEM_SSD_BYTES, afio_bytes_read(m->expert_io) - bytes0);
                telemetry_timer_end(TELEM_TIMER_SSD_NS, w0t);
                if (next < ncold) {
                    moe_ex *ne = &cold[next];
                    if (q4_expert_submit(m, ne->gw, ne->uw, ne->dw,
                                         gate_stride, up_stride, down_stride) == 0)
                        next++;
                }
                uint8_t *st = m->ec_stage;
                if (expert_cache_insert(m->ecache, il, ce->e, st, gate_stride,
                                        st + gate_stride, up_stride,
                                        st + gate_stride + up_stride, down_stride) != 0)
                    continue;
                const expert_weights *ew = expert_cache_peek(m->ecache, il, ce->e);
                if (!ew) continue;
                expert_cache_pin(m->ecache, il, ce->e);
                ce->gw = (const uint8_t *)ew->gate;
                ce->uw = (const uint8_t *)ew->up;
                ce->dw = (const uint8_t *)ew->down;
                ce->hit = 1; /* unpinned after compute, not re-inserted */
            }
        }
        PFV(4);
        if (pf_on()) pf_stage[PFS_MOE_LOAD] += pf_now() - pfl0;
        if (pf_on() && T < 16) { pfv_load += pf_now() - pfl0; pfv_layers++; pfv_hot += nex; pfv_cold += ncold; }
        if (!xpf_early) {
            double ti = pf_on() ? pf_now() : 0;
            if (m->xpf && T >= xmin && !q4_in_verify) xpf_issue(m, il + 1, x, T);
            if (pf_on() && T >= 16) pfo_issue += pf_now() - ti;
        }
        if (pf_on() && T >= 16 && m->expert_io) pfx_bytes += (double)(afio_bytes_read(m->expert_io) - pfx_b0);
        if (overlap) {
            moe_batch_compute(m, &mj, cold + cdone, ncold - cdone, pos);
            for (int k = 0; k < ncold; k++) ex[nex++] = cold[k];
        } else {
            for (int k = 0; k < ncold; k++) ex[nex++] = cold[k];
            moe_batch_compute(m, &mj, ex, nex, pos);
        }
        if (ngx) {
            double tw = pf_on() ? pf_now() : 0;
            if (gx_moe_wait(B->eg_down) != 0) {
                moe_batch_compute(m, &mj, gxm, ngx, pos);   /* GPU failed: CPU redo */
            } else if (gx_check) {
                size_t ne = (size_t)c->n_embd;
                float *gpu = (float *)malloc(sizeof(float) * (size_t)pos * ne);
                if (gpu) {
                    memcpy(gpu, B->eg_down, sizeof(float) * (size_t)pos * ne);
                    moe_batch_compute(m, &mj, gxm, ngx, pos);
                    for (int k = 0; k < ngx; k++)
                        for (int sl = gxm[k].pos; sl < gxm[k].pos + gxm[k].g; sl++) {
                            double num = 0, den = 0;
                            const float *a = gpu + (size_t)sl * ne, *b = B->eg_down + (size_t)sl * ne;
                            for (size_t i = 0; i < ne; i++) { double d = a[i] - b[i]; num += d * d; den += (double)b[i] * b[i]; }
                            double r = den > 0 ? sqrt(num / den) : 0;
                            if (r > gx_chk_max) gx_chk_max = r;
                            gx_chk_num += num; gx_chk_den += den; gx_chk_n++;
                        }
                    free(gpu);
                }
            }
            for (int k = 0; k < ngx; k++) ex[nex++] = gxm[k];   /* unpin below */
            if (pf_on()) pf_stage[PFS_MOE_GU] += pf_now() - tw;
        }
        PFV(5);
        ttl = pf_on() ? pf_now() : 0;
        if (m->ecache) {
            /* release hot pins (T2 only - T1 rpcmem blobs are never freed),
             * then promote cold experts (copies from the now page-cached
             * mapping; the cache evicts by reuse rank) */
            for (int k = 0; k < nex; k++)
                if (ex[k].hit == 1) expert_cache_unpin(m->ecache, il, ex[k].e);
            if (!m->ec_no_pf_insert)
                for (int k = 0; k < nex; k++)
                    if (!ex[k].hit)
                        (void) expert_cache_insert(m->ecache, il, ex[k].e, ex[k].gw, gate_stride,
                                                   ex[k].uw, up_stride, ex[k].dw, down_stride);
        }
        if (m->pol_enabled && m->pol_expert_drop) {
            for (int k = 0; k < nex; k++) {
                int e = ex[k].e;
                const uint8_t *mgw = (const uint8_t *)L->gate_exps->data + (size_t)e * gate_stride;
                const uint8_t *muw = (const uint8_t *)L->up_exps->data + (size_t)e * up_stride;
                const uint8_t *mdw = (const uint8_t *)L->down_exps->data + (size_t)e * down_stride;
                uint16_t *hits = &m->expert_hits[il][e];
                if (*hits < 0xffffu) (*hits)++;
                if (*hits >= (uint16_t) m->pol_hot_hits) {
                    q4_mem_willneed(mgw, gate_stride);
                    q4_mem_willneed(muw, up_stride);
                    q4_mem_willneed(mdw, down_stride);
                    m->pol_expert_keeps++;
                } else {
                    q4_mem_drop(mgw, gate_stride);
                    q4_mem_drop(muw, up_stride);
                    q4_mem_drop(mdw, down_stride);
                    m->pol_expert_drops++;
                }
            }
        }
    } else
    for (int e = 0; e < c->n_expert; e++) {
        int g = 0;
        for (int s = 0; s < nsel; s++) {
            if (B->sel[s] != e || B->wsel[s] == 0.0f) continue;
            B->eg_tok[g] = s / used;
            B->eg_sid[g] = s;
            g++;
        }
        if (!g) continue;
        const uint8_t *mgw = (const uint8_t *)L->gate_exps->data + (size_t)e * gate_stride;
        const uint8_t *muw = (const uint8_t *)L->up_exps->data + (size_t)e * up_stride;
        const uint8_t *mdw = (const uint8_t *)L->down_exps->data + (size_t)e * down_stride;
        const uint8_t *gw = mgw, *uw = muw, *dw = mdw;
        if (m->ecache)
            q4_expert_serve(m, il, e, mgw, muw, mdw, gate_stride, up_stride,
                            down_stride, &gw, &uw, &dw,
                            m->ec_no_pf_insert ? 0 : 1);
        /* Trace the mapped slice, as in the sequential path. */
        q4_expert_trace(m, il, e, mgw, gate_stride, muw, up_stride, mdw, down_stride);
        matmul(m, L->gate_exps->type, gw, c->n_embd, c->n_ff_exp,
               x, B->eg_tok, g, B->eg_gate + (size_t)pos * c->n_ff_exp);
        matmul(m, L->up_exps->type, uw, c->n_embd, c->n_ff_exp,
               x, B->eg_tok, g, B->eg_up + (size_t)pos * c->n_ff_exp);
        float *hid = B->eg_hidden + (size_t)pos * c->n_ff_exp;
        const float *ga = B->eg_gate + (size_t)pos * c->n_ff_exp;
        const float *ua = B->eg_up + (size_t)pos * c->n_ff_exp;
        swiglu_vec(hid, ga, ua, g * c->n_ff_exp);
        matmul(m, L->down_exps->type, dw, c->n_ff_exp, c->n_embd,
               hid, NULL, g, B->eg_down + (size_t)pos * c->n_embd);
        for (int u = 0; u < g; u++) B->eg_pos[B->eg_sid[u]] = pos + u;
        pos += g;

        if (m->pol_enabled && m->pol_expert_drop) {
            uint16_t *hits = &m->expert_hits[il][e];
            if (*hits < 0xffffu) (*hits)++;
            if (*hits >= (uint16_t) m->pol_hot_hits) {
                q4_mem_willneed(mgw, gate_stride);
                q4_mem_willneed(muw, up_stride);
                q4_mem_willneed(mdw, down_stride);
                m->pol_expert_keeps++;
            } else {
                q4_mem_drop(mgw, gate_stride);
                q4_mem_drop(muw, up_stride);
                q4_mem_drop(mdw, down_stride);
                m->pol_expert_drops++;
            }
        }
    }

    PFV(6);
    if (pf_on() && T >= 16 && moe_batch_ok(m, L)) pfo_tail += pf_now() - ttl;
    if (pf_on()) pf_stage[PFS_MOE_ROUTED] += pf_now() - pf_r0;
    double tac = pf_on() ? pf_now() : 0;
    /* Accumulate in the original selection order so the float summation
       order matches the sequential path exactly. */
    moe_sum_job sj = { m, L, x, NULL, out, used };
    if (T >= 16 && m->pool && pool_size(m->pool) > 1) pool_run(m->pool, moe_sum_worker, &sj, T);
    else moe_sum_worker(&sj, 0, 1, T);

    PFV(7);
    if (pf_on() && T >= 16) pfo_accum += pf_now() - tac;
    /* shared expert, batched over the same T tokens */
    const float *sh_down = sh_done;
    if (!sh_down) {
    float *sh_gate = B->eg_gate;
    float *sh_up = B->eg_gate + (size_t)T * c->n_ff_shexp;
    float *sh_hidden = B->eg_gate + (size_t)T * 2 * c->n_ff_shexp;
    float *sh_dn = B->eg_down;
    if (!sh_t2_fused_run(m, L, T, x, sh_gate, sh_up, sh_hidden, sh_dn)) {
        {
            uint32_t ty[2] = { L->gate_shexp->type, L->up_shexp->type };
            const void *wp[2] = { L->gate_shexp->data, L->up_shexp->data };
            uint64_t no[2] = { (uint64_t)c->n_ff_shexp, (uint64_t)c->n_ff_shexp };
            float *cs[2] = { sh_gate, sh_up };
            matmul_n(m, 2, ty, wp, no, cs, c->n_embd, x, T);
        }
        swiglu_vec(sh_hidden, sh_gate, sh_up, T * c->n_ff_shexp);
        matmul(m, L->down_shexp->type, L->down_shexp->data, c->n_ff_shexp,
               c->n_embd, sh_hidden, NULL, T, sh_dn);
    }
    sh_down = sh_dn;
    }
    sj.sh = sh_down;
    if (T >= 16 && m->pool && pool_size(m->pool) > 1) pool_run(m->pool, moe_sum_worker, &sj, T);
    else moe_sum_worker(&sj, 0, 1, T);
    PFV(8);
#undef PFV
}

static int ple_par_on(void) {
    static int v = -1;
    if (v < 0) v = q4_env_flag("FOLD8_PLE_PAR", 1);
    return v;
}
typedef struct {
    qwen4_model *m;
    const uint64_t *rows;
    int T, n_heads, per_tok;
    _Atomic int next;
} ple_gather_job;
static void ple_gather_worker(void *arg, int tid, int nt, int n) {
    (void)tid; (void)nt;
    ple_gather_job *j = (ple_gather_job *)arg;
    qwen4_model *m = j->m;
    q4_cfg *c = &m->c;
    int ple_dim = j->n_heads * c->ple_head_dim;
    for (;;) {
        int idx = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed);
        if (idx >= n) break;
        if (j->per_tok) {
            int t = idx;
            float *pe = m->B.ple_emb + (size_t)t * ple_dim;
            const uint64_t *rt = j->rows + (size_t)t * j->n_heads;
            for (int h = 0; h < j->n_heads; h++) {
                const uint8_t *src = (const uint8_t *)m->ple_table->data +
                                     (size_t)rt[h] * m->ple_row_bytes;
                q4_dequant_row(m->ple_table->type, src,
                               pe + (size_t)h * c->ple_head_dim,
                               (uint64_t)c->ple_head_dim);
                if (m->pol_enabled && m->pol_ple_drop)
                    q4_mem_drop(src, m->ple_row_bytes);
            }
        } else {
            int t = idx / j->n_heads;
            int h = idx % j->n_heads;
            const uint8_t *src = (const uint8_t *)m->ple_table->data +
                                 (size_t)j->rows[idx] * m->ple_row_bytes;
            q4_dequant_row(m->ple_table->type, src,
                           m->B.ple_emb + (size_t)t * ple_dim + (size_t)h * c->ple_head_dim,
                           (uint64_t)c->ple_head_dim);
            if (m->pol_enabled && m->pol_ple_drop)
                q4_mem_drop(src, m->ple_row_bytes);
        }
    }
}

/* ple_layer_batch's per-token arithmetic over the pool, same expressions in the same order. Pass 0 leaves the
 * token's conv input in its B->ple_key row and its 4 gates in B->hc_gate; pass 1 needs the rows before it. */
typedef struct { qwen4_model *m; int T, pass; } ple_tok_job;
static void ple_tok_worker(void *arg, int tid, int nt, int n) {
    ple_tok_job *j = arg; qwen4_model *m = j->m; q4_cfg *c = &m->c; q4_batch *B = &m->B;
    const int hist_rows = (c->ple_conv_kernel - 1) * c->ple_ngram, hd = c->hc_dim, ne = c->n_embd;
    float a[8192], b[8192];
    for (int t = (int)((int64_t)n * tid / nt), t1 = (int)((int64_t)n * (tid + 1) / nt); t < t1; t++) {
        float *res = B->res + (size_t)t * hd, *key = B->ple_key + (size_t)t * hd, *gate = B->hc_gate + (size_t)t * hd;
        const float *pv = B->ple_val + (size_t)t * ne;
        if (j->pass == 0) {
            grouped_rmsnorm(key, (const float *)m->ple_norm_key->data, a, ne, c->hc, c->rms_eps);
            grouped_rmsnorm(res, (const float *)m->ple_norm_query->data, b, ne, c->hc, c->rms_eps);
            for (int s = 0; s < c->hc; s++) {
                float d = dot_f32(a + (size_t)s * ne, b + (size_t)s * ne, ne);
                float sv = d * (1.0f / sqrtf((float)ne));
                float mag = sqrtf(fmaxf(fabsf(sv), 1e-6f));
                float sgn = sv > 0.0f ? 1.0f : (sv < 0.0f ? -1.0f : 0.0f);
                gate[s] = sigmoid_f(sgn * mag);
            }
            for (int s = 0; s < c->hc; s++) for (int i = 0; i < ne; i++) a[(size_t)s * ne + i] = pv[i] * gate[s];
            grouped_rmsnorm(a, (const float *)m->ple_norm_conv->data, key, ne, c->hc, c->rms_eps);
            continue;
        }
        for (int ch = 0; ch < hd; ch++) {
            float sum = 0.0f;
            for (int k = 0; k < c->ple_conv_kernel - 1; k++) {
                const int row = t - hist_rows + k * c->ple_ngram;
                float xv = (row < 0 ? m->ple_hist + (size_t)(row + hist_rows) * hd : B->ple_key + (size_t)row * hd)[ch];
                sum += m->ple_conv_w[(size_t)ch * c->ple_conv_kernel + k] * xv;
            }
            sum += m->ple_conv_w[(size_t)ch * c->ple_conv_kernel + (c->ple_conv_kernel - 1)] * key[ch];
            b[ch] = silu_f(sum);
        }
        for (int s = 0; s < c->hc; s++) for (int i = 0; i < ne; i++) a[(size_t)s * ne + i] = pv[i] * gate[s];
        for (int ch = 0; ch < hd; ch++) res[ch] += a[ch] + b[ch];
    }
}

static void ple_layer_batch(qwen4_model *m, const int *tokens, int T,
                            float *ckpt, size_t ckpt_off) {
    q4_cfg *c = &m->c;
    q4_batch *B = &m->B;
    int ple_dim = c->ple_n_heads * c->ple_head_dim;
    int prev1 = m->prev1, prev2 = m->prev2;
    if (ple_par_on() && m->pool && pool_size(m->pool) > 1 && T >= 2) {
        static uint64_t *ple_rows_buf; static size_t ple_rows_cap;
        size_t need = (size_t)T * (size_t)c->ple_n_heads;
        if (need > ple_rows_cap) {
            uint64_t *p = (uint64_t *)realloc(ple_rows_buf, need * sizeof(uint64_t));
            if (p) { ple_rows_buf = p; ple_rows_cap = need; }
        }
        if (ple_rows_cap >= need) {
            for (int t = 0; t < T; t++) {
                int tok = tokens[t];
                int ctxv[3];
                ctxv[0] = ple_id(m, tok);
                int cut = 0;
                int prev[2] = { prev1, prev2 };
                for (int s = 1; s < c->ple_ngram; s++) {
                    int pv = prev[s - 1];
                    cut = cut || pv < 0 || pv == c->ple_eos;
                    ctxv[s] = cut ? c->ple_eos : ple_id(m, pv);
                }
                uint64_t *rt = ple_rows_buf + (size_t)t * c->ple_n_heads;
                for (int nn = 2; nn <= c->ple_ngram; nn++) {
                    uint64_t mixed = (uint64_t)(uint32_t)ctxv[0] * c->ple_mult[0];
                    for (int q = 1; q < nn; q++)
                        mixed ^= (uint64_t)(uint32_t)ctxv[q] * c->ple_mult[q];
                    int base = (nn - 2) * c->ple_heads_per_ngram;
                    for (int g = 0; g < c->ple_heads_per_ngram; g++) {
                        int h = base + g;
                        rt[h] = mixed % (uint64_t)c->ple_vocab[h] + c->ple_off[h];
                    }
                }
                prev2 = prev1;
                prev1 = tok;
            }
            m->prev1 = prev1;
            m->prev2 = prev2;
            int per_tok = T >= 16;
            int tasks = per_tok ? T : (T * c->ple_n_heads);
            ple_gather_job pj = { m, ple_rows_buf, T, c->ple_n_heads, per_tok, 0 };
            atomic_init(&pj.next, 0);
            pool_run(m->pool, ple_gather_worker, &pj, tasks);
            if (m->pol_enabled && m->pol_ple_drop)
                m->pol_ple_drops += (uint64_t)T * (uint64_t)c->ple_n_heads;
            goto ple_after_gather;
        }
    }
    for (int t = 0; t < T; t++) {
        int tok = tokens[t];
        int ctxv[3];
        ctxv[0] = ple_id(m, tok);
        int cut = 0;
        int prev[2] = { prev1, prev2 };
        for (int s = 1; s < c->ple_ngram; s++) {
            int pv = prev[s - 1];
            cut = cut || pv < 0 || pv == c->ple_eos;
            ctxv[s] = cut ? c->ple_eos : ple_id(m, pv);
        }
        float *pe = B->ple_emb + (size_t)t * ple_dim;
        for (int nn = 2; nn <= c->ple_ngram; nn++) {
            uint64_t mixed = (uint64_t)(uint32_t)ctxv[0] * c->ple_mult[0];
            for (int q = 1; q < nn; q++)
                mixed ^= (uint64_t)(uint32_t)ctxv[q] * c->ple_mult[q];
            int base = (nn - 2) * c->ple_heads_per_ngram;
            for (int g = 0; g < c->ple_heads_per_ngram; g++) {
                int h = base + g;
                uint64_t row = mixed % (uint64_t)c->ple_vocab[h] + c->ple_off[h];
                const uint8_t *src = (const uint8_t *)m->ple_table->data +
                                     (size_t)row * m->ple_row_bytes;
                q4_dequant_row(m->ple_table->type, src,
                               pe + (size_t)h * c->ple_head_dim,
                               (uint64_t)c->ple_head_dim);
                if (m->pol_enabled && m->pol_ple_drop) {
                    q4_mem_drop(src, m->ple_row_bytes);
                    m->pol_ple_drops++;
                }
            }
        }
        prev2 = prev1;
        prev1 = tok;
    }
    m->prev1 = prev1;
    m->prev2 = prev2;
ple_after_gather:

    matmul(m, m->ple_key->type, m->ple_key->data, c->n_embd, c->hc_dim,
           B->ple_emb, NULL, T, B->ple_key);
    matmul(m, m->ple_value->type, m->ple_value->data, c->n_embd, c->n_embd,
           B->ple_emb, NULL, T, B->ple_val);

    int hist_rows = (c->ple_conv_kernel - 1) * c->ple_ngram;
    if (T >= 16 && !ckpt && c->hc_dim <= 8192 && T >= hist_rows && m->pool && pool_size(m->pool) > 1) {
        ple_tok_job j = { m, T, 0 };
        pool_run(m->pool, ple_tok_worker, &j, T);
        j.pass = 1;
        pool_run(m->pool, ple_tok_worker, &j, T);
        memcpy(m->ple_hist, B->ple_key + (size_t)(T - hist_rows) * c->hc_dim, (size_t)hist_rows * c->hc_dim * sizeof(float));
        return;
    }
    for (int t = 0; t < T; t++) {
        float *res = B->res + (size_t)t * c->hc_dim;
        grouped_rmsnorm(B->ple_key + (size_t)t * c->hc_dim,
                        (const float *)m->ple_norm_key->data, m->ple_key_norm,
                        c->n_embd, c->hc, c->rms_eps);
        grouped_rmsnorm(res, (const float *)m->ple_norm_query->data, m->ple_query_norm,
                        c->n_embd, c->hc, c->rms_eps);
        float gate[Q4_HC_MAX];
        for (int s = 0; s < c->hc; s++) {
            float d = dot_f32(m->ple_key_norm + (size_t)s * c->n_embd,
                              m->ple_query_norm + (size_t)s * c->n_embd, c->n_embd);
            float sv = d * (1.0f / sqrtf((float)c->n_embd));
            float mag = sqrtf(fmaxf(fabsf(sv), 1e-6f));
            float sgn = sv > 0.0f ? 1.0f : (sv < 0.0f ? -1.0f : 0.0f);
            gate[s] = sigmoid_f(sgn * mag);
        }
        const float *pv = B->ple_val + (size_t)t * c->n_embd;
        for (int s = 0; s < c->hc; s++) {
            float g = gate[s];
            for (int i = 0; i < c->n_embd; i++)
                m->ple_gated[(size_t)s * c->n_embd + i] = pv[i] * g;
        }
        grouped_rmsnorm(m->ple_gated, (const float *)m->ple_norm_conv->data,
                        m->ple_conv_norm, c->n_embd, c->hc, c->rms_eps);
        for (int ch = 0; ch < c->hc_dim; ch++) {
            float sum = 0.0f;
            for (int k = 0; k < c->ple_conv_kernel - 1; k++) {
                float xv = m->ple_hist[(size_t)(k * c->ple_ngram) * c->hc_dim + ch];
                sum += m->ple_conv_w[(size_t)ch * c->ple_conv_kernel + k] * xv;
            }
            sum += m->ple_conv_w[(size_t)ch * c->ple_conv_kernel +
                                 (c->ple_conv_kernel - 1)] * m->ple_conv_norm[ch];
            m->ple_conv_out[ch] = silu_f(sum);
        }
        for (int ch = 0; ch < c->hc_dim; ch++)
            res[ch] += m->ple_gated[ch] + m->ple_conv_out[ch];
        memmove(m->ple_hist, m->ple_hist + (size_t)c->hc_dim,
                (size_t)(hist_rows - 1) * c->hc_dim * sizeof(float));
        memcpy(m->ple_hist + (size_t)(hist_rows - 1) * c->hc_dim,
               m->ple_conv_norm, (size_t)c->hc_dim * sizeof(float));
        if (ckpt && t < m->spec_ck_rows)
            memcpy(ckpt + (size_t)t * m->spec_ck_stride + ckpt_off, m->ple_hist,
                   (size_t) hist_rows * c->hc_dim * sizeof(float));
    }
}

/* PLE row prefetch (2026-12-22): the 16 PLE table rows a token gathers at
 * layer c->ple_layer depend only on token ids, and each is a cold random
 * page in the 11.5 GB sidecar (32 synchronous major faults per T=2 verify,
 * ~6 ms). MADV_WILLNEED them at batch start so the reads overlap embed +
 * layer 0. Same index math as ple_layer_batch. FOLD8_PLE_PF=0 disables. */
static void ple_prefetch(qwen4_model *m, const int *tokens, int T) {
    static int on = -1;
    if (on < 0) on = q4_env_flag("FOLD8_PLE_PF", 1);
    if (!on || !m->ple_table) return;
    q4_cfg *c = &m->c;
    int prev1 = m->prev1, prev2 = m->prev2;
    for (int t = 0; t < T; t++) {
        int ctxv[3]; ctxv[0] = ple_id(m, tokens[t]);
        int cut = 0, prev[2] = { prev1, prev2 };
        for (int s = 1; s < c->ple_ngram && s < 3; s++) {
            int pv = prev[s - 1];
            cut = cut || pv < 0 || pv == c->ple_eos;
            ctxv[s] = cut ? c->ple_eos : ple_id(m, pv);
        }
        for (int nn = 2; nn <= c->ple_ngram && nn <= 3; nn++) {
            uint64_t mixed = (uint64_t)(uint32_t)ctxv[0] * c->ple_mult[0];
            for (int q = 1; q < nn; q++) mixed ^= (uint64_t)(uint32_t)ctxv[q] * c->ple_mult[q];
            int base = (nn - 2) * c->ple_heads_per_ngram;
            for (int g = 0; g < c->ple_heads_per_ngram; g++) {
                int h = base + g;
                uint64_t row = mixed % (uint64_t)c->ple_vocab[h] + c->ple_off[h];
                q4_mem_willneed((const uint8_t *)m->ple_table->data + (size_t)row * m->ple_row_bytes,
                                m->ple_row_bytes);
            }
        }
        prev2 = prev1; prev1 = tokens[t];
    }
}

/* ---- draft-layer context (2026-12-25) ----
 * The draft layer is a full-attention layer with its own KV, but only
 * qwen4_mtp_draft wrote it: the whole prompt and every accepted guess were
 * all-zero rows in the context it attends to. As in the reference (llama.cpp
 * common/speculative draft-mtp), row p must hold the pair (token p, trunk
 * residual of p-1) for every p. K and V depend on the layer input only, so a
 * row costs eh_proj, one hc_mix and the k/v projections - no attention, MoE
 * or head. Prefill batches fill directly; rows of small (decode/verify)
 * batches wait in mtp_pd until the next draft, so rejected guesses cost
 * nothing. Only the guess depends on this: verify output is unchanged.
 * FOLD8_MTP_FILL=0 disables. */
static void mtp_fill_rows(qwen4_model *m, int n, const int *tok, const int *pos,
                          const float *const *h) {
    q4_cfg *c = &m->c;
    q4_batch *B = &m->B;
    q4_layer *L = &m->L[c->n_layer];
    static float *ein;   /* [MTPF_ROWS*hc][2*n_embd] */
    size_t d = (size_t)c->n_embd;
    if (!ein) { ein = (float *)malloc((size_t)MTPF_ROWS * c->hc * 2 * d * sizeof(float)); if (!ein) abort(); }
    float *keep = B->res;
    double t0 = pf_now();
    for (int o = 0; o < n; o += MTPF_ROWS) {
        int T = n - o < MTPF_ROWS ? n - o : MTPF_ROWS;
        for (int t = 0; t < T; t++) {
            embed_id(m, tok[o + t], m->x);
            rmsnorm_f(m->x, (const float *)m->mtp_enorm->data, m->mtp_e_norm, c->n_embd, c->rms_eps);
            rmsnorm_f(h[o + t], (const float *)m->mtp_hnorm->data, m->mtp_h_norm, c->hc_dim, c->rms_eps);
            for (int s = 0; s < c->hc; s++) {
                float *e = ein + ((size_t)t * c->hc + s) * 2 * d;
                memcpy(e, m->mtp_e_norm, d * sizeof(float));
                memcpy(e + d, m->mtp_h_norm + (size_t)s * d, d * sizeof(float));
            }
        }
        matmul(m, m->mtp_eh_proj->type, m->mtp_eh_proj->data, 2 * d, d, ein, NULL, T * c->hc, m->mtp_fr);
        B->res = m->mtp_fr;   /* hc_mix_batch reads its input from B->res */
        hc_mix_batch(m, L->hc_attn_norm, L->hc_attn_down, L->hc_attn_up, T);
        B->res = keep;
        uint32_t ty[2] = { L->attn_k->type, L->attn_v->type };
        const void *wp[2] = { L->attn_k->data, L->attn_v->data };
        uint64_t no[2] = { (uint64_t)c->n_head_kv * c->head_dim, (uint64_t)c->n_head_kv * c->head_dim };
        float *cs[2] = { B->kbuf, B->vbuf };
        matmul_n(m, 2, ty, wp, no, cs, c->n_embd, B->mixed, T);
        kv_store_rows(m, L, pos + o, T);
        if (m->idx_on) qs_store_keys(m, L, pos + o, T, B->mixed);
    }
    mtpf_s[n > MTPF_PEND] += pf_now() - t0; mtpf_n[n > MTPF_PEND] += n;
}
/* FOLD8_MTP_FILL_CHECK=1: refill the row the draft just wrote from the same
 * inputs and compare K and V (cosine), then restore the draft's row */
static void mtp_fill_check(qwen4_model *m, int tok, int pos, const float *h) {
    q4_cfg *c = &m->c;
    size_t rs = (size_t)c->n_head_kv * m->kv_row_bytes;
    size_t off = ((size_t)m->L[c->n_layer].full_slot * c->n_ctx + (size_t)pos) * rs;
    int d = c->n_head_kv * c->head_dim;
    static double cmin = 1; static long n;
    for (int w = 0; w < 2; w++) {
        uint8_t *row = (w ? m->kv_v : m->kv_k) + off, *old = (uint8_t *)malloc(rs);
        float a[1024], b[1024];
        if (!old || d > 1024) abort();
        memcpy(old, row, rs);
        mtp_fill_rows(m, 1, &tok, &pos, &h);
        double ab = 0, aa = 0, bb = 0;
        for (int k = 0; k < c->n_head_kv; k++) {
            q4_kv_dequant_vec(m->kv_type, old + (size_t)k * m->kv_row_bytes, a + k * c->head_dim, c->head_dim);
            q4_kv_dequant_vec(m->kv_type, row + (size_t)k * m->kv_row_bytes, b + k * c->head_dim, c->head_dim);
        }
        for (int i = 0; i < d; i++) { ab += (double)a[i] * b[i]; aa += (double)a[i] * a[i]; bb += (double)b[i] * b[i]; }
        double cs = ab / sqrt(aa * bb);
        if (cs < cmin) cmin = cs;
        memcpy(row, old, rs);
        free(old);
    }
    if (++n % 50 == 0) fprintf(stderr, "[mtp-fill-check] %ld rows, min cos %.6f\n", n, cmin);
}
static void mtp_flush(qwen4_model *m, int pos_lt) {
    const float *h[MTPF_PEND];
    int n = 0;
    while (n < m->mtp_pd_n && m->mtp_pd_pos[n] < pos_lt) {   /* positions ascend */
        h[n] = m->mtp_pd + (size_t)n * m->c.hc_dim;
        n++;
    }
    if (n) mtp_fill_rows(m, n, m->mtp_pd_tok, m->mtp_pd_pos, h);
    m->mtp_pd_n = 0;     /* anything later belonged to a rejected guess */
}
/* called after every trunk forward with the residuals of its T tokens */
static void mtp_note(qwen4_model *m, const int *tokens, int T, int pos0, const float *res) {
    if (!m->mtp_ok || !m->mtp_fill || !m->B.res) return;
    size_t hd = (size_t)m->c.hc_dim;
    /* h of the token before this batch */
    const float *hp = pos0 > 0 && pos0 - 1 >= m->mtp_st_pos && pos0 - 1 < m->mtp_st_pos + m->mtp_st_n
                    ? m->mtp_st + (size_t)(pos0 - 1 - m->mtp_st_pos) * hd : NULL;
    if (m->mtp_drafted == pos0) hp = NULL;   /* the draft wrote this row itself */
    int np = 0;
    while (np < m->mtp_pd_n && m->mtp_pd_pos[np] < pos0) np++;
    m->mtp_pd_n = np;
    if (T > MTPF_MAX || np + T > MTPF_PEND) mtp_flush(m, pos0);
    if (T > MTPF_MAX) {
        int *p = (int *)malloc((size_t)T * sizeof(int));
        const float **h = (const float **)malloc((size_t)T * sizeof(*h));
        if (!p || !h) abort();
        for (int t = 0; t < T; t++) { p[t] = pos0 + t; h[t] = t ? res + (size_t)(t - 1) * hd : hp; }
        int o = hp ? 0 : 1;
        mtp_fill_rows(m, T - o, tokens + o, p + o, h + o);
        free(p); free(h);
        memcpy(m->mtp_st, res + (size_t)(T - 1) * hd, hd * sizeof(float));
        m->mtp_st_pos = pos0 + T - 1; m->mtp_st_n = 1;
    } else {
        for (int t = 0; t < T; t++) {
            const float *h = t ? res + (size_t)(t - 1) * hd : hp;
            if (!h) continue;
            int k = m->mtp_pd_n++;
            memcpy(m->mtp_pd + (size_t)k * hd, h, hd * sizeof(float));
            m->mtp_pd_tok[k] = tokens[t]; m->mtp_pd_pos[k] = pos0 + t;
        }
        memcpy(m->mtp_st, res, (size_t)T * hd * sizeof(float));
        m->mtp_st_pos = pos0; m->mtp_st_n = T;
    }
    m->mtp_drafted = -1;
}
/* callers that will draft turn this on before the prompt is evaluated */
void qwen4_mtp_context(qwen4_model *m, int on) {
    if (m) m->mtp_fill = on && m->mtp_ok && m->B.res && q4_env_flag("FOLD8_MTP_FILL", 1);
}

static void eval_batch_body(qwen4_model *m, const int *tokens, int T, int pos0,
                            int need_logits, float *ckpt);
/* int8 activations (FOLD8_KQ8_I8 / _SCOPE) only for batches T <= MAXT: the
 * per-token matvec fallbacks inside a prefill batch must use the same
 * hi/lo math as the batched kernels (m->i8_block) */
static void eval_batch(qwen4_model *m, const int *tokens, int T, int pos0,
                       int need_logits, float *ckpt) {
    int save = m->i8_block;
    m->i8_block = T > kq8_i8_maxt();
    eval_batch_body(m, tokens, T, pos0, need_logits, ckpt);
    m->i8_block = save;
}
static void eval_batch_body(qwen4_model *m, const int *tokens, int T, int pos0,
                            int need_logits, float *ckpt) {
    q4_cfg *c = &m->c;
    q4_batch *B = &m->B;
    /* post-row-0 checkpoint layout (only when ckpt != NULL): per recurrent
       layer [ssm_state, conv_state] in layer order, then ple_hist at the end
       - identical to the q4_spec_copy layout */
    size_t ck_ssm = 0, ck_conv = 0, ple_ck_off = 0, gdn_ck_off = 0;
    if (ckpt) {
        int qk_dim = c->ssm_n_group * c->ssm_state_dim;
        int v_dim = c->ssm_dt_rank * c->ssm_state_dim;
        ck_ssm = (size_t) c->ssm_dt_rank * c->ssm_state_dim * c->ssm_state_dim;
        ck_conv = (size_t) (c->ssm_conv_kernel - 1) * (size_t) (2 * qk_dim + v_dim);
        for (int il2 = 0; il2 < c->n_layer; il2++)
            if (m->L[il2].is_recr) ple_ck_off += ck_ssm + ck_conv;
    }
    mm_note(m, tokens, T, pos0);
    if (c->ple_layer > 0) ple_prefetch(m, tokens, T);
    int pf = pf_on();
    double pt = pf ? pf_now() : 0;
    uint64_t pw = pool_stat_wall_ns(); long pfl = pf ? pf_majflt() : 0;
#define PF_MARK(stage) do { if (pf) { double pn = pf_now(); pf_stage[stage] += pn - pt; pt = pn; \
        uint64_t pw2 = pool_stat_wall_ns(); pf_pool[stage] += (pw2 - pw) * 1e-9; pw = pw2; \
        long f2 = pf_majflt(); pf_flt[stage] += f2 - pfl; pfl = f2; } } while (0)
    embed_batch(m, tokens, T);
    {   /* layer-0 prefetch: no previous layer to pre-gate from, so apply
         * layer 0's router to the raw token embeddings (FOLD8_XPF_L0) */
        static int l0 = -1;
        if (l0 < 0) l0 = q4_env_flag("FOLD8_XPF_L0", 1);
        static int xmin0 = -1;
        if (xmin0 < 0) { const char *e = getenv("FOLD8_XPF_MIN_T"); xmin0 = e && *e ? atoi(e) : 4; }
        if (l0 && m->xpf && T >= xmin0 && !q4_in_verify) xpf_issue(m, 0, B->x, T);
    }
    PF_MARK(PFS_EMBED);
    for (int il = 0; il < c->n_layer; il++) {
        q4_layer *L = &m->L[il];
        if (il == c->ple_layer) hc_flush(m, T);
        if (il == c->ple_layer) ple_layer_batch(m, tokens, T, ckpt, ple_ck_off);
        PF_MARK(PFS_PLE);
        for (int t = 0; t < T && q4_res_dump_f(); t++)
            q4_res_dump(pos0 + t, il, 2, B->res + (size_t)t * c->hc_dim, c->hc_dim);
        hc_mix_batch(m, L->hc_attn_norm, L->hc_attn_down, L->hc_attn_up, T);
        for (int t = 0; t < T && q4_res_dump_f(); t++)
            q4_res_dump(pos0 + t, il, 3, B->mixed + (size_t)t * c->n_embd, c->n_embd);
        PF_MARK(PFS_HC);
        if (L->is_recr) {
            gdn_layer_batch(m, L, T, B->mixed, B->block, ckpt, gdn_ck_off);
            gdn_ck_off += ck_ssm + ck_conv;
            PF_MARK(PFS_GDN);
        }
        else { qsa_layer_batch(m, L, pos0, T, B->mixed, B->block); PF_MARK(PFS_QSA); }
        for (int t = 0; t < T && q4_res_dump_f(); t++)
            q4_res_dump(pos0 + t, il, 4, B->block + (size_t)t * c->n_embd, c->n_embd);
        hc_combine_batch(m, T);
        for (int t = 0; t < T && q4_res_dump_f(); t++)
            q4_res_dump(pos0 + t, il, 0, B->res + (size_t)t * c->hc_dim, c->hc_dim);
        hc_mix_batch(m, L->hc_ffn_norm, L->hc_ffn_down, L->hc_ffn_up, T);
        PF_MARK(PFS_HC);
        moe_ffn_batch(m, il, L, T, B->mixed, B->block);
        PF_MARK(PFS_MOE);
        hc_combine_batch(m, T);
        PF_MARK(PFS_HC);
        for (int t = 0; t < T && q4_res_dump_f(); t++)
            q4_res_dump(pos0 + t, il, 1, B->res + (size_t)t * c->hc_dim, c->hc_dim);
        if (q4_env_trace() && (il == 0 || il == c->ple_layer || il == c->n_layer - 1)) {
            const float *r = B->res + (size_t)(T - 1) * c->hc_dim;
            double s = 0;
            for (int i = 0; i < c->hc_dim; i++) s += (double)r[i] * r[i];
            fprintf(stderr, "q4 trace pos=%d layer=%d res_l2=%.6f\n", pos0 + T - 1, il, sqrt(s));
        }
    }
    hc_flush(m, T);
    if (m->xpf) xpf_demote_layer(m, c_nl_last(m));
    /* MTP: capture the HC-wide residual of the LAST token of this chunk
       (same semantics as the sequential path), before any head work. */
    if (m->mtp_ok)
        memcpy(m->mtp_h, B->res + (size_t) (T - 1) * c->hc_dim,
               (size_t) c->hc_dim * sizeof(float));
    mtp_note(m, tokens, T, pos0, B->res);
    if (!need_logits) return;
    m->mv_scope = 4; /* head section (batched prefill head) */
    hc_mix(m, m->out_hc_norm, m->out_hc_down, m->out_hc_up, NULL, NULL,
           B->res + (size_t)(T - 1) * c->hc_dim, m->hc_mixed, NULL);
    matvec(m, m->out_w->type, m->out_w->data, c->n_embd,
           (uint64_t)c->n_vocab, m->hc_mixed, m->logits);
    PF_MARK(PFS_HEAD);
#undef PF_MARK
}

/* ---------- speculative decoding (MTP verify + rollback) ---------- */

static float *qwen4_eval_seq(qwen4_model *m, const int *tokens, int T, int pos0);
static void q4_spec_copy(qwen4_model *m, int dir, float *buf);

int qwen4_spec_ok(const qwen4_model *m) {
    return m ? (m->mtp_ok && m->B.res != NULL) : 0;
}

/* Verify a draft: batched eval of [t0, t1] (T == 2) at positions [pos0,
   pos0+1]. Row 0 processes t0 and its logits go to logits_first (they
   verify t1); row 1 processes t1 and its logits go to m->logits (the free
   token when t1 verifies). m->mtp_h gets the row-1 residual, m->mtp_h0 the
   row-0 residual. GDN/PLE state has advanced over both rows: call
   qwen4_spec_rollback() when the draft is rejected. KV rows self-heal (the
   next batch overwrites them at the same positions). */
void qwen4_eval_verify(qwen4_model *m, const int *tokens, int T, int pos0,
                       float *logits_first) {
    q4_cfg *c = &m->c;
    q4_batch *B = &m->B;
    if (!qwen4_spec_ok(m) || !tokens || T < 1 || !logits_first) return;
    /* isolation mode: two sequential single-token forwards instead of the
       batched path (FOLD8_MTP_VERIFY_SEQ=1) */
    if (getenv("FOLD8_MTP_VERIFY_SEQ")) {
        qwen4_eval_seq(m, tokens, 1, pos0);
        memcpy(logits_first, m->logits, (size_t) c->n_vocab * sizeof(float));
        memcpy(m->mtp_h0, m->mtp_h, (size_t) c->hc_dim * sizeof(float));
        q4_spec_copy(m, 0, m->spec_snap2);   /* post-row-0 checkpoint */
        qwen4_eval_seq(m, tokens + 1, 1, pos0 + 1);
        return;
    }
    { static int pf_reset = 0;   /* profile verify only: drop prefill time */
      if (!pf_reset && pf_on()) { memset(pf_stage, 0, sizeof(pf_stage)); memset(pf_sec, 0, sizeof(pf_sec)); memset(pf_macs, 0, sizeof(pf_macs)); memset(pf_calls, 0, sizeof(pf_calls)); memset(pf_pool, 0, sizeof(pf_pool)); memset(pf_shape, 0, sizeof(pf_shape)); memset(pf_flt, 0, sizeof(pf_flt)); pf_reset = 1; } }
    static int head2 = -1;
    if (head2 < 0) head2 = q4_env_flag("FOLD8_MTP_HEAD2", 1);
    static float *hl2 = NULL, *hx2 = NULL;
    if (head2 && T == 2 && !hl2) {
        hl2 = (float *) malloc(sizeof(float) * 2 * (size_t) c->n_vocab);
        hx2 = (float *) malloc(sizeof(float) * 2 * (size_t) c->n_embd);
        if (!hl2 || !hx2) { free(hl2); free(hx2); hl2 = hx2 = NULL; head2 = 0; }
    }
    if (head2 && T == 2) {
        /* both rows' heads in one T=2 matmul: the 248k-row head streams once */
        eval_batch(m, tokens, T, pos0, 0, m->spec_snap2);
        if (m->mtp_h0)
            memcpy(m->mtp_h0, B->res, (size_t) c->hc_dim * sizeof(float));
        double pt = pf_on() ? pf_now() : 0;
        m->mv_scope = 4;
        for (int t = 0; t < 2; t++) {
            hc_mix(m, m->out_hc_norm, m->out_hc_down, m->out_hc_up, NULL, NULL,
                   B->res + (size_t) t * c->hc_dim, m->hc_mixed, NULL);
            memcpy(hx2 + (size_t) t * c->n_embd, m->hc_mixed, (size_t) c->n_embd * sizeof(float));
        }
        matmul(m, m->out_w->type, m->out_w->data, c->n_embd, (uint64_t) c->n_vocab,
               hx2, NULL, 2, hl2);
        memcpy(logits_first, hl2, (size_t) c->n_vocab * sizeof(float));
        memcpy(m->logits, hl2 + c->n_vocab, (size_t) c->n_vocab * sizeof(float));
        if (pf_on()) pf_stage[PFS_HEAD] += pf_now() - pt;
        return;
    }
    /* T=3 (two chained drafts): checkpoint after rows 0 and 1 */
    m->spec_ck_rows = (T >= 3) ? 2 : 1;
    eval_batch(m, tokens, T, pos0, 1, m->spec_snap2);
    m->spec_ck_rows = 1;
    if (m->mtp_h0)
        memcpy(m->mtp_h0, B->res, (size_t) c->hc_dim * sizeof(float));
    if (T >= 3 && m->mtp_h1)
        memcpy(m->mtp_h1, B->res + (size_t) c->hc_dim, (size_t) c->hc_dim * sizeof(float));
    hc_mix(m, m->out_hc_norm, m->out_hc_down, m->out_hc_up, NULL, NULL,
           B->res, m->hc_mixed, NULL);
    matvec(m, m->out_w->type, m->out_w->data, c->n_embd,
           (uint64_t) c->n_vocab, m->hc_mixed, logits_first);
}

/* FOLD8_MTP_K: verify T = 1 + guesses rows in one batch, checkpointing the
 * state after every row but the last; out = [T][n_vocab] logits. */
int qwen4_eval_verify_k(qwen4_model *m, const int *tokens, int T, int pos0, float *out) {
    q4_cfg *c = &m->c;
    q4_batch *B = &m->B;
    static float *hx = NULL;
    if (!hx) hx = (float *) malloc(sizeof(float) * 5 * (size_t) c->n_embd);
    if (!qwen4_spec_ok(m) || !hx || T < 1 || T > 5 || T - 1 > m->spec_ck_cap) return -1;
    if (T == 1) {   /* no guess worth checking: plain forward */
        qwen4_eval_seq(m, tokens, 1, pos0);
        memcpy(out, m->logits, (size_t) c->n_vocab * sizeof(float));
        return 0;
    }
    m->spec_ck_rows = T - 1;
    q4_in_verify = 1;
    eval_batch(m, tokens, T, pos0, 0, m->spec_snap2);
    m->spec_ck_rows = 1;
    m->mv_scope = 4;
    for (int t = 0; t < T; t++) {
        hc_mix(m, m->out_hc_norm, m->out_hc_down, m->out_hc_up, NULL, NULL,
               B->res + (size_t) t * c->hc_dim, m->hc_mixed, NULL);
        memcpy(hx + (size_t) t * c->n_embd, m->hc_mixed, (size_t) c->n_embd * sizeof(float));
    }
    matmul(m, m->out_w->type, m->out_w->data, c->n_embd, (uint64_t) c->n_vocab, hx, NULL, T, out);
    q4_in_verify = 0;
    return 0;
}
/* rows 0..r of the last verify_k batch are real, kept tokens; undo the rest */
void qwen4_spec_reject_k(qwen4_model *m, const int *tokens, int r) {
    q4_spec_copy(m, 1, m->spec_snap2 + (size_t) r * m->spec_ck_stride);
    m->prev1 = tokens[r];
    m->prev2 = r > 0 ? tokens[r - 1] : m->spec_prev1;
    memcpy(m->mtp_h, m->B.res + (size_t) r * m->c.hc_dim, (size_t) m->c.hc_dim * sizeof(float));
}

/* After a rejection: make the row-0 residual (h of the last *emitted* token)
   the draft input for the next cycle. */
void qwen4_mtp_use_h0(qwen4_model *m) {
    if (m && m->mtp_ok && m->mtp_h && m->mtp_h0)
        memcpy(m->mtp_h, m->mtp_h0, (size_t) m->c.hc_dim * sizeof(float));
}

/* Snapshot / restore the state a batched verify advances: per-recurrent-layer
   GDN ssm+conv states and the PLE conv history. dir=0: state -> buf
   (snapshot); dir=1: buf -> state (restore). */
static void q4_spec_copy(qwen4_model *m, int dir, float *buf) {
    q4_cfg *c = &m->c;
    gdn_sync_all(m);
    size_t ssm_elems = (size_t) c->ssm_dt_rank * c->ssm_state_dim * c->ssm_state_dim;
    int qk_dim = c->ssm_n_group * c->ssm_state_dim;
    int v_dim = c->ssm_dt_rank * c->ssm_state_dim;
    size_t conv_elems = (size_t) (c->ssm_conv_kernel - 1) * (size_t) (2 * qk_dim + v_dim);
    float *p = buf;
    for (int il = 0; il < c->n_layer; il++) {
        if (!m->L[il].is_recr) continue;
        if (dir == 0) {
            memcpy(p, m->L[il].ssm_state, ssm_elems * sizeof(float));
            memcpy(p + ssm_elems, m->L[il].conv_state, conv_elems * sizeof(float));
        } else {
            memcpy(m->L[il].ssm_state, p, ssm_elems * sizeof(float));
            memcpy(m->L[il].conv_state, p + ssm_elems, conv_elems * sizeof(float));
        }
        p += ssm_elems + conv_elems;
    }
    size_t ph = (size_t) (c->ple_conv_kernel - 1) * c->ple_ngram * c->hc_dim;
    if (dir == 0) memcpy(p, m->ple_hist, ph * sizeof(float));
    else          memcpy(m->ple_hist, p, ph * sizeof(float));
}

/* ---- resumable checkpoint (2026-12-25) ----
 * State after the first `pos` tokens of the current sequence. KV rows and
 * pooled index keys below pos are only ever appended to, so just the
 * recurrent state, the n-gram context, the draft context edge, the open
 * index block and the logits are copied (~70 MB). Valid until qwen4_reset
 * or until a sequence that differs below pos is evaluated: the caller tracks
 * the token ids. */
size_t qwen4_state(qwen4_model *m, int dir, int pos, void *buf) {
    if (!m || !m->mtp_ok || !m->spec_ck_stride || pos < 1) return 0;
    const q4_cfg *c = &m->c; st_io o = { dir, buf, 0 }; const size_t hb = (size_t)c->hc_dim * sizeof(float);
    if (dir == ST_SAVE && m->mtp_fill) mtp_flush(m, pos);   /* rows still waiting for a draft */
    st_copy(&o, &m->prev1, sizeof(int)); st_copy(&o, &m->prev2, sizeof(int));
    if (dir != ST_SIZE) q4_spec_copy(m, dir == ST_LOAD, (float *)(o.p + o.n));
    o.n += m->spec_ck_stride * sizeof(float);
    st_copy(&o, m->mtp_h, hb); st_copy(&o, m->logits, (size_t)c->n_vocab * sizeof(float));
    /* raw keys of the index block that is still open: room for QS_KP - 1 rows per layer */
    if (m->idx_on) for (int s = 0; s < m->n_full; s++) for (int k = 0, b = pos / QS_KP * QS_KP; k < QS_KP - 1; k++) {
        const size_t d = (size_t)m->idx_d; float none[256] = { 0 };
        st_copy(&o, b + k < pos ? m->idx_raw + ((size_t)s * QS_RING + (size_t)((b + k) % QS_RING)) * d : none, d * sizeof(float));
    }
    if (m->rcache) st_copy(&o, m->rcache->L, (size_t)m->rcache->n_layer * sizeof(rc_layer));
    if (dir == ST_LOAD) {
        for (int il = 0; il < c->n_layer; il++) m->L[il].ngl_zero = 0;
        m->mtp_pd_n = 0; m->mtp_drafted = -1;
        memcpy(m->mtp_st, m->mtp_h, hb);
        m->mtp_st_pos = pos - 1; m->mtp_st_n = 1;
        if (m->kv_hi < pos) m->kv_hi = pos;
    }
    return o.n;
}
size_t qwen4_rows(qwen4_model *m, int dir, int from, int to, void *buf) {
    const size_t row = (size_t)m->c.n_head_kv * m->kv_row_bytes, n = to > from ? (size_t)(to - from) : 0, d = (size_t)m->idx_d; st_io o = { dir, buf, 0 };
    for (int s = 0; s < m->n_full; s++) {
        const size_t at = ((size_t)s * m->c.n_ctx + (size_t)from) * row;
        st_copy(&o, m->kv_k + at, n * row); st_copy(&o, m->kv_v + at, n * row);
        if (m->idx_on && to > from) st_copy(&o, m->idx_pool + ((size_t)s * (m->c.n_ctx / QS_KP + 1) + (size_t)(from / QS_KP)) * d, (size_t)((to + QS_KP - 1) / QS_KP - from / QS_KP) * d * sizeof(float));
    }
    return o.n;
}
size_t qwen4_cache_shrink(qwen4_model *m, size_t release_bytes) {
    if (!m || !m->ecache) return 0;
    expert_cache_stats st;
    expert_cache_stats_get(m->ecache, &st);
    const size_t floor_b = 256ULL << 20;
    size_t target = st.budget;
    if (release_bytes && target > floor_b)
        target = target - floor_b > release_bytes ? target - release_bytes : floor_b;
    size_t freed = expert_cache_shrink(m->ecache, target);
    if (freed) fprintf(stderr, "qwen4: memory pressure, shrank expert cache to %.0f MB (released %.0f MB)\n",
                       (double)target / 1048576.0, (double)freed / 1048576.0);
    return freed;
}
struct pool *qwen4_pool(qwen4_model *m) { return m ? m->pool : NULL; }

/* FOLD8_MTP_REPROCESS=1 selects the legacy rejection path (rollback to the
   pre-batch state + one sequential re-forward of row 0). Default rejection
   restores the post-row-0 checkpoint taken inside the verify batch. */
static int q4_mtp_reprocess_env(void) {
    static int v = -1;
    if (v < 0) {
        const char *s = getenv("FOLD8_MTP_REPROCESS");
        v = (s && *s && strcmp(s, "0") != 0) ? 1 : 0;
    }
    return v;
}

int qwen4_spec_snapshot(qwen4_model *m) {
    if (!m || !m->spec_snap) return -1;
    /* ple_layer_batch rewrites the n-gram context at the end of every batch;
       a rejected draft must not leave the rejected token in it */
    m->spec_prev1 = m->prev1;
    m->spec_prev2 = m->prev2;
    if (m->rcache && m->rcache_snap) rc_copy(m->rcache_snap, m->rcache);
    if (q4_mtp_reprocess_env())
        q4_spec_copy(m, 0, m->spec_snap);   /* pre-batch state for the legacy path */
    return 0;
}

void qwen4_spec_rollback(qwen4_model *m) {
    if (!m || !m->spec_snap) return;
    q4_spec_copy(m, 1, m->spec_snap);
    m->prev1 = m->spec_prev1;
    m->prev2 = m->spec_prev2;
    if (m->rcache && m->rcache_snap) rc_copy(m->rcache, m->rcache_snap);
}

/* Default rejection: restore the post-row-0 checkpoint (row 0 was a real,
   kept token; only row 1 is undone), set the PLE context to what it would
   be after row 0, and make the row-0 residual the draft h. */
void qwen4_spec_reject(qwen4_model *m, int row0_tok) {
    if (!m || !m->spec_snap2) return;
    q4_spec_copy(m, 1, m->spec_snap2);
    m->prev1 = row0_tok;
    m->prev2 = m->spec_prev1;
    if (m->rcache && m->rcache_snap0) rc_copy(m->rcache, m->rcache_snap0);
    qwen4_mtp_use_h0(m);
}

/* T=3 verify, row 0 accepted: logits of row 1 from its saved residual
   (B->res row 1 is intact until the next batch). */
void qwen4_verify_row1_logits(qwen4_model *m, float *out) {
    q4_cfg *c = &m->c;
    hc_mix(m, m->out_hc_norm, m->out_hc_down, m->out_hc_up, NULL, NULL,
           m->B.res + (size_t) c->hc_dim, m->hc_mixed, NULL);
    matvec(m, m->out_w->type, m->out_w->data, c->n_embd,
           (uint64_t) c->n_vocab, m->hc_mixed, out);
}

/* T=3 verify, rejection at row 1 (rows 0 and 1 are real, kept tokens):
   restore the post-row-1 checkpoint, PLE context (prev1 = row-1 token,
   prev2 = row-0 token), and make the row-1 residual the draft h. */
void qwen4_spec_reject_row1(qwen4_model *m, int row0_tok, int row1_tok) {
    if (!m || !m->spec_snap2) return;
    q4_spec_copy(m, 1, m->spec_snap2 + m->spec_ck_stride);
    m->prev1 = row1_tok;
    m->prev2 = row0_tok;
    if (m->mtp_ok && m->mtp_h && m->mtp_h1)
        memcpy(m->mtp_h, m->mtp_h1, (size_t) m->c.hc_dim * sizeof(float));
}

/* After a rejection: reprocess the kept row-0 token sequentially so the
   state carries its (real) progression; also re-captures mtp_h as the
   row-0 residual. Must be called after qwen4_spec_rollback. */
void qwen4_spec_reprocess_row0(qwen4_model *m, int tok, int pos) {
    if (!m) return;
    qwen4_eval_seq(m, &tok, 1, pos);
}

/* Debug: double-precision sum of every state cell a verify batch advances
   (GDN ssm/conv states + PLE history). Used by --mtp debug traces to prove
   snapshot/rollback restores the state bit-exactly. */
double qwen4_spec_state_sum(const qwen4_model *m) {
    if (!m) return 0;
    gdn_sync_all((qwen4_model *)m);
    const q4_cfg *c = &m->c;
    double s = 0;
    for (int il = 0; il < c->n_layer; il++) {
        if (!m->L[il].is_recr) continue;
        size_t se = (size_t) c->ssm_dt_rank * c->ssm_state_dim * c->ssm_state_dim;
        for (size_t i = 0; i < se; i++) s += (double) m->L[il].ssm_state[i];
        int qk = c->ssm_n_group * c->ssm_state_dim;
        int vd = c->ssm_dt_rank * c->ssm_state_dim;
        size_t ce = (size_t) (c->ssm_conv_kernel - 1) * (size_t) (2 * qk + vd);
        for (size_t i = 0; i < ce; i++) s += (double) m->L[il].conv_state[i];
    }
    size_t ph = (size_t) (c->ple_conv_kernel - 1) * c->ple_ngram * c->hc_dim;
    for (size_t i = 0; i < ph; i++) s += (double) m->ple_hist[i];
    return s;
}

/* ---------- forward ---------- */

static void embed_token(qwen4_model *m, int tok) {
    embed_id(m, tok, m->x);
    for (int s = 0; s < m->c.hc; s++)
        memcpy(m->res + (size_t)s * m->c.n_embd, m->x, (size_t)m->c.n_embd * sizeof(float));
}

/* DFlash2 target taps (2026-12-23, shadow experiment): the HC stream mean
 * of the listed layers' inputs (before PLE), as llama.cpp's qwen4exp
 * hc_stream_mean, written to buf[k * n_embd] by each sequential forward. */
static int df2_ntap, df2_layer[8];
static float *df2_buf;
void qwen4_set_taps(qwen4_model *m, const int *layers, int n, float *buf) {
    (void)m;
    df2_ntap = n > 8 ? 8 : n;
    for (int k = 0; k < df2_ntap; k++) df2_layer[k] = layers[k];
    df2_buf = buf;
}
void qwen4_embed_row(qwen4_model *m, int tok, float *out) {
    size_t rb = q4_row_bytes(m->tok_embd->type, m->c.n_embd);
    q4_dequant_row(m->tok_embd->type, (const uint8_t *)m->tok_embd->data + (size_t)tok * rb,
                   out, (uint64_t)m->c.n_embd);
}
void qwen4_head_logits(qwen4_model *m, const float *x, float *logits) {
    m->mv_scope = 4;
    matvec(m, m->out_w->type, m->out_w->data, m->c.n_embd, (uint64_t)m->c.n_vocab, x, logits);
}
static void df2_tap(qwen4_model *m, int il) {
    for (int k = 0; k < df2_ntap; k++) {
        if (df2_layer[k] != il) continue;
        int E = m->c.n_embd, H = m->c.hc;
        float *o = df2_buf + (size_t)k * E;
        for (int i = 0; i < E; i++) {
            float a = 0;
            for (int s2 = 0; s2 < H; s2++) a += m->res[(size_t)s2 * E + i];
            o[i] = a / (float)H;
        }
    }
}

static float *qwen4_eval_seq(qwen4_model *m, const int *tokens, int T, int pos0) {
    q4_cfg *c = &m->c;
    int timed = m->exp_trace;
    uint64_t f0 = 0, p0 = 0;
    if (timed && !m->dbg_tel0_set && m->t_fwd == 0 && m->ecache) {
        /* Step-1 decode-only attribution baseline: warmup + prefill expert
         * traffic (cache lookups, O_DIRECT staging reads, inserts) must not
         * leak into the per-decode-forward MoE decomposition. */
        for (int i = 0; i < TELEM_COUNTER_COUNT; i++)
            m->dbg_tel0[i] = telemetry_get((telemetry_counter)i);
        for (int i = 0; i < TELEM_TIMER_COUNT; i++)
            m->dbg_tel0_t[i] = telemetry_timer_get((telemetry_timer)i);
        m->dbg_afio0_reads = m->expert_io ? afio_reads(m->expert_io) : 0;
        m->dbg_afio0_bytes = m->expert_io ? afio_bytes_read(m->expert_io) : 0;
        m->dbg_tel0_set = 1;
        if (getenv("FOLD8_EC_DUMP")) expert_cache_debug_dump(m->ecache, "decode-start");
    }
    mm_note(m, tokens, T, pos0);
    if (c->ple_layer > 0 && T == 1) ple_prefetch(m, tokens, 1);
    for (int ti = 0; ti < T; ti++) {
        int tok = tokens[ti];
        int pos = pos0 + ti;
        if (pos < 0 || pos >= c->n_ctx) {
            fprintf(stderr, "qwen4: position %d out of range (ctx %d)\n", pos, c->n_ctx);
            return m->logits;
        }
        uint64_t io_prev = 0, io_now = 0;
        if (timed) { f0 = q4_now_ns(); p0 = q4_now_ns(); io_prev = q4_io_read_bytes(); }
        embed_token(m, tok);
        if (timed) {
            m->t_embed_ns += q4_now_ns() - p0;
            io_now = q4_io_read_bytes();
            m->prof_io[0] += io_now - io_prev;
            io_prev = io_now;
        }

        for (int il = 0; il < c->n_layer; il++) {
            q4_layer *L = &m->L[il];
            if (timed) p0 = q4_now_ns();
            m->mv_scope = 2; /* attn/GDN-SSM section (KQ8 scope diagnostics) */
            if (df2_ntap) df2_tap(m, il);
            if (il == c->ple_layer) ple_layer(m, tok);

            q4_res_dump(pos, il, 2, m->res, c->hc_dim);
            hc_mix(m, L->hc_attn_norm, L->hc_attn_down, L->hc_attn_up,
                   L->gq_hc_attn_down, L->gq_hc_attn_up,
                   m->res, m->hc_mixed, m->inject);
            q4_res_dump(pos, il, 3, m->hc_mixed, c->n_embd);
            if (L->is_recr) {
                gdn_layer(m, L, m->hc_mixed, m->block_out);
            } else {
                qsa_layer(m, L, pos, m->hc_mixed, m->block_out);
            }
            q4_res_dump(pos, il, 4, m->block_out, c->n_embd);
            hc_combine(m, m->block_out, m->inject);
            q4_res_dump(pos, il, 0, m->res, c->hc_dim);
            if (timed) {
                m->t_attn_ns += q4_now_ns() - p0;
                io_now = q4_io_read_bytes();
                m->prof_io[1] += io_now - io_prev;
                io_prev = io_now;
            }

            if (timed) p0 = q4_now_ns();
            m->mv_scope = 1; /* FFN/shared section */
            hc_mix(m, L->hc_ffn_norm, L->hc_ffn_down, L->hc_ffn_up, NULL, NULL,
                   m->res, m->hc_mixed, m->inject);
            uint64_t h0 = timed ? q4_now_ns() : 0;
            moe_ffn(m, il, L, m->hc_mixed, m->block_out);
            uint64_t h1 = timed ? q4_now_ns() : 0;
            hc_combine(m, m->block_out, m->inject);
            q4_res_dump(pos, il, 1, m->res, c->hc_dim);
            if (timed) {
                m->dbg_hc_ffn_ns += (h0 - p0) + (q4_now_ns() - h1);
                m->t_moe_ns += q4_now_ns() - p0;
                io_now = q4_io_read_bytes();
                m->prof_io[2] += io_now - io_prev;
                io_prev = io_now;
            }

            if (q4_env_trace() && (il == 0 || il == c->ple_layer || il == c->n_layer - 1)) {
                double s = 0;
                for (int i = 0; i < c->hc_dim; i++) s += (double)m->res[i] * m->res[i];
                fprintf(stderr, "q4 trace pos=%d layer=%d res_l2=%.6f\n", pos, il, sqrt(s));
            }
        }

        /* MTP: capture the HC-wide residual after the last layer, before the
           output mixer (llama.cpp t_h_nextn). This is the h of the first
           draft step. */
        if (m->mtp_ok)
            memcpy(m->mtp_h, m->res, (size_t)c->hc_dim * sizeof(float));
        mtp_note(m, &tok, 1, pos, m->res);

        if (timed) p0 = q4_now_ns();
        m->mv_scope = 4; /* head section */
        hc_mix(m, m->out_hc_norm, m->out_hc_down, m->out_hc_up, NULL, NULL,
               m->res, m->hc_mixed, NULL);
        if (m->gpu && !m->gpu_failed) {
            if (gpu_head_matvec(m->gpu, m->hc_mixed, m->logits) != 0) {
                if (gpu_strict()) {
                    fprintf(stderr, "gpu-strict: output head %s matvec failed; refusing CPU fallback\n",
                            q4_type_name(m->out_w->type));
                    exit(1);
                }
                fprintf(stderr, "qwen4: GPU output head matvec failed, continuing on CPU\n");
                m->gpu_failed = 1;
            }
        }
        if (!m->gpu || m->gpu_failed) {
            matvec(m, m->out_w->type, m->out_w->data, c->n_embd,
                   (uint64_t)c->n_vocab, m->hc_mixed, m->logits);
        }
        if (timed) {
            m->t_head_ns += q4_now_ns() - p0;
            m->t_total_ns += q4_now_ns() - f0;
            io_now = q4_io_read_bytes();
            m->prof_io[3] += io_now - io_prev;
            m->t_fwd++;
        }

        m->prev2 = m->prev1;
        m->prev1 = tok;
    }
    return m->logits;
}

/* tokens per batch: 2048 when the NPU computes and there is memory for it (~0.5 GB more until the prompt is read) */
static int prefill_lim(qwen4_model *m, int T) {
    static int set = -1;
    if (set < 0) set = getenv("FOLD8_Q4_PREFILL_B") != NULL;
    if (set || m->batch_cap <= 1024 || T <= 1024) return m->batch_cap;
    long kb = 0;
    FILE *f = fopen("/proc/meminfo", "r"); char l[128];
    while (f && fgets(l, sizeof l, f)) if (sscanf(l, "MemAvailable: %ld", &kb) == 1) break;
    if (f) fclose(f);
    return npu_mm_mint() > 0 && gdn_npu_on() && gdn_npu_setup(m) && npu_mm_ready() && kb / 1024 >= 1800 ? m->batch_cap : 1024;
}

/* Batched prefill for T > 1, chunked to the workspace capacity; T == 1
   decode and any disabled configuration keep the sequential path. */
float *qwen4_eval(qwen4_model *m, const int *tokens, int T, int pos0) {
    if (!m || !tokens || T <= 0) return m ? m->logits : NULL;
    if (!m->batch_ok || m->batch_cap <= 1 || T <= 1)
        return qwen4_eval_seq(m, tokens, T, pos0);
    int off = 0;
    const int lim = prefill_lim(m, T);
    while (off < T) {
        int B = T - off;
        if (B > lim) B = lim;
        if (B == 1)
            qwen4_eval_seq(m, tokens + off, 1, pos0 + off);
        else
            eval_batch(m, tokens + off, B, pos0 + off, off + B == T, NULL);
        off += B;
    }
    if (T >= 256) batch_release(m);
    return m->logits;
}

/* ---------- sampler ---------- */

static inline uint64_t rng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ULL;
}

/* next-token distribution after rep-pen, temperature, top-k and top-p: ids
 * and unnormalized weights in descending order, *mass = their sum. Greedy
 * gives one entry. Overwrites logits. */
int qwen4_dist(qwen4_model *m, float *logits, const sampler *s, const int *recent, int n_recent,
               int *ids, float *w, float *mass) {
    if (!m || !logits || !ids || !w || !mass) return 0;
    const int V = m->c.n_vocab;
    if (V <= 0) { *mass = 0; return 0; }
    if (n_recent > 0 && !recent) n_recent = 0;
    /* Invalid numeric options must not turn a logit into NaN or leave the
     * candidate heap empty.  Treat them as no penalty, as elsewhere in the
     * engine invalid sampling options fall back to a safe distribution. */
    const float rep_pen = isfinite(s->rep_pen) && s->rep_pen > 0.0f ? s->rep_pen : 1.0f;
    if (rep_pen != 1.0f) {
        uint64_t *seen = (uint64_t *)calloc((size_t)V / 64 + 1, 8);
        if (!seen) abort();
        for (int i = 0; i < n_recent; i++) {
            int id = recent[i];
            if (id < 0 || id >= V || (seen[id >> 6] >> (id & 63) & 1)) continue;
            seen[id >> 6] |= 1ull << (id & 63);   /* once per distinct token */
            if (logits[id] > 0) logits[id] /= rep_pen;
            else logits[id] *= rep_pen;
        }
        free(seen);
    }
    int best = 0;
    for (int i = 1; i < V; i++)
        if (isnan(logits[best]) || logits[i] > logits[best]) best = i;
    const int greedy = s->temp <= 0.0f || !isfinite(s->temp);
    if (greedy) { ids[0] = best; w[0] = 1.0f; *mass = 1.0f; return 1; }
    const float mx = logits[best];
    /* Infinite or all-NaN logits have no meaningful softmax.  A one-hot
     * fallback is deterministic and, importantly, keeps sample() in bounds. */
    if (!isfinite(mx)) { ids[0] = best; w[0] = 1.0f; *mass = 1.0f; return 1; }
    const float invt = 1.0f / s->temp;
    /* more than 24 nats below the top: together < V * e^-24 = 1e-5 of the
     * top token's own weight, so they are dropped before the exp */
    const float cut = mx - 24.0f * s->temp;
    int k = s->top_k;
    if (k <= 0 || k > Q4_DIST_MAX) k = Q4_DIST_MAX;
    int hs = 0;           /* w[0..hs) is a min-heap */
    float sum = 0.0f;
    for (int v = 0; v < V; v++) {
        if (!(logits[v] >= cut)) continue;
        float val = expf((logits[v] - mx) * invt);
        sum += val;
        int i;
        if (hs < k) {
            i = hs++;
            while (i > 0 && w[(i - 1) / 2] > val) { w[i] = w[(i - 1) / 2]; ids[i] = ids[(i - 1) / 2]; i = (i - 1) / 2; }
        } else if (val > w[0]) {
            i = 0;
            for (;;) {
                int c = 2 * i + 1;
                if (c >= hs) break;
                if (c + 1 < hs && w[c + 1] < w[c]) c++;
                if (w[c] >= val) break;
                w[i] = w[c]; ids[i] = ids[c]; i = c;
            }
        } else continue;
        w[i] = val; ids[i] = v;
    }
    if (hs == 0 || !(sum > 0.0f) || !isfinite(sum)) {
        ids[0] = best; w[0] = 1.0f; *mass = 1.0f; return 1;
    }
    for (int i = 1; i < hs; i++) {   /* descending; ties by id */
        float tv = w[i]; int ti = ids[i], q = i;
        while (q > 0 && (w[q - 1] < tv || (w[q - 1] == tv && ids[q - 1] > ti))) { w[q] = w[q - 1]; ids[q] = ids[q - 1]; q--; }
        w[q] = tv; ids[q] = ti;
    }
    float cum = 0.0f;
    int last = hs;
    for (int i = 0; i < hs; i++) {
        cum += w[i];
        if (cum / sum >= s->top_p) { last = i + 1; break; }
    }
    *mass = cum;
    return last;
}

int qwen4_sample(qwen4_model *m, float *logits, sampler *s, const int *recent, int n_recent) {
    static __thread int ids[Q4_DIST_MAX];
    static __thread float w[Q4_DIST_MAX];
    float cum;
    int last = qwen4_dist(m, logits, s, recent, n_recent, ids, w, &cum);
    if (last <= 0) return 0;
    if (s->temp <= 0.0f || !isfinite(s->temp)) return ids[0];
    if (!(cum > 0.0f) || !isfinite(cum)) return ids[0];
    float r = (float)((rng_next(&s->rng) >> 11) * (1.0 / 9007199254740992.0)) * cum;
    for (int i = 0; i < last; i++) {
        if (r < w[i]) return ids[i];
        r -= w[i];
    }
    return ids[last - 1];
}

int q4_is_model(const char *path) {
    char arch[64];
    if (gguf_peek_arch(path, arch, sizeof(arch)) != 0) return 0;
    return strcmp(arch, "qwen4exp") == 0;
}
