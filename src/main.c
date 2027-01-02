#define _GNU_SOURCE
#include "ink2.h"
#include "dory.h"
#include "gemma.h"
#include "media.h"
#include <glob.h>
#include <ctype.h>
#include <errno.h>
#include "model.h"
#include "qmat.h"
#include "qwen4.h"
#include "server.h"
#include "state.h"
#include "gpu.h"
#include "gx.h"
#include "npu.h"
#include "cpu_gov.h"
#include <stdio.h>
#include <sys/stat.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sched.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int default_threads(void) {
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        int n = CPU_COUNT(&set);
        /* Cap the default at 6: measured -t 6/7/8 are within thermal noise of
           each other (README 2026-12-21) and all beat -t 5; 6 leaves two
           cores for the OS and the async I/O threads. */
        if (n > 6) n = 6;
        if (n > 0) return n;
    }
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 6) n = 6;
    return n > 0 ? (int)n : 4;
}

static double rss_mb(void) {
    FILE *f = fopen("/proc/self/statm", "r");
    long total = 0, res = 0;
    if (f) { if (fscanf(f, "%ld %ld", &total, &res) != 2) res = 0; fclose(f); }
    return (double)res * (double)sysconf(_SC_PAGESIZE) / 1048576.0;
}

static char *read_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    if (fseek(f, 0, SEEK_END) != 0) { perror(path); fclose(f); return NULL; }
    long n = ftell(f);
    if (n < 0 || n > (256L << 20)) { fprintf(stderr, "%s: unreadable or too large\n", path); fclose(f); return NULL; }
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    if (n > 0 && fread(buf, 1, (size_t)n, f) != (size_t)n) { fclose(f); free(buf); return NULL; }
    buf[n] = 0;
    fclose(f);
    return buf;
}

static int parse_double_value(const char *s, double *out) {
    if (!s || !out) return -1;
    char *end = NULL;
    errno = 0;
    const double v = strtod(s, &end);
    if (end == s || errno == ERANGE || !isfinite(v)) return -1;
    while (isspace((unsigned char)*end)) end++;
    if (*end) return -1;
    *out = v;
    return 0;
}
static int option_double(const char *name, const char *value, double *out) {
    if (parse_double_value(value, out) == 0) return 0;
    fprintf(stderr, "invalid %s: %s\n", name, value ? value : "");
    return -1;
}
static int option_float(const char *name, const char *value, float *out) {
    double v;
    if (parse_double_value(value, &v) != 0) {
        fprintf(stderr, "invalid %s: %s\n", name, value ? value : "");
        return -1;
    }
    const float f = (float)v;
    /* Do not let a finite double become infinity (or a positive value become
     * zero) when the sampler stores it as a float. */
    if (!isfinite(f) || (v != 0.0 && f == 0.0)) {
        fprintf(stderr, "invalid %s: %s\n", name, value ? value : "");
        return -1;
    }
    *out = f;
    return 0;
}
/* 1 = set and valid, 0 = unset, -1 = invalid (the destination is unchanged). */
static int env_double(const char *name, double *out) {
    const char *v = getenv(name);
    if (!v || !*v) return 0;
    if (parse_double_value(v, out) != 0) {
        fprintf(stderr, "invalid %s: %s; using default\n", name, v);
        return -1;
    }
    return 1;
}

static int option_nonneg_double(const char *name, const char *value, double *out) {
    double v;
    if (parse_double_value(value, &v) != 0 || v < 0.0) {
        fprintf(stderr, "invalid %s: %s\n", name, value ? value : "");
        return -1;
    }
    *out = v;
    return 0;
}
static int env_nonneg_double(const char *name, double *out) {
    const char *v = getenv(name);
    if (!v || !*v) return 0;
    double x;
    if (parse_double_value(v, &x) != 0 || x < 0.0) {
        fprintf(stderr, "invalid %s: %s; using default\n", name, v);
        return -1;
    }
    *out = x;
    return 1;
}

static int option_int_range(const char *name, const char *value, int lo, int hi, int *out) {
    if (!value || !*value) { fprintf(stderr, "invalid %s: \n", name); return -1; }
    char *end = NULL;
    errno = 0;
    long v = strtol(value, &end, 10);
    while (end && isspace((unsigned char)*end)) end++;
    if (end == value || errno == ERANGE || (end && *end) || v < lo || v > hi) {
        fprintf(stderr, "invalid %s: %s (expected %d..%d)\n", name, value, lo, hi);
        return -1;
    }
    *out = (int)v;
    return 0;
}

typedef struct {
    const char *model, *prompt, *prompt_file, *system, *engram, *dump_logits;
    int loops, last_loop_kv;                                  /* Dory 2.0 */
    const char *image[16], *audio[16]; int n_image, n_audio; media_opts media;
    const char *tf_logits;
    int n_predict, ctx, threads, batch;
    float temp, top_p, rep_pen;
    int top_k;
    uint64_t seed;
    int raw, think, bench, bench_pp, bench_tg, info, dump_tokens, warmup, top_logits, gpu, gpu_strict;
    int tune_auto;
    int npu;
    int mtp_probe;
    int mtp_spec;
    int no_mtp_spec;
    int mtp_spec_auto;
    int chat, n_predict_set;
    int serve, port;
    const char *host, *kv_type, *model_name, *cache_dir;
    int cache_mb;
    double threads_f, prefill_t, decode_t;
    int threads_set;
    double cpu_limit_pct, cpu_limit_cpus;
    int cpu_period_ms, cpu_dyn_mode, cpu_dyn_style;
    double cpu_dyn_min, cpu_dyn_max, thermal_target;
    const char *cpu_topo_spec;
    cpu_topo topo;
    cpu_tier_cfg tiers;
} opts;

static void opts_gov_start(const opts *o, cpu_gov *g, pool_t *p) {
    cpu_gov_init(g, p ? pool_max_size(p) : o->threads, o->threads_f, o->prefill_t, o->decode_t,
                 o->cpu_limit_pct, o->cpu_limit_cpus, o->cpu_dyn_mode, o->cpu_dyn_style,
                 o->cpu_dyn_min, o->cpu_dyn_max, o->thermal_target, o->cpu_period_ms);
    cpu_gov_set_tiers(g, &o->topo, &o->tiers);
    cpu_gov_attach(g, p);
}
static void opts_gov_stop(cpu_gov *g) {
    if (!g) return;
    if (g->active) cpu_lim_pace(&g->lim, 1);
    cpu_gov_detach(g);
    cpu_gov_report(g);
}

/* ---- pictures and sound: files of the command line, or /image and /audio lines in a chat, go with the next message ---- */
static char *att_pic, *att_txt;
static void att_add(char **to, char *s) { if (!s) return; size_t a = *to ? strlen(*to) : 0; *to = (char *) realloc(*to, a + strlen(s) + 1); strcpy(*to + a, s); free(s); }
static int att_start(const opts *o, int kind) {
    media_init(o->model, kind, o->threads, &o->media);
    for (int i = 0; i < o->n_image; i++) { char *s = media_picture(o->image[i], NULL, 0); if (!s) return -1; att_add(&att_pic, s); }
    for (int i = 0; i < o->n_audio; i++) { char *s = media_sound(o->audio[i], NULL, 0); if (!s) return -1; att_add(&att_txt, s); }
    return 0;
}
static int att_line(const char *msg) {
    int p = !strncmp(msg, "/image ", 7); if (!p && strncmp(msg, "/audio ", 7)) return 0;
    const char *f = msg + 7; while (*f == ' ') f++;
    char *s = p ? media_picture(f, NULL, 0) : media_sound(f, NULL, 0); if (s) { if (!p && !strchr(s, 1)) fprintf(stderr, "%s", s); att_add(p ? &att_pic : &att_txt, s); fprintf(stderr, "[attached to your next message]\n"); }
    return 1;
}
/* the message with its attachments in front; pictures only when `pic` (Inkling gives them their own block) */
static char *att_join(const char *u, int pic) {
    const char *a = pic && att_pic ? att_pic : "", *b = att_txt ? att_txt : ""; char *s = (char *) malloc(strlen(a) + strlen(b) + strlen(u) + 1); strcpy(s, a); strcat(s, b); strcat(s, u);
    if (pic) { free(att_pic); att_pic = NULL; }
    free(att_txt); att_txt = NULL; return s;
}

static void usage(void) {
    fprintf(stderr,
        "fold8 - from-scratch Qwen3 inference engine in C (Q8_0, NEON dotprod)\n"
        "usage: fold8 --model model.gguf [options]\n"
        "  -p, --prompt <text>     user prompt (default: Hello)\n"
        "      --prompt-file <f>   read prompt from a file\n"
        "      --loops <1-4>       Dory 2.0: runs of the shared block (default 2)\n"
        "      --last-loop-kv      Dory 2.0: one KV per attention layer instead of one per loop\n"
        "      --image <file>      show the model a picture (JPEG PNG GIF BMP; repeatable; Inkling 2 Mini, Qwen4)\n"
        "      --audio <file>      let it hear a recording: transcript + sound labels (repeatable; every model)\n"
        "      --image-tokens <n>  most tokens per picture (default 576, up to 4096; more = finer detail)\n"
        "      --mmproj <file>     picture encoder (default: mmproj-*.gguf next to the model)\n"
        "      --whisper <file>, --sounds <file>, --lang <code>   hearing models (default: ../hearing), spoken language\n"
        "      --engram <file>     Qwen4 Engram sidecar GGUF (auto-detected if omitted)\n"
        "  -n, --n-predict <n>     max new tokens (default 128)\n"
        "  -c, --ctx <n>           KV cache positions (default 2048; Qwen4 max 131072)\n"
        "      --kv-type <t>       KV cache format: f32|f16|q8_0|q5_0|q4_0 (default f32)\n"
        "      --serve             start OpenAI/Anthropic/Ollama HTTP server\n"
        "      --host <addr>       server bind address (default 127.0.0.1)\n"
        "      --port <n>          server port (default 8080)\n"
        "      --cache-dir <dir>   server: keep conversations on disk and resume them after a restart\n"
        "                          (off by default: the files contain the text of the conversations)\n"
        "      --cache-size-mb <n> server: most space the kept conversations may use (default 2048)\n"
        "      --model-name <id>   reported model id in server responses\n"
        "  -t, --threads <f>       threads or fractional CPUs (0.01..max, e.g. 4.37 = 437%%; default min(CPUs, 6))\n"
        "      --prefill-t <f>     CPU budget during prefill (e.g. 6)\n"
        "      --decode-t <f>      CPU budget during decode (e.g. 4.25)\n"
        "      --pt <f>            Performance-core fractional threads (0 or 0.01..6 on SM8850)\n"
        "      --pr, --prt <f>     Prime-core fractional threads (0 or 0.01..2 on SM8850)\n"
        "      --prefill-pt/pr/prt <f>, --decode-pt/pr/prt <f>\n"
        "                          separate Performance/Prime core budgets for prefill vs decode (0 disables a tier)\n"
        "      --cpu-limit <v>     Docker-style CPU cap: percentage (50%%) or CPUs (3.0)\n"
        "      --prefill-cpu-limit <v>, --decode-cpu-limit <v>\n"
        "                          separate Docker-style CPU caps for prefill vs decode\n"
        "      --pt-limit <v>, --pr-limit / --prt-limit <v>\n"
        "                          per-core-type Docker-style CPU caps (e.g. --pt 6 --pt-limit 50%%)\n"
        "      --cpu-topo <spec>   override detected core tiers (e.g. p:0-5;pr:6,7)\n"
        "      --tune <auto|off>   apply hardware-tuned core-tier preset (SM8850: 4P+2Pr)\n"
        "      --cpu-period <ms>   CPU limiter pacing window in ms (default 25)\n"
        "      --cpu-dyn[=<m>]     continuous dynamic temp+ctx governor: balanced (default) or cool\n"
        "      --cpu-dyn-style <s> fractional (default, ceil(t) threads), threads (int), or duty (burst)\n"
        "      --cpu-dyn-min <f>, --cpu-dyn-max <f>, --thermal-target <0.5-1.0>\n"
        "  -b, --batch <n>         prefill batch (default 256; Qwen4 evaluates sequentially)\n"
        "      --temp <f>          temperature, 0 = greedy (default 0.7)\n"
        "      --top-k <n>         top-k (default 40)\n"
        "      --top-p <f>         top-p (default 0.95)\n"
        "      --rep-pen <f>       repetition penalty (default 1.0)\n"
        "      --seed <n>          RNG seed (default from clock)\n"
        "      --system <text>     system prompt (chat mode)\n"
        "      --raw               no chat template\n"
        "      --think             enable thinking mode (Qwen4: reasoning effort high)\n"
        "      --chat              interactive multi-turn chat (Qwen4): the model, expert\n"
        "                          cache and conversation state stay loaded, so each turn\n"
        "                          only reads its new tokens; /reset clears, /exit quits\n"
        "      --bench             prefill/decode benchmark and exit\n"
        "      --bench-pp <n>      prefill tokens for --bench (default 128)\n"
        "      --bench-tg <n>      decode tokens for --bench (default 32)\n"
        "      --warmup            touch weights once before timing\n"
        "      --info              model info, load only\n"
        "      --dump-tokens       print prompt token ids and exit\n"
        "      --dump-logits <f>   write final prefill logits as f32 binary and exit\n"
        "      --tf-logits <f>     teacher-forced: per-position next-token logits\n"
        "                          (f32 binary, len x n_vocab) over the prompt, exit\n"
        "      --top-logits        print top-20 prefill logits after generation setup\n"
        "      --gpu               enable Adreno GPU offload (auto-bootstraps OpenCL ICD;\n"
        "                          FlashAttention prefill on Gemma4/Dory2, dense GEMM with FOLD8_GPU_MM=1,\n"
        "                          and Qwen4 head/attention/SSM/PLE/router/experts)\n"
        "      --gpu-strict        no silent CPU fallback; fail if a tensor type is unsupported\n"
        "                          (also FOLD8_GPU_STRICT=1; implies --gpu)\n"
        "      --gpu-mode <m>      GPU offload scope: all (default), attn, prefill, decode, or head\n"
        "      --gpu-perf <p>      Adreno perf hint: high (default), normal, or low\n"
        "      --gpu-attn-mint <n> minimum tokens before GPU FlashAttention prefill (default 32)\n"
        "      --gpu-min-macs <n>  minimum K*M MACs per matrix for GPU dense offload (default 262144)\n"
        "      --gpu-expert-mb <n> resident GPU expert cache budget in MB for Qwen4 (0..4096)\n"
        "      --npu               offload routed-expert IQ1_S matvecs to the Hexagon NPU\n"
        "                          (FastRPC, unsigned PD; also FOLD8_NPU=1; CPU default;\n"
        "                          with --gpu the NPU keeps IQ1_S until its call budget ends)\n"
        "      --npu-mm <0|1>      enable/disable Hexagon v81 HMX dense matmul prefill (default 1)\n"
        "      --npu-mint <n>      minimum tokens before NPU dense offload (default 16)\n"
        "      --npu-threads <2-6> active Hexagon DSP HVX+HMX threads (default 6: 1 HMX + 5 HVX)\n"
        "      --npu-vote <m>      Hexagon DSP clock/voltage corner: max (default), nom, or svs\n"
        "      --npu-cache-mb <n>  opt-in dma-buf NPU staged-weight cache in MB (0..2048, default 0)\n"
        "      --npu-stage-threads <1-4>  CPU helper threads for overlapped weight staging (default 2)\n"
        "      --npu-stage-overlap <0|1>  overlap CPU weight staging with DSP compute (default 1)\n"
        "      --mtp-probe         observe-only MTP speculative-draft acceptance probe\n"
        "      --mtp-spec          MTP speculative decoding (default on, greedy and\n"
        "                          sampling; same text as the plain loop when FOLD8_ROUTE_SWAP=-1)\n"
        "      --no-mtp-spec       disable the default MTP speculative loop\n");
}

static char *build_chat_prompt(const opts *o) {
    const char *p = o->prompt ? o->prompt : "";
    const char *sys = o->system;
    size_t cap = strlen(p) * 2 + 512 + (sys ? strlen(sys) * 2 : 0);
    char *buf = (char *)malloc(cap);
    if (!buf) return NULL;
    size_t n = 0;
    if (sys && sys[0])
        n += (size_t)snprintf(buf + n, cap - n, "<|im_start|>system\n%s<|im_end|>\n", sys);
    n += (size_t)snprintf(buf + n, cap - n, "<|im_start|>user\n%s<|im_end|>\n", p);
    n += (size_t)snprintf(buf + n, cap - n, "<|im_start|>assistant\n");
    if (!o->think)
        n += (size_t)snprintf(buf + n, cap - n, " thinking\n\n</think>\n\n");
    return buf;
}

static int is_stop(const tokenizer *tok, int id) {
    return id == tok->id_im_end || id == tok->id_eot;
}

static int run_bench(qwen_model *m, sampler *s, int pp, int tg, int warmup, const opts *o) {
    tokenizer *tok = &m->tok;
    int *ids = (int *)malloc(sizeof(int) * (size_t)(pp + tg + 16));
    const char *txt =
        "The quick brown fox jumps over the lazy dog. In a distant valley a small team of engineers "
        "built a machine that could read, write, and reason about the world. ";
    int len = 0;
    while (len < pp) {
        int got = tok_encode(tok, txt, ids + len, pp - len, 0);
        if (got <= 0) break;
        len += got;
    }
    if (len < pp) { fprintf(stderr, "bench: could not build prompt\n"); free(ids); return -1; }
    pp = len;
    if (pp + tg + 2 > m->c.n_ctx) { fprintf(stderr, "bench: ctx too small\n"); free(ids); return -1; }

    if (warmup) {
        for (int off = 0; off < 8; off += 8) qwen_eval(m, ids + off, 8, off);
    }

    cpu_gov bgov;
    opts_gov_start(o, &bgov, m->pool);
    cpu_gov_update(&bgov, CPU_PHASE_PREFILL, pp, 1);
    double t0 = now_sec();
    float *logits = NULL;
    for (int off = 0; off < pp; off += m->max_batch) {
        int T = pp - off;
        if (T > m->max_batch) T = m->max_batch;
        logits = qwen_eval(m, ids + off, T, off);
    }
    double t_pp = now_sec() - t0;

    int pos = pp, gen = 0;
    cpu_gov_update(&bgov, CPU_PHASE_DECODE, pos, 1);
    t0 = now_sec();
    for (int i = 0; i < tg; i++) {
        int t = qwen_sample(m, logits, s, ids, pos);
        if (t < 0 || t >= tok->n_vocab) break;
        ids[pos++] = t;
        if (pos >= m->c.n_ctx) break;
        logits = qwen_eval(m, &ids[pos - 1], 1, pos - 1);
        gen++;
        cpu_gov_pace_token(&bgov, pos);
    }
    double t_tg = now_sec() - t0;
    printf("prefill  %4d tok  %8.3f s  %8.1f tok/s\n", pp, t_pp, (double)pp / t_pp);
    printf("decode   %4d tok  %8.3f s  %8.2f tok/s\n", gen, t_tg, gen > 0 ? (double)gen / t_tg : 0.0);
    printf("rss      %8.1f MB\n", rss_mb());
    opts_gov_stop(&bgov);
    free(ids);
    return 0;
}

static char *build_qwen4_chat_prompt(const opts *o) {
    const char *p = o->prompt ? o->prompt : "";
    const char *sys = o->system;
    const char *effort = o->think ? "high" : "off";
    size_t cap = strlen(p) * 2 + 1024 + (sys ? strlen(sys) * 2 : 0);
    char *buf = (char *)malloc(cap);
    if (!buf) return NULL;
    size_t n = 0;
    n += (size_t)snprintf(buf + n, cap - n,
        "<|im_start|>system\nReasoning effort is set to %s.<|im_end|>\n", effort);
    if (sys && sys[0])
        n += (size_t)snprintf(buf + n, cap - n, "<|im_start|>system\n%s<|im_end|>\n", sys);
    n += (size_t)snprintf(buf + n, cap - n,
        "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>", p);
    if (!o->think) n += (size_t)snprintf(buf + n, cap - n, "</think>");
    return buf;
}

static int q4_env_int_main(const char *k, int d) {
    const char *e = getenv(k);
    return e && *e ? atoi(e) : d;
}

static int run_bench_qwen4(qwen4_model *m, sampler *s, int pp, int tg, int warmup, const opts *o) {
    tokenizer *tok = (tokenizer *)qwen4_tokenizer(m);
    int n_ctx = qwen4_n_ctx(m);
    int *ids = (int *)malloc(sizeof(int) * (size_t)(pp + tg + 16));
    const char *txt =
        "The quick brown fox jumps over the lazy dog. In a distant valley a small team of engineers "
        "built a machine that could read, write, and reason about the world. ";
    int len = 0;
    while (len < pp) {
        int got = tok_encode(tok, txt, ids + len, pp - len, 0);
        if (got <= 0) break;
        len += got;
    }
    if (len < pp) { fprintf(stderr, "bench: could not build prompt\n"); free(ids); return -1; }
    pp = len;
    if (pp + tg + 2 > n_ctx) { fprintf(stderr, "bench: ctx too small (max %d)\n", n_ctx); free(ids); return -1; }
    if (warmup) {
        qwen4_eval(m, ids, 8, 0);
        qwen4_reset(m);
    }
    cpu_gov bgov;
    opts_gov_start(o, &bgov, qwen4_pool(m));
    cpu_gov_update(&bgov, CPU_PHASE_PREFILL, pp, 1);
    double t0 = now_sec();
    float *logits = qwen4_eval(m, ids, pp, 0);
    double t_pp = now_sec() - t0;
    int pos = pp, gen = 0;
    cpu_gov_update(&bgov, CPU_PHASE_DECODE, pos, 1);
    t0 = now_sec();
    for (int i = 0; i < tg; i++) {
        int t = qwen4_sample(m, logits, s, ids, pos);
        if (t < 0 || t >= qwen4_n_vocab(m)) break;
        ids[pos++] = t;
        if (pos >= n_ctx) break;
        logits = qwen4_eval(m, &ids[pos - 1], 1, pos - 1);
        gen++;
        cpu_gov_pace_token(&bgov, pos);
    }
    double t_tg = now_sec() - t0;
    printf("prefill  %4d tok  %8.3f s  %8.2f tok/s\n", pp, t_pp, (double)pp / t_pp);
    printf("decode   %4d tok  %8.3f s  %8.2f tok/s\n", gen, t_tg, gen > 0 ? (double)gen / t_tg : 0.0);
    printf("rss      %8.1f MB\n", rss_mb());
    opts_gov_stop(&bgov);
    free(ids);
    return 0;
}

static void gpu_expert_stats_print(void) {
    gpu_expert_stats st;
    gpu_expert_stats_get(&st);
    if (!st.entries && !st.misses) return;
    fprintf(stderr,
        "gpu-expert cache: %zu entries, %.1f MiB resident / %.1f MiB budget, "
        "%llu hits, %llu misses, %llu uploads, %llu evictions\n",
        st.entries, (double) st.bytes / 1048576.0, (double) st.budget / 1048576.0,
        (unsigned long long) st.hits, (unsigned long long) st.misses,
        (unsigned long long) st.uploads, (unsigned long long) st.evictions);
}

/* Storage-read ground truth: read_bytes from /proc/self/io counts block-layer
   reads, including mmap page faults from UFS that miss the page cache. */
static long long q4_io_read_bytes(void) {
    FILE *f = fopen("/proc/self/io", "r");
    if (!f) return -1;
    char line[128];
    long long v = -1;
    while (fgets(line, sizeof(line), f))
        if (!strncmp(line, "read_bytes:", 11)) { v = atoll(line + 11); break; }
    fclose(f);
    return v;
}

static long long g_io_start = -1;
static void io_trace_print(void) {
    if (g_io_start < 0) return;
    long long io1 = q4_io_read_bytes();
    if (io1 >= 0)
        fprintf(stderr, "io: storage read_bytes this run = %.1f MB\n",
                (double) (io1 - g_io_start) / 1e6);
}

/* ---------- interactive chat (Qwen4, 2026-12-23) ----------
 * One process, many turns. The model state (KV, GDN, PLE, MTP h) is kept
 * between turns, so a turn only prefills its new tokens instead of the whole
 * conversation, and the model load + expert cache warm-up happen once.
 * Bookkeeping: ids[0..n_proc) are processed into the state; a token that was
 * emitted but not yet evaluated is `pending` (ids[n_proc]) and is fed first
 * on the next turn. A stop token reached through an accepted MTP draft is
 * already processed (stop_done); otherwise <|im_end|> is fed as text. */
static int q4_argmax(const float *l, int n) {
    int b = 0; float bv = l[0];
    for (int v = 1; v < n; v++) if (l[v] > bv) { bv = l[v]; b = v; }
    return b;
}
static void emit_tok(const tokenizer *tok, int id) {
    char sb[64];
    int n = tok_decode((tokenizer *) tok, id, sb, sizeof(sb));
    if (n > 0) { fwrite(sb, 1, (size_t) n, stdout); fflush(stdout); }
}
static char *read_user_msg(void) {
    size_t cap = 4096, n = 0;
    char *buf = (char *) malloc(cap);
    if (!buf) return NULL;
    char line[4096];
    for (;;) {
        if (!fgets(line, sizeof line, stdin)) { if (n) break; free(buf); return NULL; }
        size_t l = strlen(line);
        int cont = l >= 2 && line[l - 2] == '\\' && line[l - 1] == '\n';
        if (cont) { line[l - 2] = '\n'; line[l - 1] = 0; l--; }
        if (n + l + 1 > cap) { cap = (n + l + 1) * 2; char *nb = (char *) realloc(buf, cap); if (!nb) { free(buf); return NULL; } buf = nb; }
        memcpy(buf + n, line, l); n += l; buf[n] = 0;
        if (!cont && l > 0 && line[l - 1] == '\n') break;
        if (!cont && (l == 0 || line[l - 1] != '\n')) continue;  /* long line: keep reading */
        printf("... "); fflush(stdout);
    }
    while (n && (buf[n - 1] == '\n' || buf[n - 1] == '\r')) buf[--n] = 0;
    return buf;
}

static int run_qwen4_chat(qwen4_model *m, const opts *o) {
    const tokenizer *tok = qwen4_tokenizer(m);
    int n_ctx = qwen4_n_ctx(m), n_vocab = qwen4_n_vocab(m);
    int n_predict = o->n_predict_set ? o->n_predict : 1024;
    int *ids = (int *) malloc(sizeof(int) * (size_t)(n_ctx + 16));
    float *r0 = (float *) malloc(sizeof(float) * (size_t) n_vocab);
    int ftcap = n_ctx + 16;
    int *ft = (int *) malloc(sizeof(int) * (size_t) ftcap);
    if (!ids || !r0 || !ft) return 1;
    sampler s;
    s.temp = o->temp; s.top_k = o->top_k; s.top_p = o->top_p; s.rep_pen = o->rep_pen; s.rng = o->seed;
    int greedy = s.temp <= 0.0f && s.rep_pen == 1.0f;
    int spec = !o->no_mtp_spec && qwen4_spec_ok(m);
    qwen4_mtp_context(m, spec);
    const char *effort = o->think ? "high" : "off";
    int n_proc = 0, pending = -1, stop_done = 0, turns = 0;
    cpu_gov qgov;
    opts_gov_start(o, &qgov, qwen4_pool(m));
    fprintf(stderr, "chat: ctx %d, max %d tokens per reply, %s%s. /reset clears, /exit quits, end a line with \\ to continue it.\n",
            n_ctx, n_predict, greedy ? "greedy" : "sampling", spec ? " + MTP speculation" : "");
    for (;;) {
        printf("\n> "); fflush(stdout);
        char *msg = read_user_msg();
        if (!msg) break;
        if (!strcmp(msg, "/exit") || !strcmp(msg, "/quit")) { free(msg); break; }
        if (!strcmp(msg, "/reset")) {
            qwen4_reset(m); n_proc = 0; pending = -1; stop_done = 0; turns = 0;
            fprintf(stderr, "[reset]\n"); free(msg); continue;
        }
        if (!msg[0]) { free(msg); continue; }
        if (att_line(msg)) { free(msg); continue; }
        { char *j = att_join(msg, 1); free(msg); msg = j; }
        int nf = 0;
        for (int attempt = 0; attempt < 2; attempt++) {
            /* text that closes the previous reply (if any) and opens this turn */
            size_t cap = strlen(msg) + (o->system ? strlen(o->system) : 0) + 512;
            char *text = (char *) malloc(cap);
            size_t n = 0;
            if (n_proc == 0) {
                n += (size_t) snprintf(text + n, cap - n,
                    "<|im_start|>system\nReasoning effort is set to %s.<|im_end|>\n", effort);
                if (o->system && o->system[0])
                    n += (size_t) snprintf(text + n, cap - n, "<|im_start|>system\n%s<|im_end|>\n", o->system);
            } else {
                n += (size_t) snprintf(text + n, cap - n, "%s\n", stop_done ? "" : "<|im_end|>");
            }
            n += (size_t) snprintf(text + n, cap - n,
                "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>%s", msg, o->think ? "" : "</think>");
            nf = 0;
            if (n_proc > 0 && pending >= 0) ft[nf++] = pending;
            int k = media_encode((tokenizer *) tok, text, ft + nf, ftcap - nf, 1);
            free(text);
            if (k <= 0) { nf = -1; break; }
            nf += k;
            if (n_proc + nf + 64 < n_ctx) break;
            if (attempt == 0 && n_proc > 0) {
                fprintf(stderr, "[context full (%d of %d): starting a fresh conversation]\n", n_proc, n_ctx);
                qwen4_reset(m); n_proc = 0; pending = -1; stop_done = 0; turns = 0;
                continue;
            }
            nf = -2; break;
        }
        free(msg);
        if (nf == -1) { fprintf(stderr, "[tokenization failed]\n"); continue; }
        if (nf == -2) { fprintf(stderr, "[message too long for the %d-token context]\n", n_ctx); continue; }
        memcpy(ids + n_proc, ft, sizeof(int) * (size_t) nf);
        cpu_gov_update(&qgov, CPU_PHASE_PREFILL, n_proc + nf, 1);
        double t0 = now_sec();
        float *logits = qwen4_eval(m, ids + n_proc, nf, n_proc);
        double t_pp = now_sec() - t0;
        n_proc += nf; pending = -1; stop_done = 0;
        int gen = 0;
        cpu_gov_update(&qgov, CPU_PHASE_DECODE, n_proc, 1);
        double t1 = now_sec();
        int next = qwen4_sample(m, logits, &s, ids, n_proc);
        if (!is_stop(tok, next)) { emit_tok(tok, next); ids[n_proc] = next; pending = next; gen++; }
        while (pending >= 0 && gen < n_predict) {
            if (spec && n_proc + 2 < n_ctx) {
                float *dl = qwen4_mtp_draft(m, pending, qwen4_mtp_h(m), n_proc);
                if (!dl) { spec = 0; continue; }
                int xhat = q4_argmax(dl, n_vocab);
                ids[n_proc + 1] = xhat;
                qwen4_spec_snapshot(m);
                qwen4_eval_verify(m, ids + n_proc, 2, n_proc, r0);
                int v0 = qwen4_sample(m, r0, &s, ids, n_proc + 1);
                if (v0 == xhat) {
                    n_proc += 2; pending = -1;          /* pending and xhat processed */
                    if (is_stop(tok, xhat)) { stop_done = 1; break; }
                    emit_tok(tok, xhat); gen++;
                    int f = qwen4_sample(m, qwen4_logits(m), &s, ids, n_proc);
                    if (is_stop(tok, f) || gen >= n_predict) break;
                    emit_tok(tok, f); gen++;
                    ids[n_proc] = f; pending = f;
                } else {
                    qwen4_spec_reject(m, pending);       /* only row 0 kept */
                    n_proc += 1; pending = -1;
                    if (is_stop(tok, v0)) break;
                    emit_tok(tok, v0); gen++;
                    ids[n_proc] = v0; pending = v0;
                }
            } else {
                if (n_proc + 1 >= n_ctx) break;
                logits = qwen4_eval(m, ids + n_proc, 1, n_proc);
                n_proc += 1; pending = -1;
                int nx = qwen4_sample(m, logits, &s, ids, n_proc);
                if (is_stop(tok, nx)) break;
                emit_tok(tok, nx); gen++;
                ids[n_proc] = nx; pending = nx;
            }
            cpu_gov_pace_token(&qgov, n_proc);
        }
        double t_tg = now_sec() - t1;
        turns++;
        fprintf(stderr, "\n[turn %d: read %d tok in %.2f s (%.1f tok/s), wrote %d tok in %.2f s (%.2f tok/s), context %d/%d%s]\n",
                turns, nf, t_pp, t_pp > 0 ? nf / t_pp : 0.0, gen, t_tg, t_tg > 0 ? gen / t_tg : 0.0,
                n_proc + (pending >= 0), n_ctx, gen >= n_predict ? ", reply cut at max tokens" : "");
    }
    opts_gov_stop(&qgov);
    free(ids); free(r0); free(ft);
    qwen4_free(m);
    return 0;
}

/* DFlash2 shadow experiment (2026-12-23). Plain greedy decode on the
 * sequential path; after each sampled token t_p (position p) the DFlash2
 * drafter (tools/htp hexagon-qwen4 port, src/qwen4_dflash2.h) drafts the
 * next B-1 tokens from [t_p, MASK x B-1] over its context of target taps
 * 0..p-1. Logged: how many drafts match the tokens greedy then produces,
 * so AL for block widths 2..8 comes from one run. FOLD8_DF2=<pack>,
 * FOLD8_DF2_TAPOFF=1 taps the output of each target layer id (input of
 * id+1) instead of the input of id. Generation is unchanged. */
#define Q4_DF2_STANDALONE 1
#include "qwen4_dflash2.h"
static int run_df2_shadow(qwen4_model *m, const opts *o, int *ids, int len, int n_ctx) {
    static q4_df2_t df;
    if (q4_df2_load(&df, getenv("FOLD8_DF2")) != 0 || !df.enabled) {
        fprintf(stderr, "df2: load failed\n"); return 1;
    }
    const char *to = getenv("FOLD8_DF2_TAPOFF");
    int off = to ? atoi(to) : 0;
    int layers[8];
    for (int k = 0; k < df.n_taps; k++) layers[k] = df.taps[k] + off;
    int E = df.hidden, V = qwen4_n_vocab(m), BW = df.block;
    float *tb = (float *) calloc((size_t) df.n_taps * E, sizeof(float));
    float *emb = (float *) malloc(sizeof(float) * (size_t) BW * E);
    float *hout = (float *) malloc(sizeof(float) * (size_t) BW * E);
    float *lg = (float *) malloc(sizeof(float) * (size_t) V);
    int ncap = len + o->n_predict + 8;
    int *dr = (int *) malloc(sizeof(int) * (size_t) ncap * 8);
    int *ds = (int *) malloc(sizeof(int) * (size_t) ncap * 8);   /* selector walk */
    if (!tb || !emb || !hout || !lg || !dr || !ds) return 1;
    /* FOLD8_DF2_SEL=<selector.bin>: [256][E] f32 hidden projection, then
     * predecessor and successor codebooks [V][256] bf16 */
    const float *selh = NULL; const uint16_t *selp = NULL, *seln = NULL;
    const int RK = 256, TK = 16;
    if (getenv("FOLD8_DF2_SEL")) {
        int fd = open(getenv("FOLD8_DF2_SEL"), O_RDONLY);
        size_t sz = (size_t) RK * E * 4 + 2 * (size_t) V * RK * 2;
        void *mp = fd >= 0 ? mmap(NULL, sz, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
        if (mp == MAP_FAILED) { fprintf(stderr, "df2: selector mmap failed\n"); return 1; }
        selh = (const float *) mp;
        selp = (const uint16_t *) ((const char *) mp + (size_t) RK * E * 4);
        seln = selp + (size_t) V * RK;
    }
    qwen4_set_taps(m, layers, df.n_taps, tb);
    fprintf(stderr, "df2: shadow, block %d, taps %d..%d (+%d), ctx window %d\n",
            BW, layers[0], layers[df.n_taps - 1], off, df.window);
    double t0 = now_sec(), tdraft = 0, thead = 0;
    float *logits = NULL;
    for (int i = 0; i < len; i++) {
        logits = qwen4_eval(m, &ids[i], 1, i);
        q4_df2_update_context(&df, NULL, tb, 1, i);
    }
    fprintf(stderr, "df2: prompt %d tok in %.1f s\n", len, now_sec() - t0);
    const tokenizer *tok = qwen4_tokenizer(m);
    int pos = len, gen = 0;
    for (int i = 0; i < o->n_predict && pos + 1 < n_ctx; i++) {
        int next = 0; float bv = -1e30f;
        for (int v = 0; v < V; v++) if (logits[v] > bv) { bv = logits[v]; next = v; }
        if (is_stop(tok, next)) break;
        char buf[64];
        int bl = tok_decode((tokenizer *)tok, next, buf, sizeof buf);
        if (bl > 0) { fwrite(buf, 1, (size_t) bl, stdout); fflush(stdout); }
        ids[pos] = next;
        /* draft block anchored at t_pos */
        double td = now_sec();
        qwen4_embed_row(m, next, emb);
        qwen4_embed_row(m, df.mask_token, emb + E);
        for (int b = 2; b < BW; b++) memcpy(emb + (size_t) b * E, emb + E, sizeof(float) * (size_t) E);
        q4_df2_forward_block(&df, NULL, emb, BW, pos, hout);
        double th = now_sec();
        tdraft += th - td;
        int ptok = next;
        for (int r = 0; r < BW - 1; r++) {
            qwen4_head_logits(m, hout + (size_t) r * E, lg);
            int bi = 0; float bb = -1e30f;
            for (int v = 0; v < V; v++) if (lg[v] > bb) { bb = lg[v]; bi = v; }
            dr[(size_t) pos * 8 + r] = bi;
            if (!selh) continue;
            /* top-16 candidates (unary = logit) */
            int cand[16]; float un[16];
            for (int k = 0; k < TK; k++) { cand[k] = -1; un[k] = -1e30f; }
            for (int v = 0; v < V; v++) {
                if (lg[v] <= un[TK - 1]) continue;
                int k = TK - 1;
                while (k > 0 && un[k - 1] < lg[v]) { un[k] = un[k - 1]; cand[k] = cand[k - 1]; k--; }
                un[k] = lg[v]; cand[k] = v;
            }
            float gate[256], cond[256];
            const float *hr = hout + (size_t) r * E;
            for (int q = 0; q < RK; q++) {
                const float *w = selh + (size_t) q * E; float a = 0;
                for (int i2 = 0; i2 < E; i2++) a += w[i2] * hr[i2];
                gate[q] = a;
            }
            for (int q = 0; q < RK; q++) {
                uint32_t u = (uint32_t) selp[(size_t) ptok * RK + q] << 16; float f; memcpy(&f, &u, 4);
                cond[q] = f * gate[q];
            }
            int bk = 0; float bs = -1e30f;
            for (int k = 0; k < TK; k++) {
                float a = un[k];
                const uint16_t *sn = seln + (size_t) cand[k] * RK;
                for (int q = 0; q < RK; q++) { uint32_t u = (uint32_t) sn[q] << 16; float f; memcpy(&f, &u, 4); a += f * cond[q]; }
                if (a > bs) { bs = a; bk = k; }
            }
            ptok = cand[bk];
            ds[(size_t) pos * 8 + r] = ptok;
        }
        thead += now_sec() - th;
        gen++;
        logits = qwen4_eval(m, &ids[pos], 1, pos);
        q4_df2_update_context(&df, NULL, tb, 1, pos);
        pos++;
    }
    /* acceptance: drafts at p predict ids[p+1..p+BW-1] */
    fprintf(stderr, "\ndf2: %d tok, draft %.1f ms/step, head+select %.1f ms/step (single-thread drafter)\n",
            gen, 1e3 * tdraft / (gen ? gen : 1), 1e3 * thead / (gen ? gen : 1));
    for (int pass = 0; pass < (selh ? 2 : 1); pass++) {
    const int *D = pass ? ds : dr;
    fprintf(stderr, "df2: [%s]\n", pass ? "selector walk" : "per-position argmax");
    long hist[9] = {0}, n = 0;
    for (int p = len; p < pos - 1; p++) {
        int k = 0;
        while (k < BW - 1 && p + 1 + k < pos && D[(size_t) p * 8 + k] == ids[p + 1 + k]) k++;
        hist[k]++; n++;
    }
    fprintf(stderr, "df2: matched-prefix histogram (n=%ld):", n);
    for (int k = 0; k < BW; k++) fprintf(stderr, " %d:%ld", k, hist[k]);
    fprintf(stderr, "\n");
    for (int w = 2; w <= BW; w++) {
        double al = 0;
        for (int k = 0; k < BW; k++) al += (double) hist[k] * (1 + (k < w - 1 ? k : w - 1));
        fprintf(stderr, "df2: block %d -> AL %.3f\n", w, n ? al / n : 0);
    }
    long c1 = 0; for (int k = 1; k < BW; k++) c1 += hist[k];
    fprintf(stderr, "df2: first-draft acceptance %.1f%%\n", n ? 100.0 * c1 / n : 0);
    }
    return 0;
}

/* Adaptive guess count (FOLD8_MTP_K=auto, 2026-12-24). Every cycle picks the
 * number of guesses k that maximizes  E[tokens] - R * time,  R = recent
 * tokens per ms: the choice that raises the overall rate. E[tokens] uses the
 * draft's confidence, calibrated online per guess position and confidence
 * bin; time uses the measured cost of a T-token check, kept as a ratio to
 * the T=2 check so heat (which slows all of them) does not skew it. */
#define GC_BINS 8
typedef struct {
    double ok[4][GC_BINS], n[4][GC_BINS];
    double r[6], base, draft;          /* r[T]: check cost / T=2 cost; ms */
    double tok, ms;                    /* decayed totals -> R */
} guess_ctl;
static int guess_bin(double p) {
    static const double e[GC_BINS - 1] = { 0.3, 0.45, 0.6, 0.75, 0.87, 0.95, 0.99 };
    int b = 0; while (b < GC_BINS - 1 && p >= e[b]) b++;
    return b;
}
static void guess_init(guess_ctl *g) {
    static const double mid[GC_BINS] = { 0.2, 0.37, 0.5, 0.65, 0.8, 0.9, 0.96, 0.98 };
    static const double r0[6] = { 0, 0.77, 1.0, 1.53, 1.8, 2.4 };
    memset(g, 0, sizeof *g);
    for (int k = 0; k < 4; k++) for (int b = 0; b < GC_BINS; b++) { g->n[k][b] = 6; g->ok[k][b] = 6 * mid[b] * (k ? 0.75 : 1.0); }
    memcpy(g->r, r0, sizeof r0);
    g->base = 130; g->draft = 11; g->tok = 8; g->ms = 800;
}
static double guess_p(const guess_ctl *g, int k, int b) { return g->ok[k][b] / g->n[k][b]; }
static void guess_seen(guess_ctl *g, int k, int b, int hit) {
    g->ok[k][b] = g->ok[k][b] * 0.98 + hit; g->n[k][b] = g->n[k][b] * 0.98 + 1;
}
/* is one more draft worth it even if every further guess were certain? */
static int guess_more(const guess_ctl *g, const double *ch, int n, int want) {
    double R = g->tok / g->ms;
    for (int j = 1; n + j <= want; j++)
        if (j * ch[n] > R * ((g->r[n + j + 1] - g->r[n + 1]) * g->base + j * g->draft)) return 1;
    return 0;
}
static int guess_pick(const guess_ctl *g, const double *ch, int n) {
    double R = g->tok / g->ms, e = 1, bv = -1e30; int best = 1;
    for (int k = 0; k <= n; k++) {
        if (k) e += ch[k];
        double v = e - R * g->r[k + 1] * g->base;
        if (v > bv) { bv = v; best = k; }
    }
    return best;
}
static void guess_time(guess_ctl *g, int ng, int nd, double dr, double ver, int tokens) {
    double x = ver / (g->r[ng + 1] * g->base);
    if (x > 3) x = 3;                  /* a storage stall is not a cost */
    if (ng == 1) g->base *= 1 + 0.15 * (x - 1);
    else { g->r[ng + 1] *= 1 + 0.10 * (x - 1); }
    g->draft += 0.1 * (dr / nd - g->draft);
    g->tok = g->tok * 0.97 + tokens; g->ms = g->ms * 0.97 + dr + ver;
}

/* bytes on disk: the file, or every part of NAME-00001-of-0000N.gguf, plus a second file */
static int64_t model_files_bytes(const char *path, const char *extra) {
    struct stat sb; int64_t t = 0; int n = 1;
    const size_t plen = path ? strlen(path) : 0;
    const char *p = (path && plen < 4096) ? strstr(path, "-00001-of-") : NULL;
    if (p) n = atoi(p + 10);
    for (int i = 1; path && plen < 4096 && i <= n && i <= 999; i++) {
        char f[4096]; memcpy(f, path, plen + 1);
        if (p && (size_t)(p - path) + 6 <= plen) { char d[8]; snprintf(d, sizeof d, "%05d", i); memcpy(f + (p - path) + 1, d, 5); }
        if (stat(f, &sb) == 0) t += sb.st_size;
    }
    if (extra && stat(extra, &sb) == 0) t += sb.st_size;
    return t;
}

/* the parts of a file name such as Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf that give the
 * number of parameters (quant 0) or the quantization (quant 1) */
static void name_part(const char *file, int quant, char *out, size_t cap) {
    char b[512]; snprintf(b, sizeof b, "%s", file); out[0] = 0;
    for (char *sv = NULL, *w = strtok_r(b, "-", &sv); w; w = strtok_r(NULL, "-", &sv)) {
        char *dot = strstr(w, ".gguf"); if (dot) *dot = 0;
        const size_t l = strlen(w); if (l < 2) continue;
        const char *d = w + (w[0] == 'I' || (w[0] == 'B' && w[1] == 'F'));
        const int hit = quant ? (*d == 'Q' || *d == 'F') && d[1] >= '0' && d[1] <= '9' : w[l - 1] == 'B' && w[l - 2] >= '0' && w[l - 2] <= '9';
        if (hit) { const size_t n = strlen(out); snprintf(out + n, cap - n, "%s%s", n ? "-" : "", w); }
    }
}
static int serve(engine *e, const opts *o) {
    const char *sl = strrchr(o->model, '/'), *file = sl ? sl + 1 : o->model; char size[32], quant[32];
    name_part(file, 0, size, sizeof size); name_part(file, 1, quant, sizeof quant);
    /* size, name and date of the model file identify it for the conversations on disk */
    struct stat sb; uint64_t id = 14695981039346656037ull; const int64_t bytes = model_files_bytes(o->model, o->engram);
    const int64_t w[4] = { bytes, stat(o->model, &sb) ? 0 : (int64_t) sb.st_mtime, o->loops, o->last_loop_kv };
    for (size_t i = 0; i < sizeof w; i++) id = (id ^ ((const uint8_t *) w)[i]) * 1099511628211ull;
    for (const char *p = file; *p; p++) id = (id ^ (uint8_t) *p) * 1099511628211ull;
    const server_opts so = { .cache_dir = o->cache_dir, .cache_bytes = (int64_t) (o->cache_mb > 0 ? o->cache_mb : 2048) << 20, .model_id = id, .host = o->host ? o->host : "127.0.0.1", .port = o->port > 0 ? o->port : 8080, .model_name = o->model_name && *o->model_name ? o->model_name : file,
        .model_bytes = bytes, .model_size = size, .model_quant = quant, .think = o->think,
        .default_temp = o->temp, .default_top_k = o->top_k, .default_top_p = o->top_p, .default_rep_pen = o->rep_pen, .default_max_tokens = o->n_predict_set ? o->n_predict : 1024 };
    return fold8_serve(e, &so);
}

static int state_test(engine *e, const opts *o, int n);
static int run_qwen4(const opts *o) {
    if (att_start(o, MEDIA_QWEN)) return 1;
    double tl = now_sec();
    if (o->gpu_strict) gpu_set_strict(1);
    if (npu_requested(o->npu)) npu_init();
    if (o->gpu || o->gpu_strict) atexit(gpu_expert_stats_print);
    if (getenv("FOLD8_Q4_TRACE")) {
        g_io_start = q4_io_read_bytes();
        atexit(io_trace_print);
    }
    if (o->kv_type && qwen4_set_kv_type(o->kv_type) != 0) {
        fprintf(stderr, "invalid --kv-type '%s' (use f32, f16, q8_0, q5_0, q4_0)\n", o->kv_type);
        return 1;
    }
    qwen4_model *m = qwen4_load(o->model, o->engram, o->ctx, o->threads, o->gpu);
    if (!m) return 1;
    double load_s = now_sec() - tl;
    tokenizer *tok = (tokenizer *)qwen4_tokenizer(m);
    int n_ctx = qwen4_n_ctx(m);
    int n_vocab = qwen4_n_vocab(m);
    fprintf(stderr,
        "loaded %s: qwen4exp %dL embd=2048 heads=16/2 head_dim=256 MoE=256x8 vocab=%d ctx=%d | "
        "%d threads | %.2fs, rss %.0f MB\n",
        o->model, qwen4_n_layer(m), n_vocab, n_ctx, qwen4_threads(m), load_s, rss_mb());

    if (o->info) {
        char tbuf[192];
        cpu_topo_format(&o->topo, tbuf, sizeof(tbuf));
        fprintf(stderr, "cpu topo: %s\n", tbuf);
        qwen4_free(m);
        return 0;
    }

    if (getenv("FOLD8_DIAG_REF")) qwen4_diag_refault(m, "before");

    if (o->bench) {
        sampler s;
        s.temp = 0.0f; s.top_k = 1; s.top_p = 1.0f; s.rep_pen = 1.0f; s.rng = o->seed;
        int rc = run_bench_qwen4(m, &s, o->bench_pp, o->bench_tg, o->warmup, o);
        qwen4_free(m);
        return rc;
    }

    if (media_check(2048)) { qwen4_free(m); return 1; }
    { const int t = q4_env_int_main("FOLD8_STATE_TEST", 0); if (t > 0) { engine e; engine_qwen4(&e, m, !o->no_mtp_spec); const int rc = state_test(&e, o, t); qwen4_free(m); return rc; } }
    if (o->serve) {
        engine e; engine_qwen4(&e, m, !o->no_mtp_spec);
        cpu_gov gov;
        opts_gov_start(o, &gov, e.pool);
        e.gov = gov.active ? &gov : NULL;
        int rc = serve(&e, o);
        opts_gov_stop(&gov);
        e.gov = NULL;
        qwen4_free(m);
        return rc;
    }

    if (o->chat) return run_qwen4_chat(m, o);

    opts oa = *o; char *joined = att_join(o->prompt ? o->prompt : "", 1); oa.prompt = joined;
    char *text = o->raw ? strdup(joined) : build_qwen4_chat_prompt(&oa); free(joined);
    if (!text) { qwen4_free(m); return 1; }
    int cap = n_ctx + 16;
    int *ids = (int *)malloc(sizeof(int) * (size_t)cap);
    int len = media_encode(tok, text, ids, cap, 1);
    free(text);
    if (len <= 0) { fprintf(stderr, "empty/failed tokenization\n"); free(ids); qwen4_free(m); return 1; }
    if (o->dump_tokens) {
        printf("%d\n", len);
        for (int i = 0; i < len; i++) printf("%d%c", ids[i], i + 1 == len ? '\n' : ' ');
        free(ids); qwen4_free(m); return 0;
    }
    int allowed = n_ctx - o->n_predict - 2;
    if (allowed < 1) allowed = 1;
    if (len > allowed) {
        int drop = len - allowed;
        fprintf(stderr, "warning: prompt truncated by %d tokens to fit ctx\n", drop);
        memmove(ids, ids + drop, (size_t)allowed * sizeof(int));
        len = allowed;
    }
    if (len < 1) { fprintf(stderr, "empty prompt\n"); free(ids); qwen4_free(m); return 1; }

    if (getenv("FOLD8_DF2")) {
        int rc = run_df2_shadow(m, o, ids, len, n_ctx);
        free(ids); qwen4_free(m); return rc;
    }
    if (o->tf_logits) {
        /* Teacher-forced logits dump (step-2 fidelity): for every reference
         * position i, run the sequential decode path on ids[i] at position i
         * and write the returned next-token distribution. Row i = P(. |
         * ref[0..i]); the true next token for NLL is ids[i+1]. */
        FILE *f = fopen(o->tf_logits, "wb");
        if (!f) { perror(o->tf_logits); free(ids); qwen4_free(m); return 1; }
        int rows = 0;
        /* FOLD8_TF_PREFILL=1: row i is a fresh batched prefill of
         * ref[0..i] instead of one decode step, so every row exercises the
         * batched (prefill) matmul paths - the gate for prefill kernels. */
        const char *tfp = getenv("FOLD8_TF_PREFILL");
        int tf_prefill = tfp && *tfp && strcmp(tfp, "0");
        /* FOLD8_TF_FROM=<n>: prefill ref[0..n] in one go, then step; the
         * first row written is n (for positions deep in a long context) */
        int from = q4_env_int_main("FOLD8_TF_FROM", 0);
        /* FOLD8_TF_LEN=<n>: use the first n tokens. FOLD8_TF_STRIDE=<n>: with
         * TF_PREFILL, write every n-th row only. The ids go to <file>.ids */
        int tl = q4_env_int_main("FOLD8_TF_LEN", 0), stride = tf_prefill ? q4_env_int_main("FOLD8_TF_STRIDE", 1) : 1;
        if (tl > 0 && tl < len) len = tl;
        if (stride < 1) stride = 1;
        if (from < 0 || from >= len) { fprintf(stderr, "FOLD8_TF_FROM=%d: the text has %d tokens\n", from, len); return 1; }
        char idp[1024]; snprintf(idp, sizeof idp, "%s.ids", o->tf_logits);
        FILE *fi = fopen(idp, "w");
        if (fi) { for (int i = 0; i < len; i++) fprintf(fi, "%d ", ids[i]); fclose(fi); }
        for (int i = from; i < len; i += stride) {
            if (tf_prefill) qwen4_reset(m);
            float *lg = tf_prefill || (from > 0 && i == from) ? qwen4_eval(m, ids, i + 1, 0) : qwen4_eval(m, ids + i, 1, i);
            if (!lg) { fprintf(stderr, "tf: eval failed at %d\n", i); break; }
            size_t wr = fwrite(lg, sizeof(float), (size_t)n_vocab, f);
            if (wr != (size_t)n_vocab) { fprintf(stderr, "tf: short write at %d\n", i); break; }
            rows++;
        }
        fclose(f);
        fprintf(stderr, "wrote %d TF logit rows of %d floats to %s\n",
                rows, n_vocab, o->tf_logits);
        free(ids); qwen4_free(m); return 0;
    }

    qwen4_mtp_context(m, o->mtp_spec);
    {   /* FOLD8_RESET_TEST=<n>: the same prompt read in one go by a fresh
         * process, after a reset, after another conversation + reset, and
         * split at n. The first three must agree bit for bit; the split may
         * round differently (other batch sizes), reported as KL / argmax. */
        int n = q4_env_int_main("FOLD8_RESET_TEST", 0);
        if (n > 0 && n < len) {
            size_t vb = sizeof(float) * (size_t) n_vocab;
            float *a = malloc(vb);
            if (!a) return 1;
            for (int pass = 0; pass < 5; pass++) {
                if (pass) qwen4_reset(m);
                if (pass == 2) {   /* another conversation, with a draft */
                    int q = len / 3 < 400 ? len / 3 : 400;
                    qwen4_eval(m, ids + len / 2, q, 0);
                    qwen4_mtp_draft(m, ids[5], qwen4_mtp_h(m), q);
                    qwen4_reset(m);
                }
                if (pass < 3) qwen4_eval(m, ids, len, 0);
                else {
                    qwen4_eval(m, ids, n, 0);
                    if (pass == 3) qwen4_eval(m, ids + n, len - n, n);
                    else for (int i = n; i < len; i++) qwen4_eval(m, ids + i, 1, i);
                }
                const float *b = qwen4_logits(m);
                if (pass == 0) { memcpy(a, b, vb); continue; }
                double ma = -1e30, mb = -1e30, sa = 0, sb = 0, kl = 0, mx = 0;
                int ia = 0, ib = 0; double a2 = -1e30;
                for (int i = 0; i < n_vocab; i++) {
                    if (a[i] > ma) { a2 = ma; ma = a[i]; ia = i; } else if (a[i] > a2) a2 = a[i];
                    if (b[i] > mb) { mb = b[i]; ib = i; }
                }
                for (int i = 0; i < n_vocab; i++) { sa += exp(a[i] - ma); sb += exp(b[i] - mb); }
                for (int i = 0; i < n_vocab; i++) {
                    double la = a[i] - ma - log(sa), lb = b[i] - mb - log(sb), df = fabs((double) a[i] - b[i]);
                    kl += exp(la) * (la - lb);
                    if (df > mx) mx = df;
                }
                static const char *const nm[] = { "", "after reset", "after another conversation", "split at n", "n, then one by one" };
                fprintf(stderr, "[reset] %-27s %s  KL %.6f  max diff %.4f  top pick %s (margin %.2f)\n", nm[pass],
                        memcmp(a, b, vb) ? "DIFFER   " : "identical", kl, mx, ia == ib ? "same" : "CHANGED", ma - a2);
            }
            free(a); free(ids); qwen4_free(m);
            return 0;
        }
    }
    {   /* FOLD8_CKPT_TEST=<n>: resuming from a checkpoint after n tokens must
         * give the same bits as going on without one, also after other
         * tokens (decode + a drafted verify) ran in between */
        int n = q4_env_int_main("FOLD8_CKPT_TEST", 0);
        if (n > 0 && n + 40 < len) {
            size_t vb = sizeof(float) * (size_t) n_vocab;
            float *a = malloc(vb), *d = malloc(vb), *r = malloc(vb);
            const size_t kb = qwen4_state(m, ST_SIZE, n, NULL); void *k = malloc(kb + 1);
            if (!a || !d || !r || !k) return 1;
            qwen4_eval(m, ids, n, 0);
            int rc = qwen4_state(m, ST_SAVE, n, k) != kb || !kb;
            for (int pass = 0; pass < 3 && rc == 0; pass++) {
                if (pass) qwen4_state(m, ST_LOAD, n, k);
                if (pass == 1) {   /* disturb the state, then load again */
                    qwen4_eval(m, ids, 300 < n ? 300 : n, n);
                    qwen4_eval(m, ids + 7, 1, n + 300);
                    qwen4_state(m, ST_LOAD, n, k);
                }
                qwen4_eval(m, ids + n, len - n, n);
                float *dl = qwen4_mtp_draft(m, ids[5], qwen4_mtp_h(m), len);
                if (pass == 0) { memcpy(a, qwen4_logits(m), vb); if (dl) memcpy(d, dl, vb); }
                else fprintf(stderr, "[ckpt] pass %d: logits %s, draft %s\n", pass,
                             memcmp(a, qwen4_logits(m), vb) ? "DIFFER" : "identical",
                             !dl || memcmp(d, dl, vb) ? "DIFFER" : "identical");
            }
            free(k); free(a); free(d); free(r); free(ids); qwen4_free(m);
            return rc ? 1 : 0;
        }
    }
    cpu_gov qgov;
    opts_gov_start(o, &qgov, qwen4_pool(m));
    cpu_gov_update(&qgov, CPU_PHASE_PREFILL, len, 1);
    double t0 = now_sec();
    float *logits = qwen4_eval(m, ids, len, 0);
    double t_prefill = now_sec() - t0;

    if (o->top_logits || o->dump_logits) {
        int topn = 20;
        int best[20]; float bv[20];
        for (int i = 0; i < topn; i++) { best[i] = -1; bv[i] = -1e30f; }
        for (int i = 0; i < n_vocab; i++) {
            float v = logits[i];
            if (v <= bv[topn - 1]) continue;
            int j = topn - 1;
            while (j > 0 && v > bv[j - 1]) { bv[j] = bv[j - 1]; best[j] = best[j - 1]; j--; }
            bv[j] = v; best[j] = i;
        }
        for (int i = 0; i < topn; i++) {
            char buf[64];
            int bl = tok_decode(tok, best[i], buf, sizeof(buf));
            fprintf(stderr, "top %2d: id=%6d logit=%10.6f tok='%.*s'\n",
                    i + 1, best[i], bv[i], bl, buf);
        }
        if (o->dump_logits) {
            FILE *f = fopen(o->dump_logits, "wb");
            if (!f) { perror(o->dump_logits); }
            else {
                size_t wr = fwrite(logits, sizeof(float), (size_t)n_vocab, f);
                fclose(f);
                if (wr == (size_t)n_vocab)
                    fprintf(stderr, "wrote %d logits to %s\n", n_vocab, o->dump_logits);
            }
            opts_gov_stop(&qgov);
            free(ids); qwen4_free(m); return 0;
        }
    }

    int pos = len;
    sampler s;
    s.temp = o->temp; s.top_k = o->top_k; s.top_p = o->top_p; s.rep_pen = o->rep_pen; s.rng = o->seed;
    int gen = 0, n_eval = 0;
    double t_dec = 0.0, t_all = now_sec();
    /* MTP speculative loop. Invariant: the emitted text equals the plain loop
       (greedy, or sampling with the same seed). Cycle: emit the pending token; draft xhat for
       the next position from (mtp_h, pending token); verify [pending, xhat]
       in one batched forward; accept -> emit xhat plus the free row-1 token;
       reject -> roll back GDN/PLE state and emit the row-0 argmax instead. */
    if (o->mtp_spec) {
        if (!qwen4_spec_ok(m)) {
            if (!o->mtp_spec_auto)
                fprintf(stderr, "[mtp] --mtp-spec: MTP layer/batch workspace unavailable; normal loop\n");
        }
        else {
            /* sampling: tokens are drawn from the verify rows, so the output is
             * the plain loop's; the multi-guess paths compare argmax and stay
             * greedy-only */
            const int samp = s.temp > 0.0f || s.rep_pen != 1.0f;
            cpu_gov_update(&qgov, CPU_PHASE_DECODE, pos, 1);
            double t_spec0 = now_sec();
            int acc = 0, rej = 0, batch = 0, b3 = 0, acc2 = 0, rej2 = 0;
            double t_dr = 0, t_ver = 0, t_rj = 0, tq;
            int mtp_reproc = getenv("FOLD8_MTP_REPROCESS") != NULL;
            float *r0 = (float *) malloc(sizeof(float) * (size_t) n_vocab);
            int next = -1;
            if (r0) {
                next = qwen4_sample(m, logits, &s, ids, pos);
                if (!is_stop(tok, next)) {
                    char sb[64];
                    int sbl = tok_decode(tok, next, sb, sizeof(sb));
                    if (sbl > 0) { fwrite(sb, 1, (size_t) sbl, stdout); fflush(stdout); }
                    ids[pos++] = next;
                    gen++;
                } else {
                    next = -1;
                }
                /* FOLD8_MTP_K=<2..4>: chain up to K guesses and verify them in
                 * one batch; FOLD8_MTP_KP=<p> stops the chain at the first
                 * extra guess whose softmax top probability is below p. */
                const char *ke = getenv("FOLD8_MTP_K"), *kp = getenv("FOLD8_MTP_KP");
                const int gauto = ke && !strcmp(ke, "auto");
                const int gk = samp ? 1 : gauto ? 4 : ke && *ke ? (atoi(ke) > 4 ? 4 : atoi(ke)) : 1;
                guess_ctl gc; guess_init(&gc);
                long k_used[5] = {0};
                /* FOLD8_MTP_AB=<cycles>: alternate blocks of one guess and
                 * auto inside one run, so both see the same heat and cache */
                const char *abe = getenv("FOLD8_MTP_AB");
                const int abn = gauto && abe ? atoi(abe) : 0;
                double ab_ms[2] = {0}; long ab_tok[2] = {0}, ab_cyc[2] = {0};
                const double gp = kp && *kp ? atof(kp) : 0.0;
                float *kl = gk > 1 ? (float *) malloc(sizeof(float) * 5 * (size_t) n_vocab) : NULL;
                long k_try[4] = {0}, k_ok[4] = {0}, k_drafts = 0;
                while (kl && next >= 0 && gen < o->n_predict && pos + gk + 1 < n_ctx) {
                    tq = now_sec();
                    int ng = 0, row[5] = { next }, nd = 0, bin[4] = {0};
                    double ch[5] = { 1.0 };             /* P(first k guesses all right) */
                    int room = o->n_predict - gen;      /* tokens still wanted */
                    int want = gk < room ? gk : room;
                    const int arm = abn > 0 ? (batch / abn) & 1 : 1;
                    if (!arm && want > 1) want = 1;
                    for (int k = 0; k < want; k++) {
                        float *dl = qwen4_mtp_draft(m, row[k], qwen4_mtp_h(m), pos - 1 + k);
                        if (!dl) break;
                        k_drafts++;
                        int b = 0;
                        for (int v = 1; v < n_vocab; v++) if (dl[v] > dl[b]) b = v;
                        if (gauto) {
                            double z = 0;
                            for (int v = 0; v < n_vocab; v++) if (dl[v] > dl[b] - 16.0f) z += exp((double) (dl[v] - dl[b]));
                            bin[k] = guess_bin(1.0 / z);
                            ch[k + 1] = ch[k] * guess_p(&gc, k, bin[k]);
                        } else if (k > 0 && gp > 0.0) {
                            double z = 0;
                            for (int v = 0; v < n_vocab; v++) if (dl[v] > dl[b] - 16.0f) z += exp((double) (dl[v] - dl[b]));
                            if (1.0 / z < gp) break;
                        }
                        row[++ng] = b;
                        if (is_stop(tok, b)) break;
                        if (gauto && !guess_more(&gc, ch, ng, want)) break;
                    }
                    if (!ng) break;
                    nd = ng;
                    if (gauto && arm) ng = guess_pick(&gc, ch, nd);
                    k_used[ng]++;
                    double c_dr = now_sec() - tq; int gen0 = gen;
                    t_dr += c_dr; tq = now_sec();
                    qwen4_spec_snapshot(m);
                    if (qwen4_eval_verify_k(m, row, ng + 1, pos - 1, kl) != 0) break;
                    double c_ver = now_sec() - tq;
                    t_ver += c_ver;
                    batch++;
                    for (int r = 0; r <= ng; r++) {
                        const float *rl = kl + (size_t) r * n_vocab;
                        int v0 = 0;
                        for (int v = 1; v < n_vocab; v++) if (rl[v] > rl[v0]) v0 = v;
                        int hit = r < ng && v0 == row[r + 1];
                        if (r < ng) { k_try[r]++; k_ok[r] += hit; if (hit) acc++; else rej++;
                                      if (gauto) guess_seen(&gc, r, bin[r], hit); }
                        else if (gauto && ng == 0) guess_seen(&gc, 0, bin[0], v0 == row[1]);   /* unchecked guess, answer known */
                        if (r < ng && !hit) {
                            tq = now_sec();
                            qwen4_spec_reject_k(m, row, r);
                            t_rj += now_sec() - tq;
                        }
                        if (gen >= o->n_predict || is_stop(tok, v0)) { next = -1; break; }
                        char sb[64];
                        int sbl = tok_decode(tok, v0, sb, sizeof(sb));
                        if (sbl > 0) { fwrite(sb, 1, (size_t) sbl, stdout); fflush(stdout); }
                        ids[pos++] = v0; gen++; next = v0;
                        if (!hit) break;
                    }
                    if (gauto) guess_time(&gc, ng, nd, 1e3 * c_dr, 1e3 * c_ver, gen - gen0);
                    /* the first cycle of a block pays for the other arm: skip it */
                    if (abn > 0 && (batch - 1) % abn) { ab_ms[arm] += 1e3 * (c_dr + c_ver); ab_tok[arm] += gen - gen0; ab_cyc[arm]++; }
                    cpu_gov_pace_token(&qgov, pos);
                }
                if (kl) {
                    if (abn > 0 && ab_ms[0] > 0 && ab_ms[1] > 0)
                        fprintf(stderr, "[mtp] ab: one guess %.2f tok/s (%ld tok, %ld cycles), auto %.2f tok/s (%ld tok, %ld cycles), auto %+.1f%%\n",
                                1e3 * ab_tok[0] / ab_ms[0], ab_tok[0], ab_cyc[0], 1e3 * ab_tok[1] / ab_ms[1], ab_tok[1], ab_cyc[1],
                                100.0 * (ab_tok[1] / ab_ms[1] * ab_ms[0] / ab_tok[0] - 1));
                    if (gauto) fprintf(stderr, "[mtp] auto: cycles with 0..4 guesses checked %ld/%ld/%ld/%ld/%ld; check cost vs 2 tokens: 1=%.2f 3=%.2f 4=%.2f 5=%.2f (base %.0f ms)\n",
                            k_used[0], k_used[1], k_used[2], k_used[3], k_used[4], gc.r[1], gc.r[3], gc.r[4], gc.r[5], gc.base);
                    fprintf(stderr, "[mtp] k=%d p>=%.2f: %ld drafts;", gk, gp, k_drafts);
                    for (int k = 0; k < gk; k++) fprintf(stderr, " guess %d %ld/%ld", k + 1, k_ok[k], k_try[k]);
                    fprintf(stderr, "; %.2f tok/batch\n", batch ? (double) gen / batch : 0.0);
                    free(kl); kl = NULL;
                    if (gen >= o->n_predict) next = -1;
                }
                while (next >= 0 && gen < o->n_predict) {
                    if (pos + 1 >= n_ctx) break;
                    tq = now_sec();
                    float *dl = qwen4_mtp_draft(m, next, qwen4_mtp_h(m), pos - 1);
                    if (!dl) break;
                    int xhat = 0;
                    { float bv = dl[0];
                      for (int v = 1; v < n_vocab; v++) if (dl[v] > bv) { bv = dl[v]; xhat = v; } }
                    ids[pos] = xhat; /* provisional; a reject overwrites it */
                    static int confl = -1;
                    static float k2th = -1.0f, k2p2 = 0.0f;
                    if (confl < 0) {
                        confl = getenv("FOLD8_MTP_CONF") != NULL;
                        /* FOLD8_MTP_K2=<p>: when the draft's softmax top
                         * probability is >= p, chain a second draft and
                         * verify 3 tokens in one batch (0/unset = off) */
                        const char *e = getenv("FOLD8_MTP_K2");
                        k2th = e && *e && !samp ? (float) atof(e) : 0.0f;
                        e = getenv("FOLD8_MTP_K2_P2");
                        k2p2 = e && *e ? (float) atof(e) : 0.0f;
                    }
                    float dprob = 0.0f;
                    if (confl || k2th > 0.0f) { /* draft softmax top probability */
                        float bv = dl[xhat]; double z = 0;
                        for (int v = 0; v < n_vocab; v++) z += exp((double)(dl[v] - bv));
                        dprob = (float)(1.0 / z);
                    }
                    if (k2th > 0.0f && dprob >= k2th && pos + 2 < n_ctx &&
                        gen + 2 < o->n_predict && !is_stop(tok, xhat)) {
                        /* second chained draft: MTP layer on its own output h */
                        float *dl2 = qwen4_mtp_draft(m, xhat, qwen4_mtp_h(m), pos);
                        int xhat2 = -1;
                        float p2 = 1.0f;
                        if (dl2) {
                            float bv = dl2[0]; xhat2 = 0;
                            for (int v = 1; v < n_vocab; v++) if (dl2[v] > bv) { bv = dl2[v]; xhat2 = v; }
                            if (k2p2 > 0.0f) {
                                double z = 0;
                                for (int v = 0; v < n_vocab; v++) z += exp((double)(dl2[v] - bv));
                                p2 = (float)(1.0 / z);
                            }
                        }
                        if (xhat2 >= 0 && p2 >= k2p2) {
                            int row0 = next;
                            ids[pos + 1] = xhat2;
                            t_dr += now_sec() - tq; tq = now_sec();
                            qwen4_spec_snapshot(m);
                            qwen4_eval_verify(m, ids + pos - 1, 3, pos - 1, r0);
                            t_ver += now_sec() - tq;
                            batch++; b3++;
                            int v0 = 0;
                            { float bv = r0[0];
                              for (int v = 1; v < n_vocab; v++) if (r0[v] > bv) { bv = r0[v]; v0 = v; } }
                            if (confl) fprintf(stderr, "[mtp-conf3] %.4f %.4f %d", dprob, p2, v0 == xhat);
                            if (v0 != xhat) {
                                if (confl) fprintf(stderr, "\n");
                                rej++;
                                tq = now_sec();
                                qwen4_spec_reject(m, row0);
                                t_rj += now_sec() - tq;
                                if (is_stop(tok, v0)) { next = -1; break; }
                                char sb[64];
                                int sbl = tok_decode(tok, v0, sb, sizeof(sb));
                                if (sbl > 0) { fwrite(sb, 1, (size_t) sbl, stdout); fflush(stdout); }
                                ids[pos] = v0; pos++; gen++; next = v0;
                                cpu_gov_pace_token(&qgov, pos);
                                continue;
                            }
                            acc++;
                            { char sb[64];
                              int sbl = tok_decode(tok, xhat, sb, sizeof(sb));
                              if (sbl > 0) { fwrite(sb, 1, (size_t) sbl, stdout); fflush(stdout); } }
                            pos++; gen++;
                            qwen4_verify_row1_logits(m, r0);
                            int v1 = 0;
                            { float bv = r0[0];
                              for (int v = 1; v < n_vocab; v++) if (r0[v] > bv) { bv = r0[v]; v1 = v; } }
                            if (confl) fprintf(stderr, " %d\n", v1 == xhat2);
                            if (v1 != xhat2) {
                                rej2++;
                                tq = now_sec();
                                qwen4_spec_reject_row1(m, row0, xhat);
                                t_rj += now_sec() - tq;
                                if (is_stop(tok, v1)) { next = -1; break; }
                                char sb[64];
                                int sbl = tok_decode(tok, v1, sb, sizeof(sb));
                                if (sbl > 0) { fwrite(sb, 1, (size_t) sbl, stdout); fflush(stdout); }
                                ids[pos] = v1; pos++; gen++; next = v1;
                                cpu_gov_pace_token(&qgov, pos);
                                continue;
                            }
                            acc2++;
                            if (is_stop(tok, xhat2)) { next = -1; break; }
                            { char sb[64];
                              int sbl = tok_decode(tok, xhat2, sb, sizeof(sb));
                              if (sbl > 0) { fwrite(sb, 1, (size_t) sbl, stdout); fflush(stdout); } }
                            pos++; gen++;
                            int f = 0;
                            { const float *rl = qwen4_logits(m); float bv = rl[0];
                              for (int v = 1; v < n_vocab; v++) if (rl[v] > bv) { bv = rl[v]; f = v; } }
                            if (gen >= o->n_predict || is_stop(tok, f) || pos + 1 >= n_ctx) { next = -1; break; }
                            { char sb[64];
                              int sbl = tok_decode(tok, f, sb, sizeof(sb));
                              if (sbl > 0) { fwrite(sb, 1, (size_t) sbl, stdout); fflush(stdout); } }
                            ids[pos++] = f; gen++; next = f;
                            cpu_gov_pace_token(&qgov, pos);
                            continue;
                        }
                        /* second draft not confident: fall through to T=2 */
                    }
                    t_dr += now_sec() - tq; tq = now_sec();
                    int dbg = getenv("FOLD8_MTP_DEBUG") != NULL;
                    double sum0 = dbg ? qwen4_spec_state_sum(m) : 0.0;
                    qwen4_spec_snapshot(m);
                    qwen4_eval_verify(m, ids + pos - 1, 2, pos - 1, r0);
                    t_ver += now_sec() - tq;
                    batch++;
                    int v0 = qwen4_sample(m, r0, &s, ids, pos);
                    if (dbg)
                        fprintf(stderr,
                            "[mtp-dbg] pos=%d next=%d xhat=%d v0=%d ids=[%d %d] "
                            "sum0=%.6f sumV=%.6f\n",
                            pos, next, xhat, v0, ids[pos - 1], ids[pos],
                            sum0, qwen4_spec_state_sum(m));
                    if (confl) fprintf(stderr, "[mtp-conf] %.4f %d\n", dprob, v0 == xhat);
                    if (v0 == xhat) {
                        acc++;
                        if (is_stop(tok, xhat)) { next = -1; break; }
                        char sb[64];
                        int sbl = tok_decode(tok, xhat, sb, sizeof(sb));
                        if (sbl > 0) { fwrite(sb, 1, (size_t) sbl, stdout); fflush(stdout); }
                        pos++;
                        gen++;
                        int f = qwen4_sample(m, qwen4_logits(m), &s, ids, pos);
                        if (dbg) fprintf(stderr, "[mtp-dbg]   accept: free f=%d\n", f);
                        if (gen >= o->n_predict || is_stop(tok, f) || pos + 1 >= n_ctx) { next = -1; break; }
                        char sb2[64];
                        int sbl2 = tok_decode(tok, f, sb2, sizeof(sb2));
                        if (sbl2 > 0) { fwrite(sb2, 1, (size_t) sbl2, stdout); fflush(stdout); }
                        ids[pos++] = f;
                        gen++;
                        next = f;
                    } else {
                        rej++;
                        tq = now_sec();
                        if (mtp_reproc) {
                            /* legacy path: rollback to the pre-batch state and
                               re-forward row 0 sequentially (bit-identical to
                               the plain greedy forward of that token) */
                            qwen4_spec_rollback(m);
                            qwen4_spec_reprocess_row0(m, next, pos - 1);
                        } else {
                            /* default: row 0 was a real, kept token - restore
                               the post-row-0 checkpoint taken inside the
                               verify batch; only row 1 is undone */
                            qwen4_spec_reject(m, next);
                        }
                        t_rj += now_sec() - tq;
                        if (is_stop(tok, v0)) { next = -1; break; }
                        char sb[64];
                        int sbl = tok_decode(tok, v0, sb, sizeof(sb));
                        if (sbl > 0) { fwrite(sb, 1, (size_t) sbl, stdout); fflush(stdout); }
                        ids[pos] = v0;
                        pos++;
                        gen++;
                        next = v0;
                    }
                    cpu_gov_pace_token(&qgov, pos);
                }
                free(r0);
            }
            double t_spec = now_sec() - t_spec0;
            fprintf(stderr, "[mtp] spec: %d batches, %d accept, %d reject (%.1f%%), %.2f tok/s\n",
                    batch, acc, rej, batch ? 100.0 * acc / batch : 0.0,
                    t_spec > 0 ? gen / t_spec : 0.0);
            if (b3)
                fprintf(stderr, "[mtp] k2: %d three-token batches, 2nd draft %d accept / %d reject\n",
                        b3, acc2, rej2);
            qwen4_mtp_fill_report();
            if (batch)
                fprintf(stderr, "[mtp] per cycle ms: draft %.1f verify %.1f reject %.1f (per reject %.1f)\n",
                        1e3 * t_dr / batch, 1e3 * t_ver / batch, 1e3 * t_rj / batch,
                        rej ? 1e3 * t_rj / rej : 0.0);
            fprintf(stderr, "\nprefill: %d tok in %.3f s = %.2f tok/s\n",
                    len, t_prefill, (double) len / t_prefill);
            fprintf(stderr, "decode : %d tok (%d batches) in %.3f s = %.2f tok/s\n",
                    gen, batch, t_spec, t_spec > 0 ? (double) gen / t_spec : 0.0);
            fprintf(stderr, "total  : %.3f s, rss %.0f MB\n", now_sec() - t_all, rss_mb());
            opts_gov_stop(&qgov);
            if (getenv("FOLD8_VPROBE") && pos >= 8 && pos + 9 < n_ctx) {
                /* verify-cost probe (2026-12-23): warm cache, real position;
                 * T rows of recent real tokens, state rolled back each time */
                float *lf = (float *) malloc(sizeof(float) * (size_t) qwen4_n_vocab(m));
                static const int Ts[] = { 1, 2, 3, 4, 6, 8, 2, 1 };
                for (int k = 0; lf && k < (int)(sizeof Ts / sizeof Ts[0]); k++) {
                    int T = Ts[k];
                    double best = 1e9, sum = 0;
                    for (int r = 0; r < 4; r++) {
                        qwen4_spec_snapshot(m);
                        double tv = now_sec();
                        qwen4_eval_verify(m, ids + pos - 8 + r, T, pos, lf);
                        double dt = now_sec() - tv;
                        qwen4_spec_rollback(m);
                        sum += dt; if (dt < best) best = dt;
                    }
                    fprintf(stderr, "[vprobe] T=%d verify ms: mean %.1f best %.1f\n", T, 250 * sum, 1e3 * best);
                }
                free(lf);
            }
            free(ids);
            qwen4_free(m);
            return 0;
        }
    }
    /* MTP probe (observation only, generation unchanged): after each sample,
       draft the token after it from the residual captured by the eval that
       processed the previous token; compare against the next actual sample. */
    int mtp_on = 0;
    if (o->mtp_probe) {
        mtp_on = qwen4_mtp_ok(m);
        if (!mtp_on) fprintf(stderr, "[mtp] probe requested but no MTP layer loaded\n");
    }
    int mtp_pred = -1, mtp_pred_pos = -1, mtp_acc = 0, mtp_cmp = 0;
    cpu_gov_update(&qgov, CPU_PHASE_DECODE, pos, 1);
    for (int i = 0; i < o->n_predict; i++) {
        int next = qwen4_sample(m, logits, &s, ids, pos);
        if (is_stop(tok, next)) break;
        if (mtp_on && mtp_pred >= 0) {
            mtp_cmp++;
            int ok = (mtp_pred == next);
            if (ok) mtp_acc++;
            fprintf(stderr, "[mtp] draft@%d pred=%d actual=%d @%d %s\n",
                    mtp_pred_pos, mtp_pred, next, pos, ok ? "ACCEPT" : "reject");
        }
        char buf[64];
        int bl = tok_decode(tok, next, buf, sizeof(buf));
        if (bl > 0) { fwrite(buf, 1, (size_t)bl, stdout); fflush(stdout); }
        if (mtp_on) {
            /* `next` sits at position `pos`; mtp_h is h_{pos-1} (captured by
               the eval that processed ids[pos-1], or prefill for i=0). */
            float *dl = qwen4_mtp_draft(m, next, qwen4_mtp_h(m), pos);
            mtp_pred = -1;
            if (dl) {
                float bv = -1e30f;
                int bi = -1;
                for (int v = 0; v < qwen4_n_vocab(m); v++)
                    if (dl[v] > bv) { bv = dl[v]; bi = v; }
                mtp_pred = bi;
                mtp_pred_pos = pos + 1;
            }
        }
        ids[pos++] = next;
        gen++;
        if (pos >= n_ctx || i + 1 >= o->n_predict) break;
        double td = now_sec();
        logits = qwen4_eval(m, &ids[pos - 1], 1, pos - 1);
        t_dec += now_sec() - td;
        n_eval++;
        cpu_gov_pace_token(&qgov, pos);
    }
    if (mtp_on && mtp_cmp)
        fprintf(stderr, "[mtp] probe: %d/%d accepted (%.1f%%)\n",
                mtp_acc, mtp_cmp, 100.0 * (double) mtp_acc / (double) mtp_cmp);
    double t_total = now_sec() - t_all;
    fprintf(stderr, "\n");
    fprintf(stderr, "prefill: %d tok in %.3f s = %.2f tok/s\n", len, t_prefill, (double)len / t_prefill);
    fprintf(stderr, "decode : %d tok (%d fwd) in %.3f s = %.2f tok/s\n",
            gen, n_eval, t_dec, t_dec > 0 ? (double)n_eval / t_dec : 0.0);
    fprintf(stderr, "total  : %.3f s, rss %.0f MB\n", t_total, rss_mb());
    opts_gov_stop(&qgov);
    free(ids);
    qwen4_free(m);
    return 0;
}

/* ---- one chat loop for the models of engine.h; Qwen4 has its own ---- */
/* FOLD8_STATE_TEST=n: read the prompt in two parts, split after n tokens, with the state taken there (and
 * the rows in front of it). Other tokens are read in between and everything is cleared: the output must be
 * the same bits, and so must the words that follow. */
static int state_test(engine *e, const opts *o, int n) {
    const int C = e->n_ctx; int *ids = (int *) malloc(sizeof(int) * (size_t) (C + 32)), *h = (int *) malloc(sizeof(int) * (size_t) (C + 32)), np = tok_encode((tokenizer *) e->fmt.tok, o->prompt, ids, C, 1), bad = 0;
    if (np < n + 8 || np + 64 > C) { fprintf(stderr, "[state] the prompt has %d tokens\n", np); return 1; }
    const size_t sb = e->state(e, ST_SIZE, n, NULL), rb = e->rows(e, ST_SIZE, 0, n, NULL), eb = e->state(e, ST_SIZE, np, NULL); char *st = malloc(sb), *rw = malloc(rb), *a = malloc(eb), *b = malloc(eb); int want[24], got[24];
    if (!sb || !st || !rw || !a || !b) return 1;
    for (int pass = 0; pass < 3; pass++) {
        if (!pass) { if (e->read(e, ids, n, 0) || e->state(e, ST_SAVE, n, st) != sb || e->rows(e, ST_SAVE, 0, n, rw) != rb) return 1; }
        else {
            if (pass == 1) { e->state(e, ST_LOAD, n, st); e->read(e, ids + 3, np - n < n ? np - n : n, n); }         /* the rows behind n are overwritten, those before stay */
            else { e->read(e, ids + 5, n, 0); e->rows(e, ST_LOAD, 0, n, rw); }           /* another conversation */
            e->state(e, ST_LOAD, n, st);
        }
        if (e->read(e, ids + n, np - n, n)) return 1;
        e->state(e, ST_SAVE, np, pass ? b : a); memcpy(h, ids, sizeof(int) * (size_t) np);
        sampler s = { 0, 1, 1, 1, 1 }; h[np] = e->sample(e, &s, h, np); if (h[np] < 0) return 1; int *t = pass ? got : want, at = np, k;
        for (t[0] = h[np], k = 1; k < 24;) { int done, m = e->step(e, &s, h, at, 24 - k, &done); if (m < 1) return 1; for (int i = 0; i < m && k < 24; i++) t[k++] = h[at + 1 + i]; at += m; }
        if (pass) { const int same = !memcmp(a, b, eb), words = !memcmp(want, got, sizeof want); fprintf(stderr, "[state] %s: state %s, next 24 tokens %s\n", pass == 1 ? "after other text      " : "other conversation    ", same ? "identical" : "DIFFERS", words ? "identical" : "DIFFER"); bad += !same || !words; }
    }
    fprintf(stderr, "[state] %.1f MB at %d tokens, rows %.1f KB per token\n", sb * 1e-6, n, rb * 1e-3 / n);
    free(st); free(rw); free(a); free(b); free(h); free(ids); return bad;
}
static int run_engine(engine *e, const opts *o, const char *ids_out) {
    { const int t = q4_env_int_main("FOLD8_STATE_TEST", 0); if (t > 0) return state_test(e, o, t); }
    cpu_gov gov;
    opts_gov_start(o, &gov, e->pool);
    e->gov = gov.active ? &gov : NULL;
    if (o->serve) { int rc = serve(e, o); opts_gov_stop(&gov); e->gov = NULL; return rc; }
    const int C = e->n_ctx, ink = e->fmt.kind == CHAT_INKLING; const char *io = getenv(ids_out); FILE *idout = io && *io ? fopen(io, "w") : NULL;
    int pos = 0, first = 1, left = -1, *hist = (int *) malloc(sizeof(int) * (size_t) (C + 32)), *ids = (int *) malloc(sizeof(int) * (size_t) (C + 32));      /* left: token of the last reply that is not evaluated */
    sampler s = { o->temp, o->top_k, o->top_p, o->rep_pen, o->seed };
    for (;;) {
        char *msg = NULL;
        if (o->chat) {
            printf("\n> "); fflush(stdout); msg = read_user_msg(); if (!msg || !strcmp(msg, "/exit") || !strcmp(msg, "/quit")) break;
            if (!strcmp(msg, "/reset")) { pos = 0; first = 1; left = -1; free(msg); continue; }
            if (att_line(msg)) { free(msg); continue; }
            if (!msg[0]) { free(msg); continue; }
        }
        char *u = att_join(msg ? msg : o->prompt, !ink), *text; int n = 0;
        if (o->raw) { text = (char *) malloc(strlen(u) + 8); sprintf(text, "%s%s", e->fmt.kind == CHAT_GEMMA ? "<bos>" : "", u); }
        else text = chat_turn(&e->fmt, first, o->system, att_pic, u, o->think);
        if (left >= 0) ids[n++] = left;
        const int k = media_encode((tokenizer *) e->fmt.tok, text, ids + n, C - n, 1); n = k < 1 ? k : n + k; free(text); free(msg); free(u); free(att_pic); att_pic = NULL; first = 0; left = -1;
        if (o->dump_tokens) { printf("%d\n", n); for (int i = 0; i < n; i++) printf("%d%c", ids[i], i + 1 == n ? '\n' : ' '); opts_gov_stop(&gov); e->gov = NULL; free(hist); free(ids); return 0; }
        if (n < 1 || pos + n + 2 > C) { fprintf(stderr, "[prompt does not fit the context of %d tokens]\n", C); if (o->chat) { pos = 0; first = 1; continue; } opts_gov_stop(&gov); e->gov = NULL; free(hist); free(ids); return 1; }
        double t0 = now_sec(); if (e->read(e, ids, n, pos)) { opts_gov_stop(&gov); e->gov = NULL; free(hist); free(ids); return 1; }
        memcpy(hist + pos, ids, sizeof(int) * (size_t) n); pos += n; double t1 = now_sec(); if (e->stats) e->stats(e, n);
        int g = 0, lim = o->n_predict_set ? o->n_predict : o->chat ? 1024 : o->n_predict, at = pos, fresh = 1, stop = 0; char piece[512];
        hist[pos] = e->sample(e, &s, hist, pos);
        if (hist[pos] < 0) { opts_gov_stop(&gov); e->gov = NULL; free(hist); free(ids); return 1; }
        for (;;) {
            for (int i = 0; i < fresh && !stop; i++) {
                const int id = hist[at + i]; g++;
                if (engine_stops(e, id)) { stop = 1; break; }
                const char *w = e->fmt.tok->tokens[id];
                if (ink && !strcmp(w, "<|content_thinking|>")) printf("[thinking] "); else if (ink && !strcmp(w, "<|end_message|>")) printf("\n");
                else if (!ink || strncmp(w, "<|", 2)) { int L = tok_decode((tokenizer *) e->fmt.tok, id, piece, sizeof piece); fwrite(piece, 1, (size_t) L, stdout); }
                fflush(stdout); if (idout) fprintf(idout, "%d ", id);
                if (g >= lim || at + i + 2 >= C) { stop = 1; if (at + i >= pos) left = id; }
            }
            if (stop) break;
            const int p = at + fresh - 1; fresh = e->step(e, &s, hist, p, lim - g, &pos); if (fresh < 1) return 1;
            at = p + 1;
        }
        double t2 = now_sec(); printf("\n"); fflush(stdout); int tok = 0;
        fprintf(stderr, "[prompt %d tok, %.2f tok/s | reply %d tok, %.2f tok/s | rss %.0f MB]\n", n, n / (t1 - t0), g, g / (t2 - t1), rss_mb());
        for (int i = 0; i < ENGINE_STEP; i++) tok += i * e->accepted[i];
        if (e->steps && e->guessed) {
            fprintf(stderr, "[draft: %d of %d accepted, %.2f tokens per step, drafting %.0f%% of the time; steps by accepted count", tok, e->guessed, (double) g / e->steps, 100 * e->draft_s / (t2 - t1));
            for (int i = 0; i < ENGINE_STEP; i++) fprintf(stderr, " %d", e->accepted[i]);
            fprintf(stderr, "]\n");
        }
        if (e->stats) e->stats(e, g);
        if (!o->chat) break;
    }
    opts_gov_stop(&gov);
    e->gov = NULL;
    free(hist); free(ids); return 0;
}

/* ---- Inkling 2 Mini ---- */
/* INK2_IDS=<file of token ids>: evaluate them (INK2_T tokens per call, default the
 * batch) and write every row of logits to INK2_LOGITS, for tools/logit_cmp.py */
static int ink2_test(ink2 *m, const char *idf) {
    char *t = read_file(idf); if (!t) return 1;
    int cap = ink2_n_ctx(m), *ids = (int *) malloc(sizeof(int) * (size_t) cap), n = 0;
    char *sp = NULL;
    for (char *p = strtok_r(t, " \n", &sp); p && n < cap; p = strtok_r(NULL, " \n", &sp)) ids[n++] = atoi(p);
    const char *of = getenv("INK2_LOGITS"), *ts = getenv("INK2_T"); FILE *f = of ? fopen(of, "wb") : NULL;
    int T = ts ? atoi(ts) : ink2_batch(m), V = ink2_n_vocab(m); float *l = (float *) malloc(sizeof(float) * (size_t) V * (size_t) T);
    double t0 = now_sec();
    for (int o = 0; o < n; o += T) {
        int k = n - o < T ? n - o : T;
        if (ink2_eval(m, ids + o, k, o, f ? k : 1, l)) return 1;
        if (f) fwrite(l, 4, (size_t) V * (size_t) k, f);
    }
    double dt = now_sec() - t0;
    fprintf(stderr, "evaluated %d tokens, %d per call: %.2f s, %.2f tok/s\n", n, T, dt, n / dt);
    ink2_stats(m, n); if (f) fclose(f); return 0;
}
static int run_ink2(const opts *o) {
    if (att_start(o, MEDIA_INKLING)) return 1;
    ink2 *m = ink2_load(o->model, o->ctx, o->threads, o->batch);
    if (!m) { fprintf(stderr, "failed to load model\n"); return 1; }
    const char *idf = getenv("INK2_IDS");
    if (idf && *idf) return ink2_test(m, idf);
    if (media_check(ink2_n_embd(m))) return 1;
    /* DSpark draft: --engram <file>, else a dspark-*.gguf next to the model */
    int spec = 0; char dp[1024] = "";
    if (!o->no_mtp_spec) {
        if (o->engram) snprintf(dp, sizeof dp, "%s", o->engram);
        else {
            const char *sl = strrchr(o->model, '/'); int dl = sl ? (int) (sl - o->model) : 1; glob_t gl; char pat[1024];
            snprintf(pat, sizeof pat, "%.*s/dspark-*.gguf", dl, sl ? o->model : ".");
            if (!glob(pat, 0, NULL, &gl)) { snprintf(dp, sizeof dp, "%s", gl.gl_pathv[0]); globfree(&gl); }
        }
        if (dp[0]) spec = ink2_draft_load(m, dp) == 0;
    }
    engine e; engine_ink2(&e, m, spec); const int rc = run_engine(&e, o, "INK2_IDS_OUT");
    ink2_free(m); return rc;
}

/* ---- Gemma 4 ---- */
/* GEMMA_IDS=<token ids>: evaluate (GEMMA_T per call), logits to GEMMA_LOGITS; GEMMA_ROLL=1 evaluates wrong tokens first */
static int gemma_test(gemma *m, const char *idf) {
    char *t = read_file(idf); if (!t) return 1;
    int *ids = (int *) malloc(sizeof(int) * 65536), n = 0; char *sp = NULL; for (char *p = strtok_r(t, " \n", &sp); p && n < 65536; p = strtok_r(NULL, " \n", &sp)) ids[n++] = atoi(p);
    const char *of = getenv("GEMMA_LOGITS"), *ts = getenv("GEMMA_T"); FILE *f = of && *of ? fopen(of, "wb") : NULL; int T = ts ? atoi(ts) : gemma_batch(m), V = gemma_n_vocab(m), roll = getenv("GEMMA_ROLL") != NULL;
    float *l = (float *) malloc(sizeof(float) * (size_t) V * (size_t) (f ? T : 8)); double t0 = now_sec();
    for (int o = 0; o < n; o += T) {
        int k = n - o < T ? n - o : T;
        if (roll && o + 6 < n) { int w[6] = { ids[o], 100, 200, 300, 400, 500 }; if (gemma_eval(m, w, 6, o, 0, NULL)) return 1; }
        if (gemma_eval(m, ids + o, k, o, f ? k : o + k == n, l)) return 1;
        if (f) fwrite(l, 4, (size_t) V * (size_t) k, f);
    }
    double dt = now_sec() - t0; fprintf(stderr, "evaluated %d tokens, %d per call: %.2f s, %.2f tok/s\n", n, T, dt, n / dt); gemma_stats(m, n); if (f) fclose(f); return 0;
}
static int run_gemma(const opts *o) {
    if (att_start(o, MEDIA_GEMMA)) return 1;
    const char *de = getenv("GEMMA_DRAFT"); const int nd = o->no_mtp_spec ? 0 : de && *de ? atoi(de) : 7; char dp[1024] = "";
    if (nd > 0) { const char *sl = strrchr(o->model, '/'); char pat[1024]; glob_t G; snprintf(pat, sizeof pat, "%.*smtp-*.gguf", sl ? (int) (sl - o->model + 1) : 0, o->model); if (!glob(pat, 0, NULL, &G)) { snprintf(dp, sizeof dp, "%s", G.gl_pathv[0]); globfree(&G); } }
    const int pic = o->chat || o->serve ? 1120 : media_largest();
    gemma *m = gemma_load(o->model, dp, o->ctx, o->threads, pic > o->batch ? pic : o->batch); if (!m) { fprintf(stderr, "failed to load model\n"); return 1; }
    const char *idf = getenv("GEMMA_IDS"); if (idf && *idf) return gemma_test(m, idf);
    if (media_check(gemma_n_embd(m))) return 1;
    engine e; engine_gemma(&e, m, o->ctx, nd > 0); const int rc = run_engine(&e, o, "GEMMA_IDS_OUT");
    gemma_free(m); return rc;
}

/* ---- Dory 2.0 ---- */
/* DORY_IDS=<token ids>: evaluate (DORY_T per call) and write all logits to DORY_LOGITS.
 * DORY_ROLL=1: evaluate wrong tokens after every call first, to test taking tokens back */
static int dory_test(dory *m, const char *idf) {
    char *t = read_file(idf); if (!t) return 1;
    int *ids = (int *) malloc(sizeof(int) * 65536), n = 0; char *sp = NULL; for (char *p = strtok_r(t, " \n", &sp); p && n < 65536; p = strtok_r(NULL, " \n", &sp)) ids[n++] = atoi(p);
    const char *of = getenv("DORY_LOGITS"), *ts = getenv("DORY_T"); FILE *f = of && *of ? fopen(of, "wb") : NULL; int T = ts ? atoi(ts) : dory_batch(m), V = dory_n_vocab(m), roll = getenv("DORY_ROLL") != NULL;
    float *l = (float *) malloc(sizeof(float) * (size_t) V * (size_t) T); double t0 = now_sec();
    for (int o = 0; o < n; o += T) {
        int k = n - o < T ? n - o : T;
        if (roll && o + 6 < n) { int w[6] = { ids[o], 100, 200, 300, 400, 500 }; if (dory_eval(m, DORY_DRAFT, w, 3, o, o, 0, NULL) || dory_eval(m, DORY_MAIN, w, 6, o, o, 0, NULL)) return 1; }
        if (dory_eval(m, DORY_MAIN, ids + o, k, o, o + k, f ? k : 1, l)) return 1;
        if (roll && dory_eval(m, DORY_DRAFT, ids + o, k, o, o + k, 0, NULL)) return 1;
        if (f) fwrite(l, 4, (size_t) V * (size_t) k, f);
    }
    double dt = now_sec() - t0; fprintf(stderr, "evaluated %d tokens, %d per call: %.2f s, %.2f tok/s\n", n, T, dt, n / dt); dory_stats(m, n); if (f) fclose(f); return 0;
}
static int run_dory(const opts *o) {
    if (att_start(o, MEDIA_NONE)) return 1;
    dory *m = dory_load(o->model, o->ctx, o->threads, o->batch, o->loops, o->last_loop_kv); if (!m) { fprintf(stderr, "failed to load model\n"); return 1; }
    const char *idf = getenv("DORY_IDS"); if (idf && *idf) return dory_test(m, idf);
    engine e; engine_dory(&e, m, o->ctx, !o->no_mtp_spec); const int rc = run_engine(&e, o, "DORY_IDS_OUT");
    dory_free(m); return rc;
}

int main(int argc, char **argv) {
    opts o;
    memset(&o, 0, sizeof(o));
    cpu_tier_cfg_init(&o.tiers);
    o.n_predict = 128; o.ctx = 2048; o.threads = default_threads(); o.threads_f = (double)o.threads; o.batch = 256;
    o.temp = 0.7f; o.top_k = 40; o.top_p = 0.95f; o.rep_pen = 1.0f;
    o.seed = 0; o.bench_pp = 128; o.bench_tg = 32;
    o.cpu_period_ms = 25; o.thermal_target = 0.85;
    {
        const char *v;
        if (env_double("FOLD8_THREADS", &o.threads_f) > 0) {
            if (o.threads_f < 0.01) o.threads_f = 0.01;
            o.threads_set = 1;
        }
        (void)env_double("FOLD8_PREFILL_T", &o.prefill_t);
        (void)env_double("FOLD8_DECODE_T", &o.decode_t);
        (void)env_nonneg_double("FOLD8_PT", &o.tiers.global_t[CPU_TIER_P]);
        (void)env_nonneg_double("FOLD8_PR", &o.tiers.global_t[CPU_TIER_PR]);
        (void)env_nonneg_double("FOLD8_PRT", &o.tiers.global_t[CPU_TIER_PR]);
        (void)env_nonneg_double("FOLD8_PREFILL_PT", &o.tiers.phase_t[CPU_PHASE_PREFILL][CPU_TIER_P]);
        (void)env_nonneg_double("FOLD8_PREFILL_PR", &o.tiers.phase_t[CPU_PHASE_PREFILL][CPU_TIER_PR]);
        (void)env_nonneg_double("FOLD8_PREFILL_PRT", &o.tiers.phase_t[CPU_PHASE_PREFILL][CPU_TIER_PR]);
        (void)env_nonneg_double("FOLD8_DECODE_PT", &o.tiers.phase_t[CPU_PHASE_DECODE][CPU_TIER_P]);
        (void)env_nonneg_double("FOLD8_DECODE_PR", &o.tiers.phase_t[CPU_PHASE_DECODE][CPU_TIER_PR]);
        (void)env_nonneg_double("FOLD8_DECODE_PRT", &o.tiers.phase_t[CPU_PHASE_DECODE][CPU_TIER_PR]);
        if ((v = getenv("FOLD8_CPU_LIMIT")) && *v &&
            cpu_gov_parse_limit(v, &o.cpu_limit_pct, &o.cpu_limit_cpus) != 0)
            fprintf(stderr, "invalid FOLD8_CPU_LIMIT: %s; using default\n", v);
        if ((v = getenv("FOLD8_PREFILL_CPU_LIMIT")) && *v &&
            cpu_gov_parse_limit(v, &o.tiers.phase_limit_pct[CPU_PHASE_PREFILL], &o.tiers.phase_limit_cpus[CPU_PHASE_PREFILL]) != 0)
            fprintf(stderr, "invalid FOLD8_PREFILL_CPU_LIMIT: %s; using default\n", v);
        if ((v = getenv("FOLD8_DECODE_CPU_LIMIT")) && *v &&
            cpu_gov_parse_limit(v, &o.tiers.phase_limit_pct[CPU_PHASE_DECODE], &o.tiers.phase_limit_cpus[CPU_PHASE_DECODE]) != 0)
            fprintf(stderr, "invalid FOLD8_DECODE_CPU_LIMIT: %s; using default\n", v);
        if ((v = getenv("FOLD8_PT_LIMIT")) && *v &&
            cpu_gov_parse_limit(v, &o.tiers.tier_limit_pct[CPU_TIER_P], &o.tiers.tier_limit_cpus[CPU_TIER_P]) != 0)
            fprintf(stderr, "invalid FOLD8_PT_LIMIT: %s; using default\n", v);
        if ((v = getenv("FOLD8_PR_LIMIT")) && *v &&
            cpu_gov_parse_limit(v, &o.tiers.tier_limit_pct[CPU_TIER_PR], &o.tiers.tier_limit_cpus[CPU_TIER_PR]) != 0)
            fprintf(stderr, "invalid FOLD8_PR_LIMIT: %s; using default\n", v);
        if ((v = getenv("FOLD8_PRT_LIMIT")) && *v &&
            cpu_gov_parse_limit(v, &o.tiers.tier_limit_pct[CPU_TIER_PR], &o.tiers.tier_limit_cpus[CPU_TIER_PR]) != 0)
            fprintf(stderr, "invalid FOLD8_PRT_LIMIT: %s; using default\n", v);
        if ((v = getenv("FOLD8_TUNE")) && *v) {
            if (!strcmp(v, "auto") || !strcmp(v, "1")) o.tune_auto = 1;
            else if (!strcmp(v, "off") || !strcmp(v, "0")) o.tune_auto = 0;
            else fprintf(stderr, "invalid FOLD8_TUNE: %s; using default\n", v);
        }
        if ((v = getenv("FOLD8_CPU_PERIOD")) && *v) o.cpu_period_ms = atoi(v);
        if ((v = getenv("FOLD8_CPU_PERIOD_MS")) && *v) o.cpu_period_ms = atoi(v);
        if ((v = getenv("FOLD8_CPU_DYN")) && *v) o.cpu_dyn_mode = cpu_gov_parse_mode(v);
        if ((v = getenv("FOLD8_CPU_DYN_STYLE")) && *v) o.cpu_dyn_style = cpu_gov_parse_style(v);
        (void)env_double("FOLD8_CPU_DYN_MIN", &o.cpu_dyn_min);
        (void)env_double("FOLD8_CPU_DYN_MAX", &o.cpu_dyn_max);
        if (env_double("FOLD8_THERMAL_TARGET", &o.thermal_target) > 0 && !o.cpu_dyn_mode)
            o.cpu_dyn_mode = CPU_GOV_COOL;
    }

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
#define NEXT() (i + 1 < argc ? argv[++i] : (fprintf(stderr, "missing value for %s\n", a), exit(1), (char*)0))
        if (!strcmp(a, "--model") || !strcmp(a, "-m")) o.model = NEXT();
        else if (!strcmp(a, "-p") || !strcmp(a, "--prompt")) o.prompt = NEXT();
        else if (!strcmp(a, "--prompt-file")) o.prompt_file = NEXT();
        else if (!strcmp(a, "--system")) o.system = NEXT();
        else if (!strcmp(a, "--engram")) o.engram = NEXT();
        else if (!strcmp(a, "--image")) { const char *f = NEXT(); if (o.n_image >= 16) { fprintf(stderr, "too many --image options (maximum 16)\n"); return 1; } o.image[o.n_image++] = f; }
        else if (!strcmp(a, "--audio")) { const char *f = NEXT(); if (o.n_audio >= 16) { fprintf(stderr, "too many --audio options (maximum 16)\n"); return 1; } o.audio[o.n_audio++] = f; }
        else if (!strcmp(a, "--image-tokens")) o.media.picture_tokens = atoi(NEXT());
        else if (!strcmp(a, "--mmproj")) o.media.mmproj = NEXT();
        else if (!strcmp(a, "--whisper")) o.media.whisper = NEXT();
        else if (!strcmp(a, "--sounds")) o.media.sounds = NEXT();
        else if (!strcmp(a, "--lang")) o.media.lang = NEXT();
        else if (!strcmp(a, "--loops")) o.loops = atoi(NEXT());
        else if (!strcmp(a, "--last-loop-kv")) o.last_loop_kv = 1;
        else if (!strcmp(a, "--dump-logits")) o.dump_logits = NEXT();
        else if (!strcmp(a, "--tf-logits")) o.tf_logits = NEXT();
        else if (!strcmp(a, "-n") || !strcmp(a, "--n-predict")) { o.n_predict = atoi(NEXT()); o.n_predict_set = 1; }
        else if (!strcmp(a, "--chat")) o.chat = 1;
        else if (!strcmp(a, "--serve")) o.serve = 1;
        else if (!strcmp(a, "--host")) o.host = NEXT();
        else if (!strcmp(a, "--port")) o.port = atoi(NEXT());
        else if (!strcmp(a, "--cache-dir")) o.cache_dir = NEXT();
        else if (!strcmp(a, "--cache-size-mb")) o.cache_mb = atoi(NEXT());
        else if (!strcmp(a, "--kv-type")) o.kv_type = NEXT();
        else if (!strcmp(a, "--model-name")) o.model_name = NEXT();
        else if (!strcmp(a, "-c") || !strcmp(a, "--ctx")) o.ctx = atoi(NEXT());
        else if (!strcmp(a, "-t") || !strcmp(a, "--threads")) { if (option_double(a, NEXT(), &o.threads_f) != 0) return 1; if (o.threads_f < 0.01) o.threads_f = 0.01; o.threads_set = 1; }
        else if (!strcmp(a, "--prefill-t")) { if (option_double(a, NEXT(), &o.prefill_t) != 0) return 1; }
        else if (!strcmp(a, "--decode-t")) { if (option_double(a, NEXT(), &o.decode_t) != 0) return 1; }
        else if (!strcmp(a, "--pt") || !strcmp(a, "-pt")) { if (option_nonneg_double(a, NEXT(), &o.tiers.global_t[CPU_TIER_P]) != 0) return 1; }
        else if (!strcmp(a, "--pr") || !strcmp(a, "-pr") || !strcmp(a, "--prt") || !strcmp(a, "-prt")) { if (option_nonneg_double(a, NEXT(), &o.tiers.global_t[CPU_TIER_PR]) != 0) return 1; }
        else if (!strcmp(a, "--prefill-pt")) { if (option_nonneg_double(a, NEXT(), &o.tiers.phase_t[CPU_PHASE_PREFILL][CPU_TIER_P]) != 0) return 1; }
        else if (!strcmp(a, "--prefill-pr") || !strcmp(a, "--prefill-prt")) { if (option_nonneg_double(a, NEXT(), &o.tiers.phase_t[CPU_PHASE_PREFILL][CPU_TIER_PR]) != 0) return 1; }
        else if (!strcmp(a, "--decode-pt")) { if (option_nonneg_double(a, NEXT(), &o.tiers.phase_t[CPU_PHASE_DECODE][CPU_TIER_P]) != 0) return 1; }
        else if (!strcmp(a, "--decode-pr") || !strcmp(a, "--decode-prt")) { if (option_nonneg_double(a, NEXT(), &o.tiers.phase_t[CPU_PHASE_DECODE][CPU_TIER_PR]) != 0) return 1; }
        else if (!strcmp(a, "--cpu-limit")) { if (cpu_gov_parse_limit(NEXT(), &o.cpu_limit_pct, &o.cpu_limit_cpus) != 0) { fprintf(stderr, "invalid --cpu-limit\n"); return 1; } }
        else if (!strcmp(a, "--prefill-cpu-limit")) { if (cpu_gov_parse_limit(NEXT(), &o.tiers.phase_limit_pct[CPU_PHASE_PREFILL], &o.tiers.phase_limit_cpus[CPU_PHASE_PREFILL]) != 0) { fprintf(stderr, "invalid --prefill-cpu-limit\n"); return 1; } }
        else if (!strcmp(a, "--decode-cpu-limit")) { if (cpu_gov_parse_limit(NEXT(), &o.tiers.phase_limit_pct[CPU_PHASE_DECODE], &o.tiers.phase_limit_cpus[CPU_PHASE_DECODE]) != 0) { fprintf(stderr, "invalid --decode-cpu-limit\n"); return 1; } }
        else if (!strcmp(a, "--pt-limit")) { if (cpu_gov_parse_limit(NEXT(), &o.tiers.tier_limit_pct[CPU_TIER_P], &o.tiers.tier_limit_cpus[CPU_TIER_P]) != 0) { fprintf(stderr, "invalid --pt-limit\n"); return 1; } }
        else if (!strcmp(a, "--pr-limit") || !strcmp(a, "--prt-limit")) { if (cpu_gov_parse_limit(NEXT(), &o.tiers.tier_limit_pct[CPU_TIER_PR], &o.tiers.tier_limit_cpus[CPU_TIER_PR]) != 0) { fprintf(stderr, "invalid --prt-limit\n"); return 1; } }
        else if (!strcmp(a, "--cpu-topo")) { o.cpu_topo_spec = NEXT(); }
        else if (!strcmp(a, "--tune")) {
            const char *v = NEXT();
            if (!strcmp(v, "auto")) o.tune_auto = 1;
            else if (!strcmp(v, "off")) o.tune_auto = 0;
            else { fprintf(stderr, "invalid --tune: %s (expected auto or off)\n", v); return 1; }
        }
        else if (!strcmp(a, "--cpu-period")) o.cpu_period_ms = atoi(NEXT());
        else if (!strcmp(a, "--cpu-dyn")) o.cpu_dyn_mode = CPU_GOV_BALANCED;
        else if (!strncmp(a, "--cpu-dyn=", 10)) o.cpu_dyn_mode = cpu_gov_parse_mode(a + 10);
        else if (!strcmp(a, "--cpu-dyn-mode")) o.cpu_dyn_mode = cpu_gov_parse_mode(NEXT());
        else if (!strcmp(a, "--cpu-dyn-style")) o.cpu_dyn_style = cpu_gov_parse_style(NEXT());
        else if (!strcmp(a, "--cpu-dyn-min")) { if (option_double(a, NEXT(), &o.cpu_dyn_min) != 0) return 1; }
        else if (!strcmp(a, "--cpu-dyn-max")) { if (option_double(a, NEXT(), &o.cpu_dyn_max) != 0) return 1; }
        else if (!strcmp(a, "--thermal-target")) { if (option_double(a, NEXT(), &o.thermal_target) != 0) return 1; if (!o.cpu_dyn_mode) o.cpu_dyn_mode = CPU_GOV_COOL; }
        else if (!strcmp(a, "-b") || !strcmp(a, "--batch")) o.batch = atoi(NEXT());
        else if (!strcmp(a, "--temp")) { if (option_float(a, NEXT(), &o.temp) != 0) return 1; }
        else if (!strcmp(a, "--top-k")) o.top_k = atoi(NEXT());
        else if (!strcmp(a, "--top-p")) { if (option_float(a, NEXT(), &o.top_p) != 0) return 1; }
        else if (!strcmp(a, "--rep-pen")) {
            if (option_float(a, NEXT(), &o.rep_pen) != 0) return 1;
            if (o.rep_pen <= 0.0f) { fprintf(stderr, "invalid --rep-pen: must be positive\n"); return 1; }
        }
        else if (!strcmp(a, "--seed")) o.seed = strtoull(NEXT(), NULL, 10);
        else if (!strcmp(a, "--bench-pp")) o.bench_pp = atoi(NEXT());
        else if (!strcmp(a, "--bench-tg")) o.bench_tg = atoi(NEXT());
        else if (!strcmp(a, "--raw")) o.raw = 1;
        else if (!strcmp(a, "--think")) o.think = 1;
        else if (!strcmp(a, "--bench")) o.bench = 1;
        else if (!strcmp(a, "--warmup")) o.warmup = 1;
        else if (!strcmp(a, "--info")) o.info = 1;
        else if (!strcmp(a, "--dump-tokens")) o.dump_tokens = 1;
        else if (!strcmp(a, "--top-logits")) o.top_logits = 1;
        else if (!strcmp(a, "--gpu")) o.gpu = 1;
        else if (!strcmp(a, "--gpu-strict")) o.gpu = o.gpu_strict = 1;
        else if (!strcmp(a, "--gpu-perf")) {
            const char *v = NEXT();
            if (strcmp(v, "high") && strcmp(v, "normal") && strcmp(v, "low")) {
                fprintf(stderr, "invalid --gpu-perf: %s (expected high, normal, or low)\n", v);
                return 1;
            }
            setenv("FOLD8_GPU_PERF", v, 1);
        }
        else if (!strcmp(a, "--gpu-mode")) {
            const char *v = NEXT();
            int gm = gpu_parse_mode(v);
            if (gm <= 0) {
                fprintf(stderr, "invalid --gpu-mode: %s (expected all, attn, prefill, decode, or head)\n", v);
                return 1;
            }
            setenv("FOLD8_GPU_MODE", v, 1);
            gpu_set_mode(gm);
        }
        else if (!strcmp(a, "--gpu-attn-mint")) { int v; char b[32]; if (option_int_range(a, NEXT(), 1, 65536, &v) != 0) return 1; snprintf(b, sizeof b, "%d", v); setenv("FOLD8_GPU_ATTN_MINT", b, 1); }
        else if (!strcmp(a, "--gpu-min-macs")) { int v; char b[32]; if (option_int_range(a, NEXT(), 0, 1000000000, &v) != 0) return 1; snprintf(b, sizeof b, "%d", v); setenv("FOLD8_GPU_MIN_MACS", b, 1); }
        else if (!strcmp(a, "--gpu-expert-mb")) { int v; char b[32]; if (option_int_range(a, NEXT(), 0, 4096, &v) != 0) return 1; snprintf(b, sizeof b, "%d", v); setenv("FOLD8_GPU_EXPERT_MB", b, 1); gpu_expert_set_budget((uint64_t)v << 20); }
        else if (!strcmp(a, "--npu")) o.npu = 1;
        else if (!strcmp(a, "--npu-mm")) { int v; if (option_int_range(a, NEXT(), 0, 1, &v) != 0) return 1; setenv("FOLD8_NPU_MM", v ? "1" : "0", 1); }
        else if (!strcmp(a, "--npu-mint")) { int v; char b[32]; if (option_int_range(a, NEXT(), 1, 65536, &v) != 0) return 1; snprintf(b, sizeof b, "%d", v); setenv("FOLD8_NPU_MM_MINT", b, 1); }
        else if (!strcmp(a, "--npu-threads")) { int v; char b[32]; if (option_int_range(a, NEXT(), 2, 6, &v) != 0) return 1; snprintf(b, sizeof b, "%d", v); setenv("FOLD8_NPU_THREADS", b, 1); }
        else if (!strcmp(a, "--npu-vote")) {
            const char *v = NEXT();
            if (strcmp(v, "max") && strcmp(v, "turbo") && strcmp(v, "nom") && strcmp(v, "svs")) {
                fprintf(stderr, "invalid --npu-vote: %s (expected max, nom, or svs)\n", v);
                return 1;
            }
            setenv("FOLD8_NPU_VOTE", v, 1);
        }
        else if (!strcmp(a, "--npu-cache-mb")) { int v; char b[32]; if (option_int_range(a, NEXT(), 0, 2048, &v) != 0) return 1; snprintf(b, sizeof b, "%d", v); setenv("FOLD8_NPU_CACHE_MB", b, 1); }
        else if (!strcmp(a, "--npu-stage-threads")) { int v; char b[32]; if (option_int_range(a, NEXT(), 1, 4, &v) != 0) return 1; snprintf(b, sizeof b, "%d", v); setenv("FOLD8_NPU_STAGE_THREADS", b, 1); }
        else if (!strcmp(a, "--npu-stage-overlap")) { int v; if (option_int_range(a, NEXT(), 0, 1, &v) != 0) return 1; setenv("FOLD8_NPU_STAGE_OVERLAP", v ? "1" : "0", 1); }
        else if (!strcmp(a, "--mtp-probe")) o.mtp_probe = 1;
        else if (!strcmp(a, "--mtp-spec")) o.mtp_spec = 1;
        else if (!strcmp(a, "--no-mtp-spec")) o.no_mtp_spec = 1;
        else if (!strcmp(a, "-h") || !strcmp(a, "--help")) { usage(); return 0; }
        else { fprintf(stderr, "unknown option: %s\n", a); usage(); return 1; }
#undef NEXT
    }
    if (!o.model) { usage(); return 1; }
    if (o.n_predict < 1) o.n_predict = 1;
    if (o.ctx < 16) o.ctx = 16;
    if (o.batch < 1) o.batch = 1;
    if (o.cpu_topo_spec) {
        if (cpu_topo_parse(o.cpu_topo_spec, &o.topo) != 0) {
            fprintf(stderr, "invalid --cpu-topo: %s\n", o.cpu_topo_spec);
            return 1;
        }
    } else {
        cpu_topo_detect(&o.topo);
    }
    if (o.tune_auto && !o.threads_set && !cpu_tier_cfg_has_tiers(&o.tiers) &&
        o.topo.n[CPU_TIER_P] >= 4 && o.topo.n[CPU_TIER_PR] >= 2) {
        /* SM8850 (6P+2Pr) balanced preset: pin 4 Performance + 2 Prime cores (6 total),
         * leaving 2 Performance cores free for Android / NPU staging / GPU driver. */
        o.tiers.phase_t[CPU_PHASE_PREFILL][CPU_TIER_P]  = 4.0;
        o.tiers.phase_t[CPU_PHASE_PREFILL][CPU_TIER_PR] = 2.0;
        o.tiers.phase_t[CPU_PHASE_DECODE][CPU_TIER_P]   = 4.0;
        o.tiers.phase_t[CPU_PHASE_DECODE][CPU_TIER_PR]  = 2.0;
    }
    for (int ph = 0; ph < 2; ph++) {
        if (!cpu_tier_cfg_phase_explicit(&o.tiers, ph)) continue;
        double sum = 0.0;
        for (int k = 0; k < CPU_TIER_COUNT; k++) {
            double v = o.tiers.phase_t[ph][k] >= 0.0 ? o.tiers.phase_t[ph][k]
                     : (o.tiers.global_t[k] >= 0.0 ? o.tiers.global_t[k] : 0.0);
            if (isfinite(v) && v > 0.0) sum += v;
        }
        if (sum <= 0.0) {
            fprintf(stderr, "invalid %s core budget: pt + prt must be > 0\n",
                    ph == CPU_PHASE_PREFILL ? "prefill" : "decode");
            return 1;
        }
    }
    {
        double mt = isfinite(o.threads_f) ? o.threads_f : (double)default_threads();
        if (cpu_tier_cfg_has_tiers(&o.tiers)) {
            int p_nt = cpu_tier_cfg_phase_nt(&o.tiers, &o.topo, CPU_PHASE_PREFILL,
                                             o.prefill_t > 0.0 ? o.prefill_t : mt);
            int d_nt = cpu_tier_cfg_phase_nt(&o.tiers, &o.topo, CPU_PHASE_DECODE,
                                             o.decode_t > 0.0 ? o.decode_t : mt);
            double need = (double)(p_nt > d_nt ? p_nt : d_nt);
            if (!o.threads_set && o.prefill_t <= 0.0 && o.decode_t <= 0.0 && o.cpu_dyn_max <= 0.0) {
                mt = need;
            } else if (need > mt) {
                mt = need;
            }
        }
        if (isfinite(o.prefill_t) && o.prefill_t > mt) mt = o.prefill_t;
        if (isfinite(o.decode_t) && o.decode_t > mt) mt = o.decode_t;
        if (isfinite(o.cpu_dyn_max) && o.cpu_dyn_max > mt) mt = o.cpu_dyn_max;
        if (!isfinite(mt) || mt < 0.01) mt = 0.01;
        /* Model workspaces use the requested count even though pool_create()
         * caps its allocation.  Keep both sides at the same hard bound. */
        if (mt > (double)POOL_MAX_THREADS) mt = POOL_MAX_THREADS;
        o.threads = (int)ceil(mt - 1e-6);
        if (o.threads < 1) o.threads = 1;
    }
    /* Measured best configuration (README 2026-12-21): MTP speculative decode
     * is +16% over plain decode. On by default, for sampling too (tokens are
     * drawn from the verify rows, so output equals the plain loop's);
     * --no-mtp-spec keeps it off. The auto path stays silent when the model has no MTP workspace. */
    if (!o.no_mtp_spec && !o.mtp_spec) {
        o.mtp_spec = 1;
        o.mtp_spec_auto = 1;
    }

    char *prompt_buf = NULL;
    if (o.prompt_file) {
        prompt_buf = read_file(o.prompt_file);
        if (!prompt_buf) return 1;
        o.prompt = prompt_buf;
    }
    if (!o.prompt) o.prompt = "Hello";
    if (o.seed == 0) o.seed = (uint64_t)time(NULL) ^ ((uint64_t)getpid() << 32);

    if (o.gpu_strict) gpu_set_strict(1);
    if (o.gpu) setenv("FOLD8_GPU", "1", 1);
    if (gpu_requested(o.gpu) || gx_requested()) gpu_prepare_env(argc, argv);

    if (dory_is_model(o.model)) {
        const char *mm = getenv("FOLD8_NPU_MM"), *dn = getenv("FOLD8_DORY_NPU");
        if (!(mm && !strcmp(mm, "0")) && !(dn && !strcmp(dn, "0")) && !getenv("DORY_EXACT"))
            npu_prepare_env(argc, argv);
        int rc = run_dory(&o);
        free(prompt_buf);
        return rc;
    }
    if (gemma_is_model(o.model)) {
        const char *mm = getenv("FOLD8_NPU_MM"), *gn = getenv("FOLD8_GEMMA_NPU");
        if (!(mm && !strcmp(mm, "0")) && !(gn && !strcmp(gn, "0")))
            npu_prepare_env(argc, argv);
        int rc = run_gemma(&o);
        free(prompt_buf);
        return rc;
    }
    if (ink2_is_model(o.model)) {
        int rc = run_ink2(&o);
        free(prompt_buf);
        return rc;
    }
    if (q4_is_model(o.model)) {
        /* The Tier-1 rpcmem hot tier needs the same FastRPC library env
         * (LD_LIBRARY_PATH closure for libcdsprpc.so) as --npu. */
        const char *t1mb = getenv("FOLD8_EC_T1_MB");
        const char *nsp = getenv("FOLD8_NPU_SPLIT");
        const char *ngd = getenv("FOLD8_NPU_GDN"), *dhd = getenv("FOLD8_DRAFT_HEAD");
        if (npu_requested(o.npu) || (t1mb && *t1mb && atoi(t1mb) > 0) ||
            (nsp && *nsp && atof(nsp) > 0) || (dhd && !strcmp(dhd, "npu")) || !(ngd && *ngd && atoi(ngd) == 0))
            npu_prepare_env(argc, argv);
        int rc = run_qwen4(&o);
        free(prompt_buf);
        return rc;
    }

    qwen_model m;
    double tl = now_sec();
    if (qwen_load(&m, o.model, o.ctx, o.threads, o.batch) != 0) {
        fprintf(stderr, "failed to load model\n");
        return 1;
    }
    double load_s = now_sec() - tl;
    qwen_cfg *c = &m.c;
    fprintf(stderr,
        "loaded %s: qwen3 %dL embd=%d heads=%d/%d head_dim=%d ff=%d vocab=%d ctx=%d | %d threads, batch=%d | %.2fs, rss %.0f MB\n",
        o.model, c->n_layer, c->n_embd, c->n_head, c->n_head_kv, c->head_dim, c->n_ff,
        c->n_vocab, c->n_ctx, pool_size(m.pool), m.max_batch, load_s, rss_mb());

    if (o.info) {
        char tbuf[192];
        cpu_topo_format(&o.topo, tbuf, sizeof(tbuf));
        fprintf(stderr, "cpu topo: %s\n", tbuf);
        qwen_free(&m); free(prompt_buf); return 0;
    }

    if (o.bench) {
        sampler s;
        s.temp = 0.0f; s.top_k = 1; s.top_p = 1.0f; s.rep_pen = 1.0f; s.rng = o.seed;
        int rc = run_bench(&m, &s, o.bench_pp, o.bench_tg, o.warmup, &o);
        qwen_free(&m); free(prompt_buf);
        return rc;
    }

    char *text = o.raw ? strdup(o.prompt) : build_chat_prompt(&o);
    if (!text) return 1;

    int cap = c->n_ctx + 16;
    int *ids = (int *)malloc(sizeof(int) * (size_t)cap);
    int len = tok_encode(&m.tok, text, ids, cap, 1);
    free(text);
    if (o.dump_tokens) {
        printf("%d\n", len);
        for (int i = 0; i < len; i++) printf("%d%c", ids[i], i + 1 == len ? '\n' : ' ');
        qwen_free(&m); free(ids); free(prompt_buf);
        return 0;
    }

    int allowed = c->n_ctx - o.n_predict - 2;
    if (allowed < 1) allowed = 1;
    if (len > allowed) {
        int drop = len - allowed;
        fprintf(stderr, "warning: prompt truncated by %d tokens to fit ctx\n", drop);
        memmove(ids, ids + drop, (size_t)allowed * sizeof(int));
        len = allowed;
    }
    if (len < 1) { fprintf(stderr, "empty prompt\n"); return 1; }

    /* prefill */
    cpu_gov q3gov;
    opts_gov_start(&o, &q3gov, m.pool);
    cpu_gov_update(&q3gov, CPU_PHASE_PREFILL, len, 1);
    double t0 = now_sec();
    float *logits = NULL;
    for (int off = 0; off < len; off += m.max_batch) {
        int T = len - off;
        if (T > m.max_batch) T = m.max_batch;
        logits = qwen_eval(&m, ids + off, T, off);
    }
    double t_prefill = now_sec() - t0;
    int pos = len;

    sampler s;
    s.temp = o.temp; s.top_k = o.top_k; s.top_p = o.top_p; s.rep_pen = o.rep_pen; s.rng = o.seed;

    int gen = 0, n_eval = 0;
    double t_dec = 0.0;
    double t_all = now_sec();

    cpu_gov_update(&q3gov, CPU_PHASE_DECODE, pos, 1);
    for (int i = 0; i < o.n_predict; i++) {
        int next = qwen_sample(&m, logits, &s, ids, pos);
        if (is_stop(&m.tok, next)) break;
        char buf[64];
        int bl = tok_decode(&m.tok, next, buf, sizeof(buf));
        if (bl > 0) { fwrite(buf, 1, (size_t)bl, stdout); fflush(stdout); }
        ids[pos++] = next;
        gen++;
        if (pos >= c->n_ctx || i + 1 >= o.n_predict) break;
        double td = now_sec();
        logits = qwen_eval(&m, &ids[pos - 1], 1, pos - 1);
        t_dec += now_sec() - td;
        n_eval++;
        cpu_gov_pace_token(&q3gov, pos);
    }
    double t_total = now_sec() - t_all;
    fprintf(stderr, "\n");
    fprintf(stderr, "prefill: %d tok in %.3f s = %.1f tok/s\n", len, t_prefill, (double)len / t_prefill);
    fprintf(stderr, "decode : %d tok (%d fwd) in %.3f s = %.2f tok/s\n",
            gen, n_eval, t_dec, t_dec > 0 ? (double)n_eval / t_dec : 0.0);
    fprintf(stderr, "total  : %.3f s, rss %.0f MB\n", t_total, rss_mb());
    opts_gov_stop(&q3gov);

    free(ids);
    free(prompt_buf);
    qwen_free(&m);
    return 0;
}
