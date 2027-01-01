/* npu_mm - host side of the DSP matmul (see npu_mm.h).
 *
 * Tokens go in chunks of at most 256 (T * K <= 1M on the DSP). While the DSP runs chunk i the
 * CPU converts the result of chunk i-1 and stages chunk i+1. Inputs are scaled per token by a
 * power of two so their largest value is in [1, 2); results are scaled back.
 * Cache maintenance is explicit: X lines are cleaned after staging, Y lines dropped before reading. */
#include "npu_mm.h"
#include "npu_gdn.h"
#include "quant.h"

#include <arm_neon.h>
#include <fcntl.h>
#include <pthread.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { TMAX = 256, XELEMS = 1 << 20, MMAX = 12288, XB = XELEMS * 2, YB = TMAX * MMAX * 2, NREG = 16 };
struct npu_dma_req { uint64_t len; uint32_t fd, fd_flags; uint64_t heap_flags; };
#define NPU_DMA_ALLOC _IOWR('H', 0, struct npu_dma_req)

static struct { const uint8_t *va; size_t size; int fd; uint32_t dsp; } R[NREG];
static int n_reg, up;
static uint8_t *ar; static uint32_t ar_off;
static uint8_t *stage_va; static size_t stage_sz; static uint32_t stage_dsp;
static uint8_t *wc_va; static size_t wc_sz, wc_head; static uint32_t wc_dsp;
static long wc_hits, wc_misses, n_xreuse, n_prestage_hits;
static struct {
    int valid;
    uint64_t dev, ino;
    off_t foff;
    const uint8_t *raw_w;
    int k0, dk, m0, dm;
    uint32_t type;
    uint32_t dsp;
} g_pre;
static double t_wait, t_dsp, t_all, t_stage; static long n_jobs, n_calls, n_redo;
static double t_ovl_wait; static long n_ovl;
static double h_wait, h_dsp, h_all; static long h_jobs, h_calls, h_redo;
static double e_wait, e_dsp, e_all, e_x; static long e_jobs, e_calls, e_redo, e_items;

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void report(void) {
    if (n_calls) {
        fprintf(stderr, "npu mm: %ld calls, %ld jobs, %.2f s (dsp %.2f, waited %.2f", n_calls, n_jobs, t_all, t_dsp, t_wait);
        if (t_stage > 0.0) fprintf(stderr, ", stage %.2f", t_stage);
        if (n_ovl) fprintf(stderr, ", ovl_wait %.2f/%ld", t_ovl_wait, n_ovl);
        if (wc_hits || wc_misses) fprintf(stderr, ", cache %ld/%ld hits", wc_hits, wc_hits + wc_misses);
        if (n_prestage_hits) fprintf(stderr, ", prestage %ld", n_prestage_hits);
        if (n_xreuse) fprintf(stderr, ", x_reuse %ld", n_xreuse);
        fprintf(stderr, "), %ld redone on the CPU\n", n_redo);
    }
    if (h_calls) fprintf(stderr, "npu hc: %ld calls, %ld jobs, %.2f s (dsp %.2f, waited %.2f), %ld redone on the CPU\n",
                         h_calls, h_jobs, h_all, h_dsp, h_wait, h_redo);
    if (e_calls) fprintf(stderr, "npu moe: %ld calls, %ld jobs, %ld experts, %.2f s (input %.2f, dsp %.2f, waited %.2f), %ld redone on the CPU\n",
                         e_calls, e_jobs, e_items, e_all, e_x, e_dsp, e_wait, e_redo);
}

void npu_mm_region(const void *va, int fd, size_t size) {
    if (n_reg == NREG) { close(fd); return; }
    R[n_reg].va = va; R[n_reg].fd = fd; R[n_reg].size = size; R[n_reg].dsp = 0;
    n_reg++;
}

/* experts: X of the layer, then two buffers of weights | results | lists, all after the matmul buffers */
enum { ME_IT = 64, ME_G = 128, ME_TMAX = 2048, ME_XB = ME_TMAX * 4096, ME_BB = ME_TMAX * 4, ME_WB = 16 << 20, ME_ROWS = 2048, ME_YB = ME_ROWS * 4096,
       ME_LB = 64 << 10, ME_BUF = ME_WB + ME_YB + ME_LB, ME_OFF = 2 * (XB + YB) };
typedef struct { uint32_t gw, uw, dw, tok, y, g, pad[2]; } me_item;    /* same as in tools/htp/npu_moe.h */

size_t npu_mm_arena(void) { return (size_t)ME_OFF + ME_XB + ME_BB + 2 * (size_t)ME_BUF; }
size_t npu_mm_arena_dense(void) { return (size_t)ME_OFF; }

int npu_mm_init(void) {
    if (up) return 0;
    if (!n_reg) { fprintf(stderr, "npu mm: weights are not in dma-bufs (FOLD8_DENSE_PIN=0), staying on the CPU\n"); return -1; }
    ar = npu_gdn_extra(&ar_off);
    if (!ar) return -1;
    double t0 = now(); size_t tot = 0; int n = 0;
    for (int i = 0; i < n_reg; i++) {
        npu_gdn_cache_flush(R[i].va, R[i].size);
        if (npu_gdn_map(R[i].va, R[i].fd, R[i].size, &R[i].dsp)) { R[i].dsp = 0; continue; }
        tot += R[i].size; n++;
    }
    if (!n) { fprintf(stderr, "npu mm: the DSP cannot map the weights, staying on the CPU\n"); return -1; }
    fprintf(stderr, "npu mm: %d of %d weight segments mapped, %.2f GB, %.0f ms\n", n, n_reg, tot / 1e9, (now() - t0) * 1e3);
    atexit(report);
    up = 1;
    return 0;
}

static long mem_avail_mb(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[128]; long kb = -1;
    while (fgets(line, sizeof line, f))
        if (sscanf(line, "MemAvailable: %ld kB", &kb) == 1) break;
    fclose(f);
    return kb > 0 ? kb / 1024 : -1;
}

static int alloc_dma_region(size_t sz, uint8_t **out_va, uint32_t *out_dsp) {
    int hfd = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
    if (hfd < 0) return -1;
    struct npu_dma_req req = { .len = sz, .fd_flags = O_RDWR | O_CLOEXEC };
    if (ioctl(hfd, NPU_DMA_ALLOC, &req) != 0) { close(hfd); return -1; }
    close(hfd);
    void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_SHARED, (int)req.fd, 0);
    if (p == MAP_FAILED) { close((int)req.fd); return -1; }
    const int idx = n_reg;
    npu_mm_region(p, (int)req.fd, sz);
    if (!up) {
        if (npu_mm_init() != 0) return -1;
    } else if (idx < n_reg) {
        npu_gdn_cache_flush(R[idx].va, R[idx].size);
        if (npu_gdn_map(R[idx].va, R[idx].fd, R[idx].size, &R[idx].dsp) != 0) {
            R[idx].dsp = 0; return -1;
        }
    }
    if (idx < n_reg && R[idx].dsp) {
        *out_va = (uint8_t *)p;
        *out_dsp = R[idx].dsp;
        return 0;
    }
    return -1;
}

int npu_mm_init_staged(void) {
    if (up && stage_va) return 0;
    static int tried;
    if (tried) return (up && stage_va) ? 0 : -1;
    tried = 1;
    if (!npu_gdn_ready() && npu_gdn_init(0, npu_mm_arena_dense()) != 0) return -1;
    /* two 36 MB staging buffers: the CPU fills one while the DSP multiplies from the other */
    const size_t sz = 2 * (36u << 20);
    if (alloc_dma_region(sz, &stage_va, &stage_dsp) != 0) return -1;
    stage_sz = sz / 2;

    /* Optional DSP-mapped dma-buf weight cache (fill-once, thrash-free: caches the
     * first N MB of staged GGUF tiles for 100% reuse across loops, batches, and
     * chat turns; overflow tiles use the 2x36 MB double-buffered scratch).
     * Default 0 (opt-in via --npu-cache-mb / FOLD8_NPU_CACHE_MB) so page cache is preserved. */
    long cache_mb = 0;
    const char *ce = getenv("FOLD8_NPU_CACHE_MB");
    if (ce && *ce) cache_mb = atol(ce);
    if (cache_mb < 0) cache_mb = 0;
    if (cache_mb > 2048) cache_mb = 2048;
    while (cache_mb >= 64) {
        size_t csz = (size_t)cache_mb << 20;
        if (alloc_dma_region(csz, &wc_va, &wc_dsp) == 0) {
            wc_sz = csz;
            wc_head = 0;
            fprintf(stderr, "npu mm: weight cache %ld MB mapped\n", cache_mb);
            break;
        }
        cache_mb /= 2;
    }
    return 0;
}

int npu_mm_ready(void) { return up && npu_gdn_ready(); }

typedef struct {
    const float *A; const int *idx; float *C;
    int K, M, lda, ldc, accum;
    int st0, stn; uint16_t *x; float *xs;        /* stage tokens [st0, st0 + stn) */
    int dr0, drn; const uint8_t *y; const float *ys;   /* drain */
    atomic_int next, bad;
} cvt_job;

static void stage_row(const float *a, int K, uint16_t *x, float *back) {
    float32x4_t mx = vdupq_n_f32(0);
    for (int k = 0; k < K; k += 4) mx = vmaxq_f32(mx, vabsq_f32(vld1q_f32(a + k)));
    float m = vmaxvq_f32(mx); int e = 0;
    if (m > 0 && isfinite(m)) frexpf(m, &e);
    const float s = ldexpf(1.0f, 1 - e);
    for (int k = 0; k < K; k += 8)
        vst1q_u16(x + k, vreinterpretq_u16_f16(vcombine_f16(vcvt_f16_f32(vmulq_n_f32(vld1q_f32(a + k), s)),
                                                         vcvt_f16_f32(vmulq_n_f32(vld1q_f32(a + k + 4), s)))));
    *back = ldexpf(1.0f, e - 1);
}

static int drain_row_ex(const uint8_t *y, size_t ys, int M, float s, float *c, int accum) {
    const int nc = (M + 31) / 32;
    for (int i = 0; i < nc; i++) __asm__ volatile("dc civac, %0" :: "r"(y + (size_t)i * ys) : "memory");
    __asm__ volatile("dsb sy" ::: "memory");
    float32x4_t mx = vdupq_n_f32(0);
    float tail[32];
    for (int i = 0; i < nc; i++) {
        const float16_t *h = (const float16_t *)(y + (size_t)i * ys);
        const int n = M - i * 32;
        float *o = n < 32 ? tail : c + i * 32;
        for (int r = 0; r < 32; r += 8) {
            float16x8_t v = vld1q_f16(h + r);
            float32x4_t a = vmulq_n_f32(vcvt_f32_f16(vget_low_f16(v)), s), b = vmulq_n_f32(vcvt_high_f32_f16(v), s);
            if (accum && n >= 32) {
                a = vaddq_f32(vld1q_f32(o + r), a);
                b = vaddq_f32(vld1q_f32(o + r + 4), b);
            }
            vst1q_f32(o + r, a); vst1q_f32(o + r + 4, b);
            if (n >= 32) mx = vmaxq_f32(mx, vmaxq_f32(vabsq_f32(a), vabsq_f32(b)));
        }
        if (n < 32) for (int r = 0; r < n; r++) {
            float val = accum ? c[i * 32 + r] + tail[r] : tail[r];
            c[i * 32 + r] = val;
            mx = vmaxq_f32(mx, vdupq_n_f32(fabsf(val)));
        }
    }
    return !isfinite(vmaxvq_f32(mx));     /* FMAX passes NaN on */
}
static int drain_row(const uint8_t *y, size_t ys, int M, float s, float *c) {
    return drain_row_ex(y, ys, M, s, c, 0);
}

static void cvt_worker(void *arg, int tid, int nt, int n) {
    (void)tid; (void)nt;
    cvt_job *j = arg;
    const size_t ys = (size_t)((j->drn + 1) & ~1) * 64;
    for (;;) {
        int b = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed) * 8;
        if (b >= n) break;
        for (int i = b; i < b + 8 && i < n; i++) {
            if (i < j->drn) {
                if (drain_row_ex(j->y + (size_t)i * 64, ys, j->M, j->ys[i], j->C + (size_t)(j->dr0 + i) * j->ldc, j->accum))
                    atomic_store_explicit(&j->bad, 1, memory_order_relaxed);
            }
            else if (i >= TMAX && i - TMAX < j->stn) {
                int t = j->st0 + i - TMAX;
                uint16_t *x = j->x + (size_t)(i - TMAX) * j->K;
                stage_row(j->A + (size_t)(j->idx ? j->idx[t] : t) * j->lda, j->K, x, &j->xs[i - TMAX]);
                npu_gdn_cache_flush(x, (size_t)j->K * 2);
            }
        }
    }
}

/* DSP address of w, 0 = not in registered memory */
static uint32_t region_dsp(const void *w, size_t bytes) {
    const uint8_t *p = w;
    for (int i = 0; i < n_reg; i++)
        if (R[i].dsp && p >= R[i].va && p + bytes <= R[i].va + R[i].size) return R[i].dsp + (uint32_t)(p - R[i].va);
    return 0;
}

static float last_x_sc[2][TMAX];

static int npu_mm_run_dsp(pool_t *pool, uint32_t type, uint32_t wd, int K, int M,
                          const float *A, int lda, const int *idx, int T, float *C, int ldc,
                          int accum, int reuse_x) {
    int tc = (XELEMS / K) & ~31; if (tc > TMAX) tc = TMAX;
    const int n = (T + tc - 1) / tc;
    const int can_reuse = reuse_x && n <= 2;
    float sc[2][TMAX];
    if (can_reuse) {
        for (int c = 0; c < n; c++) memcpy(sc[c], last_x_sc[c], sizeof sc[c]);
        n_xreuse++;
    }
    double t0 = now();
    cvt_job j = { .A = A, .idx = idx, .C = C, .K = K, .M = M, .lda = lda, .ldc = ldc, .accum = accum };
    int prev = 0;
    for (int i = -1; i <= n; i++) {        /* the DSP runs chunk i during this step */
        int rn = i >= 0 && i < n ? (T - i * tc < tc ? T - i * tc : tc) : 0;
        const uint32_t xo = ar_off + (uint32_t)(i & 1) * XB, yo = ar_off + 2u * XB + (uint32_t)(i & 1) * YB;
        if (rn) {
            const uint32_t job[8] = { type, (uint32_t)K, (uint32_t)M, (uint32_t)rn, xo, yo, 1, wd };
            npu_gdn_post(job, 8);
        }
        j.drn = i >= 1 ? prev : 0; j.dr0 = (i - 1) * tc;
        j.y = ar + 2 * (size_t)XB + (size_t)((i - 1) & 1) * YB; j.ys = sc[(i - 1) & 1];
        j.stn = 0;
        float next_sc[TMAX];
        if (!can_reuse && i + 1 < n) {
            j.st0 = (i + 1) * tc; j.stn = T - j.st0 < tc ? T - j.st0 : tc;
            j.x = (uint16_t *)(ar + (size_t)((i + 1) & 1) * XB); j.xs = next_sc;
        }
        atomic_store(&j.next, 0);
        if (j.drn || j.stn) pool_run(pool, cvt_worker, &j, TMAX + j.stn);
        for (int t = 0; t < j.stn; t++) sc[(i + 1) & 1][t] = next_sc[t];
        if (rn) {
            double w0 = now(), us = 0;
            if (npu_gdn_wait(&us)) { up = 0; fprintf(stderr, "npu mm: DSP lost, continuing on the CPU\n"); return 0; }
            t_wait += now() - w0; t_dsp += us * 1e-6; n_jobs++;
        }
        prev = rn;
    }
    if (!can_reuse && n <= 2) {
        for (int c = 0; c < n; c++) memcpy(last_x_sc[c], sc[c], sizeof sc[c]);
    }
    n_calls++; t_all += now() - t0;
    if (atomic_load(&j.bad)) { n_redo++; return 0; }
    return 1;
}

int npu_mm_run(pool_t *pool, uint32_t type, const void *w, int K, int M,
               const float *A, const int *idx, int T, float *C) {
    if (!up || !npu_gdn_ready() ||
        (type != Q4_T_Q4_0 && type != Q4_T_Q4_K && type != Q4_T_Q5_K && type != Q4_T_Q6_K && type != Q4_T_Q8_0) ||
        K < 256 || K > 8192 || (K & 255) || M < 1 || M > MMAX || T < 1) return 0;
    const uint32_t wd = region_dsp(w, q4_row_bytes(type, (uint64_t)K) * (size_t)M);
    if (!wd) return 0;
    return npu_mm_run_dsp(pool, type, wd, K, M, A, K, idx, T, C, M, 0, 0);
}

typedef struct {
    int fd; off_t base_off; const uint8_t *src_mem; uint8_t *dst;
    size_t rb_full, rb_tile, k_byte_off;
    int dm, cont;
    atomic_int err;
} sw_job;

static int pread_all(int fd, uint8_t *dst, size_t n, off_t off) {
    size_t d = 0;
    while (d < n) {
        ssize_t k = pread(fd, dst + d, n - d, off + (off_t)d);
        if (k <= 0) return -1;
        d += (size_t)k;
    }
    return 0;
}

static void sw_worker(void *arg, int tid, int nt, int n) {
    (void)n;
    sw_job *j = arg;
    const int r0 = j->dm * tid / nt, r1 = j->dm * (tid + 1) / nt;
    if (r0 >= r1) return;
    if (j->cont) {
        const size_t len = (size_t)(r1 - r0) * j->rb_full;
        uint8_t *dst = j->dst + (size_t)r0 * j->rb_full;
        if (j->src_mem) {
            memcpy(dst, j->src_mem + (size_t)r0 * j->rb_full, len);
        } else if (pread_all(j->fd, dst, len, j->base_off + (off_t)((size_t)r0 * j->rb_full))) {
            atomic_store_explicit(&j->err, 1, memory_order_relaxed);
            return;
        }
        npu_gdn_cache_flush(dst, len);
        return;
    }
    if (j->src_mem) {
        for (int r = r0; r < r1; r++) {
            uint8_t *dst0 = j->dst + (size_t)r * j->rb_tile;
            memcpy(dst0, j->src_mem + (size_t)r * j->rb_full + j->k_byte_off, j->rb_tile);
        }
        npu_gdn_cache_flush(j->dst + (size_t)r0 * j->rb_tile, (size_t)(r1 - r0) * j->rb_tile);
        return;
    }
    const int CH = 64;
    uint8_t *tmp = malloc((size_t)CH * j->rb_full);
    if (!tmp) { atomic_store_explicit(&j->err, 1, memory_order_relaxed); return; }
    for (int r = r0; r < r1; r += CH) {
        const int nr = r1 - r < CH ? r1 - r : CH;
        if (pread_all(j->fd, tmp, (size_t)nr * j->rb_full, j->base_off + (off_t)((size_t)r * j->rb_full))) {
            atomic_store_explicit(&j->err, 1, memory_order_relaxed);
            break;
        }
        uint8_t *dst0 = j->dst + (size_t)r * j->rb_tile;
        for (int i = 0; i < nr; i++)
            memcpy(dst0 + (size_t)i * j->rb_tile, tmp + (size_t)i * j->rb_full + j->k_byte_off, j->rb_tile);
        npu_gdn_cache_flush(dst0, (size_t)nr * j->rb_tile);
    }
    free(tmp);
}

/* ---- staging helpers: copy the next tile of weights while the DSP works on the current one ----
 * FOLD8_NPU_STAGE_OVERLAP=0 turns it off; FOLD8_NPU_STAGE_THREADS=n (default 2, 1..4) sets the helper count. */
typedef struct {
    pthread_t th[4]; int n, started, quit, gen, pending;
    pthread_mutex_t mu; pthread_cond_t go, done;
    sw_job *job;
} stage_team;
static stage_team ST;

static void *stage_main(void *arg) {
    const int id = (int)(intptr_t)arg;
    int seen = 0;
    for (;;) {
        pthread_mutex_lock(&ST.mu);
        while (ST.gen == seen && !ST.quit) pthread_cond_wait(&ST.go, &ST.mu);
        if (ST.quit) { pthread_mutex_unlock(&ST.mu); return NULL; }
        seen = ST.gen;
        sw_job *j = ST.job;
        pthread_mutex_unlock(&ST.mu);
        sw_worker(j, id, ST.n, j->dm);
        pthread_mutex_lock(&ST.mu);
        if (--ST.pending == 0) pthread_cond_signal(&ST.done);
        pthread_mutex_unlock(&ST.mu);
    }
}

static int stage_team_up(void) {
    if (ST.started) return ST.n > 0;
    ST.started = 1;
    const char *e = getenv("FOLD8_NPU_STAGE_OVERLAP");
    if (e && !strcmp(e, "0")) return 0;
    int n = 2;
    if ((e = getenv("FOLD8_NPU_STAGE_THREADS")) && *e) n = atoi(e);
    if (n < 1) n = 1;
    if (n > 4) n = 4;
    pthread_mutex_init(&ST.mu, NULL); pthread_cond_init(&ST.go, NULL); pthread_cond_init(&ST.done, NULL);
    for (int i = 0; i < n; i++)
        if (pthread_create(&ST.th[i], NULL, stage_main, (void *)(intptr_t)i)) { ST.quit = 1; pthread_cond_broadcast(&ST.go); ST.n = 0; return 0; }
    ST.n = n;
    return 1;
}
static void stage_kick(sw_job *j) {
    pthread_mutex_lock(&ST.mu);
    ST.job = j; ST.pending = ST.n; ST.gen++;
    pthread_cond_broadcast(&ST.go);
    pthread_mutex_unlock(&ST.mu);
}
static void stage_join(void) {
    double w0 = now();
    pthread_mutex_lock(&ST.mu);
    while (ST.pending) pthread_cond_wait(&ST.done, &ST.mu);
    pthread_mutex_unlock(&ST.mu);
    t_ovl_wait += now() - w0; n_ovl++;
}

static int mem_avail_low(void) {
    static int tick = 0, low = 0;
    if ((tick++ & 15) == 0) {
        long av = mem_avail_mb();
        low = (av > 0 && av < 1500);
    }
    return low;
}

/* Read-only mmap cache per GGUF fd: avoids pread syscalls, temp malloc buffers,
 * and 2x full-row double-reads on K > 8192 matrices (e.g. Dory mlp down). */
typedef struct {
    int fd;
    uint64_t dev, ino;
    const uint8_t *base;
    size_t sz;
} fd_map_ent;
static fd_map_ent g_fmaps[4];

static const fd_map_ent *fd_map_lookup(int fd) {
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) return NULL;
    uint64_t dev = (uint64_t)st.st_dev, ino = (uint64_t)st.st_ino;
    size_t sz = (size_t)st.st_size;
    for (int i = 0; i < 4; i++) {
        if (g_fmaps[i].base && g_fmaps[i].dev == dev && g_fmaps[i].ino == ino && g_fmaps[i].sz == sz)
            return &g_fmaps[i];
    }
    int slot = -1;
    for (int i = 0; i < 4; i++) if (!g_fmaps[i].base) { slot = i; break; }
    if (slot < 0) {
        munmap((void *)g_fmaps[0].base, g_fmaps[0].sz);
        memmove(&g_fmaps[0], &g_fmaps[1], 3 * sizeof(g_fmaps[0]));
        slot = 3;
    }
    void *p = mmap(NULL, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) return NULL;
    g_fmaps[slot] = (fd_map_ent){ fd, dev, ino, (const uint8_t *)p, sz };
    return &g_fmaps[slot];
}

/* DSP-mapped dma-buf ring cache for staged GGUF tiles (keyed by file identity + tile coords). */
enum { WC_MAX = 2048 };
typedef struct {
    uint64_t dev, ino;
    off_t file_off;
    int k0, dk, m0, dm;
    uint32_t type;
    size_t off, len;
    int valid;
} wc_ent;
static wc_ent g_wc[WC_MAX];
static int g_wc_n;

static int wc_find(uint64_t dev, uint64_t ino, off_t foff, int k0, int dk, int m0, int dm, uint32_t type) {
    if (!wc_sz) return -1;
    for (int i = 0; i < g_wc_n; i++) {
        const wc_ent *e = &g_wc[i];
        if (e->valid && e->file_off == foff && e->k0 == k0 && e->m0 == m0 &&
            e->dk == dk && e->dm == dm && e->type == type && e->dev == dev && e->ino == ino)
            return i;
    }
    return -1;
}

static size_t wc_alloc_avoid(size_t need, size_t avoid_off, size_t avoid_len) {
    (void)avoid_off; (void)avoid_len;
    if (!wc_sz || g_wc_n >= WC_MAX) return (size_t)-1;
    need = (need + 4095u) & ~(size_t)4095u;
    /* Fill-once (no FIFO wrap-around thrashing when working set > cache_sz):
     * tiles that fit stay resident across loops/batches; overflow tiles stream
     * through the 2x36 MB double-buffered scratch. */
    if (need == 0 || wc_head + need > wc_sz) return (size_t)-1;
    size_t pos = wc_head;
    wc_head += need;
    return pos;
}

static void wc_commit(uint64_t dev, uint64_t ino, off_t foff, int k0, int dk, int m0, int dm,
                      uint32_t type, size_t off, size_t len) {
    len = (len + 4095u) & ~(size_t)4095u;
    int slot = -1;
    for (int i = 0; i < g_wc_n; i++) if (!g_wc[i].valid) { slot = i; break; }
    if (slot < 0) {
        if (g_wc_n < WC_MAX) slot = g_wc_n++;
        else slot = 0;
    }
    g_wc[slot] = (wc_ent){ dev, ino, foff, k0, dk, m0, dm, type, off, len, 1 };
}

typedef struct {
    int item_idx;
    int k0, dk, m0, dm;
    size_t rb_full, rb_tile, k_boff, bytes;
    uint64_t dev, ino;
    const uint8_t *mmap_src; /* non-NULL if backed by read-only mmap */
    int cacheable;
} mm_tile;

static void drop_tile_pages(const npu_mm_batch_item *it, const mm_tile *t) {
    if (it->raw_w || it->fd < 0) return;
    const off_t off = (off_t)it->file_off + (off_t)((size_t)t->m0 * t->rb_full);
    const size_t len = (size_t)t->dm * t->rb_full;
    if (t->mmap_src) {
        uintptr_t p0 = ((uintptr_t)t->mmap_src) & ~(uintptr_t)4095u;
        uintptr_t p1 = ((uintptr_t)t->mmap_src + len + 4095u) & ~(uintptr_t)4095u;
        if (p1 > p0) (void)madvise((void *)p0, p1 - p0, MADV_DONTNEED);
    }
    posix_fadvise(it->fd, off, (off_t)len, POSIX_FADV_DONTNEED);
}

static void mk_sw_job(sw_job *sj, const npu_mm_batch_item *it, const mm_tile *t, uint8_t *dst) {
    const uint8_t *src = it->raw_w ? (it->raw_w + (size_t)t->m0 * t->rb_full) : t->mmap_src;
    *sj = (sw_job){
        .fd = it->fd,
        .base_off = (off_t)it->file_off + (off_t)((size_t)t->m0 * t->rb_full),
        .src_mem = src,
        .dst = dst,
        .rb_full = t->rb_full,
        .rb_tile = t->rb_tile,
        .k_byte_off = t->k_boff,
        .dm = t->dm,
        .cont = (t->dk == it->K),
        .err = 0
    };
}

int npu_mm_run_batch(pool_t *pool, const npu_mm_batch_item *items, int n_items) {
    if (!up || !stage_va || !npu_gdn_ready() || !items || n_items < 1) return 0;
    enum { MAXTILE = 512 };
    mm_tile tl[MAXTILE];
    int nt = 0;

    for (int ii = 0; ii < n_items; ii++) {
        const npu_mm_batch_item *it = &items[ii];
        if ((!it->raw_w && (it->fd < 0 || it->file_off < 0)) ||
            (it->type != Q4_T_Q4_0 && it->type != Q4_T_Q4_K && it->type != Q4_T_Q5_K &&
             it->type != Q4_T_Q6_K && it->type != Q4_T_Q8_0) ||
            it->K < 256 || (it->K & 255) || it->M < 1 || it->T < 1) return 0;
        const size_t rb_full = q4_row_bytes(it->type, (uint64_t)it->K);
        const int nk = (it->K + 8191) / 8192;
        int k_tile = ((it->K / nk) + 255) & ~255;
        if (k_tile > 8192) k_tile = 8192;
        if (k_tile < 256) k_tile = 256;

        uint64_t dev = 0, ino = 0;
        const fd_map_ent *fm = it->raw_w ? NULL : fd_map_lookup(it->fd);
        const int cacheable = (!it->raw_w && wc_sz > 0 && fm != NULL);
        if (fm) { dev = fm->dev; ino = fm->ino; }

        for (int k0 = 0; k0 < it->K; k0 += k_tile) {
            const int dk = it->K - k0 < k_tile ? it->K - k0 : k_tile;
            const size_t rb_tile = q4_row_bytes(it->type, (uint64_t)dk);
            int m_max = (int)(stage_sz / rb_tile);
            if (m_max > MMAX) m_max = MMAX;
            m_max &= ~31;
            if (m_max < 32) m_max = 32;
            for (int m0 = 0; m0 < it->M; m0 += m_max) {
                if (nt == MAXTILE) return 0;
                const int dm = it->M - m0 < m_max ? it->M - m0 : m_max;
                const size_t fstart = (size_t)it->file_off + (size_t)m0 * rb_full;
                const uint8_t *msrc = (fm && fstart + (size_t)dm * rb_full <= fm->sz) ? (fm->base + fstart) : NULL;
                tl[nt++] = (mm_tile){
                    .item_idx = ii, .k0 = k0, .dk = dk, .m0 = m0, .dm = dm,
                    .rb_full = rb_full, .rb_tile = rb_tile,
                    .k_boff = q4_row_bytes(it->type, (uint64_t)k0),
                    .bytes = (size_t)dm * rb_tile,
                    .dev = dev, .ino = ino, .mmap_src = msrc, .cacheable = cacheable
                };
            }
        }
    }
    if (nt <= 0) return 1;

    const int drop_pc = mem_avail_low();
    const int overlap = nt > 1 && stage_team_up();

    /* Current tile execution state + optional pre-staged next tile state. */
    sw_job sj[2];
    int next_staged = 0, next_in_wc = 0, next_scratch_slot = 0;
    uint32_t next_dsp = 0;
    size_t next_wc_off = 0;

    for (int i = 0; i < nt; i++) {
        const mm_tile *t = &tl[i];
        const npu_mm_batch_item *it = &items[t->item_idx];
        uint32_t cur_dsp = 0;
        int cur_in_wc = 0, cur_scratch_slot = i & 1;
        size_t cur_wc_off = 0, cur_wc_len = 0;

        if (next_staged) {
            cur_dsp = next_dsp;
            cur_in_wc = next_in_wc;
            cur_wc_off = next_wc_off;
            cur_wc_len = cur_in_wc ? ((t->bytes + 4095u) & ~(size_t)4095u) : 0;
            cur_scratch_slot = next_scratch_slot;
            next_staged = 0;
        } else if (i == 0 && g_pre.valid &&
                   g_pre.type == it->type && g_pre.k0 == t->k0 && g_pre.dk == t->dk &&
                   g_pre.m0 == t->m0 && g_pre.dm == t->dm &&
                   ((it->raw_w && g_pre.raw_w == it->raw_w) ||
                    (!it->raw_w && !g_pre.raw_w && g_pre.dev == t->dev && g_pre.ino == t->ino && g_pre.foff == (off_t)it->file_off))) {
            cur_dsp = g_pre.dsp;
            cur_in_wc = 0;
            cur_scratch_slot = 0;
            g_pre.valid = 0;
            n_prestage_hits++;
        } else {
            g_pre.valid = 0;
            int ci = t->cacheable ? wc_find(t->dev, t->ino, (off_t)it->file_off, t->k0, t->dk, t->m0, t->dm, it->type) : -1;
            if (ci >= 0) {
                wc_hits++;
                cur_dsp = wc_dsp + (uint32_t)g_wc[ci].off;
                cur_in_wc = 1;
                cur_wc_off = g_wc[ci].off;
                cur_wc_len = g_wc[ci].len;
            } else {
                if (t->cacheable) wc_misses++;
                uint8_t *dst = NULL;
                size_t woff = t->cacheable ? wc_alloc_avoid(t->bytes, 0, 0) : (size_t)-1;
                if (woff != (size_t)-1) {
                    dst = wc_va + woff;
                    cur_dsp = wc_dsp + (uint32_t)woff;
                    cur_in_wc = 1;
                    cur_wc_off = woff;
                    cur_wc_len = (t->bytes + 4095u) & ~(size_t)4095u;
                } else {
                    dst = stage_va + (size_t)cur_scratch_slot * stage_sz;
                    cur_dsp = stage_dsp + (uint32_t)((size_t)cur_scratch_slot * stage_sz);
                }
                double ts0 = now();
                mk_sw_job(&sj[0], it, t, dst);
                if (pool && pool_size(pool) > 1 && sj[0].dm >= 64) pool_run(pool, sw_worker, &sj[0], sj[0].dm);
                else sw_worker(&sj[0], 0, 1, sj[0].dm);
                t_stage += now() - ts0;
                if (drop_pc) drop_tile_pages(it, t);
                if (atomic_load(&sj[0].err)) return 0;
                if (cur_in_wc)
                    wc_commit(t->dev, t->ino, (off_t)it->file_off, t->k0, t->dk, t->m0, t->dm, it->type, cur_wc_off, t->bytes);
            }
        }

        /* Look ahead to tile i+1: if it's a cache miss and overlap is enabled,
         * stage tile i+1 asynchronously while the DSP multiplies tile i. */
        int async = 0;
        if (i + 1 < nt && overlap) {
            const mm_tile *tn = &tl[i + 1];
            const npu_mm_batch_item *itn = &items[tn->item_idx];
            int ci = tn->cacheable ? wc_find(tn->dev, tn->ino, (off_t)itn->file_off, tn->k0, tn->dk, tn->m0, tn->dm, itn->type) : -1;
            if (ci < 0) {
                if (tn->cacheable) wc_misses++;
                uint8_t *dst = NULL;
                size_t woff = tn->cacheable ? wc_alloc_avoid(tn->bytes, cur_wc_off, cur_wc_len) : (size_t)-1;
                if (woff != (size_t)-1) {
                    dst = wc_va + woff;
                    next_dsp = wc_dsp + (uint32_t)woff;
                    next_in_wc = 1;
                    next_wc_off = woff;
                    next_scratch_slot = cur_scratch_slot;
                } else {
                    next_scratch_slot = cur_scratch_slot ^ 1;
                    dst = stage_va + (size_t)next_scratch_slot * stage_sz;
                    next_dsp = stage_dsp + (uint32_t)((size_t)next_scratch_slot * stage_sz);
                    next_in_wc = 0;
                    next_wc_off = 0;
                }
                mk_sw_job(&sj[1], itn, tn, dst);
                stage_kick(&sj[1]);
                async = 1;
            }
        }

        int reuse_x = 0;
        if (i > 0) {
            const mm_tile *tp = &tl[i - 1];
            const npu_mm_batch_item *itp = &items[tp->item_idx];
            if (it->A == itp->A && it->lda == itp->lda && it->T == itp->T &&
                t->k0 == tp->k0 && t->dk == tp->dk)
                reuse_x = 1;
        }
        const int ok = npu_mm_run_dsp(pool, it->type, cur_dsp, t->dk, t->dm,
                                      it->A + t->k0, it->lda, NULL, it->T,
                                      it->C + t->m0, it->ldc, t->k0 > 0, reuse_x);
        if (async) {
            stage_join();
            const mm_tile *tn = &tl[i + 1];
            const npu_mm_batch_item *itn = &items[tn->item_idx];
            if (drop_pc) drop_tile_pages(itn, tn);
            if (atomic_load(&sj[1].err)) return 0;
            if (next_in_wc)
                wc_commit(tn->dev, tn->ino, (off_t)itn->file_off, tn->k0, tn->dk, tn->m0, tn->dm, itn->type, next_wc_off, tn->bytes);
            next_staged = 1;
        }
        if (!ok) return 0;
    }
    return 1;
}

int npu_mm_run_fd(pool_t *pool, uint32_t type, int fd, long long file_off, int K, int M,
                  const float *A, int lda, int T, float *C, int ldc) {
    npu_mm_batch_item it = { type, fd, file_off, NULL, K, M, T, lda, ldc, A, C };
    return npu_mm_run_batch(pool, &it, 1);
}

int npu_mm_run_mem(pool_t *pool, uint32_t type, const uint8_t *raw_w, int K, int M,
                   const float *A, int lda, int T, float *C, int ldc) {
    npu_mm_batch_item it = { type, -1, -1, raw_w, K, M, T, lda, ldc, A, C };
    return npu_mm_run_batch(pool, &it, 1);
}

void npu_mm_prestage(pool_t *pool, uint32_t type, int fd, long long file_off,
                     const uint8_t *raw_w, int K, int M) {
    g_pre.valid = 0;
    if (!up || !stage_va || !npu_gdn_ready()) return;
    if ((fd < 0 || file_off < 0) && !raw_w) return;
    if (K < 256 || (K & 255) || M < 1) return;
    if (type != Q4_T_Q4_0 && type != Q4_T_Q4_K && type != Q4_T_Q5_K &&
        type != Q4_T_Q6_K && type != Q4_T_Q8_0) return;

    const size_t full_rb = q4_row_bytes(type, (uint64_t)K);
    /* same first-tile geometry as npu_mm_run_batch */
    const int nk = (K + 8191) / 8192;
    int k_tile = ((K / nk) + 255) & ~255;
    if (k_tile > 8192) k_tile = 8192;
    if (k_tile < 256) k_tile = 256;
    const int dk = K < k_tile ? K : k_tile;
    const size_t rb = q4_row_bytes(type, (uint64_t)dk);
    int max_m = (int)(stage_sz / rb);
    if (max_m > MMAX) max_m = MMAX;
    max_m &= ~31;
    if (max_m < 32) max_m = 32;
    const int dm = M < max_m ? M : max_m;
    const size_t bytes = (size_t)dm * rb;
    if (bytes > stage_sz) return;

    uint64_t dev_id = 0, ino_id = 0;
    const fd_map_ent *fm = raw_w ? NULL : fd_map_lookup(fd);
    if (fm) { dev_id = fm->dev; ino_id = fm->ino; }
    if (!raw_w) {
        if (!fm) return;
        /* Cacheable tiles go to the persistent cache in run_batch; leave them alone. */
        if (wc_sz > 0) return;
    }
    const uint8_t *msrc = NULL;
    if (fm) {
        const size_t fstart = (size_t)file_off;
        if (fstart + (size_t)dm * full_rb <= fm->sz) msrc = fm->base + fstart;
    }

    npu_mm_batch_item it = { type, fd, file_off, raw_w, K, M, 1, K, M, NULL, NULL };
    mm_tile t = { .item_idx = 0, .k0 = 0, .dk = dk, .m0 = 0, .dm = dm,
                  .rb_full = full_rb, .rb_tile = rb, .k_boff = 0, .bytes = bytes,
                  .dev = dev_id, .ino = ino_id, .mmap_src = msrc, .cacheable = 0 };
    sw_job sj;
    mk_sw_job(&sj, &it, &t, stage_va);
    if (pool && pool_size(pool) > 1 && sj.dm >= 64) pool_run(pool, sw_worker, &sj, sj.dm);
    else sw_worker(&sj, 0, 1, sj.dm);
    if (atomic_load(&sj.err)) return;

    g_pre.dev = dev_id; g_pre.ino = ino_id; g_pre.foff = (off_t)file_off;
    g_pre.raw_w = raw_w; g_pre.k0 = 0; g_pre.dk = dk; g_pre.m0 = 0; g_pre.dm = dm;
    g_pre.type = type; g_pre.dsp = stage_dsp; g_pre.valid = 1;
}

/* ---- experts ---- */
typedef struct { int e, off, g; } me_part;      /* an expert, or up to 128 of its tokens */
typedef struct {
    const float *x; float *down; const npu_moe_ex *ex; const int *tok;
    size_t len[3];
    float *back; uint16_t *xh;                                       /* X staging */
    const me_part *dp; int dn; const uint8_t *dy; const uint32_t *dyo;    /* drain: parts, results, offsets */
    int (*dt)[2]; int ndt;                                           /* drain tasks: part, first token */
    const int *sx; int sn; uint8_t *sw;                              /* stage: experts of the job, weight buffer */
    atomic_int next, bad;
} me_job;

static void me_x_worker(void *arg, int tid, int nt, int n) {
    (void)tid; (void)nt; me_job *j = arg;
    for (int b; (b = atomic_fetch_add(&j->next, 16)) < n;)
        for (int t = b; t < b + 16 && t < n; t++) {
            stage_row(j->x + (size_t)t * 2048, 2048, j->xh + (size_t)t * 2048, &j->back[t]);
            npu_gdn_cache_flush(j->xh + (size_t)t * 2048, 4096);
        }
}

static void me_worker(void *arg, int tid, int nt, int n) {
    (void)tid; (void)nt; me_job *j = arg;
    const size_t el = j->len[0] + j->len[1] + j->len[2];
    for (int k; (k = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed)) < n;) {
        if (k < 3 * j->sn) {          /* copy first: the DSP waits for it */
            const npu_moe_ex *e = &j->ex[j->sx[k / 3]];
            const int p = k % 3;
            uint8_t *d = j->sw + (size_t)(k / 3) * el + (p > 0 ? j->len[0] : 0) + (p > 1 ? j->len[1] : 0);
            memcpy(d, p == 0 ? e->gw : p == 1 ? e->uw : e->dw, j->len[p]);
            npu_gdn_cache_flush(d, j->len[p]);
            continue;
        }
        const int *t = j->dt[k - 3 * j->sn]; const me_part *q = &j->dp[t[0]];
        const size_t ys = (size_t)((q->g + 1) & ~1) * 64;
        for (int i = t[1]; i < t[1] + 16 && i < q->g; i++) {
            const int s = j->ex[q->e].pos + q->off + i;
            if (drain_row(j->dy + j->dyo[t[0]] + (size_t)i * 64, ys, 2048, j->back[j->tok[s]], j->down + (size_t)s * 2048))
                atomic_store_explicit(&j->bad, 1, memory_order_relaxed);
        }
    }
}

int npu_moe_run(pool_t *pool, uint32_t gt, uint32_t ut, uint32_t dt, const float *x, int T, int *staged,
                const npu_moe_ex *ex, int n, const int *tok, float *down) {
#define IQ(t) ((t) == Q4_T_IQ1_S || (t) == Q4_T_IQ1_M || (t) == Q4_T_IQ2_XXS || (t) == Q4_T_IQ2_XS || \
               (t) == Q4_T_IQ2_S || (t) == Q4_T_IQ3_XXS || (t) == Q4_T_IQ3_S)
    if (!up || !npu_gdn_ready() || !IQ(gt) || !IQ(ut) || !IQ(dt) || T < 1 || T > ME_TMAX) return 0;
    if (n < 1) return 1;
    double t0 = now();
    uint8_t *base = ar + ME_OFF;
    me_job j = { .x = x, .down = down, .ex = ex, .tok = tok, .xh = (uint16_t *)base, .back = (float *)(base + ME_XB),
                 .len = { q4_row_bytes(gt, 2048) * 512, q4_row_bytes(ut, 2048) * 512, q4_row_bytes(dt, 512) * 2048 } };
    if (!*staged) {
        pool_run(pool, me_x_worker, &j, T);
        npu_gdn_cache_flush(j.back, (size_t)T * 4);
        *staged = 1; e_x += now() - t0;
    }
    const size_t el = j.len[0] + j.len[1] + j.len[2];
    const uint32_t off = ar_off + ME_OFF, bufs = off + ME_XB + ME_BB;
    static me_part part[2][ME_IT]; static uint32_t yo[2][ME_IT]; static int sx[2][ME_IT], dts[ME_ROWS][2];
    int np[2] = { 0, 0 }, e = 0, eo = 0;          /* next expert and token to hand out */
    for (int i = -1, more = 1; more || np[0] || np[1]; i++) {
        const int c = i & 1, o = c ^ 1;          /* the DSP runs buffer c; o is drained, then staged again */
        const uint32_t jb = bufs + (uint32_t)c * ME_BUF;
        const int run = np[c] > 0 && i >= 0;
        if (run) {
            const uint32_t w[8] = { (uint32_t)np[c], jb + ME_WB + ME_YB, gt | ut << 8 | dt << 16, off, off + ME_XB, (uint32_t)T, 2, 0 };
            npu_gdn_post(w, 8);
        }
        /* results of the job before */
        static me_part dp[ME_IT]; static uint32_t dyo[ME_IT];
        memcpy(dp, part[o], sizeof dp); memcpy(dyo, yo[o], sizeof dyo);
        uint8_t *ob = base + ME_XB + ME_BB + (size_t)o * ME_BUF;
        j.dp = dp; j.dn = np[o]; j.dy = ob + ME_WB; j.dyo = dyo; j.dt = dts; j.ndt = 0;
        for (int p = 0; p < j.dn; p++) for (int t = 0; t < dp[p].g; t += 16) { dts[j.ndt][0] = p; dts[j.ndt++][1] = t; }
        /* the job after next goes into the same buffer; its weights and the old results do not overlap */
        me_item *it = (me_item *)(ob + ME_WB + ME_YB); uint16_t *tl = (uint16_t *)(it + ME_IT);
        int k = 0, rows = 0, ns = 0, nt = 0;
        while (e < n && k < ME_IT) {
            int g = ex[e].g - eo; if (g > ME_G) g = ME_G;
            const int fresh = !ns || sx[o][ns - 1] != e;
            if (rows + ((g + 1) & ~1) > ME_ROWS || (fresh && (size_t)(ns + 1) * el > ME_WB)) break;
            if (fresh) sx[o][ns++] = e;
            const uint32_t wo = bufs + (uint32_t)o * ME_BUF + (uint32_t)((ns - 1) * el);
            it[k] = (me_item){ wo, wo + (uint32_t)j.len[0], wo + (uint32_t)(j.len[0] + j.len[1]),
                               (uint32_t)((uint8_t *)(tl + nt) - ar) + ar_off, bufs + (uint32_t)o * ME_BUF + ME_WB + (uint32_t)rows * 4096, (uint32_t)g, { 0, 0 } };
            for (int t = 0; t < g; t++) tl[nt++] = (uint16_t)tok[ex[e].pos + eo + t];
            part[o][k] = (me_part){ e, eo, g }; yo[o][k] = (uint32_t)rows * 4096;
            rows += (g + 1) & ~1; k++; eo += g;
            if (eo >= ex[e].g) { e++; eo = 0; }
        }
        np[o] = k; more = e < n;
        if (k) npu_gdn_cache_flush(it, (size_t)((uint8_t *)(tl + nt) - (uint8_t *)it));
        j.sx = sx[o]; j.sn = ns; j.sw = ob;
        atomic_store(&j.next, 0);
        if (ns || j.ndt) pool_run(pool, me_worker, &j, 3 * ns + j.ndt);
        if (run) {
            double w0 = now(), us = 0;
            if (npu_gdn_wait(&us)) { up = 0; fprintf(stderr, "npu moe: DSP lost, continuing on the CPU\n"); return 0; }
            e_wait += now() - w0; e_dsp += us * 1e-6; e_jobs++; e_items += np[c];
        } else np[c] = 0;
        if (!run && !np[o]) break;
    }
    e_calls++; e_all += now() - t0;
    if (atomic_load(&j.bad)) { e_redo++; return 0; }
    return 1;
}

/* ---- hyper-connections ---- */
enum { HC_T = 128, HC_K = 8192, HC_Y = HC_T * 2048 * 2, HC_I = HC_T * 64 };
typedef struct {
    void (*prep)(void *, int, float *); void *ctx; float *mixed, *inject;
    int st0, stn, dr0, drn; uint16_t *x; float *xs; const uint8_t *y; const float *ys;
    atomic_int next, bad;
} hc_job;

static void hc_worker(void *arg, int tid, int nt, int n) {
    (void)tid; (void)nt; hc_job *j = arg;
    float xn[HC_K];
    const size_t ys = (size_t)((j->drn + 1) & ~1) * 64;
    for (int b; (b = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed)) < n;)
        for (int i = b * 8; i < b * 8 + 8; i++) {
            if (i >= HC_T) {                       /* results of the chunk before */
                const int t = i - HC_T;
                float inj[32];
                if (t < j->drn && (drain_row(j->y + (size_t)t * 64, ys, 2048, j->ys[t], j->mixed + (size_t)(j->dr0 + t) * 2048) |
                                   drain_row(j->y + HC_Y + (size_t)t * 64, ys, 32, j->ys[t] * 0.25f, inj)))
                    atomic_store_explicit(&j->bad, 1, memory_order_relaxed);
                else if (t < j->drn) memcpy(j->inject + (size_t)(j->dr0 + t) * 4, inj, 16);
            } else if (i < j->stn) {
                uint16_t *x = j->x + (size_t)i * HC_K;
                j->prep(j->ctx, j->st0 + i, xn);
                stage_row(xn, HC_K, x, &j->xs[i]);
                npu_gdn_cache_flush(x, HC_K * 2);
            }
        }
}

int npu_hc_run(pool_t *pool, const void *down, uint32_t up_type, const void *upw, int T,
               void (*prep)(void *ctx, int t, float *x), void *ctx, float *mixed, float *inject) {
    if (!up || !npu_gdn_ready() || T < 1 ||
        (up_type != Q4_T_Q4_K && up_type != Q4_T_Q5_K && up_type != Q4_T_Q6_K && up_type != Q4_T_Q8_0)) return -1;
    const uint32_t wd = region_dsp(down, q4_row_bytes(Q4_T_Q8_0, HC_K) * 260), wu = region_dsp(upw, q4_row_bytes(up_type, 256) * HC_K);
    if (!wd || !wu) return -1;
    double t0 = now();
    const int n = (T + HC_T - 1) / HC_T;
    int lost = 0;
    hc_job j = { .prep = prep, .ctx = ctx, .mixed = mixed, .inject = inject };
    /* per buffer: X | results: mixed, inject, scales */
    for (int i = -1; i <= n; i++) {                /* the DSP runs chunk i during this step */
        const int rn = i >= 0 && i < n && !lost ? (T - i * HC_T < HC_T ? T - i * HC_T : HC_T) : 0;
        const uint32_t xo = ar_off + (uint32_t)(i & 1) * XB, yo = ar_off + 2u * XB + (uint32_t)(i & 1) * YB;
        if (rn) {
            const uint32_t w[8] = { (uint32_t)rn | (up_type << 16), xo, yo + HC_Y + HC_I, yo, yo + HC_Y, wd, 3, wu };
            npu_gdn_post(w, 8);
        }
        const int o = (i & 1) ^ 1;
        uint8_t *yb = ar + 2 * (size_t)XB + (size_t)o * YB;
        float back[HC_T];                          /* of the chunk being drained; staging overwrites the buffer's */
        memcpy(back, yb + HC_Y + HC_I, sizeof back);
        j.x = (uint16_t *)(ar + (size_t)o * XB); j.xs = (float *)(yb + HC_Y + HC_I); j.y = yb; j.ys = back;
        j.dr0 = (i - 1) * HC_T; j.drn = i >= 1 && !lost ? (T - j.dr0 < HC_T ? T - j.dr0 : HC_T) : 0;
        j.st0 = (i + 1) * HC_T; j.stn = i + 1 < n ? (T - j.st0 < HC_T ? T - j.st0 : HC_T) : 0;
        atomic_store(&j.next, 0);
        if (j.drn || j.stn) pool_run(pool, hc_worker, &j, 2 * HC_T / 8);
        if (j.stn) npu_gdn_cache_flush(j.xs, HC_T * 4);
        if (rn) {
            double w0 = now(), us = 0;
            if (npu_gdn_wait(&us)) { lost = 1; up = 0; fprintf(stderr, "npu hc: DSP lost, continuing on the CPU\n"); }
            h_wait += now() - w0; h_dsp += us * 1e-6; h_jobs++;
        }
    }
    h_calls++; h_all += now() - t0;
    if (lost || atomic_load(&j.bad)) { h_redo++; return 0; }
    return 1;
}
