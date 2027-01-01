#define _GNU_SOURCE
#include "pool.h"
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <stdatomic.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <sched.h>
#include <time.h>
#define _GNU_SOURCE_DL
#include <dlfcn.h>

#ifndef FUTEX_WAIT
#define FUTEX_WAIT 0
#define FUTEX_WAKE 1
#endif

/* Bounded pure spin before sleeping on the futex (~100-200 us): covers the
 * inter-call gaps of dense phases so most wakes need no syscall at all. */
#define POOL_SPIN_LIMIT 65536

typedef struct __attribute__((aligned(64))) {
    struct pool *p;
    int tid;
    int last_cpu;                 /* regime diagnostics: -1 until first task */
    int pinned_cpu;               /* last applied affinity (-1 = unmanaged, -2 = orig_mask) */
    atomic_int target_cpu;        /* desired CPU affinity for next dispatch */
    atomic_int wgen;              /* per-worker wake generation: parked workers never wake */
    atomic_int waiting;           /* 1 while asleep in FUTEX_WAIT(&wgen) */
} worker_arg;

struct pool {
    int nt;                       /* allocated max participants, including calling thread */
    int active_nt;                /* active participants for next pool_run (1..nt) */
    int run_nt;                   /* active participants for the in-flight pool_run */
    pthread_t *th;                /* nt-1 workers */
    worker_arg *wa;               /* tids 0 .. nt-2; caller uses active_nt-1 */
    int futex_mode;               /* FOLD8_POOL_FUTEX=1 */
    int wfe_mode;                 /* FOLD8_POOL_WFE=1 */
    int spin_lim;                 /* FOLD8_POOL_SPIN */
    uint64_t spin_tks;            /* FOLD8_POOL_SPIN_US in cntvct ticks */
    int diag;                     /* FOLD8_POOL_DIAG=1: getcpu at task boundaries */
    int n;
    pool_fn fn;
    void *arg;
    void (*pace_fn)(void *ctx, int force);
    void *pace_ctx;
    cpu_set_t orig_mask;          /* caller affinity captured at pool_create */
    int has_orig_mask;
    int managed_affinity;         /* 1 when pool_set_affinity() owns placement */
    int caller_pinned_cpu;        /* last CPU pinned on caller (-1 = unmanaged) */
    /* Separate cache line for contended completion/shutdown atomics to prevent
     * false sharing with read-only dispatch metadata (fn, arg, n, run_nt). */
    __attribute__((aligned(64))) atomic_int ndone;
    atomic_int shutdown;
    /* Regime diagnostics (step-3 slow-regime mystery): per-participant last
     * observed CPU + migration count, sampled at each task boundary. */
    int dbg_cpu[32];
    uint64_t dbg_migr[32];
    int caller_cpu_last;
};

static inline void cpu_relax(void) {
    __asm__ volatile("yield" ::: "memory");
}

/* WFE waits (2026-12-20): ldaxr arms the exclusive monitor on the word's
 * cache line; wfe then parks the core in a low-power state until another
 * core writes that line (monitor cleared -> event) or the kernel's ~10 kHz
 * event stream fires. Same wake latency as a load spin, far less power -
 * the profile had pool spin at 15% of decode cycles under a thermal cap.
 * The bound is wall time (cntvct_el0) since one wfe may last up to ~100 us. */
static int pool_wfe_env(void) {
    const char *s = getenv("FOLD8_POOL_WFE");
    return s ? strcmp(s, "0") != 0 : 1;
}
static inline uint64_t cnt_now(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
}
static uint64_t spin_ticks_env(void) {
    uint64_t f;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    const char *s = getenv("FOLD8_POOL_SPIN_US");
    uint64_t us = s && *s ? strtoull(s, NULL, 10) : 150;
    uint64_t t = f * us / 1000000u;
    return t ? t : 1;
}
/* returns the value seen; parks on wfe only while it still equals old */
static inline int wfe_wait_ne(atomic_int *a, int old) {
    int v;
    __asm__ volatile("ldaxr %w0, [%1]" : "=&r"(v) : "r"(a) : "memory");
    if (v == old) __asm__ volatile("wfe" ::: "memory");
    return v;
}
static inline int wfe_wait_lt(atomic_int *a, int lim) {
    int v;
    __asm__ volatile("ldaxr %w0, [%1]" : "=&r"(v) : "r"(a) : "memory");
    if (v < lim) __asm__ volatile("wfe" ::: "memory");
    return v;
}

/* Default ON since 2026-12-17: measured A/B (cache-ON, -t 4, guarded) -
 * decode 0.44 -> 0.50 tok/s, total/fwd 2278.7 -> 2006.2 ms, every phase
 * and every site class improved; the legacy sched_yield() spin invited
 * cluster preemption (~0.6 ms per barrier). FOLD8_POOL_FUTEX=0 restores
 * the yield spin. */
static int pool_futex_mode(void) {
    static int v = -1;
    if (v < 0) {
        const char *s = getenv("FOLD8_POOL_FUTEX");
        v = s ? strcmp(s, "0") : 1;
    }
    return v;
}

/* CPU-placement diagnostics are useful during tuning but cost a getcpu
 * syscall per participant per dispatch.  Keep them off the hot path unless
 * explicitly requested.  FOLD8_Q4_TRACE keeps its historical behavior of
 * enabling them; FOLD8_POOL_DIAG overrides that choice. */
static int pool_diag_on(void) {
    const char *s = getenv("FOLD8_POOL_DIAG");
    if (s && *s) return strcmp(s, "0") != 0;
    s = getenv("FOLD8_Q4_TRACE");
    return s && *s && strcmp(s, "0") != 0;
}

static inline void futex_wake_worker(pool_t *p, worker_arg *w) {
    if (p->futex_mode &&
        atomic_load_explicit(&w->waiting, memory_order_seq_cst) > 0)
        (void) syscall(SYS_futex, (int *) &w->wgen, FUTEX_WAKE, 1,
                       NULL, NULL, 0);
}

/* FOLD8_PIN=<cpu,cpu,...>: pin pool thread tid to list[tid] (the caller,
 * tid nt-1, is pinned when pool_create runs on it). On SM8850 the default
 * EAS placement keeps every worker on cores 0-5 even though cores 6-7 run
 * the SMMLA kernels ~2.6x faster (tools/bench_kq8 under taskset). */
static int pin_cpu_for(int tid) {
    const char *s = getenv("FOLD8_PIN");
    if (!s || !*s) return -1;
    int i = 0;
    while (*s) {
        char *e; long v = strtol(s, &e, 10);
        if (e == s) return -1;
        if (i == tid) return (int)v;
        i++; s = e;
        while (*s == ',' || *s == ' ') s++;
    }
    return -1;
}
static void pin_self(int cpu) {
    if (cpu < 0 || cpu >= CPU_SETSIZE) return;
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(cpu, &set);
    (void) sched_setaffinity(0, sizeof(set), &set);
}

static void *worker(void *a) {
    worker_arg *w = (worker_arg *)a;
    pool_t *p = w->p;
    const int tid = w->tid;
    const int wfe = p->wfe_mode;
    const int spin_lim = p->spin_lim;
    const uint64_t spin_tks = p->spin_tks;
    {
        int init_cpu = atomic_load_explicit(&w->target_cpu, memory_order_acquire);
        if (init_cpu >= 0) {
            pin_self(init_cpu);
            w->pinned_cpu = init_cpu;
        }
    }
    int mygen = 0;
    for (;;) {
        int g;
        if (p->futex_mode) {
            int spins = 0;
            uint64_t t0 = wfe ? cnt_now() : 0;
            while ((g = atomic_load_explicit(&w->wgen, memory_order_acquire)) == mygen) {
                if (atomic_load_explicit(&p->shutdown, memory_order_relaxed))
                    return NULL;
                if (wfe) {
                    if (cnt_now() - t0 < spin_tks) { wfe_wait_ne(&w->wgen, mygen); continue; }
                } else if (++spins < spin_lim) continue;
                atomic_store_explicit(&w->waiting, 1, memory_order_seq_cst);
                while ((g = atomic_load_explicit(&w->wgen, memory_order_seq_cst)) == mygen &&
                       !atomic_load_explicit(&p->shutdown, memory_order_relaxed))
                    (void) syscall(SYS_futex, (int *) &w->wgen, FUTEX_WAIT,
                                   mygen, NULL, NULL, 0);
                atomic_store_explicit(&w->waiting, 0, memory_order_seq_cst);
                spins = 0;
                if (wfe) t0 = cnt_now();
            }
        } else {
            while ((g = atomic_load_explicit(&w->wgen, memory_order_acquire)) == mygen) {
                if (atomic_load_explicit(&p->shutdown, memory_order_relaxed))
                    return NULL;
                cpu_relax();
            }
        }
        mygen = g;
        if (atomic_load_explicit(&p->shutdown, memory_order_acquire)) return NULL;
        {
            int want_cpu = atomic_load_explicit(&w->target_cpu, memory_order_acquire);
            if (want_cpu != w->pinned_cpu) {
                if (want_cpu >= 0) {
                    pin_self(want_cpu);
                } else if (want_cpu == -2 && p->has_orig_mask) {
                    (void)sched_setaffinity(0, sizeof(p->orig_mask), &p->orig_mask);
                }
                w->pinned_cpu = want_cpu;
            }
        }
        pool_fn fn = p->fn;
        void *arg = p->arg;
        int n = p->n;
        int act = p->run_nt;
        fn(arg, tid, act, n);
        if (p->diag) {
            int cur = -1;
            (void) syscall(SYS_getcpu, &cur, NULL, NULL);
            if (cur >= 0 && cur != w->last_cpu) {
                if (w->last_cpu >= 0 && tid < 32) p->dbg_migr[tid]++;
                if (tid < 32) p->dbg_cpu[tid] = cur;
                w->last_cpu = cur;
            }
        }
        atomic_fetch_add_explicit(&p->ndone, 1, memory_order_release);
    }
}

/* Stop only the workers that were successfully created.  The generation
 * increment handles workers that have not started waiting yet; the futex wake
 * handles workers already parked in FUTEX_WAIT. */
static void pool_stop_workers(pool_t *p, int nw) {
    atomic_store_explicit(&p->shutdown, 1, memory_order_seq_cst);
    for (int i = 0; i < nw; i++) {
        atomic_fetch_add_explicit(&p->wa[i].wgen, 1, memory_order_seq_cst);
        if (p->futex_mode)
            (void) syscall(SYS_futex, (int *) &p->wa[i].wgen, FUTEX_WAKE, 1,
                           NULL, NULL, 0);
    }
    for (int i = 0; i < nw; i++) pthread_join(p->th[i], NULL);
}

pool_t *pool_create(int nthreads) {
    if (nthreads < 1) nthreads = 1;
    if (nthreads > POOL_MAX_THREADS) nthreads = POOL_MAX_THREADS;
    pool_t *p = (pool_t *)calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->nt = nthreads;
    p->active_nt = nthreads;
    p->run_nt = nthreads;
    p->futex_mode = pool_futex_mode();
    p->wfe_mode = pool_wfe_env();
    {
        const char *sl = getenv("FOLD8_POOL_SPIN");
        p->spin_lim = sl && *sl ? atoi(sl) : POOL_SPIN_LIMIT;
    }
    p->spin_tks = spin_ticks_env();
    p->diag = pool_diag_on();
    p->has_orig_mask = (sched_getaffinity(0, sizeof(p->orig_mask), &p->orig_mask) == 0);
    p->managed_affinity = 0;
    p->caller_pinned_cpu = -1;
    atomic_init(&p->ndone, 0);
    atomic_init(&p->shutdown, 0);
    if (nthreads > 1) {
        int nw = nthreads - 1;
        p->th = (pthread_t *)calloc((size_t)nw, sizeof(pthread_t));
        void *wamem = NULL;
        if (posix_memalign(&wamem, 64, ((size_t)nw * sizeof(worker_arg) + 63u) & ~63u) == 0)
            p->wa = (worker_arg *)wamem;
        if (!p->th || !p->wa) { free(p->th); free(p->wa); free(p); return NULL; }
        memset(p->wa, 0, (size_t)nw * sizeof(worker_arg));
        for (int i = 0; i < nw; i++) {
            p->wa[i].p = p;
            p->wa[i].tid = i;
            p->wa[i].last_cpu = -1;
            p->wa[i].pinned_cpu = -1;
            atomic_init(&p->wa[i].target_cpu, pin_cpu_for(i));
            atomic_init(&p->wa[i].wgen, 0);
            atomic_init(&p->wa[i].waiting, 0);
            if (pthread_create(&p->th[i], NULL, worker, &p->wa[i]) != 0) {
                pool_stop_workers(p, i);
                free(p->th);
                free(p->wa);
                free(p);
                return NULL;
            }
        }
    }
    p->caller_cpu_last = -1;
    pin_self(pin_cpu_for(nthreads - 1));
    return p;
}

void pool_cpu_info(pool_t *p, int *cpu_out, uint64_t *migr_out, int max) {
    if (!p || !cpu_out || !migr_out) return;
    int nt = p->nt;
    if (nt > 32) nt = 32;
    if (nt > max) nt = max;
    for (int i = 0; i < nt; i++) {
        cpu_out[i] = p->dbg_cpu[i];
        migr_out[i] = p->dbg_migr[i];
    }
}

int pool_size(pool_t *p) { return p ? p->active_nt : 1; }
int pool_max_size(pool_t *p) { return p ? p->nt : 1; }
void pool_set_active(pool_t *p, int active_nt) {
    if (!p) return;
    if (active_nt < 1) active_nt = 1;
    if (active_nt > p->nt) active_nt = p->nt;
    p->active_nt = active_nt;
}
void pool_set_affinity(pool_t *p, int active_nt, const int *cpus) {
    if (!p) return;
    if (active_nt < 1) active_nt = 1;
    if (active_nt > p->nt) active_nt = p->nt;
    p->active_nt = active_nt;
    if (cpus) {
        p->managed_affinity = 1;
        for (int i = 0; i < active_nt - 1; i++)
            atomic_store_explicit(&p->wa[i].target_cpu, cpus[i], memory_order_release);
        int cc = cpus[active_nt - 1];
        if (cc >= 0 && cc != p->caller_pinned_cpu) {
            pin_self(cc);
            p->caller_pinned_cpu = cc;
        }
    } else if (p->managed_affinity) {
        for (int i = 0; i < p->nt - 1; i++)
            atomic_store_explicit(&p->wa[i].target_cpu, -2, memory_order_release);
        if (p->caller_pinned_cpu >= 0 && p->has_orig_mask)
            (void)sched_setaffinity(0, sizeof(p->orig_mask), &p->orig_mask);
        p->caller_pinned_cpu = -1;
        p->managed_affinity = 0;
    }
}
void pool_set_pace(pool_t *p, void (*fn)(void *ctx, int force), void *ctx) {
    if (!p) return;
    p->pace_fn = fn;
    p->pace_ctx = ctx;
}

void pool_destroy(pool_t *p) {
    if (!p) return;
    if (p->caller_pinned_cpu >= 0 && p->has_orig_mask)
        (void)sched_setaffinity(0, sizeof(p->orig_mask), &p->orig_mask);
    if (p->nt > 1) {
        pool_stop_workers(p, p->nt - 1);
        free(p->th);
        free(p->wa);
    }
    free(p);
}

/* FOLD8_POOL_STAT=1: dispatch count, caller wall in pool_run, and time
 * the caller waits after its own share (imbalance + wake latency) */
#include <stdio.h>
static _Atomic uint64_t ps_calls, ps_wall, ps_wait;
static int ps_on = -1;
#define PS_NF 64
static struct { void *fn; uint64_t n, wall, wait; } ps_fn[PS_NF];
static void ps_report(void) {
    Dl_info di;
    for (int i = 0; i < PS_NF && ps_fn[i].fn; i++) {
        uintptr_t off = (uintptr_t)ps_fn[i].fn;
        if (dladdr(ps_fn[i].fn, &di) && di.dli_fbase) off -= (uintptr_t)di.dli_fbase;
        fprintf(stderr, "pool fn 0x%lx: %llu calls wall %.3f s wait %.3f s (%.1f us)\n",
                (unsigned long)off, (unsigned long long)ps_fn[i].n, ps_fn[i].wall * 1e-9,
                ps_fn[i].wait * 1e-9, ps_fn[i].n ? ps_fn[i].wait * 1e-3 / ps_fn[i].n : 0.0);
    }
    fprintf(stderr, "pool stat: %llu dispatches, wall %.3f s, caller wait %.3f s (%.1f us/dispatch)\n",
            (unsigned long long)ps_calls, ps_wall * 1e-9, ps_wait * 1e-9,
            ps_calls ? ps_wait * 1e-3 / ps_calls : 0.0);
}
uint64_t pool_stat_wall_ns(void) { return ps_wall; }
static inline uint64_t ps_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000u + t.tv_nsec; }
/* FOLD8_MAIN_CPUS=6,7: restrict the dispatching (main) thread to these
 * cores, applied at the first dispatch so threads created during setup
 * (I/O readers, workers) keep the full mask. The main thread runs ~20% of
 * a decode cycle serially; EAS leaves it on cores 0-5 ~40% of the time. */
static void main_cpus_once(void) {
    static int done = 0;
    if (done) return;
    done = 1;
    const char *s = getenv("FOLD8_MAIN_CPUS");
    if (!s || !*s) return;
    cpu_set_t set; CPU_ZERO(&set);
    int any = 0;
    while (*s) {
        char *e; long v = strtol(s, &e, 10);
        if (e == s) break;
        if (v >= 0 && v < CPU_SETSIZE) { CPU_SET((int)v, &set); any = 1; }
        s = e;
        while (*s == ',' || *s == ' ') s++;
    }
    if (any) (void) sched_setaffinity(0, sizeof(set), &set);
}
void pool_run(pool_t *p, pool_fn fn, void *arg, int n) {
    if (n <= 0) return;
    if (!p) { fn(arg, 0, 1, n); return; }
    const int act = p->active_nt;
    if (act <= 1) {
        fn(arg, 0, 1, n);
        if (p->pace_fn) p->pace_fn(p->pace_ctx, 0);
        return;
    }
    if (!p->managed_affinity) main_cpus_once();
    if (ps_on < 0) { const char *e = getenv("FOLD8_POOL_STAT"); ps_on = e && *e && strcmp(e, "0"); if (ps_on) atexit(ps_report); }
    uint64_t ps0 = ps_on ? ps_now() : 0, ps1 = 0;
    p->fn = fn;
    p->arg = arg;
    p->n = n;
    p->run_nt = act;
    atomic_store_explicit(&p->ndone, 0, memory_order_relaxed);
    /* Pass 1: release all workers first so WFE/spinning workers start immediately
     * without waiting behind any kernel FUTEX_WAKE syscall. */
    const int nw = act - 1;
    for (int i = 0; i < nw; i++)
        atomic_fetch_add_explicit(&p->wa[i].wgen, 1, memory_order_seq_cst);
    if (p->futex_mode) {
        for (int i = 0; i < nw; i++)
            futex_wake_worker(p, &p->wa[i]);
    }

    fn(arg, act - 1, act, n);
    if (p->diag) {
        int cur = -1;
        (void) syscall(SYS_getcpu, &cur, NULL, NULL);
        int ct = act - 1;
        if (cur >= 0 && cur != p->caller_cpu_last) {
            if (p->caller_cpu_last >= 0 && ct < 32) p->dbg_migr[ct]++;
            if (ct < 32) p->dbg_cpu[ct] = cur;
            p->caller_cpu_last = cur;
        }
    }
    if (ps_on) ps1 = ps_now();

    if (p->wfe_mode) {
        while (atomic_load_explicit(&p->ndone, memory_order_acquire) < nw)
            wfe_wait_lt(&p->ndone, nw);
    } else {
        while (atomic_load_explicit(&p->ndone, memory_order_acquire) < nw)
            cpu_relax();
    }
    if (ps_on) {
        uint64_t e = ps_now(); ps_calls++; ps_wall += e - ps0; ps_wait += e - ps1;
        for (int i = 0; i < PS_NF; i++)
            if (!ps_fn[i].fn || ps_fn[i].fn == (void *)fn) {
                ps_fn[i].fn = (void *)fn; ps_fn[i].n++; ps_fn[i].wall += e - ps0; ps_fn[i].wait += e - ps1;
                break;
            }
    }
    if (p->pace_fn) p->pace_fn(p->pace_ctx, 0);
}
