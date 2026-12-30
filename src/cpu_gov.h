#pragma once
/* Unified CPU budget controller: continuous fractional threads (-t 0.01..max,
 * e.g. 4.37 = 437% CPU), phase split (--prefill-t / --decode-t), Docker-style
 * duty limiter (-t 6 --cpu-limit 50%), and continuous ADPF temperature +
 * context-length dynamic fractional governor (--cpu-dyn). */

#include "cpu_limit.h"
#include "pool.h"
#include "thermal.h"
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { CPU_GOV_STATIC = 0, CPU_GOV_BALANCED = 1, CPU_GOV_COOL = 2 };
enum { CPU_STYLE_HYBRID = 0, CPU_STYLE_THREADS = 1, CPU_STYLE_DUTY = 2 };

typedef struct cpu_gov {
    int max_nt;              /* pool allocated thread count */
    int mode;                /* CPU_GOV_STATIC / BALANCED / COOL */
    int style;               /* CPU_STYLE_HYBRID (fractional) / THREADS / DUTY */
    int period_ms;           /* pacing window ms (default 25) */
    double prefill_t;        /* 0 = max_nt; >0 = fractional or int CPUs (0.01..max_nt) */
    double decode_t;         /* 0 = prefill_t or max_nt */
    double limit_pct;        /* 0..1.0 from --cpu-limit 50% (0 = off) */
    double limit_cpus;       /* >0 from --cpu-limit 4.37 (0 = off) */
    double dyn_min, dyn_max; /* dynamic bounds (default 1.50 .. max_nt, min 0.01) */
    double thermal_target;   /* headroom setpoint for COOL mode (default 0.85) */
    int active;              /* 1 if any limit/split/dyn/telemetry is active */
    int log_stats;           /* print summary line */
    int trace;               /* FOLD8_CPU_GOV_TRACE=1: print live transitions */
    /* Runtime state */
    int phase, pos, active_nt;
    double cur_cpus, cur_min, cur_max, last_trace_cpus;
    double start_s, last_eval_s, last_hot_s;
    int th_min, th_max;
    float hr_peak;
    pool_t *pool;
    cpu_limiter lim;
} cpu_gov;

/* Parse "--cpu-limit 50%" (sets *pct) or "--cpu-limit 4.37" (sets *cpus).
 * The complete value must be numeric, finite, and positive; trailing junk is
 * not silently ignored.  Returns 0 ok. */
static inline int cpu_gov_parse_limit(const char *s, double *pct, double *cpus) {
    if (!s || !pct || !cpus) return -1;
    while (isspace((unsigned char)*s)) s++;
    if (!*s) return -1;
    char *end = NULL;
    errno = 0;
    double v = strtod(s, &end);
    if (end == s || errno == ERANGE || !isfinite(v) || v <= 0.0) return -1;
    while (isspace((unsigned char)*end)) end++;
    const int percent = *end == '%';
    if (percent) {
        end++;
        while (isspace((unsigned char)*end)) end++;
    }
    if (*end) return -1;
    if (percent) {
        if (v > 100.0) v = 100.0;
        const double scaled = v / 100.0;
        /* A positive percentage must not become zero after scaling. */
        if (!(scaled > 0.0) || !isfinite(scaled)) return -1;
        *pct = scaled;
        *cpus = 0.0;
    } else {
        *cpus = v;
        *pct = 0.0;
    }
    return 0;
}

static inline int cpu_gov_parse_mode(const char *s) {
    if (!s || !*s || !strcmp(s, "0") || !strcmp(s, "off") || !strcmp(s, "static")) return CPU_GOV_STATIC;
    if (!strcmp(s, "cool") || !strcmp(s, "target") || !strcmp(s, "2")) return CPU_GOV_COOL;
    return CPU_GOV_BALANCED;
}

static inline int cpu_gov_parse_style(const char *s) {
    if (!s || !*s || !strcmp(s, "fractional") || !strcmp(s, "frac") || !strcmp(s, "hybrid")) return CPU_STYLE_HYBRID;
    if (!strcmp(s, "threads")) return CPU_STYLE_THREADS;
    if (!strcmp(s, "duty")) return CPU_STYLE_DUTY;
    return CPU_STYLE_HYBRID;
}

static inline double cpu_gov_interp(double x, const double *xs, const double *ys, int n) {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[n - 1]) return ys[n - 1];
    for (int i = 1; i < n; i++) {
        if (x <= xs[i]) {
            const double t = (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
            return ys[i - 1] + t * (ys[i] - ys[i - 1]);
        }
    }
    return ys[n - 1];
}

static inline double cpu_gov_round01(double v) {
    if (!isfinite(v) || v <= 0.0) return 0.01;
    /* Keep the subsequent thread-count conversion bounded even for a
     * programmatically supplied extreme value. */
    if (v >= (double)INT_MAX) return (double)INT_MAX;
    v = floor(v * 100.0 + 0.5) / 100.0;
    if (v < 0.01) v = 0.01;
    return v;
}

/* Round a target without letting cent rounding exceed a hard cap.  Very small
 * positive caps are retained rather than being raised to the usual .01 floor. */
static inline double cpu_gov_round_cap(double v, double cap) {
    if (cap > 0.0 && v > cap) v = cap;
    double r = cpu_gov_round01(v);
    if (cap > 0.0 && r > cap) r = cap;
    if (r < 0.01 && cap >= 0.01) r = 0.01;
    if (cap > 0.0 && r > cap) r = cap;
    return r;
}

/* Smallest explicit hard cap for this phase.  Keep the cap even when it is
 * above the unrounded target: rounding can otherwise move above it. */
static inline double cpu_gov_hard_cap(const cpu_gov *g, double base) {
    double cap = g->limit_cpus > 0.0 ? g->limit_cpus : 0.0;
    if (g->limit_pct > 0.0) {
        double capped = base * g->limit_pct;
        if (capped <= 0.0) capped = 0.000001; /* avoid underflow disabling the limiter */
        if (cap == 0.0 || capped < cap) cap = capped;
    }
    return cap;
}

static inline void cpu_gov_pace_cb(void *ctx, int force) {
    cpu_gov *g = (cpu_gov *)ctx;
    if (g) cpu_lim_pace(&g->lim, force);
}

static inline void cpu_gov_init(cpu_gov *g, int max_nt, double req_t, double prefill_t,
                                double decode_t, double limit_pct, double limit_cpus,
                                int mode, int style, double dyn_min, double dyn_max,
                                double thermal_target, int period_ms) {
    memset(g, 0, sizeof(*g));
    if (max_nt < 1) max_nt = 1;
    if (max_nt > POOL_MAX_THREADS) max_nt = POOL_MAX_THREADS;
    g->max_nt = max_nt;
    g->mode = mode;
    g->style = style;
    g->period_ms = period_ms > 0 ? period_ms : 25;
    if (!isfinite(req_t) || req_t <= 0.0) req_t = (double)max_nt;
    if (!isfinite(prefill_t) || prefill_t <= 0.0) prefill_t = req_t;
    if (!isfinite(decode_t) || decode_t <= 0.0) decode_t = req_t;
    g->prefill_t = prefill_t;
    g->decode_t = decode_t;
    if (g->prefill_t < 0.01) g->prefill_t = 0.01;
    if (g->decode_t < 0.01) g->decode_t = 0.01;
    if (g->prefill_t > (double)max_nt) g->prefill_t = (double)max_nt;
    if (g->decode_t > (double)max_nt) g->decode_t = (double)max_nt;
    g->limit_pct = (isfinite(limit_pct) && limit_pct > 0.0 && limit_pct < 1.0) ? limit_pct : 0.0;
    g->limit_cpus = (isfinite(limit_cpus) && limit_cpus > 0.0) ? limit_cpus : 0.0;
    g->dyn_min = (isfinite(dyn_min) && dyn_min >= 0.01) ? dyn_min : (max_nt >= 2 ? 1.50 : 0.50);
    g->dyn_max = (isfinite(dyn_max) && dyn_max >= 0.01 && dyn_max <= (double)max_nt) ? dyn_max : (double)max_nt;
    if (g->dyn_min > g->dyn_max) g->dyn_min = g->dyn_max;
    g->thermal_target = (isfinite(thermal_target) && thermal_target >= 0.30 && thermal_target <= 1.20) ? thermal_target : 0.85;
    g->active_nt = max_nt;
    g->cur_cpus = g->prefill_t;
    g->cur_min = 1e9;
    g->cur_max = -1e9;
    g->last_trace_cpus = -1.0;
    g->start_s = cpu_lim_wall_s();
    g->th_min = 99;
    g->th_max = -1;
    g->hr_peak = -1.0f;
    const int has_frac = (fabs(g->prefill_t - (double)max_nt) > 1e-4) ||
                         (fabs(g->decode_t - (double)max_nt) > 1e-4);
    const char *lg = getenv("FOLD8_CPU_GOV_LOG");
    const char *tr = getenv("FOLD8_CPU_GOV_TRACE");
    g->trace = (tr && *tr && strcmp(tr, "0") != 0);
    g->log_stats = (lg && *lg && strcmp(lg, "0") != 0) || g->trace;
    g->active = (g->mode != CPU_GOV_STATIC) || has_frac ||
                (g->limit_pct > 0.0) || (g->limit_cpus > 0.0) || g->log_stats;
    cpu_lim_init(&g->lim, 0.0, g->period_ms);
}

/* Map continuous fractional target (0.01..max_nt) to active threads + duty cap.
 * Default fractional/hybrid uses nt = ceil(target) (parking idle cores in FUTEX_WAIT),
 * which beats wide duty-cycling by +34% to +107% on bandwidth-bound decode. */
static inline int cpu_gov_active_for(const cpu_gov *g, double target, int force_full_burst) {
    if (force_full_burst || g->style == CPU_STYLE_DUTY) return g->max_nt;
    int nt = (g->style == CPU_STYLE_THREADS) ? (int)floor(target + 0.5) : (int)ceil(target - 1e-6);
    if (nt < 1) nt = 1;
    if (nt > g->max_nt) nt = g->max_nt;
    return nt;
}

/* THREADS normally rounds to an integer number of participants.  An explicit
 * fractional cap still needs duty pacing, so round up when the initial count
 * could not supply the requested CPU budget. */
static inline int cpu_gov_cap_active_for(const cpu_gov *g, double target, int nt, int has_limit) {
    if (g->style == CPU_STYLE_THREADS && has_limit && target > (double)nt + 1e-4) {
        nt = (int)ceil(target - 1e-6);
        if (nt < 1) nt = 1;
        if (nt > g->max_nt) nt = g->max_nt;
    }
    return nt;
}

static inline void cpu_gov_compute(cpu_gov *g, int phase, int pos, int tl, float hr,
                                   double now_s, int *out_nt, double *out_target) {
    phase &= 1;
    if (tl < g->th_min) g->th_min = tl;
    if (tl > g->th_max) g->th_max = tl;
    if (hr > g->hr_peak) g->hr_peak = hr;

    const double base = (phase == CPU_PHASE_PREFILL) ? g->prefill_t : g->decode_t;
    if (g->mode == CPU_GOV_STATIC) {
        const double uncapped = cpu_gov_round01(base);
        const double hard_cap = cpu_gov_hard_cap(g, base);
        double target = hard_cap > 0.0 ? cpu_gov_round_cap(uncapped, hard_cap) : uncapped;
        const int binding_limit = hard_cap > 0.0 && target < uncapped;
        const int full_burst = binding_limit && g->style != CPU_STYLE_THREADS;
        if (target > (double)g->max_nt) target = (double)g->max_nt;
        int nt = cpu_gov_active_for(g, target, full_burst);
        nt = cpu_gov_cap_active_for(g, target, nt, binding_limit);
        /* An explicit binding cap remains a duty cap in THREADS style too:
         * selecting fewer threads alone does not implement a fractional budget. */
        double lim_t = (binding_limit || (g->style != CPU_STYLE_THREADS && target < (double)nt - 1e-4)) ? target : 0.0;
        g->cur_cpus = target;
        if (target < g->cur_min) g->cur_min = target;
        if (target > g->cur_max) g->cur_max = target;
        *out_nt = nt;
        *out_target = lim_t;
        return;
    }

    /* Dynamic continuous fractional modes (.01..max_nt): temperature + phase + context length.
     * Establish the dynamic floor first, then apply hard caps: a configured
     * cap is an upper bound, not a request that can be undone by dyn_min. */
    double phase_cap = base < g->dyn_max ? base : g->dyn_max;
    /* A percentage is relative to the dynamic phase cap (the phase request
     * limited by dyn_max), not to the later thermal-adjusted target.  Keep
     * that denominator stable while applying the cap after the floor. */
    const double pct_base = phase_cap;
    if (phase_cap < g->dyn_min) phase_cap = g->dyn_min;
    const double uncapped_phase_cap = phase_cap;
    const double hard_cap = cpu_gov_hard_cap(g, pct_base);
    if (hard_cap > 0.0 && phase_cap > hard_cap) phase_cap = hard_cap;
    /* strtod accepts values whose product underflows to zero.  Keep the
     * limiter representable rather than accidentally turning it off. */
    if (phase_cap <= 0.0) phase_cap = 0.000001;
    const int reduced_by_limit = hard_cap > 0.0 && phase_cap < uncapped_phase_cap;

    /* Continuous effective headroom: prefer live ADPF headroom, fall back to coarse thermal level */
    const int ti = tl < 0 ? 0 : tl > 3 ? 3 : tl;
    const double eff_hr = hr >= 0.0f ? (double)hr
                                     : (ti == 0 ? 0.55 : ti == 1 ? 0.76 : ti == 2 ? 0.90 : 1.04);

    /* Smooth piecewise-linear thermal curves covering the full .01..99 fractional continuum */
    static const double hr_x[6]   = { 0.55, 0.72, 0.85, 0.95, 1.05, 1.15 };
    static const double dec_y[6]  = { 1.00, 0.75, 0.60, 0.45, 0.28, 0.15 };
    static const double pre_y[6]  = { 1.00, 0.98, 0.88, 0.72, 0.55, 0.35 };
    const double scale = cpu_gov_interp(eff_hr, hr_x,
                                        phase == CPU_PHASE_PREFILL ? pre_y : dec_y, 6);
    double th_ceil = phase_cap * scale;
    if (th_ceil < g->dyn_min) th_ceil = g->dyn_min;

    double want;
    if (g->mode == CPU_GOV_COOL) {
        const double err = g->thermal_target - eff_hr;
        /* Seed directly from continuous thermal curve on first sample when already warm */
        double cur = (g->last_eval_s == 0.0 && err < 0.0)
                         ? th_ceil
                         : (g->cur_cpus > 0.0 ? g->cur_cpus : phase_cap);
        if (err < 0.0) {
            /* Proportional heat shed down to .01 precision (no coarse 0.25 step floor) */
            double step = err * 1.80;
            if (step > -0.02) step = -0.02;
            want = cur + step;
            g->last_hot_s = now_s;
        } else if (err > 0.02 && (g->last_hot_s == 0.0 || now_s - g->last_hot_s >= 3.0)) {
            double step = err * 0.60;
            if (step > 0.20) step = 0.20;
            want = cur + step;
        } else {
            want = cur;
        }
        if (phase == CPU_PHASE_PREFILL && err >= 0.0) want += 0.75;
        if (want > phase_cap) want = phase_cap;
        if (want < g->dyn_min) want = g->dyn_min;
    } else {
        want = th_ceil;
        /* Continuous log2 context-length adjustment on decode:
         * pos <= 256 -> -0.35, 1024 -> 0.00, 4096 -> +0.35, >= 8192 -> +0.75 */
        if (phase == CPU_PHASE_DECODE) {
            const double p = pos > 256 ? (double)pos : 256.0;
            const double lp = log2(p / 256.0); /* 0.0 at 256, 2.0 at 1024, 4.0 at 4096, 5.0 at 8192 */
            static const double cx[4] = { 0.0, 2.0, 4.0, 5.0 };
            static const double cy[4] = { -0.35, 0.00, 0.35, 0.75 };
            const double ctx_adj = cpu_gov_interp(lp, cx, cy, 4);
            double max_ctx = phase_cap * cpu_gov_interp(eff_hr, hr_x, pre_y, 6);
            if (max_ctx < th_ceil) max_ctx = th_ceil;
            want += ctx_adj;
            if (want > max_ctx) want = max_ctx;
            if (want > phase_cap) want = phase_cap;
            if (want < g->dyn_min) want = g->dyn_min;
        }
        /* Fast attack on heat, smooth 0.20-CPU/step recovery after 3s cool-down */
        if (g->last_eval_s > 0.0 && phase == g->phase) {
            if (want < g->cur_cpus - 0.005) {
                g->last_hot_s = now_s;
            } else if (want > g->cur_cpus + 0.005) {
                if (g->last_hot_s > 0.0 && now_s - g->last_hot_s < 3.0) {
                    want = g->cur_cpus;
                } else if (want - g->cur_cpus > 0.20) {
                    want = g->cur_cpus + 0.20;
                }
            }
        }
    }

    want = hard_cap > 0.0 ? cpu_gov_round_cap(want, hard_cap) : cpu_gov_round01(want);
    if (want > phase_cap) want = phase_cap;
    if (want > (double)g->max_nt) want = (double)g->max_nt;
    /* Rounding and the dynamic floor must not move the result outside the
     * hard cap.  If the cap is below dyn_min, the cap wins. */
    const double floor = g->dyn_min < phase_cap ? g->dyn_min : phase_cap;
    if (want < floor) want = floor;
    if (hard_cap > 0.0 && want > hard_cap) want = hard_cap;
    if (want > phase_cap) want = phase_cap;

    g->cur_cpus = want;
    if (want < g->cur_min) g->cur_min = want;
    if (want > g->cur_max) g->cur_max = want;

    const int full_burst = reduced_by_limit && g->style != CPU_STYLE_THREADS;
    int nt = cpu_gov_active_for(g, want, full_burst);
    nt = cpu_gov_cap_active_for(g, want, nt, reduced_by_limit);
    const double lim_t = (reduced_by_limit || (g->style != CPU_STYLE_THREADS && want < (double)nt - 1e-4)) ? want : 0.0;
    *out_nt = nt;
    *out_target = lim_t;
}

static inline void cpu_gov_attach(cpu_gov *g, pool_t *p) {
    if (!g) return;
    g->pool = p;
    if (p && g->active) pool_set_pace(p, cpu_gov_pace_cb, g);
}

static inline void cpu_gov_update(cpu_gov *g, int phase, int pos, int force) {
    if (!g || !g->active) return;
    const double now_s = cpu_lim_wall_s();
    const int phase_changed = (phase != g->phase);
    if (phase_changed) cpu_lim_set_phase(&g->lim, phase);
    if (!force && !phase_changed && g->last_eval_s > 0.0 && now_s - g->last_eval_s < 0.5)
        return;
    const int tl = g->mode != CPU_GOV_STATIC ? thermal_level() : 0;
    const float hr = g->mode != CPU_GOV_STATIC ? thermal_headroom() : -1.0f;
    int nt = g->max_nt;
    double lim_t = 0.0;
    cpu_gov_compute(g, phase, pos, tl, hr, now_s, &nt, &lim_t);
    g->phase = phase;
    g->pos = pos;
    g->last_eval_s = now_s;
    g->active_nt = nt;
    if (g->pool) pool_set_active(g->pool, nt);
    cpu_lim_set(&g->lim, lim_t);
    if (g->trace && (g->last_trace_cpus < 0.0 || phase_changed || fabs(g->cur_cpus - g->last_trace_cpus) >= 0.05)) {
        g->last_trace_cpus = g->cur_cpus;
        fprintf(stderr, "[cpu-gov] t=%.1fs ph=%s pos=%d hr=%.3f th=%d -> %.2f CPUs (act=%d/%d)\n",
                now_s - g->start_s, phase == CPU_PHASE_PREFILL ? "pre" : "dec",
                pos, hr, tl, g->cur_cpus, nt, g->max_nt);
    }
}

static inline void cpu_gov_pace_token(cpu_gov *g, int pos) {
    if (!g || !g->active) return;
    cpu_lim_pace(&g->lim, 1);
    if (g->mode != CPU_GOV_STATIC) cpu_gov_update(g, CPU_PHASE_DECODE, pos, 0);
}

static inline void cpu_gov_report(const cpu_gov *g) {
    if (!g || !g->active) return;
    const double pw = g->lim.phase_wall[CPU_PHASE_PREFILL];
    const double dw = g->lim.phase_wall[CPU_PHASE_DECODE];
    if (pw < 1e-4 && dw < 1e-4) return;
    fprintf(stderr, "cpu gov: prefill %.0f%% (%.2fs, sleep %.2fs) | decode %.0f%% (%.2fs, sleep %.2fs) | act=%d/%d cur=%.2f",
            cpu_lim_pct(&g->lim, CPU_PHASE_PREFILL), pw, g->lim.phase_sleep[CPU_PHASE_PREFILL],
            cpu_lim_pct(&g->lim, CPU_PHASE_DECODE), dw, g->lim.phase_sleep[CPU_PHASE_DECODE],
            g->active_nt, g->max_nt, g->cur_cpus);
    if (g->mode != CPU_GOV_STATIC && g->cur_min <= g->cur_max)
        fprintf(stderr, " (%.2f..%.2f)", g->cur_min, g->cur_max);
    if (g->mode != CPU_GOV_STATIC && g->th_max >= 0)
        fprintf(stderr, " | thermal %d..%d (peak hr %.2f)", g->th_min, g->th_max, g->hr_peak);
    fprintf(stderr, "\n");
}
