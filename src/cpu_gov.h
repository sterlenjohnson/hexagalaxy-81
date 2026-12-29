#pragma once
/* Unified CPU budget controller: fractional threads (-t 4.5), phase split
 * (--prefill-t / --decode-t), Docker-style duty limiter (-t 6 --cpu-limit 50%),
 * and dynamic temperature + context-length governor (--cpu-dyn). */

#include "cpu_limit.h"
#include "pool.h"
#include "thermal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { CPU_GOV_STATIC = 0, CPU_GOV_BALANCED = 1, CPU_GOV_COOL = 2 };
enum { CPU_STYLE_HYBRID = 0, CPU_STYLE_THREADS = 1, CPU_STYLE_DUTY = 2 };

typedef struct cpu_gov {
    int max_nt;              /* pool allocated thread count */
    int mode;                /* CPU_GOV_STATIC / BALANCED / COOL */
    int style;               /* CPU_STYLE_HYBRID / THREADS / DUTY */
    int period_ms;           /* pacing window ms (default 25) */
    double prefill_t;        /* 0 = max_nt; >0 = fractional or int CPUs */
    double decode_t;         /* 0 = prefill_t or max_nt */
    double limit_pct;        /* 0..1.0 from --cpu-limit 50% (0 = off) */
    double limit_cpus;       /* >0 from --cpu-limit 4.5 (0 = off) */
    double dyn_min, dyn_max; /* dynamic bounds (default 2.0 .. max_nt) */
    double thermal_target;   /* headroom setpoint for COOL mode (default 0.85) */
    int active;              /* 1 if any limit/split/dyn/telemetry is active */
    int log_stats;           /* print summary line */
    /* Runtime state */
    int phase, pos, active_nt;
    double cur_cpus;
    double last_eval_s, last_hot_s;
    int th_min, th_max;
    float hr_peak;
    pool_t *pool;
    cpu_limiter lim;
} cpu_gov;

/* Parse "--cpu-limit 50%" (sets *pct) or "--cpu-limit 4.5" (sets *cpus). Returns 0 ok. */
static inline int cpu_gov_parse_limit(const char *s, double *pct, double *cpus) {
    if (!s || !*s) return -1;
    char *end = NULL;
    double v = strtod(s, &end);
    if (end == s || v <= 0.0) return -1;
    while (*end == ' ') end++;
    if (*end == '%') {
        if (v > 100.0) v = 100.0;
        *pct = v / 100.0;
        *cpus = 0.0;
        return 0;
    }
    *cpus = v;
    *pct = 0.0;
    return 0;
}

static inline int cpu_gov_parse_mode(const char *s) {
    if (!s || !*s || !strcmp(s, "0") || !strcmp(s, "off") || !strcmp(s, "static")) return CPU_GOV_STATIC;
    if (!strcmp(s, "cool") || !strcmp(s, "target") || !strcmp(s, "2")) return CPU_GOV_COOL;
    return CPU_GOV_BALANCED;
}

static inline int cpu_gov_parse_style(const char *s) {
    if (!s || !*s || !strcmp(s, "hybrid")) return CPU_STYLE_HYBRID;
    if (!strcmp(s, "threads")) return CPU_STYLE_THREADS;
    if (!strcmp(s, "duty")) return CPU_STYLE_DUTY;
    return CPU_STYLE_HYBRID;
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
    g->max_nt = max_nt;
    g->mode = mode;
    g->style = style;
    g->period_ms = period_ms > 0 ? period_ms : 25;
    g->prefill_t = prefill_t > 0.0 ? prefill_t : (req_t > 0.0 ? req_t : (double)max_nt);
    g->decode_t = decode_t > 0.0 ? decode_t : (req_t > 0.0 ? req_t : (double)max_nt);
    if (g->prefill_t > (double)max_nt) g->prefill_t = (double)max_nt;
    if (g->decode_t > (double)max_nt) g->decode_t = (double)max_nt;
    g->limit_pct = (limit_pct > 0.0 && limit_pct < 1.0) ? limit_pct : 0.0;
    g->limit_cpus = limit_cpus > 0.0 ? limit_cpus : 0.0;
    g->dyn_min = dyn_min > 0.0 ? dyn_min : (max_nt >= 2 ? 2.0 : 1.0);
    g->dyn_max = (dyn_max > 0.0 && dyn_max <= (double)max_nt) ? dyn_max : (double)max_nt;
    if (g->dyn_min > g->dyn_max) g->dyn_min = g->dyn_max;
    g->thermal_target = (thermal_target > 0.3 && thermal_target <= 1.2) ? thermal_target : 0.85;
    g->active_nt = max_nt;
    g->cur_cpus = g->prefill_t;
    g->th_min = 99;
    g->th_max = -1;
    g->hr_peak = -1.0f;
    const int has_frac = (fabs(g->prefill_t - (double)max_nt) > 1e-4) ||
                         (fabs(g->decode_t - (double)max_nt) > 1e-4);
    const char *lg = getenv("FOLD8_CPU_GOV_LOG");
    g->log_stats = (lg && *lg && strcmp(lg, "0") != 0);
    g->active = (g->mode != CPU_GOV_STATIC) || has_frac ||
                (g->limit_pct > 0.0) || (g->limit_cpus > 0.0) || g->log_stats;
    cpu_lim_init(&g->lim, 0.0, g->period_ms);
}

static inline int cpu_gov_active_for(const cpu_gov *g, double target, int force_full_burst) {
    if (force_full_burst || g->style == CPU_STYLE_DUTY) return g->max_nt;
    int nt = (int)ceil(target - 1e-6);
    if (g->style == CPU_STYLE_HYBRID && g->max_nt >= 4 && nt < 4 && target >= 1.5) nt = 4;
    if (nt < 1) nt = 1;
    if (nt > g->max_nt) nt = g->max_nt;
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
        double target = base;
        int full_burst = 0;
        if (g->limit_cpus > 0.0 && g->limit_cpus < target) {
            target = g->limit_cpus;
            full_burst = 1;
        } else if (g->limit_pct > 0.0) {
            target = base * g->limit_pct;
            full_burst = 1;
        }
        int nt = cpu_gov_active_for(g, target, full_burst);
        /* If target equals active integer thread count (no duty limiting needed),
         * set limiter target to 0 so pool_run has zero pacing overhead. */
        double lim_t = (target < (double)nt - 1e-4) ? target : 0.0;
        *out_nt = nt;
        *out_target = lim_t;
        return;
    }

    /* Dynamic modes: temperature + phase + context length */
    double phase_cap = base < g->dyn_max ? base : g->dyn_max;
    if (g->limit_cpus > 0.0 && g->limit_cpus < phase_cap) phase_cap = g->limit_cpus;
    if (g->limit_pct > 0.0) phase_cap *= g->limit_pct;
    if (phase_cap < g->dyn_min) phase_cap = g->dyn_min;

    /* Thermal ceiling and desired target */
    static const double bal_pre[4] = { 1.00, 1.00, 0.85, 0.70 };
    static const double bal_dec[4] = { 1.00, 0.85, 0.65, 0.48 };
    int ti = tl < 0 ? 0 : tl > 3 ? 3 : tl;
    double th_ceil = phase_cap * (phase == CPU_PHASE_PREFILL ? bal_pre[ti] : bal_dec[ti]);
    if (th_ceil < g->dyn_min) th_ceil = g->dyn_min;

    double want;
    if (g->mode == CPU_GOV_COOL) {
        float eff_hr = hr >= 0.0f ? hr : (ti == 0 ? 0.55f : ti == 1 ? 0.78f : ti == 2 ? 0.92f : 1.05f);
        double err = g->thermal_target - (double)eff_hr;
        /* If starting already warmer than target, seed from thermal ceiling
         * instead of taking several seconds to ramp down from max_nt. */
        double cur = (g->last_eval_s == 0.0 && err < 0.0)
                         ? th_ceil
                         : (g->cur_cpus > 0.0 ? g->cur_cpus : phase_cap);
        if (err < 0.0) {
            double step = err * 2.5;
            if (step > -0.25) step = -0.25;
            want = cur + step;
            g->last_hot_s = now_s;
        } else if (err > 0.04 && (g->last_hot_s == 0.0 || now_s - g->last_hot_s >= 5.0)) {
            double step = err * 0.8;
            if (step > 0.25) step = 0.25;
            want = cur + step;
        } else {
            want = cur;
        }
        if (phase == CPU_PHASE_PREFILL && err >= 0.0) want += 1.0;
        if (want > phase_cap) want = phase_cap;
        if (want < g->dyn_min) want = g->dyn_min;
    } else {
        want = th_ceil;
        /* Context-length adjustment on decode: short ctx saves heat; long ctx gets priority up to thermal ceiling */
        if (phase == CPU_PHASE_DECODE) {
            if (pos < 1024) want -= 0.5;
            else if (pos >= 8192) want += 1.0;
            else if (pos >= 4096) want += 0.5;
            if (want > th_ceil) want = th_ceil;
            if (want < g->dyn_min) want = g->dyn_min;
        }
        /* Hysteresis: step down immediately; step back up gradually after 5s cool-down */
        if (g->last_eval_s > 0.0 && phase == g->phase) {
            if (want < g->cur_cpus - 1e-4) {
                g->last_hot_s = now_s;
            } else if (want > g->cur_cpus + 1e-4) {
                if (g->last_hot_s > 0.0 && now_s - g->last_hot_s < 5.0) {
                    want = g->cur_cpus;
                } else if (want - g->cur_cpus > 0.5) {
                    want = g->cur_cpus + 0.5;
                }
            }
        }
    }
    g->cur_cpus = want;
    int full_burst = (g->limit_pct > 0.0 || g->limit_cpus > 0.0);
    int nt = cpu_gov_active_for(g, want, full_burst);
    double lim_t = (want < (double)nt - 1e-4) ? want : 0.0;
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
    if (!force && !phase_changed && g->last_eval_s > 0.0 && now_s - g->last_eval_s < 1.0)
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
    fprintf(stderr, "cpu gov: prefill %.0f%% (%.2fs, sleep %.2fs) | decode %.0f%% (%.2fs, sleep %.2fs) | act=%d/%d",
            cpu_lim_pct(&g->lim, CPU_PHASE_PREFILL), pw, g->lim.phase_sleep[CPU_PHASE_PREFILL],
            cpu_lim_pct(&g->lim, CPU_PHASE_DECODE), dw, g->lim.phase_sleep[CPU_PHASE_DECODE],
            g->active_nt, g->max_nt);
    if (g->mode != CPU_GOV_STATIC && g->th_max >= 0)
        fprintf(stderr, " | thermal %d..%d (peak hr %.2f)", g->th_min, g->th_max, g->hr_peak);
    fprintf(stderr, "\n");
}
