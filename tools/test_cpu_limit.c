#include "cpu_gov.h"
#include "pool.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { volatile uint64_t sink; int iters; int active_seen[32]; } burn_job;

static void burn_fn(void *arg, int tid, int nt, int n) {
    (void)n;
    burn_job *j = (burn_job *)arg;
    if (tid < 32) j->active_seen[tid] = nt;
    uint64_t x = (uint64_t)tid + 1;
    for (int i = 0; i < j->iters; i++) x = x * 6364136223846793005ULL + 1442695040888963407ULL;
    j->sink ^= x;
}

int main(void) {
    /* 1. pool_set_active correctness across 6 -> 4 -> 1 -> 6 transitions */
    pool_t *p = pool_create(6);
    if (!p || pool_size(p) != 6 || pool_max_size(p) != 6) {
        fprintf(stderr, "cpu_limit: pool_create(6) failed\n"); return 1;
    }
    int seq[6] = { 6, 4, 2, 1, 5, 6 };
    for (int k = 0; k < 6; k++) {
        pool_set_active(p, seq[k]);
        if (pool_size(p) != seq[k]) {
            fprintf(stderr, "cpu_limit: pool_size expected %d got %d\n", seq[k], pool_size(p)); return 1;
        }
        burn_job bj; memset(&bj, 0, sizeof bj); bj.iters = 50000;
        pool_run(p, burn_fn, &bj, 64);
        for (int t = 0; t < 6; t++) {
            int want = t < seq[k] ? seq[k] : 0;
            if (bj.active_seen[t] != want) {
                fprintf(stderr, "cpu_limit: step %d tid %d expected %d got %d\n", k, t, want, bj.active_seen[t]);
                pool_destroy(p); return 1;
            }
        }
    }

    /* 2. Fractional limit (-t 4.5 -> 5 active threads, 450% CPU) and Docker limit (6t @ 50% -> 300% CPU) */
    {
        cpu_gov g;
        cpu_gov_init(&g, 6, 4.5, 0, 0, 0.0, 0.0, CPU_GOV_STATIC, CPU_STYLE_HYBRID, 0, 0, 0, 20);
        cpu_gov_attach(&g, p);
        cpu_gov_update(&g, CPU_PHASE_DECODE, 128, 1);
        if (pool_size(p) != 5 || fabs(g.lim.target_cpus - 4.5) > 1e-6) {
            fprintf(stderr, "cpu_limit: 4.5t config wrong (nt=%d target=%.2f)\n", pool_size(p), g.lim.target_cpus);
            pool_destroy(p); return 1;
        }
        /* Docker-style -t 6 --cpu-limit 50% -> 6 active threads, 3.0 target CPUs */
        double pct = 0, cpus = 0;
        if (cpu_gov_parse_limit("50%", &pct, &cpus) != 0 || fabs(pct - 0.5) > 1e-6 || cpus != 0.0) {
            fprintf(stderr, "cpu_limit: parse 50%% failed\n"); pool_destroy(p); return 1;
        }
        cpu_gov_init(&g, 6, 6.0, 0, 0, pct, cpus, CPU_GOV_STATIC, CPU_STYLE_HYBRID, 0, 0, 0, 20);
        cpu_gov_attach(&g, p);
        cpu_gov_update(&g, CPU_PHASE_DECODE, 128, 1);
        if (pool_size(p) != 6 || fabs(g.lim.target_cpus - 3.0) > 1e-6) {
            fprintf(stderr, "cpu_limit: 6t@50%% config wrong (nt=%d target=%.2f)\n", pool_size(p), g.lim.target_cpus);
            pool_destroy(p); return 1;
        }
        /* Run a ~250ms synthetic burn and verify limiter caps aggregate CPU <= 360% (target 300%) */
        double t0 = cpu_lim_wall_s();
        burn_job bj; memset(&bj, 0, sizeof bj); bj.iters = 400000;
        while (cpu_lim_wall_s() - t0 < 0.25) pool_run(p, burn_fn, &bj, 64);
        cpu_lim_pace(&g.lim, 1);
        double measured = cpu_lim_pct(&g.lim, CPU_PHASE_DECODE);
        if (measured > 365.0 || measured < 100.0) {
            fprintf(stderr, "cpu_limit: 6t@50%% measured %.1f%% out of expected range\n", measured);
            pool_destroy(p); return 1;
        }
        pool_set_pace(p, NULL, NULL);
    }

    /* 3. Phase split (--prefill-t 6 --decode-t 4.5) */
    {
        cpu_gov g;
        cpu_gov_init(&g, 6, 6.0, 6.0, 4.5, 0.0, 0.0, CPU_GOV_STATIC, CPU_STYLE_HYBRID, 0, 0, 0, 25);
        cpu_gov_attach(&g, p);
        cpu_gov_update(&g, CPU_PHASE_PREFILL, 512, 1);
        if (pool_size(p) != 6 || g.lim.target_cpus != 0.0) {
            fprintf(stderr, "cpu_limit: phase prefill wrong (nt=%d target=%.2f)\n", pool_size(p), g.lim.target_cpus);
            pool_destroy(p); return 1;
        }
        cpu_gov_update(&g, CPU_PHASE_DECODE, 512, 1);
        if (pool_size(p) != 5 || fabs(g.lim.target_cpus - 4.5) > 1e-6) {
            fprintf(stderr, "cpu_limit: phase decode wrong (nt=%d target=%.2f)\n", pool_size(p), g.lim.target_cpus);
            pool_destroy(p); return 1;
        }
        pool_set_pace(p, NULL, NULL);
    }

    /* 4. Full .01..99 fractional scale maps to exact nt = ceil(target) and duty cap */
    {
        const double pts[] = { 0.01, 0.25, 0.50, 0.99, 1.01, 1.50, 2.37, 3.00, 3.73, 4.25, 5.75, 5.99, 6.00 };
        const int want_nt[] = { 1, 1, 1, 1, 2, 2, 3, 3, 4, 5, 6, 6, 6 };
        for (int i = 0; i < (int)(sizeof pts / sizeof pts[0]); i++) {
            cpu_gov g;
            cpu_gov_init(&g, 6, pts[i], 0, 0, 0.0, 0.0, CPU_GOV_STATIC, CPU_STYLE_HYBRID, 0, 0, 0, 20);
            int nt = 0; double lim_t = 0.0;
            cpu_gov_compute(&g, CPU_PHASE_DECODE, 128, 0, 0.5f, 1.0, &nt, &lim_t);
            double expect_lim = (pts[i] < (double)want_nt[i] - 1e-4) ? pts[i] : 0.0;
            if (nt != want_nt[i] || fabs(lim_t - expect_lim) > 1e-4) {
                fprintf(stderr, "cpu_limit: frac %.2f wrong (nt=%d want=%d lim=%.2f want=%.2f)\n",
                        pts[i], nt, want_nt[i], lim_t, expect_lim);
                pool_destroy(p); return 1;
            }
        }
        /* Sub-1-core live burn: -t 0.50 -> 1 active thread, ~50% CPU */
        cpu_gov g;
        cpu_gov_init(&g, 6, 0.50, 0, 0, 0.0, 0.0, CPU_GOV_STATIC, CPU_STYLE_HYBRID, 0, 0, 0, 20);
        cpu_gov_attach(&g, p);
        cpu_gov_update(&g, CPU_PHASE_DECODE, 128, 1);
        double t0 = cpu_lim_wall_s();
        burn_job bj; memset(&bj, 0, sizeof bj); bj.iters = 200000;
        while (cpu_lim_wall_s() - t0 < 0.25) pool_run(p, burn_fn, &bj, 16);
        cpu_lim_pace(&g.lim, 1);
        double m50 = cpu_lim_pct(&g.lim, CPU_PHASE_DECODE);
        if (pool_size(p) != 1 || m50 > 85.0 || m50 < 20.0) {
            fprintf(stderr, "cpu_limit: 0.50t measured %.1f%% (nt=%d) out of range\n", m50, pool_size(p));
            pool_destroy(p); return 1;
        }
        pool_set_pace(p, NULL, NULL);
    }

    /* 5. Continuous dynamic heat-mitigation scales smoothly (.01..99) with headroom + context */
    {
        cpu_gov g;
        cpu_gov_init(&g, 6, 6.0, 0, 0, 0.0, 0.0, CPU_GOV_BALANCED, CPU_STYLE_HYBRID, 0.50, 6.0, 0.85, 25);
        int nt_cool_short = 0, nt_cool_long = 0, nt_crit = 0;
        double t_cool_short = 0, t_cool_long = 0, t_crit = 0;
        cpu_gov_compute(&g, CPU_PHASE_DECODE, 256, 0, 0.55f, 1.0, &nt_cool_short, &t_cool_short);
        g.last_eval_s = 0.0;
        cpu_gov_compute(&g, CPU_PHASE_DECODE, 8192, 0, 0.55f, 2.0, &nt_cool_long, &t_cool_long);
        g.last_eval_s = 0.0;
        cpu_gov_compute(&g, CPU_PHASE_DECODE, 256, 3, 1.05f, 3.0, &nt_crit, &t_crit);
        double eff_short = t_cool_short > 0 ? t_cool_short : (double)nt_cool_short;
        double eff_long  = t_cool_long  > 0 ? t_cool_long  : (double)nt_cool_long;
        double eff_crit  = t_crit       > 0 ? t_crit       : (double)nt_crit;
        if (!(eff_long > eff_short && eff_short > eff_crit && nt_crit <= 2 && eff_crit <= 2.0)) {
            fprintf(stderr, "cpu_limit: dynamic ordering wrong (long=%.2f short=%.2f crit=%.2f nt=%d)\n",
                    eff_long, eff_short, eff_crit, nt_crit);
            pool_destroy(p); return 1;
        }
        /* Monotonic continuous sweep across headroom 0.55 .. 1.15 must hit fractional values */
        double prev = 7.0; int frac_hits = 0;
        for (int k = 0; k <= 12; k++) {
            float hr = 0.55f + 0.05f * (float)k;
            int nt = 0; double lt = 0.0;
            g.last_eval_s = 0.0;
            cpu_gov_compute(&g, CPU_PHASE_DECODE, 1024, k >= 9 ? 3 : k >= 6 ? 2 : k >= 3 ? 1 : 0,
                            hr, 10.0 + k, &nt, &lt);
            double eff = lt > 0 ? lt : (double)nt;
            if (eff > prev + 1e-6 || nt != (int)ceil(eff - 1e-6)) {
                fprintf(stderr, "cpu_limit: continuous curve non-monotonic at hr=%.2f (eff=%.2f prev=%.2f nt=%d)\n",
                        hr, eff, prev, nt);
                pool_destroy(p); return 1;
            }
            if (fabs(eff - floor(eff + 0.5)) > 0.01) frac_hits++;
            prev = eff;
        }
        if (frac_hits < 6) {
            fprintf(stderr, "cpu_limit: expected continuous fractional steps, got %d\n", frac_hits);
            pool_destroy(p); return 1;
        }
    }

    pool_destroy(p);
    printf("cpu_limit: ok\n");
    return 0;
}
