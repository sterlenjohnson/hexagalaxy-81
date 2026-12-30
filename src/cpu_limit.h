#pragma once
/* Barrier-aligned userspace CFS CPU duty limiter (Step 4.3b).
 *
 * Uses CLOCK_PROCESS_CPUTIME_ID (aggregate CPU time across all threads, like
 * Docker/cgroups cpuacct) vs CLOCK_MONOTONIC wall time. Pacing sleeps occur
 * strictly between pool_run() barriers or tokens (never mid-barrier), so all
 * workers enter idle C-states together and flash/NPU wait time naturally
 * counts toward the cooling window without extra sleep. */

#include <stdint.h>
#include <string.h>
#include <time.h>

enum { CPU_PHASE_PREFILL = 0, CPU_PHASE_DECODE = 1 };

typedef struct {
    double target_cpus;      /* <= 0: unlimited (measure only); > 0: e.g. 4.5 = 450% CPU */
    double period_s;         /* min pacing interval (default 0.025 s = 25 ms) */
    double win_wall, win_cpu;
    double phase_wall[2], phase_cpu[2], phase_sleep[2];
    int phase;               /* CPU_PHASE_PREFILL or CPU_PHASE_DECODE */
    int started;
    uint64_t sleeps;
} cpu_limiter;

static inline double cpu_lim_wall_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline double cpu_lim_proc_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline void cpu_lim_init(cpu_limiter *l, double target_cpus, int period_ms) {
    memset(l, 0, sizeof(*l));
    l->target_cpus = target_cpus > 0.0 ? target_cpus : 0.0;
    l->period_s = period_ms > 0 ? (double)period_ms * 1e-3 : 0.0;
    l->phase = CPU_PHASE_PREFILL;
    l->win_wall = cpu_lim_wall_s();
    l->win_cpu = cpu_lim_proc_s();
    l->started = 1;
}

static inline void cpu_lim_pace(cpu_limiter *l, int force) {
    if (!l || !l->started) return;
    double w_now = cpu_lim_wall_s();
    double w_dt = w_now - l->win_wall;
    if (!force && w_dt < l->period_s) return;
    double c_now = cpu_lim_proc_s();
    double c_dt = c_now - l->win_cpu;
    if (w_dt < 0.0) w_dt = 0.0;
    if (c_dt < 0.0) c_dt = 0.0;
    const int ph = l->phase & 1;
    l->phase_cpu[ph] += c_dt;
    if (l->target_cpus > 0.0 && c_dt > 0.0) {
        const double want_w = c_dt / l->target_cpus;
        if (want_w > w_dt + 0.0005) {
            double sl = want_w - w_dt;
            const double max_sl = l->target_cpus < 0.2 ? 5.0 : 1.0;
            if (sl > max_sl) sl = max_sl; /* keep cancellation responsive while supporting 0.01..0.99 */
            struct timespec req;
            req.tv_sec = (time_t)sl;
            req.tv_nsec = (long)((sl - (double)req.tv_sec) * 1e9);
            if (req.tv_nsec < 0) req.tv_nsec = 0;
            if (req.tv_nsec >= 1000000000L) { req.tv_sec++; req.tv_nsec = 0; }
            clock_nanosleep(CLOCK_MONOTONIC, 0, &req, NULL);
            double w_after = cpu_lim_wall_s();
            double c_after = cpu_lim_proc_s();
            double s_dt = w_after - w_now;
            double ce = c_after - c_now;
            if (s_dt > 0.0) l->phase_sleep[ph] += s_dt;
            if (ce > 0.0) l->phase_cpu[ph] += ce;
            w_dt = w_after - l->win_wall;
            if (w_dt < 0.0) w_dt = 0.0;
            w_now = w_after;
            c_now = c_after;
            l->sleeps++;
        }
    }
    l->phase_wall[ph] += w_dt;
    l->win_wall = w_now;
    l->win_cpu = c_now;
}

static inline void cpu_lim_set(cpu_limiter *l, double target_cpus) {
    if (!l || !l->started) return;
    cpu_lim_pace(l, 1);
    l->target_cpus = target_cpus > 0.0 ? target_cpus : 0.0;
}

static inline void cpu_lim_set_phase(cpu_limiter *l, int phase) {
    if (!l || !l->started) return;
    phase &= 1;
    if (l->phase == phase) return;
    /* Account elapsed time in the outgoing phase without forcing an extra sleep
     * across the prefill->decode transition. */
    const double w_now = cpu_lim_wall_s(), c_now = cpu_lim_proc_s();
    const double w_dt = w_now - l->win_wall, c_dt = c_now - l->win_cpu;
    if (w_dt > 0.0) l->phase_wall[l->phase] += w_dt;
    if (c_dt > 0.0) l->phase_cpu[l->phase] += c_dt;
    l->win_wall = w_now;
    l->win_cpu = c_now;
    l->phase = phase;
}

static inline double cpu_lim_pct(const cpu_limiter *l, int phase) {
    if (!l) return 0.0;
    phase &= 1;
    return l->phase_wall[phase] > 1e-6 ? 100.0 * l->phase_cpu[phase] / l->phase_wall[phase] : 0.0;
}
