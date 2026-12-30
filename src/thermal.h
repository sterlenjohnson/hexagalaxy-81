#pragma once
/* Thermal-aware pacing via Android ADPF (AThermal) with cpufreq sysfs fallback (Step 4.3).
 *
 * Returns a coarse thermal pressure level in 0..3:
 *   0 = cool / light    (status <= 1, headroom < 0.75)
 *   1 = moderate        (status == 2, headroom 0.75..0.90)
 *   2 = severe          (status == 3, headroom 0.90..1.00)
 *   3 = critical        (status >= 4, headroom >= 1.00)
 *
 * FOLD8_THERMAL_PACE=0 disables (always returns 0; default 1).
 * FOLD8_THERMAL_SIM=<0..3> forces a simulated level for tests. */

#include <glob.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef __ANDROID__
#include <dlfcn.h>
#endif

static inline double thermal_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline int thermal_ratio_level(double r) {
    if (r < 0.50) return 3;
    if (r < 0.70) return 2;
    if (r < 0.85) return 1;
    return 0;
}

static inline int thermal_sysfs_level(void) {
    /* Android kernels do not all name the first policy cpu6.  Look at both
     * policy* and per-CPU cpufreq directories, and use the most constrained available policy
     * so one unconstrained core cannot hide thermal pressure elsewhere. */
    static const char *const patterns[] = {
        "/sys/devices/system/cpu/cpufreq/policy*",
        "/sys/devices/system/cpu/cpu*/cpufreq"
    };
    double lowest = 1.0;
    int found = 0;
    for (size_t i = 0; i < sizeof patterns / sizeof patterns[0]; i++) {
        glob_t g = { 0 };
        if (glob(patterns[i], 0, NULL, &g) != 0) { globfree(&g); continue; }
        for (size_t j = 0; j < g.gl_pathc; j++) {
            char cur_path[4096], max_path[4096];
            const int a = snprintf(cur_path, sizeof cur_path, "%s/scaling_max_freq", g.gl_pathv[j]);
            const int b = snprintf(max_path, sizeof max_path, "%s/cpuinfo_max_freq", g.gl_pathv[j]);
            if (a < 0 || (size_t)a >= sizeof cur_path || b < 0 || (size_t)b >= sizeof max_path) continue;
            long cur = 0, mx = 0;
            FILE *f = fopen(cur_path, "r");
            if (f) { if (fscanf(f, "%ld", &cur) != 1) cur = 0; fclose(f); }
            f = fopen(max_path, "r");
            if (f) { if (fscanf(f, "%ld", &mx) != 1) mx = 0; fclose(f); }
            if (cur <= 0 || mx <= 0) continue;
            found = 1;
            const double r = (double)cur / (double)mx;
            if (r < lowest) lowest = r;
        }
        globfree(&g);
    }
    /* No readable cpufreq data is not evidence of heat; retain the historical
     * cool/default result for the coarse public API. */
    return found ? thermal_ratio_level(lowest) : 0;
}

#ifdef __ANDROID__
typedef void *(*th_acq_fn)(void);
typedef int (*th_stat_fn)(void *);
typedef float (*th_hr_fn)(void *, int);
typedef void (*th_rel_fn)(void *);

static struct {
    int init;
    void *lib, *mgr;
    th_stat_fn get_stat;
    th_hr_fn get_hr;
    th_rel_fn rel;
    double last_poll, last_hr;
    int cached;
    float hr;
} g_th;

static void thermal_cleanup(void) {
    if (g_th.mgr && g_th.rel) { g_th.rel(g_th.mgr); g_th.mgr = NULL; }
    if (g_th.lib) { dlclose(g_th.lib); g_th.lib = NULL; }
}
#endif

static inline int thermal_level(void) {
    const char *sim = getenv("FOLD8_THERMAL_SIM");
    if (sim && *sim) {
        int s = atoi(sim);
        return s < 0 ? 0 : s > 3 ? 3 : s;
    }
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("FOLD8_THERMAL_PACE");
        on = (e && *e) ? (strcmp(e, "0") != 0) : 1;
    }
    if (!on) return 0;
#ifdef __ANDROID__
    if (!g_th.init) {
        g_th.init = 1;
        g_th.hr = -1.0f;
        g_th.lib = dlopen("/system/lib64/libandroid.so", RTLD_LAZY);
        if (g_th.lib) {
            th_acq_fn acq = (th_acq_fn)dlsym(g_th.lib, "AThermal_acquireManager");
            g_th.get_stat = (th_stat_fn)dlsym(g_th.lib, "AThermal_getCurrentThermalStatus");
            g_th.get_hr = (th_hr_fn)dlsym(g_th.lib, "AThermal_getThermalHeadroom");
            g_th.rel = (th_rel_fn)dlsym(g_th.lib, "AThermal_releaseManager");
            if (acq && g_th.get_stat) {
                g_th.mgr = acq();
                if (g_th.mgr) atexit(thermal_cleanup);
            }
        }
    }
    const double t = thermal_now_s();
    if (g_th.last_poll > 0.0 && t - g_th.last_poll < 1.0) return g_th.cached;
    g_th.last_poll = t;
    if (g_th.mgr && g_th.get_stat) {
        const int st = g_th.get_stat(g_th.mgr);
        if (g_th.get_hr && (g_th.last_hr == 0.0 || t - g_th.last_hr >= 10.0)) {
            g_th.last_hr = t;
            float hr = g_th.get_hr(g_th.mgr, 10);
            if (hr == hr && hr >= 0.0f) g_th.hr = hr; /* ignore NaN / error */
        }
        int lvl = st >= 4 ? 3 : st == 3 ? 2 : st == 2 ? 1 : 0;
        if (g_th.hr >= 1.00f && lvl < 3) lvl = 3;
        else if (g_th.hr >= 0.90f && lvl < 2) lvl = 2;
        else if (g_th.hr >= 0.75f && lvl < 1) lvl = 1;
        g_th.cached = lvl;
        return lvl;
    }
    g_th.cached = thermal_sysfs_level();
    return g_th.cached;
#else
    return thermal_sysfs_level();
#endif
}

/* Continuous ADPF thermal headroom (0.0..1.0+, <0 if unavailable). Refreshed via thermal_level(). */
static inline float thermal_headroom(void) {
    const char *sim = getenv("FOLD8_THERMAL_SIM");
    if (sim && *sim) {
        int s = atoi(sim);
        return s <= 0 ? 0.55f : s == 1 ? 0.78f : s == 2 ? 0.92f : 1.05f;
    }
    (void)thermal_level();
#ifdef __ANDROID__
    return g_th.init ? g_th.hr : -1.0f;
#else
    return -1.0f;
#endif
}
