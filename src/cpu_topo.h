#pragma once
/* Heterogeneous CPU core topology detection (Snapdragon Performance + Prime).
 *
 * Classifies usable online CPUs into two architectural tiers:
 *   CPU_TIER_P  ("pt")  : Performance cores (e.g. SM8850 cpu0-5 @ 3.63 GHz)
 *   CPU_TIER_PR ("prt") : Prime cores (e.g. SM8850 cpu6-7 @ 4.74 GHz)
 *
 * Auto-detects from /sys/devices/system/cpu/cpuN/{cpu_capacity,cpufreq/cpuinfo_max_freq}
 * intersected with sched_getaffinity(0, ...).  Override/test with FOLD8_CPU_TOPO, e.g.:
 *   FOLD8_CPU_TOPO="p:0-5;pr:6,7" */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "pool.h"
#include <ctype.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifdef CPU_SETSIZE
#define CPU_TOPO_MAX_ID CPU_SETSIZE
#else
#define CPU_TOPO_MAX_ID 1024
#endif

enum {
    CPU_TIER_P  = 0,
    CPU_TIER_PR = 1,
    CPU_TIER_COUNT = 2
};

static inline const char *cpu_tier_name(int tier) {
    static const char *const names[CPU_TIER_COUNT] = { "P", "Pr" };
    return (tier >= 0 && tier < CPU_TIER_COUNT) ? names[tier] : "?";
}

typedef struct {
    int n[CPU_TIER_COUNT];                      /* CPU count per tier */
    int cpus[CPU_TIER_COUNT][POOL_MAX_THREADS]; /* physical CPU IDs per tier (fastest-first inside tier) */
    unsigned long max_khz[CPU_TIER_COUNT];      /* max frequency kHz per tier (0 if unavailable) */
    int cap[CPU_TIER_COUNT];                    /* representative cpu_capacity per tier (0 if unavailable) */
    int total;                                  /* total usable CPUs across all tiers */
    int n_clusters;                             /* distinct hardware clusters detected (1..2) */
    int from_override;                          /* 1 if populated from FOLD8_CPU_TOPO / explicit spec */
} cpu_topo;

static inline unsigned long cpu_topo_read_ul(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    unsigned long v = 0;
    if (fscanf(f, "%lu", &v) != 1) v = 0;
    fclose(f);
    return v;
}

static inline int cpu_topo_has_cpu(const cpu_topo *t, int cpu) {
    for (int k = 0; k < CPU_TIER_COUNT; k++)
        for (int i = 0; i < t->n[k]; i++)
            if (t->cpus[k][i] == cpu) return 1;
    return 0;
}

static inline void cpu_topo_add(cpu_topo *t, int tier, int cpu, int cap, unsigned long khz) {
    if (tier < 0 || tier >= CPU_TIER_COUNT) return;
    if (cpu < 0 || cpu >= CPU_TOPO_MAX_ID) return;
    if (t->n[tier] >= POOL_MAX_THREADS || t->total >= POOL_MAX_THREADS) return;
    if (cpu_topo_has_cpu(t, cpu)) return;
    t->cpus[tier][t->n[tier]++] = cpu;
    if (cap > t->cap[tier]) t->cap[tier] = cap;
    if (khz > t->max_khz[tier]) t->max_khz[tier] = khz;
    t->total++;
}

/* Parse an explicit topology spec like "p:0-5;pr:6,7" (case-insensitive).
 * Returns 0 on success (at least one CPU parsed), -1 on malformed input. */
static inline int cpu_topo_parse(const char *spec, cpu_topo *t) {
    if (!spec || !t) return -1;
    memset(t, 0, sizeof(*t));
    const char *s = spec;
    while (*s) {
        while (*s && (isspace((unsigned char)*s) || *s == ';' || *s == '/')) s++;
        if (!*s) break;
        int tier = -1;
        if ((s[0] == 'p' || s[0] == 'P') && (s[1] == 'r' || s[1] == 'R') &&
            (s[2] == ':' || s[2] == '=' || ((s[2] == 't' || s[2] == 'T') && (s[3] == ':' || s[3] == '=')))) {
            tier = CPU_TIER_PR;
            s += (s[2] == 't' || s[2] == 'T') ? 4 : 3;
        } else if ((s[0] == 'p' || s[0] == 'P') &&
                   (s[1] == ':' || s[1] == '=' || ((s[1] == 't' || s[1] == 'T') && (s[2] == ':' || s[2] == '=')))) {
            tier = CPU_TIER_P;
            s += (s[1] == 't' || s[1] == 'T') ? 3 : 2;
        } else {
            return -1;
        }
        while (*s && *s != ';' && *s != '/') {
            while (*s == ' ' || *s == '\t' || *s == ',') s++;
            if (!*s || *s == ';' || *s == '/') break;
            if (!isdigit((unsigned char)*s)) return -1;
            char *end = NULL;
            long a = strtol(s, &end, 10);
            if (end == s || a < 0 || a >= CPU_TOPO_MAX_ID) return -1;
            long b = a;
            s = end;
            if (*s == '-') {
                s++;
                if (!isdigit((unsigned char)*s)) return -1;
                b = strtol(s, &end, 10);
                if (end == s || b < a || b >= CPU_TOPO_MAX_ID) return -1;
                s = end;
            }
            for (long c = a; c <= b; c++)
                cpu_topo_add(t, tier, (int)c, 0, 0);
            while (*s == ' ' || *s == '\t') s++;
            if (*s == ',') s++;
            else if (*s && *s != ';' && *s != '/') return -1;
        }
    }
    if (t->total <= 0) return -1;
    t->n_clusters = (t->n[CPU_TIER_P] > 0) + (t->n[CPU_TIER_PR] > 0);
    t->from_override = 1;
    return 0;
}

/* Detect online usable CPUs and partition into P (Performance) and Pr (Prime) tiers. */
static inline void cpu_topo_detect(cpu_topo *t) {
    if (!t) return;
    memset(t, 0, sizeof(*t));
    const char *env = getenv("FOLD8_CPU_TOPO");
    if (env && *env && cpu_topo_parse(env, t) == 0) return;
    memset(t, 0, sizeof(*t));

    int ids[POOL_MAX_THREADS];
    int caps[POOL_MAX_THREADS];
    unsigned long khz[POOL_MAX_THREADS];
    int ncpu = 0;

    long nconf = sysconf(_SC_NPROCESSORS_CONF);
    if (nconf < 1) nconf = sysconf(_SC_NPROCESSORS_ONLN);
    if (nconf < 1) nconf = 1;
    if (nconf > CPU_TOPO_MAX_ID) nconf = CPU_TOPO_MAX_ID;

#ifdef CPU_SETSIZE
    cpu_set_t mask;
    int have_mask = (sched_getaffinity(0, sizeof(mask), &mask) == 0);
#else
    int have_mask = 0;
#endif

    for (int c = 0; c < (int)nconf && ncpu < POOL_MAX_THREADS; c++) {
#ifdef CPU_SETSIZE
        if (have_mask && !CPU_ISSET(c, &mask)) continue;
#else
        (void)have_mask;
#endif
        char p[128];
        snprintf(p, sizeof(p), "/sys/devices/system/cpu/cpu%d/cpu_capacity", c);
        int cap = (int)cpu_topo_read_ul(p);
        snprintf(p, sizeof(p), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
        unsigned long f = cpu_topo_read_ul(p);
        if (!f) {
            snprintf(p, sizeof(p), "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_max_freq", c);
            f = cpu_topo_read_ul(p);
        }
        ids[ncpu] = c;
        caps[ncpu] = cap;
        khz[ncpu] = f;
        ncpu++;
    }
    if (ncpu == 0) {
        cpu_topo_add(t, CPU_TIER_P, 0, 1024, 0);
        t->n_clusters = 1;
        return;
    }

    /* Group into distinct hardware clusters by (capacity, max_khz). */
    typedef struct {
        int cap;
        unsigned long khz;
        int n;
        int cpus[POOL_MAX_THREADS];
    } cluster_t;
    cluster_t cl[POOL_MAX_THREADS];
    int ncl = 0;

    for (int i = 0; i < ncpu; i++) {
        int found = -1;
        for (int j = 0; j < ncl; j++) {
            int cap_match = (caps[i] > 0 && cl[j].cap > 0) ? (caps[i] == cl[j].cap)
                                                          : (caps[i] == 0 && cl[j].cap == 0);
            int khz_match = (khz[i] > 0 && cl[j].khz > 0) ? (khz[i] == cl[j].khz)
                                                          : (khz[i] == 0 && cl[j].khz == 0);
            if (cap_match && khz_match) { found = j; break; }
        }
        if (found < 0) {
            found = ncl++;
            memset(&cl[found], 0, sizeof(cl[found]));
            cl[found].cap = caps[i];
            cl[found].khz = khz[i];
        }
        cl[found].cpus[cl[found].n++] = ids[i];
    }

    /* Sort clusters ascending by performance score (cap first, then max_khz). */
    for (int i = 1; i < ncl; i++) {
        cluster_t tmp = cl[i];
        int j = i - 1;
        while (j >= 0 && (cl[j].cap > tmp.cap || (cl[j].cap == tmp.cap && cl[j].khz > tmp.khz))) {
            cl[j + 1] = cl[j];
            j--;
        }
        cl[j + 1] = tmp;
    }

    if (ncl == 1) {
        for (int i = 0; i < cl[0].n; i++)
            cpu_topo_add(t, CPU_TIER_P, cl[0].cpus[i], cl[0].cap, cl[0].khz);
        t->n_clusters = 1;
    } else {
        /* Highest cluster -> Prime (prt); all lower clusters -> Performance (pt), fastest-first. */
        for (int c = ncl - 2; c >= 0; c--)
            for (int i = 0; i < cl[c].n; i++)
                cpu_topo_add(t, CPU_TIER_P, cl[c].cpus[i], cl[c].cap, cl[c].khz);
        for (int i = 0; i < cl[ncl - 1].n; i++)
            cpu_topo_add(t, CPU_TIER_PR, cl[ncl - 1].cpus[i], cl[ncl - 1].cap, cl[ncl - 1].khz);
        t->n_clusters = 2;
    }
}

/* Resolve requested fractional counts req_in[P,Pr] against hardware topology.
 * On a homogeneous (1-cluster) CPU where one tier has 0 cores, spills smoothly
 * into the available tier up to hardware capacity.
 * Returns 1 if any tier spilled/clamped, 0 otherwise. */
static inline int cpu_topo_resolve(const cpu_topo *t, const double req_in[CPU_TIER_COUNT],
                                   double out[CPU_TIER_COUNT]) {
    int adjusted = 0;
    double spill[CPU_TIER_COUNT] = { 0.0, 0.0 };
    for (int k = 0; k < CPU_TIER_COUNT; k++) {
        double v = req_in[k] > 0.0 ? req_in[k] : 0.0;
        if (v > 0.0 && t->n[k] == 0) {
            spill[k] = v;
            out[k] = 0.0;
            adjusted = 1;
        } else if (v > (double)t->n[k]) {
            out[k] = (double)t->n[k];
            adjusted = 1;
        } else {
            out[k] = v;
        }
    }
    for (int k = 0; k < CPU_TIER_COUNT; k++) {
        double rem = spill[k];
        if (rem <= 0.0) continue;
        int dst = 1 - k;
        double room = (double)t->n[dst] - out[dst];
        if (room > 1e-9) {
            double take = rem < room ? rem : room;
            out[dst] += take;
        }
    }
    return adjusted;
}

/* Distribute a scalar budget `total_cpus` across tiers (Prime -> Performance). */
static inline void cpu_topo_distribute(const cpu_topo *t, double total_cpus,
                                       double out[CPU_TIER_COUNT]) {
    out[CPU_TIER_P] = out[CPU_TIER_PR] = 0.0;
    double rem = total_cpus > 0.0 ? total_cpus : 0.0;
    for (int k = CPU_TIER_PR; k >= CPU_TIER_P && rem > 1e-9; k--) {
        if (t->n[k] <= 0) continue;
        double take = rem < (double)t->n[k] ? rem : (double)t->n[k];
        out[k] = take;
        rem -= take;
    }
}

/* Build physical CPU assignment array out_cpus[0..total_nt-1] for pool_set_affinity():
 *   - out_cpus[total_nt - 1] is the CALLER (main) thread -> always receives the
 *     fastest core (Pr -> P) so serial work between barriers runs at peak speed.
 *   - out_cpus[0 .. total_nt - 2] are workers, ordered fastest-first (Pr -> P).
 * Returns total_nt written (0..POOL_MAX_THREADS). */
static inline int cpu_topo_build_map(const cpu_topo *t, const int tier_nt[CPU_TIER_COUNT],
                                     int out_cpus[POOL_MAX_THREADS]) {
    int flat[POOL_MAX_THREADS];
    int nf = 0;
    for (int k = CPU_TIER_PR; k >= CPU_TIER_P; k--) {
        int want = tier_nt[k];
        if (want < 0) want = 0;
        if (want > t->n[k]) want = t->n[k];
        for (int i = 0; i < want && nf < POOL_MAX_THREADS; i++)
            flat[nf++] = t->cpus[k][i];
    }
    if (nf <= 0) return 0;
    /* Fastest core (flat[0]) goes to the caller thread (slot nf - 1). */
    for (int i = 0; i < nf - 1; i++) out_cpus[i] = flat[i + 1];
    out_cpus[nf - 1] = flat[0];
    return nf;
}

static inline void cpu_topo_format(const cpu_topo *t, char *buf, size_t cap) {
    if (!buf || cap == 0) return;
    size_t off = 0;
    for (int k = 0; k < CPU_TIER_COUNT; k++) {
        if (k > 0 && off < cap) off += (size_t)snprintf(buf + off, cap - off, " + ");
        if (off < cap) off += (size_t)snprintf(buf + off, cap - off, "%d%s", t->n[k], cpu_tier_name(k));
        if (t->n[k] > 0 && off < cap) {
            off += (size_t)snprintf(buf + off, cap - off, " [");
            for (int i = 0; i < t->n[k] && off < cap; i++)
                off += (size_t)snprintf(buf + off, cap - off, "%s%d", i ? "," : "", t->cpus[k][i]);
            if (t->max_khz[k] > 0 && off < cap)
                off += (size_t)snprintf(buf + off, cap - off, " @ %.2fGHz", (double)t->max_khz[k] * 1e-6);
            if (off < cap) off += (size_t)snprintf(buf + off, cap - off, "]");
        }
    }
}
