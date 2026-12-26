#define _POSIX_C_SOURCE 200809L
#include "telemetry.h"

#include <inttypes.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <time.h>

/* Fixed storage.  All updates are single relaxed atomic RMWs. */
static _Atomic uint64_t g_counters[TELEM_COUNTER_COUNT];
static _Atomic uint64_t g_timers[TELEM_TIMER_COUNT];

static const char *const k_counter_names[TELEM_COUNTER_COUNT] = {
    [TELEM_EXPERT_HITS] = "expert_hits",
    [TELEM_EXPERT_MISSES] = "expert_misses",
    [TELEM_SSD_BYTES] = "ssd_bytes",
    [TELEM_GPU_DISPATCHES] = "gpu_dispatches",
    [TELEM_NPU_DISPATCHES] = "npu_dispatches",
    [TELEM_CPU_FALLBACKS] = "cpu_fallbacks",
    [TELEM_STALLS] = "stalls",
    [TELEM_EXPERT_EVICTIONS] = "expert_evictions",
    [TELEM_EXPERT_RESIDENT] = "expert_resident_served",
};

static const char *const k_timer_names[TELEM_TIMER_COUNT] = {
    [TELEM_TIMER_GPU_NS] = "gpu_ns",
    [TELEM_TIMER_NPU_NS] = "npu_ns",
    [TELEM_TIMER_SSD_NS] = "ssd_ns",
    [TELEM_TIMER_STALL_NS] = "stall_ns",
    [TELEM_TIMER_LOOKUP_NS] = "lookup_ns",
    [TELEM_TIMER_INSERT_NS] = "insert_ns",
};

static inline int counter_valid(telemetry_counter c) {
    return (unsigned)c < (unsigned)TELEM_COUNTER_COUNT;
}

static inline int timer_valid(telemetry_timer t) {
    return (unsigned)t < (unsigned)TELEM_TIMER_COUNT;
}

void telemetry_reset(void) {
    for (int i = 0; i < TELEM_COUNTER_COUNT; i++)
        atomic_store_explicit(&g_counters[i], 0, memory_order_relaxed);
    for (int i = 0; i < TELEM_TIMER_COUNT; i++)
        atomic_store_explicit(&g_timers[i], 0, memory_order_relaxed);
}

void telemetry_inc(telemetry_counter c) {
    if (!counter_valid(c)) return;
    atomic_fetch_add_explicit(&g_counters[c], 1, memory_order_relaxed);
}

void telemetry_add(telemetry_counter c, uint64_t v) {
    if (!counter_valid(c)) return;
    atomic_fetch_add_explicit(&g_counters[c], v, memory_order_relaxed);
}

uint64_t telemetry_get(telemetry_counter c) {
    if (!counter_valid(c)) return 0;
    return atomic_load_explicit(&g_counters[c], memory_order_relaxed);
}

const char *telemetry_counter_name(telemetry_counter c) {
    return counter_valid(c) ? k_counter_names[c] : "unknown";
}

uint64_t telemetry_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

uint64_t telemetry_timer_begin(void) {
    return telemetry_now_ns();
}

void telemetry_timer_add(telemetry_timer t, uint64_t ns) {
    if (!timer_valid(t)) return;
    atomic_fetch_add_explicit(&g_timers[t], ns, memory_order_relaxed);
}

void telemetry_timer_end(telemetry_timer t, uint64_t start_ns) {
    uint64_t end_ns = telemetry_now_ns();
    if (end_ns >= start_ns) telemetry_timer_add(t, end_ns - start_ns);
}

uint64_t telemetry_timer_get(telemetry_timer t) {
    if (!timer_valid(t)) return 0;
    return atomic_load_explicit(&g_timers[t], memory_order_relaxed);
}

const char *telemetry_timer_name(telemetry_timer t) {
    return timer_valid(t) ? k_timer_names[t] : "unknown";
}

void telemetry_snapshot_get(telemetry_snapshot *out) {
    if (!out) return;
    for (int i = 0; i < TELEM_COUNTER_COUNT; i++)
        out->counters[i] = atomic_load_explicit(&g_counters[i], memory_order_acquire);
    for (int i = 0; i < TELEM_TIMER_COUNT; i++)
        out->timers[i] = atomic_load_explicit(&g_timers[i], memory_order_acquire);
}

/* Append like snprintf while tracking the full (untruncated) length. */
static int appendf(char *buf, size_t cap, size_t *pos, int *total, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    char *dst = (buf && *pos < cap) ? buf + *pos : NULL;
    size_t room = *pos < cap ? cap - *pos : 0;
    int n = vsnprintf(dst, room, fmt, ap);
    va_end(ap);
    if (n < 0) return -1;
    *total += n;
    if (*pos < cap) {
        size_t rem = cap - *pos;
        size_t written = (size_t)n < rem ? (size_t)n : rem;
        *pos += written;
    }
    return 0;
}

int telemetry_snapshot_format(const telemetry_snapshot *s, char *buf, size_t cap) {
    if (!s) return -1;
    int total = 0;
    size_t pos = 0;
    if (appendf(buf, cap, &pos, &total, "telemetry:\n") < 0) return -1;
    if (appendf(buf, cap, &pos, &total, "  counters:\n") < 0) return -1;
    for (int i = 0; i < TELEM_COUNTER_COUNT; i++) {
        if (appendf(buf, cap, &pos, &total, "    %-20s %" PRIu64 "\n",
                    k_counter_names[i], s->counters[i]) < 0)
            return -1;
    }
    if (appendf(buf, cap, &pos, &total, "  timers (ns):\n") < 0) return -1;
    for (int i = 0; i < TELEM_TIMER_COUNT; i++) {
        if (appendf(buf, cap, &pos, &total, "    %-20s %" PRIu64 "\n",
                    k_timer_names[i], s->timers[i]) < 0)
            return -1;
    }
    return total;
}

int telemetry_dump(char *buf, size_t cap) {
    telemetry_snapshot s;
    telemetry_snapshot_get(&s);
    return telemetry_snapshot_format(&s, buf, cap);
}
