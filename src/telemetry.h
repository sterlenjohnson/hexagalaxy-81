#pragma once
/* Low-overhead, thread-safe engine telemetry.
 *
 * Fixed storage only: counters and timers are arrays of atomics in
 * telemetry.c.  The hot path never allocates and never takes a lock.
 * Reset is only safe when no other thread is updating telemetry.
 */
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    TELEM_EXPERT_HITS = 0,
    TELEM_EXPERT_MISSES,
    TELEM_SSD_BYTES,
    TELEM_GPU_DISPATCHES,
    TELEM_NPU_DISPATCHES,
    TELEM_CPU_FALLBACKS,
    TELEM_STALLS,
    TELEM_EXPERT_EVICTIONS,
    TELEM_EXPERT_RESIDENT,   /* cache misses served straight from the
                               already-RAM-resident mapping (no staging) */
    TELEM_COUNTER_COUNT
} telemetry_counter;

typedef enum {
    TELEM_TIMER_GPU_NS = 0,
    TELEM_TIMER_NPU_NS,
    TELEM_TIMER_SSD_NS,
    TELEM_TIMER_STALL_NS,
    TELEM_TIMER_LOOKUP_NS,  /* step 1: expert cache hash lookup wall */
    TELEM_TIMER_INSERT_NS,  /* step 1: cache insert (staging memcpy) wall */
    TELEM_TIMER_COUNT
} telemetry_timer;

typedef struct {
    uint64_t counters[TELEM_COUNTER_COUNT];
    uint64_t timers[TELEM_TIMER_COUNT];
} telemetry_snapshot;

/* Counters.  Out-of-range ids are ignored (add/inc) or return 0. */
void telemetry_reset(void);
void telemetry_inc(telemetry_counter c);
void telemetry_add(telemetry_counter c, uint64_t v);
uint64_t telemetry_get(telemetry_counter c);
const char *telemetry_counter_name(telemetry_counter c);

/* Monotonic clock and accumulated-nanosecond timers. */
uint64_t telemetry_now_ns(void);
uint64_t telemetry_timer_begin(void);
void telemetry_timer_end(telemetry_timer t, uint64_t start_ns);
void telemetry_timer_add(telemetry_timer t, uint64_t ns);
uint64_t telemetry_timer_get(telemetry_timer t);
const char *telemetry_timer_name(telemetry_timer t);

/* Snapshot and formatting.  format returns the length that would have been
 * written (snprintf semantics), or -1 on error. */
void telemetry_snapshot_get(telemetry_snapshot *out);
int telemetry_snapshot_format(const telemetry_snapshot *s, char *buf, size_t cap);
int telemetry_dump(char *buf, size_t cap);

#ifdef __cplusplus
}
#endif
