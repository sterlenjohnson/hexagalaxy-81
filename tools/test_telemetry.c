#define _POSIX_C_SOURCE 200809L
#include "telemetry.h"

#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>

#define NTHREADS 8
#define ITERS 200000ull
#define BENCH_ITERS 10000000ull
#define BENCH_ROUNDS 3

static int g_failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static _Atomic int g_stop;
static volatile uint64_t g_sink;

static void *counter_worker(void *arg) {
    (void)arg;
    for (uint64_t i = 0; i < ITERS; i++) {
        telemetry_inc(TELEM_EXPERT_HITS);
        telemetry_add(TELEM_EXPERT_MISSES, 2);
        telemetry_add(TELEM_SSD_BYTES, 1234);
        telemetry_inc(TELEM_GPU_DISPATCHES);
        telemetry_inc(TELEM_NPU_DISPATCHES);
        telemetry_inc(TELEM_CPU_FALLBACKS);
        telemetry_add(TELEM_STALLS, 3);
        telemetry_timer_add(TELEM_TIMER_GPU_NS, 100);
    }
    return NULL;
}

static telemetry_snapshot expected_snapshot(void) {
    telemetry_snapshot e;
    memset(&e, 0, sizeof e);
    uint64_t total = (uint64_t)NTHREADS * ITERS;
    e.counters[TELEM_EXPERT_HITS] = total;
    e.counters[TELEM_EXPERT_MISSES] = total * 2;
    e.counters[TELEM_SSD_BYTES] = total * 1234;
    e.counters[TELEM_GPU_DISPATCHES] = total;
    e.counters[TELEM_NPU_DISPATCHES] = total;
    e.counters[TELEM_CPU_FALLBACKS] = total;
    e.counters[TELEM_STALLS] = total * 3;
    e.timers[TELEM_TIMER_GPU_NS] = total * 100;
    return e;
}

typedef struct {
    const telemetry_snapshot *limit;
    uint64_t snaps;
    uint64_t regressions;
    uint64_t over_limit;
} reader_result;

static void *snapshot_reader(void *arg) {
    reader_result *r = (reader_result *)arg;
    telemetry_snapshot prev;
    telemetry_snapshot_get(&prev);
    while (!atomic_load_explicit(&g_stop, memory_order_relaxed)) {
        telemetry_snapshot cur;
        telemetry_snapshot_get(&cur);
        for (int i = 0; i < TELEM_COUNTER_COUNT; i++) {
            if (cur.counters[i] < prev.counters[i]) r->regressions++;
            if (cur.counters[i] > r->limit->counters[i]) r->over_limit++;
        }
        for (int i = 0; i < TELEM_TIMER_COUNT; i++) {
            if (cur.timers[i] < prev.timers[i]) r->regressions++;
            if (cur.timers[i] > r->limit->timers[i]) r->over_limit++;
        }
        prev = cur;
        r->snaps++;
    }
    return NULL;
}

static double bench_plain(uint64_t iters) {
    _Atomic uint64_t v = 0;
    uint64_t t0 = telemetry_now_ns();
    for (uint64_t i = 0; i < iters; i++)
        atomic_fetch_add_explicit(&v, 1, memory_order_relaxed);
    uint64_t t1 = telemetry_now_ns();
    g_sink = atomic_load_explicit(&v, memory_order_relaxed);
    return (double)(t1 - t0) / (double)iters;
}

static double bench_telemetry(uint64_t iters) {
    uint64_t t0 = telemetry_now_ns();
    for (uint64_t i = 0; i < iters; i++)
        telemetry_add(TELEM_EXPERT_HITS, 1);
    uint64_t t1 = telemetry_now_ns();
    g_sink = telemetry_get(TELEM_EXPERT_HITS);
    return (double)(t1 - t0) / (double)iters;
}

static int snapshots_equal(const telemetry_snapshot *a, const telemetry_snapshot *b) {
    for (int i = 0; i < TELEM_COUNTER_COUNT; i++)
        if (a->counters[i] != b->counters[i]) return 0;
    for (int i = 0; i < TELEM_TIMER_COUNT; i++)
        if (a->timers[i] != b->timers[i]) return 0;
    return 1;
}

int main(void) {
    telemetry_reset();

    telemetry_snapshot expected = expected_snapshot();
    reader_result rr;
    memset(&rr, 0, sizeof rr);
    rr.limit = &expected;
    atomic_init(&g_stop, 0);

    pthread_t th[NTHREADS];
    pthread_t rd;
    int rd_ok = pthread_create(&rd, NULL, snapshot_reader, &rr) == 0;
    CHECK(rd_ok);

    int created = 0;
    for (int i = 0; i < NTHREADS; i++) {
        if (pthread_create(&th[i], NULL, counter_worker, NULL) != 0) {
            CHECK(0);
            break;
        }
        created++;
    }
    for (int i = 0; i < created; i++) pthread_join(th[i], NULL);

    atomic_store_explicit(&g_stop, 1, memory_order_relaxed);
    if (rd_ok) pthread_join(rd, NULL);

    CHECK(rr.snaps > 0);
    CHECK(rr.regressions == 0);
    CHECK(rr.over_limit == 0);

    telemetry_snapshot got;
    telemetry_snapshot_get(&got);
    CHECK(snapshots_equal(&got, &expected));
    for (int i = 0; i < TELEM_COUNTER_COUNT; i++)
        CHECK(telemetry_get((telemetry_counter)i) == expected.counters[i]);
    for (int i = 0; i < TELEM_TIMER_COUNT; i++)
        CHECK(telemetry_timer_get((telemetry_timer)i) == expected.timers[i]);

    CHECK(strcmp(telemetry_counter_name(TELEM_EXPERT_HITS), "expert_hits") == 0);
    CHECK(strcmp(telemetry_timer_name(TELEM_TIMER_GPU_NS), "gpu_ns") == 0);

    char dump[4096];
    int dump_len = telemetry_dump(dump, sizeof dump);
    CHECK(dump_len > 0);
    CHECK((size_t)dump_len < sizeof dump);
    CHECK(strstr(dump, "expert_hits") != NULL);
    CHECK(strstr(dump, "gpu_ns") != NULL);
    char num[32];
    snprintf(num, sizeof num, "%" PRIu64, expected.counters[TELEM_SSD_BYTES]);
    CHECK(strstr(dump, num) != NULL);

    char tiny[16];
    CHECK(telemetry_snapshot_format(&got, tiny, sizeof tiny) == dump_len);

    telemetry_reset();
    uint64_t t0 = telemetry_timer_begin();
    volatile uint64_t spin = 0;
    for (uint64_t i = 0; i < 100000; i++) spin += i;
    telemetry_timer_end(TELEM_TIMER_NPU_NS, t0);
    uint64_t elapsed = telemetry_timer_get(TELEM_TIMER_NPU_NS);
    CHECK(elapsed > 0);
    telemetry_timer_add(TELEM_TIMER_NPU_NS, 123);
    CHECK(telemetry_timer_get(TELEM_TIMER_NPU_NS) == elapsed + 123);
    CHECK(telemetry_now_ns() >= t0);

    telemetry_add((telemetry_counter)TELEM_COUNTER_COUNT, 5);
    CHECK(telemetry_get((telemetry_counter)TELEM_COUNTER_COUNT) == 0);
    telemetry_timer_add((telemetry_timer)TELEM_TIMER_COUNT, 5);
    CHECK(telemetry_timer_get((telemetry_timer)TELEM_TIMER_COUNT) == 0);

    double plain_ns = 1e30, telem_ns = 1e30;
    for (int r = 0; r < BENCH_ROUNDS; r++) {
        double p = bench_plain(BENCH_ITERS);
        double t = bench_telemetry(BENCH_ITERS);
        if (p < plain_ns) plain_ns = p;
        if (t < telem_ns) telem_ns = t;
    }
    double ratio = telem_ns / plain_ns;
    printf("overhead: plain atomic %.2f ns/op, telemetry %.2f ns/op, ratio %.2fx\n",
           plain_ns, telem_ns, ratio);
    CHECK(ratio < 3.0);

    if (g_failures) {
        printf("FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    printf("PASS: %d threads x %llu iters, %llu consistent snapshots, exact totals, "
           "dump %d bytes, overhead %.2fx\n",
           NTHREADS, (unsigned long long)ITERS, (unsigned long long)rr.snaps,
           dump_len, ratio);
    return 0;
}
