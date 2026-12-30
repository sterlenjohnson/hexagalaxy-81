#define _GNU_SOURCE
#include "../src/expert_cache.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NLAYER 4
#define NEXP 64
#define NKEYS (NLAYER * NEXP)
#define BUDGET (32u * 1024u)
#define MAX_SLICE 4096u

static int failures;

#define CHECK(cond, ...)                            \
    do {                                            \
        if (!(cond)) {                              \
            failures++;                             \
            printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            printf(__VA_ARGS__);                    \
            printf("\n");                           \
        }                                           \
    } while (0)

static uint64_t rng_state = 0x123456789abcdef0ULL;

static uint32_t rnd(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return (uint32_t)(x >> 32);
}

static double rnd01(void) { return (double)(rnd() >> 8) / 16777216.0; }

static expert_key key_of(int idx) {
    expert_key k;
    k.layer = idx / NEXP;
    k.expert = idx % NEXP;
    return k;
}

/* Different experts get different slice sizes (512 .. 2560 bytes total). */
static size_t expert_bytes(const expert_key *k) {
    uint32_t h = (uint32_t)k->layer * 131u + (uint32_t)k->expert * 17u;
    return 512u + (size_t)(h % 9u) * 256u;
}

static void split_sizes(size_t total, size_t *g, size_t *u, size_t *d) {
    *g = total / 4;
    *u = total / 2;
    *d = total - *g - *u;
}

static void fill_payload(unsigned char *buf, size_t n, int layer, int expert,
                         int which) {
    for (size_t i = 0; i < n; i++)
        buf[i] = (unsigned char)((layer * 31 + expert * 7 + which * 53 +
                                 (int)i) & 0xff);
}

static int load_expert(expert_cache *c, expert_key k) {
    size_t total = expert_bytes(&k);
    size_t g, u, d;
    split_sizes(total, &g, &u, &d);
    unsigned char gate[MAX_SLICE], up[MAX_SLICE], down[MAX_SLICE];
    fill_payload(gate, g, k.layer, k.expert, 0);
    fill_payload(up, u, k.layer, k.expert, 1);
    fill_payload(down, d, k.layer, k.expert, 2);
    return expert_cache_insert(c, k.layer, k.expert, gate, g, up, u, down, d);
}

static int verify_expert(const expert_weights *w, expert_key k) {
    if (!w) return 0;
    size_t total = expert_bytes(&k);
    size_t g, u, d;
    split_sizes(total, &g, &u, &d);
    if (w->gate_bytes != g || w->up_bytes != u || w->down_bytes != d) return 0;
    unsigned char exp[MAX_SLICE];
    fill_payload(exp, g, k.layer, k.expert, 0);
    if (g && (!w->gate || memcmp(w->gate, exp, g) != 0)) return 0;
    fill_payload(exp, u, k.layer, k.expert, 1);
    if (u && (!w->up || memcmp(w->up, exp, u) != 0)) return 0;
    fill_payload(exp, d, k.layer, k.expert, 2);
    if (d && (!w->down || memcmp(w->down, exp, d) != 0)) return 0;
    return 1;
}

/* Zipf(alpha=1) CDF over the flat key space. */
static double zipf_cdf[NKEYS];

static void init_zipf(void) {
    double sum = 0.0;
    for (int i = 0; i < NKEYS; i++) {
        sum += 1.0 / (double)(i + 1);
        zipf_cdf[i] = sum;
    }
    for (int i = 0; i < NKEYS; i++) zipf_cdf[i] /= sum;
}

static int zipf_pick(void) {
    double u = rnd01();
    int lo = 0, hi = NKEYS - 1;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (zipf_cdf[mid] < u) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

static void test_basic(void) {
    expert_cache *c = expert_cache_create(1024);
    CHECK(c != NULL, "create");
    if (!c) return;

    unsigned char gate[8], up[16], down[8];
    unsigned char gate_ref[8], up_ref[16], down_ref[8];
    for (int i = 0; i < 8; i++) gate[i] = gate_ref[i] = (unsigned char)(0x10 + i);
    for (int i = 0; i < 16; i++) up[i] = up_ref[i] = (unsigned char)(0x20 + i);
    for (int i = 0; i < 8; i++) down[i] = down_ref[i] = (unsigned char)(0x30 + i);

    CHECK(expert_cache_insert(c, 1, 2, gate, 8, up, 16, down, 8) == 0, "insert");

    expert_cache_stats s;
    expert_cache_stats_get(c, &s);
    CHECK(s.entries == 1 && s.bytes == 32 && s.budget == 1024,
          "stats after insert (entries=%zu bytes=%" PRIu64 ")", s.entries,
          s.bytes);
    CHECK(s.insertions == 1 && s.evictions == 0 && s.peak_bytes == 32,
          "insert stats");

    /* The cache owns a copy: mutating the source must not change it. */
    gate[0] ^= 0xff;
    up[0] ^= 0xff;
    down[0] ^= 0xff;
    const expert_weights *w = expert_cache_lookup(c, 1, 2);
    CHECK(w != NULL, "lookup hit");
    if (w) {
        CHECK(w->gate_bytes == 8 && w->up_bytes == 16 && w->down_bytes == 8,
              "slice sizes");
        CHECK(memcmp(w->gate, gate_ref, 8) == 0, "gate copied");
        CHECK(memcmp(w->up, up_ref, 16) == 0, "up copied");
        CHECK(memcmp(w->down, down_ref, 8) == 0, "down copied");
    }
    expert_cache_stats_get(c, &s);
    CHECK(s.hits == 1 && s.misses == 0, "lookup stats");

    CHECK(expert_cache_contains(c, 1, 2) == 1, "contains");
    CHECK(expert_cache_contains(c, 1, 3) == 0, "not contains");

    unsigned char gate2[64];
    memset(gate2, 0x5a, sizeof(gate2));
    CHECK(expert_cache_insert(c, 1, 2, gate2, 64, NULL, 0, NULL, 0) == 0,
          "replace");
    expert_cache_stats_get(c, &s);
    CHECK(s.entries == 1 && s.bytes == 64 && s.replacements == 1,
          "replace stats");
    w = expert_cache_lookup(c, 1, 2);
    CHECK(w && w->gate_bytes == 64 && w->up_bytes == 0 && w->down_bytes == 0,
          "replace sizes");

    unsigned char big[1025];
    memset(big, 0, sizeof(big));
    CHECK(expert_cache_insert(c, 3, 3, big, sizeof(big), NULL, 0, NULL, 0) == -1,
          "oversized reject");
    expert_cache_stats_get(c, &s);
    CHECK(s.rejects == 1 && s.bytes == 64 && s.entries == 1,
          "oversized stats");

    CHECK(expert_cache_insert(c, 3, 4, NULL, 4, NULL, 0, NULL, 0) == -1,
          "null slice reject");
    expert_cache_stats_get(c, &s);
    CHECK(s.rejects == 2, "null reject stats");

    CHECK(expert_cache_lookup(c, 9, 9) == NULL, "lookup miss");
    expert_cache_touch(c, 1, 2);
    expert_cache_touch(c, 9, 9);
    expert_cache_stats_get(c, &s);
    CHECK(s.hits == 3 && s.misses == 2,
          "touch stats hits=%" PRIu64 " misses=%" PRIu64, s.hits, s.misses);

    expert_key routed[4] = {{9, 9}, {1, 2}, {8, 8}, {9, 9}};
    expert_key out[2];
    size_t n = expert_cache_prefetch(c, routed, 4, out, 2);
    CHECK(n == 2, "prefetch count %zu", n);
    CHECK(n == 2 && !(out[0].layer == 1 && out[0].expert == 2) &&
              !(out[1].layer == 1 && out[1].expert == 2),
          "prefetch excludes resident");
    CHECK(n == 2 &&
              !(out[0].layer == out[1].layer && out[0].expert == out[1].expert),
          "prefetch dedup");
    CHECK(expert_cache_prefetch(c, routed, 4, out, 0) == 0, "prefetch cap 0");
    CHECK(expert_cache_prefetch(NULL, routed, 4, out, 2) == 0, "prefetch null");

    expert_cache_free(c);
    expert_cache_free(NULL);
}

static void test_budget_edges(void) {
    unsigned char one = 1;
    unsigned char hundred[100];
    memset(hundred, 0x77, sizeof(hundred));

    expert_cache *c = expert_cache_create(100);
    CHECK(c != NULL, "create exact");
    CHECK(expert_cache_insert(c, 0, 0, hundred, 100, NULL, 0, NULL, 0) == 0,
          "insert exactly budget");
    expert_cache_stats s;
    expert_cache_stats_get(c, &s);
    CHECK(s.bytes == 100 && s.entries == 1, "exact bytes");
    CHECK(expert_cache_insert(c, 0, 1, &one, 1, NULL, 0, NULL, 0) == 0,
          "insert 1");
    expert_cache_stats_get(c, &s);
    CHECK(s.bytes == 1 && s.entries == 1 && s.evictions == 1,
          "evicted for 1 byte");
    expert_cache_free(c);

    expert_cache *z = expert_cache_create(0);
    CHECK(z != NULL, "create zero");
    CHECK(expert_cache_insert(z, 0, 0, &one, 1, NULL, 0, NULL, 0) == -1,
          "zero budget reject");
    expert_cache_stats_get(z, &s);
    CHECK(s.bytes == 0 && s.rejects == 1 && s.entries == 0, "zero budget stats");
    expert_cache_free(z);

    expert_cache_stats empty;
    expert_cache_stats_get(NULL, &empty);
    CHECK(empty.budget == 0 && empty.entries == 0, "stats null");
    CHECK(expert_cache_lookup(NULL, 0, 0) == NULL, "lookup null");
    CHECK(expert_cache_contains(NULL, 0, 0) == 0, "contains null");
    expert_cache_touch(NULL, 0, 0);
}

static void test_policy(void) {
    expert_cache *c = expert_cache_create(4096);
    CHECK(c != NULL, "policy create");
    if (!c) return;
    unsigned char buf[2048];
    memset(buf, 0x11, sizeof(buf));

    CHECK(expert_cache_insert(c, 0, 0, buf, 1024, NULL, 0, NULL, 0) == 0, "A");
    for (int i = 0; i < 50; i++) (void)expert_cache_lookup(c, 0, 0);
    CHECK(expert_cache_insert(c, 0, 1, buf, 1024, NULL, 0, NULL, 0) == 0, "B");
    (void)expert_cache_lookup(c, 0, 1);
    CHECK(expert_cache_insert(c, 0, 2, buf, 1024, NULL, 0, NULL, 0) == 0, "C");

    CHECK(expert_cache_insert(c, 0, 3, buf, 2048, NULL, 0, NULL, 0) == 0, "D");
    expert_cache_stats s;
    expert_cache_stats_get(c, &s);
    CHECK(s.bytes == 4096 && s.entries == 3 && s.evictions == 1,
          "policy stats bytes=%" PRIu64 " entries=%zu evict=%" PRIu64, s.bytes,
          s.entries, s.evictions);
    CHECK(expert_cache_contains(c, 0, 0), "hot A survives");
    CHECK(expert_cache_contains(c, 0, 1), "warm B survives");
    CHECK(!expert_cache_contains(c, 0, 2), "cold C evicted");
    CHECK(expert_cache_contains(c, 0, 3), "D resident");

    CHECK(expert_cache_insert(c, 0, 4, buf, 2048, NULL, 0, NULL, 0) == 0, "E");
    CHECK(expert_cache_contains(c, 0, 0), "hot A survives E");
    CHECK(expert_cache_contains(c, 0, 1), "warm B survives E");
    CHECK(!expert_cache_contains(c, 0, 3), "fresh D evicted before hot");
    expert_cache_stats_get(c, &s);
    CHECK(s.bytes == 4096, "policy bytes after E");
    expert_cache_free(c);
}

static void check_consistency(expert_cache *c, const char *where,
                              uint64_t probes, uint64_t new_inserts,
                              uint64_t replacements, uint64_t rejects) {
    expert_cache_stats s;
    expert_cache_stats_get(c, &s);
    CHECK(s.bytes <= s.budget, "%s: bytes %" PRIu64 " over budget %" PRIu64,
          where, s.bytes, s.budget);
    CHECK(s.peak_bytes <= s.budget, "%s: peak %" PRIu64 " over budget", where,
          s.peak_bytes);
    CHECK(s.peak_bytes >= s.bytes, "%s: peak below current", where);
    CHECK(s.hits + s.misses == probes,
          "%s: probes %" PRIu64 " != hits+misses %" PRIu64, where, probes,
          s.hits + s.misses);
    CHECK(s.insertions == new_inserts, "%s: insertions %" PRIu64 " != %" PRIu64,
          where, s.insertions, new_inserts);
    CHECK(s.replacements == replacements,
          "%s: replacements %" PRIu64 " != %" PRIu64, where, s.replacements,
          replacements);
    CHECK(s.rejects == rejects, "%s: rejects %" PRIu64 " != %" PRIu64, where,
          s.rejects, rejects);
    CHECK(s.evictions + s.entries == new_inserts,
          "%s: evictions+entries %" PRIu64 " != inserts %" PRIu64, where,
          s.evictions + (uint64_t)s.entries, new_inserts);

    size_t count = 0, bytes = 0;
    for (int i = 0; i < NKEYS; i++) {
        expert_key k = key_of(i);
        if (expert_cache_contains(c, k.layer, k.expert)) {
            count++;
            bytes += expert_bytes(&k);
        }
    }
    CHECK(s.entries == count, "%s: entries %zu != resident set %zu", where,
          s.entries, count);
    CHECK(s.bytes == (uint64_t)bytes,
          "%s: bytes %" PRIu64 " != resident sum %zu", where, s.bytes, bytes);
    CHECK(s.slots >= s.entries, "%s: slots < entries", where);
}

static void test_workload(void) {
    expert_cache *c = expert_cache_create(BUDGET);
    CHECK(c != NULL, "workload create");
    if (!c) return;

    uint64_t probes = 0, new_inserts = 0, replacements = 0, rejects = 0;

    /* Zipf-like warm-up: a few experts dominate. */
    for (int it = 0; it < 6000; it++) {
        expert_key k = key_of(zipf_pick());
        int was = expert_cache_contains(c, k.layer, k.expert);
        const expert_weights *w = expert_cache_lookup(c, k.layer, k.expert);
        probes++;
        if (w) {
            CHECK(verify_expert(w, k), "zipf payload mismatch L%d E%d",
                  k.layer, k.expert);
        } else {
            int r = load_expert(c, k);
            CHECK(r == 0, "zipf load failed L%d E%d", k.layer, k.expert);
            if (r == 0) {
                if (was) replacements++;
                else new_inserts++;
            } else {
                rejects++;
            }
        }
    }
    check_consistency(c, "after zipf", probes, new_inserts, replacements,
                      rejects);

    /* Burst: hammer one contiguous expert range. */
    expert_key burst[8];
    for (int i = 0; i < 8; i++) burst[i] = key_of(2 * NEXP + 20 + i);
    for (int rep = 0; rep < 400; rep++) {
        for (int i = 0; i < 8; i++) {
            expert_key k = burst[i];
            int was = expert_cache_contains(c, k.layer, k.expert);
            const expert_weights *w =
                expert_cache_lookup(c, k.layer, k.expert);
            probes++;
            if (w) {
                CHECK(verify_expert(w, k), "burst payload mismatch");
            } else {
                int r = load_expert(c, k);
                CHECK(r == 0, "burst load failed");
                if (r == 0) {
                    if (was) replacements++;
                    else new_inserts++;
                } else {
                    rejects++;
                }
            }
        }
    }
    check_consistency(c, "after burst", probes, new_inserts, replacements,
                      rejects);
    for (int i = 0; i < 8; i++)
        CHECK(expert_cache_contains(c, burst[i].layer, burst[i].expert),
              "burst-hot expert L%d E%d resident right after burst",
              burst[i].layer, burst[i].expert);

    /* Pressure: many one-off inserts must evict cold entries, not hot ones. */
    for (int it = 0; it < 400; it++) {
        expert_key k = key_of((int)(rnd() % NKEYS));
        int was = expert_cache_contains(c, k.layer, k.expert);
        int r = load_expert(c, k);
        if (r == 0) {
            if (was) replacements++;
            else new_inserts++;
        } else {
            rejects++;
        }
    }
    check_consistency(c, "after pressure", probes, new_inserts, replacements,
                      rejects);

    for (int i = 0; i < 8; i++)
        CHECK(expert_cache_contains(c, burst[i].layer, burst[i].expert),
              "burst-hot expert L%d E%d survived", burst[i].layer,
              burst[i].expert);

    expert_cache_stats before, after;
    expert_cache_stats_get(c, &before);
    expert_key routed[40];
    size_t nr = 0;
    for (int i = 0; i < 8; i++) routed[nr++] = burst[i];
    for (int i = 0; i < 28; i++) routed[nr++] = key_of((int)(rnd() % NKEYS));
    routed[nr++] = burst[0];
    routed[nr++] = burst[1];
    routed[nr++] = routed[8];
    routed[nr++] = routed[9];

    expert_key out[8];
    size_t n = expert_cache_prefetch(c, routed, nr, out, 8);
    expert_cache_stats_get(c, &after);
    CHECK(memcmp(&before, &after, sizeof(before)) == 0,
          "prefetch mutated stats");
    CHECK(n > 0 && n <= 8, "prefetch returned %zu", n);
    for (size_t i = 0; i < n; i++) {
        CHECK(!expert_cache_contains(c, out[i].layer, out[i].expert),
              "prefetch recommended resident L%d E%d", out[i].layer,
              out[i].expert);
        for (size_t j = 0; j < i; j++)
            CHECK(!(out[i].layer == out[j].layer &&
                    out[i].expert == out[j].expert),
                  "prefetch duplicate");
    }
    for (int i = 0; i < 8; i++) {
        int found = 0;
        for (size_t j = 0; j < n; j++)
            if (out[j].layer == burst[i].layer &&
                out[j].expert == burst[i].expert)
                found = 1;
        CHECK(!found, "prefetch included resident burst expert");
    }

    expert_cache_stats s;
    expert_cache_stats_get(c, &s);
    printf("workload stats: hits=%" PRIu64 " misses=%" PRIu64
           " evictions=%" PRIu64 " insertions=%" PRIu64
           " replacements=%" PRIu64 " rejects=%" PRIu64
           " bytes=%" PRIu64 "/%" PRIu64 " peak=%" PRIu64
           " entries=%zu slots=%zu\n",
           s.hits, s.misses, s.evictions, s.insertions, s.replacements,
           s.rejects, s.bytes, s.budget, s.peak_bytes, s.entries, s.slots);
    printf("prefetch: %zu recommendations for %zu routed keys\n", n, nr);
    CHECK(s.evictions > 0, "workload produced no evictions");
    expert_cache_free(c);
}

static void test_pin_api(void) {
    unsigned char gate[8] = { 1 }, up[8] = { 2 }, down[8] = { 3 };
    unsigned char other[16] = { 4 };
    expert_cache *c = expert_cache_create(32);
    CHECK(c != NULL, "pin api create");
    if (!c) return;
    CHECK(expert_cache_insert(c, 0, 0, gate, sizeof(gate), up, sizeof(up),
                              down, sizeof(down)) == 0, "pin api insert");

    const expert_weights *w = expert_cache_lookup_pin(c, 0, 0);
    CHECK(w != NULL, "lookup_pin hit");
    expert_cache_stats s;
    expert_cache_stats_get(c, &s);
    CHECK(s.hits == 1 && s.misses == 0, "lookup_pin hit stats");
    CHECK(expert_cache_insert(c, 0, 1, other, sizeof(other), NULL, 0,
                              NULL, 0) == -1, "lookup_pin protects entry");
    expert_cache_unpin(c, 0, 0);

    w = expert_cache_peek_pin(c, 0, 0);
    CHECK(w != NULL, "peek_pin hit");
    expert_cache_stats_get(c, &s);
    CHECK(s.hits == 1 && s.misses == 0, "peek_pin does not touch stats");
    CHECK(expert_cache_insert(c, 0, 1, other, sizeof(other), NULL, 0,
                              NULL, 0) == -1, "peek_pin protects entry");
    expert_cache_unpin(c, 0, 0);

    CHECK(expert_cache_insert(c, 0, 1, other, sizeof(other), NULL, 0,
                              NULL, 0) == 0, "unpin permits eviction");
    CHECK(expert_cache_lookup_pin(c, 0, 0) == NULL, "lookup_pin miss");
    CHECK(expert_cache_peek_pin(c, 0, 0) == NULL, "peek_pin miss");
    CHECK(expert_cache_lookup_pin(c, -1, 0) == NULL, "lookup_pin invalid");
    expert_cache_stats_get(c, &s);
    CHECK(s.hits == 1 && s.misses == 1 && s.rejects == 2 &&
          s.entries == 1 && s.bytes == 16 && s.evictions == 1,
          "pin api final stats hits=%" PRIu64 " misses=%" PRIu64
          " rejects=%" PRIu64, s.hits, s.misses, s.rejects);
    expert_cache_free(c);
}

static void test_stable_weights(void) {
    expert_cache *c = expert_cache_create(1024);
    CHECK(c != NULL, "stable weights create");
    if (!c) return;
    unsigned char value = 0x5a, replacement = 0xa5;
    CHECK(expert_cache_insert(c, 0, 0, &value, 1, NULL, 0, NULL, 0) == 0,
          "stable weights initial insert");
    const expert_weights *w = expert_cache_lookup_pin(c, 0, 0);
    CHECK(w != NULL, "stable weights pinned lookup");
    for (int e = 1; e < 24; e++) {
        unsigned char v = (unsigned char)e;
        CHECK(expert_cache_insert(c, 0, e, &v, 1, NULL, 0, NULL, 0) == 0,
              "stable weights growth insert %d", e);
    }
    CHECK(w && w->gate_bytes == 1 && w->gate &&
          *(const unsigned char *)w->gate == value,
          "returned weights survive table growth");
    CHECK(expert_cache_peek(c, 0, 0) == w,
          "lookup pointer remains stable across growth");
    CHECK(expert_cache_insert(c, 0, 0, &replacement, 1, NULL, 0, NULL, 0) == -1,
          "pinned entry rejects replacement");
    expert_cache_unpin(c, 0, 0);
    expert_cache_free(c);
}

static void test_reserve_overflow(void) {
    expert_cache *c = expert_cache_create(4096);
    CHECK(c != NULL, "reserve overflow create");
    if (!c) return;
    expert_slot out[2];
    uint64_t offs[2] = { 1, 0 };
    size_t lens[2] = { SIZE_MAX, 1 };
    CHECK(expert_cache_reserve(c, 0, 0, offs, lens, 2, out) == -1,
          "reserve rejects pad + len overflow");

    offs[0] = offs[1] = 0;
    lens[0] = SIZE_MAX - 4094;
    lens[1] = 1;
    CHECK(expert_cache_reserve(c, 0, 1, offs, lens, 2, out) == -1,
          "reserve rejects alignment round-up overflow");

    lens[0] = lens[1] = SIZE_MAX / 2;
    CHECK(expert_cache_reserve(c, 0, 2, offs, lens, 2, out) == -1,
          "reserve rejects total capacity overflow");
    expert_cache_stats s;
    expert_cache_stats_get(c, &s);
    CHECK(s.rejects == 3 && s.entries == 0 && s.bytes == 0,
          "overflow reservations leave cache unchanged");
    expert_cache_free(c);
}

static void test_shrink(void) {
    unsigned char buf[16384];
    memset(buf, 0x5a, sizeof(buf));
    expert_cache *c = expert_cache_create(4 * sizeof(buf));
    CHECK(c != NULL, "shrink create");
    if (!c) return;
    for (int e = 0; e < 4; e++)
        CHECK(expert_cache_insert(c, 0, e, buf, sizeof(buf), NULL, 0, NULL, 0) == 0, "shrink insert");
    /* Touch expert 3 so it stays hot; shrink to half budget. */
    CHECK(expert_cache_lookup(c, 0, 3) != NULL, "shrink touch hot");
    size_t freed = expert_cache_shrink(c, 2 * sizeof(buf));
    expert_cache_stats s;
    expert_cache_stats_get(c, &s);
    CHECK(s.budget == 2 * sizeof(buf) && s.bytes <= 2 * sizeof(buf) && s.entries == 2 &&
          s.peak_bytes <= s.budget,
          "shrink reduced budget/entries/peak: budget=%" PRIu64 " bytes=%" PRIu64
          " peak=%" PRIu64 " entries=%zu", s.budget, s.bytes, s.peak_bytes, s.entries);
    CHECK(freed >= 2 * sizeof(buf), "shrink released pages: freed=%zu", freed);
    CHECK(expert_cache_contains(c, 0, 3), "shrink kept hot entry");
    expert_cache_free(c);
}

static void test_shrink_pinned(void) {
    unsigned char buf[16384];
    memset(buf, 0x6b, sizeof(buf));
    expert_cache *c = expert_cache_create(2 * sizeof(buf));
    CHECK(c != NULL, "pinned shrink create");
    if (!c) return;
    CHECK(expert_cache_insert(c, 0, 0, buf, sizeof(buf), NULL, 0, NULL, 0) == 0,
          "pinned shrink insert pinned");
    CHECK(expert_cache_insert(c, 0, 1, buf, sizeof(buf), NULL, 0, NULL, 0) == 0,
          "pinned shrink insert cold");
    CHECK(expert_cache_lookup_pin(c, 0, 0) != NULL, "pinned shrink pin");

    /* The pinned entry exactly fits, so the cold entry can be evicted.  The
     * peak must be updated after that eviction, not before it. */
    (void)expert_cache_shrink(c, sizeof(buf));
    expert_cache_stats s;
    expert_cache_stats_get(c, &s);
    CHECK(s.budget == sizeof(buf) && s.bytes == sizeof(buf) &&
          s.peak_bytes == sizeof(buf) && s.entries == 1,
          "pinned shrink peak after eviction: budget=%" PRIu64 " bytes=%" PRIu64
          " peak=%" PRIu64 " entries=%zu", s.budget, s.bytes, s.peak_bytes, s.entries);

    /* A smaller budget cannot evict the pinned entry.  Refuse it without
     * changing the budget or making peak < bytes. */
    (void)expert_cache_shrink(c, sizeof(buf) / 2);
    expert_cache_stats_get(c, &s);
    CHECK(s.budget == sizeof(buf) && s.bytes == sizeof(buf) &&
          s.peak_bytes == s.bytes && s.entries == 1,
          "impossible pinned shrink was not rejected: budget=%" PRIu64
          " bytes=%" PRIu64 " peak=%" PRIu64, s.budget, s.bytes, s.peak_bytes);

    expert_cache_unpin(c, 0, 0);
    (void)expert_cache_shrink(c, sizeof(buf) / 2);
    expert_cache_stats_get(c, &s);
    CHECK(s.budget == sizeof(buf) / 2 && s.bytes <= s.budget &&
          s.peak_bytes <= s.budget && s.peak_bytes >= s.bytes,
          "shrink after unpin has invalid accounting: budget=%" PRIu64
          " bytes=%" PRIu64 " peak=%" PRIu64, s.budget, s.bytes, s.peak_bytes);
    expert_cache_free(c);
}

static void *unused_arena_provider(size_t bytes, int idx) {
    (void)bytes; (void)idx;
    return NULL;
}

static void test_arena_zero_units(void) {
    setenv("FOLD8_EC_ARENA", "1", 1);
    setenv("FOLD8_EC_ARENA_SLACK_MB", "0", 1);
    expert_cache_set_arena_provider(unused_arena_provider, 64 * 16384);
    unsigned char value = 1;
    expert_cache *c = expert_cache_create(1);
    CHECK(c != NULL, "zero-unit arena create");
    if (c) {
        CHECK(expert_cache_insert(c, 0, 0, &value, 1, NULL, 0, NULL, 0) == 0,
              "zero-unit arena falls back to heap");
        expert_cache_free(c);
    }
    setenv("FOLD8_EC_ARENA_SLACK_MB", "-1", 1);
    c = expert_cache_create(1);
    CHECK(c != NULL, "invalid arena slack create");
    if (c) {
        CHECK(expert_cache_insert(c, 0, 0, &value, 1, NULL, 0, NULL, 0) == 0,
              "invalid arena slack falls back to heap");
        expert_cache_free(c);
    }
    expert_cache_set_arena_provider(NULL, 0);
    unsetenv("FOLD8_EC_ARENA_SLACK_MB");
    unsetenv("FOLD8_EC_ARENA");
}

int main(void) {
    init_zipf();
    test_basic();
    test_budget_edges();
    test_policy();
    test_pin_api();
    test_stable_weights();
    test_reserve_overflow();
    test_shrink();
    test_shrink_pinned();
    test_workload();
    test_arena_zero_units();
    if (failures) {
        printf("%d failure(s)\n", failures);
        return 1;
    }
    printf("all expert_cache tests passed\n");
    return 0;
}
