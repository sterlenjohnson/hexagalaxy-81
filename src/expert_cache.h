#pragma once
#include <stddef.h>
#include <stdint.h>

/* Byte-budgeted cache for MoE expert weight slices.
 *
 * An entry is keyed by (layer, expert) and owns one contiguous copy of that
 * expert's gate/up/down slices.  The cache copies the data: the caller may
 * release or reuse its source buffers immediately after a successful insert.
 *
 * Budget policy
 * -------------
 * The configured byte budget is a hard cap, never exceeded even transiently.
 * An insert whose entry alone is larger than the budget is rejected.  Otherwise
 * entries are evicted until the new entry fits.  Each entry tracks
 *
 *   hits       demand probes (lookup/touch) since it was inserted
 *   last_used  monotonic clock tick of the most recent probe/insert
 *
 * and victim selection minimises the combined hotness score
 *
 *   score = hits * EXPERT_CACHE_HIT_WEIGHT + recency(age)
 *   recency(age) = max(0, EXPERT_CACHE_RECENCY_WINDOW - age)
 *
 * Hit count therefore dominates and recency breaks ties: frequently routed
 * experts survive one-off traffic, while equally hot entries are evicted
 * least-recently-used first.  Replacements keep the existing hit history.
 *
 * Prefetch hints use a separate bounded, direct-mapped "ghost" history of
 * non-resident keys.  A miss (or an eviction) bumps the ghost score; stale
 * scores are halved by age.  The ghost score also seeds a re-inserted entry's
 * hit count, which acts as frequency admission: repeatedly requested experts
 * can establish themselves, while one-off traffic stays cold.  On a successful
 * insert the resident key's ghost slot is cleared.
 *
 * expert_cache_prefetch() returns routed keys that are not resident,
 * de-duplicated, highest ghost score first, ties in routing order.  It never
 * mutates the cache.
 *
 * Returned expert_weights pointers stay valid until that entry is evicted or
 * replaced, or the cache is freed.  Hash-table growth does not invalidate them.
 * The cache is not thread-safe.
 *
 * Engine integration (later, not done here): on each MoE routing decision call
 * expert_cache_lookup() before running an expert's matvecs, expert_cache_touch()
 * for experts whose weights are already resident elsewhere (prefetched/GPU),
 * expert_cache_insert() after loading slices from the GGUF mapping, and
 * expert_cache_prefetch() to schedule readahead for the next layer/routing.
 */

#define EXPERT_CACHE_HIT_WEIGHT 1024u
#define EXPERT_CACHE_RECENCY_WINDOW 1024u

typedef struct expert_cache expert_cache;

typedef struct {
    int layer;
    int expert;
} expert_key;

typedef struct {
    const void *gate;
    size_t gate_bytes;
    const void *up;
    size_t up_bytes;
    const void *down;
    size_t down_bytes;
} expert_weights;

typedef struct {
    uint64_t hits;         /* lookup/touch hits */
    uint64_t misses;       /* lookup/touch misses */
    uint64_t evictions;    /* entries removed for budget pressure */
    uint64_t insertions;   /* new keys stored */
    uint64_t replacements; /* existing keys re-inserted */
    uint64_t rejects;      /* insert calls refused (oversized/invalid/alloc) */
    uint64_t bytes;        /* bytes currently held */
    uint64_t budget;       /* configured byte budget */
    uint64_t peak_bytes;   /* high-water mark, always <= budget */
    size_t entries;        /* resident experts */
    size_t slots;          /* hash-table slots (power of two) */
} expert_cache_stats;

/* Create a cache with a hard byte budget.  Returns NULL only on allocation
 * failure.  budget == 0 is legal and rejects every non-empty entry. */
expert_cache *expert_cache_create(size_t byte_budget);
/* Build the blob arena from provider segments of at most seg_max bytes
 * (call before the first insert; GPU experts use OpenCL host buffers). */
void expert_cache_set_arena_provider(void *(*fn)(size_t bytes, int idx), size_t seg_max);

/* Free the cache and every cached slice.  NULL is accepted. */
void expert_cache_free(expert_cache *c);

/* Probe (layer, expert).  Hit: records a hit, refreshes recency and returns the
 * cached slices.  Miss: records a miss and returns NULL.  Negative keys are
 * invalid and return NULL without touching the statistics. */
const expert_weights *expert_cache_lookup(expert_cache *c, int layer, int expert);

/* Lookup and pin in one probe.  Hit/miss, ghost, and recency accounting are
 * identical to lookup(); a hit is pinned until the matching unpin(). */
const expert_weights *expert_cache_lookup_pin(expert_cache *c, int layer, int expert);

/* Non-mutating residency check (no hit/miss/recency update). */
int expert_cache_contains(const expert_cache *c, int layer, int expert);
const expert_weights *expert_cache_peek(expert_cache *c, int layer, int expert);

/* Peek and pin in one probe, without lookup's hit/miss/recency update. */
const expert_weights *expert_cache_peek_pin(expert_cache *c, int layer, int expert);

/* Record a routing hit without retrieving the slices (e.g. weights are
 * prefetched or already GPU-resident).  Resident: same bookkeeping as a lookup
 * hit.  Non-resident: records a miss and bumps the prefetch ghost score.
 * Do not call this in addition to lookup() for the same routing event. */
void expert_cache_touch(expert_cache *c, int layer, int expert);

/* Copy gate/up/down into the cache under (layer, expert), evicting cold entries
 * as needed.  Sizes are independent (zero is allowed; a non-zero size requires
 * a non-NULL pointer).  Returns 0 on success, -1 if the entry exceeds the budget,
 * the key/arguments are invalid, or allocation fails.  Re-inserting a resident
 * key replaces its slices and keeps its hit history. */
int expert_cache_insert(expert_cache *c, int layer, int expert,
                        const void *gate, size_t gate_bytes,
                        const void *up, size_t up_bytes,
                        const void *down, size_t down_bytes);

/* Fill out[0..cap) with up to cap recommended prefetches for the routed keys:
 * non-resident, de-duplicated, highest ghost score first.  Returns the number
 * written.  Does not mutate the cache. */
size_t expert_cache_prefetch(const expert_cache *c,
                             const expert_key *routed, size_t n_routed,
                             expert_key *out, size_t cap);

/* Copy a statistics snapshot (zeroed if out is non-NULL and c is NULL). */
void expert_cache_stats_get(const expert_cache *c, expert_cache_stats *out);

/* ---- zero-copy reserve API (step 4a) ------------------------------------
 * A slot is a 4K-aligned region sized align4k(pad + len) where pad =
 * off & 4095: an O_DIRECT pread of [off & ~4095, +cap) lands in `base`
 * with the slice data starting exactly at base + pad - zero copies.
 *
 * expert_cache_reserve() allocates one slot per slice for the key and
 * PINS the entry (in_flight) so evict_one skips it while the read is in
 * flight; it also records the miss + ghost bump (lookup-miss parity).
 * The engine then preads into the slots, calls expert_cache_commit()
 * (clear in_flight, ghost clear, insertions++) on success or
 * expert_cache_abort() (free entry, tombstone) on read failure.
 *
 * expert_cache_pin()/unpin() are engine-managed lifetime guards around
 * a served entry's blob (hit path or committed zero-copy path): the
 * pointer stays valid across reserve()s of OTHER keys (whose eviction
 * scan skips pinned entries), covering the serve->compute window.  A pinned
 * or in-flight entry cannot be replaced until it is unpinned/committed. */
typedef struct {
    void *base;   /* 4K-aligned pread destination */
    size_t pad;   /* off & 4095: slice data starts at base + pad */
    size_t cap;   /* aligned capacity actually allocated */
} expert_slot;

int expert_cache_reserve(expert_cache *c, int layer, int expert,
                         const uint64_t *offs, const size_t *lens, int n,
                         expert_slot *out);
/* Same, but records no miss and no ghost bump of its own: for callers whose
 * lookup already recorded the miss (demand reads) or whose later lookup will
 * count the use (speculative prefetch). The entry's admission credit is the
 * ghost score as is, so hit counts match the copy-insert path. */
int expert_cache_reserve_nr(expert_cache *c, int layer, int expert,
                            const uint64_t *offs, const size_t *lens, int n,
                            expert_slot *out);
void expert_cache_commit(expert_cache *c, int layer, int expert);
void expert_cache_abort(expert_cache *c, int layer, int expert);
void expert_cache_pin(expert_cache *c, int layer, int expert);
void expert_cache_unpin(expert_cache *c, int layer, int expert);
/* Make an entry the first eviction candidate (hits 0, oldest), e.g. a
 * speculative prefetch that was not used. Pinned / in-flight entries are
 * left alone. */
void expert_cache_demote(expert_cache *c, int layer, int expert);
/* Lower the byte budget to new_budget (if smaller), evict cold unpinned
 * entries down to the new budget, free pooled heap blobs, and madvise
 * (MADV_DONTNEED) unused anonymous arena pages back to the OS (skipped for
 * provider-backed/dma-buf arenas).  If pinned or in-flight entries alone exceed
 * new_budget, the shrink is refused and the old budget is left unchanged.
 * Returns bytes released to the OS. */
size_t expert_cache_shrink(expert_cache *c, size_t new_budget);
/* debug: one-line summary of resident entries to stderr */
void expert_cache_debug_dump(const expert_cache *c, const char *tag);
