#include <stdio.h>
#include <sys/mman.h>
#include "expert_cache.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

enum { EC_EMPTY = 0, EC_USED = 1, EC_TOMB = 2 };

#define EC_INITIAL_SLOTS 16u
#define EC_GHOST_SLOTS 1024u

typedef struct {
    int layer, expert;
    unsigned char state;
    unsigned char *blob; /* gate | up | down (legacy) or 3 aligned slots (zcopy) */
    size_t blob_cap;     /* allocated size of blob (>= bytes; recycled blobs) */
    size_t gate_bytes, up_bytes, down_bytes, bytes;
    expert_weights *w;       /* stable across hash-table growth */
    uint32_t hits;
    uint64_t last_used;
    double heat;         /* log2(decayed use count) + tick / half-life; see ec_hl */
    int in_flight;       /* zero-copy: reserved, read not yet committed */
    int pinned;          /* engine-managed serve->compute lifetime guard */
} ec_entry;

typedef struct {
    int layer, expert;
    uint32_t score;
    uint64_t tick;
    unsigned char used;
} ec_ghost;

#define EC_AR_MAXSEG 8
struct expert_cache {
    ec_entry *entries;
    size_t slots;      /* power of two, 0 until first insert */
    size_t used_slots; /* EC_USED + EC_TOMB */
    size_t count;
    size_t budget;
    size_t bytes;
    size_t peak;
    uint64_t tick;

    uint64_t hits, misses, evictions, insertions, replacements, rejects;

    ec_ghost *ghost;
    size_t ghost_slots;

    /* blob recycling (2026-12-19): evicted blobs are kept for reuse by
     * the next insert of the same size instead of free()+malloc(), which
     * for ~0.7 MB blocks is munmap+mmap and re-faults every page on the
     * insert memcpy (insert measured 0.27 ms per miss, ~2.7 GB/s). */
    void *fl_ptr[128];
    size_t fl_size[128];
    int nfl;

    unsigned char *ar_base;      /* page arena (see ar_alloc): segment 0 */
    unsigned char *ar_seg[EC_AR_MAXSEG]; /* segment bases (one segment unless a provider is set) */
    size_t ar_seg_units;         /* units per segment */
    int ar_nseg, ar_provided;
    size_t ar_units;             /* arena size in EC_AR_UNIT units */
    uint64_t *ar_map;            /* 1 bit per unit, 1 = used */
    size_t ar_rover;             /* next-fit start unit */
    int ar_state;                /* 0 untried, 1 active, -1 disabled */
    size_t ar_freed;             /* units freed since the last failed scan */

    /* eviction candidates (2026-12-20): one table scan collects the
     * EC_NCAND lowest-scoring evictable entries; later evictions pop them
     * after re-validating (same key, untouched since the scan). The full
     * scan per eviction cost ~80 us with ~3k entries + tombstones, i.e.
     * ~0.5 s per pp512 prefill of prefetch reserves. */
#define EC_NCAND 64
    size_t cand_idx[EC_NCAND];
    int cand_layer[EC_NCAND], cand_expert[EC_NCAND];
    uint64_t cand_last[EC_NCAND];
    uint64_t cand_sc[EC_NCAND];  /* score when listed (scan or insert) */
    unsigned char cand_used[EC_NCAND];
    int ncand, cand_pos;
    uint64_t cand_bound;         /* every unlisted evictable entry scores >= this */
    uint64_t cand_tick;          /* c->tick at the last full scan */
};

/* Arena first; otherwise malloc with a small free list (blobs reused when at
 * most EC_FL_SLACK larger than asked). *cap returns the real size. */
#define EC_FL_SLACK 32768


/* Page arena (2026-12-20). Blobs come from one anonymous mapping of
 * budget + 64 MB, tracked by a bitmap of 16 KB units with next-fit search.
 * Expert sizes vary 0.70-0.87 MB across layers (IQ1_S/IQ1_M/IQ2_XXS mix),
 * so exact-size recycling missed and every eviction became a munmap and
 * every reserve an mmap (~80 us each: mmap_lock contends with the O_DIRECT
 * get_user_pages of the prefetch threads). Arena pages are reused in place;
 * RSS is bounded by the arena size. FOLD8_EC_ARENA=0 disables. */
#define EC_AR_UNIT 16384u
/* Optional segment provider (2026-12-22, GPU experts): the arena is built
 * from n segments of at most seg_max bytes each, e.g. OpenCL ALLOC_HOST_PTR
 * buffers kept mapped, so every cached expert is GPU-visible with no copy.
 * The last unit of each segment stays permanently used, so no blob straddles
 * two segments (they are not virtually contiguous). */
static void *(*ar_provider)(size_t bytes, int idx);
static size_t ar_provider_max;
void expert_cache_set_arena_provider(void *(*fn)(size_t bytes, int idx), size_t seg_max) {
    ar_provider = fn; ar_provider_max = seg_max;
}
/* FOLD8_EC_PIN=1 (2026-12-23): build the arena from /dev/dma_heap/system
 * dma-bufs instead of anonymous memory. dma-buf pages are unswappable and not
 * reclaimable, so a large cache (e.g. FOLD8_EXPERT_CACHE_MB=6144) stays in RAM
 * instead of drifting into zram (vendor swappiness 160). O_DIRECT into a
 * dma-buf mmap fails with EFAULT; async_io/prefetch fall back to
 * pread_bounce. Segments of FOLD8_EC_PIN_SEG_MB (default 1024). */
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <errno.h>
struct ec_dma_heap_alloc { uint64_t len; uint32_t fd; uint32_t fd_flags; uint64_t heap_flags; };
#define EC_DMA_HEAP_IOCTL_ALLOC _IOWR('H', 0x0, struct ec_dma_heap_alloc)
static void *ec_pin_provider(size_t bytes, int idx) {
    static int hfd = -1;
    (void)idx;
    if (hfd < 0) hfd = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
    if (hfd < 0) { fprintf(stderr, "ec_pin: /dev/dma_heap/system: %s\n", strerror(errno)); return NULL; }
    struct ec_dma_heap_alloc ad = { .len = bytes, .fd_flags = O_RDWR | O_CLOEXEC };
    if (ioctl(hfd, EC_DMA_HEAP_IOCTL_ALLOC, &ad)) {
        fprintf(stderr, "ec_pin: dma-heap alloc %zu MB: %s\n", bytes >> 20, strerror(errno)); return NULL;
    }
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, (int)ad.fd, 0);
    close((int)ad.fd);   /* the mapping keeps the buffer alive */
    if (p == MAP_FAILED) { fprintf(stderr, "ec_pin: mmap %zu MB: %s\n", bytes >> 20, strerror(errno)); return NULL; }
    return p;
}
static int ec_arena_slack(size_t *out) {
    const char *s = getenv("FOLD8_EC_ARENA_SLACK_MB");
    if (!s || !*s) { *out = (size_t)128 << 20; return 0; }
    if (*s == '-') return -1;
    char *end = NULL;
    errno = 0;
    unsigned long long v = strtoull(s, &end, 10);
    if (errno || end == s || *end || v > (SIZE_MAX >> 20)) return -1;
    *out = (size_t)v << 20;
    return 0;
}

static int ar_init(struct expert_cache *c) {
    const char *ev = getenv("FOLD8_EC_ARENA");
    if (ev && atoi(ev) == 0) return -1;
    if (!ar_provider && getenv("FOLD8_EC_PIN") && atoi(getenv("FOLD8_EC_PIN"))) {
        int smb = getenv("FOLD8_EC_PIN_SEG_MB") ? atoi(getenv("FOLD8_EC_PIN_SEG_MB")) : 1024;
        if (smb < 64) smb = 64;
        expert_cache_set_arena_provider(ec_pin_provider, (size_t)smb << 20);
        fprintf(stderr, "ec_pin: expert cache arena in dma-buf (unswappable), %d MB segments\n", smb);
    }
    size_t slack;
    if (ec_arena_slack(&slack) || c->budget > SIZE_MAX - slack) return -1;
    size_t units = (c->budget + slack) / EC_AR_UNIT;
    if (!units || units > SIZE_MAX - 63) return -1;
    units = (units + 63) & ~(size_t)63;
    if (!units || units > SIZE_MAX / EC_AR_UNIT) return -1;
    if (ar_provider && ar_provider_max >= 64 * EC_AR_UNIT) {
        size_t su = ar_provider_max / EC_AR_UNIT / 64 * 64;
        if (!su) return -1;
        size_t ns = units / su + (units % su != 0);
        if (ns < 1 || ns > EC_AR_MAXSEG) return -1;
        su = units / ns + (units % ns != 0);
        if (su > SIZE_MAX - 63) return -1;
        su = (su + 63) & ~(size_t)63;
        if (!su || su > SIZE_MAX / ns || su > SIZE_MAX / EC_AR_UNIT) return -1;
        units = su * ns;
        if (units > SIZE_MAX / EC_AR_UNIT) return -1;
        uint64_t *map = (uint64_t *)calloc(units / 64, sizeof(uint64_t));
        if (!map) return -1;
        for (size_t i = 0; i < ns; i++) {
            c->ar_seg[i] = (unsigned char *)ar_provider(su * EC_AR_UNIT, (int)i);
            if (!c->ar_seg[i]) { free(map); return -1; }   /* provider owns what it handed out */
        }
        c->ar_nseg = (int)ns; c->ar_seg_units = su; c->ar_provided = 1;
        c->ar_base = c->ar_seg[0]; c->ar_units = units; c->ar_map = map; c->ar_rover = 0;
        for (size_t i = 0; i < ns; i++) map[(i * su + su - 1) >> 6] |= 1ull << ((i * su + su - 1) & 63);
        c->ar_freed = units - ns;
        return 0;
    }
    void *b = mmap(NULL, units * EC_AR_UNIT, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (b == MAP_FAILED) return -1;
    uint64_t *map = (uint64_t *)calloc(units / 64, sizeof(uint64_t));
    if (!map) { munmap(b, units * EC_AR_UNIT); return -1; }
    c->ar_base = (unsigned char *)b; c->ar_units = units; c->ar_map = map; c->ar_rover = 0;
    c->ar_seg[0] = c->ar_base; c->ar_nseg = 1; c->ar_seg_units = units;
    c->ar_freed = units;
    return 0;
}
static int ar_bit(const struct expert_cache *c, size_t u) { return (int)((c->ar_map[u >> 6] >> (u & 63)) & 1); }
static void ar_set(struct expert_cache *c, size_t u0, size_t n, int v) {
    for (size_t u = u0; u < u0 + n; u++) {
        if (v) c->ar_map[u >> 6] |= 1ull << (u & 63);
        else c->ar_map[u >> 6] &= ~(1ull << (u & 63));
    }
}
static unsigned char *ar_alloc(struct expert_cache *c, size_t sz, size_t *cap) {
    if (sz > SIZE_MAX - (EC_AR_UNIT - 1)) return NULL;
    size_t n = (sz + EC_AR_UNIT - 1) / EC_AR_UNIT, U = c->ar_units;
    if (n == 0 || n > U) return NULL;
    if (c->ar_freed < 2 * n) return NULL;
    size_t u = c->ar_rover, scanned = 0, run = 0, start = 0;
    while (scanned < U + n) {
        if (u >= U) { u = 0; run = 0; }
        if ((u & 63) == 0) {
            uint64_t w = c->ar_map[u >> 6];
            if (w == ~0ull) { run = 0; u += 64; scanned += 64; continue; }  /* full word */
            if (w == 0 && run + 64 < n) {                               /* empty word */
                if (run == 0) start = u;
                run += 64; u += 64; scanned += 64; continue;
            }
        }
        if (ar_bit(c, u)) { run = 0; }
        else {
            if (run == 0) start = u;
            if (++run == n) {
                ar_set(c, start, n, 1);
                c->ar_rover = start + n;
                *cap = n * EC_AR_UNIT;
                return c->ar_seg[start / c->ar_seg_units] + (start % c->ar_seg_units) * EC_AR_UNIT;
            }
        }
        u++; scanned++;
    }
    c->ar_freed = 0;   /* fragmented: skip scans until 2 blobs' worth is freed */
    return NULL;
}
/* arena unit of p, or (size_t)-1 when p is not in the arena */
static size_t ar_unit_of(const struct expert_cache *c, const void *p) {
    const unsigned char *q = (const unsigned char *)p;
    for (int i = 0; i < c->ar_nseg; i++)
        if (q >= c->ar_seg[i] && q < c->ar_seg[i] + c->ar_seg_units * EC_AR_UNIT)
            return (size_t)i * c->ar_seg_units + (size_t)(q - c->ar_seg[i]) / EC_AR_UNIT;
    return (size_t)-1;
}
static int in_arena(const struct expert_cache *c, const void *p) {
    return c->ar_base && ar_unit_of(c, p) != (size_t)-1;
}

static unsigned char *blob_get(struct expert_cache *c, size_t sz, size_t *cap) {
    if (c->ar_state == 0) c->ar_state = ar_init(c) == 0 ? 1 : -1;
    if (c->ar_state == 1) {
        unsigned char *p = ar_alloc(c, sz, cap);
        if (p) return p;
    }
    int best = -1;
    for (int i = c->nfl - 1; i >= 0; i--)
        if (c->fl_size[i] >= sz && c->fl_size[i] - sz <= EC_FL_SLACK &&
            (best < 0 || c->fl_size[i] < c->fl_size[best]))
            best = i;
    if (best >= 0) {
        unsigned char *p = (unsigned char *)c->fl_ptr[best];
        *cap = c->fl_size[best];
        c->nfl--;
        c->fl_ptr[best] = c->fl_ptr[c->nfl];
        c->fl_size[best] = c->fl_size[c->nfl];
        return p;
    }
    void *p = NULL;
    if (posix_memalign(&p, 4096, sz) != 0) return NULL;
    *cap = sz;
    return (unsigned char *)p;
}

static void blob_put(struct expert_cache *c, void *p, size_t cap) {
    if (!p) return;
    if (in_arena(c, p)) {
        ar_set(c, ar_unit_of(c, p), cap / EC_AR_UNIT, 0);
        c->ar_freed += cap / EC_AR_UNIT;
        return;
    }
    if (c->nfl < 128) { c->fl_ptr[c->nfl] = p; c->fl_size[c->nfl] = cap; c->nfl++; return; }
    free(p);
}

static uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static uint64_t key_hash(int layer, int expert) {
    uint64_t k = ((uint64_t)(uint32_t)layer << 32) | (uint32_t)expert;
    return mix64(k + 0x9e3779b97f4a7c15ULL);
}

static uint32_t hit_inc(uint32_t h) { return h == UINT32_MAX ? h : h + 1; }

static size_t find_index(const expert_cache *c, int layer, int expert) {
    if (!c || c->slots == 0 || layer < 0 || expert < 0) return SIZE_MAX;
    size_t mask = c->slots - 1;
    size_t i = (size_t)key_hash(layer, expert) & mask;
    for (size_t step = 0; step < c->slots; step++) {
        const ec_entry *e = &c->entries[i];
        if (e->state == EC_EMPTY) return SIZE_MAX;
        if (e->state == EC_USED && e->layer == layer && e->expert == expert)
            return i;
        i = (i + 1) & mask;
    }
    return SIZE_MAX;
}

static int table_grow(expert_cache *c, size_t new_slots) {
    c->ncand = 0; c->cand_pos = 0;   /* indices change */
    ec_entry *ne = (ec_entry *)calloc(new_slots, sizeof(*ne));
    if (!ne) return -1;
    size_t mask = new_slots - 1;
    for (size_t i = 0; i < c->slots; i++) {
        ec_entry *old = &c->entries[i];
        if (old->state != EC_USED) continue;
        size_t j = (size_t)key_hash(old->layer, old->expert) & mask;
        while (ne[j].state == EC_USED) j = (j + 1) & mask;
        ne[j] = *old;
    }
    free(c->entries);
    c->entries = ne;
    c->slots = new_slots;
    c->used_slots = c->count;
    return 0;
}

static int table_reserve(expert_cache *c) {
    if (c->slots == 0) return table_grow(c, EC_INITIAL_SLOTS);
    if ((c->used_slots + 1) * 10 >= c->slots * 7) {
        /* 2026-12-23: evictions leave tombstones that count toward the load
         * limit, so a steady-state cache used to double its table every few
         * hundred tokens (8k -> 32k slots by ~token 640), and every
         * cand_scan walks all slots. Rehash in place while the live load is
         * under 50%; only grow when live entries need it. Entries move
         * (as on growth); callers copy blob pointers right after lookup and
         * pin/unpin by key, and blobs themselves never move. */
        if ((c->count + 1) * 2 < c->slots) return table_grow(c, c->slots);
        if (c->slots > SIZE_MAX / 2) return -1;
        return table_grow(c, c->slots * 2);
    }
    return 0;
}

/* FOLD8_EC_HL=<uses> (2026-12-24): rank entries by a use count that halves
 * every <uses> cache uses (~12 tokens at 5000) instead of by lifetime hits.
 * Lifetime hits never fade, so after a topic change the old topic's experts
 * kept their slots and the new ones evicted each other. Stored as
 * log2(count) + tick/half-life the order between two entries only changes
 * when one is used, so the candidate list never goes stale. 0 = old rule.
 * tools/ec_sim.c replays traces against both. */
static double ec_hl(void) {
    static double v = -1;
    if (v < 0) { const char *e = getenv("FOLD8_EC_HL"); v = e && *e ? atof(e) : 0; if (!(v > 0)) v = 0; }
    return v;
}
static void ec_heat_use(const expert_cache *c, ec_entry *e, int fresh) {
    double hl = ec_hl();
    if (hl <= 0) return;
    double t = (double)c->tick / hl, d = fresh ? -64 : e->heat - t;
    e->heat = t + (d > -60 ? log2(1.0 + exp2(d)) : 0.0);
}

static uint64_t entry_score(const expert_cache *c, const ec_entry *e) {
    if (ec_hl() > 0) return e->heat > 0 ? (uint64_t)(e->heat * 1048576.0) : 0;
    uint64_t age = c->tick - e->last_used;
    uint64_t recency = age < EXPERT_CACHE_RECENCY_WINDOW
                           ? (uint64_t)EXPERT_CACHE_RECENCY_WINDOW - age
                           : 0;
    return (uint64_t)e->hits * EXPERT_CACHE_HIT_WEIGHT + recency;
}

/* ---- bounded direct-mapped ghost history for prefetch hints ---- */

static ec_ghost *ghost_slot(expert_cache *c, int layer, int expert) {
    if (!c->ghost || c->ghost_slots == 0) return NULL;
    return &c->ghost[(size_t)key_hash(layer, expert) & (c->ghost_slots - 1)];
}

static uint32_t ghost_decay(uint32_t score, uint64_t age) {
    if (age <= EXPERT_CACHE_RECENCY_WINDOW) return score;
    unsigned shift = (unsigned)(age / EXPERT_CACHE_RECENCY_WINDOW);
    if (shift > 31) shift = 31;
    return score >> shift;
}

static void ghost_record(expert_cache *c, int layer, int expert, uint32_t add) {
    ec_ghost *g = ghost_slot(c, layer, expert);
    if (!g) return;
    if (!g->used || g->layer != layer || g->expert != expert) {
        g->layer = layer;
        g->expert = expert;
        g->score = 0;
    } else {
        g->score = ghost_decay(g->score, c->tick - g->tick);
    }
    uint64_t s = (uint64_t)g->score + add + 1;
    g->score = s > UINT32_MAX ? UINT32_MAX : (uint32_t)s;
    g->tick = c->tick;
    g->used = 1;
}

static uint32_t ghost_peek(const expert_cache *c, int layer, int expert) {
    if (!c->ghost || c->ghost_slots == 0) return 0;
    const ec_ghost *g =
        &c->ghost[(size_t)key_hash(layer, expert) & (c->ghost_slots - 1)];
    if (!g->used || g->layer != layer || g->expert != expert) return 0;
    return ghost_decay(g->score, c->tick - g->tick);
}

static void ghost_clear(expert_cache *c, int layer, int expert) {
    ec_ghost *g = ghost_slot(c, layer, expert);
    if (g && g->used && g->layer == layer && g->expert == expert) g->used = 0;
}

/* ---- core ---- */

expert_cache *expert_cache_create(size_t byte_budget) {
    expert_cache *c = (expert_cache *)calloc(1, sizeof(*c));
    if (!c) return NULL;
    c->budget = byte_budget;
    c->ghost_slots = EC_GHOST_SLOTS;
    c->ghost = (ec_ghost *)calloc(c->ghost_slots, sizeof(*c->ghost));
    if (!c->ghost) {
        c->ghost_slots = 0; /* prefetch falls back to routing order */
    }
    return c;
}

void expert_cache_free(expert_cache *c) {
    if (!c) return;
    for (size_t i = 0; i < c->slots; i++) {
        if (c->entries[i].state == EC_USED && !in_arena(c, c->entries[i].blob))
            free(c->entries[i].blob);
        free(c->entries[i].w);
    }
    for (int i = 0; i < c->nfl; i++) free(c->fl_ptr[i]);
    if (c->ar_base) { if (!c->ar_provided) munmap(c->ar_base, c->ar_units * EC_AR_UNIT); free(c->ar_map); }
    free(c->entries);
    free(c->ghost);
    free(c);
}

static const expert_weights *lookup_impl(expert_cache *c, int layer, int expert,
                                         int do_pin) {
    if (!c) return NULL;
    if (layer < 0 || expert < 0) return NULL;
    size_t i = find_index(c, layer, expert);
    if (i == SIZE_MAX) {
        c->misses++;
        ghost_record(c, layer, expert, 0);
        return NULL;
    }
    ec_entry *e = &c->entries[i];
    c->hits++;
    e->hits = hit_inc(e->hits);
    e->last_used = ++c->tick;
    ec_heat_use(c, e, 0);
    if (do_pin) e->pinned++;
    return e->w;
}

const expert_weights *expert_cache_lookup(expert_cache *c, int layer, int expert) {
    return lookup_impl(c, layer, expert, 0);
}

/* FOLD8_XTRACE=<file>: every (layer, expert) use as two bytes, for cache studies */
static void xtrace(int layer, int expert) {
    static FILE *f; static int on = -1;
    if (on < 0) { const char *p = getenv("FOLD8_XTRACE"); f = p && *p ? fopen(p, "wb") : NULL; on = f != NULL; }
    if (on) { unsigned char b[2] = { (unsigned char)layer, (unsigned char)expert }; fwrite(b, 1, 2, f); }
}
const expert_weights *expert_cache_lookup_pin(expert_cache *c, int layer, int expert) {
    xtrace(layer, expert);
    return lookup_impl(c, layer, expert, 1);
}

/* lookup without touching hit/recency stats (just-inserted entries) */
const expert_weights *expert_cache_peek(expert_cache *c, int layer, int expert) {
    if (!c || layer < 0 || expert < 0) return NULL;
    size_t i = find_index(c, layer, expert);
    return i == SIZE_MAX ? NULL : c->entries[i].w;
}

const expert_weights *expert_cache_peek_pin(expert_cache *c, int layer, int expert) {
    if (!c || layer < 0 || expert < 0) return NULL;
    size_t i = find_index(c, layer, expert);
    if (i == SIZE_MAX) return NULL;
    ec_entry *e = &c->entries[i];
    e->pinned++;
    return e->w;
}

int expert_cache_contains(const expert_cache *c, int layer, int expert) {
    return find_index(c, layer, expert) != SIZE_MAX;
}

void expert_cache_touch(expert_cache *c, int layer, int expert) {
    if (!c || layer < 0 || expert < 0) return;
    size_t i = find_index(c, layer, expert);
    if (i == SIZE_MAX) {
        c->misses++;
        ghost_record(c, layer, expert, 0);
        return;
    }
    ec_entry *e = &c->entries[i];
    c->hits++;
    e->hits = hit_inc(e->hits);
    e->last_used = ++c->tick;
    ec_heat_use(c, e, 0);
}

static void cand_scan(expert_cache *c) {
    uint64_t sc[EC_NCAND], la[EC_NCAND];
    size_t ix[EC_NCAND];
    int n = 0;
    for (size_t i = 0; i < c->slots; i++) {
        ec_entry *e = &c->entries[i];
        if (e->state != EC_USED || e->in_flight || e->pinned) continue;
        uint64_t s = entry_score(c, e), l = e->last_used;
        if (n == EC_NCAND && (s > sc[n - 1] || (s == sc[n - 1] && l >= la[n - 1]))) continue;
        int j = n < EC_NCAND ? n++ : n - 1;
        while (j > 0 && (sc[j - 1] > s || (sc[j - 1] == s && la[j - 1] > l))) {
            sc[j] = sc[j - 1]; la[j] = la[j - 1]; ix[j] = ix[j - 1]; j--;
        }
        sc[j] = s; la[j] = l; ix[j] = i;
    }
    for (int k = 0; k < n; k++) {
        ec_entry *e = &c->entries[ix[k]];
        c->cand_idx[k] = ix[k]; c->cand_layer[k] = e->layer; c->cand_expert[k] = e->expert;
        c->cand_last[k] = e->last_used;
        c->cand_sc[k] = sc[k];
    }
    c->ncand = n; c->cand_pos = 0;
    c->cand_bound = n == EC_NCAND ? sc[n - 1] : UINT64_MAX;
    c->cand_tick = c->tick;
    memset(c->cand_used, 0, sizeof c->cand_used);
}

static ec_entry *cand_valid(expert_cache *c, int k, const ec_entry *protect) {
    if (c->cand_used[k] || c->cand_idx[k] >= c->slots) return NULL;
    ec_entry *e = &c->entries[c->cand_idx[k]];
    if (e->state != EC_USED || e == protect || e->in_flight || e->pinned ||
        e->layer != c->cand_layer[k] || e->expert != c->cand_expert[k] ||
        e->last_used != c->cand_last[k]) { c->cand_used[k] = 1; return NULL; }
    return e;
}

/* lowest-scoring still-valid candidate */
static ec_entry *cand_pop(expert_cache *c, const ec_entry *protect) {
    while (c->cand_pos < c->ncand) {
        int k = c->cand_pos++;
        ec_entry *e = cand_valid(c, k, protect);
        if (e) { c->cand_used[k] = 1; return e; }
    }
    return NULL;
}

/* An entry became evictable (insert / replace / commit / unpin) after the
 * candidate scan. It used to drop the whole list whenever the entry scored at
 * or below the worst candidate - nearly always, since fresh entries start at
 * ~0 hits - so most evictions paid a full-table rescan on the main thread.
 * Now (2026-12-23) it is inserted into the remaining sorted list instead
 * (the worst candidate falls off when full); every unlisted evictable entry
 * still scores above the listed worst, as after a scan. FOLD8_EC_CAND_DROP=1
 * restores the old drop-and-rescan. */
static int cand_drop_mode = -1;
static void cand_consider(expert_cache *c, const ec_entry *e) {
    if (c->cand_pos >= c->ncand) return;
    if (e->state != EC_USED || e->in_flight || e->pinned) return;
    uint64_t es = entry_score(c, e);
    if (cand_drop_mode < 0) {
        const char *ev = getenv("FOLD8_EC_CAND_DROP");
        cand_drop_mode = ev && atoi(ev) ? 1 : 0;
    }
    if (cand_drop_mode) {
        int k = c->ncand - 1;
        const ec_entry *w = c->cand_idx[k] < c->slots ? &c->entries[c->cand_idx[k]] : NULL;
        uint64_t ws = w && w->state == EC_USED ? entry_score(c, w) : 0;
        if (!w || es < ws || (es == ws && e->last_used <= (w ? w->last_used : 0)))
            c->ncand = c->cand_pos = 0;
        return;
    }
    size_t idx = (size_t)(e - c->entries);
    /* already listed and still valid: nothing to do */
    for (int k = c->cand_pos; k < c->ncand; k++)
        if (!c->cand_used[k] && c->cand_idx[k] == idx && c->cand_last[k] == e->last_used) return;
    /* full: compact consumed slots away first */
    if (c->ncand == EC_NCAND && c->cand_pos > 0) {
        int live = c->ncand - c->cand_pos;
        memmove(c->cand_idx, c->cand_idx + c->cand_pos, (size_t)live * sizeof c->cand_idx[0]);
        memmove(c->cand_layer, c->cand_layer + c->cand_pos, (size_t)live * sizeof c->cand_layer[0]);
        memmove(c->cand_expert, c->cand_expert + c->cand_pos, (size_t)live * sizeof c->cand_expert[0]);
        memmove(c->cand_last, c->cand_last + c->cand_pos, (size_t)live * sizeof c->cand_last[0]);
        memmove(c->cand_sc, c->cand_sc + c->cand_pos, (size_t)live * sizeof c->cand_sc[0]);
        memmove(c->cand_used, c->cand_used + c->cand_pos, (size_t)live * sizeof c->cand_used[0]);
        c->ncand = live; c->cand_pos = 0;
    }
    int n = c->ncand;
    /* 2026-12-24: a partly consumed list has room, but an entry scoring above
     * the bound must still stay out: unlisted entries may score lower. Hot
     * entries used to be appended here on unpin and evicted next. */
    if (es >= c->cand_bound) return;
    if (n == EC_NCAND) {
        /* not below the listed worst: stays unlisted (invariant holds) */
        if (es > c->cand_sc[n - 1] || (es == c->cand_sc[n - 1] && e->last_used >= c->cand_last[n - 1])) return;
        n--;  /* worst falls off; it still scores above the new worst */
        if (c->cand_sc[n] < c->cand_bound) c->cand_bound = c->cand_sc[n];
    }
    int j = n;
    while (j > c->cand_pos && (c->cand_sc[j - 1] > es ||
                               (c->cand_sc[j - 1] == es && c->cand_last[j - 1] > e->last_used))) {
        c->cand_idx[j] = c->cand_idx[j - 1]; c->cand_layer[j] = c->cand_layer[j - 1];
        c->cand_expert[j] = c->cand_expert[j - 1]; c->cand_last[j] = c->cand_last[j - 1];
        c->cand_sc[j] = c->cand_sc[j - 1]; c->cand_used[j] = c->cand_used[j - 1];
        j--;
    }
    c->cand_idx[j] = idx; c->cand_layer[j] = e->layer; c->cand_expert[j] = e->expert;
    c->cand_last[j] = e->last_used; c->cand_sc[j] = es; c->cand_used[j] = 0;
    c->ncand = n + 1;
}

/* Evict the lowest-scoring entry other than protect.  Returns -1 if none. */
static int evict_one(expert_cache *c, const ec_entry *protect) {
    /* listed scores include recency, which fades: rescan once the list is
     * older than half the recency window so the order never drifts far
     * (synthetic zipf test: hit rate 65.76% vs 65.63% for drop-and-rescan,
     * 12x less bookkeeping time) */
    if (ec_hl() <= 0 && c->tick - c->cand_tick > (uint64_t)EXPERT_CACHE_RECENCY_WINDOW / 2) c->ncand = c->cand_pos = 0;
    ec_entry *victim = cand_pop(c, protect);
    if (!victim) { cand_scan(c); victim = cand_pop(c, protect); }
    if (!victim) return -1;
    /* Remember the victim's observed frequency: it seeds the hit count if the
     * expert is requested again, so recurring bursts can establish themselves
     * while one-off traffic stays cold. */
    ghost_record(c, victim->layer, victim->expert, victim->hits);
    blob_put(c, victim->blob, victim->blob_cap);
    victim->blob = NULL;
    free(victim->w);
    victim->w = NULL;
    victim->state = EC_TOMB;
    c->count--;
    c->bytes -= victim->bytes;
    victim->bytes = 0;
    c->evictions++;
    return 0;
}

static int copy_slices(struct expert_cache *c, unsigned char **out, size_t *cap,
                       const void *gate, size_t gate_bytes,
                       const void *up, size_t up_bytes, const void *down,
                       size_t down_bytes, size_t total) {
    *out = NULL; *cap = 0;
    if (total == 0) return 0;
    unsigned char *blob = blob_get(c, total, cap);
    if (!blob) return -1;
    size_t off = 0;
    if (gate_bytes) {
        memcpy(blob + off, gate, gate_bytes);
        off += gate_bytes;
    }
    if (up_bytes) {
        memcpy(blob + off, up, up_bytes);
        off += up_bytes;
    }
    if (down_bytes) memcpy(blob + off, down, down_bytes);
    *out = blob;
    return 0;
}

static void fill_weights(ec_entry *e, unsigned char *blob, size_t gate_bytes,
                         size_t up_bytes, size_t down_bytes) {
    e->blob = blob;
    e->gate_bytes = gate_bytes;
    e->up_bytes = up_bytes;
    e->down_bytes = down_bytes;
    e->w->gate = blob;
    e->w->gate_bytes = gate_bytes;
    e->w->up = blob ? blob + gate_bytes : NULL;
    e->w->up_bytes = up_bytes;
    e->w->down = blob ? blob + gate_bytes + up_bytes : NULL;
    e->w->down_bytes = down_bytes;
}

int expert_cache_insert(expert_cache *c, int layer, int expert,
                        const void *gate, size_t gate_bytes, const void *up,
                        size_t up_bytes, const void *down, size_t down_bytes) {
    if (!c) return -1;
    if (layer < 0 || expert < 0) {
        c->rejects++;
        return -1;
    }
    if ((gate_bytes && !gate) || (up_bytes && !up) || (down_bytes && !down)) {
        c->rejects++;
        return -1;
    }
    size_t total = gate_bytes;
    if (up_bytes > SIZE_MAX - total) {
        c->rejects++;
        return -1;
    }
    total += up_bytes;
    if (down_bytes > SIZE_MAX - total) {
        c->rejects++;
        return -1;
    }
    total += down_bytes;

    size_t idx = find_index(c, layer, expert);
    if (idx != SIZE_MAX) {
        /* Replacement: keep history, adjust bytes, never evict ourselves. */
        if (total > c->budget) {
            c->rejects++;
            return -1;
        }
        ec_entry *e = &c->entries[idx];
        if (e->pinned || e->in_flight) {
            c->rejects++; /* pins and in-flight reservations own their lifetimes */
            return -1;
        }
        if (!e->w) { c->rejects++; return -1; }
        unsigned char *blob = NULL;
        size_t bcap = 0;
        if (copy_slices(c, &blob, &bcap, gate, gate_bytes, up, up_bytes, down, down_bytes,
                        total) != 0) {
            c->rejects++;
            return -1;
        }
        while (c->bytes - e->bytes > c->budget - total) {
            if (evict_one(c, e) != 0) {
                blob_put(c, blob, bcap);
                c->rejects++;
                return -1;
            }
        }
        c->bytes -= e->bytes;
        blob_put(c, e->blob, e->blob_cap);
        fill_weights(e, blob, gate_bytes, up_bytes, down_bytes);
        e->blob_cap = bcap;
        e->bytes = total;
        c->bytes += total;
        if (c->bytes > c->peak) c->peak = c->bytes;
        e->last_used = ++c->tick;
        c->replacements++;
        ghost_clear(c, layer, expert);
        cand_consider(c, e);
        return 0;
    }

    if (total > c->budget) {
        c->rejects++;
        return -1;
    }
    /* Frequency admission: prior demand for this key seeds its hit count. */
    uint32_t credit = ghost_peek(c, layer, expert);
    if (table_reserve(c) != 0) {
        c->rejects++;
        return -1;
    }
    /* evict first so a victim of the same expert type hands its blob to
     * the allocation below */
    while (c->bytes > c->budget - total) {
        if (evict_one(c, NULL) != 0) {
            c->rejects++;
            return -1;
        }
    }
    unsigned char *blob = NULL;
    size_t bcap = 0;
    if (copy_slices(c, &blob, &bcap, gate, gate_bytes, up, up_bytes, down, down_bytes,
                    total) != 0) {
        c->rejects++;
        return -1;
    }
    expert_weights *w = (expert_weights *)malloc(sizeof(*w));
    if (!w) {
        blob_put(c, blob, bcap);
        c->rejects++;
        return -1;
    }

    size_t mask = c->slots - 1;
    size_t i = (size_t)key_hash(layer, expert) & mask;
    size_t tomb = SIZE_MAX;
    ec_entry *slot = NULL;
    for (;;) {
        ec_entry *e = &c->entries[i];
        if (e->state == EC_EMPTY) {
            slot = tomb != SIZE_MAX ? &c->entries[tomb] : e;
            break;
        }
        if (e->state == EC_TOMB && tomb == SIZE_MAX) tomb = i;
        i = (i + 1) & mask;
    }

    memset(slot, 0, sizeof(*slot));
    slot->w = w;
    slot->state = EC_USED;
    slot->layer = layer;
    slot->expert = expert;
    fill_weights(slot, blob, gate_bytes, up_bytes, down_bytes);
    slot->blob_cap = bcap;
    slot->bytes = total;
    slot->hits = credit;
    slot->last_used = ++c->tick;
    ec_heat_use(c, slot, 1);
    c->count++;
    if (tomb == SIZE_MAX) c->used_slots++;
    c->bytes += total;
    if (c->bytes > c->peak) c->peak = c->bytes;
    c->insertions++;
    ghost_clear(c, layer, expert);
    cand_consider(c, slot);
    return 0;
}

/* ---- zero-copy reserve API (step 4a) ---- */

static int reserve_impl(expert_cache *c, int layer, int expert,
                        const uint64_t *offs, const size_t *lens, int n,
                        expert_slot *out, int record);
int expert_cache_reserve(expert_cache *c, int layer, int expert,
                         const uint64_t *offs, const size_t *lens, int n,
                         expert_slot *out) {
    return reserve_impl(c, layer, expert, offs, lens, n, out, 1);
}
int expert_cache_reserve_nr(expert_cache *c, int layer, int expert,
                            const uint64_t *offs, const size_t *lens, int n,
                            expert_slot *out) {
    return reserve_impl(c, layer, expert, offs, lens, n, out, 0);
}
static int reserve_impl(expert_cache *c, int layer, int expert,
                        const uint64_t *offs, const size_t *lens, int n,
                        expert_slot *out, int record) {
    if (!c || layer < 0 || expert < 0 || !offs || !lens || !out ||
        n < 1 || n > 3) {
        if (c) c->rejects++;
        return -1;
    }
    if (find_index(c, layer, expert) != SIZE_MAX) {
        c->rejects++; /* defensive: engine reserves only on contains()==0 */
        return -1;
    }
    size_t cap[3], total = 0;
    for (int i = 0; i < n; i++) {
        size_t pad = (size_t)(offs[i] & 4095u);
        if (lens[i] > SIZE_MAX - pad) { c->rejects++; return -1; }
        size_t need = pad + lens[i];
        if (need > SIZE_MAX - 4095u) { c->rejects++; return -1; }
        cap[i] = (need + 4095u) & ~(size_t)4095u;
        if (cap[i] > SIZE_MAX - total) { c->rejects++; return -1; }
        total += cap[i];
    }
    if (!total || total > c->budget) { c->rejects++; return -1; }
    /* lookup-miss parity: the la path records the ghost bump at submit
     * (touch) and reads it back at insert; mirror that order here so the
     * admission credit includes this access's own bump. */
    if (record) {
        c->misses++;
        ghost_record(c, layer, expert, 0);
    }
    uint32_t credit = ghost_peek(c, layer, expert);
    if (table_reserve(c) != 0) { c->rejects++; return -1; }
    while (c->bytes > c->budget - total) {
        /* evict_one skips in_flight/pinned; -1 means everything left is
         * active - the read cannot be accommodated right now */
        if (evict_one(c, NULL) != 0) { c->rejects++; return -1; }
    }
    size_t bcap = 0;
    unsigned char *blob = blob_get(c, total, &bcap);
    if (!blob) {
        c->rejects++;
        return -1;
    }
    expert_weights *w = (expert_weights *)malloc(sizeof(*w));
    if (!w) {
        blob_put(c, blob, bcap);
        c->rejects++;
        return -1;
    }
    size_t mask = c->slots - 1;
    size_t i = (size_t)key_hash(layer, expert) & mask;
    size_t tomb = SIZE_MAX;
    ec_entry *slot = NULL;
    for (;;) {
        ec_entry *e = &c->entries[i];
        if (e->state == EC_EMPTY) {
            slot = tomb != SIZE_MAX ? &c->entries[tomb] : e;
            break;
        }
        if (e->state == EC_TOMB && tomb == SIZE_MAX) tomb = i;
        i = (i + 1) & mask;
    }
    memset(slot, 0, sizeof(*slot));
    slot->w = w;
    slot->state = EC_USED;
    slot->layer = layer;
    slot->expert = expert;
    slot->in_flight = 1;
    slot->blob = blob;
    slot->blob_cap = bcap;
    size_t b = 0;
    for (int k = 0; k < n; k++) {
        out[k].base = blob + b;
        out[k].pad = (size_t)(offs[k] & 4095u);
        out[k].cap = cap[k];
        b += cap[k];
    }
    slot->gate_bytes = n > 0 ? lens[0] : 0;
    slot->up_bytes = n > 1 ? lens[1] : 0;
    slot->down_bytes = n > 2 ? lens[2] : 0;
    slot->w->gate = n > 0 ? (const void *)((unsigned char *)out[0].base + out[0].pad) : NULL;
    slot->w->up = n > 1 ? (const void *)((unsigned char *)out[1].base + out[1].pad) : NULL;
    slot->w->down = n > 2 ? (const void *)((unsigned char *)out[2].base + out[2].pad) : NULL;
    slot->w->gate_bytes = slot->gate_bytes;
    slot->w->up_bytes = slot->up_bytes;
    slot->w->down_bytes = slot->down_bytes;
    slot->bytes = total;
    slot->hits = credit;
    slot->last_used = ++c->tick;
    ec_heat_use(c, slot, 1);
    c->count++;
    if (tomb == SIZE_MAX) c->used_slots++;
    c->bytes += total;
    if (c->bytes > c->peak) c->peak = c->bytes;
    return 0;
}

void expert_cache_commit(expert_cache *c, int layer, int expert) {
    if (!c) return;
    size_t i = find_index(c, layer, expert);
    if (i == SIZE_MAX) return;
    ec_entry *e = &c->entries[i];
    if (e->in_flight > 0) e->in_flight--;
    e->last_used = ++c->tick;
    c->insertions++;
    ghost_clear(c, layer, expert);
    cand_consider(c, e);
}

void expert_cache_demote(expert_cache *c, int layer, int expert) {
    if (!c) return;
    size_t i = find_index(c, layer, expert);
    if (i == SIZE_MAX) return;
    ec_entry *e = &c->entries[i];
    if (e->in_flight || e->pinned) return;
    e->hits = 0;
    e->last_used = 0;
    e->heat = 0;
    cand_consider(c, e);
}

void expert_cache_abort(expert_cache *c, int layer, int expert) {
    if (!c) return;
    size_t i = find_index(c, layer, expert);
    if (i == SIZE_MAX) return;
    ec_entry *e = &c->entries[i];
    if (!e->in_flight) return; /* defensive: only abort reserved keys */
    blob_put(c, e->blob, e->blob_cap);
    e->blob = NULL;
    free(e->w);
    e->w = NULL;
    e->in_flight = 0;
    e->state = EC_TOMB; /* tombstone keeps probe chains intact */
    c->count--;
    c->bytes -= e->bytes;
    e->bytes = 0;
}

void expert_cache_pin(expert_cache *c, int layer, int expert) {
    if (!c) return;
    size_t i = find_index(c, layer, expert);
    if (i == SIZE_MAX) return;
    c->entries[i].pinned++;
}

void expert_cache_unpin(expert_cache *c, int layer, int expert) {
    if (!c) return;
    size_t i = find_index(c, layer, expert);
    if (i == SIZE_MAX) return;
    if (c->entries[i].pinned > 0) c->entries[i].pinned--;
    cand_consider(c, &c->entries[i]);
}

size_t expert_cache_prefetch(const expert_cache *c, const expert_key *routed,
                             size_t n_routed, expert_key *out, size_t cap) {
    if (!c || !routed || !out || cap == 0 || cap > SIZE_MAX / sizeof(uint32_t)) return 0;
    uint32_t *scores = (uint32_t *)malloc(cap * sizeof(*scores));
    size_t nout = 0;
    for (size_t r = 0; r < n_routed; r++) {
        int layer = routed[r].layer;
        int expert = routed[r].expert;
        if (layer < 0 || expert < 0) continue;
        if (find_index(c, layer, expert) != SIZE_MAX) continue;
        int dup = 0;
        for (size_t j = 0; j < nout; j++) {
            if (out[j].layer == layer && out[j].expert == expert) {
                dup = 1;
                break;
            }
        }
        if (dup) continue;
        if (!scores) {
            if (nout < cap) out[nout++] = routed[r];
            continue;
        }
        uint32_t s = ghost_peek(c, layer, expert);
        size_t pos = nout;
        while (pos > 0 && scores[pos - 1] < s) pos--;
        if (pos >= cap) continue;
        size_t move;
        if (nout < cap) {
            move = nout - pos;
            nout++;
        } else {
            move = cap - 1 - pos;
        }
        if (move) {
            memmove(&out[pos + 1], &out[pos], move * sizeof(out[0]));
            memmove(&scores[pos + 1], &scores[pos],
                    move * sizeof(scores[0]));
        }
        out[pos] = routed[r];
        scores[pos] = s;
    }
    free(scores);
    return nout;
}

void expert_cache_stats_get(const expert_cache *c, expert_cache_stats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!c) return;
    out->hits = c->hits;
    out->misses = c->misses;
    out->evictions = c->evictions;
    out->insertions = c->insertions;
    out->replacements = c->replacements;
    out->rejects = c->rejects;
    out->bytes = c->bytes;
    out->budget = c->budget;
    out->peak_bytes = c->peak;
    out->entries = c->count;
    out->slots = c->slots;
}

size_t expert_cache_shrink(expert_cache *c, size_t new_budget) {
    if (!c) return 0;
    const size_t old_budget = c->budget;
    const int shrink = new_budget < old_budget;
    if (shrink) {
        /* Pinned and in-flight entries cannot be evicted.  If they alone do
         * not fit, leave the old budget intact rather than reporting a hard
         * cap that the cache cannot satisfy. */
        size_t protected_bytes = 0;
        for (size_t i = 0; i < c->slots; i++) {
            const ec_entry *e = &c->entries[i];
            if (e->state != EC_USED || (!e->in_flight && !e->pinned)) continue;
            if (protected_bytes > new_budget || e->bytes > new_budget - protected_bytes)
                return 0;
            protected_bytes += e->bytes;
        }
        c->budget = new_budget;
    }
    while (c->bytes > c->budget) {
        if (evict_one(c, NULL) != 0) break;
    }
    if (c->bytes > c->budget) {
        /* Defensive rollback for an eviction failure not caused by the
         * protected-byte precheck above. */
        if (shrink) c->budget = old_budget;
    } else {
        /* The old high-water mark may predate this smaller budget.  Clamp it
         * only after eviction, and never let it fall below current bytes. */
        if (c->peak > c->budget) c->peak = c->budget;
        if (c->peak < c->bytes) c->peak = c->bytes;
    }
    size_t released = 0;
    while (c->nfl > 0) {
        c->nfl--;
        free(c->fl_ptr[c->nfl]);
        released += c->fl_size[c->nfl];
    }
    if (c->ar_state == 1 && !c->ar_provided && c->ar_base && c->ar_map) {
        size_t u = 0, U = c->ar_units;
        while (u < U) {
            while (u < U && ar_bit(c, u)) u++;
            size_t s = u;
            while (u < U && !ar_bit(c, u)) u++;
            if (u > s) {
                size_t nb = (u - s) * EC_AR_UNIT;
                if (madvise(c->ar_base + s * EC_AR_UNIT, nb, MADV_DONTNEED) == 0)
                    released += nb;
            }
        }
    }
    return released;
}

void expert_cache_debug_dump(const expert_cache *c, const char *tag) {
    if (!c) return;
    size_t n = 0, pin = 0, inf = 0, h0 = 0, h1 = 0, h23 = 0, h4 = 0, zc = 0;
    int per_layer[128] = {0};
    uint64_t oldest = UINT64_MAX;
    for (size_t i = 0; i < c->slots; i++) {
        const ec_entry *e = &c->entries[i];
        if (e->state != EC_USED) continue;
        n++;
        if (e->pinned) pin++;
        if (e->in_flight) inf++;
        if (e->hits == 0) h0++; else if (e->hits == 1) h1++; else if (e->hits < 4) h23++; else h4++;
        if (e->bytes != e->gate_bytes + e->up_bytes + e->down_bytes) zc++;
        if (e->layer >= 0 && e->layer < 128) per_layer[e->layer]++;
        if (e->last_used < oldest) oldest = e->last_used;
    }
    int mn = 1 << 30, mx = 0;
    for (int l = 0; l < 40; l++) { if (per_layer[l] < mn) mn = per_layer[l]; if (per_layer[l] > mx) mx = per_layer[l]; }
    fprintf(stderr, "ec dump %s: entries %zu bytes %zu pinned %zu in_flight %zu zcopy %zu | hits 0:%zu 1:%zu 2-3:%zu 4+:%zu | per-layer %d..%d | tick %llu oldest %llu\n",
            tag, n, c->bytes, pin, inf, zc, h0, h1, h23, h4, mn, mx,
            (unsigned long long)c->tick, (unsigned long long)oldest);
}
