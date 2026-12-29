#pragma once
/* Deterministic per-layer LRU logical expert cache (PSR-style, Step 4.1).
 *
 * Used by cache-aware MoE routing (FOLD8_ROUTE_SWAP) so residency decisions
 * depend only on the token sequence and never on async flash read timing,
 * memory-pressure cache shrinks, or mutable hot-expert files. Because each
 * layer's LRU is independent, T=1 decode, T=2 speculative verify, and batched
 * prefill all observe the exact same residency at every (token, layer). */

#include <stdint.h>
#include <string.h>

#define RC_MAX_LAYERS  64
#define RC_MAX_EXPERTS 256
#define RC_NIL         0xffffu

typedef struct {
    uint16_t head, tail, count;
    uint16_t prev[RC_MAX_EXPERTS];
    uint16_t next[RC_MAX_EXPERTS];
    uint8_t  present[RC_MAX_EXPERTS];
} rc_layer;

typedef struct {
    int n_layer, n_expert, cap;
    rc_layer L[RC_MAX_LAYERS];
} route_cache;

static inline void rc_reset(route_cache *rc) {
    if (!rc) return;
    for (int il = 0; il < rc->n_layer && il < RC_MAX_LAYERS; il++) {
        rc_layer *l = &rc->L[il];
        l->head = l->tail = RC_NIL;
        l->count = 0;
        memset(l->present, 0, (size_t)(rc->n_expert <= RC_MAX_EXPERTS ? rc->n_expert : RC_MAX_EXPERTS));
    }
}

static inline void rc_init(route_cache *rc, int n_layer, int n_expert, int cap) {
    if (!rc) return;
    if (n_layer > RC_MAX_LAYERS) n_layer = RC_MAX_LAYERS;
    if (n_expert > RC_MAX_EXPERTS) n_expert = RC_MAX_EXPERTS;
    if (cap < 0) cap = 0;
    if (cap > n_expert) cap = n_expert;
    rc->n_layer = n_layer;
    rc->n_expert = n_expert;
    rc->cap = cap;
    rc_reset(rc);
}

static inline int rc_has(const route_cache *rc, int il, int e) {
    if (!rc || rc->cap <= 0 || il < 0 || il >= rc->n_layer || e < 0 || e >= rc->n_expert) return 0;
    return rc->L[il].present[e] != 0;
}

static inline void rc_touch(route_cache *rc, int il, int e) {
    if (!rc || rc->cap <= 0 || il < 0 || il >= rc->n_layer || e < 0 || e >= rc->n_expert) return;
    rc_layer *l = &rc->L[il];
    const uint16_t u = (uint16_t)e;
    if (l->present[u]) {
        if (l->head == u) return;
        const uint16_t p = l->prev[u], n = l->next[u];
        if (p != RC_NIL) l->next[p] = n;
        if (n != RC_NIL) l->prev[n] = p; else l->tail = p;
        l->prev[u] = RC_NIL;
        l->next[u] = l->head;
        if (l->head != RC_NIL) l->prev[l->head] = u;
        l->head = u;
        return;
    }
    if ((int)l->count >= rc->cap && l->tail != RC_NIL) {
        const uint16_t v = l->tail;
        l->present[v] = 0;
        l->tail = l->prev[v];
        if (l->tail != RC_NIL) l->next[l->tail] = RC_NIL; else l->head = RC_NIL;
        l->count--;
    }
    l->present[u] = 1;
    l->prev[u] = RC_NIL;
    l->next[u] = l->head;
    if (l->head != RC_NIL) l->prev[l->head] = u; else l->tail = u;
    l->head = u;
    l->count++;
}

static inline void rc_touch_list(route_cache *rc, int il, const int *sel, const float *w, int used) {
    if (!rc || rc->cap <= 0 || il < 0 || il >= rc->n_layer) return;
    for (int k = 0; k < used; k++)
        if (!w || w[k] > 0.0f) rc_touch(rc, il, sel[k]);
}

static inline void rc_copy(route_cache *dst, const route_cache *src) {
    if (!dst || !src) return;
    memcpy(dst, src, sizeof(*dst));
}
