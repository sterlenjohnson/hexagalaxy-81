#include "route_cache.h"
#include <stdio.h>
#include <stdlib.h>

static int check_list(const route_cache *rc, int il) {
    const rc_layer *l = &rc->L[il];
    int n = 0;
    uint16_t prev = RC_NIL, cur = l->head;
    while (cur != RC_NIL) {
        if (cur >= (uint16_t)rc->n_expert || !l->present[cur] || l->prev[cur] != prev) return 0;
        prev = cur; cur = l->next[cur]; n++;
        if (n > rc->cap) return 0;
    }
    if (prev != l->tail || n != (int)l->count) return 0;
    int pcnt = 0;
    for (int e = 0; e < rc->n_expert; e++) pcnt += l->present[e] != 0;
    return pcnt == n;
}

int main(void) {
    route_cache *rc = calloc(1, sizeof(*rc));
    route_cache *snap = calloc(1, sizeof(*snap));
    if (!rc || !snap) return 1;
    rc_init(rc, 4, 256, 3);

    /* Basic insert & LRU eviction */
    rc_touch(rc, 0, 10); rc_touch(rc, 0, 20); rc_touch(rc, 0, 30);
    if (!check_list(rc, 0) || !rc_has(rc, 0, 10) || !rc_has(rc, 0, 20) || !rc_has(rc, 0, 30)) {
        fprintf(stderr, "route_cache: initial fill failed\n"); return 1;
    }
    /* Re-touch 10 (oldest) -> moves to head; next insert evicts 20, not 10 */
    rc_touch(rc, 0, 10);
    rc_touch(rc, 0, 40);
    if (!check_list(rc, 0) || !rc_has(rc, 0, 10) || rc_has(rc, 0, 20) || !rc_has(rc, 0, 30) || !rc_has(rc, 0, 40)) {
        fprintf(stderr, "route_cache: LRU eviction order failed\n"); return 1;
    }
    /* Per-layer independence */
    rc_touch(rc, 1, 255);
    if (!check_list(rc, 1) || !rc_has(rc, 1, 255) || rc_has(rc, 0, 255) || rc_has(rc, 1, 10)) {
        fprintf(stderr, "route_cache: layer isolation failed\n"); return 1;
    }
    /* Snapshot & rollback */
    rc_copy(snap, rc);
    int sel[4] = { 1, 2, 3, 4 };
    float w[4] = { 0.4f, 0.3f, 0.0f, 0.3f }; /* slot 2 skipped (weight 0) */
    rc_touch_list(rc, 0, sel, w, 4);
    if (!check_list(rc, 0) || rc_has(rc, 0, 3) || !rc_has(rc, 0, 1) || !rc_has(rc, 0, 2) || !rc_has(rc, 0, 4)) {
        fprintf(stderr, "route_cache: touch_list failed\n"); return 1;
    }
    rc_copy(rc, snap);
    if (!check_list(rc, 0) || !rc_has(rc, 0, 10) || !rc_has(rc, 0, 30) || !rc_has(rc, 0, 40) || rc_has(rc, 0, 1)) {
        fprintf(stderr, "route_cache: snapshot restore failed\n"); return 1;
    }
    /* Reset clears all layers */
    rc_reset(rc);
    if (!check_list(rc, 0) || !check_list(rc, 1) || rc_has(rc, 0, 10) || rc_has(rc, 1, 255)) {
        fprintf(stderr, "route_cache: reset failed\n"); return 1;
    }
    /* Capacity 1 edge case */
    rc_init(rc, 1, 16, 1);
    for (int i = 0; i < 16; i++) {
        rc_touch(rc, 0, i);
        if (!check_list(rc, 0) || !rc_has(rc, 0, i) || (i > 0 && rc_has(rc, 0, i - 1))) {
            fprintf(stderr, "route_cache: cap=1 failed at %d\n", i); return 1;
        }
    }
    free(rc); free(snap);
    printf("route_cache: ok\n");
    return 0;
}
