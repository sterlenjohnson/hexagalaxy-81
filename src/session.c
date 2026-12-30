#define _GNU_SOURCE
#include "session.h"
#include "state.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "session_disk.h"

static long avail_mb(void) {
    long kb = -1; char l[128]; FILE *f = fopen("/proc/meminfo", "r"); if (!f) return -1;
    while (fgets(l, sizeof l, f)) if (sscanf(l, "MemAvailable: %ld", &kb) == 1) break;
    fclose(f); return kb < 0 ? -1 : kb / 1024;
}
int session_init(session *s, engine *e) {
    if (!s) return -1;
    memset(s, 0, sizeof *s);
    if (!e || e->n_ctx <= 0) return -1;
    size_t nctx = (size_t)e->n_ctx;
    if (nctx > SIZE_MAX / sizeof(int) - 32) return -1;
    const char *v = getenv("FOLD8_CKPTS");
    s->e = e; s->ids = calloc(nctx + 32, sizeof(int));
    s->max_ck = v && *v ? atoi(v) : 3; if (s->max_ck > SESSION_CKPTS) s->max_ck = SESSION_CKPTS;
    return s->ids ? 0 : -1;
}
void session_drop(session *s) { s->n = 0; for (int i = 0; i < SESSION_CKPTS; i++) s->ck[i].pos = 0; }
size_t session_trim(session *s, int keep_start) {
    if (!s) return 0;
    if (s->dir) session_flush(s);
    size_t freed = 0;
    for (int i = 0; i < SESSION_CKPTS; i++) {
        session_ck *k = &s->ck[i];
        if (keep_start && k->pos && k->start) continue;
        freed += k->cap;
        free(k->buf);
        k->buf = NULL; k->cap = k->n = 0; k->pos = k->start = 0; k->used = 0;
    }
    return freed;
}
void session_free(session *s) { while (s->n_file) free(s->file[--s->n_file].ids); free(s->file); free(s->dir); for (int i = 0; i < SESSION_CKPTS; i++) free(s->ck[i].buf); free(s->ids); memset(s, 0, sizeof *s); }

/* A slot for a new checkpoint: the one with the same position, an unused one, or the one that was
 * needed least recently. The end of the system prompt is kept as long as there is another. */
static session_ck *ck_slot(session *s, int pos, size_t need) {
    session_ck *old = NULL, *unused = NULL, *fresh = NULL;
    for (int i = 0; i < s->max_ck; i++) {
        session_ck *k = &s->ck[i];
        if (k->pos == pos) return k;
        if (!k->pos) { if (k->cap >= need) unused = k; else if (!fresh) fresh = k; }
        else if (!old || (k->start != old->start ? old->start : k->used < old->used)) old = k;
    }
    if (unused) return unused;
    /* leave room for the model: reading a prompt needs about a gigabyte for a moment */
    if (fresh && old) { const long mb = avail_mb(); if (mb >= 0 && mb < 1400 + (long)(need >> 20)) return old; }
    return fresh ? fresh : old;
}
static void ck_save(session *s, int pos, int start) {
    engine *e = s->e; if (!e->state || s->max_ck < 1) return;
    const size_t need = e->state(e, ST_SIZE, pos, NULL); if (!need) return;
    session_ck *k = ck_slot(s, pos, need); if (!k) return;
    if (k->cap < need) { free(k->buf); k->buf = malloc(need); k->cap = k->buf ? need : 0; }
    k->pos = 0; if (!k->buf || e->state(e, ST_SAVE, pos, k->buf) != need) return;
    k->pos = pos; k->n = need; k->start = start; k->used = ++s->clock;
}

static int session_read_inner(session *s, const int *ids, int np, int head) {
    if (!s || !ids || np <= 0) return -1;
    engine *e = s->e;
    /* A full-context prompt leaves no room for the output token required by
     * generation.  The server already rejects this boundary; keep the public
     * session contract consistent with the disk format, which only stores
     * checkpoints strictly inside the context. */
    if (!e || !s->ids || e->n_ctx <= 0 || np >= e->n_ctx ||
        (size_t)np > (size_t)e->n_ctx + 32 || !e->read || !e->back ||
        (s->dir && (!e->state || !e->rows))) return -1;

    /* Damaged files are removed and transient ones are skipped for this pass.
     * Retry iteratively with a finite budget instead of recursing once for
     * every bad cache entry. */
    const size_t retry_limit = (size_t)s->n_file + SESSION_CKPTS;
    for (size_t retries = 0;;) {
        int same = 0, from = 0; session_ck *k = NULL;
        while (same < s->n && same < np && s->ids[same] == ids[same]) same++;
        /* at least one token is read, for its output; a checkpoint has the output stored */
        const int to = same < np ? same : np - 1;
        if (s->n > 0 && to > 0 && e->back(e, s->n, to)) from = to;
        /* another conversation: write this one down while its rows are still there */
        if (s->dir) { int lost = 0; for (int i = 0; i < SESSION_CKPTS; i++) lost |= s->ck[i].pos > same; if (lost) session_flush(s); }
        for (int i = 0; i < SESSION_CKPTS; i++) {
            if (s->ck[i].pos > same) s->ck[i].pos = 0;                  /* its rows are about to be overwritten */
            else if (s->ck[i].pos > from) { k = &s->ck[i]; from = k->pos; }
        }
        s->n = 0;                                                       /* unknown if anything below fails */
        const int f = s->dir ? sd_find(s, ids, np) : -1;
        if (f >= 0 && s->file[f].n >= from + SD_MIN) {
            const int n = s->file[f].n, start = s->file[f].start; void *buf = NULL; size_t bytes = 0;
            if (sd_load(s, f, &buf, &bytes)) {
                if (retries >= retry_limit) { session_drop(s); return -1; }
                retries++;
                continue;                                               /* s->n is 0; retry without this entry */
            }
            session_ck *disk_k = ck_slot(s, n, bytes);
            if (disk_k) { free(disk_k->buf); *disk_k = (session_ck){ n, start, bytes, bytes, buf, 0 }; k = disk_k; }
            else {
                k = NULL;
                /* sd_load restored the rows; the recurrent state is separate and must be loaded even
                 * when there is no checkpoint slot in which to keep its buffer. */
                if (e->state(e, ST_LOAD, n, buf) != bytes) { free(buf); session_drop(s); return -1; }
                free(buf);
            }
            from = n;                           /* also works when in-memory checkpoints are disabled */
        }
        if (k) { if (e->state(e, ST_LOAD, k->pos, k->buf) != k->n) { session_drop(s); return -1; } k->used = ++s->clock; }
        int pos = from;
        if (head >= 64 && head < np && pos < head) {
            if (e->read(e, ids + pos, head - pos, pos)) { session_drop(s); return -1; }
            pos = head; ck_save(s, pos, 1);
        }
        if (pos < np && e->read(e, ids + pos, np - pos, pos)) { session_drop(s); return -1; }
        memcpy(s->ids, ids, sizeof(int) * (size_t)np); s->n = np;
        ck_save(s, np, 0);
        if (s->dir && s->max_ck < 1) sd_save_now(s, np, 0);
        return from;
    }
}

int session_read(session *s, const int *ids, int np, int head) {
    /* A transient disk failure is suppressed only for this retry pass.  Clear
     * the marks on both success and failure so the next request can retry the
     * file instead of permanently losing its cache metadata. */
    sd_clear_skips(s);
    const int rc = session_read_inner(s, ids, np, head);
    sd_clear_skips(s);
    return rc;
}
