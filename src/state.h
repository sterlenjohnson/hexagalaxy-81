#pragma once
/* Copying a model's state to and from a flat block. X_state(m, dir, pos, buf) is what changes with
 * every token and cannot be recomputed after pos tokens; X_rows(m, dir, from, to, buf) is the
 * per-position part. Both return the number of bytes; state + rows 0..pos is a whole conversation. */
#include <stddef.h>
#include <string.h>
enum { ST_SIZE, ST_SAVE, ST_LOAD };
typedef struct { int dir; char *p; size_t n; } st_io;
static inline void st_copy(st_io *s, void *a, size_t n) {
    if (s->dir == ST_SAVE) memcpy(s->p + s->n, a, n); else if (s->dir == ST_LOAD) memcpy(a, s->p + s->n, n);
    s->n += n;
}
