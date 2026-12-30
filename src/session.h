#pragma once
/* The conversation a model has evaluated, and how to get to the next prompt with the least
 * reading: go on from the end, go back where the model can, or return to a checkpoint. */
#include "engine.h"
#include <stdint.h>
#define SESSION_CKPTS 8
typedef struct { int pos, start; size_t n, cap; void *buf; unsigned used; } session_ck;     /* start: end of the system prompt */
typedef struct {
    engine *e;
    int *ids, n;                 /* ids[0..n) is evaluated */
    session_ck ck[SESSION_CKPTS]; int max_ck; unsigned clock;
    char *dir; int64_t max_bytes; uint64_t model; struct sd_file *file; int n_file;      /* conversations on disk, see session_disk.h */
} session;
int  session_init(session *s, engine *e);
void session_free(session *s);
/* evaluate the prompt ids[0..np); head: length of the part before the first message (system
 * prompt and tools), 0 = not known. Returns the number of tokens that were not read again, -1 = failed */
int  session_read(session *s, const int *ids, int np, int head);
void session_drop(session *s);   /* forget everything */
/* keep conversations in dir, at most max_bytes; model: a number that changes with the model file. 0 = ok */
int  session_disk(session *s, const char *dir, int64_t max_bytes, uint64_t model);
void session_flush(session *s);  /* write what is not on disk yet */
/* free in-memory checkpoint buffers under memory pressure (flushing to disk first if --cache-dir is set).
 * keep_start = 1 keeps system-prompt checkpoints; 0 drops all. Returns bytes freed. */
size_t session_trim(session *s, int keep_start);
