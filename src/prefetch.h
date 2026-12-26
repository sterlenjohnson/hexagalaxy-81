#ifndef FOLD8_PREFETCH_H
#define FOLD8_PREFETCH_H
/* prefetch.h - background O_DIRECT reads into caller-owned 4K-aligned
 * buffers (expert cache reserve slots). Unlike async_io there is no
 * ordering and no internal buffer: each submit returns a ticket that is
 * polled or waited independently. Used for cross-layer expert prefetch. */
#include <stddef.h>
#include <stdint.h>

#define PFQ_MAX_JOBS 1024
#define PFQ_MAX_THREADS 16

typedef struct pfq pfq;

pfq *pfq_open(const char *path, int nthreads);
void pfq_close(pfq *q);
/* read [off & ~4095, align4k((off & 4095) + len)) into dst (4K aligned, with
 * that capacity); returns a ticket >= 0 or -1 when the queue is full */
int pfq_submit(pfq *q, uint64_t off, size_t len, void *dst);
int pfq_poll(pfq *q, int ticket);  /* 1 done, -1 error, 0 pending */
int pfq_wait(pfq *q, int ticket);  /* blocks; 0 ok, -1 error; frees the ticket */
uint64_t pfq_bytes(pfq *q);
uint64_t pfq_reads(pfq *q);
#endif
