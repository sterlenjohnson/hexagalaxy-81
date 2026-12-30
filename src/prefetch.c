/* prefetch.c - fire-and-forget O_DIRECT reads into caller buffers (see prefetch.h) */
#define _GNU_SOURCE
#include "prefetch.h"
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>


/* O_DIRECT into a destination get_user_pages cannot pin (a dma-buf mmap,
 * VM_PFNMAP: the GPU expert arena, FOLD8_GPU_EXPERTS) fails with EFAULT;
 * read those through a per-thread 4K-aligned bounce buffer instead. */
#include <stdlib.h>
static ssize_t pread_bounce(int fd, void *dst, size_t len, off_t off) {
    static __thread unsigned char *bb;
    enum { BB = 1 << 20 };
    if (!bb && posix_memalign((void **)&bb, 4096, BB) != 0) { bb = NULL; errno = ENOMEM; return -1; }
    size_t n = len < BB ? len : BB;
    size_t an = (n + 4095) & ~(size_t)4095;
    ssize_t r = pread(fd, bb, an, off);
    if (r <= 0) return r;
    if ((size_t)r > n) r = (ssize_t)n;
    memcpy(dst, bb, (size_t)r);
    return r;
}

typedef struct {
    uint64_t off; size_t cap; void *dst; size_t delta, payload;
    pfq_conv conv; _Alignas(8) unsigned char arg[64];
    _Atomic int state;      /* 0 free, 1 queued, 2 running, 3 done, 4 error */
} pfq_job;

struct pfq {
    int fd, nth;
    pthread_t th[PFQ_MAX_THREADS];
    pthread_mutex_t mu;
    pthread_cond_t cv, done_cv;
    pfq_job job[PFQ_MAX_JOBS];
    uint32_t head, tail;     /* queue of job indices [head, tail) mod MAX */
    int queue[PFQ_MAX_JOBS];
    int stop;
    _Atomic uint64_t bytes, reads;
};

static void *pfq_thread(void *arg) {
    pfq *q = (pfq *)arg; void *buf = NULL; size_t bufn = 0;
    for (;;) {
        pthread_mutex_lock(&q->mu);
        while (q->head == q->tail && !q->stop) pthread_cond_wait(&q->cv, &q->mu);
        if (q->stop && q->head == q->tail) { pthread_mutex_unlock(&q->mu); free(buf); return NULL; }
        int j = q->queue[q->head % PFQ_MAX_JOBS];
        q->head++;
        pthread_mutex_unlock(&q->mu);
        pfq_job *jb = &q->job[j];
        atomic_store(&jb->state, 2);
        size_t got = 0;
        int err = 0; void *dst = jb->dst;
        if (jb->conv) {
            if (bufn < jb->cap) { free(buf); bufn = 0; if (posix_memalign(&buf, 4096, jb->cap)) { buf = NULL; err = 1; } else bufn = jb->cap; }
            dst = buf;
        }
        while (!err && got < jb->cap) {
            ssize_t r = pread(q->fd, (char *)dst + got, jb->cap - got, (off_t)(jb->off + got));
            if (r < 0 && errno == EFAULT)
                r = pread_bounce(q->fd, (char *)dst + got, jb->cap - got, (off_t)(jb->off + got));
            if (r < 0) { if (errno == EINTR) continue; err = errno; break; }
            if (r == 0) break;           /* EOF may omit alignment padding */
            if ((size_t)r > jb->cap - got) { err = EIO; break; }
            got += (size_t)r;
        }
        /* The aligned read may be short only for padding after the requested
         * payload.  Never expose an uninitialized or truncated payload. */
        if (!err && got < jb->payload) err = EIO;
        if (!err && jb->conv) jb->conv(jb->arg, (char *)buf + jb->delta);
        atomic_fetch_add(&q->bytes, got);
        atomic_fetch_add(&q->reads, 1);
        pthread_mutex_lock(&q->mu);
        atomic_store(&jb->state, err ? 4 : 3);
        pthread_cond_broadcast(&q->done_cv);
        pthread_mutex_unlock(&q->mu);
    }
}

pfq *pfq_open(const char *path, int nthreads) {
    if (nthreads < 1) nthreads = 1;
    if (nthreads > PFQ_MAX_THREADS) nthreads = PFQ_MAX_THREADS;
    int fd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (fd < 0) return NULL;
    pfq *q = (pfq *)calloc(1, sizeof(*q));
    if (!q) { close(fd); return NULL; }
    q->fd = fd;
    pthread_mutex_init(&q->mu, NULL);
    pthread_cond_init(&q->cv, NULL);
    pthread_cond_init(&q->done_cv, NULL);
    for (int i = 0; i < nthreads; i++) {
        if (pthread_create(&q->th[i], NULL, pfq_thread, q) != 0) break;
        q->nth++;
    }
    if (!q->nth) { pfq_close(q); return NULL; }
    return q;
}

void pfq_close(pfq *q) {
    if (!q) return;
    pthread_mutex_lock(&q->mu);
    q->stop = 1;
    pthread_cond_broadcast(&q->cv);
    pthread_mutex_unlock(&q->mu);
    for (int i = 0; i < q->nth; i++) pthread_join(q->th[i], NULL);
    if (q->fd >= 0) close(q->fd);
    pthread_cond_destroy(&q->done_cv);
    pthread_cond_destroy(&q->cv);
    pthread_mutex_destroy(&q->mu);
    free(q);
}

static int pfq_range_valid(uint64_t off, size_t cap) {
    if (cap == 0 || cap - 1 > UINT64_MAX - off) return 0;
    uint64_t last = off + cap - 1;
    off_t first_off = (off_t)off, last_off = (off_t)last;
    return first_off >= 0 && (uint64_t)first_off == off &&
           last_off >= 0 && (uint64_t)last_off == last;
}

static int submit(pfq *q, uint64_t off, size_t len, void *dst, pfq_conv conv, const void *arg, size_t arg_len) {
    if (!q || len == 0 || (!dst && !conv) || (conv && arg_len && !arg)) return -1;
    uint64_t a = off & ~(uint64_t)4095;
    size_t delta = (size_t)(off - a);
    if (len > SIZE_MAX - delta) return -1;
    size_t payload = delta + len;
    if (payload > SIZE_MAX - 4095u) return -1;
    size_t cap = (payload + 4095u) & ~(size_t)4095u;
    if (!pfq_range_valid(a, cap)) return -1;
    pthread_mutex_lock(&q->mu);
    if (q->tail - q->head >= PFQ_MAX_JOBS) { pthread_mutex_unlock(&q->mu); return -1; }
    int j = -1;
    for (int i = 0; i < PFQ_MAX_JOBS; i++)
        if (atomic_load(&q->job[i].state) == 0) { j = i; break; }
    if (j < 0) { pthread_mutex_unlock(&q->mu); return -1; }
    q->job[j].off = a; q->job[j].cap = cap; q->job[j].dst = dst;
    q->job[j].delta = delta; q->job[j].payload = payload; q->job[j].conv = conv;
    if (conv && arg_len) memcpy(q->job[j].arg, arg, arg_len);
    atomic_store(&q->job[j].state, 1);
    q->queue[q->tail % PFQ_MAX_JOBS] = j;
    q->tail++;
    pthread_cond_signal(&q->cv);
    pthread_mutex_unlock(&q->mu);
    return j;
}

int pfq_submit(pfq *q, uint64_t off, size_t len, void *dst) { return submit(q, off, len, dst, NULL, NULL, 0); }
int pfq_submit_conv(pfq *q, uint64_t off, size_t len, pfq_conv conv, const void *arg, size_t arg_len) { return arg_len > 64 ? -1 : submit(q, off, len, NULL, conv, arg, arg_len); }

int pfq_poll(pfq *q, int t) {
    if (!q || t < 0 || t >= PFQ_MAX_JOBS) return -1;
    int s = atomic_load(&q->job[t].state);
    return s == 3 ? 1 : s == 4 ? -1 : 0;
}

int pfq_wait(pfq *q, int t) {
    if (!q || t < 0 || t >= PFQ_MAX_JOBS) return -1;
    int s = atomic_load(&q->job[t].state);
    if (s == 0) return -1;
    if (s < 3) {
        pthread_mutex_lock(&q->mu);
        while ((s = atomic_load(&q->job[t].state)) > 0 && s < 3) pthread_cond_wait(&q->done_cv, &q->mu);
        pthread_mutex_unlock(&q->mu);
        if (s == 0) return -1;
    }
    atomic_store(&q->job[t].state, 0);
    return s == 3 ? 0 : -1;
}

uint64_t pfq_bytes(pfq *q) { return q ? atomic_load(&q->bytes) : 0; }
uint64_t pfq_reads(pfq *q) { return q ? atomic_load(&q->reads) : 0; }
