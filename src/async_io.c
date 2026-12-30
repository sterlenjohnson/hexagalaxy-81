#define _GNU_SOURCE
#include "async_io.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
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

/* O_DIRECT needs offset/length/buffer alignment. 4096 satisfies both the
 * common 512-byte logical block size and 4 KiB page/block filesystems. */
#define AFIO_ALIGN 4096u

enum {
    SLOT_FREE = 0,
    SLOT_QUEUED,
    SLOT_READING,
    SLOT_READY,
    SLOT_HELD
};

struct afio {
    int fd;
    char *path;
    size_t buf_size; /* max user request */
    size_t buf_cap;  /* allocated per buffer: round_up(buf_size) + align */
    unsigned char *buf[AFIO_NBUFS];

    /* Per-slot state, protected by mu. */
    int state[AFIO_NBUFS];
    uint64_t seq[AFIO_NBUFS];
    uint64_t next_seq;
    uint64_t off[AFIO_NBUFS];
    size_t len[AFIO_NBUFS];
    uint64_t aligned_off[AFIO_NBUFS];
    size_t delta[AFIO_NBUFS];
    size_t aligned_len[AFIO_NBUFS];
    size_t got[AFIO_NBUFS];
    int slot_err[AFIO_NBUFS];
    /* step 4a zero-copy: caller-owned 4K-aligned destination (pread lands
     * directly in the cache slot); NULL = internal buffer. */
    void *dst[AFIO_NBUFS];

    pthread_mutex_t mu;
    /* Multiple workers may pread concurrently; fallback takes the write side
     * before replacing or closing the shared descriptor. */
    pthread_rwlock_t fd_mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    pthread_t th[8];
    int nio;          /* workers requested (FOLD8_IO_THREADS, clamped) */
    int n_started;    /* workers actually spawned */
    int shutdown;
    int cancel;
    atomic_int dropping; /* CAS guard: one worker swaps the fd at most once */

    atomic_int direct;
    atomic_int last_errno;
    uint64_t file_size;      /* fstat at open; valid when file_size_known */
    int file_size_known;
    char errmsg[160];

    atomic_uint_fast64_t n_bytes;
    atomic_uint_fast64_t n_reads;
    atomic_uint_fast64_t n_errors;
    atomic_uint_fast64_t n_fallbacks;
};

static void afio_set_errno(afio_t *a, int e) {
    atomic_store(&a->last_errno, e);
    errno = e;
}

/* Reopen the file without O_DIRECT after the filesystem rejected a direct
 * read. The write-side fd lock waits for every active pread before the old
 * descriptor is closed. With multiple IO threads exactly one worker may
 * perform the swap (CAS); losers retry the pread on the new fd. */
static int afio_drop_direct(afio_t *a) {
    pthread_rwlock_wrlock(&a->fd_mu);
    if (!atomic_load(&a->direct)) {
        pthread_rwlock_unlock(&a->fd_mu);
        return 0; /* already switched by another worker */
    }
    int nfd = open(a->path, O_RDONLY | O_CLOEXEC);
    if (nfd < 0) {
        pthread_rwlock_unlock(&a->fd_mu);
        return -1;
    }
    int old = a->fd;
    a->fd = nfd;
    atomic_store(&a->direct, 0);
    close(old);
    pthread_rwlock_unlock(&a->fd_mu);
    atomic_fetch_add(&a->n_fallbacks, 1);
    return 0;
}

static void *afio_worker(void *arg) {
    afio_t *a = (afio_t *)arg;
    pthread_mutex_lock(&a->mu);

    for (;;) {
        if (a->shutdown) break;

        int s = -1;
        for (int i = 0; i < AFIO_NBUFS; i++) {
            if (a->state[i] == SLOT_QUEUED &&
                (s < 0 || a->seq[i] < a->seq[s]))
                s = i;
        }
        if (s < 0) {
            pthread_cond_wait(&a->cv_work, &a->mu);
            continue;
        }
        if (a->cancel) {
            a->state[s] = SLOT_FREE;
            continue;
        }

        a->state[s] = SLOT_READING;
        const uint64_t aoff = a->aligned_off[s];
        const size_t alen = a->aligned_len[s];
        unsigned char *dstx = a->dst[s] ? (unsigned char *)a->dst[s]
                                        : (unsigned char *)a->buf[s];

        pthread_mutex_unlock(&a->mu);

        size_t got = 0;
        int err = 0;
        while (got < alen) {
            pthread_rwlock_rdlock(&a->fd_mu);
            int fd = a->fd;
            int direct = atomic_load_explicit(&a->direct, memory_order_relaxed);
            ssize_t r = pread(fd, dstx + got, alen - got, (off_t)(aoff + got));
            if (r < 0 && errno == EFAULT)
                r = pread_bounce(fd, dstx + got, alen - got, (off_t)(aoff + got));
            int read_errno = errno;
            pthread_rwlock_unlock(&a->fd_mu);

            if (r < 0) {
                if (read_errno == EINTR) continue;
                if (direct && (read_errno == EINVAL || read_errno == ENOTSUP)) {
                    if (afio_drop_direct(a) == 0) continue;
                    read_errno = errno;
                }
                err = read_errno;
                break;
            }
            if (r == 0) break; /* EOF / short read */
            if ((size_t)r > alen - got) { err = EIO; break; }
            got += (size_t)r;
        }

        pthread_mutex_lock(&a->mu);
        a->got[s] = got;
        a->slot_err[s] = err;
        if (a->cancel) {
            a->state[s] = SLOT_FREE;
        } else if (err) {
            a->state[s] = SLOT_READY;
            atomic_fetch_add(&a->n_errors, 1);
        } else {
            a->state[s] = SLOT_READY;
            atomic_fetch_add(&a->n_bytes, got);
            atomic_fetch_add(&a->n_reads, 1);
        }
        pthread_cond_broadcast(&a->cv_done);
    }

    pthread_mutex_unlock(&a->mu);
    return NULL;
}

afio_t *afio_open(const char *path, size_t buf_size, unsigned flags) {
    if (!path || buf_size == 0 || buf_size > SIZE_MAX - 2 * AFIO_ALIGN) {
        errno = EINVAL;
        return NULL;
    }

    int fd = -1;
    int direct = 0;
    int direct_tried = !(flags & AFIO_NO_DIRECT);
    if (direct_tried) {
        fd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd >= 0) direct = 1;
    }
    if (fd < 0) fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return NULL;

    afio_t *a = (afio_t *)calloc(1, sizeof(*a));
    if (!a) {
        close(fd);
        errno = ENOMEM;
        return NULL;
    }

    a->fd = fd;
    a->path = strdup(path);
    if (!a->path) {
        close(fd);
        free(a);
        errno = ENOMEM;
        return NULL;
    }
    {
        struct stat st;
        a->file_size_known = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) &&
                             st.st_size >= 0;
        if (a->file_size_known) {
            a->file_size = (uint64_t)st.st_size;
            if (st.st_size == 0) {
                /* procfs and sysfs can report a regular mode with st_size=0
                 * while pread returns data.  Probe an aligned block so a
                 * genuinely empty regular file still gets EOF rejection. */
                void *probe = NULL;
                if (posix_memalign(&probe, AFIO_ALIGN, AFIO_ALIGN) == 0) {
                    ssize_t n = pread(fd, probe, AFIO_ALIGN, 0);
                    if (n != 0) a->file_size_known = 0;
                    free(probe);
                } else {
                    a->file_size_known = 0;
                }
            }
        }
    }
    a->buf_size = buf_size;
    /* two pages of headroom: aligned_len = align4k((off&4095) + len) can
     * exceed align4k(buf_size) + 4096 by a page when len == buf_size and
     * off is unaligned (step-4a zero-copy hit this ~10/7070 times: EOVERFLOW
     * silently fell back to staging) */
    a->buf_cap = ((buf_size + AFIO_ALIGN - 1) & ~(size_t)(AFIO_ALIGN - 1)) +
                 2 * AFIO_ALIGN;

    for (int i = 0; i < AFIO_NBUFS; i++) {
        void *p = NULL;
        if (posix_memalign(&p, AFIO_ALIGN, a->buf_cap) != 0) {
            for (int j = 0; j < i; j++) free(a->buf[j]);
            close(fd);
            free(a->path);
            free(a);
            errno = ENOMEM;
            return NULL;
        }
        a->buf[i] = (unsigned char *)p;
        a->state[i] = SLOT_FREE;
    }

    pthread_mutex_init(&a->mu, NULL);
    pthread_rwlock_init(&a->fd_mu, NULL);
    pthread_cond_init(&a->cv_work, NULL);
    pthread_cond_init(&a->cv_done, NULL);
    atomic_init(&a->direct, direct);
    atomic_init(&a->last_errno, 0);
    atomic_init(&a->n_bytes, 0);
    atomic_init(&a->n_reads, 0);
    atomic_init(&a->n_errors, 0);
    atomic_init(&a->n_fallbacks, (direct_tried && !direct) ? 1 : 0);
    atomic_init(&a->dropping, 0);

    /* FOLD8_IO_THREADS: worker count (default 1 = historical behavior).
     * With lookahead staging (step 3/4c) one expert miss has three
     * outstanding slice reads; extra workers read them concurrently
     * (4a storage_diag: 256K-class O_DIRECT scales ~0.9-1.7 GB/s at w1
     * to ~2.5 GB/s at w4). */
    /* default 4 since 2026-12-19: with expert fan-out (all of a layer's
     * misses in flight) QD4 reads 2.6 GB/s vs 0.61 at QD1 (tools/ufs_probe) */
    const char *it = getenv("FOLD8_IO_THREADS");
    a->nio = it && *it ? atoi(it) : 4;
    if (a->nio < 1) a->nio = 1;
    if (a->nio > 8) a->nio = 8;

    int started = 0;
    for (; started < a->nio; started++) {
        if (pthread_create(&a->th[started], NULL, afio_worker, a) != 0) break;
    }
    if (started == 0) {
        pthread_cond_destroy(&a->cv_done);
        pthread_cond_destroy(&a->cv_work);
        pthread_rwlock_destroy(&a->fd_mu);
        pthread_mutex_destroy(&a->mu);
        for (int i = 0; i < AFIO_NBUFS; i++) free(a->buf[i]);
        close(fd);
        free(a->path);
        free(a);
        errno = EAGAIN;
        return NULL;
    }
    a->n_started = started;
    if (started < a->nio) a->nio = started; /* run with what we got */

    return a;
}

void afio_close(afio_t *a) {
    if (!a) return;
    pthread_mutex_lock(&a->mu);
    a->shutdown = 1;
    pthread_cond_broadcast(&a->cv_work);
    pthread_cond_broadcast(&a->cv_done);
    pthread_mutex_unlock(&a->mu);

    for (int i = 0; i < a->n_started; i++) pthread_join(a->th[i], NULL);

    pthread_rwlock_wrlock(&a->fd_mu);
    close(a->fd);
    a->fd = -1;
    pthread_rwlock_unlock(&a->fd_mu);
    for (int i = 0; i < AFIO_NBUFS; i++) free(a->buf[i]);
    pthread_cond_destroy(&a->cv_done);
    pthread_cond_destroy(&a->cv_work);
    pthread_rwlock_destroy(&a->fd_mu);
    pthread_mutex_destroy(&a->mu);
    free(a->path);
    free(a);
}

int afio_submit(afio_t *a, uint64_t off, size_t len) {
    return afio_submit_dst(a, off, len, NULL);
}

/* dst != NULL: pread lands directly in the caller's 4K-aligned buffer
 * (capacity aligned_len); afio_wait then returns dst + delta. dst must
 * stay valid until afio_release(slot). */
int afio_submit_dst(afio_t *a, uint64_t off, size_t len, void *dst) {
    if (!a || len == 0 || len > a->buf_size ||
        (dst && ((uintptr_t)dst & (AFIO_ALIGN - 1)))) {
        if (a) afio_set_errno(a, EINVAL);
        else errno = EINVAL;
        return -1;
    }

    pthread_mutex_lock(&a->mu);
    if (a->cancel) {
        pthread_mutex_unlock(&a->mu);
        afio_set_errno(a, ECANCELED);
        return -1;
    }

    int s = -1;
    for (int i = 0; i < AFIO_NBUFS; i++) {
        if (a->state[i] == SLOT_FREE) {
            s = i;
            break;
        }
    }
    if (s < 0) {
        pthread_mutex_unlock(&a->mu);
        afio_set_errno(a, EAGAIN);
        return -1;
    }

    const uint64_t aoff = off & ~(uint64_t)(AFIO_ALIGN - 1);
    const size_t delta = (size_t)(off - aoff);
    if (len > SIZE_MAX - delta) {
        pthread_mutex_unlock(&a->mu);
        afio_set_errno(a, EOVERFLOW);
        return -1;
    }
    const size_t need = delta + len;
    if (need > SIZE_MAX - (AFIO_ALIGN - 1)) {
        pthread_mutex_unlock(&a->mu);
        afio_set_errno(a, EOVERFLOW);
        return -1;
    }
    size_t alen = (need + AFIO_ALIGN - 1) & ~(size_t)(AFIO_ALIGN - 1);
    if (alen == 0 || alen - 1 > UINT64_MAX - aoff) {
        pthread_mutex_unlock(&a->mu);
        afio_set_errno(a, EOVERFLOW);
        return -1;
    }
    /* EOF clamp: align4k(pad+len) can round up to 4095 bytes past EOF for
     * slices ending near the file tail.  Clamp only the alignment padding;
     * never subtract from a file size when aoff is already past EOF. */
    if (a->file_size_known) {
        if (aoff > a->file_size) {
            pthread_mutex_unlock(&a->mu);
            afio_set_errno(a, EIO);
            return -1;
        }
        uint64_t avail = a->file_size - aoff;
        if (avail < (uint64_t)need) {
            pthread_mutex_unlock(&a->mu);
            afio_set_errno(a, EIO);
            return -1;
        }
        if ((uint64_t)alen > avail) alen = (size_t)avail;
    }
    uint64_t last = aoff + (uint64_t)alen - 1;
    off_t first_off = (off_t)aoff, last_off = (off_t)last;
    if (first_off < 0 || (uint64_t)first_off != aoff ||
        last_off < 0 || (uint64_t)last_off != last) {
        pthread_mutex_unlock(&a->mu);
        afio_set_errno(a, EOVERFLOW);
        return -1;
    }
    if (alen > a->buf_cap) {
        pthread_mutex_unlock(&a->mu);
        afio_set_errno(a, EOVERFLOW);
        return -1;
    }

    a->off[s] = off;
    a->len[s] = len;
    a->aligned_off[s] = aoff;
    a->delta[s] = delta;
    a->aligned_len[s] = alen;
    a->got[s] = 0;
    a->slot_err[s] = 0;
    a->dst[s] = dst;
    a->seq[s] = a->next_seq++;
    a->state[s] = SLOT_QUEUED;

    pthread_cond_signal(&a->cv_work); /* wake one idle IO worker */
    pthread_mutex_unlock(&a->mu);
    return s;
}

int afio_wait(afio_t *a, int *slot, void **buf, size_t *len) {
    if (!a) {
        errno = EINVAL;
        return -1;
    }

    pthread_mutex_lock(&a->mu);
    for (;;) {
        /* Strict submit order: the consumers (staging and zero-copy) pair
         * each wait with the slice submitted at the same index. With
         * multiple IO workers a later read can finish first, so return
         * only the lowest-seq *outstanding* slot, and block until it is
         * READY (HELD slots were already consumed and never block). */
        int best = -1;
        for (int i = 0; i < AFIO_NBUFS; i++) {
            if ((a->state[i] == SLOT_QUEUED || a->state[i] == SLOT_READING ||
                 a->state[i] == SLOT_READY) &&
                (best < 0 || a->seq[i] < a->seq[best]))
                best = i;
        }
        if (best >= 0 && a->state[best] == SLOT_READY) {
            const int err = a->slot_err[best];
            if (err) {
                a->state[best] = SLOT_FREE;
                pthread_mutex_unlock(&a->mu);
                afio_set_errno(a, err);
                return -1;
            }
            size_t avail = a->got[best] > a->delta[best]
                               ? a->got[best] - a->delta[best]
                               : 0;
            if (avail > a->len[best]) avail = a->len[best];
            a->state[best] = SLOT_HELD;
            if (slot) *slot = best;
            if (buf) *buf = (unsigned char *)(a->dst[best] ? a->dst[best]
                                                           : a->buf[best])
                          + a->delta[best];
            if (len) *len = avail;
            pthread_mutex_unlock(&a->mu);
            return 0;
        }

        if (a->cancel) {
            pthread_mutex_unlock(&a->mu);
            afio_set_errno(a, ECANCELED);
            return -1;
        }

        if (best < 0) {
            pthread_mutex_unlock(&a->mu);
            afio_set_errno(a, EAGAIN);
            return -1;
        }
        pthread_cond_wait(&a->cv_done, &a->mu);
    }
}

void afio_release(afio_t *a, int slot) {
    if (!a || slot < 0 || slot >= AFIO_NBUFS) return;
    pthread_mutex_lock(&a->mu);
    if (a->state[slot] == SLOT_HELD) {
        a->state[slot] = SLOT_FREE;
    }
    pthread_mutex_unlock(&a->mu);
}

void afio_cancel(afio_t *a) {
    if (!a) return;
    pthread_mutex_lock(&a->mu);
    a->cancel = 1;
    for (int i = 0; i < AFIO_NBUFS; i++) {
        if (a->state[i] == SLOT_QUEUED || a->state[i] == SLOT_READY)
            a->state[i] = SLOT_FREE;
    }
    pthread_cond_broadcast(&a->cv_work);
    pthread_cond_broadcast(&a->cv_done);
    pthread_mutex_unlock(&a->mu);
}

uint64_t afio_bytes_read(afio_t *a) {
    return a ? atomic_load(&a->n_bytes) : 0;
}

uint64_t afio_reads(afio_t *a) {
    return a ? atomic_load(&a->n_reads) : 0;
}

uint64_t afio_errors(afio_t *a) {
    return a ? atomic_load(&a->n_errors) : 0;
}

uint64_t afio_fallbacks(afio_t *a) {
    return a ? atomic_load(&a->n_fallbacks) : 0;
}

int afio_is_direct(afio_t *a) {
    return a ? atomic_load(&a->direct) : 0;
}

int afio_errno(afio_t *a) {
    return a ? atomic_load(&a->last_errno) : EINVAL;
}

const char *afio_strerror(afio_t *a) {
    if (!a) return "invalid argument";
    int e = atomic_load(&a->last_errno);
    if (!e) return "no error";
    char tmp[128];
    tmp[0] = '\0';
#if defined(_GNU_SOURCE) && !defined(__ANDROID__)
    const char *msg = strerror_r(e, tmp, sizeof(tmp));
#else
    if (strerror_r(e, tmp, sizeof(tmp)) != 0) snprintf(tmp, sizeof(tmp), "error %d", e);
    const char *msg = tmp;
#endif
    snprintf(a->errmsg, sizeof(a->errmsg), "%s (errno %d)", msg, e);
    return a->errmsg;
}
