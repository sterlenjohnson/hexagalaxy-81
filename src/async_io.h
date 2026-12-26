#pragma once
/*
 * async_io.h - reusable double-buffered asynchronous file reads.
 *
 * Intended for streaming MoE expert slices / PLE rows from SSD: one buffer
 * can be consumed while the next read is already in flight.
 *
 *   int s0 = afio_submit(io, off0, len0);
 *   for (;;) {
 *       int s; void *p; size_t n;
 *       if (afio_wait(io, &s, &p, &n) != 0) break;
 *       if (have_more) afio_submit(io, next_off, next_len);  // prefetch
 *       consume(p, n);                                      // compute
 *       afio_release(io, s);
 *   }
 *
 * O_DIRECT is attempted first. If the filesystem rejects it (open() fails,
 * or pread() fails with EINVAL/ENOTSUP), the module transparently reopens
 * the file without O_DIRECT and continues with buffered pread(). Offsets and
 * lengths do not need to be aligned: requests are aligned internally and the
 * returned pointer skips the padding.
 */
#include <stddef.h>
#include <stdint.h>

typedef struct afio afio_t;

/* Number of buffers (and therefore maximum outstanding requests).
 * 4 since step 3 (4c): one expert miss submits gate+up+down (3 requests)
 * for lookahead staging, so 2 slots could never hold a full expert. */
#define AFIO_NBUFS 32

/* afio_open() flags */
#define AFIO_NO_DIRECT 0x1u /* force buffered pread(); skip O_DIRECT */

/* Queue a read into the INTERNAL buffer (afio_wait hands back the pointer). */
int afio_submit(afio_t *a, uint64_t off, size_t len);

/* step 4a zero-copy: queue a read that lands directly in the caller's
 * 4K-aligned buffer `dst` (caller guarantees capacity
 * align4k((off & 4095) + len)); afio_wait returns dst + (off & 4095).
 * dst must stay valid until afio_release(slot). */
int afio_submit_dst(afio_t *a, uint64_t off, size_t len, void *dst);

/*
 * Open `path`. buf_size is the maximum request length; each of the two
 * buffers is allocated with extra padding so arbitrary offsets/lengths can
 * be aligned for O_DIRECT. Returns NULL on failure (errno is set).
 */
afio_t *afio_open(const char *path, size_t buf_size, unsigned flags);

/* Wait for any in-flight read, stop the worker, and free everything.
 * Safe to call with NULL. */
void afio_close(afio_t *a);

/*
 * Queue a read of len bytes at off. Returns a slot number 0..AFIO_NBUFS-1
 * on success, or -1 if both slots are busy, len is 0, or len > buf_size.
 */
int afio_submit(afio_t *a, uint64_t off, size_t len);

/*
 * Wait for the oldest completed read. On success stores the slot, a pointer
 * to the data, and the delivered length (which may be short at EOF), then
 * returns 0. The buffer remains valid until afio_release(slot). On error
 * returns -1 and sets afio_errno()/afio_strerror().
 */
int afio_wait(afio_t *a, int *slot, void **buf, size_t *len);

/* Mark a slot returned by afio_wait() as reusable. */
void afio_release(afio_t *a, int slot);

/*
 * Discard queued and completed-but-unwaited reads. An in-flight pread()
 * cannot be interrupted; its result is discarded when it returns. Any
 * subsequent afio_wait() reports ECANCELED.
 */
void afio_cancel(afio_t *a);

/* Statistics. Bytes counts physical bytes read (including O_DIRECT
 * alignment padding); reads counts completed requests. */
uint64_t afio_bytes_read(afio_t *a);
uint64_t afio_reads(afio_t *a);
uint64_t afio_errors(afio_t *a);
uint64_t afio_fallbacks(afio_t *a); /* O_DIRECT -> buffered transitions */

/* 1 while O_DIRECT is in use, 0 for buffered pread(). */
int afio_is_direct(afio_t *a);

/* Last error (0 if none). afio_strerror() is not thread-safe. */
int afio_errno(afio_t *a);
const char *afio_strerror(afio_t *a);
