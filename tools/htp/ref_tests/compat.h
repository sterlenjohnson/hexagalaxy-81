/* compat.h - Termux build shim for the hexagon-qwen4 reference engine.
 * Bionic has aligned_alloc at runtime (API 30+) but the Termux sysroot
 * headers may not declare it; route through posix_memalign (universally
 * available) instead. Force-include with: -include compat.h
 */
#pragma once
#include <stdlib.h>
#include <sys/types.h>

#ifndef Q4_COMPAT_ALIGNED_ALLOC
#define Q4_COMPAT_ALIGNED_ALLOC
static inline void *q4_aligned_alloc(size_t align, size_t size) {
    void *p = NULL;
    if (posix_memalign(&p, align, size) != 0) return NULL;
    return p;
}
#define aligned_alloc q4_aligned_alloc
#endif

/* Termux headers hide pthread_{set,get}affinity_np behind
 * __BIONIC_AVAILABILITY_GUARD(36) (Termux builds at the min SDK, not the
 * device's). The Fold 8 runs API 37, which exports both, so declare them
 * ourselves. Duplicate declarations are legal C. */
#include <pthread.h>
#include <sched.h>
#if defined(__BIONIC__)
int pthread_setaffinity_np(pthread_t, size_t, const cpu_set_t *);
int pthread_getaffinity_np(pthread_t, size_t, cpu_set_t *);
#endif
