#pragma once
#include <stdint.h>
/* Parallel-for callback: process items [0, n) split statically across nt participants.
 * Usually each participant handles [n*tid/nt, n*(tid+1)/nt). */
typedef void (*pool_fn)(void *arg, int tid, int nt, int n);

typedef struct pool pool_t;

pool_t *pool_create(int nthreads);
void pool_destroy(pool_t *p);
int pool_size(pool_t *p);
void pool_run(pool_t *p, pool_fn fn, void *arg, int n);
/* Regime diagnostics: per-participant last observed CPU + migration count
 * (sampled at task boundaries when diagnostics are enabled). Diagnostics are
 * enabled by FOLD8_POOL_DIAG=1, or by FOLD8_Q4_TRACE=1 unless explicitly
 * overridden; otherwise the outputs remain zero.
 * max = array capacity; writes min(nt,32,max). */
void pool_cpu_info(pool_t *p, int *cpu_out, uint64_t *migr_out, int max);
uint64_t pool_stat_wall_ns(void);   /* FOLD8_POOL_STAT: caller wall inside pool_run */
