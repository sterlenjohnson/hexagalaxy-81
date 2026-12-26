/* test_pool.c - pool dispatch correctness with diagnostics on and off.
 * Build: clang -O3 -pthread -Isrc -Wall -Wextra \
 *          tools/test_pool.c src/pool.c -o tools/test_pool
 */
#define _POSIX_C_SOURCE 200809L
#include "pool.h"
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    int n;
    int *out;
} test_arg;

static void work(void *v, int tid, int nt, int n) {
    test_arg *a = v;
    for (int i = tid; i < n; i += nt) a->out[i]++;
}

static void set_mode(const char *name, const char *value) {
    if (value) setenv(name, value, 1);
    else unsetenv(name);
}

static int run_mode(const char *pool_diag, const char *trace) {
    set_mode("FOLD8_POOL_DIAG", pool_diag);
    set_mode("FOLD8_Q4_TRACE", trace);
    pool_t *p = pool_create(4);
    if (!p) return 2;
    const int n = 10007;
    const int rounds = 1000;
    int *out = calloc((size_t)n, sizeof *out);
    if (!out) { pool_destroy(p); return 2; }
    test_arg a = { n, out };
    for (int r = 0; r < rounds; r++) pool_run(p, work, &a, n);
    int bad = 0;
    for (int i = 0; i < n; i++) if (out[i] != rounds) bad++;
    int cpu[32] = {0};
    uint64_t migr[32] = {0};
    pool_cpu_info(p, cpu, migr, 32);
    printf("pool_diag=%s trace=%s: %s cpu0=%d migr0=%llu\n",
           pool_diag ? pool_diag : "default", trace ? trace : "default",
           bad ? "FAIL" : "ok", cpu[0], (unsigned long long)migr[0]);
    free(out);
    pool_destroy(p);
    return bad != 0;
}

int main(void) {
    int bad = 0;
    bad |= run_mode(NULL, NULL);       /* default off */
    bad |= run_mode("0", "1");         /* explicit off overrides trace */
    bad |= run_mode("1", NULL);        /* explicit on */
    bad |= run_mode(NULL, "1");        /* trace enables diagnostics */
    if (!bad) puts("PASS: pool dispatch and diagnostic modes");
    return bad;
}
