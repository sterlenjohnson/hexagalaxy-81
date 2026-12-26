#define _GNU_SOURCE
#include "npu.h"

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <errno.h>

/* FastRPC ABI types (same layout as the SDK's remote.h / fastrpc_test.c). */
typedef struct {
    void *pv;
    size_t nLen;
} remote_buf;

typedef union {
    remote_buf buf;
    uint32_t h;
} remote_arg;

#define MAKE_SC(method, inbufs, outbufs) \
    ((((uint32_t) (method)) & 0x1fu) << 24 | \
     (((uint32_t) (inbufs)) & 0xffu) << 16 | \
     (((uint32_t) (outbufs)) & 0xffu) << 8)

/* remote_session_control request ids and DSP domain used by the HTP skel. */
enum {
    DSPRPC_CONTROL_UNSIGNED_MODULE = 2,
    FASTRPC_REMOTE_PROCESS_TYPE = 10,
    CDSP_DOMAIN = 3,
};

struct rpc_unsigned_module {
    int domain;
    int enable;
};

struct rpc_process_type {
    int domain;
    int process_type;
};

typedef int (*rsc_fn)(uint32_t, void *, uint32_t);
typedef int (*rctl_fn)(uint32_t, void *, uint32_t);
typedef int (*ropen_fn)(const char *, uint64_t *);
typedef int (*rclose_fn)(uint64_t);
typedef int (*rinv_fn)(uint64_t, uint32_t, remote_arg *);

#define QK_K 256
#define IQ1S_BLOCK_BYTES 50

static struct {
    void *lib;
    rsc_fn session_control;
    rctl_fn handle_control;
    ropen_fn open;
    rclose_fn close;
    rinv_fn invoke;
    uint64_t handle;
    int requested;
    int ready;
    int failed;          /* init was attempted and failed */
    int fail_logged;
    int consec_fail;
    uint64_t calls;      /* successful NPU invokes */
    uint64_t fallbacks;  /* invokes that failed and were redone on the CPU */
    uint64_t budget_skips; /* rows left to the CPU because the budget ran out */
    double npu_sec;
    /* batched path (skel method 7): one invoke computes many rows */
    uint64_t batch_calls;
    uint64_t batch_rows;
    double batch_sec;
    /* fused expert path (skel method 8): one invoke per expert FFN */
    uint64_t fused_calls;
    double fused_sec;
} N;

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

int npu_requested(int flag) {
    const char *s = getenv("FOLD8_NPU");
    int env = s && *s && strcmp(s, "0") != 0;
    N.requested = N.requested || flag || env;
    return N.requested;
}

static int dir_has_lib(const char *dir) {
    char p[4200];
    if (!dir || !*dir) return 0;
    snprintf(p, sizeof(p), "%s/libcdsprpc.so", dir);
    return access(p, R_OK) == 0;
}

/* Private dir holding libcdsprpc.so + its HAL closure and libfold8_skel.so.
 * FOLD8_FASTRPC_LIB overrides; otherwise the repo's tools/htp/out/fastrpc_lib
 * is tried relative to the cwd and to the executable. */
static const char *fastrpc_lib_dir(void) {
    static char buf[4096];
    if (buf[0] && dir_has_lib(buf)) return buf;
    buf[0] = 0;
    const char *env = getenv("FOLD8_FASTRPC_LIB");
    if (env && *env) {
        if (dir_has_lib(env)) snprintf(buf, sizeof(buf), "%s", env);
        return buf[0] ? buf : NULL;
    }
    if (dir_has_lib("tools/htp/out/fastrpc_lib"))
        return "tools/htp/out/fastrpc_lib";
    char exe[4096];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n > 0) {
        exe[n] = 0;
        char *slash = strrchr(exe, '/');
        if (slash) {
            *slash = 0;
            snprintf(buf, sizeof(buf), "%s/tools/htp/out/fastrpc_lib", exe);
            if (dir_has_lib(buf)) return buf;
        }
    }
    return NULL;
}

static void prepend_env(const char *name, const char *dir) {
    const char *old = getenv(name);
    if (old && strstr(old, dir)) return;
    size_t n = strlen(dir) + (old && *old ? strlen(old) + 2 : 1);
    char *v = (char *) malloc(n);
    if (!v) return;
    if (old && *old) snprintf(v, n, "%s:%s", dir, old);
    else snprintf(v, n, "%s", dir);
    setenv(name, v, 1);
    free(v);
}

/* bionic snapshots LD_LIBRARY_PATH when the process starts, so setting it from
 * inside the process cannot fix the DT_NEEDED closure of libcdsprpc.so.  If the
 * private dir is not already on the search path, re-exec ourselves once with
 * the FastRPC environment exported (same env run_fastrpc_test.sh uses). */
void npu_prepare_env(int argc, char **argv) {
    const char *dir = fastrpc_lib_dir();
    if (!dir || getenv("FOLD8_NPU_REEXEC")) return;
    const char *ld = getenv("LD_LIBRARY_PATH");
    if (ld && strstr(ld, dir)) return;

    prepend_env("LD_LIBRARY_PATH", dir);
    prepend_env("ADSP_LIBRARY_PATH", dir);
    setenv("FOLD8_NPU_REEXEC", "1", 1);
    (void) argc;
    execv("/proc/self/exe", argv);
    fprintf(stderr, "npu: re-exec with FastRPC env failed: %s\n", strerror(errno));
}

static int load_symbols(void) {
    N.session_control = (rsc_fn) dlsym(N.lib, "remote_session_control");
    N.handle_control = (rctl_fn) dlsym(N.lib, "remote_handle_control");
    N.open = (ropen_fn) dlsym(N.lib, "remote_handle64_open");
    N.close = (rclose_fn) dlsym(N.lib, "remote_handle64_close");
    N.invoke = (rinv_fn) dlsym(N.lib, "remote_handle64_invoke");
    return (N.session_control && N.handle_control && N.open && N.close &&
            N.invoke) ? 0 : -1;
}

int npu_init(void) {
    if (N.ready) return 0;
    if (N.failed) return -1;
    N.requested = 1;

    const char *dir = fastrpc_lib_dir();
    if (!dir) {
        const char *env = getenv("FOLD8_FASTRPC_LIB");
        fprintf(stderr, "npu: FastRPC library dir not found (%s%s%s); expected "
                        "tools/htp/out/fastrpc_lib\n",
                env && *env ? "FOLD8_FASTRPC_LIB=" : "",
                env && *env ? env : "", env && *env ? " is invalid" : "");
        N.failed = 1;
        return -1;
    }
    /* Same environment the HTP test script exports: the private dir must be
     * first for the host libcdsprpc closure and for the DSP-side skel. */
    prepend_env("LD_LIBRARY_PATH", dir);
    prepend_env("ADSP_LIBRARY_PATH", dir);

    char path[4200];
    snprintf(path, sizeof(path), "%s/libcdsprpc.so", dir);
    N.lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!N.lib) {
        const char *err = dlerror();
        fprintf(stderr, "npu: dlopen(%s) failed: %s\n", path, err ? err : "unknown error");
        N.failed = 1;
        return -1;
    }
    if (load_symbols() != 0) {
        fprintf(stderr, "npu: libcdsprpc.so is missing FastRPC symbols\n");
        N.failed = 1;
        return -1;
    }

    struct rpc_unsigned_module um = { CDSP_DOMAIN, 1 };
    int rc = N.session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));
    if (rc != 0) {
        fprintf(stderr, "npu: unsigned PD enable failed rc=0x%x\n", (unsigned) rc);
        N.failed = 1;
        return -1;
    }
    struct rpc_process_type pt = { CDSP_DOMAIN, -1 };
    (void) N.session_control(FASTRPC_REMOTE_PROCESS_TYPE, &pt, sizeof(pt));

    const char *uri =
        "file://libfold8_skel.so?fold8_iface_skel_handle_invoke"
        "&_modver=1.0&_dom=cdsp&_session=0";
    rc = N.open(uri, &N.handle);
    if (rc != 0 || N.handle == 0) {
        fprintf(stderr, "npu: failed to open libfold8_skel.so on CDSP: rc=0x%x\n",
                (unsigned) rc);
        N.failed = 1;
        return -1;
    }

    N.ready = 1;
    atexit(npu_shutdown);
    atexit(npu_stats_print);
    fprintf(stderr, "npu: Hexagon NPU ready: libfold8_skel.so on CDSP domain %d "
                    "(unsigned PD), handle=0x%llx\n",
            CDSP_DOMAIN, (unsigned long long) N.handle);
    return 0;
}

int npu_available(void) { return N.ready; }

/* ---- rpcmem for the Tier-1 expert cache (no FastRPC session involved) ----
 * Same heap/flags as tools/htp/npu_int_bench.c (rpcmem_alloc(25, 1, size)),
 * which is proven on this device's CDSP. Never touches N: enabling rpcmem
 * does not make NPU compute available. */
static struct {
    void *lib;
    void *(*alloc)(int, uint32_t, int);
    void (*release)(void *);
    rsc_fn session_control;
    int ok, tried;
} R;

int npu_rpcmem_init(void) {
    if (R.ok) return 0;
    if (R.tried) return -1;
    R.tried = 1;
    const char *dir = fastrpc_lib_dir();
    if (!dir) {
        fprintf(stderr, "t1: FastRPC library dir not found; Tier-1 disabled\n");
        return -1;
    }
    prepend_env("LD_LIBRARY_PATH", dir);
    prepend_env("ADSP_LIBRARY_PATH", dir);
    char path[4200];
    snprintf(path, sizeof(path), "%s/libcdsprpc.so", dir);
    R.lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!R.lib) {
        const char *err = dlerror();
        fprintf(stderr, "t1: dlopen(%s) failed: %s; Tier-1 disabled\n",
                path, err ? err : "unknown error");
        return -1;
    }
    R.alloc = (void *(*)(int, uint32_t, int))dlsym(R.lib, "rpcmem_alloc");
    R.release = (void (*)(void *))dlsym(R.lib, "rpcmem_free");
    R.session_control = (rsc_fn)dlsym(R.lib, "remote_session_control");
    if (!R.alloc || !R.release) {
        fprintf(stderr, "t1: libcdsprpc.so lacks rpcmem symbols; Tier-1 disabled\n");
        return -1;
    }
    /* Best-effort unsigned-PD enable (npu_int_bench enables it before any
     * rpcmem_alloc; harmless when a session already did). */
    if (R.session_control) {
        struct rpc_unsigned_module um = { CDSP_DOMAIN, 1 };
        (void)R.session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));
    }
    void *t = R.alloc(25, 1, 4096);
    if (!t) {
        fprintf(stderr, "t1: rpcmem test alloc (4 KiB) failed; Tier-1 disabled\n");
        return -1;
    }
    R.release(t);
    R.ok = 1;
    fprintf(stderr, "t1: rpcmem ready (%s)\n", dir);
    return 0;
}

int npu_rpcmem_ok(void) { return R.ok; }

void *npu_rpcmem_alloc(size_t bytes) {
    if (!R.ok || bytes == 0 || bytes > 0x7fffffffu) return NULL;
    return R.alloc(25, 1, (int)bytes);
}

void npu_rpcmem_free(void *p) {
    if (R.ok && p) R.release(p);
}

void npu_shutdown(void) {
    if (N.handle && N.close) {
        (void) N.close(N.handle);
        N.handle = 0;
    }
    N.ready = 0;
}

static uint64_t npu_budget(void) {
    static uint64_t v = UINT64_MAX;
    static int set;
    if (!set) {
        const char *s = getenv("FOLD8_NPU_MAX_CALLS");
        /* Default: a small demonstration budget so --npu stays usable.  0
         * means unlimited (very slow: FastRPC dispatch dominates). */
        v = (s && *s) ? strtoull(s, NULL, 10) : 1024u;
        set = 1;
    }
    return v;
}

uint64_t npu_matvec_iq1_s(const void *w, uint64_t n_in, uint64_t n_out,
                         const float *x, float *y) {
    if (!N.ready || !w || !x || !y) return 0;
    if (n_in == 0 || n_in % QK_K != 0) return 0;
    const size_t row_bytes = (size_t) (n_in / QK_K) * IQ1S_BLOCK_BYTES;
    const uint8_t *rows = (const uint8_t *) w;
    const uint64_t budget = npu_budget();
    static float out[2] __attribute__((aligned(128)));
    uint64_t done = 0;

    for (; done < n_out; done++) {
        if (budget != 0 &&
            (N.calls + N.batch_calls + N.fused_calls) >= budget) {
            N.budget_skips += n_out - done;
            break;
        }
        remote_arg pra[3];
        pra[0].buf.pv = (void *) (rows + (size_t) done * row_bytes);
        pra[0].buf.nLen = row_bytes;
        pra[1].buf.pv = (void *) x;
        pra[1].buf.nLen = (size_t) n_in * sizeof(float);
        pra[2].buf.pv = out;
        pra[2].buf.nLen = sizeof(out);

        double t0 = now_sec();
        int rc = N.invoke(N.handle, MAKE_SC(4, 2, 1), pra);
        double dt = now_sec() - t0;

        if (rc != 0 || out[1] != (float) n_in) {
            N.fallbacks++;
            if (N.fail_logged++ == 0)
                fprintf(stderr, "npu: IQ1_S dot invoke failed (rc=0x%x, n=%u); "
                                "falling back to CPU for this op\n",
                        (unsigned) rc, (unsigned) out[1]);
            if (++N.consec_fail >= 16) {
                fprintf(stderr, "npu: disabling NPU after %d consecutive failures\n",
                        N.consec_fail);
                N.ready = 0;
            }
            break;
        }
        N.consec_fail = 0;
        y[done] = out[0];
        N.calls++;
        N.npu_sec += dt;
    }
    return done;
}

/* Batched IQ1_S matvec via skel method 7: ONE FastRPC invoke computes
 * y[0 .. done-1] = dot(W[row], x) for every row.  This amortizes the ~0.1 ms
 * dispatch overhead that makes the per-row npu_matvec_iq1_s() unusable for
 * large n_out.  Same budget / fallback / consecutive-fail semantics as the
 * per-row path: returns the number of rows completed (0 on failure, in which
 * case the caller must redo the whole op on the CPU).  The old function is kept
 * intact as the fallback. */
uint64_t npu_matvec_iq1_s_batch(const void *w, uint64_t n_in, uint64_t n_out,
                                const float *x, float *y) {
    if (!N.ready || !w || !x || !y) return 0;
    if (n_in == 0 || n_in % QK_K != 0 || n_out == 0) return 0;
    const size_t row_bytes = (size_t) (n_in / QK_K) * IQ1S_BLOCK_BYTES;
    const size_t wbytes = row_bytes * (size_t) n_out;

    const uint64_t budget = npu_budget();
    if (budget != 0 && (N.calls + N.batch_calls + N.fused_calls) >= budget) {
        N.budget_skips += n_out;
        return 0;
    }

    /* method 7 y-buffer protocol: n_out result floats + a 2-float status
     * header (yb[n_out] = n_in echo, yb[n_out+1] = rows computed). */
    float *yb = (float *) malloc((size_t) (n_out + 2) * sizeof(float));
    if (!yb) return 0;

    remote_arg pra[3];
    pra[0].buf.pv = (void *) w;
    pra[0].buf.nLen = wbytes;
    pra[1].buf.pv = (void *) x;
    pra[1].buf.nLen = (size_t) n_in * sizeof(float);
    pra[2].buf.pv = yb;
    pra[2].buf.nLen = (size_t) (n_out + 2) * sizeof(float);

    double t0 = now_sec();
    int rc = N.invoke(N.handle, MAKE_SC(7, 2, 1), pra);
    double dt = now_sec() - t0;

    uint64_t done = 0;
    if (rc == 0) {
        const int hdr_n = (int) yb[n_out];
        const int hdr_rows = (int) yb[n_out + 1];
        if (hdr_n == (int) n_in && hdr_rows > 0 && (uint64_t) hdr_rows <= n_out)
            done = (uint64_t) hdr_rows;
    }
    if (done == 0) {
        N.fallbacks++;
        if (N.fail_logged++ == 0)
            fprintf(stderr, "npu: batched IQ1_S invoke failed (rc=0x%x, n_out=%llu); "
                            "falling back to CPU for this op\n",
                    (unsigned) rc, (unsigned long long) n_out);
        if (++N.consec_fail >= 16) {
            fprintf(stderr, "npu: disabling NPU after %d consecutive failures\n",
                    N.consec_fail);
            N.ready = 0;
        }
        free(yb);
        return 0;
    }

    N.consec_fail = 0;
    memcpy(y, yb, (size_t) done * sizeof(float));
    N.batch_calls++;
    N.batch_rows += done;
    N.batch_sec += dt;
    free(yb);
    return done;
}

/* Fused IQ1_S expert triple via skel method 8: ONE invoke computes the whole
 * expert FFN (gate/up dots, silu*up, down dot) for one expert. Same
 * budget / fallback / consecutive-fail semantics as the batched path; returns
 * n on success, 0 on failure (the caller must redo the expert on the CPU). */
uint64_t npu_expert_fused_iq1_s(const void *gate_w, const void *up_w,
                                const void *down_w, const float *x,
                                uint64_t n, uint64_t nff, float *y) {
    static int dbg = 0; /* one-shot-per-path diagnostic, capped */
    if (!N.ready || !gate_w || !up_w || !down_w || !x || !y) {
        if (dbg++ < 2)
            fprintf(stderr, "[fused-dbg] npu early: ready=%d ptrs g=%p u=%p d=%p x=%p y=%p\n",
                    N.ready, gate_w, up_w, down_w, x, (void *) y);
        return 0;
    }
    if (n == 0 || n % QK_K != 0 || nff == 0 || nff % QK_K != 0) {
        if (dbg++ < 2)
            fprintf(stderr, "[fused-dbg] npu dims: n=%llu (%%256=%llu) nff=%llu (%%256=%llu)\n",
                    (unsigned long long) n, (unsigned long long) (n % QK_K),
                    (unsigned long long) nff, (unsigned long long) (nff % QK_K));
        return 0;
    }
    const size_t rb1 = (size_t) (n / QK_K) * IQ1S_BLOCK_BYTES;   /* gate/up row */
    const size_t rb3 = (size_t) (nff / QK_K) * IQ1S_BLOCK_BYTES; /* down row */
    const size_t w12_bytes = rb1 * (size_t) nff;
    const size_t w3_bytes = rb3 * (size_t) n;

    const uint64_t budget = npu_budget();
    if (budget != 0 && (N.calls + N.batch_calls + N.fused_calls) >= budget) {
        N.budget_skips += n;
        return 0;
    }

    /* method 8 y-buffer protocol: n result floats + a 2-float status header
     * (yb[n] = n echo, yb[n+1] = nff echo). */
    float *yb = (float *) malloc((size_t) (n + 2) * sizeof(float));
    if (!yb) return 0;

    remote_arg pra[5];
    pra[0].buf.pv = (void *) gate_w;
    pra[0].buf.nLen = w12_bytes;
    pra[1].buf.pv = (void *) up_w;
    pra[1].buf.nLen = w12_bytes;
    pra[2].buf.pv = (void *) down_w;
    pra[2].buf.nLen = w3_bytes;
    pra[3].buf.pv = (void *) x;
    pra[3].buf.nLen = (size_t) n * sizeof(float);
    pra[4].buf.pv = yb;
    pra[4].buf.nLen = (size_t) (n + 2) * sizeof(float);

    double t0 = now_sec();
    int rc = N.invoke(N.handle, MAKE_SC(8, 4, 1), pra);
    double dt = now_sec() - t0;

    if (rc != 0 || (int) yb[n] != (int) n || (int) yb[n + 1] != (int) nff) {
        N.fallbacks++;
        if (N.fail_logged++ == 0)
            fprintf(stderr, "npu: fused expert invoke failed (rc=0x%x, n=%llu, nff=%llu); "
                            "falling back to CPU for this expert\n",
                    (unsigned) rc, (unsigned long long) n, (unsigned long long) nff);
        if (++N.consec_fail >= 16) {
            fprintf(stderr, "npu: disabling NPU after %d consecutive failures\n",
                    N.consec_fail);
            N.ready = 0;
        }
        free(yb);
        return 0;
    }

    N.consec_fail = 0;
    memcpy(y, yb, (size_t) n * sizeof(float));
    N.fused_calls++;
    N.fused_sec += dt;
    free(yb);
    return n;
}

void npu_stats_print(void) {
    if (!N.requested) return;
    fprintf(stderr,
            "npu: method 4 (IQ1_S dot): %llu calls offloaded, %llu CPU fallbacks, "
            "%llu rows left on CPU by budget, %.3f s on NPU (%.3f ms/call)\n",
            (unsigned long long) N.calls, (unsigned long long) N.fallbacks,
            (unsigned long long) N.budget_skips, N.npu_sec,
            N.calls ? N.npu_sec * 1e3 / (double) N.calls : 0.0);
    if (N.batch_calls || N.batch_rows) {
        fprintf(stderr,
                "npu: method 7 (IQ1_S batch): %llu calls, %llu rows offloaded, "
                "%.3f s on NPU (%.3f us/row)\n",
                (unsigned long long) N.batch_calls,
                (unsigned long long) N.batch_rows, N.batch_sec,
                N.batch_rows ? N.batch_sec * 1e6 / (double) N.batch_rows : 0.0);
    }
    if (N.fused_calls) {
        fprintf(stderr,
                "npu: method 8 (fused expert): %llu calls, %.3f s on NPU "
                "(%.3f ms/call)\n",
                (unsigned long long) N.fused_calls, N.fused_sec,
                N.fused_sec * 1e3 / (double) N.fused_calls);
    }
}
