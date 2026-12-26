/*
 * NPU batched-vs-per-row IQ1_S matvec bench for the Fold 8 HTP.
 *
 * Realistic expert/attention shapes (2048x512 and 512x2048) are timed three
 * ways on identical IQ1_S data:
 *   - CPU   : fused scalar dot_iq1_s (the ~1 us/row baseline the NPU must beat)
 *   - OLD   : skel method 4, ONE FastRPC invoke per row (the current npu.c path)
 *   - BATCH : skel method 7, ONE invoke computes every row (HVX dequant+dot)
 * and (when built) method 8 fused expert triple is reported separately.
 *
 * Reports ms/call, us/row, GOP/s (2*n_in*n_out FLOP) and a correctness check of
 * the batched result against the CPU reference.  Build/run: run_fastrpc_test.sh.
 */

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

#include "iq1s_grid.h"

#define QK_K 256
#define IQ1S_DELTA 0.125f

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

static uint16_t ld16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static float f32_from_bits(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t) (h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1f;
    uint32_t m = h & 0x3ff;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            m <<= 1;
            int shift = 0;
            while (!(m & 0x400)) { m <<= 1; shift++; }
            m &= 0x3ff;
            u = s | (uint32_t) (127 - 15 - shift) << 23 | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    return f32_from_bits(u);
}

/* CPU baseline: fused IQ1_S dequant+dot, identical semantics to src/quant.c. */
static float dot_iq1_s_cpu(const uint8_t *p, const float *x, uint32_t n) {
    float s = 0.0f;
    for (uint32_t b = 0; b < n / QK_K; b++, p += 50, x += QK_K) {
        const float d = fp16_to_f32(ld16(p));
        const uint8_t *qs = p + 2;
        const uint8_t *qh = p + 34;
        for (int ib = 0; ib < 8; ib++) {
            const uint16_t h = ld16(qh + 2 * ib);
            const float dl = d * (float) (2 * ((h >> 12) & 7) + 1);
            const float delta = (h & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 4; l++) {
                const unsigned idx =
                    (unsigned) qs[4 * ib + l] | (((h >> (3 * l)) & 7) << 8);
                const int8_t *grid = iq1s_grid_bytes[idx];
                const float *xp = x + ib * 32 + l * 8;
                for (int j = 0; j < 8; j++)
                    s += dl * ((float) grid[j] + delta) * xp[j];
            }
        }
    }
    return s;
}

/* mirrors src/qwen4.c silu_f() = x * sigmoid_f(x) */
static float silu_ref(float x) {
    float z = (x >= 0.0f) ? expf(-x) : expf(x);
    float sig = (x >= 0.0f) ? 1.0f / (1.0f + z) : z / (1.0f + z);
    return x * sig;
}

static uint16_t f32_to_fp16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    int e = (int) ((u >> 23) & 0xff) - 127 + 15;
    const uint32_t m = u & 0x7fffffu;
    if (e <= 0) return (uint16_t) s;
    if (e >= 31) return (uint16_t) (s | 0x7c00u);
    return (uint16_t) (s | ((uint32_t) e << 10) | (m >> 13));
}

static void build_iq1_s_block(uint8_t *p, int b) {
    const uint16_t dh = f32_to_fp16(0.03125f * (float) ((b % 7) + 1));
    p[0] = (uint8_t) (dh & 0xff);
    p[1] = (uint8_t) (dh >> 8);
    uint8_t *qs = p + 2;
    uint8_t *qh = p + 34;
    for (int ib = 0; ib < 8; ib++) {
        uint16_t h = 0;
        for (int l = 0; l < 4; l++) {
            const unsigned idx =
                (unsigned) ((b * 131 + ib * 29 + l * 73 + 17) & 2047);
            qs[4 * ib + l] = (uint8_t) (idx & 0xff);
            h |= (uint16_t) (((idx >> 8) & 7) << (3 * l));
        }
        h |= (uint16_t) (((b + ib) & 7) << 12);
        if ((b + ib) & 1) h |= 0x8000;
        qh[2 * ib] = (uint8_t) (h & 0xff);
        qh[2 * ib + 1] = (uint8_t) (h >> 8);
    }
}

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

struct rpc_unsigned_module { int domain; int enable; };

int main(void) {
    void *lib = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) { fprintf(stderr, "dlopen(libcdsprpc.so): %s\n", dlerror()); return 1; }
    int (*rsc)(uint32_t, void *, uint32_t) = dlsym(lib, "remote_session_control");
    int (*ropen)(const char *, uint64_t *) = dlsym(lib, "remote_handle64_open");
    int (*rclose)(uint64_t) = dlsym(lib, "remote_handle64_close");
    int (*rinv)(uint64_t, uint32_t, remote_arg *) = dlsym(lib, "remote_handle64_invoke");
    if (!rsc || !ropen || !rclose || !rinv) { fprintf(stderr, "missing symbols\n"); return 1; }

    struct rpc_unsigned_module um = { 3, 1 };
    if (rsc(2, &um, sizeof(um)) != 0) { fprintf(stderr, "unsigned PD enable failed\n"); return 1; }
    const char *uri =
        "file://libfold8_skel.so?fold8_iface_skel_handle_invoke"
        "&_modver=1.0&_dom=cdsp&_session=0";
    uint64_t handle = 0;
    if (ropen(uri, &handle) != 0 || handle == 0) { fprintf(stderr, "open failed\n"); return 1; }

    /* shapes: n_in x n_out (IQ1_S).  row_bytes = 50*(n_in/256). */
    struct { int n_in; int n_out; const char *name; } shapes[] = {
        { 512, 2048, "2048x512" },
        { 2048, 512, "512x2048" },
    };

    printf("%-10s %8s %8s | %10s %10s %10s | %10s %10s %10s | %s\n",
           "shape", "n_in", "n_out",
           "CPU ms", "CPU us/r", "CPU GOP/s",
           "OLD ms", "OLD us/r", "OLD GOP/s",
           "BATCH ms / us/r / GOP/s / mismatches");

    int all_ok = 1;
    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
        const int n_in = shapes[si].n_in;
        const int n_out = shapes[si].n_out;
        const size_t row_bytes = (size_t) (n_in / QK_K) * 50;
        const size_t wbytes = row_bytes * (size_t) n_out;

        uint8_t *w = (uint8_t *) malloc(wbytes);
        float *x = (float *) malloc(sizeof(float) * (size_t) n_in);
        float *yref = (float *) malloc(sizeof(float) * (size_t) n_out);
        float *ybatch = (float *) malloc(sizeof(float) * ((size_t) n_out + 2));
        float out4[2];
        if (!w || !x || !yref || !ybatch) { fprintf(stderr, "alloc failed\n"); return 1; }

        /* deterministic structured data */
        for (int r = 0; r < n_out; r++)
            for (int b = 0; b < n_in / QK_K; b++)
                build_iq1_s_block(w + (size_t) r * row_bytes + (size_t) b * 50, r * 8 + b);
        for (int i = 0; i < n_in; i++)
            x[i] = (float) ((i % 23) - 11) * 0.0625f + (float) (i % 7) * 0.001f;

        /* CPU reference (fused scalar, the ~1 us/row baseline).  Best-of-5 to
         * filter CPU frequency-scheduling noise on this device. */
        double t_cpu = 1e9;
        for (int rep = 0; rep < 5; rep++) {
            double t0 = now_sec();
            for (int r = 0; r < n_out; r++)
                yref[r] = dot_iq1_s_cpu(w + (size_t) r * row_bytes, x, (uint32_t) n_in);
            double dt = now_sec() - t0;
            if (dt < t_cpu) t_cpu = dt;
        }

        /* OLD: method 4, one invoke per row.  Best-of-3 full passes. */
        double t_old = 1e9;
        for (int rep = 0; rep < 3; rep++) {
            double t_old_pass = 0;
            for (int r = 0; r < n_out; r++) {
                remote_arg p4[3];
                p4[0].buf.pv = w + (size_t) r * row_bytes;
                p4[0].buf.nLen = row_bytes;
                p4[1].buf.pv = x;
                p4[1].buf.nLen = sizeof(float) * (size_t) n_in;
                p4[2].buf.pv = out4;
                p4[2].buf.nLen = sizeof(out4);
                double ta = now_sec();
                int rc4 = rinv(handle, MAKE_SC(4, 2, 1), p4);
                double tb = now_sec();
                if (rc4 != 0) fprintf(stderr, "method4 rc=0x%x\n", (unsigned) rc4);
                t_old_pass += tb - ta;
            }
            if (t_old_pass < t_old) t_old = t_old_pass;
        }

        /* BATCH: method 7, one invoke for all rows.  Best-of-5 (last result
         * kept for the correctness check below). */
        memset(ybatch, 0, sizeof(float) * ((size_t) n_out + 2));
        remote_arg p7[3];
        p7[0].buf.pv = w;
        p7[0].buf.nLen = wbytes;
        p7[1].buf.pv = x;
        p7[1].buf.nLen = sizeof(float) * (size_t) n_in;
        p7[2].buf.pv = ybatch;
        p7[2].buf.nLen = sizeof(float) * ((size_t) n_out + 2);
        double t_batch = 1e9;
        int rc7 = 0;
        for (int rep = 0; rep < 5; rep++) {
            double t0b = now_sec();
            rc7 = rinv(handle, MAKE_SC(7, 2, 1), p7);
            double dt = now_sec() - t0b;
            if (dt < t_batch) t_batch = dt;
        }

        /* correctness */
        int mism = 0;
        float maxerr = 0.0f;
        for (int r = 0; r < n_out; r++) {
            float diff = ybatch[r] - yref[r];
            if (diff < 0) diff = -diff;
            float mag = yref[r] < 0 ? -yref[r] : yref[r];
            if (mag < 1.0f) mag = 1.0f;
            if (diff > maxerr) maxerr = diff;
            if (diff > 1e-4f * mag) mism++;
        }
        int hdr_ok = ((int) ybatch[n_out] == n_in) && ((int) ybatch[n_out + 1] == n_out);

        const double flop = 2.0 * (double) n_in * (double) n_out;
        printf("%-10s %8d %8d | %10.3f %10.3f %10.2f | %10.3f %10.3f %10.2f | "
               "%8.3f ms %8.3f us/r %7.2f GOP/s  mm=%d/%d hdr=%d maxerr=%.2e rc7=0x%x\n",
               shapes[si].name, n_in, n_out,
               t_cpu * 1e3, t_cpu * 1e6 / n_out, flop / t_cpu / 1e9,
               t_old * 1e3, t_old * 1e6 / n_out, flop / t_old / 1e9,
               t_batch * 1e3, t_batch * 1e6 / n_out, flop / t_batch / 1e9,
               mism, n_out, hdr_ok, (double) maxerr, (unsigned) rc7);

        all_ok = all_ok && (rc7 == 0) && (mism == 0) && hdr_ok;

        free(w); free(x); free(yref); free(ybatch);
    }

    /* ---- method 8: fused expert triple (gate/up/silu/down) in ONE call ----
     * Compares the fused NPU call against the CPU doing the same three matmuls. */
    {
        const int n = 512, nff = 512;
        const size_t rb1 = (size_t) (n / QK_K) * 50;
        const size_t rb3 = (size_t) (nff / QK_K) * 50;
        uint8_t *W1 = (uint8_t *) malloc(rb1 * (size_t) nff);
        uint8_t *W2 = (uint8_t *) malloc(rb1 * (size_t) nff);
        uint8_t *W3 = (uint8_t *) malloc(rb3 * (size_t) n);
        float *x = (float *) malloc(sizeof(float) * (size_t) n);
        float *y = (float *) malloc(sizeof(float) * ((size_t) n + 2));
        float *hid = (float *) malloc(sizeof(float) * (size_t) nff);
        float *yref = (float *) malloc(sizeof(float) * (size_t) n);
        if (!W1 || !W2 || !W3 || !x || !y || !hid || !yref) {
            fprintf(stderr, "method8 alloc failed\n");
            return 1;
        }
        for (int r = 0; r < nff; r++)
            for (int b = 0; b < n / QK_K; b++) {
                build_iq1_s_block(W1 + (size_t) r * rb1 + (size_t) b * 50, r * 8 + b);
                build_iq1_s_block(W2 + (size_t) r * rb1 + (size_t) b * 50, r * 8 + b + 3);
            }
        for (int i = 0; i < n; i++)
            for (int b = 0; b < nff / QK_K; b++)
                build_iq1_s_block(W3 + (size_t) i * rb3 + (size_t) b * 50, i * 8 + b + 5);
        for (int i = 0; i < n; i++)
            x[i] = (float) ((i % 19) - 9) * 0.0625f + (float) (i % 3) * 0.01f;

        double t_cpu8 = 1e9;
        for (int rep = 0; rep < 5; rep++) {
            double t0 = now_sec();
            for (int r = 0; r < nff; r++) {
                float g = dot_iq1_s_cpu(W1 + (size_t) r * rb1, x, (uint32_t) n);
                float u = dot_iq1_s_cpu(W2 + (size_t) r * rb1, x, (uint32_t) n);
                hid[r] = silu_ref(g) * u;
            }
            for (int i = 0; i < n; i++)
                yref[i] = dot_iq1_s_cpu(W3 + (size_t) i * rb3, hid, (uint32_t) nff);
            double dt = now_sec() - t0;
            if (dt < t_cpu8) t_cpu8 = dt;
        }

        memset(y, 0, sizeof(float) * ((size_t) n + 2));
        remote_arg p8[5];
        p8[0].buf.pv = W1; p8[0].buf.nLen = rb1 * (size_t) nff;
        p8[1].buf.pv = W2; p8[1].buf.nLen = rb1 * (size_t) nff;
        p8[2].buf.pv = W3; p8[2].buf.nLen = rb3 * (size_t) n;
        p8[3].buf.pv = x;  p8[3].buf.nLen = sizeof(float) * (size_t) n;
        p8[4].buf.pv = y;  p8[4].buf.nLen = sizeof(float) * ((size_t) n + 2);
        double t_m8 = 1e9;
        int rc8 = 0;
        for (int rep = 0; rep < 5; rep++) {
            double t0 = now_sec();
            rc8 = rinv(handle, MAKE_SC(8, 4, 1), p8);
            double dt = now_sec() - t0;
            if (dt < t_m8) t_m8 = dt;
        }
        int mm8 = 0;
        float maxe8 = 0.0f;
        for (int i = 0; i < n; i++) {
            float d = y[i] - yref[i];
            if (d < 0) d = -d;
            if (d > maxe8) maxe8 = d;
            float mag = yref[i] < 0 ? -yref[i] : yref[i];
            if (mag < 1.0f) mag = 1.0f;
            if (d > 1e-3f * mag) mm8++;
        }
        int hdr8 = ((int) y[n] == n) && ((int) y[n + 1] == nff);
        printf("expert_fused n=%d nff=%d | CPU %.3f ms | NPU m8 %.3f ms "
               "(%.2f us/expert) | speedup %.2fx | mm=%d/%d hdr=%d maxerr=%.2e rc=0x%x\n",
               n, nff, t_cpu8 * 1e3, t_m8 * 1e3, t_m8 * 1e6,
               t_cpu8 / t_m8, mm8, n, hdr8, (double) maxe8, (unsigned) rc8);
        all_ok = all_ok && (rc8 == 0) && (mm8 == 0) && hdr8;
        free(W1); free(W2); free(W3); free(x); free(y); free(hid); free(yref);
    }

    (void) rclose(handle);
    if (!all_ok) { fprintf(stderr, "BENCH correctness FAILED\n"); return 1; }
    printf("BENCH PASS: batched method 7 matches CPU reference on all shapes\n");
    return 0;
}