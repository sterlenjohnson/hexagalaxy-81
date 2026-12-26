/*
 * npu_int_bench.c - integer-only IQ1_S NPU kernel (skel method 10) vs
 * float-HVX method 7 vs CPU, at real expert shapes (2026-12-18).
 *
 * Correctness reference: the CPU int8 formula (src/quant.c
 * q4_dot_row_iq1_s_int8, scalar copy below) on identical quantized inputs ->
 * must match to f32 rounding. Fidelity vs the exact f32 dot is reported too
 * (that error is the activation-quantization cost, same as FOLD8_IQ1_INT8=1).
 *
 * Build/run: sh tools/htp/run_npu_int_bench.sh
 */
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "iq1s_grid.h"

#define QK_K 256
#define IQ1S_DELTA 0.125f

static double now_sec(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}
static uint16_t ld16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff, u;
    if (e == 0) {
        if (m == 0) u = s;
        else { m <<= 1; int sh = 0; while (!(m & 0x400)) { m <<= 1; sh++; } m &= 0x3ff;
               u = s | (uint32_t)(127 - 15 - sh) << 23 | (m << 13); }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + (127 - 15)) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4); return f;
}

static uint64_t rs = 0x2545F4914F6CDD1Dull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t) rs; }

/* random but valid IQ1_S block: d in a realistic fp16 range */
static void rand_block(uint8_t *p) {
    for (int i = 0; i < 50; i++) p[i] = (uint8_t) rnd();
    uint16_t h = (uint16_t)(0x1c00 + (rnd() & 0x07ff));   /* ~0.004 .. 0.008 */
    memcpy(p, &h, 2);
}

/* exact f32 reference (dequant semantics of src/quant.c) */
static double dot_ref(const uint8_t *p, const float *x, uint32_t n) {
    double s = 0;
    for (uint32_t b = 0; b < n / QK_K; b++, p += 50, x += QK_K) {
        float d = fp16_to_f32(ld16(p));
        const uint8_t *qs = p + 2, *qh = p + 34;
        for (int ib = 0; ib < 8; ib++) {
            uint16_t h = ld16(qh + 2 * ib);
            float dl = d * (float)(2 * ((h >> 12) & 7) + 1);
            float delta = (h & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 4; l++) {
                unsigned idx = (unsigned) qs[4 * ib + l] | (((h >> (3 * l)) & 7) << 8);
                for (int j = 0; j < 8; j++)
                    s += (double)(dl * ((float) iq1s_grid_bytes[idx][j] + delta)) * x[ib * 32 + l * 8 + j];
            }
        }
    }
    return s;
}

/* scalar copy of q4_quant_row_i8 + q4_block_sums_f32 (RNE rounding) */
static void quant_x(const float *x, int8_t *xq, float *sx, float *bs, int32_t *qsum, uint32_t n) {
    for (uint32_t b = 0; b < n / 32; b++) {
        const float *xb = x + b * 32;
        float amax = 0; for (int i = 0; i < 32; i++) { float a = fabsf(xb[i]); if (a > amax) amax = a; }
        float s = amax / 127.0f, is = s > 0 ? 1.0f / s : 0.0f;
        sx[b] = s;
        int32_t qs = 0; float sum = 0;
        for (int i = 0; i < 32; i++) {
            long q = lrintf(xb[i] * is); if (q > 127) q = 127; if (q < -127) q = -127;
            xq[b * 32 + i] = (int8_t) q; qs += (int32_t) q; sum += xb[i];
        }
        bs[b] = sum; qsum[b] = qs;
    }
}

/* CPU int8 reference - same formula/order as q4_dot_row_iq1_s_int8 */
static float dot_int_cpu(const uint8_t *p, const int8_t *xq, const float *sx, const float *bs, uint32_t n) {
    float s = 0;
    for (uint32_t b = 0; b < n / QK_K; b++, p += 50, xq += QK_K, sx += 8, bs += 8) {
        float d = fp16_to_f32(ld16(p));
        const uint8_t *qs = p + 2, *qh = p + 34;
        for (int ib = 0; ib < 8; ib++) {
            uint16_t h = ld16(qh + 2 * ib);
            float dl = d * (float)(2 * ((h >> 12) & 7) + 1);
            float delta = (h & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
            int32_t acc = 0;
            for (int l = 0; l < 4; l++) {
                unsigned idx = (unsigned) qs[4 * ib + l] | (((h >> (3 * l)) & 7) << 8);
                for (int j = 0; j < 8; j++) acc += iq1s_grid_bytes[idx][j] * xq[ib * 32 + l * 8 + j];
            }
            s += (float) acc * (dl * sx[ib]);
            s += dl * delta * bs[ib];
        }
    }
    return s;
}

typedef struct { void *pv; size_t nLen; } remote_buf;
typedef union { remote_buf buf; uint32_t h; } remote_arg;
#define MAKE_SC(m, i, o) ((((uint32_t)(m)) & 0x1fu) << 24 | (((uint32_t)(i)) & 0xffu) << 16 | (((uint32_t)(o)) & 0xffu) << 8)
struct rpc_unsigned_module { int domain; int enable; };

int main(void) {
    void *lib = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    int (*rsc)(uint32_t, void *, uint32_t) = dlsym(lib, "remote_session_control");
    int (*ropen)(const char *, uint64_t *) = dlsym(lib, "remote_handle64_open");
    int (*rclose)(uint64_t) = dlsym(lib, "remote_handle64_close");
    int (*rinv)(uint64_t, uint32_t, remote_arg *) = dlsym(lib, "remote_handle64_invoke");
    void *(*rpcmem_alloc)(int, uint32_t, int) = dlsym(lib, "rpcmem_alloc");
    void (*rpcmem_free)(void *) = dlsym(lib, "rpcmem_free");
    if (!rsc || !ropen || !rclose || !rinv) { fprintf(stderr, "missing symbols\n"); return 1; }
    struct rpc_unsigned_module um = { 3, 1 };
    if (rsc(2, &um, sizeof um) != 0) { fprintf(stderr, "unsigned PD enable failed\n"); return 1; }
    uint64_t hd = 0;
    if (ropen("file://libfold8_skel.so?fold8_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0", &hd) || !hd) {
        fprintf(stderr, "open failed\n"); return 1;
    }

    const uint32_t n = 2048;                      /* IQ1_S gate/up: n_in 2048 */
    const uint32_t rows_list[] = { 512, 1024, 8192 }; /* 1 matvec, gate+up, 8 experts' gate+up */
    const size_t rb = (n / QK_K) * 50;
    int ok = 1;
    printf("IQ1_S n_in=%u | CPU = 1 ARM thread scalar int8 ref | times best-of-5\n", n);
    printf("%6s | %9s %8s | %9s %8s | %9s %8s | %9s %8s %3s %6s | %s\n", "rows", "CPU ms", "us/row",
           "m7 ms", "us/row", "m10x1 ms", "us/row", "m10xN ms", "us/row", "N", "rpcmem", "m10 vs int-ref / vs f32");
    for (size_t k = 0; k < sizeof rows_list / sizeof *rows_list; k++) {
        uint32_t rows = rows_list[k];
        size_t wb = rb * rows;
        /* rpcmem (ION, zero-copy) when available, else heap */
        int use_rpc = rpcmem_alloc != NULL;
        uint8_t *w = use_rpc ? rpcmem_alloc(25, 1, (int) wb) : NULL;
        if (!w) { use_rpc = 0; w = malloc(wb); }
        float *x = malloc(n * 4), *yi = malloc(rows * 4), *y7 = malloc((rows + 2) * 4), *y10 = malloc((rows + 2) * 4);
        int8_t *xq = malloc(n);
        float *meta = malloc((n / 32) * 12);
        float *sx = meta, *bs = meta + n / 32; int32_t *qsum = (int32_t *)(bs + n / 32);
        for (size_t i = 0; i < wb / 50; i++) rand_block(w + i * 50);
        for (uint32_t i = 0; i < n; i++) {             /* heavy-ish tails like real acts */
            float g = ((rnd() & 0xffff) / 65536.0f - 0.5f) * 2.0f;
            x[i] = (rnd() % 64 == 0) ? g * 8.0f : g;
        }
        quant_x(x, xq, sx, bs, qsum, n);

        double tc = 1e9;
        for (int r = 0; r < 5; r++) {
            double t0 = now_sec();
            for (uint32_t o = 0; o < rows; o++) yi[o] = dot_int_cpu(w + o * rb, xq, sx, bs, n);
            double dt = now_sec() - t0; if (dt < tc) tc = dt;
        }
        remote_arg a7[3] = { {{ w, wb }}, {{ x, n * 4 }}, {{ y7, (rows + 2) * 4 }} };
        double t7 = 1e9; int rc7 = 0;
        for (int r = 0; r < 5; r++) { double t0 = now_sec(); rc7 = rinv(hd, MAKE_SC(7, 2, 1), a7);
            double dt = now_sec() - t0; if (dt < t7) t7 = dt; }
        uint32_t nt1 = 1, nt6 = 6;
        remote_arg a1[5] = { {{ w, wb }}, {{ xq, n }}, {{ meta, (n / 32) * 12 }}, {{ &nt1, 4 }}, {{ y10, (rows + 2) * 4 }} };
        double t1 = 1e9; int rc1 = 0;
        for (int r = 0; r < 5; r++) { double t0 = now_sec(); rc1 = rinv(hd, MAKE_SC(10, 4, 1), a1);
            double dt = now_sec() - t0; if (dt < t1) t1 = dt; }
        remote_arg a10[5] = { {{ w, wb }}, {{ xq, n }}, {{ meta, (n / 32) * 12 }}, {{ &nt6, 4 }}, {{ y10, (rows + 2) * 4 }} };
        double t10 = 1e9; int rc10 = rc1;
        memset(y10, 0, (rows + 2) * 4);
        for (int r = 0; r < 5; r++) { double t0 = now_sec(); int rc = rinv(hd, MAKE_SC(10, 4, 1), a10);
            if (rc) rc10 = rc; double dt = now_sec() - t0; if (dt < t10) t10 = dt; }
        int nt_used = (int)(y10[rows + 1] / 100000.0f);

        double emax_i = 0, num = 0, den = 0, d7 = 0;
        int zeros7 = 0;
        for (uint32_t o = 0; o < rows; o++) {
            double ref = dot_ref(w + o * rb, x, n);
            double ei = fabs(y10[o] - yi[o]) / (fabs(yi[o]) + 1e-3);
            if (ei > emax_i) emax_i = ei;
            num += (y10[o] - ref) * (y10[o] - ref); den += ref * ref;
            d7 += (y7[o] - ref) * (y7[o] - ref);
            if (y7[o] == 0.0f) zeros7++;
        }
        int hdr = (uint32_t) y10[rows] == n && ((uint32_t) y10[rows + 1]) % 100000u == rows;
        int pass = rc10 == 0 && hdr && emax_i < 1e-3;  /* 2-chain f32 reorder vs the 1-chain CPU ref */
        ok &= pass;
        printf("%6u | %9.3f %8.3f | %9.3f %8.3f | %9.3f %8.3f | %9.3f %8.3f %3d %6s | relmax %.1e, rel-L2 vs f32 %.2e  [m7 rel-L2 %.2e, zeros %d]  rc7=%#x rc10=%#x %s\n",
               rows, tc * 1e3, tc * 1e6 / rows, t7 * 1e3, t7 * 1e6 / rows, t1 * 1e3, t1 * 1e6 / rows, t10 * 1e3, t10 * 1e6 / rows, nt_used,
               use_rpc ? "yes" : "no", emax_i, sqrt(num / den), sqrt(d7 / den), zeros7, rc7, rc10,
               pass ? "PASS" : "FAIL");
        if (use_rpc) rpcmem_free(w); else free(w);
        free(x); free(yi); free(y7); free(y10); free(xq); free(meta);
    }
    rclose(hd);
    printf(ok ? "NPU INT PASS\n" : "NPU INT FAIL\n");
    return !ok;
}
