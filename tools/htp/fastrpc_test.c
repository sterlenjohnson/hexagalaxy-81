/*
 * Host-side proof for the Fold 8 FastRPC/HAL path.
 *
 * - copies the vendor FastRPC libraries into app-private storage (see script)
 * - enables the unsigned module offload session
 * - opens libfold8_skel.so on CDSP domain 3 through the AIDL HAL
 * - invokes method 2, checking a weighted checksum computed on the DSP
 * - queries DSP capabilities via remote_handle_control(DSPRPC_GET_DSP_INFO)
 */

#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

#include "iq1s_grid.h"

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

static float f32_from_bits(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint16_t ld16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, 2);
    return v;
}

static float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t) (h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1f;
    uint32_t m = h & 0x3ff;
    uint32_t u;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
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

/* Only used with exactly representable test values. */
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

/* Local IQ1 decode references (mirror src/quant.c, no engine linkage). */
static void deq_iq1_s_ref(const uint8_t *p, float *y) {
    const float d = fp16_to_f32(ld16(p));
    const uint8_t *qs = p + 2;
    const uint8_t *qh = p + 34;
    for (int ib = 0; ib < 8; ib++) {
        const uint16_t h = ld16(qh + 2 * ib);
        const float dl = d * (float) (2 * ((h >> 12) & 7) + 1);
        const float delta = (h & 0x8000) ? -0.125f : 0.125f;
        for (int l = 0; l < 4; l++) {
            const unsigned idx =
                (unsigned) qs[4 * ib + l] | (((h >> (3 * l)) & 7) << 8);
            const int8_t *grid = iq1s_grid_bytes[idx];
            for (int j = 0; j < 8; j++)
                y[ib * 32 + l * 8 + j] = dl * ((float) grid[j] + delta);
        }
    }
}

static void deq_iq1_m_ref(const uint8_t *p, float *y) {
    const uint8_t *qs_base = p;
    const uint8_t *qh_base = p + 32;
    const uint8_t *scales = p + 48;
    uint16_t sc[4];
    for (int k = 0; k < 4; k++) sc[k] = ld16(scales + 2 * k);
    const uint16_t su = (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                                   ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    const float d = fp16_to_f32(su);
    for (int ib = 0; ib < 8; ib++) {
        const uint8_t *qs = qs_base + 4 * ib;
        const uint8_t *qh = qh_base + 2 * ib;
        const float dl1 =
            d * (float) (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 7) + 1);
        const float dl2 =
            d * (float) (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1);
        const unsigned idx[4] = {
            qs[0] | (((unsigned) qh[0] & 7) << 8),
            qs[1] | ((((unsigned) qh[0] >> 4) & 7) << 8),
            qs[2] | (((unsigned) qh[1] & 7) << 8),
            qs[3] | ((((unsigned) qh[1] >> 4) & 7) << 8),
        };
        const float delta[4] = {
            (qh[0] & 0x08) ? -0.125f : 0.125f,
            (qh[0] & 0x80) ? -0.125f : 0.125f,
            (qh[1] & 0x08) ? -0.125f : 0.125f,
            (qh[1] & 0x80) ? -0.125f : 0.125f,
        };
        for (int l = 0; l < 4; l++) {
            const float dl = (l < 2) ? dl1 : dl2;
            const int8_t *grid = iq1s_grid_bytes[idx[l]];
            for (int j = 0; j < 8; j++)
                y[ib * 32 + l * 8 + j] = dl * ((float) grid[j] + delta[l]);
        }
    }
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

static void build_iq1_m_block(uint8_t *p, int b) {
    uint8_t *qs = p;
    uint8_t *qh = p + 32;
    uint8_t *scales = p + 48;
    const uint16_t su = f32_to_fp16(0.015625f * (float) ((b % 7) + 1));
    uint16_t sc[4];
    for (int k = 0; k < 4; k++) sc[k] = (uint16_t) ((b * 97 + k * 53) & 0x0fff);
    sc[0] = (uint16_t) ((sc[0] & 0x0fff) | (su & 0xf000));
    sc[1] = (uint16_t) ((sc[1] & 0xf0ff) | (su & 0x0f00));
    sc[2] = (uint16_t) ((sc[2] & 0xff0f) | (su & 0x00f0));
    sc[3] = (uint16_t) ((sc[3] & 0x0fff) | (su & 0xf000));
    for (int k = 0; k < 4; k++) {
        scales[2 * k] = (uint8_t) (sc[k] & 0xff);
        scales[2 * k + 1] = (uint8_t) (sc[k] >> 8);
    }
    for (int ib = 0; ib < 8; ib++) {
        unsigned idx[4];
        for (int l = 0; l < 4; l++) {
            idx[l] = (unsigned) ((b * 313 + ib * 47 + l * 89 + 5) & 2047);
            qs[4 * ib + l] = (uint8_t) (idx[l] & 0xff);
        }
        qh[2 * ib] = (uint8_t) ((idx[0] >> 8) | (((idx[1] >> 8) & 7) << 4) |
                               (((b + ib) & 1) ? 0x08 : 0) |
                               (((b + ib) & 2) ? 0x80 : 0));
        qh[2 * ib + 1] = (uint8_t) ((idx[2] >> 8) | (((idx[3] >> 8) & 7) << 4) |
                                   (((b + ib) & 4) ? 0x08 : 0) |
                                   (((b + ib) & 8) ? 0x80 : 0));
    }
}

static float ref_dot_iq1_s(const uint8_t *w, const float *x, int nb) {
    float s = 0.0f;
    float y[256];
    for (int b = 0; b < nb; b++, w += 50, x += 256) {
        deq_iq1_s_ref(w, y);
        for (int i = 0; i < 256; i++) s += y[i] * x[i];
    }
    return s;
}

static float ref_dot_iq1_m(const uint8_t *w, const float *x, int nb) {
    float s = 0.0f;
    float y[256];
    for (int b = 0; b < nb; b++, w += 56, x += 256) {
        deq_iq1_m_ref(w, y);
        for (int i = 0; i < 256; i++) s += y[i] * x[i];
    }
    return s;
}

static void ref_rmsnorm(const float *x, const float *w, float *y,
                        int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    const float inv = 1.0f / __builtin_sqrtf(ss / (float) n + eps);
    for (int i = 0; i < n; i++) y[i] = x[i] * inv * w[i];
}

/* mirrors src/qwen4.c silu_f() = x * sigmoid_f(x) */
static float silu_ref(float x) {
    float z = (x >= 0.0f) ? expf(-x) : expf(x);
    float sig = (x >= 0.0f) ? 1.0f / (1.0f + z) : z / (1.0f + z);
    return x * sig;
}

static int close_enough(float a, float ref, float tol) {
    float diff = a - ref;
    if (diff < 0) diff = -diff;
    float mag = ref < 0 ? -ref : ref;
    if (mag < 1.0f) mag = 1.0f;
    return diff <= tol * mag;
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

struct rpc_unsigned_module {
    int domain;
    int enable;
};

struct rpc_process_type {
    int domain;
    int process_type;
};

struct remote_dsp_capability {
    uint32_t domain;
    uint32_t attribute_ID;
    uint32_t capability;
};

int main(void) {
    void *lib = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        fprintf(stderr, "dlopen(libcdsprpc.so): %s\n", dlerror());
        return 1;
    }

    int (*rsc)(uint32_t, void *, uint32_t) = dlsym(lib, "remote_session_control");
    int (*rctl)(uint32_t, void *, uint32_t) = dlsym(lib, "remote_handle_control");
    int (*ropen)(const char *, uint64_t *) = dlsym(lib, "remote_handle64_open");
    int (*rclose)(uint64_t) = dlsym(lib, "remote_handle64_close");
    int (*rinv)(uint64_t, uint32_t, remote_arg *) = dlsym(lib, "remote_handle64_invoke");

    if (!rsc || !rctl || !ropen || !rclose || !rinv) {
        fprintf(stderr, "missing libcdsprpc symbols\n");
        return 1;
    }

    struct rpc_unsigned_module um = { 3, 1 };
    int rc = rsc(2 /* DSPRPC_CONTROL_UNSIGNED_MODULE */, &um, sizeof(um));
    printf("unsigned_pd_enable rc=0x%x\n", (unsigned) rc);
    if (rc != 0) return 1;

    struct rpc_process_type pt = { 3, -1 };
    rc = rsc(10 /* FASTRPC_REMOTE_PROCESS_TYPE */, &pt, sizeof(pt));
    printf("process_type rc=0x%x type=%d (1=unsigned)\n", (unsigned) rc, pt.process_type);

    const char *uri =
        "file://libfold8_skel.so?fold8_iface_skel_handle_invoke"
        "&_modver=1.0&_dom=cdsp&_session=0";

    uint64_t handle = 0;
    rc = ropen(uri, &handle);
    printf("open rc=0x%x handle=0x%llx\n", (unsigned) rc,
           (unsigned long long) handle);
    if (rc != 0 || handle == 0) return 1;

    enum { N_IN = 1024 };
    int32_t *in = (int32_t *) malloc(sizeof(int32_t) * N_IN);
    int32_t out[16];
    if (!in) return 1;
    for (int i = 0; i < N_IN; i++) in[i] = (i % 11) - 5;
    memset(out, 0, sizeof(out));

    int32_t expected = 0;
    for (int i = 0; i < N_IN; i++) expected += in[i] * ((i % 7) + 1);

    remote_arg pra[2];
    pra[0].buf.pv = in;
    pra[0].buf.nLen = sizeof(int32_t) * N_IN;
    pra[1].buf.pv = out;
    pra[1].buf.nLen = sizeof(out);

    const uint32_t sc = MAKE_SC(2, 1, 1);
    double t0 = now_sec();
    rc = rinv(handle, sc, pra);
    double t_method2 = now_sec() - t0;
    printf("invoke rc=0x%x (%.3f ms)\n", (unsigned) rc, t_method2 * 1e3);
    printf("dsp_out acc=%d expected=%d n=%d sc=0x%x inbufs=%d outbufs=%d magic=0x%x\n",
           out[0], expected, out[1], (unsigned) out[2], out[3], out[4],
           (unsigned) out[5]);

    int ok = (rc == 0) && (out[0] == expected) && (out[1] == N_IN) &&
             ((uint32_t) out[2] == sc) && (out[3] == 1) && (out[4] == 1) &&
             ((uint32_t) out[5] == 0x464c4438u);

    /* int8 matrix-vector product: identical data/shape to the Adreno test */
    const int dn = 4096;
    const int drows = 256;
    signed char *ia = (signed char *) malloc((size_t) dn * (size_t) drows);
    signed char *ix = (signed char *) malloc((size_t) dn);
    int32_t *iy = (int32_t *) malloc(sizeof(int32_t) * (size_t) drows);
    int32_t *iyref = (int32_t *) malloc(sizeof(int32_t) * (size_t) drows);
    if (!ia || !ix || !iy || !iyref) return 1;
    for (int i = 0; i < dn * drows; i++) ia[i] = (signed char) ((i % 31) - 15);
    for (int i = 0; i < dn; i++) ix[i] = (signed char) ((i % 19) - 9);
    for (int i = 0; i < drows; i++) {
        int acc = 0;
        for (int j = 0; j < dn; j++) acc += (int) ia[(size_t) i * dn + j] * (int) ix[j];
        iyref[i] = acc;
    }
    t0 = now_sec();
    for (int i = 0; i < drows; i++) {
        int acc = 0;
        for (int j = 0; j < dn; j++) acc += (int) ia[(size_t) i * dn + j] * (int) ix[j];
        iyref[i] = acc;
    }
    double t_cpu_dot = now_sec() - t0;
    memset(iy, 0, sizeof(int32_t) * (size_t) drows);
    remote_arg dpra[3];
    dpra[0].buf.pv = ia;
    dpra[0].buf.nLen = (size_t) dn * (size_t) drows;
    dpra[1].buf.pv = ix;
    dpra[1].buf.nLen = (size_t) dn;
    dpra[2].buf.pv = iy;
    dpra[2].buf.nLen = sizeof(int32_t) * (size_t) drows;
    const uint32_t dsc = MAKE_SC(3, 2, 1);
    t0 = now_sec();
    int drc = rinv(handle, dsc, dpra);
    double t_dot = now_sec() - t0;
    int mismatches = 0;
    for (int i = 0; i < drows; i++) if (iy[i] != iyref[i]) mismatches++;
    printf("dot_i8 %dx%d rc=0x%x mismatches=%d/%d (npu %.3f ms, cpu %.3f ms)\n",
           drows, dn, (unsigned) drc, mismatches, drows, t_dot * 1e3, t_cpu_dot * 1e3);
    ok = ok && (drc == 0) && (mismatches == 0);
    free(ia);
    free(ix);
    free(iy);
    free(iyref);

    /* IQ1_S / IQ1_M dequant+dot and RMSNorm, all on the same handle. */
    enum { NB = 64, NQ = NB * 256, NRM = 2048 };
    uint8_t *wq = (uint8_t *) malloc((size_t) NB * 56);
    float *xa = (float *) malloc(sizeof(float) * NQ);
    float *rxa = (float *) malloc(sizeof(float) * NRM);
    float *rwa = (float *) malloc(sizeof(float) * NRM);
    float *rya = (float *) malloc(sizeof(float) * NRM);
    float *ryr = (float *) malloc(sizeof(float) * NRM);
    if (!wq || !xa || !rxa || !rwa || !rya || !ryr) return 1;

    for (int i = 0; i < NQ; i++)
        xa[i] = (float) ((i % 17) - 8) * 0.0625f + (float) (i % 5) * 0.001f;
    for (int i = 0; i < NRM; i++) {
        rxa[i] = (float) ((i % 23) - 11) * 0.09375f;
        rwa[i] = 1.0f + (float) (i % 7) * 0.01f;
    }
    static float eps_arg[32] __attribute__((aligned(128)));
    eps_arg[0] = 1e-6f;

    float dout[4];
    remote_arg qsp[3];
    qsp[0].buf.pv = wq;
    qsp[1].buf.pv = xa;
    qsp[2].buf.pv = dout;
    qsp[2].buf.nLen = sizeof(dout);

    for (int b = 0; b < NB; b++) build_iq1_s_block(wq + (size_t) b * 50, b);
    qsp[0].buf.nLen = (size_t) NB * 50;
    qsp[1].buf.nLen = sizeof(float) * NQ;
    memset(dout, 0, sizeof(dout));
    t0 = now_sec();
    int qrc = rinv(handle, MAKE_SC(4, 2, 1), qsp);
    double t_npu_iq1s = now_sec() - t0;
    t0 = now_sec();
    float qref = ref_dot_iq1_s(wq, xa, NB);
    double t_cpu_iq1s = now_sec() - t0;
    int qmm = close_enough(dout[0], qref, 1e-4f) ? 0 : 1;
    printf("iq1s_dot n=%d rc=0x%x npu=%.6f cpu=%.6f diff=%.3e mismatches=%d/1 (npu %.3f ms, cpu %.3f ms)\n",
           NQ, (unsigned) qrc, dout[0], qref, (double) (dout[0] - qref), qmm,
           t_npu_iq1s * 1e3, t_cpu_iq1s * 1e3);
    ok = ok && (qrc == 0) && (qmm == 0) && ((int) dout[1] == NQ);

    for (int b = 0; b < NB; b++) build_iq1_m_block(wq + (size_t) b * 56, b);
    qsp[0].buf.nLen = (size_t) NB * 56;
    memset(dout, 0, sizeof(dout));
    t0 = now_sec();
    qrc = rinv(handle, MAKE_SC(5, 2, 1), qsp);
    double t_npu_iq1m = now_sec() - t0;
    t0 = now_sec();
    qref = ref_dot_iq1_m(wq, xa, NB);
    double t_cpu_iq1m = now_sec() - t0;
    qmm = close_enough(dout[0], qref, 1e-4f) ? 0 : 1;
    printf("iq1m_dot n=%d rc=0x%x npu=%.6f cpu=%.6f diff=%.3e mismatches=%d/1 (npu %.3f ms, cpu %.3f ms)\n",
           NQ, (unsigned) qrc, dout[0], qref, (double) (dout[0] - qref), qmm,
           t_npu_iq1m * 1e3, t_cpu_iq1m * 1e3);
    ok = ok && (qrc == 0) && (qmm == 0) && ((int) dout[1] == NQ);

    remote_arg rp[4];
    rp[0].buf.pv = rxa;
    rp[0].buf.nLen = sizeof(float) * NRM;
    rp[1].buf.pv = rwa;
    rp[1].buf.nLen = sizeof(float) * NRM;
    rp[2].buf.pv = eps_arg;
    rp[2].buf.nLen = sizeof(float);
    rp[3].buf.pv = rya;
    rp[3].buf.nLen = sizeof(float) * NRM;
    memset(rya, 0, sizeof(float) * NRM);
    t0 = now_sec();
    int rrc = rinv(handle, MAKE_SC(6, 3, 1), rp);
    double t_npu_rms = now_sec() - t0;
    t0 = now_sec();
    ref_rmsnorm(rxa, rwa, ryr, NRM, eps_arg[0]);
    double t_cpu_rms = now_sec() - t0;
    int rmm = 0;
    float rmax = 0.0f;
    for (int i = 0; i < NRM; i++) {
        float diff = rya[i] - ryr[i];
        if (diff < 0) diff = -diff;
        if (diff > rmax) rmax = diff;
        if (!close_enough(rya[i], ryr[i], 1e-4f)) rmm++;
    }
    printf("rmsnorm n=%d rc=0x%x mismatches=%d/%d max_abs_err=%.3e (npu %.3f ms, cpu %.3f ms)\n",
           NRM, (unsigned) rrc, rmm, NRM, (double) rmax,
           t_npu_rms * 1e3, t_cpu_rms * 1e3);
    ok = ok && (rrc == 0) && (rmm == 0);

    free(wq);
    free(xa);
    free(rxa);
    free(rwa);
    free(rya);
    free(ryr);

    /* ---- method 7: batched IQ1_S matvec vs per-row reference ----
     * One invoke must compute every row.  Checked on structured and random
     * data against the host ref_dot_iq1_s(), plus the status header. */
    enum { M7_N = 512, M7_ROWS = 96 };
    const size_t m7_row_bytes = (size_t) (M7_N / 256) * 50; /* 100 */
    uint8_t *m7w = (uint8_t *) malloc(m7_row_bytes * M7_ROWS);
    float *m7x = (float *) malloc(sizeof(float) * M7_N);
    float *m7y = (float *) malloc(sizeof(float) * (M7_ROWS + 2));
    float *m7ref = (float *) malloc(sizeof(float) * M7_ROWS);
    if (!m7w || !m7x || !m7y || !m7ref) return 1;

    for (int pass = 0; pass < 2; pass++) {
        /* deterministic PRNG so a mismatch is reproducible */
        uint32_t rng = 0x1234567u;
        #define NEXT_RAND() (rng = rng * 1664525u + 1013904223u, (rng >> 8) & 0xffffffu)
        /* pass 0: structured, pass 1: random */
        for (int r = 0; r < M7_ROWS; r++) {
            for (int b = 0; b < M7_N / 256; b++) {
                uint8_t *dst = m7w + (size_t) r * m7_row_bytes + (size_t) b * 50;
                build_iq1_s_block(dst, r * 8 + b);
                if (pass == 1) {
                    /* keep the fp16 scale (bytes 0..1) valid; scramble only the
                     * qs/qh index bytes so every decoded value stays finite */
                    uint32_t s = NEXT_RAND();
                    for (int k = 2; k < 50; k++) {
                        s = NEXT_RAND();
                        dst[k] = (uint8_t) (dst[k] ^ (uint8_t) (s >> (((k & 3) * 8))));
                    }
                }
            }
        }
        for (int i = 0; i < M7_N; i++) {
            if (pass == 0) m7x[i] = (float) ((i % 17) - 8) * 0.0625f + (float) (i % 5) * 0.001f;
            else m7x[i] = ((float) (NEXT_RAND() & 0xffff) / 65535.0f - 0.5f) * 2.0f;
        }
        memset(m7y, 0, sizeof(float) * (M7_ROWS + 2));
        remote_arg m7p[3];
        m7p[0].buf.pv = m7w;
        m7p[0].buf.nLen = m7_row_bytes * M7_ROWS;
        m7p[1].buf.pv = m7x;
        m7p[1].buf.nLen = sizeof(float) * M7_N;
        m7p[2].buf.pv = m7y;
        m7p[2].buf.nLen = sizeof(float) * (M7_ROWS + 2);
        double t = now_sec();
        int m7rc = rinv(handle, MAKE_SC(7, 2, 1), m7p);
        double t7 = now_sec() - t;
        for (int r = 0; r < M7_ROWS; r++)
            m7ref[r] = ref_dot_iq1_s(m7w + (size_t) r * m7_row_bytes, m7x, M7_N / 256);
        int m7mm = 0;
        float m7max = 0.0f;
        for (int r = 0; r < M7_ROWS; r++) {
            float diff = m7y[r] - m7ref[r];
            if (diff < 0) diff = -diff;
            if (diff > m7max) m7max = diff;
            if (!close_enough(m7y[r], m7ref[r], 1e-4f)) m7mm++;
        }
        int hdr_ok = ((int) m7y[M7_ROWS] == M7_N) && ((int) m7y[M7_ROWS + 1] == M7_ROWS);
        printf("iq1s_batch %dx%d %s rc=0x%x mismatches=%d/%d max_abs_err=%.3e hdr=%d (npu %.3f ms, %.2f us/row)\n",
               M7_ROWS, M7_N, pass ? "rand" : "struct", (unsigned) m7rc, m7mm, M7_ROWS,
               (double) m7max, hdr_ok, t7 * 1e3, t7 * 1e6 / M7_ROWS);
        ok = ok && (m7rc == 0) && (m7mm == 0) && hdr_ok;
    }
    free(m7w);
    free(m7x);
    free(m7y);
    free(m7ref);

    /* ---- method 8: fused expert triple (gate/up/silu/down) in one call ----
     * n = nff = 512.  Reference: gate=dot(W1,x), up=dot(W2,x),
     * hidden=silu(gate)*up, y=dot(W3,hidden). */
    enum { M8_N = 512, M8_NFF = 512 };
    const size_t m8_rb1 = (size_t) (M8_N / 256) * 50;     /* 100 */
    const size_t m8_rb3 = (size_t) (M8_NFF / 256) * 50;   /* 100 */
    uint8_t *m8w1 = (uint8_t *) malloc(m8_rb1 * M8_NFF);
    uint8_t *m8w2 = (uint8_t *) malloc(m8_rb1 * M8_NFF);
    uint8_t *m8w3 = (uint8_t *) malloc(m8_rb3 * M8_N);
    float *m8x = (float *) malloc(sizeof(float) * M8_N);
    float *m8y = (float *) malloc(sizeof(float) * (M8_N + 2));
    float *m8hid = (float *) malloc(sizeof(float) * M8_NFF);
    float *m8yref = (float *) malloc(sizeof(float) * M8_N);
    if (!m8w1 || !m8w2 || !m8w3 || !m8x || !m8y || !m8hid || !m8yref) return 1;

    for (int r = 0; r < M8_NFF; r++) {
        for (int b = 0; b < M8_N / 256; b++) {
            build_iq1_s_block(m8w1 + (size_t) r * m8_rb1 + (size_t) b * 50, r * 8 + b);
            build_iq1_s_block(m8w2 + (size_t) r * m8_rb1 + (size_t) b * 50, r * 8 + b + 3);
        }
    }
    for (int i = 0; i < M8_N; i++)
        for (int b = 0; b < M8_NFF / 256; b++)
            build_iq1_s_block(m8w3 + (size_t) i * m8_rb3 + (size_t) b * 50, i * 8 + b + 5);
    for (int i = 0; i < M8_N; i++)
        m8x[i] = (float) ((i % 19) - 9) * 0.0625f + (float) (i % 3) * 0.01f;

    /* reference */
    for (int r = 0; r < M8_NFF; r++) {
        float g = ref_dot_iq1_s(m8w1 + (size_t) r * m8_rb1, m8x, M8_N / 256);
        float u = ref_dot_iq1_s(m8w2 + (size_t) r * m8_rb1, m8x, M8_N / 256);
        m8hid[r] = silu_ref(g) * u;
    }
    for (int i = 0; i < M8_N; i++)
        m8yref[i] = ref_dot_iq1_s(m8w3 + (size_t) i * m8_rb3, m8hid, M8_NFF / 256);

    memset(m8y, 0, sizeof(float) * (M8_N + 2));
    remote_arg m8p[5];
    m8p[0].buf.pv = m8w1;
    m8p[0].buf.nLen = m8_rb1 * M8_NFF;
    m8p[1].buf.pv = m8w2;
    m8p[1].buf.nLen = m8_rb1 * M8_NFF;
    m8p[2].buf.pv = m8w3;
    m8p[2].buf.nLen = m8_rb3 * M8_N;
    m8p[3].buf.pv = m8x;
    m8p[3].buf.nLen = sizeof(float) * M8_N;
    m8p[4].buf.pv = m8y;
    m8p[4].buf.nLen = sizeof(float) * (M8_N + 2);
    double t8 = now_sec();
    int m8rc = rinv(handle, MAKE_SC(8, 4, 1), m8p);
    t8 = now_sec() - t8;

    int m8mm = 0;
    float m8max = 0.0f;
    for (int i = 0; i < M8_N; i++) {
        float diff = m8y[i] - m8yref[i];
        if (diff < 0) diff = -diff;
        if (diff > m8max) m8max = diff;
        if (!close_enough(m8y[i], m8yref[i], 1e-3f)) m8mm++;
    }
    int m8hdr = ((int) m8y[M8_N] == M8_N) && ((int) m8y[M8_N + 1] == M8_NFF);
    printf("expert_fused n=%d nff=%d rc=0x%x mismatches=%d/%d max_abs_err=%.3e hdr=%d (npu %.3f ms)\n",
           M8_N, M8_NFF, (unsigned) m8rc, m8mm, M8_N, (double) m8max, m8hdr, t8 * 1e3);
    ok = ok && (m8rc == 0) && (m8mm == 0) && m8hdr;
    free(m8w1);
    free(m8w2);
    free(m8w3);
    free(m8x);
    free(m8y);
    free(m8hid);
    free(m8yref);

    /* ---- cost model: fixed dispatch vs per-byte copy (method 9, O(1) DSP) ----
     * Times invokes whose payload grows from ~1 KB to ~1 MB.  The DSP reads
     * only the first word, so the slope is FastRPC transport cost, not compute.
     * Device performance is thermally noisy, so each size is measured over
     * several rounds and the per-size minimum (best case, least contention)
     * is kept. */
    printf("cost_model (method 9 echo; payload -> best-case ms/invoke over rounds):\n");
    {
        static const size_t sizes[] = { 1024, 4096, 16384, 65536, 262144, 1048576 };
        static const int iters[] = { 300, 200, 100, 50, 20, 10 };
        enum { NSZ = 6, ROUNDS = 3 };
        int32_t *bufs[NSZ];
        double best[NSZ];
        for (int si = 0; si < NSZ; si++) {
            bufs[si] = (int32_t *) malloc(sizes[si]);
            best[si] = 1e9;
            if (!bufs[si]) { printf("  %8zu B  alloc failed\n", sizes[si]); continue; }
            for (size_t i = 0; i < sizes[si] / 4; i++)
                bufs[si][i] = (int32_t) (i % 997);
        }
        int32_t eo[8];
        for (int round = 0; round < ROUNDS; round++) {
            for (int si = 0; si < NSZ; si++) {
                if (!bufs[si]) continue;
                memset(eo, 0, sizeof(eo));
                remote_arg ep[2];
                ep[0].buf.pv = bufs[si];
                ep[0].buf.nLen = sizes[si];
                ep[1].buf.pv = eo;
                ep[1].buf.nLen = sizeof(eo);
                const uint32_t esc = MAKE_SC(9, 1, 1);
                (void) rinv(handle, esc, ep); /* warm up */
                for (int it = 0; it < iters[si]; it++) {
                    double t = now_sec();
                    (void) rinv(handle, esc, ep);
                    double dt = now_sec() - t;
                    if (dt < best[si]) best[si] = dt;
                }
            }
        }
        for (int si = 0; si < NSZ; si++) {
            if (!bufs[si]) continue;
            printf("  %8zu B  %7.4f ms  %6.3f us/KB\n",
                   sizes[si], best[si] * 1e3, best[si] * 1e6 / (double) (sizes[si] / 1024));
        }
        double db = (double) (sizes[NSZ - 1] - sizes[0]);
        double slope_sb = (best[NSZ - 1] - best[0]) / db;   /* seconds per byte */
        double fixed_ms = (best[0] - slope_sb * (double) sizes[0]) * 1e3;
        /* s/byte -> us/KB: *1e6(us/s)*1024(byte/KB)=*1.024e9.
         * s/byte -> MB/ms: (1/slope)(byte/s)/1e9. */
        printf("cost_model fit: fixed dispatch ~ %.3f ms, copy slope ~ %.3f us/KB "
               "(~ %.1f MB/ms)\n",
               fixed_ms, slope_sb * 1.024e9,
               slope_sb > 0 ? 1.0 / (slope_sb * 1e9) : 0.0);
        for (int si = 0; si < NSZ; si++) free(bufs[si]);
    }

    struct {
        uint32_t attr;
        const char *name;
    } attrs[] = {
        { 1, "UNSIGNED_PD_SUPPORT" },
        { 3, "HVX_SUPPORT_128B" },
        { 4, "VTCM_PAGE" },
        { 5, "VTCM_COUNT" },
        { 6, "ARCH_VER" },
        { 7, "HMX_SUPPORT_DEPTH" },
        { 8, "HMX_SUPPORT_SPATIAL" },
        { 10, "STATUS_NOTIFICATION_SUPPORT" },
        { 14, "DSP_IMAGE_CONFIG" },
    };
    for (size_t i = 0; i < sizeof(attrs) / sizeof(attrs[0]); i++) {
        struct remote_dsp_capability cap = { 3, attrs[i].attr, 0xdeadbeefu };
        int crc = rctl(2 /* DSPRPC_GET_DSP_INFO */, &cap, sizeof(cap));
        printf("cap %-30s rc=0x%x val=%u (0x%x)\n", attrs[i].name,
               (unsigned) crc, cap.capability, cap.capability);
    }

    int clrc = rclose(handle);
    printf("close rc=0x%x\n", (unsigned) clrc);
    free(in);
    if (!ok) {
        fprintf(stderr, "DSP checksum/method check FAILED\n");
        return 1;
    }
    printf("PASS: custom v79 skel executed on HTP v81 CDSP unsigned PD\n");
    return 0;
}
