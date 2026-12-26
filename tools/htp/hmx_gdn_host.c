/* Host test for the HMX gated-DeltaNet skel: random Q/K/V/Z/g/beta for one
 * GDN layer (16 k-heads, 32 v-heads, d=128, reference head map hk = hv/2),
 * NCALL calls of B tokens with the state fed back, vs an fp32 CPU reference
 * of the same recurrence as fold8's gdn_head. Then times the call. */
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { void *pv; size_t nLen; } rbuf;
typedef union { rbuf buf; uint64_t h64; } rarg;
struct rpc_unsigned_module { int domain; int enable; };
#define MAKE_SC(m, i, o) (((uint32_t)(m) << 24) | ((uint32_t)(i) << 16) | ((uint32_t)(o) << 8))

typedef struct {
    uint32_t op, seq, batch, base_va, q_off, k_off, v_off, z_off, s_off, meta_off,
             y_off, s_out_io_off, flags, head_range, qkv_io_off, z_io_off,
             conv_w_off, conv_s_off, conv_out_off;
    uint32_t pad[32 - 19];
} dn_cmd;
typedef struct { float g_step[128][32], beta[128][32], la_norm[128]; } dn_meta;

#define D 128
#define HV 32
#define HK 16
static uint16_t f2h(float f) { _Float16 h = (_Float16)f; uint16_t u; memcpy(&u, &h, 2); return u; }
static float h2f(uint16_t u) { _Float16 h; memcpy(&h, &u, 2); return (float)h; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static uint64_t rs = 88172645463325252ull;
static float urand(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (float)((rs >> 11) * (1.0 / 9007199254740992.0)); }
static float nrand(void) { float u = urand() + 1e-9f, v = urand(); return sqrtf(-2 * logf(u)) * cosf(6.2831853f * v); }

int main(int argc, char **argv) {
    int B = argc > 1 ? atoi(argv[1]) : 128, NCALL = argc > 2 ? atoi(argv[2]) : 4;
    int REPS = argc > 3 ? atoi(argv[3]) : 20;
    float gscale = argc > 4 ? atof(argv[4]) : 1.0f;
    if (B < 1 || B > 128) return 1;
    void *lib = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!lib) { fprintf(stderr, "no libcdsprpc\n"); return 1; }
    int (*rsc)(uint32_t, void *, uint32_t) = dlsym(lib, "remote_session_control");
    int (*ropen)(const char *, uint64_t *) = dlsym(lib, "remote_handle64_open");
    int (*rinv)(uint64_t, uint32_t, rarg *) = dlsym(lib, "remote_handle64_invoke");
    int (*rclose)(uint64_t) = dlsym(lib, "remote_handle64_close");
    void *(*ralloc)(int, uint32_t, int) = dlsym(lib, "rpcmem_alloc");
    struct rpc_unsigned_module um = { 3, 1 };
    if (rsc(2, &um, sizeof um)) { fprintf(stderr, "unsigned PD refused\n"); return 1; }
    uint64_t h = 0;
    int rc = ropen("file://libhmxgdn_skel.so?hmxgdn_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0", &h);
    if (rc || !h) { fprintf(stderr, "open rc=%d\n", rc); return 1; }

    uint32_t in[5] = { 0, 0, 0, 0, 0x484d5803u }, out[7] = { 0 };
    rarg a[4];
    a[0].buf.pv = in; a[0].buf.nLen = sizeof in; a[1].buf.pv = out; a[1].buf.nLen = sizeof out;
    rc = rinv(h, MAKE_SC(2, 1, 1), a);
    printf("init rc=%d threads=%u vtcm=%u pwr=%d hmx_mode=%#x\n", rc, out[0], out[1], (int)out[2], out[5]);
    if (rc || out[5] != 0x484d5803u) return 1;

    { uint32_t d[16] = {0}; a[0].buf.pv = d; a[0].buf.nLen = sizeof d;
      rc = rinv(h, MAKE_SC(6, 0, 1), a);
      printf("tile test rc=%d hvx=%d hmxlock=%d Y %04x %04x %04x %04x | 8191: %04x %04x sc=%08x ctx=%u\n",
             rc, (int)d[0], (int)d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8], d[9]); }
    { uint32_t d[16] = {0}; a[0].buf.pv = d; a[0].buf.nLen = sizeof d;
      rc = rinv(h, MAKE_SC(7, 0, 1), a);
      const char *nm[6] = {"x*x","x+x","qf32 x*x","qf32 x+x","max0","gt0?1:2"};
      printf("hvx check rc=%d (x = 1, -0.5):", rc);
      for (int k = 0; k < 6; k++) { float f0, f1; memcpy(&f0, &d[2*k], 4); memcpy(&f1, &d[2*k+1], 4);
        if (k == 99) printf(" %s=%d,%d", nm[k], (int)d[4], (int)d[5]); else printf(" %s=%g,%g", nm[k], f0, f1); }
      printf("\n"); if (getenv("HVX_ONLY")) return 0; }
    /* arena layout */
    size_t q_off = 0, k_off = q_off + (size_t)HK * B * D * 2, v_off = k_off + (size_t)HK * B * D * 2;
    size_t z_off = v_off + (size_t)HV * B * D * 2, s_off = z_off + (size_t)HV * B * D * 2;
    size_t m_off = s_off + (size_t)HV * D * D * 2, asz = m_off + sizeof(dn_meta);
    size_t y_bytes = (size_t)B * 4096 * 4, so_off = (y_bytes + 4095) & ~4095ul, osz = so_off + (1u << 20) + 4096;
    uint8_t *ar = ralloc(25, 1, (int)asz), *io = ralloc(25, 1, (int)osz);
    if (!ar || !io) return 1;
    uint16_t *Qh = (uint16_t *)(ar + q_off), *Kh = (uint16_t *)(ar + k_off), *Vh = (uint16_t *)(ar + v_off);
    uint16_t *Zh = (uint16_t *)(ar + z_off), *Sh = (uint16_t *)(ar + s_off);
    dn_meta *mt = (dn_meta *)(ar + m_off);
    const float qscale = 1.0f / sqrtf(D);

    float *S = calloc((size_t)HV * D * D, 4), *ynorm = malloc(D * 4), *nw = malloc(D * 4);
    for (int i = 0; i < D; i++) nw[i] = 1.0f + 0.1f * nrand();
    memset(Sh, 0, (size_t)HV * D * D * 2);
    double e2 = 0, r2 = 0, se2 = 0, sr2 = 0, emax = 0;
    float *q = malloc((size_t)B * HK * D * 4), *k = malloc((size_t)B * HK * D * 4);
    float *v = malloc((size_t)B * HV * D * 4), *z = malloc((size_t)B * HV * D * 4);
    float *g = malloc((size_t)B * HV * 4), *be = malloc((size_t)B * HV * 4);
    dn_cmd c; memset(&c, 0, sizeof c);
    c.op = 21; c.batch = (uint32_t)B; c.q_off = q_off; c.k_off = k_off; c.v_off = v_off; c.z_off = z_off;
    c.s_off = s_off; c.meta_off = m_off; c.y_off = 0; c.s_out_io_off = so_off; c.flags = 0x02; c.head_range = 0; c.conv_out_off = getenv("DBG_STOP") ? atoi(getenv("DBG_STOP")) : 0;
    uint32_t resp[16];
    for (int call = 0; call < NCALL; call++) {
        for (int t = 0; t < B; t++) {
            for (int hk = 0; hk < HK; hk++) {
                float *qp = q + ((size_t)t * HK + hk) * D, *kp = k + ((size_t)t * HK + hk) * D, nq = 0, nk = 0;
                for (int i = 0; i < D; i++) { qp[i] = nrand(); kp[i] = nrand(); nq += qp[i] * qp[i]; nk += kp[i] * kp[i]; }
                nq = 1 / sqrtf(nq); nk = 1 / sqrtf(nk);
                for (int i = 0; i < D; i++) { qp[i] *= nq; kp[i] *= nk;
                    Qh[((size_t)hk * B + t) * D + i] = f2h(qp[i] * qscale); Kh[((size_t)hk * B + t) * D + i] = f2h(kp[i]); }
            }
            for (int hv = 0; hv < HV; hv++) {
                for (int i = 0; i < D; i++) {
                    float vv = nrand(), zz = nrand();
                    v[((size_t)t * HV + hv) * D + i] = h2f(f2h(vv)); z[((size_t)t * HV + hv) * D + i] = h2f(f2h(zz));
                    Vh[((size_t)hv * B + t) * D + i] = f2h(vv); Zh[((size_t)hv * B + t) * D + i] = f2h(zz);
                }
                float a = nrand(), b = nrand();
                g[t * HV + hv] = -gscale * logf(1 + expf(a - 2.0f));   /* softplus-shaped log decay */
                be[t * HV + hv] = 1 / (1 + expf(-b));
                mt->g_step[t][hv] = g[t * HV + hv]; mt->beta[t][hv] = be[t * HV + hv];
            }
        }
        /* fp16-round q,k exactly as the DSP sees them for a fair reference */
        for (size_t i = 0; i < (size_t)B * HK * D; i++) { k[i] = h2f(f2h(k[i])); q[i] = h2f(f2h(q[i] * qscale)) / qscale; }
        for (int i = 0; i < D; i++) mt->la_norm[i] = nw[i];
        c.seq = call + 1;
        a[0].buf.pv = &c; a[0].buf.nLen = sizeof c; a[1].buf.pv = ar; a[1].buf.nLen = asz;
        a[2].buf.pv = io; a[2].buf.nLen = osz; a[3].buf.pv = resp; a[3].buf.nLen = sizeof resp;
        rc = rinv(h, MAKE_SC(5, 2, 2), a);
        if (call == 0) { printf("  K[0]=%08x f32 %g ", Kh[0], h2f(Kh[0])); printf("  dbg:"); for (int i = 4; i < 16; i++) printf(" %08x", resp[i]); printf("\n"); }
        if (rc || resp[0] != 1 || resp[1] != 0) { printf("call %d rc=%d ok=%u status=%d\n", call, rc, resp[0], (int)resp[1]); return 1; }
        /* CPU fp32 reference */
        const float *Y = (const float *)io;
        for (int t = 0; t < B; t++)
            for (int hv = 0; hv < HV; hv++) {
                int hk = hv >> 1;
                const float *qh = q + ((size_t)t * HK + hk) * D, *kh = k + ((size_t)t * HK + hk) * D;
                const float *vh = v + ((size_t)t * HV + hv) * D, *zh = z + ((size_t)t * HV + hv) * D;
                float *Sm = S + (size_t)hv * D * D, eg = expf(g[t * HV + hv]), bb = be[t * HV + hv], o[D];
                for (int r = 0; r < D; r++) {
                    float *Sr = Sm + (size_t)r * D, s = 0;
                    for (int i = 0; i < D; i++) { Sr[i] *= eg; s += Sr[i] * kh[i]; }
                    float dl = (vh[r] - s) * bb, oo = 0;
                    for (int i = 0; i < D; i++) { Sr[i] += dl * kh[i]; oo += Sr[i] * qh[i]; }
                    o[r] = oo * qscale;
                }
                float ss = 0; for (int r = 0; r < D; r++) ss += o[r] * o[r];
                float inv = 1 / sqrtf(ss / D + 1e-6f);
                for (int r = 0; r < D; r++) {
                    float ref = o[r] * inv * nw[r] / (1 + expf(-zh[r]));
                    float got = Y[(size_t)t * 4096 + hv * D + r], d = got - ref;
                    e2 += d * d; r2 += ref * ref; if (fabs(d) > emax) emax = fabs(d);
                }
            }
        const uint16_t *So = (const uint16_t *)(io + so_off);
        if (call == 0) { double ya = 0, sa = 0; for (int i = 0; i < B * 4096; i++) ya += fabs(Y[i]);
            for (int i = 0; i < HV * D * D; i++) sa += fabs(h2f(So[i]));
            printf("  mean|Y| %.4g  mean|S| %.4g  Y[0..3] %g %g %g %g\n", ya / (B * 4096), sa / (HV * D * D), Y[0], Y[1], Y[2], Y[3]); }
        se2 = sr2 = 0;
        for (size_t i = 0; i < (size_t)HV * D * D; i++) { float d = h2f(So[i]) - S[i]; se2 += d * d; sr2 += (double)S[i] * S[i]; }
        printf("call %d: dsp %u us | Y relRMS %.3e max %.3e | S relRMS %.3e\n", call, resp[2],
               sqrt(e2 / r2), emax, sqrt(se2 / sr2));
        memcpy(Sh, So, (size_t)HV * D * D * 2);   /* feed state back */
        e2 = r2 = 0; emax = 0;
    }
    const uint32_t *st = (const uint32_t *)(io + so_off + (1u << 20));
    printf("stage us (last call): s1 %u s2 %u s3 %u s4 %u s5 %u s6 %u s7 %u\n", st[0], st[1], st[2], st[3], st[4], st[5], st[6]);
    /* timing */
    double t0 = now(), dsp = 0;
    for (int r = 0; r < REPS; r++) { rinv(h, MAKE_SC(5, 2, 2), a); dsp += resp[2]; }
    double wall = (now() - t0) / REPS * 1e6;
    printf("B=%d: wall %.0f us/call (%.1f us/token), dsp %.0f us/call (%.1f us/token)\n",
           B, wall, wall / B, dsp / REPS, dsp / REPS / B);
    rclose(h);
    return 0;
}
