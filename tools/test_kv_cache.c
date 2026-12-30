#include "../src/kv_cache.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HEAD_DIM KV_CACHE_QWEN4_HEAD_DIM
#define KV_HEADS KV_CACHE_QWEN4_KV_HEADS
#define VEC (HEAD_DIM * KV_HEADS)
#define N_CTX 256
#define RING_CTX 8
#define RING_POS 40

static int failures;

#define CHECK(cond, ...)                                 \
    do {                                                 \
        if (!(cond)) {                                   \
            failures++;                                  \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);   \
            printf(__VA_ARGS__);                         \
            printf("\n");                                \
        }                                                \
    } while (0)

/* ---------------------------------------------------------------- */
/* Deterministic RNG and reference data                              */
/* ---------------------------------------------------------------- */

static uint64_t rng_state = 0x123456789abcdef0ULL;

static uint32_t rnd(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return (uint32_t)(x >> 32);
}

static float rnd_sym(void) {
    return (float)((double)(rnd() >> 8) / 8388608.0 - 1.0); /* [-1, 1) */
}

/* Amplitudes span several orders of magnitude; occasional large outliers
 * exercise clamping and per-group scale selection. */
static float gen_val(int p, int h, int i) {
    static const float amps[6] = {0.003f, 0.03f, 0.3f, 3.0f, 30.0f, 1.0f};
    float amp = amps[(h * 2 + p + i / 64) % 6];
    float v = rnd_sym() * amp;
    if ((rnd() & 63u) == 0) v += rnd_sym() * 100.0f;
    return v;
}

static int is_finite(float f) { return f == f && f <= FLT_MAX && f >= -FLT_MAX; }

static int eff_group(int group) {
    if (group <= 0 || group > HEAD_DIM) return HEAD_DIM;
    return group;
}

static int n_groups_of(int group) { return (HEAD_DIM - 1) / eff_group(group) + 1; }

/* ---------------------------------------------------------------- */
/* Error and compression test over many positions                    */
/* ---------------------------------------------------------------- */

static void test_error_case(kv_quant_mode mode, kv_scale_type st, int group) {
    char name[48];
    snprintf(name, sizeof name, "%s/%s/g%d", mode == KV_QUANT_SYMMETRIC ? "sym" : "asym",
             st == KV_SCALE_F32 ? "f32" : "f16", group);

    kv_cache_config cfg;
    kv_cache_config_defaults(&cfg);
    cfg.n_ctx = N_CTX;
    cfg.mode = mode;
    cfg.scale_type = st;
    cfg.group = group;

    kv_cache *c = kv_cache_create(&cfg);
    CHECK(c != NULL, "%s: create", name);
    if (!c) return;

    float *rk = (float *)malloc(sizeof(float) * N_CTX * VEC);
    float *rv = (float *)malloc(sizeof(float) * N_CTX * VEC);
    float *ok = (float *)malloc(sizeof(float) * N_CTX * VEC);
    float *ov = (float *)malloc(sizeof(float) * N_CTX * VEC);
    CHECK(rk && rv && ok && ov, "%s: allocation", name);
    if (!rk || !rv || !ok || !ov) {
        free(rk);
        free(rv);
        free(ok);
        free(ov);
        kv_cache_free(c);
        return;
    }

    rng_state = 0x123456789abcdef0ULL;
    for (int p = 0; p < N_CTX; p++) {
        for (int i = 0; i < VEC; i++) {
            int h = i / HEAD_DIM;
            rk[(size_t)p * VEC + i] = gen_val(p, h, i);
            rv[(size_t)p * VEC + i] = gen_val(p + 101, h, i + 7);
        }
        int pos = kv_cache_append(c, rk + (size_t)p * VEC, rv + (size_t)p * VEC);
        CHECK(pos == p, "%s: append returned %d, expected %d", name, pos, p);
    }

    CHECK(kv_cache_len(c) == N_CTX, "%s: len %d", name, kv_cache_len(c));
    CHECK(kv_cache_first_pos(c) == 0, "%s: first", name);
    CHECK(kv_cache_next_pos(c) == N_CTX, "%s: next", name);
    CHECK(kv_cache_append(c, rk, rv) == -1, "%s: append past capacity", name);

    kv_cache_stats s;
    kv_cache_stats_get(c, &s);
    CHECK(s.appends == N_CTX && s.reads == 0 && s.read_hits == 0 &&
              s.read_misses == 0 && s.wraps == 0 && s.len == N_CTX &&
              s.capacity == N_CTX,
          "%s: stats after appends", name);
    CHECK(s.bytes < s.fp32_bytes, "%s: no compression", name);

    int n_groups = n_groups_of(group);
    int gsz = eff_group(group);
    double max_abs = 0.0, max_rel = 0.0;
    int bound_violations = 0, non_finite = 0;
    long rel_samples = 0;

    for (int p = 0; p < N_CTX; p++) {
        CHECK(kv_cache_read(c, p, ok + (size_t)p * VEC, ov + (size_t)p * VEC) == 0,
              "%s: read %d", name, p);
    }

    for (int p = 0; p < N_CTX; p++) {
        for (int t = 0; t < 2; t++) {
            const float *ref = (t ? rv : rk) + (size_t)p * VEC;
            const float *got = (t ? ov : ok) + (size_t)p * VEC;
            for (int h = 0; h < KV_HEADS; h++) {
                for (int g = 0; g < n_groups; g++) {
                    int off = g * gsz;
                    int n = HEAD_DIM - off;
                    if (n > gsz) n = gsz;
                    const float *rh = ref + (size_t)h * HEAD_DIM + off;
                    const float *gh = got + (size_t)h * HEAD_DIM + off;
                    float gmin = rh[0], gmax = rh[0], gmaxabs = 0.0f;
                    for (int i = 0; i < n; i++) {
                        if (rh[i] < gmin) gmin = rh[i];
                        if (rh[i] > gmax) gmax = rh[i];
                        float a = rh[i] < 0 ? -rh[i] : rh[i];
                        if (a > gmaxabs) gmaxabs = a;
                    }
                    /* Symmetric: +-maxabs/127 grid, half-step error.
                     * Asymmetric: uint8 grid must also contain zero, so the
                     * representable span is max(max,0)-min(min,0) and
                     * zero-point rounding allows up to one full step. */
                    float bound;
                    if (mode == KV_QUANT_SYMMETRIC) {
                        bound = gmaxabs / 254.0f * 1.05f + 1e-6f;
                    } else {
                        float span = (gmax > 0 ? gmax : 0) - (gmin < 0 ? gmin : 0);
                        bound = span / 255.0f * 1.05f + 1e-6f;
                    }
                    for (int i = 0; i < n; i++) {
                        float e = gh[i] - rh[i];
                        float ae = e < 0 ? -e : e;
                        if (ae > max_abs) max_abs = ae;
                        if (!is_finite(gh[i])) non_finite++;
                        if (ae > bound) bound_violations++;
                        if (gh[i] > gmax + bound || gh[i] < gmin - bound) non_finite++;
                        float ar = rh[i] < 0 ? -rh[i] : rh[i];
                        if (ar >= 0.05f * gmaxabs && ar > 0.0f) {
                            double rel = (double)ae / (double)ar;
                            if (rel > max_rel) max_rel = rel;
                            rel_samples++;
                        }
                    }
                }
            }
        }
    }

    CHECK(bound_violations == 0, "%s: %d elements exceed the quantizer bound",
          name, bound_violations);
    CHECK(non_finite == 0, "%s: %d non-finite or out-of-range values", name,
          non_finite);
    CHECK(rel_samples > 0, "%s: no relative-error samples", name);

    kv_cache_stats_get(c, &s);
    CHECK(s.reads == N_CTX && s.read_hits == N_CTX && s.read_misses == 0,
          "%s: read stats", name);

    CHECK(kv_cache_read(c, -1, ok, ov) == -1, "%s: read -1", name);
    CHECK(kv_cache_read(c, N_CTX, ok, ov) == -1, "%s: read n_ctx", name);
    CHECK(kv_cache_read(c, 0, NULL, NULL) == -1, "%s: read no outputs", name);
    CHECK(kv_cache_read(NULL, 0, ok, ov) == -1, "%s: read null cache", name);
    CHECK(kv_cache_read_k(c, 0, NULL) == -1, "%s: read_k null", name);
    CHECK(kv_cache_valid(c, 0) == 1 && kv_cache_valid(c, N_CTX) == 0,
          "%s: valid bounds", name);

    double ratio = (double)s.fp32_bytes / (double)s.bytes;
    double saved = 100.0 * (1.0 - (double)s.bytes / (double)s.fp32_bytes);
    printf("%-12s max_abs=%.6g max_rel=%.4g bytes=%zu fp32=%zu ratio=%.2fx saved=%.1f%%\n",
           name, max_abs, max_rel, s.bytes, s.fp32_bytes, ratio, saved);

    free(rk);
    free(rv);
    free(ok);
    free(ov);
    kv_cache_free(c);
}

/* ---------------------------------------------------------------- */
/* Ring buffer wrap, overwrite and clear                             */
/* ---------------------------------------------------------------- */

static void test_ring(void) {
    kv_cache_config cfg;
    kv_cache_config_defaults(&cfg);
    cfg.n_ctx = RING_CTX;
    cfg.ring = 1;
    cfg.mode = KV_QUANT_ASYMMETRIC;
    cfg.scale_type = KV_SCALE_F16;
    cfg.group = 0;

    kv_cache *c = kv_cache_create(&cfg);
    CHECK(c != NULL, "ring: create");
    if (!c) return;

    float *rk = (float *)malloc(sizeof(float) * RING_POS * VEC);
    float *rv = (float *)malloc(sizeof(float) * RING_POS * VEC);
    float *ok = (float *)malloc(sizeof(float) * VEC);
    float *ov = (float *)malloc(sizeof(float) * VEC);
    CHECK(rk && rv && ok && ov, "ring: allocation");
    if (!rk || !rv || !ok || !ov) {
        free(rk);
        free(rv);
        free(ok);
        free(ov);
        kv_cache_free(c);
        return;
    }

    rng_state = 0x0f1e2d3c4b5a6978ULL;
    float gmaxabs = 0.0f, gspan = 0.0f;
    float gmin = 0.0f, gmax = 0.0f;
    for (int p = 0; p < RING_POS; p++) {
        for (int i = 0; i < VEC; i++) {
            int h = i / HEAD_DIM;
            rk[(size_t)p * VEC + i] = gen_val(p, h, i);
            rv[(size_t)p * VEC + i] = gen_val(p + 55, h, i + 3);
            for (int t = 0; t < 2; t++) {
                float v = t ? rv[(size_t)p * VEC + i] : rk[(size_t)p * VEC + i];
                float a = v < 0 ? -v : v;
                if (a > gmaxabs) gmaxabs = a;
                if (v < gmin) gmin = v;
                if (v > gmax) gmax = v;
            }
        }
        CHECK(kv_cache_append(c, rk + (size_t)p * VEC, rv + (size_t)p * VEC) == p,
              "ring: append %d", p);
    }

    gspan = (gmax > 0 ? gmax : 0) - (gmin < 0 ? gmin : 0);
    float bound = gspan / 255.0f * 1.05f + 1e-6f;

    CHECK(kv_cache_len(c) == RING_CTX, "ring: len %d", kv_cache_len(c));
    CHECK(kv_cache_first_pos(c) == RING_POS - RING_CTX, "ring: first %d",
          kv_cache_first_pos(c));
    CHECK(kv_cache_next_pos(c) == RING_POS, "ring: next %d", kv_cache_next_pos(c));
    CHECK(!kv_cache_valid(c, RING_POS - RING_CTX - 1), "ring: overwritten invalid");
    CHECK(!kv_cache_valid(c, RING_POS), "ring: future invalid");
    CHECK(kv_cache_read(c, RING_POS - RING_CTX - 1, ok, ov) == -1,
          "ring: read overwritten");

    double max_abs = 0.0;
    for (int p = RING_POS - RING_CTX; p < RING_POS; p++) {
        CHECK(kv_cache_valid(c, p), "ring: valid %d", p);
        CHECK(kv_cache_read(c, p, ok, ov) == 0, "ring: read %d", p);
        for (int i = 0; i < VEC; i++) {
            float ek = ok[i] - rk[(size_t)p * VEC + i];
            float ev = ov[i] - rv[(size_t)p * VEC + i];
            if (ek < 0) ek = -ek;
            if (ev < 0) ev = -ev;
            if (ek > max_abs) max_abs = ek;
            if (ev > max_abs) max_abs = ev;
        }
    }
    CHECK(max_abs <= bound, "ring: max_abs %g > bound %g", (double)max_abs,
          (double)bound);

    kv_cache_stats s;
    kv_cache_stats_get(c, &s);
    CHECK(s.appends == RING_POS && s.wraps == RING_POS - RING_CTX && s.len == RING_CTX,
          "ring: stats appends=%llu wraps=%llu len=%d",
          (unsigned long long)s.appends, (unsigned long long)s.wraps, s.len);
    printf("ring         wraps=%llu len=%d max_abs=%.6g bound=%.6g\n",
           (unsigned long long)s.wraps, s.len, max_abs, (double)bound);

    kv_cache_clear(c);
    kv_cache_stats_get(c, &s);
    CHECK(kv_cache_len(c) == 0 && kv_cache_first_pos(c) == 0 &&
              kv_cache_next_pos(c) == 0 && !kv_cache_valid(c, RING_POS - 1) &&
              s.appends == 0 && s.wraps == 0,
          "ring: clear");
    CHECK(kv_cache_append(c, rk, rv) == 0, "ring: append after clear");

    /* Non-ring cache rejects appends once full. */
    cfg.n_ctx = 4;
    cfg.ring = 0;
    kv_cache *f = kv_cache_create(&cfg);
    CHECK(f != NULL, "full: create");
    if (f) {
        int pos = 0;
        for (int i = 0; i < 4; i++)
            CHECK(kv_cache_append(f, rk, rv) == pos++, "full: append %d", i);
        CHECK(kv_cache_append(f, rk, rv) == -1, "full: append rejected");
        CHECK(kv_cache_len(f) == 4, "full: len");
        kv_cache_free(f);
    }

    free(rk);
    free(rv);
    free(ok);
    free(ov);
    kv_cache_free(c);
}

/* ---------------------------------------------------------------- */
/* Non-finite, extreme and subnormal quantization                    */
/* ---------------------------------------------------------------- */

static void test_extreme_values(void) {
    enum { DIM = 16, PATTERNS = 7 };
    const float tiny = 0x1p-149f; /* smallest positive binary32 subnormal */

    for (int st = 0; st < 2; st++) {
        for (int mode = 0; mode < 2; mode++) {
            kv_cache_config cfg;
            kv_cache_config_defaults(&cfg);
            cfg.n_ctx = PATTERNS;
            cfg.n_kv_head = 1;
            cfg.head_dim = DIM;
            cfg.group = DIM;
            cfg.mode = (kv_quant_mode)mode;
            cfg.scale_type = (kv_scale_type)st;
            kv_cache *c = kv_cache_create(&cfg);
            CHECK(c != NULL, "extreme/%d/%d: create", mode, st);
            if (!c) continue;

            for (int p = 0; p < PATTERNS; p++) {
                float k[DIM], v[DIM], ok[DIM], ov[DIM];
                for (int i = 0; i < DIM; i++) {
                    switch (p) {
                    case 0:
                        k[i] = NAN;
                        break;
                    case 1: {
                        static const float special[] = {
                            NAN, INFINITY, -INFINITY, FLT_MAX, -FLT_MAX,
                            0x1p-149f, -0x1p-149f, 0.0f
                        };
                        k[i] = special[i % (int)(sizeof special / sizeof special[0])];
                        break;
                    }
                    case 2:
                        k[i] = FLT_MAX;
                        break;
                    case 3:
                        k[i] = -FLT_MAX;
                        break;
                    case 4:
                        k[i] = (i & 1) ? tiny : 0.0f;
                        break;
                    case 5:
                        k[i] = (i & 1) ? tiny : -tiny;
                        break;
                    default:
                        k[i] = (i & 1) ? FLT_MAX : -FLT_MAX;
                        break;
                    }
                    v[i] = k[i];
                }
                CHECK(kv_cache_append(c, k, v) == p,
                      "extreme/%d/%d: append %d", mode, st, p);
                CHECK(kv_cache_read(c, p, ok, ov) == 0,
                      "extreme/%d/%d: read %d", mode, st, p);
                for (int i = 0; i < DIM; i++) {
                    CHECK(is_finite(ok[i]) && is_finite(ov[i]),
                          "extreme/%d/%d: non-finite output at %d/%d",
                          mode, st, p, i);
                }
            }
            kv_cache_free(c);
        }
    }
}

static void test_extreme_asymmetric_range(void) {
    /* The float subtraction mx-mn overflows for this group.  The quantized
     * representation must not turn both endpoints into zero. */
    for (int st = 0; st < 2; st++) {
        kv_cache_config cfg;
        kv_cache_config_defaults(&cfg);
        cfg.n_ctx = 1;
        cfg.n_kv_head = 1;
        cfg.head_dim = 2;
        cfg.group = 2;
        cfg.mode = KV_QUANT_ASYMMETRIC;
        cfg.scale_type = (kv_scale_type)st;
        kv_cache *c = kv_cache_create(&cfg);
        CHECK(c != NULL, "extreme asymmetric/%d: create", st);
        if (!c) continue;

        float input[2] = {FLT_MAX, -FLT_MAX};
        float output[2] = {0.0f, 0.0f};
        CHECK(kv_cache_append(c, input, input) == 0,
              "extreme asymmetric/%d: append", st);
        CHECK(kv_cache_read(c, 0, output, NULL) == 0,
              "extreme asymmetric/%d: read", st);
        for (int i = 0; i < 2; i++) {
            CHECK(is_finite(output[i]), "extreme asymmetric/%d/%d: finite", st, i);
            if (st == KV_SCALE_F32) {
                double error = fabs((double)output[i] - (double)input[i]);
                CHECK(error <= (double)FLT_MAX * 0.02,
                      "extreme asymmetric/%d/%d: endpoint error %.6g", st, i, error);
            } else {
                CHECK((input[i] < 0.0f && output[i] < 0.0f) ||
                          (input[i] > 0.0f && output[i] > 0.0f),
                      "extreme asymmetric/%d/%d: endpoint sign lost (got %.6g)",
                      st, i, (double)output[i]);
            }
        }
        kv_cache_free(c);
    }
}

/* ---------------------------------------------------------------- */
/* Configuration validation, byte sizes and NULL handling            */
/* ---------------------------------------------------------------- */

static void test_api_edges(void) {
    kv_cache_config cfg;
    kv_cache_config_defaults(NULL); /* must not crash */
    kv_cache_config_defaults(&cfg);
    CHECK(cfg.n_ctx == 2048 && cfg.n_kv_head == KV_HEADS &&
              cfg.head_dim == HEAD_DIM && cfg.group == 0 &&
              cfg.mode == KV_QUANT_SYMMETRIC && cfg.scale_type == KV_SCALE_F32 &&
              cfg.ring == 0,
          "defaults");

    kv_cache_config bad = cfg;
    bad.n_ctx = 0;
    CHECK(kv_cache_create(&bad) == NULL, "bad n_ctx 0");
    bad = cfg;
    bad.n_ctx = -3;
    CHECK(kv_cache_create(&bad) == NULL, "bad n_ctx negative");
    bad = cfg;
    bad.head_dim = 0;
    CHECK(kv_cache_create(&bad) == NULL, "bad head_dim");
    bad = cfg;
    bad.n_kv_head = 0;
    CHECK(kv_cache_create(&bad) == NULL, "bad n_kv_head");
    bad = cfg;
    bad.mode = (kv_quant_mode)7;
    CHECK(kv_cache_create(&bad) == NULL, "bad mode");
    bad = cfg;
    bad.scale_type = (kv_scale_type)7;
    CHECK(kv_cache_create(&bad) == NULL, "bad scale type");
    CHECK(kv_cache_create(NULL) == NULL, "create null");

    /* Size overflow is rejected before allocation. */
    bad = cfg;
    bad.n_ctx = INT_MAX;
    bad.n_kv_head = INT_MAX;
    bad.head_dim = INT_MAX;
    bad.group = INT_MAX;
    CHECK(kv_cache_create(&bad) == NULL, "overflowing config rejected");
    CHECK(kv_cache_fp32_bytes(&bad) == 0, "overflowing fp32 bytes");

    /* group larger than head_dim is normalized, not rejected */
    bad = cfg;
    bad.n_ctx = 4;
    bad.group = 4096;
    kv_cache *c = kv_cache_create(&bad);
    CHECK(c != NULL, "group normalized");
    kv_cache_free(c);

    CHECK(kv_cache_bytes(NULL) == 0, "bytes null");
    CHECK(kv_cache_fp32_bytes(NULL) == 0, "fp32 bytes null");
    CHECK(kv_cache_len(NULL) == 0, "len null");
    CHECK(kv_cache_first_pos(NULL) == 0, "first null");
    CHECK(kv_cache_next_pos(NULL) == 0, "next null");
    CHECK(kv_cache_valid(NULL, 0) == 0, "valid null");
    CHECK(kv_cache_append(NULL, NULL, NULL) == -1, "append null");
    kv_cache_stats s;
    kv_cache_stats_get(NULL, &s);
    CHECK(s.bytes == 0 && s.capacity == 0, "stats null");
    kv_cache_stats_get(NULL, NULL); /* must not crash */
    kv_cache_clear(NULL);
    kv_cache_free(NULL);

    /* Qwen4-shaped byte accounting. */
    cfg.n_ctx = 1024;
    kv_cache *q = kv_cache_create(&cfg);
    CHECK(q != NULL, "qwen4 create");
    if (q) {
        size_t bytes = kv_cache_bytes(q);
        size_t fp32 = kv_cache_fp32_bytes(&cfg);
        size_t expect = (size_t)1024 * (VEC + KV_HEADS * 4) * 2;
        CHECK(bytes == expect, "qwen4 bytes %zu != %zu", bytes, expect);
        CHECK(fp32 == (size_t)1024 * VEC * 4 * 2, "qwen4 fp32 bytes");
        printf("qwen4        n_ctx=1024 bytes=%zu fp32=%zu ratio=%.2fx saved=%.1f%%\n",
               bytes, fp32, (double)fp32 / (double)bytes,
               100.0 * (1.0 - (double)bytes / (double)fp32));
        kv_cache_free(q);
    }
}

int main(void) {
    printf("kv_cache: head_dim=%d kv_heads=%d ctx=%d\n", HEAD_DIM, KV_HEADS, N_CTX);
    for (int st = 0; st < 2; st++)
        for (int mode = 0; mode < 2; mode++)
            for (int g = 0; g <= 32; g += 32)
                test_error_case((kv_quant_mode)mode, (kv_scale_type)st, g);
    test_ring();
    test_extreme_values();
    test_extreme_asymmetric_range();
    test_api_edges();
    if (failures) {
        printf("%d failure(s)\n", failures);
        return 1;
    }
    printf("all kv_cache tests passed\n");
    return 0;
}
