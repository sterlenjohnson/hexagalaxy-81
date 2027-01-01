#define _GNU_SOURCE
#include "gpu.h"
#include "quant.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t rng_s = 0x123456789abcdef0ULL;
static uint32_t xorshift32(void) {
    rng_s ^= rng_s << 13;
    rng_s ^= rng_s >> 7;
    rng_s ^= rng_s << 17;
    return (uint32_t)(rng_s >> 32);
}
static float randf(void) {
    return ((float)(xorshift32() & 0xffffu) / 32768.0f) - 1.0f;
}
static uint16_t f32_to_f16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}
static float f16_to_f32(uint16_t u) {
    __fp16 h;
    memcpy(&h, &u, 2);
    return (float)h;
}

/* Fill synthetic valid quantized weight blocks with controlled finite scales */
static void fill_quant_weights(uint8_t *buf, uint32_t type, int K, int M) {
    size_t rb = q4_row_bytes(type, (uint64_t)K);
    for (int r = 0; r < M; r++) {
        uint8_t *row = buf + (size_t)r * rb;
        if (type == Q4_T_F32) {
            float *p = (float *)row;
            for (int k = 0; k < K; k++) p[k] = randf() * 0.25f;
        } else if (type == Q4_T_BF16) {
            uint16_t *p = (uint16_t *)row;
            for (int k = 0; k < K; k++) {
                float v = randf() * 0.25f;
                uint32_t u; memcpy(&u, &v, 4);
                p[k] = (uint16_t)(u >> 16);
            }
        } else if (type == Q4_T_Q4_0) {
            for (int b = 0; b < K / 32; b++) {
                uint8_t *blk = row + (size_t)b * 18;
                uint16_t d = f32_to_f16(0.02f + 0.03f * fabsf(randf()));
                memcpy(blk, &d, 2);
                for (int i = 0; i < 16; i++) blk[2 + i] = (uint8_t)(xorshift32() & 0xffu);
            }
        } else if (type == Q4_T_Q8_0) {
            for (int b = 0; b < K / 32; b++) {
                uint8_t *blk = row + (size_t)b * 34;
                uint16_t d = f32_to_f16(0.005f + 0.01f * fabsf(randf()));
                memcpy(blk, &d, 2);
                for (int i = 0; i < 32; i++) blk[2 + i] = (uint8_t)((int8_t)((int)(xorshift32() % 201) - 100));
            }
        } else if (type == Q4_T_Q4_K) {
            for (int b = 0; b < K / 256; b++) {
                uint8_t *blk = row + (size_t)b * 144;
                uint16_t d = f32_to_f16(0.008f + 0.01f * fabsf(randf()));
                uint16_t dm = f32_to_f16(0.004f + 0.006f * fabsf(randf()));
                memcpy(blk, &d, 2);
                memcpy(blk + 2, &dm, 2);
                for (int i = 4; i < 144; i++) blk[i] = (uint8_t)(xorshift32() & 0xffu);
            }
        } else if (type == Q4_T_Q5_K) {
            for (int b = 0; b < K / 256; b++) {
                uint8_t *blk = row + (size_t)b * 176;
                uint16_t d = f32_to_f16(0.004f + 0.008f * fabsf(randf()));
                uint16_t dm = f32_to_f16(0.002f + 0.005f * fabsf(randf()));
                memcpy(blk, &d, 2);
                memcpy(blk + 2, &dm, 2);
                for (int i = 4; i < 176; i++) blk[i] = (uint8_t)(xorshift32() & 0xffu);
            }
        } else if (type == Q4_T_Q6_K) {
            for (int b = 0; b < K / 256; b++) {
                uint8_t *blk = row + (size_t)b * 210;
                for (int i = 0; i < 208; i++) blk[i] = (uint8_t)(xorshift32() & 0xffu);
                uint16_t d = f32_to_f16(0.002f + 0.004f * fabsf(randf()));
                memcpy(blk + 208, &d, 2);
            }
        }
    }
}

static void cpu_ref_mm(uint32_t type, const uint8_t *W, int K, int M, int T,
                       const float *A, float *C) {
    size_t rb = q4_row_bytes(type, (uint64_t)K);
    float *wrow = (float *)malloc(sizeof(float) * (size_t)K);
    for (int m = 0; m < M; m++) {
        q4_dequant_row(type, W + (size_t)m * rb, wrow, (uint64_t)K);
        for (int t = 0; t < T; t++) {
            double s = 0.0;
            const float *a = A + (size_t)t * K;
            for (int k = 0; k < K; k++) s += (double)wrow[k] * (double)a[k];
            C[(size_t)t * M + m] = (float)s;
        }
    }
    free(wrow);
}

static void check_diff(const char *label, const float *ref, const float *got, int n,
                       float tol_abs, float tol_rel, int *fails) {
    float max_abs = 0.0f, max_rel = 0.0f;
    double sum_sq = 0.0, ref_sq = 0.0;
    int bad_idx = -1;
    for (int i = 0; i < n; i++) {
        float a = ref[i], b = got[i];
        if (!isfinite(b)) {
            fprintf(stderr, "FAIL [%s]: non-finite at %d (ref=%.6f got=%f)\n", label, i, a, b);
            (*fails)++;
            return;
        }
        float d = fabsf(a - b);
        float denom = fabsf(a) > 1e-3f ? fabsf(a) : 1.0f;
        float r = d / denom;
        if (d > max_abs) { max_abs = d; bad_idx = i; }
        if (r > max_rel) max_rel = r;
        sum_sq += (double)d * (double)d;
        ref_sq += (double)a * (double)a;
    }
    float rel_l2 = (float)sqrt(sum_sq / (ref_sq + 1e-12));
    int ok = (max_abs <= tol_abs || rel_l2 <= tol_rel);
    printf("%-28s max_abs=%.3e rel_l2=%.3e %s",
           label, max_abs, rel_l2, ok ? "PASS" : "FAIL");
    if (!ok && bad_idx >= 0)
        printf(" (at %d: ref=%.6f got=%.6f)", bad_idx, ref[bad_idx], got[bad_idx]);
    printf("\n");
    if (!ok) (*fails)++;
}

static int test_gemv(uint32_t type, const char *name, int K, int M) {
    size_t rb = q4_row_bytes(type, (uint64_t)K);
    uint8_t *W = (uint8_t *)malloc((size_t)M * rb);
    float *x = (float *)malloc(sizeof(float) * (size_t)K);
    float *y_ref = (float *)malloc(sizeof(float) * (size_t)M);
    float *y_gpu = (float *)calloc((size_t)M, sizeof(float));
    fill_quant_weights(W, type, K, M);
    for (int k = 0; k < K; k++) x[k] = randf();
    cpu_ref_mm(type, W, K, M, 1, x, y_ref);

    gpu_tensor *gt = gpu_tensor_create(W, type, (uint64_t)K, (uint64_t)M);
    int fails = 0;
    if (!gt) {
        fprintf(stderr, "FAIL [gemv %s]: gpu_tensor_create returned NULL\n", name);
        fails++;
    } else {
        if (gpu_tensor_matvec(gt, x, y_gpu) != 0) {
            fprintf(stderr, "FAIL [gemv %s]: gpu_tensor_matvec failed\n", name);
            fails++;
        } else {
            char lbl[64];
            snprintf(lbl, sizeof lbl, "gemv %-5s (%dx%d)", name, M, K);
            check_diff(lbl, y_ref, y_gpu, M, 5e-3f, 5e-4f, &fails);
        }
        gpu_tensor_free(gt);
    }
    free(W); free(x); free(y_ref); free(y_gpu);
    return fails;
}

static int test_gemm(uint32_t type, const char *name, int K, int M, int T) {
    size_t rb = q4_row_bytes(type, (uint64_t)K);
    uint8_t *W = (uint8_t *)malloc((size_t)M * rb);
    float *A = (float *)malloc(sizeof(float) * (size_t)T * K);
    float *C_ref = (float *)malloc(sizeof(float) * (size_t)T * M);
    float *C_gpu = (float *)calloc((size_t)T * M, sizeof(float));
    fill_quant_weights(W, type, K, M);
    for (int i = 0; i < T * K; i++) A[i] = randf();
    cpu_ref_mm(type, W, K, M, T, A, C_ref);

    gpu_mm_item it = {
        .type = type, .fd = -1, .file_off = -1, .raw_w = W,
        .K = K, .M = M, .T = T, .lda = K, .ldc = M, .A = A, .C = C_gpu
    };
    int fails = 0;
    if (!gpu_mm_run_batch(&it, 1)) {
        fprintf(stderr, "FAIL [gemm %s T=%d]: gpu_mm_run_batch returned 0\n", name, T);
        fails++;
    } else {
        char lbl[64];
        snprintf(lbl, sizeof lbl, "gemm %-5s (%dx%dx%d)", name, T, M, K);
        check_diff(lbl, C_ref, C_gpu, T * M, 5e-3f, 1.5e-3f, &fails);
    }
    free(W); free(A); free(C_ref); free(C_gpu);
    return fails;
}

static void cpu_ref_attn(const float *Q, const uint16_t *K, const uint16_t *V,
                         float *O, int T, int H, int KV, int D, int cap,
                         const int *lo, const int *cnt, float scale) {
    int G = H / KV;
    for (int t = 0; t < T; t++) {
        int l = lo[t], c = cnt[t];
        float *scores = (float *)malloc(sizeof(float) * (size_t)(c > 0 ? c : 1));
        for (int h = 0; h < H; h++) {
            int kh = h / G;
            const float *q = Q + ((size_t)t * H + h) * D;
            float *o = O + ((size_t)t * H + h) * D;
            float mx = -1e30f;
            for (int i = 0; i < c; i++) {
                int p = (l + i) % cap;
                const uint16_t *kp = K + ((size_t)kh * cap + (size_t)p) * D;
                double dot = 0.0;
                for (int d = 0; d < D; d++) dot += (double)q[d] * (double)f16_to_f32(kp[d]);
                float z = (float)dot * scale;
                scores[i] = z;
                if (z > mx) mx = z;
            }
            double sum = 0.0;
            for (int i = 0; i < c; i++) { scores[i] = expf(scores[i] - mx); sum += scores[i]; }
            float inv = (float)(1.0 / sum);
            memset(o, 0, sizeof(float) * (size_t)D);
            for (int i = 0; i < c; i++) {
                int p = (l + i) % cap;
                const uint16_t *vp = V + ((size_t)kh * cap + (size_t)p) * D;
                float w = scores[i] * inv;
                for (int d = 0; d < D; d++) o[d] += w * f16_to_f32(vp[d]);
            }
        }
        free(scores);
    }
}

static int test_attn(const char *name, int T, int H, int KV, int D, int cap, int win, int pos0, float scale) {
    float *Q = (float *)malloc(sizeof(float) * (size_t)T * H * D);
    uint16_t *K = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)KV * cap * D);
    uint16_t *V = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)KV * cap * D);
    float *O_ref = (float *)malloc(sizeof(float) * (size_t)T * H * D);
    float *O_gpu = (float *)calloc((size_t)T * H * D, sizeof(float));
    int *lo = (int *)malloc(sizeof(int) * (size_t)T);
    int *cnt = (int *)malloc(sizeof(int) * (size_t)T);

    for (size_t i = 0; i < (size_t)T * H * D; i++) Q[i] = randf() * 0.5f;
    for (size_t i = 0; i < (size_t)KV * cap * D; i++) {
        K[i] = f32_to_f16(randf() * 0.5f);
        V[i] = f32_to_f16(randf() * 0.5f);
    }
    for (int t = 0; t < T; t++) {
        int p = pos0 + t;
        int l = (win > 0 && p - win + 1 > 0) ? (p - win + 1) : 0;
        lo[t] = l;
        cnt[t] = p - l + 1;
    }

    cpu_ref_attn(Q, K, V, O_ref, T, H, KV, D, cap, lo, cnt, scale);

    int fails = 0;
    double t0 = now_sec();
    int ok = gpu_attn_prefill(Q, K, V, O_gpu, T, H, KV, D, cap, lo, cnt, scale);
    double dt = (now_sec() - t0) * 1e3;
    if (!ok) {
        fprintf(stderr, "FAIL [attn %s]: gpu_attn_prefill returned 0\n", name);
        fails++;
    } else {
        char lbl[64];
        snprintf(lbl, sizeof lbl, "attn %s (%.2fms)", name, dt);
        check_diff(lbl, O_ref, O_gpu, T * H * D, 5e-3f, 5e-4f, &fails);
    }
    free(Q); free(K); free(V); free(O_ref); free(O_gpu); free(lo); free(cnt);
    return fails;
}

static int test_dory_gdp(void) {
    const int T = 64, hv = 96, hk = 8, sv = 32, sk = 64, per = hv / hk;
    const float scale = 1.0f / sqrtf((float)sk);
    float *S_ref = (float *)calloc((size_t)hv * sv * sk, sizeof(float));
    float *S_gpu = (float *)calloc((size_t)hv * sv * sk, sizeof(float));
    float *KQ = (float *)malloc(sizeof(float) * (size_t)T * hk * 256u);
    float *V  = (float *)malloc(sizeof(float) * (size_t)T * hv * 96u);
    float *GB = (float *)malloc(sizeof(float) * (size_t)T * hv * 4u);
    float *GR = (float *)malloc(sizeof(float) * (size_t)T * hk * 6u);
    float *O_ref = (float *)calloc((size_t)T * hv * sv, sizeof(float));
    float *O_gpu = (float *)calloc((size_t)T * hv * sv, sizeof(float));
    for (size_t i = 0; i < (size_t)hv * sv * sk; i++) S_ref[i] = S_gpu[i] = randf() * 0.1f;
    for (int t = 0; t < T; t++) {
        for (int kh = 0; kh < hk; kh++) {
            float *kq = KQ + ((size_t)t * hk + kh) * 256u;
            for (int v = 0; v < 4; v++) {
                float ss = 0.0f;
                for (int i = 0; i < sk; i++) { float x = randf(); kq[v * 64 + i] = x; ss += x * x; }
                float inv = 1.0f / sqrtf(ss + 1e-6f);
                for (int i = 0; i < sk; i++) kq[v * 64 + i] *= inv;
            }
            const float *k0 = kq, *k1 = kq + 64, *k2 = kq + 128, *qq = kq + 192;
            float *gr = GR + ((size_t)t * hk + kh) * 6u;
            float d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0;
            for (int i = 0; i < sk; i++) {
                d0 += k1[i] * k0[i]; d1 += k2[i] * k0[i]; d2 += k2[i] * k1[i];
                d3 += qq[i] * k0[i]; d4 += qq[i] * k1[i]; d5 += qq[i] * k2[i];
            }
            gr[0] = d0; gr[1] = d1; gr[2] = d2; gr[3] = d3; gr[4] = d4; gr[5] = d5;
        }
        for (int h = 0; h < hv; h++) {
            float *vv = V + ((size_t)t * hv + h) * 96u;
            for (int i = 0; i < 96; i++) vv[i] = randf() * 0.5f;
            float *gb = GB + ((size_t)t * hv + h) * 4u;
            gb[0] = 0.85f + 0.14f * (0.5f * (randf() + 1.0f));
            gb[1] = 0.1f + 0.8f * (0.5f * (randf() + 1.0f));
            gb[2] = 0.1f + 0.8f * (0.5f * (randf() + 1.0f));
            gb[3] = 0.1f + 0.8f * (0.5f * (randf() + 1.0f));
        }
    }
    /* Exact scalar CPU reference */
    for (int h = 0; h < hv; h++) {
        int kh = h / per;
        float *W = S_ref + (size_t)h * sv * sk;
        for (int t = 0; t < T; t++) {
            const float *kq = KQ + ((size_t)t * hk + kh) * 256u;
            const float *k0 = kq, *k1 = kq + 64, *k2 = kq + 128, *qq = kq + 192;
            const float *vv = V + ((size_t)t * hv + h) * 96u;
            const float *gb = GB + ((size_t)t * hv + h) * 4u;
            const float g = gb[0], b0 = gb[1], b1 = gb[2], b2 = gb[3];
            for (int j = 0; j < sv; j++) {
                float *r = W + j * sk;
                for (int i = 0; i < sk; i++) r[i] *= g;
                float p0 = 0; for (int i = 0; i < sk; i++) p0 += r[i] * k0[i];
                float d0 = (vv[j] - p0) * b0;
                for (int i = 0; i < sk; i++) r[i] += d0 * k0[i];
                float p1 = 0; for (int i = 0; i < sk; i++) p1 += r[i] * k1[i];
                float d1 = (vv[32 + j] - p1) * b1;
                for (int i = 0; i < sk; i++) r[i] += d1 * k1[i];
                float p2 = 0; for (int i = 0; i < sk; i++) p2 += r[i] * k2[i];
                float d2 = (vv[64 + j] - p2) * b2;
                for (int i = 0; i < sk; i++) r[i] += d2 * k2[i];
                float o = 0; for (int i = 0; i < sk; i++) o += r[i] * qq[i];
                O_ref[((size_t)t * hv + h) * sv + j] = o * scale;
            }
        }
    }
    int fails = 0;
    double t0 = now_sec();
    int ok = gpu_dory_gdp(S_gpu, KQ, V, GB, GR, O_gpu, T, hv, hk, scale);
    double dt = (now_sec() - t0) * 1e3;
    if (!ok) {
        fprintf(stderr, "FAIL [dory_gdp_m3]: gpu_dory_gdp returned 0\n");
        fails++;
    } else {
        char lbl[64];
        snprintf(lbl, sizeof lbl, "dory_gdp_m3 out (%.2fms)", dt);
        check_diff(lbl, O_ref, O_gpu, T * hv * sv, 1e-4f, 1e-4f, &fails);
        check_diff("dory_gdp_m3 state", S_ref, S_gpu, hv * sv * sk, 1e-4f, 1e-4f, &fails);
    }
    free(S_ref); free(S_gpu); free(KQ); free(V); free(GB); free(GR); free(O_ref); free(O_gpu);
    return fails;
}

static void bench_gemm_and_attn(void) {
    printf("\n--- Microbenchmarks (Adreno 840) ---\n");
    /* 1. Batched Q4_K GEMM (typical Dory/Gemma MLP projection: K=2560, M=10240, T=256) */
    {
        const int K = 2560, M = 10240, T = 256;
        size_t rb = q4_row_bytes(Q4_T_Q4_K, (uint64_t)K);
        uint8_t *W = (uint8_t *)malloc((size_t)M * rb);
        float *A = (float *)malloc(sizeof(float) * (size_t)T * K);
        float *C = (float *)malloc(sizeof(float) * (size_t)T * M);
        fill_quant_weights(W, Q4_T_Q4_K, K, M);
        for (int i = 0; i < T * K; i++) A[i] = randf();
        gpu_mm_item it = { Q4_T_Q4_K, -1, -1, W, K, M, T, K, M, A, C };
        gpu_mm_run_batch(&it, 1); /* warmup */
        double t0 = now_sec();
        int iters = 10;
        for (int i = 0; i < iters; i++) gpu_mm_run_batch(&it, 1);
        double dt = (now_sec() - t0) / iters;
        double gflops = (2.0 * T * M * K) / (dt * 1e9);
        double gbs = ((double)M * rb) / (dt * 1e9);
        printf("Q4_K GEMM T=%d M=%d K=%d: %.2f ms  (%.1f GFLOPS, %.1f GB/s weights)\n",
               T, M, K, dt * 1e3, gflops, gbs);
        free(W); free(A); free(C);
    }
    /* 2. FlashAttention prefill (Gemma 4 E4B full layer: T=256, H=8, KV=2, D=512, pos0=1024) */
    {
        const int T = 256, H = 8, KV = 2, D = 512, cap = 2048, pos0 = 1024;
        float *Q = (float *)malloc(sizeof(float) * (size_t)T * H * D);
        uint16_t *K = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)KV * cap * D);
        uint16_t *V = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)KV * cap * D);
        float *O = (float *)malloc(sizeof(float) * (size_t)T * H * D);
        int lo[256], cnt[256];
        for (size_t i = 0; i < (size_t)T * H * D; i++) Q[i] = randf() * 0.25f;
        for (size_t i = 0; i < (size_t)KV * cap * D; i++) { K[i] = f32_to_f16(randf() * 0.25f); V[i] = f32_to_f16(randf() * 0.25f); }
        for (int t = 0; t < T; t++) { lo[t] = 0; cnt[t] = pos0 + t + 1; }
        gpu_attn_prefill(Q, K, V, O, T, H, KV, D, cap, lo, cnt, 1.0f); /* warmup */
        double t0 = now_sec();
        int iters = 10;
        for (int i = 0; i < iters; i++) gpu_attn_prefill(Q, K, V, O, T, H, KV, D, cap, lo, cnt, 1.0f);
        double dt = (now_sec() - t0) / iters;
        double avg_c = pos0 + 0.5 * T;
        double gflops = (4.0 * T * H * avg_c * D) / (dt * 1e9);
        printf("FlashAttn Gemma-Full T=%d H=%d/%d D=%d ctx=%d: %.2f ms  (%.1f GFLOPS)\n",
               T, H, KV, D, pos0 + T, dt * 1e3, gflops);
        free(Q); free(K); free(V); free(O);
    }
    /* 3. FlashAttention prefill (Gemma 4 E4B SWA layer: T=256, H=8, KV=2, D=256, win=512, pos0=1024) */
    {
        const int T = 256, H = 8, KV = 2, D = 256, cap = 512, win = 512, pos0 = 1024;
        float *Q = (float *)malloc(sizeof(float) * (size_t)T * H * D);
        uint16_t *K = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)KV * cap * D);
        uint16_t *V = (uint16_t *)malloc(sizeof(uint16_t) * (size_t)KV * cap * D);
        float *O = (float *)malloc(sizeof(float) * (size_t)T * H * D);
        int lo[256], cnt[256];
        for (size_t i = 0; i < (size_t)T * H * D; i++) Q[i] = randf() * 0.25f;
        for (size_t i = 0; i < (size_t)KV * cap * D; i++) { K[i] = f32_to_f16(randf() * 0.25f); V[i] = f32_to_f16(randf() * 0.25f); }
        for (int t = 0; t < T; t++) { lo[t] = pos0 + t - win + 1; cnt[t] = win; }
        gpu_attn_prefill(Q, K, V, O, T, H, KV, D, cap, lo, cnt, 1.0f); /* warmup */
        double t0 = now_sec();
        int iters = 10;
        for (int i = 0; i < iters; i++) gpu_attn_prefill(Q, K, V, O, T, H, KV, D, cap, lo, cnt, 1.0f);
        double dt = (now_sec() - t0) / iters;
        double gflops = (4.0 * T * H * win * D) / (dt * 1e9);
        printf("FlashAttn Gemma-SWA  T=%d H=%d/%d D=%d win=%d: %.2f ms  (%.1f GFLOPS)\n",
               T, H, KV, D, win, dt * 1e3, gflops);
        free(Q); free(K); free(V); free(O);
    }
}

int main(int argc, char **argv) {
    gpu_prepare_env(argc, argv);
    if (!gpu_init()) {
        fprintf(stderr, "FATAL: gpu_init() failed\n");
        return 1;
    }
    int fails = 0;
    /* GEMV accuracy */
    fails += test_gemv(Q4_T_F32,  "F32",  512, 128);
    fails += test_gemv(Q4_T_BF16, "BF16", 512, 128);
    fails += test_gemv(Q4_T_Q4_0, "Q4_0", 512, 128);
    fails += test_gemv(Q4_T_Q8_0, "Q8_0", 512, 128);
    fails += test_gemv(Q4_T_Q4_K, "Q4_K", 512, 128);
    fails += test_gemv(Q4_T_Q5_K, "Q5_K", 512, 128);
    fails += test_gemv(Q4_T_Q6_K, "Q6_K", 512, 128);

    /* Batched GEMM accuracy (T=1, T=7, T=33) */
    fails += test_gemm(Q4_T_Q4_0, "Q4_0", 512, 96, 1);
    fails += test_gemm(Q4_T_Q4_0, "Q4_0", 512, 96, 7);
    fails += test_gemm(Q4_T_Q4_0, "Q4_0", 512, 96, 33);
    fails += test_gemm(Q4_T_Q4_K, "Q4_K", 512, 96, 7);
    fails += test_gemm(Q4_T_Q4_K, "Q4_K", 512, 96, 33);
    fails += test_gemm(Q4_T_Q5_K, "Q5_K", 512, 96, 33);
    fails += test_gemm(Q4_T_Q6_K, "Q6_K", 512, 96, 33);
    fails += test_gemm(Q4_T_Q8_0, "Q8_0", 512, 96, 33);

    /* FlashAttention accuracy */
    fails += test_attn("dory-causal",  64, 16, 4, 128, 256,   0,   0, 1.0f / sqrtf(128.0f));
    fails += test_attn("gemma-swa",    64,  8, 2, 256, 128, 128, 200, 1.0f);
    fails += test_attn("gemma-full",   48,  8, 2, 512, 256,   0,  64, 1.0f);

    /* Dory 2.0 GDP accuracy */
    fails += test_dory_gdp();

    if (fails == 0) {
        printf("\nALL GPU KERNEL ACCURACY TESTS PASSED!\n");
        bench_gemm_and_attn();
    } else {
        printf("\n%d GPU KERNEL TESTS FAILED!\n", fails);
    }
    return fails ? 1 : 0;
}
