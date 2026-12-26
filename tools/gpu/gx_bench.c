/* gx_bench: time gx kernels on synthetic experts. Includes gx.c for its statics.
 * GXB_PLAIN=1: arena segment 0 is a plain device buffer (COPY_HOST_PTR) instead
 * of the coherent dma-buf, to separate memory-path cost from kernel cost. */
#include "../../src/gx.c"
void expert_cache_set_arena_provider(void *(*fn)(size_t, int), size_t m) { (void)fn; (void)m; }
int main(void) {
    if (gx_init()) return 1;
    gx_dbg_skip = getenv("GXB_SKIP") ? atoi(getenv("GXB_SKIP")) : 0;
    const int n_embd = 2048, n_ff = 512;
    const size_t gsz = (size_t)n_ff * 8 * 50, dsz = (size_t)n_embd * 2 * 66, esz = 2 * gsz + dsz;
    const int NE = 64;
    size_t segn = ((NE * esz) + 65535) & ~(size_t)65535;
    if (!gx_provider(segn, 0)) return 1;
    unsigned char *ar = G.seg[0].p;
    srand(1);
    for (size_t i = 0; i < segn; i++) ar[i] = (unsigned char)rand();
    for (int e = 0; e < NE; e++) {   /* sane fp16 scales */
        unsigned char *b = ar + e * esz;
        for (int r = 0; r < 2 * n_ff * 8; r++) { b[r * 50] = 0x1f; b[r * 50 + 1] = 0x20; }
        for (int r = 0; r < n_embd * 2; r++) { b[2 * gsz + r * 66] = 0x1f; b[2 * gsz + r * 66 + 1] = 0x20; }
    }
    if (getenv("GXB_PLAIN")) {
        cl_int err; G.seg[0].m = cl.CreateBuffer(G.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, segn, ar, &err);
        printf("plain device arena: err %d\n", err);
    }
    static float x[4 * 2048], down[64 * 2048]; int tok[64];
    for (int i = 0; i < 4 * 2048; i++) x[i] = (float)rand() / RAND_MAX - 0.5f;
    int Ts[] = {1, 2, 4};
    for (int ti = 0; ti < 3; ti++) for (int n = 1; n <= 16; n *= 4) {
        int T = Ts[ti]; gx_expert ex[64]; int pos = 0;
        for (int k = 0; k < n; k++) {
            unsigned char *b = ar + (k % NE) * esz;
            ex[k] = (gx_expert){ b, b + gsz, b + 2 * gsz, pos, T };
            for (int s = 0; s < T; s++) tok[pos + s] = s;
            pos += T;
        }
        double best = 1e9, sum = 0; int reps = 30;
        for (int r = 0; r < reps; r++) {
            double a = now_s();
            if (gx_moe_submit(19, 19, 16, n_embd, n_ff, ex, n, x, T, tok, pos)) { printf("submit fail\n"); return 1; }
            gx_moe_wait(down);
            double dt = now_s() - a; if (r >= 3) { sum += dt; if (dt < best) best = dt; }
        }
        double mb = n * esz / 1e6;
        printf("T=%d experts=%2d: mean %.3f ms best %.3f ms  (%.1f GB/s weights)\n", T, n, sum / (reps - 3) * 1e3, best * 1e3, mb / 1e3 / best);
    }
    return 0;
}
