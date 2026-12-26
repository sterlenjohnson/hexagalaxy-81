/* fp16_probe.c - does the Adreno 840 run half2 FMA faster than float FMA?
 * Decides P4 (fp16 head-kernel rewrite) with data: q4k_gemv's inner loop is
 * nibble-unpack + f32 FMA, so fp16 only pays if the raw FMA rate is ~2x,
 * not if the kernel is unpack-bound.
 *
 * Run with the ICD closure env from run_opencl_test.sh:
 *   OCL_ICD_VENDORS=tools/gpu/out/icd LD_LIBRARY_PATH=tools/gpu/out/icd \
 *       tools/gpu/out/fp16_probe
 * Build: clang -O2 tools/gpu/fp16_probe.c -o tools/gpu/out/fp16_probe -ldl
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <time.h>
#include <stdint.h>

typedef int cl_int;
typedef unsigned long long cl_bitfield;
typedef unsigned int cl_uint;
typedef void *cl_platform_id;
typedef void *cl_device_id;
typedef void *cl_context;
typedef void *cl_command_queue;
typedef void *cl_program;
typedef void *cl_kernel;
typedef void *cl_mem;
typedef void *cl_event;

typedef cl_int (*p_get_platforms)(cl_uint, cl_platform_id *, cl_uint *);
typedef cl_int (*p_get_devices)(cl_platform_id, cl_bitfield, cl_uint,
                                cl_device_id *, cl_uint *);
typedef cl_int (*p_get_dev_info)(cl_device_id, cl_bitfield, size_t, void *, size_t *);
typedef cl_context (*p_create_ctx)(const void *, cl_uint, const cl_device_id *,
                                   void (*)(void *, cl_uint, const char **, void *),
                                   void *, cl_int *);
typedef cl_command_queue (*p_create_q)(cl_context, cl_device_id, cl_bitfield, cl_int *);
typedef cl_program (*p_create_prog)(cl_context, cl_uint, const char **, const size_t *,
                                    cl_int *);
typedef cl_int (*p_build)(cl_program, cl_uint, const char *, const char *,
                          void (*)(void *, cl_uint, const char **, void *), void *);
typedef cl_int (*p_build_info)(cl_program, cl_device_id, cl_bitfield, size_t,
                               void *, size_t *);
typedef cl_kernel (*p_create_kernel)(cl_program, const char *, cl_int *);
typedef cl_int (*p_set_arg)(cl_kernel, cl_uint, size_t, const void *);
typedef cl_mem (*p_create_buf)(cl_context, cl_bitfield, size_t, void *, cl_int *);
typedef cl_int (*p_enqueue)(cl_command_queue, cl_kernel, cl_uint, const size_t *,
                            const size_t *, const size_t *, cl_uint,
                            const cl_event *, cl_event *);
typedef cl_int (*p_finish)(cl_command_queue);

#define CL_SUCCESS 0
#define CL_DEVICE_TYPE_GPU (1ull << 2)
#define CL_DEVICE_MAX_COMPUTE_UNITS 0x1002
#define CL_DEVICE_MAX_WORK_GROUP_SIZE 0x1004
#define CL_PROGRAM_BUILD_LOG 0x1183
/* buffer flags following src/gpu.c's working convention on this driver */
#define CL_MEM_READ_ONLY 0x4
#define CL_MEM_WRITE_ONLY 0x2
#define CL_MEM_COPY_HOST_PTR 0x20

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* v2: raw half2 vector loads (not vload_half2, which returned float2 here),
 * and FOUR independent accumulators in both kernels - the v1 single-chain
 * version was latency-bound, so its ratio was ~1 by construction. */
static const char *SRC =
    "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
    "__kernel void fma_f32(__global const float *a, __global const float *b,"
    "                      __global float *y, const int n) {\n"
    "    int i = get_global_id(0);\n"
    "    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;\n"
    "    int k = 0;\n"
    "    for (; k + 4 <= n; k += 4) {\n"
    "        s0 = fma(a[k],     b[k],     s0);\n"
    "        s1 = fma(a[k + 1], b[k + 1], s1);\n"
    "        s2 = fma(a[k + 2], b[k + 2], s2);\n"
    "        s3 = fma(a[k + 3], b[k + 3], s3);\n"
    "    }\n"
    "    for (; k < n; k++) s0 = fma(a[k], b[k], s0);\n"
    "    y[i] = (s0 + s1) + (s2 + s3);\n"
    "}\n"
    "__kernel void fma_f16(__global const half2 *a, __global const half2 *b,"
    "                      __global float *y, const int n) {\n"
    "    int i = get_global_id(0);\n"
    "    half z = (half)0.0f;\n"
    "    half2 s0 = (half2)(z, z), s1 = (half2)(z, z);\n"
    "    half2 s2 = (half2)(z, z), s3 = (half2)(z, z);\n"
    "    int n2 = n / 2;\n"
    "    int k = 0;\n"
    "    for (; k + 4 <= n2; k += 4) {\n"
    "        half2 a0 = a[k],     b0 = b[k];\n"
    "        half2 a1 = a[k + 1], b1 = b[k + 1];\n"
    "        half2 a2 = a[k + 2], b2 = b[k + 2];\n"
    "        half2 a3 = a[k + 3], b3 = b[k + 3];\n"
    "        s0 = fma(a0, b0, s0);\n"
    "        s1 = fma(a1, b1, s1);\n"
    "        s2 = fma(a2, b2, s2);\n"
    "        s3 = fma(a3, b3, s3);\n"
    "    }\n"
    "    for (; k < n2; k++) s0 = fma(a[k], b[k], s0);\n"
    "    y[i] = (float)(s0.x + s0.y + s1.x + s1.y)\n"
    "         + (float)(s2.x + s2.y + s3.x + s3.y);\n"
    "}\n";

int main(void) {
    void *lib = dlopen("libOpenCL.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
#define SYM(t, var, real) t var = (t)dlsym(lib, real)
    SYM(p_get_platforms, get_platforms, "clGetPlatformIDs");
    SYM(p_get_devices, get_devices, "clGetDeviceIDs");
    SYM(p_get_dev_info, get_dev_info, "clGetDeviceInfo");
    SYM(p_create_ctx, create_ctx, "clCreateContext");
    SYM(p_create_q, create_q, "clCreateCommandQueue");
    SYM(p_create_prog, create_prog, "clCreateProgramWithSource");
    SYM(p_build, build, "clBuildProgram");
    SYM(p_build_info, build_info, "clGetProgramBuildInfo");
    SYM(p_create_kernel, create_kernel, "clCreateKernel");
    SYM(p_set_arg, set_arg, "clSetKernelArg");
    SYM(p_create_buf, create_buf, "clCreateBuffer");
    SYM(p_enqueue, enqueue, "clEnqueueNDRangeKernel");
    SYM(p_finish, finish, "clFinish");
#undef SYM

    cl_uint nplat = 0;
    if (get_platforms(0, NULL, &nplat) != CL_SUCCESS || !nplat) return 1;
    cl_platform_id plat;
    get_platforms(1, &plat, &nplat);
    cl_device_id dev;
    cl_uint ndev = 0;
    if (get_devices(plat, CL_DEVICE_TYPE_GPU, 0, NULL, &ndev) != CL_SUCCESS || !ndev) {
        fprintf(stderr, "no GPU\n"); return 1;
    }
    get_devices(plat, CL_DEVICE_TYPE_GPU, 1, &dev, &ndev);
    cl_uint cus = 0, wgs = 256;
    get_dev_info(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cus), &cus, NULL);
    get_dev_info(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(wgs), &wgs, NULL);

    cl_int cerr = CL_SUCCESS;
    cl_context ctx = create_ctx(NULL, 1, &dev, NULL, NULL, &cerr);
    cl_command_queue q = ctx ? create_q(ctx, dev, 0, &cerr) : NULL;
    if (!ctx || !q) { fprintf(stderr, "ctx/queue failed rc=0x%x\n", (unsigned)cerr); return 1; }
    const char *srcs[1] = { SRC };
    size_t srclens[1] = { strlen(SRC) };
    cl_program prog = create_prog(ctx, 1, srcs, srclens, NULL);
    cl_int brc = build(prog, 0, NULL, "", NULL, NULL);
    if (brc != CL_SUCCESS) {
        char log[4096] = {0};
        size_t lsz = 0;
        build_info(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, &lsz);
        cl_int status = -1;
        build_info(prog, dev, 0x1181 /* CL_PROGRAM_BUILD_STATUS */, sizeof(status), &status, NULL);
        fprintf(stderr, "build failed rc=0x%x status=%d loglen=%zu:\n%s\n",
                (unsigned)brc, status, lsz, log);
        return 1;
    }
    printf("device: %u CUs, max workgroup %u; f32+f16 kernels built OK\n", cus, wgs);

    const int N = 4096;               /* MACs per work-item */
    const int WI = (int)cus * 512;    /* work-items */
    const int ITER = 100;

    float *af = (float *)malloc((size_t)N * sizeof(float));
    float *bf = (float *)malloc((size_t)N * sizeof(float));
    for (int i = 0; i < N; i++) {
        af[i] = (float)((i % 97) - 48) * 0.01f;
        bf[i] = (float)((i % 53) - 26) * 0.02f;
    }
    static const uint16_t pats[4] = { 0x3C00, 0x3800, 0x3000, 0x2800 };
    uint16_t *ah = (uint16_t *)malloc((size_t)N * sizeof(uint16_t));
    for (int i = 0; i < N; i++) ah[i] = pats[i & 3];

    cl_int berr = CL_SUCCESS;
    cl_mem bufA = create_buf(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)N * sizeof(float), af, &berr);
    cl_mem bufB = create_buf(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)N * sizeof(float), bf, &berr);
    cl_mem bufH = create_buf(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)N * sizeof(uint16_t), ah, &berr);
    cl_mem bufY = create_buf(ctx, CL_MEM_WRITE_ONLY, (size_t)WI * sizeof(float), NULL, &berr);
    if (!bufA || !bufB || !bufH || !bufY) {
        fprintf(stderr, "buffer alloc failed rc=0x%x (A=%p B=%p H=%p Y=%p)\n",
                (unsigned)berr, bufA, bufB, bufH, bufY);
        return 1;
    }

    cl_int n = N;
    double rate[2];
    for (int i = 0; i < 2; i++) {
        cl_int err = CL_SUCCESS;
        cl_kernel k = create_kernel(prog, i == 0 ? "fma_f32" : "fma_f16", &err);
        if (err != CL_SUCCESS || !k) { fprintf(stderr, "kernel %d: 0x%x\n", i, (unsigned)err); return 1; }
        set_arg(k, 0, sizeof(cl_mem), i == 0 ? &bufA : &bufH);
        set_arg(k, 1, sizeof(cl_mem), i == 0 ? &bufB : &bufH);
        set_arg(k, 2, sizeof(cl_mem), &bufY);
        set_arg(k, 3, sizeof(cl_int), &n);
        size_t gws = (size_t)WI, lws = wgs < 256 ? wgs : 256;
        for (int w = 0; w < 3; w++)
            enqueue(q, k, 1, NULL, &gws, &lws, 0, NULL, NULL);
        finish(q);
        double t0 = now_sec();
        for (int it = 0; it < ITER; it++)
            enqueue(q, k, 1, NULL, &gws, &lws, 0, NULL, NULL);
        finish(q);
        double dt = now_sec() - t0;
        rate[i] = (double)WI * N * ITER / dt;
        printf("%s: %8.3f s for %d iters -> %.2f GMAC/s\n",
               i == 0 ? "fma_f32" : "fma_f16", dt, ITER, rate[i] / 1e9);
    }
    printf("half2 vs float FMA rate ratio: %.2fx\n", rate[1] / rate[0]);
    printf(rate[1] / rate[0] >= 1.7
           ? "verdict: fp16 FMA is ~2x - an fp16 dequant head kernel is worth writing\n"
           : "verdict: fp16 FMA is NOT meaningfully faster - skip the fp16 head rewrite (P4)\n");
    return 0;
}
