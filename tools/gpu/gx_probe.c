/* gx_probe: can the expert-cache arena be an OpenCL ALLOC_HOST_PTR buffer?
 * max alloc size; allocation time and RSS; O_DIRECT pread into the mapping;
 * a GPU kernel reading what the CPU/DMA wrote. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
typedef int32_t cl_int; typedef uint32_t cl_uint; typedef uint64_t cl_ulong;
typedef void *cl_platform_id, *cl_device_id, *cl_context, *cl_command_queue, *cl_mem, *cl_program, *cl_kernel, *cl_event;
static struct {
    cl_int (*GetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
    cl_int (*GetDeviceIDs)(cl_platform_id, cl_ulong, cl_uint, cl_device_id *, cl_uint *);
    cl_int (*GetDeviceInfo)(cl_device_id, cl_uint, size_t, void *, size_t *);
    cl_context (*CreateContext)(void *, cl_uint, cl_device_id *, void *, void *, cl_int *);
    cl_command_queue (*CreateCommandQueue)(cl_context, cl_device_id, cl_ulong, cl_int *);
    cl_mem (*CreateBuffer)(cl_context, cl_ulong, size_t, void *, cl_int *);
    void *(*EnqueueMapBuffer)(cl_command_queue, cl_mem, cl_uint, cl_ulong, size_t, size_t, cl_uint, void *, void *, cl_int *);
    cl_program (*CreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *);
    cl_int (*BuildProgram)(cl_program, cl_uint, cl_device_id *, const char *, void *, void *);
    cl_kernel (*CreateKernel)(cl_program, const char *, cl_int *);
    cl_int (*SetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
    cl_int (*EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *, cl_uint, void *, void *);
    cl_int (*EnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void *, cl_uint, void *, void *);
    cl_int (*Finish)(cl_command_queue);
} cl;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static long rss_mb(void) { FILE *f = fopen("/proc/self/statm", "r"); long a, b; fscanf(f, "%ld %ld", &a, &b); fclose(f); return b * 4096 / 1048576; }
static const char *src = "__kernel void sum(__global const uint *a, const ulong off, __global uint *o) {"
    " uint s = 0; for (int i = get_local_id(0); i < 4096; i += 64) s += a[off / 4 + i]; "
    " __local uint r[64]; r[get_local_id(0)] = s; barrier(CLK_LOCAL_MEM_FENCE);"
    " if (get_local_id(0) == 0) { uint t = 0; for (int i = 0; i < 64; i++) t += r[i]; o[0] = t; } }";
int main(int argc, char **argv) {
    void *lib = dlopen("libOpenCL.so", RTLD_NOW); if (!lib) { printf("dlopen fail\n"); return 1; }
#define L(f) *(void **)&cl.f = dlsym(lib, "cl" #f)
    L(GetPlatformIDs); L(GetDeviceIDs); L(GetDeviceInfo); L(CreateContext); L(CreateCommandQueue); L(CreateBuffer);
    L(EnqueueMapBuffer); L(CreateProgramWithSource); L(BuildProgram); L(CreateKernel); L(SetKernelArg);
    L(EnqueueNDRangeKernel); L(EnqueueReadBuffer); L(Finish);
    cl_platform_id p; cl_device_id d; cl_int err;
    cl.GetPlatformIDs(1, &p, NULL); cl.GetDeviceIDs(p, 4, 1, &d, NULL);
    cl_ulong maxa = 0, gm = 0; cl.GetDeviceInfo(d, 0x1010, 8, &maxa, NULL); cl.GetDeviceInfo(d, 0x101F, 8, &gm, NULL);
    printf("max alloc %.2f GB, global mem %.2f GB, rss %ld MB\n", maxa / 1e9, gm / 1e9, rss_mb());
    cl_context ctx = cl.CreateContext(NULL, 1, &d, NULL, NULL, &err);
    cl_command_queue q = cl.CreateCommandQueue(ctx, d, 0, &err);
    size_t want = (size_t)(argc > 2 ? atof(argv[2]) : 1.0) * 1073741824.0;
    double t0 = now();
    cl_mem b = cl.CreateBuffer(ctx, 1 << 2 | 1 << 4 /* READ_ONLY|ALLOC_HOST_PTR */, want, NULL, &err);
    printf("create %.2f GB: err %d, %.1f ms, rss %ld MB\n", want / 1073741824.0, err, (now() - t0) * 1e3, rss_mb());
    if (err) return 1;
    t0 = now();
    unsigned char *m = cl.EnqueueMapBuffer(q, b, 1, 3, 0, want, 0, NULL, NULL, &err);
    printf("map: err %d, %.1f ms, ptr %p, rss %ld MB\n", err, (now() - t0) * 1e3, (void *)m, rss_mb());
    int fd = open(argv[1], O_RDONLY | O_DIRECT);
    size_t off = want - (16 << 20);
    ssize_t n = pread(fd, m + off, 1 << 20, 64 << 20);
    printf("O_DIRECT pread into mapping: %zd (%s)\n", n, n < 0 ? strerror(errno) : "ok");
    if (n < 0) { int fb = open(argv[1], O_RDONLY); n = pread(fb, m + off, 1 << 20, 64 << 20); printf("buffered pread: %zd\n", n); }
    uint32_t ref = 0; for (int i = 0; i < 4096; i++) ref += ((uint32_t *)(m + off))[i];
    cl_program pr = cl.CreateProgramWithSource(ctx, 1, &src, NULL, &err); cl.BuildProgram(pr, 1, &d, "", NULL, NULL);
    cl_kernel k = cl.CreateKernel(pr, "sum", &err);
    cl_mem o = cl.CreateBuffer(ctx, 1, 4, NULL, &err); cl_ulong offv = off;
    cl.SetKernelArg(k, 0, sizeof b, &b); cl.SetKernelArg(k, 1, 8, &offv); cl.SetKernelArg(k, 2, sizeof o, &o);
    size_t gl = 64; cl.EnqueueNDRangeKernel(q, k, 1, NULL, &gl, &gl, 0, NULL, NULL);
    uint32_t got = 0; cl.EnqueueReadBuffer(q, o, 1, 0, 4, &got, 0, NULL, NULL);
    {   /* CPU read bandwidth: mapping vs anonymous memory, 256 MB, 3 passes */
        size_t N = (size_t)256 << 20; unsigned char *an = malloc(N); memset(an, 1, N); memset(m, 1, N);
        for (int w = 0; w < 2; w++) {
            const uint64_t *src = (const uint64_t *)(w ? an : m); double best = 1e9; uint64_t acc = 0;
            for (int r = 0; r < 3; r++) { double a = now();
                for (size_t i = 0; i < N / 8; i += 4) acc += src[i] ^ src[i + 1] ^ src[i + 2] ^ src[i + 3];
                double dt = now() - a; if (dt < best) best = dt; }
            printf("CPU read %s: %.1f GB/s (%llu)\n", w ? "malloc " : "cl map ", N / best / 1e9, (unsigned long long)(acc & 1));
        }
    }
    printf("GPU sum %08x vs CPU %08x: %s; rss %ld MB\n", got, ref, got == ref ? "MATCH" : "MISMATCH", rss_mb());
    return 0;
}
