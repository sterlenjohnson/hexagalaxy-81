/* gx_probe2: cached dma-buf (system heap) shared CPU<->GPU.
 * mode via argv[2]: k = cl_khr_external_memory_dma_buf import,
 * q<hex type> = cl_qcom_ext_host_ptr (struct {type, policy, fd, hostptr}), policy IOCOHERENT.
 * Checks CPU read BW of the mmap, GPU sees CPU writes (several rounds, no sync), O_DIRECT. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
typedef int32_t cl_int; typedef uint32_t cl_uint; typedef uint64_t cl_ulong;
typedef void *cl_platform_id, *cl_device_id, *cl_context, *cl_command_queue, *cl_mem, *cl_program, *cl_kernel;
static struct {
    cl_int (*GetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
    cl_int (*GetDeviceIDs)(cl_platform_id, cl_ulong, cl_uint, cl_device_id *, cl_uint *);
    cl_int (*GetDeviceInfo)(cl_device_id, cl_uint, size_t, void *, size_t *);
    cl_context (*CreateContext)(void *, cl_uint, cl_device_id *, void *, void *, cl_int *);
    cl_command_queue (*CreateCommandQueue)(cl_context, cl_device_id, cl_ulong, cl_int *);
    cl_mem (*CreateBuffer)(cl_context, cl_ulong, size_t, void *, cl_int *);
    cl_mem (*CreateBufferWithProperties)(cl_context, const cl_ulong *, cl_ulong, size_t, void *, cl_int *);
    cl_program (*CreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *);
    cl_int (*BuildProgram)(cl_program, cl_uint, cl_device_id *, const char *, void *, void *);
    cl_kernel (*CreateKernel)(cl_program, const char *, cl_int *);
    cl_int (*SetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
    cl_int (*EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *, cl_uint, void *, void *);
    cl_int (*EnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void *, cl_uint, void *, void *);
} cl;
struct dma_heap_allocation_data { uint64_t len; uint32_t fd; uint32_t fd_flags; uint64_t heap_flags; };
#define DMA_HEAP_IOCTL_ALLOC _IOWR('H', 0x0, struct dma_heap_allocation_data)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static long rss_mb(void) { FILE *f = fopen("/proc/self/statm", "r"); long a, b; fscanf(f, "%ld %ld", &a, &b); fclose(f); return b * 4096 / 1048576; }
static const char *src = "__kernel void sum(__global const uint *a, const ulong off, const int n, __global uint *o) {"
    " uint s = 0; for (int i = get_local_id(0); i < n; i += 64) s += a[off / 4 + i]; "
    " __local uint r[64]; r[get_local_id(0)] = s; barrier(CLK_LOCAL_MEM_FENCE);"
    " if (get_local_id(0) == 0) { uint t = 0; for (int i = 0; i < 64; i++) t += r[i]; o[0] = t; } }";
int main(int argc, char **argv) {
    void *lib = dlopen("libOpenCL.so", RTLD_NOW);
#define L(f) *(void **)&cl.f = dlsym(lib, "cl" #f)
    L(GetPlatformIDs); L(GetDeviceIDs); L(GetDeviceInfo); L(CreateContext); L(CreateCommandQueue); L(CreateBuffer);
    L(CreateBufferWithProperties); L(CreateProgramWithSource); L(BuildProgram); L(CreateKernel); L(SetKernelArg);
    L(EnqueueNDRangeKernel); L(EnqueueReadBuffer);
    cl_platform_id p; cl_device_id d; cl_int err;
    cl.GetPlatformIDs(1, &p, NULL); cl.GetDeviceIDs(p, 4, 1, &d, NULL);
    cl_uint pad = 0; cl.GetDeviceInfo(d, 0x40A0, 4, &pad, NULL);
    cl_context ctx = cl.CreateContext(NULL, 1, &d, NULL, NULL, &err);
    cl_command_queue q = cl.CreateCommandQueue(ctx, d, 0, &err);
    size_t N = (size_t)(atof(argv[3]) * 1073741824.0);
    int hfd = open("/dev/dma_heap/system", O_RDONLY | O_CLOEXEC);
    if (hfd < 0) { printf("open heap: %s\n", strerror(errno)); return 1; }
    struct dma_heap_allocation_data ad = { .len = N + pad, .fd_flags = O_RDWR | O_CLOEXEC };
    double t0 = now();
    if (ioctl(hfd, DMA_HEAP_IOCTL_ALLOC, &ad)) { printf("alloc %.2f GB: %s\n", N / 1073741824.0, strerror(errno)); return 1; }
    printf("dmabuf %.2f GB fd %d in %.1f ms, ext pad %u, rss %ld MB\n", N / 1073741824.0, ad.fd, (now() - t0) * 1e3, pad, rss_mb());
    unsigned char *m = mmap(NULL, N + pad, PROT_READ | PROT_WRITE, MAP_SHARED, ad.fd, 0);
    if (m == MAP_FAILED) { printf("mmap: %s\n", strerror(errno)); return 1; }
    cl_mem b = NULL;
    if (argv[2][0] == 'k') {
        cl_ulong props[] = { 0x2067 /* CL_EXTERNAL_MEMORY_HANDLE_DMA_BUF_KHR */, (cl_ulong)ad.fd, 0 };
        b = cl.CreateBufferWithProperties(ctx, props, 1 /* RW */, N, NULL, &err);
    } else {
        struct { cl_uint type, policy; int fd; int _pad; void *hp; } ext = { (cl_uint)strtoul(argv[2] + 1, 0, 16), 0x40A9, ad.fd, 0, m };
        if (argc > 4) ext.policy = (cl_uint)strtoul(argv[4], 0, 16);
        b = cl.CreateBuffer(ctx, 1 | (1 << 3) | (1 << 29) /* RW|USE_HOST_PTR|EXT_HOST_PTR */, N, &ext, &err);
    }
    printf("import %s: err %d, rss %ld MB\n", argv[2], err, rss_mb());
    if (err) return 1;
    {
        size_t R = (size_t)256 << 20; memset(m, 1, R);
        const uint64_t *s = (const uint64_t *)m; double best = 1e9; uint64_t acc = 0;
        for (int r = 0; r < 3; r++) { double a = now();
            for (size_t i = 0; i < R / 8; i += 4) acc += s[i] ^ s[i + 1] ^ s[i + 2] ^ s[i + 3];
            double dt = now() - a; if (dt < best) best = dt; }
        printf("CPU read through dmabuf mmap: %.1f GB/s (%d)\n", R / best / 1e9, (int)(acc & 1));
    }
    cl_program pr = cl.CreateProgramWithSource(ctx, 1, &src, NULL, &err); cl.BuildProgram(pr, 1, &d, "", NULL, NULL);
    cl_kernel k = cl.CreateKernel(pr, "sum", &err);
    cl_mem o = cl.CreateBuffer(ctx, 1, 4, NULL, &err);
    int bad = 0, n = 16384;
    for (int round = 0; round < 40; round++) {
        size_t off = ((size_t)(rand() % (int)(N >> 20)) << 20) & ~(size_t)63;
        if (off + 4 * n > N) off = 0;
        uint32_t ref = 0, *w = (uint32_t *)(m + off);
        if (round == 39) {   /* O_DIRECT DMA write instead of CPU stores */
            int fd = open(argv[1], O_RDONLY | O_DIRECT);
            ssize_t r = pread(fd, w, 4 * n, (off_t)round << 20); close(fd);
            if (r != 4 * n) printf("pread %zd %s\n", r, strerror(errno));
        } else for (int i = 0; i < n; i++) w[i] = (uint32_t)rand();
        for (int i = 0; i < n; i++) ref += w[i];
        cl_ulong ov = off;
        cl.SetKernelArg(k, 0, sizeof b, &b); cl.SetKernelArg(k, 1, 8, &ov); cl.SetKernelArg(k, 2, 4, &n); cl.SetKernelArg(k, 3, sizeof o, &o);
        size_t gl = 64; cl.EnqueueNDRangeKernel(q, k, 1, NULL, &gl, &gl, 0, NULL, NULL);
        uint32_t got = 0; cl.EnqueueReadBuffer(q, o, 1, 0, 4, &got, 0, NULL, NULL);
        if (got != ref) bad++;
    }
    printf("GPU coherence: %d/40 rounds mismatched (round 39 = O_DIRECT)\n", bad);
    /* GPU read bandwidth over 256 MB */
    {
        int nn = 64 << 20; cl_ulong ov = 0; size_t gl = 64 * 1024, lc = 64;
        const char *s2 = "__kernel void bw(__global const uint4 *a, const int n, __global uint *o) {"
            " uint4 s = 0; for (int i = get_global_id(0); i < n; i += get_global_size(0)) s += a[i];"
            " if ((s.x ^ s.y ^ s.z ^ s.w) == 0x12345u) o[0] = 1; }";
        cl_program p2 = cl.CreateProgramWithSource(ctx, 1, &s2, NULL, &err); cl.BuildProgram(p2, 1, &d, "", NULL, NULL);
        cl_kernel k2 = cl.CreateKernel(p2, "bw", &err); int n4 = nn / 4 * 4 / 4;
        n4 = (int)(((size_t)256 << 20) / 16);
        cl.SetKernelArg(k2, 0, sizeof b, &b); cl.SetKernelArg(k2, 1, 4, &n4); cl.SetKernelArg(k2, 2, sizeof o, &o);
        double best = 1e9; uint32_t got;
        for (int r = 0; r < 5; r++) { double a = now(); cl.EnqueueNDRangeKernel(q, k2, 1, NULL, &gl, &lc, 0, NULL, NULL);
            cl.EnqueueReadBuffer(q, o, 1, 0, 4, &got, 0, NULL, NULL); double dt = now() - a; if (dt < best) best = dt; }
        printf("GPU read bandwidth: %.1f GB/s\n", 268435456.0 / best / 1e9); (void)ov;
    }
    return 0;
}
