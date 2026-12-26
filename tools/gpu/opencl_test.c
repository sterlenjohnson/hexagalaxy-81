/*
 * Minimal OpenCL 3.0 compute proof for the Adreno 840 GPU on the Fold 8
 * Ultra, loaded from app-private copies of the vendor graphics libraries.
 *
 * No OpenCL headers are required: the ICD entry points are resolved with
 * dlsym(), and two small kernels (fp32 GEMV + int8 dot product) are compiled
 * by the Adreno compiler at runtime and validated against CPU results.
 */

#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef void *cl_platform_id;
typedef void *cl_device_id;
typedef void *cl_context;
typedef void *cl_command_queue;
typedef void *cl_program;
typedef void *cl_kernel;
typedef void *cl_mem;
typedef void *cl_event;
typedef int32_t cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef uint64_t cl_bitfield;
typedef cl_bitfield cl_mem_flags;
typedef cl_bitfield cl_command_queue_properties;
typedef intptr_t cl_context_properties;

enum {
    CL_SUCCESS = 0,
    CL_DEVICE_TYPE_ALL = 0xFFFFFFFF,
    CL_DEVICE_TYPE_GPU = (1 << 2),
    CL_DEVICE_NAME = 0x102B,
    CL_DEVICE_VENDOR = 0x102C,
    CL_DRIVER_VERSION = 0x102D,
    CL_DEVICE_VERSION = 0x102F,
    CL_DEVICE_EXTENSIONS = 0x1030,
    CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002,
    CL_DEVICE_HOST_UNIFIED_MEMORY = 0x1035,
    CL_DEVICE_MAX_CLOCK_FREQUENCY = 0x100C,
    CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F,
    CL_DEVICE_LOCAL_MEM_SIZE = 0x1023,
    CL_MEM_READ_ONLY = (1 << 2),
    CL_MEM_WRITE_ONLY = (1 << 1),
    CL_MEM_COPY_HOST_PTR = (1 << 5),
    CL_PROGRAM_BUILD_LOG = 0x1183,
};

static void *cl_lib;

static void *cl_sym(const char *name) {
    void *p = dlsym(cl_lib, name);
    if (!p) {
        fprintf(stderr, "missing OpenCL symbol %s: %s\n", name, dlerror());
        exit(1);
    }
    return p;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

static void check(cl_int err, const char *what) {
    if (err != CL_SUCCESS) {
        fprintf(stderr, "%s failed: %d\n", what, err);
        exit(1);
    }
}

int main(void) {
    cl_lib = dlopen("libOpenCL.so", RTLD_NOW | RTLD_LOCAL);
    if (!cl_lib) {
        fprintf(stderr, "dlopen(libOpenCL.so): %s\n", dlerror());
        return 1;
    }

    cl_int (*p_clGetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *) =
        (cl_int (*)(cl_uint, cl_platform_id *, cl_uint *)) cl_sym("clGetPlatformIDs");
    cl_int (*p_clGetDeviceIDs)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id *, cl_uint *) =
        (cl_int (*)(cl_platform_id, cl_bitfield, cl_uint, cl_device_id *, cl_uint *)) cl_sym("clGetDeviceIDs");
    cl_int (*p_clGetDeviceInfo)(cl_device_id, cl_uint, size_t, void *, size_t *) =
        (cl_int (*)(cl_device_id, cl_uint, size_t, void *, size_t *)) cl_sym("clGetDeviceInfo");
    cl_context (*p_clCreateContext)(const cl_context_properties *, cl_uint, const cl_device_id *,
                                   void (*)(const char *, const void *, size_t, void *), void *) =
        (cl_context (*)(const cl_context_properties *, cl_uint, const cl_device_id *,
                        void (*)(const char *, const void *, size_t, void *), void *)) cl_sym("clCreateContext");
    cl_command_queue (*p_clCreateCommandQueue)(cl_context, cl_device_id, cl_command_queue_properties, cl_int *) =
        (cl_command_queue (*)(cl_context, cl_device_id, cl_command_queue_properties, cl_int *)) cl_sym("clCreateCommandQueue");
    cl_program (*p_clCreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *) =
        (cl_program (*)(cl_context, cl_uint, const char **, const size_t *, cl_int *)) cl_sym("clCreateProgramWithSource");
    cl_int (*p_clBuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *,
                               void (*)(cl_program, void *), void *) =
        (cl_int (*)(cl_program, cl_uint, const cl_device_id *, const char *,
                    void (*)(cl_program, void *), void *)) cl_sym("clBuildProgram");
    cl_int (*p_clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void *, size_t *) =
        (cl_int (*)(cl_program, cl_device_id, cl_uint, size_t, void *, size_t *)) cl_sym("clGetProgramBuildInfo");
    cl_kernel (*p_clCreateKernel)(cl_program, const char *, cl_int *) =
        (cl_kernel (*)(cl_program, const char *, cl_int *)) cl_sym("clCreateKernel");
    cl_mem (*p_clCreateBuffer)(cl_context, cl_mem_flags, size_t, void *, cl_int *) =
        (cl_mem (*)(cl_context, cl_mem_flags, size_t, void *, cl_int *)) cl_sym("clCreateBuffer");
    cl_int (*p_clSetKernelArg)(cl_kernel, cl_uint, size_t, const void *) =
        (cl_int (*)(cl_kernel, cl_uint, size_t, const void *)) cl_sym("clSetKernelArg");
    cl_int (*p_clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *,
                                      const size_t *, const size_t *, cl_uint, const cl_event *, cl_event *) =
        (cl_int (*)(cl_command_queue, cl_kernel, cl_uint, const size_t *,
                    const size_t *, const size_t *, cl_uint, const cl_event *, cl_event *)) cl_sym("clEnqueueNDRangeKernel");
    cl_int (*p_clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t,
                                     const void *, cl_uint, const cl_event *, cl_event *) =
        (cl_int (*)(cl_command_queue, cl_mem, cl_uint, size_t, size_t,
                    const void *, cl_uint, const cl_event *, cl_event *)) cl_sym("clEnqueueWriteBuffer");
    cl_int (*p_clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t,
                                    void *, cl_uint, const cl_event *, cl_event *) =
        (cl_int (*)(cl_command_queue, cl_mem, cl_uint, size_t, size_t,
                    void *, cl_uint, const cl_event *, cl_event *)) cl_sym("clEnqueueReadBuffer");
    cl_int (*p_clFinish)(cl_command_queue) =
        (cl_int (*)(cl_command_queue)) cl_sym("clFinish");
    cl_int (*p_clReleaseMemObject)(cl_mem) =
        (cl_int (*)(cl_mem)) cl_sym("clReleaseMemObject");
    cl_int (*p_clReleaseKernel)(cl_kernel) =
        (cl_int (*)(cl_kernel)) cl_sym("clReleaseKernel");
    cl_int (*p_clReleaseProgram)(cl_program) =
        (cl_int (*)(cl_program)) cl_sym("clReleaseProgram");
    cl_int (*p_clReleaseCommandQueue)(cl_command_queue) =
        (cl_int (*)(cl_command_queue)) cl_sym("clReleaseCommandQueue");
    cl_int (*p_clReleaseContext)(cl_context) =
        (cl_int (*)(cl_context)) cl_sym("clReleaseContext");

    cl_platform_id platform = NULL;
    cl_uint nplat = 0;
    check(p_clGetPlatformIDs(1, &platform, &nplat), "clGetPlatformIDs");
    if (nplat < 1) return 1;

    cl_device_id device = NULL;
    cl_uint ndev = 0;
    check(p_clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 1, &device, &ndev), "clGetDeviceIDs");
    if (ndev < 1) return 1;

    char name[256] = {0}, vendor[256] = {0}, version[256] = {0}, driver[256] = {0};
    cl_uint cu = 0, unified = 0;
    cl_ulong gmem = 0, lmem = 0;
    p_clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(name), name, NULL);
    p_clGetDeviceInfo(device, CL_DEVICE_VENDOR, sizeof(vendor), vendor, NULL);
    p_clGetDeviceInfo(device, CL_DEVICE_VERSION, sizeof(version), version, NULL);
    p_clGetDeviceInfo(device, CL_DRIVER_VERSION, sizeof(driver), driver, NULL);
    p_clGetDeviceInfo(device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, NULL);
    p_clGetDeviceInfo(device, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified), &unified, NULL);
    p_clGetDeviceInfo(device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gmem), &gmem, NULL);
    p_clGetDeviceInfo(device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(lmem), &lmem, NULL);

    printf("GPU OpenCL device: %s | %s\n", name, vendor);
    printf("  version: %s\n  driver:  %s\n", version, driver);
    printf("  compute units: %u | host unified memory: %u | global mem: %llu MiB | local mem: %llu KiB\n",
           cu, unified, (unsigned long long) (gmem >> 20), (unsigned long long) (lmem >> 10));

    cl_int err = CL_SUCCESS;
    cl_context ctx = p_clCreateContext(NULL, 1, &device, NULL, NULL);
    if (!ctx) { fprintf(stderr, "clCreateContext failed\n"); return 1; }
    cl_command_queue queue = p_clCreateCommandQueue(ctx, device, 0, &err);
    check(err, "clCreateCommandQueue");

    static const char *src =
        "__kernel void gemv_f32(__global const float *A, __global const float *x,\n"
        "                      __global float *y, const int n) {\n"
        "    int i = get_global_id(0);\n"
        "    float acc = 0.0f;\n"
        "    for (int j = 0; j < n; j++) acc += A[i * n + j] * x[j];\n"
        "    y[i] = acc;\n"
        "}\n"
        "__kernel void dot_i8(__global const char *A, __global const char *x,\n"
        "                    __global int *y, const int n) {\n"
        "    int i = get_global_id(0);\n"
        "    int acc = 0;\n"
        "    for (int j = 0; j < n; j++) acc += (int) A[i * n + j] * (int) x[j];\n"
        "    y[i] = acc;\n"
        "}\n";

    cl_program program = p_clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
    check(err, "clCreateProgramWithSource");
    err = p_clBuildProgram(program, 1, &device, "-cl-std=CL3.0", NULL, NULL);
    if (err != CL_SUCCESS) {
        char log[8192] = {0};
        p_clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, NULL);
        fprintf(stderr, "clBuildProgram failed: %d\n%s\n", err, log);
        return 1;
    }

    cl_kernel kg = p_clCreateKernel(program, "gemv_f32", &err);
    check(err, "clCreateKernel(gemv_f32)");
    cl_kernel kd = p_clCreateKernel(program, "dot_i8", &err);
    check(err, "clCreateKernel(dot_i8)");

    /* ---- fp32 GEMV validation ---- */
    const int gn = 512;
    const int grows = 512;
    float *A = (float *) malloc(sizeof(float) * (size_t) gn * grows);
    float *x = (float *) malloc(sizeof(float) * gn);
    float *y = (float *) malloc(sizeof(float) * grows);
    float *yref = (float *) malloc(sizeof(float) * grows);
    for (int i = 0; i < gn * grows; i++) A[i] = (float) ((i % 17) - 8) * 0.0625f;
    for (int i = 0; i < gn; i++) x[i] = (float) ((i % 13) - 6) * 0.125f;
    for (int i = 0; i < grows; i++) {
        double acc = 0;
        for (int j = 0; j < gn; j++) acc += (double) A[(size_t) i * gn + j] * x[j];
        yref[i] = (float) acc;
    }

    cl_mem dA = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                 sizeof(float) * (size_t) gn * grows, A, &err);
    check(err, "clCreateBuffer(A)");
    cl_mem dx = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                 sizeof(float) * gn, x, &err);
    check(err, "clCreateBuffer(x)");
    cl_mem dy = p_clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, sizeof(float) * grows, NULL, &err);
    check(err, "clCreateBuffer(y)");

    p_clSetKernelArg(kg, 0, sizeof(cl_mem), &dA);
    p_clSetKernelArg(kg, 1, sizeof(cl_mem), &dx);
    p_clSetKernelArg(kg, 2, sizeof(cl_mem), &dy);
    p_clSetKernelArg(kg, 3, sizeof(int), &gn);

    size_t global_g = (size_t) grows;
    const int reps = 50;
    double t0 = now_sec();
    for (int r = 0; r < reps; r++) {
        check(p_clEnqueueNDRangeKernel(queue, kg, 1, NULL, &global_g, NULL, 0, NULL, NULL),
              "clEnqueueNDRangeKernel(gemv)");
    }
    check(p_clFinish(queue), "clFinish(gemv)");
    double tgemv = now_sec() - t0;

    check(p_clEnqueueReadBuffer(queue, dy, 1, 0, sizeof(float) * grows, y, 0, NULL, NULL),
          "clEnqueueReadBuffer(y)");
    check(p_clFinish(queue), "clFinish(read)");
    double max_rel = 0;
    for (int i = 0; i < grows; i++) {
        double d = fabs((double) y[i] - (double) yref[i]);
        double r = d / (1.0 + fabs((double) yref[i]));
        if (r > max_rel) max_rel = r;
    }
    printf("GEMV f32 %dx%d: max_rel_err=%.3e | %d reps in %.3f ms (%.2f GFLOP/s)\n",
           grows, gn, max_rel, reps, tgemv * 1e3,
           (2.0 * grows * gn * reps) / tgemv / 1e9);

    /* ---- int8 dot-product validation ---- */
    const int dn = 4096;
    const int drows = 256;
    signed char *ia = (signed char *) malloc((size_t) dn * drows);
    signed char *ix = (signed char *) malloc(dn);
    int *iy = (int *) malloc(sizeof(int) * drows);
    int *iyref = (int *) malloc(sizeof(int) * drows);
    for (int i = 0; i < dn * drows; i++) ia[i] = (signed char) ((i % 31) - 15);
    for (int i = 0; i < dn; i++) ix[i] = (signed char) ((i % 19) - 9);
    double cpu0 = now_sec();
    for (int i = 0; i < drows; i++) {
        int acc = 0;
        for (int j = 0; j < dn; j++) acc += (int) ia[(size_t) i * dn + j] * (int) ix[j];
        iyref[i] = acc;
    }
    double t_cpu_dot = now_sec() - cpu0;

    cl_mem dIA = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                  (size_t) dn * drows, ia, &err);
    check(err, "clCreateBuffer(ia)");
    cl_mem dIX = p_clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                  dn, ix, &err);
    check(err, "clCreateBuffer(ix)");
    cl_mem dIY = p_clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, sizeof(int) * drows, NULL, &err);
    check(err, "clCreateBuffer(iy)");
    p_clSetKernelArg(kd, 0, sizeof(cl_mem), &dIA);
    p_clSetKernelArg(kd, 1, sizeof(cl_mem), &dIX);
    p_clSetKernelArg(kd, 2, sizeof(cl_mem), &dIY);
    p_clSetKernelArg(kd, 3, sizeof(int), &dn);

    size_t global_d = (size_t) drows;
    t0 = now_sec();
    for (int r = 0; r < reps; r++) {
        check(p_clEnqueueNDRangeKernel(queue, kd, 1, NULL, &global_d, NULL, 0, NULL, NULL),
              "clEnqueueNDRangeKernel(dot_i8)");
    }
    check(p_clFinish(queue), "clFinish(dot_i8)");
    double tdot = now_sec() - t0;

    check(p_clEnqueueReadBuffer(queue, dIY, 1, 0, sizeof(int) * drows, iy, 0, NULL, NULL),
          "clEnqueueReadBuffer(iy)");
    check(p_clFinish(queue), "clFinish(read iy)");
    int mismatches = 0;
    for (int i = 0; i < drows; i++) if (iy[i] != iyref[i]) mismatches++;
    printf("dot_i8 %dx%d: mismatches=%d/%d | %d reps in %.3f ms (%.2f GOPS/s), cpu ref %.3f ms\n",
           drows, dn, mismatches, drows, reps, tdot * 1e3,
           (2.0 * drows * dn * reps) / tdot / 1e9, t_cpu_dot * 1e3);

    p_clReleaseMemObject(dA); p_clReleaseMemObject(dx); p_clReleaseMemObject(dy);
    p_clReleaseMemObject(dIA); p_clReleaseMemObject(dIX); p_clReleaseMemObject(dIY);
    p_clReleaseKernel(kg); p_clReleaseKernel(kd);
    p_clReleaseProgram(program); p_clReleaseCommandQueue(queue); p_clReleaseContext(ctx);
    free(A); free(x); free(y); free(yref);
    free(ia); free(ix); free(iy); free(iyref);

    if (max_rel > 2e-3 || mismatches != 0) {
        fprintf(stderr, "GPU validation FAILED\n");
        return 1;
    }
    printf("PASS: Adreno 840 GPU executed and validated OpenCL kernels\n");
    return 0;
}
