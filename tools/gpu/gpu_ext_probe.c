/* gpu_ext_probe.c - list the Adreno OpenCL device's extensions and version:
 * which native data types does this GPU actually expose (fp16? int8? bf16?
 * fp8/mx?)? Run with the ICD closure env from run_opencl_test.sh:
 *   OCL_ICD_VENDORS=tools/gpu/out/icd LD_LIBRARY_PATH=tools/gpu/out/icd \
 *       tools/gpu/out/gpu_ext_probe
 * Build: clang -O2 tools/gpu/gpu_ext_probe.c -o tools/gpu/out/gpu_ext_probe -ldl
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>

typedef void *cl_platform_id;
typedef void *cl_device_id;
typedef unsigned int cl_uint;
typedef unsigned long long cl_bitfield;
typedef long long cl_long;
typedef int cl_int;

#define CL_DEVICE_TYPE_GPU          (1UL << 2)
#define CL_DEVICE_MAX_COMPUTE_UNITS 0x1002
#define CL_DEVICE_NAME              0x102B
#define CL_DRIVER_VERSION           0x102D
#define CL_DEVICE_VERSION           0x102F
#define CL_DEVICE_EXTENSIONS        0x1030

typedef cl_int (*pfn_platform_ids)(cl_uint, cl_platform_id *, cl_uint *);
typedef cl_int (*pfn_device_ids)(cl_platform_id, cl_bitfield, cl_uint,
                                 cl_device_id *, cl_uint *);
typedef cl_int (*pfn_device_info)(cl_device_id, cl_bitfield, size_t, void *,
                                  size_t *);

int main(void) {
    void *lib = dlopen("libOpenCL.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    pfn_platform_ids ids = (pfn_platform_ids)dlsym(lib, "clGetPlatformIDs");
    pfn_device_ids dids = (pfn_device_ids)dlsym(lib, "clGetDeviceIDs");
    pfn_device_info dinfo = (pfn_device_info)dlsym(lib, "clGetDeviceInfo");
    if (!ids || !dids || !dinfo) { fprintf(stderr, "missing symbols\n"); return 1; }

    cl_uint nplat = 0;
    if (ids(0, NULL, &nplat) != 0 || nplat == 0) { fprintf(stderr, "no platform\n"); return 1; }
    cl_platform_id plats[8];
    ids(nplat < 8 ? nplat : 8, plats, &nplat);

    for (cl_uint p = 0; p < nplat; p++) {
        char name[256] = {0};
        dinfo(plats[p], CL_DEVICE_NAME, sizeof(name), name, NULL);
        printf("platform %u: %s\n", p, name);

        cl_uint ndev = 0;
        if (dids(plats[p], CL_DEVICE_TYPE_GPU, 0, NULL, &ndev) != 0 || ndev == 0)
            continue;
        cl_device_id devs[4];
        dids(plats[p], CL_DEVICE_TYPE_GPU, 4, devs, &ndev);
        for (cl_uint d = 0; d < ndev; d++) {
            char name[256] = {0}, ver[256] = {0}, drv[256] = {0}, ext[8192] = {0};
            cl_uint cus = 0;
            dinfo(devs[d], CL_DEVICE_NAME, sizeof(name), name, NULL);
            dinfo(devs[d], CL_DEVICE_VERSION, sizeof(ver), ver, NULL);
            dinfo(devs[d], CL_DRIVER_VERSION, sizeof(drv), drv, NULL);
            dinfo(devs[d], CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cus), &cus, NULL);
            dinfo(devs[d], CL_DEVICE_EXTENSIONS, sizeof(ext), ext, NULL);
            printf("device %u: %s\n  version: %s\n  driver:  %s\n  CUs: %u\n",
                   d, name, ver, drv, cus);
            printf("  extensions:\n");
            /* split on spaces and print one per line, flagging datatype-relevant ones */
            const char *s = ext;
            while (*s) {
                const char *e = strchr(s, ' ');
                size_t len = e ? (size_t)(e - s) : strlen(s);
                char tok[128];
                if (len >= sizeof(tok)) len = sizeof(tok) - 1;
                memcpy(tok, s, len); tok[len] = 0;
                const char *flag = "";
                if (strstr(tok, "fp16") || strstr(tok, "half")) flag = "   <== fp16";
                else if (strstr(tok, "fp64") || strstr(tok, "double")) flag = "   <== fp64";
                else if (strstr(tok, "int8") || strstr(tok, "int64")) flag = "   <== int";
                else if (strstr(tok, "bf16") || strstr(tok, "bfloat")) flag = "   <== bf16";
                else if (strstr(tok, "fp8") || strstr(tok, "float8") ||
                         strstr(tok, "mxfp") || strstr(tok, "mx_")) flag = "   <== fp8/mx";
                else if (strstr(tok, "native")) flag = "   <== native";
                printf("    %s%s\n", tok, flag);
                if (!e) break;
                s = e + 1;
            }
        }
    }
    return 0;
}
