// Probe what a plain Termux app can actually reach on this phone's DSP/NPU.
// Build: clang -O2 -o npu_probe npu_probe.c -ldl
#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <dlfcn.h>

static void try_node(const char *p) {
    struct stat st;
    int rc = stat(p, &st);
    if (rc) { printf("stat  %-34s FAIL errno=%d (%s)\n", p, errno, strerror(errno)); }
    else    { printf("stat  %-34s ok mode=%o\n", p, (unsigned)(st.st_mode & 07777)); }
    int fd = open(p, O_RDWR | O_CLOEXEC);
    if (fd < 0) printf("open  %-34s FAIL errno=%d (%s)\n", p, errno, strerror(errno));
    else { printf("open  %-34s OK fd=%d\n", p, fd); close(fd); }
}

static void try_lib(const char *p) {
    void *h = dlopen(p, RTLD_NOW | RTLD_LOCAL);
    printf("dlopen %-33s %s\n", p, h ? "OK" : dlerror());
    if (h) dlclose(h);
}

int main(void) {
    const char *nodes[] = {
        "/dev/fastrpc-cdsp", "/dev/fastrpc-cdsp-secure", "/dev/fastrpc-adsp",
        "/dev/fastrpc-nsp1000", "/dev/glink_pkt_data_cdsp", "/dev/kgsl-3d0",
        "/dev/dri/renderD128", NULL
    };
    for (int i = 0; nodes[i]; i++) try_node(nodes[i]);

    puts("");
    try_lib("libcdsprpc.so");
    try_lib("/vendor/lib64/libcdsprpc.so");
    try_lib("libQnnHtp.so");
    try_lib("libQnnSystem.so");
    try_lib("libSnpeHtpV81Stub.so");
    try_lib("/vendor/lib64/libSnpeHtpV81Stub.so");

    puts("");
    void *h = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (h) {
        void *sym = dlsym(h, "fastrpc_device_open");
        printf("dlsym fastrpc_device_open: %s\n", sym ? "present" : "missing");
        if (sym) {
            int (*fn)(const char *, int) = (int (*)(const char *, int))sym;
            int fd = fn("/dev/fastrpc-cdsp", 0);
            printf("fastrpc_device_open -> %d (%s)\n", fd, fd < 0 ? strerror(errno) : "ok");
        }
    }
    return 0;
}
