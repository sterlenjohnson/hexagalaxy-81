/* hvx_fp_probe_host.c - runs skel method 11 (v81 HVX float probe, see
 * fold8_skel.c hvx_fp_probe) and prints each test's lane-0 result.
 * Build/run: see run_fastrpc_test.sh (out/hvx_fp_probe_host). */
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
typedef struct { void *pv; size_t nLen; } remote_buf;
typedef union { remote_buf buf; uint32_t h; } remote_arg;
#define MAKE_SC(m, i, o) ((((uint32_t)(m)) & 0x1fu) << 24 | (((uint32_t)(i)) & 0xffu) << 16 | (((uint32_t)(o)) & 0xffu) << 8)
int main(void) {
    void *lib = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    int (*rsc)(uint32_t, void *, uint32_t) = dlsym(lib, "remote_session_control");
    int (*ropen)(const char *, uint64_t *) = dlsym(lib, "remote_handle64_open");
    int (*rclose)(uint64_t) = dlsym(lib, "remote_handle64_close");
    int (*rinv)(uint64_t, uint32_t, remote_arg *) = dlsym(lib, "remote_handle64_invoke");
    struct { int d, e; } um = { 3, 1 };
    if (!rsc || rsc(2, &um, sizeof um)) { fprintf(stderr, "unsigned PD enable failed\n"); return 1; }
    uint64_t hd = 0;
    if (ropen("file://libfold8_skel.so?fold8_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0", &hd) || !hd) {
        fprintf(stderr, "open failed\n"); return 1; }
    uint32_t in = 0, out[32] = {0};
    remote_arg a[2] = { {{ &in, 4 }}, {{ out, sizeof out }} };
    int rc = rinv(hd, MAKE_SC(11, 1, 1), a);
    rclose(hd);
    printf("rc=%#x magic=%#x\n", rc, out[31]);
    static const struct { const char *name; int kind; float expect; } T[] = {
        { "int->sf  (Vsf=Vw)",                    0, 3.0f },
        { "qf32=vadd(sf,sf) -> sf",               0, 3.75f },
        { "qf32=vmpy(sf,sf) -> sf",               0, 3.375f },
        { "qf32 chain mpy+add -> sf",             0, 7.125f },
        { "raw qf32 bits of a+b (stored)",        2, 0 },
        { "vgetqfext(a+b) 1 bit/byte",            2, 0 },
        { "sf->qf32(+0)->sf round trip",          0, 1.5f },
        { "qf32 accumulate 32x a*b -> sf",        0, 108.0f },
        { "sf=vadd(sf,sf)  [v79-only op]",        0, 3.75f },
        { "sf=vmpy(sf,sf)  [v79-only op]",        0, 3.375f },
        { "qf32 a+a -> sf -> w",                  1, 3 },
    };
    int fails = 0;
    for (int t = 0; t < 11; t++) {
        float f; memcpy(&f, &out[t], 4);
        const char *v = "";
        if (T[t].kind == 0) v = (f == T[t].expect) ? "OK" : "WRONG";
        if (T[t].kind == 1) v = ((int32_t) out[t] == (int32_t) T[t].expect) ? "OK" : "WRONG";
        if (T[t].kind != 2 && t != 8 && t != 9 && v[0] == 'W') fails++;
        printf("%2d %-34s bits=%08x  f=%-12g i=%-11d lanes-uniform=%s  %s\n", t, T[t].name,
               out[t], f, (int32_t) out[t], out[16 + t] ? "no" : "yes", v);
    }
    printf(fails ? "qf32 path: %d FAIL\n" : "qf32 path: ALL OK\n", fails);
    return rc != 0;
}
