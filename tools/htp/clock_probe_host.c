/* clock_probe_host.c - skel method 12: compare DSP clock-vote variants.
 * Each mode runs in a FRESH session (open/close) so votes don't stack:
 * 0 measure, 1 reference raw vote, 2 SDK-struct turbo vote, 0 again. */
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
typedef struct { void *pv; size_t nLen; } remote_buf;
typedef union { remote_buf buf; uint32_t h; } remote_arg;
#define MAKE_SC(m, i, o) ((((uint32_t)(m)) & 0x1fu) << 24 | (((uint32_t)(i)) & 0xffu) << 16 | (((uint32_t)(o)) & 0xffu) << 8)
#include <stdlib.h>
#include <unistd.h>
int main(int argc, char **argv) {
    /* argv: optional mode list, e.g. "0" (measure only) or "2 0" */
    void *lib = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return 1;
    int (*rsc)(uint32_t, void *, uint32_t) = dlsym(lib, "remote_session_control");
    int (*ropen)(const char *, uint64_t *) = dlsym(lib, "remote_handle64_open");
    int (*rclose)(uint64_t) = dlsym(lib, "remote_handle64_close");
    int (*rinv)(uint64_t, uint32_t, remote_arg *) = dlsym(lib, "remote_handle64_invoke");
    struct { int d, e; } um = { 3, 1 };
    if (rsc(2, &um, sizeof um)) return 1;
    uint64_t hd = 0;
    if (ropen("file://libfold8_skel.so?fold8_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0", &hd) || !hd) return 1;
    const char *name[] = { "measure", "ref-raw vote", "SDK turbo vote", "release(dcvs on)" };
    uint32_t modes[16] = { 0, 1, 0, 2, 0, 3, 0 };
    int nm = 7;
    if (argc > 1) { nm = 0; for (int i = 1; i < argc && nm < 16; i++) modes[nm++] = (uint32_t) atoi(argv[i]); }
    for (int k = 0; k < nm; k++) {
        uint32_t mode = modes[k], o[16] = {0};
        remote_arg a[2] = { {{ &mode, 4 }}, {{ o, sizeof o }} };
        int rc = rinv(hd, MAKE_SC(12, 1, 1), a);
        double us = o[4] / 19.2;   /* QTimer 19.2 MHz */
        printf("%-18s rc=%d vote_rc=%d/%d clk %4.0f -> %4.0f MHz | 4M dep-adds %.0f us = %.0f MHz eff, pcycles %u\n",
               name[mode], rc, (int)o[0], (int)o[1], o[2] / 1e6, o[3] / 1e6, us, us > 0 ? 4e6 / us : 0, o[5]);
        if (k == 0)
            printf("  layout: dcvs_v3@%u set_latency@%u set_core@%u core@%u set_bus@%u bus@%u set_sleep@%u sizeof=%u magic=%#x\n",
                   o[6], o[7], o[8], o[9], o[10], o[11], o[12], o[13], o[15]);
    }
    rclose(hd);
    return 0;
}
