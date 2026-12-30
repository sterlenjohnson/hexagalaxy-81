/* Partial packed panels must not load a nonexistent second eight-row group. */
#include "quant.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define K 32

static uint32_t canonical_half_pair(uint32_t x) {
    uint32_t lo = x & 0xffff, hi = x >> 16;
    if (!(lo & 0x7fff)) lo = 0;             /* +0 and -0 are equivalent */
    if (!(hi & 0x7fff)) hi = 0;
    return lo | (hi << 16);
}

static int check(uint32_t type) {
    const size_t rb = q4_row_bytes(type, K), pb = xp_bytes(type, K);
    const size_t panel_bytes = (size_t)(K / 2) * 16 * sizeof(uint32_t);
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    uint8_t *raw = calloc(16, rb), *full = malloc(2 * pb), *mapping = NULL;
    uint32_t *ref = malloc(panel_bytes), *wp = malloc(panel_bytes);
    uint8_t *base = mmap(NULL, page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (!raw || !full || !ref || !wp || base == MAP_FAILED ||
        mprotect(base + page, page, PROT_NONE) || pb > page) return 1;
    mapping = base;
    uint8_t *packed = base + page - pb;
    for (int r = 0; r < 8; r++) {
        for (size_t i = 0; i < rb; i++) raw[(size_t)r * rb + i] = (uint8_t)(31 * r + 17 * i + 5);
        const uint16_t d = 0x2000 + (uint16_t)r;
        memcpy(raw + (size_t)r * rb, &d, 2);
    }
    /* The reference has a real second group, but its rows dequantize to zero. */
    xp_pack(type, raw, rb, K, full);
    xp_pack(type, raw + 8 * rb, rb, K, full + pb);
    xp_pack(type, raw, rb, K, packed);
    int fail = 0;
    for (int nr = 1; nr <= 8; nr++) {
        float ref_sw[16], sw[16];
        if (type == Q4_T_Q4_0) {
            xp_q4_0_to_sme16(full, nr, K, ref, ref_sw);
            xp_q4_0_to_sme16(packed, nr, K, wp, sw);
        } else {
            xp_q8_0_to_sme16(full, nr, K, ref, ref_sw);
            xp_q8_0_to_sme16(packed, nr, K, wp, sw);
        }
        for (size_t i = 0; i < panel_bytes / sizeof(uint32_t); i++) {
            if (canonical_half_pair(wp[i]) != canonical_half_pair(ref[i])) {
                fprintf(stderr, "panel word %zu (rows %d): partial %08x reference %08x\n", i, nr, wp[i], ref[i]);
                fail = 1;
                break;
            }
        }
        for (int r = 0; r < 16; r++) if (sw[r] != ref_sw[r]) fail = 1;
        if (fail) fprintf(stderr, "partial SME panel mismatch for type %u with %d rows\n", type, nr);
    }
    free(wp); free(ref); free(full); free(raw); munmap(mapping, page * 2);
    return fail;
}

int main(void) {
    if (check(Q4_T_Q4_0) || check(Q4_T_Q8_0)) return 1;
    puts("PASS");
    return 0;
}
