/* test_km_unpack.c - km_unpack16_pair must match two km_unpack16 calls
 * byte for byte (2026-12-21).
 * Build: clang -O3 -march=armv8.2-a+fp16+dotprod+i8mm -Isrc \
 *            tools/test_km_unpack.c -lm -o tools/test_km_unpack */
#include "../src/quant.c"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rng = 0x9e3779b9u;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return rng >> 8; }

int main(void) {
    int fail = 0;
    /* Corner patterns: all 0x00, 0xff, alternating bits, plus every single
     * byte value placed at each of the 12 used positions. */
    static const uint8_t pats[] = { 0x00, 0x01, 0x0f, 0x10, 0x3f, 0x40,
                                    0x55, 0x80, 0xaa, 0xc0, 0xf0, 0xfe, 0xff };
    uint8_t a[16], b[16], ra[16], rb[16];
    for (int ti = 0; ti < 100000 + 256 * 12 * 2; ti++) {
        for (int i = 0; i < 16; i++) {
            if (ti == 0) { a[i] = 0; b[i] = 0; }
            else if (ti == 1) { a[i] = 0xff; b[i] = 0xff; }
            else if (ti < 100000) { a[i] = (uint8_t)rnd(); b[i] = (uint8_t)rnd(); }
            else {
                int p = (ti - 100000) % 24, v = (ti - 100000) / 24 & 255;
                a[i] = 0; b[i] = 0;
                if (p < 12) a[p] = (uint8_t)v; else b[p - 12] = (uint8_t)v;
            }
        }
        km_unpack16(a, ra);
        km_unpack16(b, rb);
        uint8x16_t v0, v1;
        km_unpack16_pair(a, b, &v0, &v1);
        uint8_t o0[16], o1[16];
        vst1q_u8(o0, v0);
        vst1q_u8(o1, v1);
        if (memcmp(o0, ra, 16) || memcmp(o1, rb, 16)) {
            if (fail < 4) {
                printf("mismatch at case %d\n  a=", ti);
                for (int i = 0; i < 12; i++) printf("%02x", a[i]);
                printf("\n  got   "); for (int i = 0; i < 16; i++) printf("%02x", o0[i]);
                printf("\n  want  "); for (int i = 0; i < 16; i++) printf("%02x", ra[i]);
                printf("\n  b="); for (int i = 0; i < 12; i++) printf("%02x", b[i]);
                printf("\n  got   "); for (int i = 0; i < 16; i++) printf("%02x", o1[i]);
                printf("\n  want  "); for (int i = 0; i < 16; i++) printf("%02x", rb[i]);
                printf("\n");
            }
            fail++;
        }
    }
    /* Explicit corner patterns at every byte position. */
    for (int pi = 0; pi < (int)sizeof(pats); pi++)
        for (int ap = 0; ap < 2; ap++)
            for (int pos = 0; pos < 12; pos++)
                for (int bp = 0; bp < 2; bp++) {
                    memset(a, 0, 16); memset(b, 0, 16);
                    if (ap) a[pos] = pats[pi]; else b[pos] = pats[pi];
                    if (bp) b[(pos + 5) % 12] = (uint8_t)~pats[pi];
                    else a[(pos + 5) % 12] = (uint8_t)~pats[pi];
                    km_unpack16(a, ra); km_unpack16(b, rb);
                    uint8x16_t v0, v1; km_unpack16_pair(a, b, &v0, &v1);
                    uint8_t o0[16], o1[16]; vst1q_u8(o0, v0); vst1q_u8(o1, v1);
                    if (memcmp(o0, ra, 16) || memcmp(o1, rb, 16)) fail++;
                }
    printf(fail ? "FAIL (%d)\n" : "PASS\n", fail);
    return fail != 0;
}
