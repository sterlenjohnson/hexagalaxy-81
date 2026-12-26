#!/usr/bin/env python3
"""Patch the reference skel so every DSP->host output buffer is explicitly
cleaned from the DSP data cache before the response is queued.

Why: on this v81 stack, rpcmem buffers mapped with HAP_mmap2 are *cached* on
the Hexagon DSP, and the DSP-side dspqueue_write does not implement
FLUSH_SENDER. Stores therefore sit in the DSP cache and the host reads stale
DRAM (echo_test T4: 'LOST'; with dccleaninva: 'VISIBLE'). On SM8750 the
mapping is uncached, which is why the reference engine works there without
this.

Usage: patch_skel_dcache.py <src qwen4_skel.c> <dst qwen4_skel_patched.c>
"""
import sys

ANCHOR = "        dspqueue_write(g_dq, tx_flags, n_tx_bufs, n_tx_bufs ? tx_bufs : 0, sizeof(resp), (const uint8_t *)&resp, Q4_DQ_TIMEOUT_NONE);\n"

FIX = """        /* [v81 dcache fix] clean every host-visible output buffer from the DSP
         * data cache before signalling completion (no-op on uncached mappings). */
        if (n_tx_bufs && g_io_base) {
            for (uint32_t _b = 0; _b < n_tx_bufs; _b++) {
                uint8_t *_p = (uint8_t *)(g_io_base + tx_bufs[_b].offset);
                uint32_t _n = tx_bufs[_b].size;
                for (uint32_t _o = 0; _o < _n; _o += 128u) {
                    __asm__ volatile("dccleaninva(%0)" :: "r"(_p + _o) : "memory");
                }
            }
            __asm__ volatile("barrier" ::: "memory");
        }
"""

def main():
    src_p, dst_p = sys.argv[1], sys.argv[2]
    s = open(src_p).read()
    assert s.count(ANCHOR) == 1, "anchor not found exactly once"
    assert "dccleaninva" not in s
    s = s.replace(ANCHOR, FIX + ANCHOR)
    open(dst_p, "w").write(s)
    print("patched ->", dst_p)

if __name__ == "__main__":
    main()
