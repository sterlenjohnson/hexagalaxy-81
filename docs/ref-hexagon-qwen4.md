# Reference: afsozer/hexagon-qwen4

Cloned 2026-12-18 to `~/refs/hexagon-qwen4` (MIT, © 2026 Alpaslan Fatih Sozer).
Reference only — nothing from it is linked into fold8-engine. Attribute on
any borrowed code/idea.

## What it is

A bare-metal C + Qualcomm Hexagon v79 NPU inference engine for the SAME model
family we run (Qwen4-35B-A3B: D=2048, L=40, V=248320, C=4 HC streams,
CD=8192, R=256, 256 experts top-8, 30 DeltaNet + 10 QSA layers, PLE at
layer 1 — `docs/qwen4-spec.md` matches our GGUF dims exactly), plus a
20B Engram sidecar. Runs on Honor Magic7 Pro (SM8750, 12 GB LPDDR5X, UFS 4.0)
— sibling chip to our SM8850/Fold 8 Ultra. Headline: 58.56 tok/s dual-chip
prefill, 9.5–11.6 tok/s decode (NPU + MTP), 4.16–6.21 tok/s CPU-only.
Zero Hexagon SDK, zero llama.cpp, zero root; 697 KB APK; single-commit repo
(monolithic `src/qwen4_engine.c` 6.4k lines + `src/qwen4_skel.c` 7.2k lines).
Turkish technical log: `docs/README.md`.

## Key differences vs fold8-engine (do not compare numbers 1:1)

| | hexagon-qwen4 | fold8-engine |
|---|---|---|
| device | SM8750 (Magic7 Pro) | SM8850 (Fold 8 Ultra), CDSP reports v81 |
| weights | 33.8 GB custom pack (Q4/Q6/Q8 affine g32/g64/g128, OBLITERATED variant + native MTP head) | 21.3 GB GGUF (IQ1_S main + IQ4_NL engram) |
| CPU kernels | i8mm + bf16 Oryon GEMM | NEON f32 dequant+dot, + int8 SDOT (5c/5d) |
| context | 128K (g64 INT4 KV + .kvswap spill) | 64–2048 |
| MTP | 67–91% acceptance, strict-margin gating | implemented; A/B'd as a loss |
| expert cache | Tier-1 rpcmem + Tier-2 host RAM, W-TinyLFU, 70–85% hits | 512 MiB LRU+ghost, ~60% hits |

## On-device build feasibility — PROVEN with Termux tools (2026-12-18)

The previous "Hexagon infeasible" note was about v81/-mhmx only. Their whole
engine targets v79 + HVX-128B (HMX paths are `Q4_EXPERIMENTAL_HMX`-gated —
same conclusion we reached), and v79 skeletons already load+run on our v81
CDSP (our minimal-skeleton proof). Verified on-device:

```sh
cd ~/refs/hexagon-qwen4
clang --target=hexagon-unknown-none-elf -mcpu=hexagonv79 \
      -mhvx -mhvx-length=128b -mhvx-ieee-fp -O2 -fPIC -ffreestanding \
      -fno-builtin -c src/qwen4_skel.c -o /tmp/q4_skel_ref.o     # rc=0, 236 KB
ld.lld -shared -T src/hexagon_skel.lds -soname libqwen4_skel.so \
       -o /tmp/libqwen4_skel_ref.so /tmp/q4_skel_ref.o            # rc=0, 228 KB ELF32
```

Termux clang 21.1.8 has the hexagon target; `ld.lld` is in PATH. Their
linker script (`src/hexagon_skel.lds`) is 30 lines (text/data/dynamic PHDRs,
rodata in text, .eh_frame discarded). Runtime side (theirs, `qwen4_engine.c`):
dlopen `libcdsprpc.so`, Turbo+ clock vote (2112 MHz HVX), 8 MB VTCM acquire,
persistent 6-thread HVX pool over dspqueue, ≤128 B command messages, 4.5 MB
shared I/O scratch via rpcmem `HAP_mmap2` 32-bit DSP VAs.

### On-device verification — PASSED (2026-12-18, SM8850 v81 CDSP)

Staged the Termux-built `.so` as `libqwen4_skel.so` in
`tools/htp/out/fastrpc_lib/` and probed with `tools/htp/q4_skel_probe.c`
(our proven no-root unsigned-PD harness pattern: app-private vendor
FastRPC libs on `LD_LIBRARY_PATH`/`ADSP_LIBRARY_PATH`):

- **Phase 1** (load + enter): `unsigned_pd_enable rc=0`,
  `remote_handle64_open rc=0` (first URI variant, afsozer's exact form),
  method-0 invoke `rc=0`. (The 0xCAFE7904 out-handle magic never
  round-trips, but that path is dead code upstream — their host's
  `REMOTE_SCALARS_MAKE` always encodes outhands=0 — so rc==0 is the
  criterion.)
- **Phase 2** (`--init`, method-2 `do_init` with qid=0/io_fd=0/io_sz=0 so
  dspqueue+mmap skip by design): `rc=0` with **threads=6** (HVX pool up),
  **vtcm=8388608** (full 8 MiB VTCM acquired via `compute_resource_*`),
  **pwr_rc=0** (Turbo+ `HAP_power_set` vote accepted on v81), clean
  method-4 `shutdown_all` + close.
- **Idempotent**: 3 consecutive runs (probe / init / init) all PASS with
  identical values; device healthy after.

**Proven end-to-end on our hardware**: a Termux-clang-built v79 HVX-128B
image loads, enters, powers, allocates VTCM, spawns its thread pool, and
shuts down cleanly on the SM8850 v81 CDSP — no root, no SDK.

### Phase 3 — their bench skel + real HVX kernels (2026-12-18)

`tools/htp/ref_tests/`: `npu_bench_skel.c` compiled with Termux clang
(v79 HVX-128B flags + their `hexagon_skel.lds`) → staged as
`libnpu_bench_skel.so`; `npu_bench_host.c` patched only for the dlopen
path (`libcdsprpc.so` via our private copy). `rpcmem_alloc(25,…)` WORKS
on-device (host ran unpatched). Results on our v81 CDSP:

- **Runtime probe: all 12 system symbols AVAILABLE** (HAP_power_set/get,
  compute_resource query/init/set_vtcm_v2/acquire/get_vtcm_ptr_v2/release,
  qurt thread create/join/exit/id/priority). **VTCM 8.0 MB total/avail,
  acquire OK, DSP ptr 0xfc000000 valid.** DCVS vote rc=0; **HVX vote
  rc=0xfffffffd (-3)** — the bench skel's vote bytes; not fatal
  (kernels ran at baseline clock). The engine's own DCVS_v3 vote does work:
  2112 MHz measured, see Phase 6.
- **Q4 GEMV bench (1536×2048 = one expert triple, synthetic weights,
  CPU-reference match=1 at EVERY thread count — kernels bit-exact):**

  | HVX threads | ms/expert | eff. BW |
  |---:|---:|---:|
  | 1 | 1.688 | 0.9 GB/s |
  | 2 | 0.960 | 1.6 GB/s |
  | 4 | 0.562 | 2.8 GB/s |
  | 6 | **0.462** | **3.4 GB/s** |

  Scaling is linear to 4 threads, then memory-bound. **At baseline clock
  (HVX vote failed) their NPU kernel does one expert triple in 0.46 ms vs
  our CPU calc ~1.1–1.5 ms/triple (350–480 ms/fwd ÷ 320)** — ~2.5–3×
  headroom before even fixing the vote (their engine votes Turbo+ 2112 MHz
  HVX). Caveats: not apples-to-apples (their weights are rpcmem-resident
  Q4; ours stream IQ1_S/IQ2 from UFS+cache with dequant+barriers), but the
  order of magnitude is the NPU-revival case.
- `test_skel_moe.c` in the repo is **stale vs the current skel** (calls
  method 3 expecting sync MoE; current dispatch = `do_map_chunk`; real
  engine submits via dspqueue) — don't run it as-is.

### Phase 4 — full engine run on-device (2026-12-17/18)

Pipeline executed end-to-end on this device:
1. **Weights**: `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (public, ungated,
   7 shards / 35 GB) → `pack_qwen4.py` (argv collision: pass NO positional
   args; dirs via `QWEN4_MODEL_DIR`/`QWEN4_PACKED_DIR` env) →
   tok/dense/experts/engram/embed, all exact-size (~60 s pack; engram via
   the v75 fork's `pack_engram_fast` compiled locally — afsozer's repo
   ships the caller but not the C helper, and its numpy fallback needs
   numpy which Termux lacks).
2. **Engine**: `qwen4_engine.c` single-TU builds clean with Termux clang
   (`-O2 -march=armv8.2-a+fp16+dotprod+i8mm+bf16`; shims: `aligned_alloc`
   → `posix_memalign` via compat.h, `-lz` for pack_xor_delta's uncompress;
   JNI excluded by not defining `-DHEXA_JNI_LIB`; our CPU has bf16+i8mm).
   Binary: `tools/htp/ref_tests/qwen4_engine`.

**CPU-only run: WORKS.** `--gen 48 --cache-mb 1024 --t2-mb 2048 --max-seq
4096`: decode **4.45 tok/s** (225 ms/tok steady, 56% expert-cache hits,
coherent text), prefill 5.61 tok/s. Per-tok breakdown: dense 83.9 /
moe_io 80.7 / lm_head 38.3 / moe_comp 15.1 ms. (fold8-engine's best on
this device is 1.68 tok/s — their Q4 pack + i8mm/bf16 CPU kernels +
Tier-2 cache run ~2.6x ahead of our IQ1_S path; a roadmap data point.)

**NPU run (`--npu`): platform layer perfect, dense math broken on v81.**
Full init succeeds (threads=6, vtcm=8 MB, pwr=0, dq=0, io_va valid,
lm_head 50/50 row-split, Tier-1 rpcmem 604 slots/1019 MB, Tier-2 +148,
prefill 7.76 tok/s — faster than CPU) — but first_tok=175009 (CPU: 424),
max logit collapses 21.1→12.5, top-1 STABLE across 6 runs/knob variants
(Q4_TILE32_DENSE, Q4_VTCM_PRELOAD, Q4_PREFILL_SDOT, --npu-hc) with ±0.4
logit jitter from CPU-MoE FP order. `--npu-moe-only` (dense+lm on CPU)
= correct output → corruption isolated to the NPU dense path.

**Root cause isolated with echo tests** (`ref_tests/q4echo_skel.c` = skel
copy + probe methods; `echo_test.c` host; requires the engine's host-side
`fastrpc_mmap(3, fd, …)` registration before `HAP_mmap2`, or the DSP-side
map fails):

| rpcmem size | T1 pre-map data | T2 host→DSP write | T3 DSP→host write |
|---|---|---|---|
| 4 KB / 64 KB | MATCH | NOT-VISIBLE | STALE |
| 1 MB | MATCH | VISIBLE | **PARTIAL/MIXED** |
| 4.5 MB (= io_buf) | MATCH | VISIBLE | **PARTIAL/MIXED** |
| 8 MB | MATCH | VISIBLE | PARTIAL/MIXED |

### Phase 5 — NPU fix attempt: one bug fixed, one hard wall found (2026-12-18)

**Bug 1 (FIXED): the DSP never writes its cache back.** A fresh-buffer
probe (host never touches the buffer, so no host cache lines exist)
showed DSP stores are simply *lost*: `LOST` at 4 KB…8 MB, and `VISIBLE`
the moment the skel runs `dccleaninva` over the region. The v81
`HAP_mmap2` mapping is **cached** on the DSP and the DSP-side
`dspqueue_write` does not implement `FLUSH_SENDER` (on SM8750 the mapping
is uncached, which is why their engine needs no clean). Fix:
`ref_tests/patch_skel_dcache.py` injects a `dccleaninva` loop over every
`tx_bufs` range before the response is queued — 2 instructions, no-op on
uncached mappings. With it, DSP→host reads are fresh at every size with
no host-side maintenance.

**Verified the whole dspqueue io path** (`ref_tests/dq_test.c`, real
engine scaffolding: dspqueue create/export → skel init → io_buf map →
job → response): host→DSP `x` flush via `FLUSH_SENDER` works at 8 KB
(the control without the buffer is stale, as expected), and DSP→host `y`
comes back clean. So io coherence is no longer the blocker.

**Bug 2 (SUPERSEDED by Phase 6 — v81 removed the IEEE-output ops; qf32 works): HVX IEEE-FP arithmetic returns zero on this DSP.**
With io fixed, every NPU job still returned exactly 0.0 while reporting
`status=0`. Synthetic unit test against the real `exec_q8_g64`
(dq_test op 0x80: w=1/s=1/b=0, x=1.0 → must be 2048.0) returned 0.0 for
all four configurations. Stage-by-stage probe (op 0x82) plus a minimal
marshalled-buffer probe (method 8, no dspqueue/VTCM/io_buf) give:

| op | result |
|---|---|
| scalar FP `1.0f+1.0f` | 2.0 ✓ |
| `Q6_Vw_vadd_VwVw` (integer HVX) | ✓ |
| `Q6_Vw_vrmpy_VubVb` + `vdeal` (Q8 group dots) | ✓ 8128 |
| `Q6_Vsf_equals_Vw` (int→float) | ✓ |
| `__builtin_HEXAGON_V6_extractw_128B` | ✓ |
| `Q6_Vsf_vadd_VsfVsf` | **0** |
| `Q6_Vsf_vmpy_VsfVsf` | **0** |
| `Q6_Vsf_vmin/vmax_VsfVsf` | **0** |

Ruled out: target encoding (v73/v75/v79 identical), `-O0` vs `-O2`,
`qurt_hvx_lock` modes 0–4 (rc=0 for mode 1, FP still 0), thread context
(invoke thread and dspqueue/HVX-pool thread identical), memory path
(stack, io_buf, VTCM), and union/aliasing (union-free `extractw`
readback agrees). The emitted assembly is correct
(`v0.sf = vadd(v0.sf,v1.sf)`), so this is a device/firmware property, not
a codegen bug.

The v79 HVX PRM (fetched to `~/refs/hexagon-v81-prm/`) documents that
v79+ uses an extended internal FP format (`qf32`) with `.sf` as the
IEEE-754 I/O format. Testing that path too: `Q6_Vqf32_vadd_VsfVsf`,
`Q6_Vqf32_vmpy_VsfVsf`, `Q6_Vqf32_vadd_Vqf32Vqf32` all return 0 and
`Q6_Vsf_equals_Vqf32` returns NaN - **the entire HVX FP datapath and its
extended state are dead on this CDSP, not just the legacy `.sf` ops**.
The only documented USR FP fields are exception masks, rounding and
inf/nan representation - none enable/disable the unit.

A scalar-FP epilogue port was prototyped in `q4echo_skel.c`
(`q8_epilogue_scalar`: integer HVX group dots stay vectorised, the
scale/accumulate is scalar and compiles to scalar `sfmpy`/`convert_w2sf`
- verified in the disassembly). It is not sufficient on its own: the
same FP datapath is used by the activation quantizer's sum reduction,
the bf16 scale loads and the horizontal reduce, so a full port has to
replace every one of those sites. Partial port parked here; the
synthetic Q8 unit harness (`dq_test` op 0x80) is the retest vehicle. Consequence: the reference engine's dense, lm_head and MoE
kernels are all FP-HVX-based, so **no NPU path can produce correct
results on this CDSP** — `--npu-moe-only` only looked correct because its
NPU MoE batch also returned zeros (its 66% hit rate meant the experts
were simply missing from the sum, and the argmax survived).

**Where that leaves NPU revival:** the integer half of the kernels works
(group dots, quantisation, DMA), only the float scale/accumulate stage is
dead. A revival would mean either (a) vendor/firmware work to enable FP
HVX for unsigned PDs, or (b) rewriting every kernel's epilogue in scalar
FP (which does work) — a large rewrite that would give up most of the
HVX advantage. Parked; the echo/dq harnesses make any future retest cheap.

**NPU knob screen (2026-12-18, decode tok/s, gen 16):** no knob survives
the ±25% baseline spread. `Q4_TILE32_DENSE` 5.28→3.44 and
`Q4_LM_TILE32` 4.73→4.19 and `Q4_PREFILL_SDOT` 4.95→4.37 measured *worse*;
`Q4_VTCM_PRELOAD` was 4.02→4.80 in the screen but 3.22→3.18 and 3.14→3.15
on repeats (no gain). `--npu-hc` pairs are no-ops: `npu_hc = 1` is
already the default ("verified winner" in the source). The only
documented NPU tunings that helped on v79 are `npu_hc=1` and
`npu_gemm_out=1` (dense 42.8→35.8 ms/tok, −16.4%), both already on.

Still untested after Phase 5: MTP speculative path (needs
`pack_mtp.py`, ~485 MB), loop sidecar (adaptive depth), vision encoder,
the v81 HVX power-vote bytes, and kernel ports to our GGUF weight
formats (IQ1_S/IQ2_*/IQ4_NL vs their Q4/Q6/Q8 g64 packs).

### Phase 6 — Phase 5's "HVX FP is dead" was WRONG: NPU fixed, 6.6–7.5 tok/s (2026-12-18)

Source: the Hexagon **V81** PRM, HVX instruction set
(`https://docs.qualcomm.com/bundle/publicresource/80-N3040-23/topics/src_hvx-instruction-set.md`).
v81 removed the IEEE-output vector arithmetic. `Vd.sf=vadd/vsub/vmpy(Vu.sf,Vv.sf)`
and `Vd.sf=vabs(Vu.sf)` exist on v73–v79 but **are not in the v81 ISA**, and they
execute as 0. On v81 every float add/sub/mul writes `qf32`. Its register form carries
4 hidden extended bits (`Vu.x`; `vgetqfext`/`vsetqfext` exist for OS save/restore),
so convert with `Vd.sf=Vu.qf32` in a register before any `vmem` store. The v79
encodings clang emits for the qf32 ops are bit-identical to the v81 bitmaps
(`qf32=vadd(sf,sf)` 0x1fa16020, `qf32=vmpy(sf,sf)` 0x1fe16020, `sf=qf32` 0x1e046000).
`sf=vmax/vmin` and `sf=w` are unchanged. USR.FPCOPROC (bits 21:20, read-only) only
selects inf/NaN representation; it does not gate the unit.

In-register probe (`tools/htp/fold8_skel.c` method 11, `out/hvx_fp_probe_host`):
qf32 add/mul/chain, a 32-step qf32 accumulate, sf→qf32→sf and int↔sf all
come back exact. Only the removed `sf=vadd(sf,sf)` / `sf=vmpy(sf,sf)` return 0.
Phase 5's probes used exactly those ops.

Fix (`ref_tests/v81_hvx_compat.h`, force-included): it remaps the 3 removed ops onto
`Q6_Vsf_equals_Vqf32(Q6_Vqf32_v*_VsfVsf(..))` and `vabs` onto a sign-bit AND (exact).
`vabs` was what zeroed every activation-quantizer scale. `tools/htp/v81check.py`
matches every HVX word of a built `.so` against the 608 v81 PRM bitmaps: 0 HVX
mismatches after the fix (the flagged ICLASS-1 words left over are scalar
compare-jumps).

Second bug: `ref_tests/qwen4_skel_patched.c` (the Phase-5 partial scalar-epilogue
port) **contains debug poison**: `Y[0]=123/456/789` in `exec_q8_g64`. That corrupts
every decode GEMV ("Mod Mod Mod…"). Found by bisecting with an engine build that
had `Q4_DBG_CPU` path toggles. Build from the original `qwen4_skel.c` + dcache patch
+ compat header: `sh tools/htp/ref_tests/build_skel_v81.sh`.

Result, reference engine (`--npu --skel-dir out/fastrpc_lib`, oQ4e pack,
`--cache-mb 1024 --t2-mb 2048`):

| run | first_tok | decode | text |
|---|---|---:|---|
| CPU x2 (chat, 64 tok) | 29108 | 2.89 / 3.18 tok/s | correct Rayleigh explanation |
| **NPU x3** | 29108 | **6.64 / 7.18 / 6.83 tok/s** | correct Rayleigh explanation |
| NPU, "The capital of France is" | 11751 (= CPU) | 7.53 tok/s | "Paris. The capital of France is not Lyon. Therefore…" |

The CPU and NPU texts both vary between runs (CPU vs CPU differs too), so exact
text match is not a usable gate. A logit-level CPU-vs-NPU comparison is the next
validation step.

**Clock vote: already at maximum (measured).** Skel method 12 and
`out/clock_probe_host` read `HAP_power_get(clk_Freq)` and time a 4M dependent-add
loop. The reference engine's raw 128-byte DCVS_v3 vote is laid out correctly:
Hexagon enums are 1 byte, so `set_latency` sits at 11, `core_params` at 20 and
`set_sleep_disable` at 84. It raises the CDSP from **1248 MHz (idle/DCVS) to
2112 MHz**, and loop time drops by the matching 1.69x. An SDK-struct vote for
`HAP_DCVS_VCORNER_MAX` also tops out at 2112 MHz, so that is the ceiling for an
unsigned PD. Sampled from a second process while the engine decoded: 2112 MHz
throughout, falling back to 1248 MHz once it exited. The "-3" in Phase 3 was the
npu_bench skel's own HVX vote bytes, not the engine. No vote change can speed
this up. The decode profile (151 ms/tok, 128-token story) shows where the time
goes: hc 27.2, la_proj 30.3, moe_iow 28.5 (expert reads from UFS), moe_t2c 18.2,
sh_exp 14.4, fa_proj 9.5 ms.

### Phase 7 — expert-cache sizing on the NPU path (2026-12-18)

`tools/htp/ref_tests/ab_cache_sweep.sh` runs the same 128-token story prompt with
`--npu`. T1 = `--cache-mb` (rpcmem, DSP-visible); T2 = `--t2-mb` (host RAM).
**T1 caps at 1686 MB** whatever is requested. **T2 attaches only what MemAvailable
allows at startup**, so the same flags got 0, 1178 or 1488 MB in different runs.

| requested T1/T2 | attached T1+T2 (MB) | hit % | decode tok/s |
|---|---|---|---|
| 1024/0 | 1019+0 | 56.8 / 58.2 | 5.39 / 5.95 |
| 1024/2048 (old default) | 1019 + 0 / 1178 / 1488 | 58.6 / 75.5 / 79.2 | 5.70 / 8.81 / 6.03 (median 6.03) |
| **2048/2048** | 1686 + 558 / 248 / 434 | 75.4 / 73.1 / 75.0 | **7.21 / 7.19 / 7.96 (median 7.21)** |
| 1536/2048 | 1529 + 558 / 620 | 76.2 / 77.2 | 7.34 / 5.67 |
| 512/2048 | 510 + 1240 / 1798 | 71.1 / 76.1 | 7.25 / 6.65 |
| 3072/4096 | 1686+930 | 80.3 | 6.61 |
| 512/4096 | 510+1984 | 81.3 | 5.45 |
| 1024/4096 | 1019+0 | 58.1 | 6.38 (iow outlier 67 ms) |

Reading (n = 1–3 per config, about ±25% device noise): a T1-only ~1 GB cache sits
near 57% hit and ~5.7 tok/s. At about 2 GB total, hits reach ~75% and decode
~7.2 tok/s. Past about 2.2 GB the hit rate keeps climbing (80–81%) but decode does
not, because T2 hits pay a host→rpcmem copy (`moe_t2c` up to 22 ms/tok) and memory
pressure rises. **Use `--cache-mb 2048 --t2-mb 2048`**: it maxes out T1, so it does
not depend on T2 attaching, and it was the most consistent arm (7.19–7.96). Its
median is ~20% above 1024/2048. Caveat: during these runs the Claude Code session
itself was killed several times (likely Android low-memory kills with ~2.2 GB of
cache plus 1.8 GB of dense weights resident), so a bigger cache directly costs
headroom for other apps.

### Phase 8 — hot-expert prewarm on the NPU path (2026-12-18)

The reference engine already has the feature: `--save-hot` merges per-expert
use counts into `<model dir>/qwen4_hot_experts.bin` at exit (plain sum, no
decay), and `--prewarm` fills 100% of Tier-1 rpcmem from it at startup. The
table was trained on two prompts (48 tokens each), then tested on an unseen
15-token prompt, `--gen 64 --cache-mb 2048 --t2-mb 2048`, 3 alternating
pairs:

| | cold | `--prewarm` |
|---|---|---|
| prewarm | none | 999 slots, 1686 MB in 0.74–0.77 s (~2.3 GB/s) |
| prefill tok/s | 9.60 / 10.26 / 9.52 | **10.95 / 14.22 / 11.25** |
| decode tok/s | 8.39 / 8.96 / 7.89 | 7.25 / 7.76 / 8.17 |
| hit rate | 79.6 / 73.9 / 74.1 % | 73.8 / 78.8 / 80.2 % |

Prefill gains +14–39%, winning every pair. Decode does not improve: it was
slightly lower in 2 of 3 pairs, within noise. Unlike fold8 (+34–40% decode),
the NPU engine's Tier-1 + Tier-2 caches already reach steady state within a
few decode tokens. Prewarm also fills Tier-1 to 100%, so every session miss
evicts a prewarmed expert. fold8 fills 90% and halves old counts at each
save. Outputs differ run to run on this engine even when cold (sampling),
so it has no exactness check; fold8's preload is bit-identical. Recommended:
add `--prewarm` (and `--save-hot` to keep the table current) for better
time to first token.

### Phase 9 — the requested 3-tier config: NPU 1.6 GB hot + RAM 2.4 GB warm + SSD cold (2026-12-19)

Directive: try the hierarchy hottest→NPU/rpcmem (~1.6 GB), warm→host RAM
(2.4 GB), cold→UFS/SSD. Harness: `ab_cache_sweep.sh`, story prompt, gen 128,
3 alternating rounds; arms = the requested config (`--cache-mb 1638
--t2-mb 2457`) vs the Phase-7 winner control (`2048/2048`). Same boot,
MemAvailable 4.6-4.8 GB at start, 36-41 C.

| cfg | r | tok/s | ms/tok | hit% | moe_iow | moe_t2c | T1 MB | T2 MB | post-dense MemAvail |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1638/2457 | 1 | 6.96 | 144 | 61.8 | 59.7 | 5.7 | 1304 | 0 | 1729 |
| 2048/2048 | 1 | **1.02** | 977 | 87.0 | 23.8 | 2.4 | 1686 | 124 | 2448 |
| 1638/2457 | 2 | 7.21 | 139 | 78.1 | 31.6 | 9.1 | 1622 | 558 | ~3000 |
| 2048/2048 | 2 | **8.01** | 125 | 78.4 | 26.2 | 8.8 | 1686 | 620 | 3218 |
| 1638/2457 | 3 | 7.66 | 131 | 78.3 | 26.5 | 10.0 | 1622 | 806 | 3063 |
| 2048/2048 | 3 | 6.97 | 143 | 74.7 | 32.5 | 9.8 | 1686 | 558 | 3176 |

Findings:

1. **T1 (1686 MB) is not a hardware pool.** rpcmem is pinned system LPDDR
   (DMA-heap); the engine allocates T1 only while `MemAvailable - 380` remains
   (plus a per-chunk `avail >= cm + 320` check), so the same binary/flags
   attached 1304 / 1622 / 1686 MB depending on what the dense load (1793 MB
   rpcmem + 198 MB lm_head + embed) left behind. Phase 7's "caps at 1686
   whatever is requested" was that session's post-dense MemAvailable, not a
   device limit.
2. **A simultaneous 1.6 + 2.4 GB hierarchy cannot attach on this unit.**
   T2 is elastic with a >= 814 MB floor: after T1 takes ~1.6 GB, the attachable
   remainder is 0 / 558 / 806 MB across the three requested-config runs.
   Requesting 2457 is harmless (the engine takes what fits), but the total
   cache sweet spot stays ~2.2-2.4 GB - Phase 7's conclusion stands.
3. **Decode is a wash between arms**: requested config 6.96/7.21/7.66 vs
   control 1.02/8.01/6.97 (median ~7.2-7.5 excluding the outlier) - inside
   the +/-25% session noise. Hit rates converge to ~78% whenever T2 attaches;
   `moe_iow` halves from 59.7 (T2=0, pure SSD tail) to 26-32 ms.
4. **The control's round-1 run (1.02 tok/s) is the swap-thrash failure mode,
   reproduced on demand**: it attached max T1 (1686) in the session's lowest
   post-dense MemAvailable (2448), consumed ~900 MB of swap during the run,
   and `la_proj` blew up 30 -> 467 ms/tok under fault-in pressure (output also
   degenerated into a 97x token-repeat loop). Pinned rpcmem cannot be swapped;
   when T1+T2+dense exceed the free pool, the kernel swaps the *elastic*
   parts and decode collapses. This is why the engine keeps the 380/750 MB
   floors - and why B1-style max-T1 attaches in a low-MemAvailable session are
   the config to avoid, not the target.
5. Tier economics per token (ms): T1 hit = NPU compute only; T2 hit = +8.8-10.0
   (host->rpcmem copy); SSD tail = +26-60 (UFS read). Putting the hottest
   weights in rpcmem is exactly what T1 promotion already does - NPU-zero-copy
   compute is the reason T1 exists. Full expert residency is impossible in
   principle here: 10,240 (layer, expert) pairs x 1.687 MB = ~17.3 GB vs a
   ~2.2 GB attachable cache (~10% of the expert population; T1's 999 slots
   = 9.75%).

Verdict: the requested hierarchy is the engine's existing design; at these
sizes it measures equal to the Phase-7 winner, and the 2.4 GB RAM tier is
bounded by the device's post-dense free pool, not by a request limit. No knob
change recommended; `--cache-mb 2048 --t2-mb 2048` (T1 maxes, T2 elastic)
remains the default advice, with the caveat that a low-MemAvailable session
turns max-T1 into run 2's collapse.

## Technique map (theirs → ours → queue relevance)

- **NPU MoE offload**: unified B=1..4 batched MoE (`Q4_OP_MOE_Q4_BATCH`, up
  to 32 unique experts × B), fused SwiGLU+weighted-sum, activations quantized
  once into a shared DMA-BUF, per-expert-batch 128 B token-index lists, CPU/NPU
  steal work from opposite ends of sorted queues (ping-pong). → our parked
  NPU integration AND step-4b dispatch batching (job-array pool_run, hits
  first) — the token-index-list idea maps directly onto our mv_job batching.
- **Expert cache**: Tier-1 (rpcmem/NPU) + elastic Tier-2 (host RAM), W-TinyLFU
  8-bit saturating freq counters, `seen_in_step` bitmap (≤1 touch per
  (layer,expert) per step), UFS prewarm path. → our c1024+la2 decision and
  cache-policy work (admission/eviction upgrades over LRU+ghost).
- **MTP**: native 4-bit drafter on NPU (29.7 MB dense, RAM-pinned experts,
  4.1 MiB lossless INT8 4K ring KV), strict margin gates (0.80/3.0/1.6),
  dynamic K=0/1/2 by draft confidence, zero-copy pointer-swap DeltaNet
  rollback, 67–91% acceptance. → our MTP measured as a loss; acceptance
  gating/verification quality is the lever to study before re-trying.
- **lm_head**: 50/50 row-split DSP (`Q4_OP_Q6_TOP48`) + NEON split-plane
  Q6S (bit-exact), shared 65,536-token shortlist, zero extra rpcmem. → our
  head is 17 ms/fwd at t6+5d; row-split + shortlist are candidate head cuts.
- **UFS**: speculative prefetch, prewarm, O_DIRECT, contiguous shared-expert
  placement; moe_iow ≈ 39.7 ms/tok on their C11 code run. → validates our 4c
  lookahead direction (la2 hides 88% of exposed ssd).
- **CPU compute**: i8mm+bf16 GEMM baseline (4.16 tok/s decode CPU-only vs our
  0.44–1.68), 32-row HVX reductions, 4-query union-block vmmlaq_s32 sparse
  FlashAttention, `Q4_OP_SH_EXP` overlap (sh_exp=0.0 ms). → their CPU-only
  gap vs ours is mostly weight format (Q4 cheap dequant vs IQ1_S dequant-heavy)
  + MTP + cache hits; the SDOT-style int8-activation direction matches our 5d.
- **DeltaNet**: chunkwise WY (C=64), overflow-safe cumulative log-decay
  (G[t] ≤ 0), 4×4 NEON GEMM, register-resident forward substitution
  (max_Y_err 3.2e-7). → our gdn_layer formulation cross-check.
- **KV**: asymmetric g64 INT4 pages (20 KiB/32 tok, Q*K cos 0.9995), crash-
  safe .kvswap to f2fs. → long-context future work, not current queue.
- **Adaptive loop depth** (40→72 effective layers via 22.8 MiB Q4LP
  zero-LoRA sidecar, 1.00x KV): novel; out of current queue.
- **Dual-chip prefill** with anti-windup per-operator CPU/DSP/sync balancing:
  architecture pattern for a future NPU revival.

## Qwen4 spec cross-check list (docs/qwen4-spec.md vs our implementation)

Dimensions all match our load line (40L embd=2048 heads=16/2 hd=256 MoE=256x8
vocab=248320). Detail items worth a verification pass when convenient (our
engine was validated against llama.cpp at cos 0.997487, so these are
cross-references, not suspected bugs):

- 0-centered RMSNorm (`1.0f + w`), FP32 accum, group G=2048 for 8192-dim
  norms; gated RMSNorm (1-centered × sigmoid) ONLY for linear_attn.norm.
- HC: `z = SiLU(W_down@Hn / 4)`, `m = sigmoid(W_up@z)`, `x_in = 0.25·Σ m·Hn`,
  `inj = 2·sigmoid(W_inj@Hn / 4)`, `H += inj·y`; final mixer use_combine=False.
- PLE: rolling history sentinel = 248044 (EOS; we read `ple_eos` from GGUF
  metadata ✓), dilated causal depthwise conv K=4 dilation=3 ring[9][8192],
  16 heads (8 bigram + 8 trigram), 128 shards × 1,250,028 rows.
- DeltaNet: `decay = exp(-exp(A_log[hv])·softplus(a[hv]+dt_bias[hv]))`,
  32 hv heads (hk = hv>>1), q/k L2-normed /sqrt(128), state S[32][128][128].
- Full attn: GQA 16:2 hd=256, partial half-split RoPE on [0..63] theta=1e7,
  scale 0.0625, QSA indexer dense ≤2051 else sparse top-512 blocks + sink pin.
- MoE: softmax→top-8→renormalize (our 6.1e-5 floor ≈ their norm_topk_prob).

## v75 fork: zenodante/hexagon-qwen4-v75 (`~/refs/hexagon-qwen4-v75`)

Linux port of the same afsozer engine to Arduino VENTUNO Q (QCS8275, Ubuntu
24.04 aarch64, `qcom-fastrpc1`): Hexagon v75, 4×HVX-128B, 8 MiB VTCM,
14 GiB LPDDR5, NVMe. Decode 16.87 tok/s default preset; 2K prefill up to
166 tok/s (Direct-FP16 HMX); v75 user DMA 47.06 GB/s. NOT our platform
(we are Android/Termux on SM8850/v81) but four transferable lessons:

1. **HVX-thread-count stack overflow (upstream bug, fixed in fork)**:
   upstream hardcodes `float y_acc[352]` in `exec_moe_down`/`exec_moe_b_down`
   assuming ceil(2048/6)=342 rows/worker. On 4-HVX v75 each thread gets 512
   rows → stack corruption (MOE_Q4 rel err 118.6%). Fix: `Q4_MOE_DOWN_MAX_ROWS`
   (=512 at 4 threads) + `g_hvx_stacks` 24→32 KiB. **Any port of the afsozer
   skel to a DSP with ≠6 HVX threads must audit these arrays first** — our
   v81 CDSP's thread count is unprobed. Fork auto-adapts `N_HVX_THREADS` to 4
   when `__HEXAGON_ARCH__ < 79`.
2. **Non-i8mm ARM dotprod fallback**: upstream CPU GEMV needs
   `__ARM_FEATURE_MATMUL_INT8`; on A78C (no i8mm) it fell back to scalar FP32.
   Fork adds `Q4_HAS_ARM_DOT` (`vdotq_s32`): unsigned 4/6-bit weights packed
   [0..63] ≤ 127 go direct; u8 needs the `veorq_u8(wu,0x80) + 128*sq[g]` bias
   trick. Q4_g64 256×2048 GEMV: 834.4→65.4 µs (12.76×, cos 0.999994). Same
   trick family as our 5d SDOT kernels; relevant only if we ever target
   dotprod-only ARM.
3. **Fidelity-verification discipline**: `test_v75_verify` (zero failures) +
   `Q4_PREFILL_HMX=check` (0 bit mismatches across 1.6B FP32 outputs) — the
   same gate pattern as our TF KL/cos harness; their HMX-on-v75 results also
   support our note that a 0 HMX capability query ≠ hardware absence (though
   QCS8275 is an IoT part, not SM8850).
4. **Linux FastRPC decoupling**: `Q4_HAS_HEXAGON_NPU` guard, `libcdsprpc.so.1`
   first, `--skel-dir`, `.kvswap` default /tmp — pattern hygiene if we ever
   build host-side tooling outside Android.

## Caveats

- Numbers not comparable across devices/packs; their decode includes MTP and
  NPU offload. CPU-only column is the fair-ish comparison (still different
  weight format).
- Weight formats are incompatible (custom Q4ST/dflash2 pack vs GGUF) — any
  NPU kernel port to our tensors needs a repack or kernel-side dequant for
  IQ1_S/IQ2/IQ4_NL types.
- Repo is single-commit, no tests/CI; treat as pattern source, not library.
- Do NOT load their .so on our CDSP without our own skeleton-first validation
  discipline (clock votes, VTCM size, fault isolation).
