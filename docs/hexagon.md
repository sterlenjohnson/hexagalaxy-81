# Hexagon NPU and FastRPC

## Hexagon NPU / FastRPC path

### What was blocked (and what changed)

- Direct device-node access in Termux is denied: `/dev/fastrpc-cdsp`,
  `/dev/fastrpc-cdsp-secure`, `/dev/fastrpc-nsp1000`, `/dev/glink_pkt_*` cannot
  be opened; `/dev/kgsl-3d0` is mode 666 (Adreno GPU only);
  `/dev/dri/renderD128` is denied. Bootloader is locked and root unavailable.
- Previous conclusion that the NPU was completely blocked is superseded.
  `libcdsprpc.so` falls back to `open thru HAL` using the AIDL service
  `vendor.qti.hardware.dsp.IDspService/default` when direct nodes fail.
- The HAL fallback works from Termux without root if:
  - the needed FastRPC/HAL vendor libraries are copied into app-private storage,
  - `/vendor/lib64` is **not** on `LD_LIBRARY_PATH` (otherwise AIDL HAL lookup
    breaks),
  - vendor `libc++.so` is **not** copied/overridden (it breaks bionic's
    `liblog.so` with missing `_ZNSt3__113__hash_memoryEPKvm`).

Working library set copied from `/vendor/lib64` (or `/system/lib64` when only
there): `libcdsprpc.so`, `vendor.qti.hardware.dsp@1.0.so`,
`vendor.qti.hardware.dsp-V1-ndk.so`, `libvmmem.so`, `libdmabufheap.so`,
`libbase.so`, `libcutils.so`, `libutils.so`, `libhidlbase.so`,
`libhardware.so`, `libvndksupport.so`, `android.hardware.common-V2-ndk.so`,
`libbinder_ndk.so`.

With `LD_LIBRARY_PATH` and `ADSP_LIBRARY_PATH` pointing at that private
directory:

```c
remote_session_control(2 /* DSPRPC_CONTROL_UNSIGNED_MODULE */,
                       &(struct { int domain; int enable; }){3, 1}, 8);
// returns 0x0

remote_session_control(10 /* FASTRPC_REMOTE_PROCESS_TYPE */,
                       &(struct { int domain; int process_type; }){3, -1}, 8);
// returns 0x0, process_type = 1 (unsigned PD)
```

FastRPC logcat diagnostics from the driver (`libcdsprpc.so`) are visible with
`/system/bin/logcat -d`; DSP-side FARF/debug output was not reliably surfaced in
logcat, so the skeleton proof verifies execution through output buffers instead.

### Custom minimal skeleton

Because `qaic` is an x86_64 binary and no x86 user-mode path was usable here, a
minimal QAIC-compatible host/skeleton pair was hand-written:

- `tools/htp/fold8_skel.c`
- `tools/htp/fastrpc_test.c`
- `tools/htp/run_fastrpc_test.sh`

Skeleton ABI used for `remote_handle64` interfaces:

```c
int fold8_iface_skel_handle_invoke(remote_handle64 handle,
                                   uint32_t _sc,
                                   remote_arg *_pra);
```

- Methods 0/1 are open/close (return success in this stateless demo).
- Method 2 takes an int32 input buffer, computes a weighted signed checksum on
  the DSP, and writes result/metadata into an output buffer.
- Host opens URI
  `file://libfold8_skel.so?fold8_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp&_session=0`
  using `remote_handle64_open`, invokes with
  `remote_handle64_invoke` and
  `REMOTE_SCALARS_MAKE(2, 1, 1)` (`0x02010100`), then closes.

Build details that mattered empirically:

- Termux clang 21 can compile for Hexagon only up to `-mcpu=hexagonv79` with
  `-mhvx`; it rejects `-mv81` and `-mhmx`. The resulting v79 ELF was accepted by
  the v81 CDSP loader.
- Termux clang's Hexagon driver expects target libs/crt objects under
  `$PREFIX/bin/hexagon/lib/...`, so the script symlinks `$PREFIX/bin/hexagon` to
  the SDK's `Tools/target/hexagon` if missing.
- The ELF must have page-aligned `PT_LOAD` segments for the DSP loader. Default
  lld layout can put the RW segment mid-page and cause a DSP-loader failure
  (`Cannot protect segment ...`). The working flags are:

```sh
-fuse-ld=lld -Wl,-Bsymbolic \
  -Wl,-z,max-page-size=4096 -Wl,-z,norelro \
  -Wl,-z,separate-loadable-segments
```

- No SWIV section was required for unsigned-PD loading/execution in this test;
  an earlier prototype with appended SWIV also loaded, but the final script
  omits it.

Repro run output:

```text
unsigned_pd_enable rc=0x0
process_type rc=0x0 type=1 (1=unsigned)
open rc=0x0 handle=0xb400007d85608150
invoke rc=0x0 (0.439 ms)
dsp_out acc=-7 expected=-7 n=1024 sc=0x2010100 inbufs=1 outbufs=1 magic=0x464c4438
dot_i8 256x4096 rc=0x0 mismatches=0/256 (npu 3.183 ms, cpu 0.133 ms)
cap UNSIGNED_PD_SUPPORT            rc=0x0 val=1 (0x1)
cap HVX_SUPPORT_128B               rc=0x0 val=8 (0x8)
cap VTCM_PAGE                      rc=0x0 val=8388608 (0x800000)
cap VTCM_COUNT                     rc=0x0 val=1 (0x1)
cap ARCH_VER                       rc=0x0 val=32897 (0x8081)
cap HMX_SUPPORT_DEPTH              rc=0x0 val=0 (0x0)
cap HMX_SUPPORT_SPATIAL            rc=0x0 val=0 (0x0)
cap STATUS_NOTIFICATION_SUPPORT    rc=0x0 val=1 (0x1)
cap DSP_IMAGE_CONFIG               rc=0x0 val=1 (0x1)
close rc=0x0
PASS: custom v79 skel executed on HTP v81 CDSP unsigned PD
```

Capability-query notes:

- Request ID `2` (`DSPRPC_GET_DSP_INFO`) via `remote_handle_control` worked
  without using the opened handle; request ID `1` returned `0xe` in testing.
  `ARCH_VER=0x8081` exposes low byte `0x81` (v81).
- `HVX_SUPPORT_128B=8` is reported as 8 (128B HVX support count/contexts).
- `VTCM_PAGE=8388608` and `VTCM_COUNT=1` are raw driver values; do not assume a
  usable 8 MiB VTCM budget without further verification.
- `HMX_SUPPORT_DEPTH` and `HMX_SUPPORT_SPATIAL` returned 0. That may reflect what
  this capability API exposes under this image/domain rather than hardware
  absence; HMX was not exercised.

### What is not done on the NPU

The HTP path is currently a **proof of execution**, not an inference backend.
Full Qwen4 HTP inference would still require substantial work:

- Hexagon-optimized kernels for the low-bit formats actually used by the model
  (`IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS` MoE experts, `IQ4_NL` PLE, `Q4_K` head, `Q5_K`
  shared expert, etc.), using HVX/HMX/vtcm wherever appropriate
- Tiling and DMA/ION/dmabuf memory management for weights exceeding VTCM and
  physical RAM
- MoE routing and top-8 expert execution, shared expert, GDN, dense attention
  or QSA sparse indexer, HC, Engram/PLE, output head on DSP
- A v81/HMX-capable compiler or hand-written machine code; Termux clang 21 in
  this environment cannot emit v81/HMX code, and QNN is deliberately excluded
- Integration of an optional engine offload path with honest fallback to CPU

Until those exist, claims of "NPU inference" for this engine would be inaccurate;
the engine's token generation runs on ARM64 CPU.

**Measured NPU offload on this model (2026-12-18).** The IQ1_S expert path
does run correctly on the v81 CDSP - `--npu` per-row method 4 produced
token-identical greedy text to CPU - but it is not a speed win on this
model: down experts are IQ2_XXS/IQ2_XS, so fused method 8 (which needs
gate/up/down all IQ1_S) never engages, and both remaining methods lose to
CPU. Method 4 with unlimited budget burned 6.49M calls at 0.379 ms/call
(2458 s NPU time, 41.6 min wall for 6 tokens); with the default 1024-call
budget it is 0.83 tok/s vs 3.5-3.8 tok/s CPU; batched method 7 is the
least-bad NPU mode at 1.88 tok/s (7.8 us/row). `FOLD8_NPU_MAX_CALLS` is
the tuning that matters: a *finite* budget is what keeps `--npu` usable,
and on this model the best setting remains no offload.

---

## Comparison to the original X post

The motivating X post has since been located. The primary source is Paolo
Rosson (`@redp314`), who posted on X around 2026-12-07 with a 27-second video
demo: a custom C engine, written with Google Gemini Neon, running
Qwen4-35B-A3B (+ 20B Engram) on a Galaxy Z Fold 8 (12 GB RAM) **on the
Hexagon v81 NPU**, in a ~6 GB footprint, reporting ~520 tok/s reading
(prefill) and ~22 tok/s writing (decode), with no llama.cpp and no QNN
("bare-metal Hexagon v81 C"). His three claimed design decisions:

1. a whole MoE layer fused inside the NPU's 8 MB on-chip memory (VTCM);
2. a custom matrix-engine (HMX) kernel for the Gated DeltaNet layers;
3. the 11.5 GB Engram table streamed straight from UFS, never touching RAM.

**The source code was not open-sourced** (Rosson said open-sourcing was "the
plan" on Dec 8; his GitHub `pangoleen` hosts unrelated projects; Die Signal's
Dec 13 report confirms no code, no third-party reproduction, and no quality or
battery data had been published). The only independently checkable facts are
that the post and the model exist. He also reports running local AI apps on the
phone with the model day to day. Third-party spec-level analyses are
consistent with the real Qwen4 architecture: 30 GDN layers with a fixed ~63 MiB
F32 recurrent state, and the Engram table read as **only ~16 rows per token**
via pread/mmap from UFS 4.0 (the table is ~14.08 GB by spec at Q5_0; 11.5 GB as
posted). All performance claims remain self-reported via video. They are
nonetheless technically plausible in shape: Liu's analysis attributes the
~22 tok/s ceiling to off-chip LPDDR5X bandwidth, and comparable single-target
engines report ~131 tok/s decode for the same model on a DGX Spark and 93
tok/s on an RTX 4090 laptop with Strata + MTP. Notably, on that same 4090
laptop, mmap'd PLE tables plus an **explicit GPU expert cache**
(`--moe-cache-mib 4096`) doubled warm decode (24.4 -> 46.6 tok/s) - the same
memory-tiering pattern this engine pursues. A separate Dec 16 HN entry
references a native C/HVX Qwen4-35B-A3B engine on an unrooted Galaxy S25
Ultra; that is a different project and is tracked separately, not as
confirmation of these claims.

What is independently concrete in *this* engine:

- a real, from-scratch C engine built in this repo,
- real two-file Qwen4-35B-A3B + Engram IQ4_NL loading and coherent generation on
  the Fold 8 Ultra CPU,
- logits validated against an external llama.cpp reference (`cosine 0.997487`,
  matching argmax) - the layer-parity verification discipline that
  AI-written single-target engines depend on,
- measured CPU/GPU/NPU tok/s with explicit memory/page-cache caveats,
- a reproducible no-root custom FastRPC/HAL skeleton execution proof on the
  v81 CDSP,
- a reproducible no-root Adreno OpenCL compute proof, including the same
  int8 dot workload validated on CPU, GPU and NPU,
- `mincore`-based expert-residency instrumentation (`FOLD8_Q4_TRACE=1`)
  measuring what fraction of expert bytes are RAM-resident at the moment of
  need and at what reuse distance - the data needed to design an expert cache
  that beats OS LRU on a memory-starved phone.

Where the gap to the claimed demo lies, concretely:

- **HMX/VTCM fused MoE and GDN matrix-engine kernels**: this environment's
  Termux clang cannot emit Hexagon v81/HMX code (only v79), there is no QNN,
  and the FastRPC skeleton is scalar. The 8 MB VTCM fusion and HMX kernels are
  not reachable here; our NPU path runs IQ1_S dots only.
- **Controlled RAM residency**: Rosson reports a ~6 GB footprint on a 12 GB
  phone, i.e. an explicitly managed working set. This engine relies on the OS
  page cache over a 21.3 GB working set with ~11.35 GB RAM (and swap in use),
  which our instrumentation measures as ~76% of expert bytes cold at the
  moment of need. Closing that gap (an explicit expert cache/pinning policy
  tuned with the residency data) is the main open performance work.
- An apples-to-apples comparison is still not possible without the original
  artifact, its quantization/runtime choices, and a video re-measurement.
