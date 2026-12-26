# Kernel → hardware map (lightening compute)

Every tensor kernel in the engine, mapped to the hardware that can actually
run it faster. Hardware reachability is **measured on this device**, not
taken from cpuinfo flags or datasheets: `tools/isa/isa_probe*.c` (EL0
execution probes — SME traps with SIGILL despite its flags) and
`tools/gpu/gpu_ext_probe.c` (Adreno OpenCL extensions). Chip facts and the
format analysis live in `docs/quant-hardware.md`; phase timings below are
the README's `FOLD8_Q4_TRACE` measurements (warm decode forward ~2.0 s =
attn/PLE 0.85 + MoE 0.88 + head 0.27; cold: MoE 75%, I/O-bound).

## 0. Hard constraint: RAM is the scarce resource — no big weights, ever

The working set is 21.3 GiB against 11.35 GB of unified LPDDR (CPU+GPU+NPU
share it; the README measured 974 MiB of GPU residency dropping expert
residency 82%→60%, and memory pressure has restarted this phone). Every
kernel optimization below must keep the resident footprint **flat or
smaller**. Current scratch budget, for scale: batch dequant scratch
`B->wrow` = n_threads × hc_dim f32 = **256 KB**, `q4_dot_row` block buffer
= **1 KB** stack, afio staging ≈ **0.8 MB**, expert cache = opt-in, hard
capped (`FOLD8_EXPERT_CACHE_MB`).

**Forbidden (each one multiplies the footprint):**

- Resident dequantized-weight copies of any kind — e.g. caching hot experts
  as BF16 would store ~5× the packed IQ1_S bytes (0.72 MB slice → ~3.7 MB)
  and defeat the memory-tier policy; the opt-in expert cache is the *only*
  permitted resident weight copy and kernels must read from mapped slices
  or it directly, never write dequantized rows into it.
- Materialized INT8/FP16 weight tensors (int8 is 5× IQ1_S bytes; an fp16
  head upload would be ~1 GB vs the 273 MiB packed buffer — on the same
  unified LPDDR).
- New persistent GPU device buffers beyond the existing ones (head/Q4_K
  stays packed on device, dequantized in-kernel like `q4k_gemv` already
  does).
- Any per-token or per-layer buffer that scales with model size.

**Required patterns:**

- Dequantization stays streaming (block/row-wise) into per-worker scratch —
  and fp16/bf16 operand scratch is *half* the f32 bytes, so the planned
  kernels shrink scratch (256 KB → 128 KB), they do not grow it.
- Activation conversion is per-call and transient (n_in = 2-8K elements =
  8-32 KB per matvec call).
- INT8 expert work renormalizes in registers; weights stay packed.

## 1. Reachability matrix (measured)

| capability | CPU (EL0) | GPU (Adreno 840) | NPU (Hexagon v81) |
|---|---|---|---|
| f32 NEON FMLA | ✓ (baseline, auto-vectorized) | ✓ (fp32 kernels, in use) | ✓ scalar |
| int8 dot | ✓ `sdot` (dotprod) — used by qmat.c Q8_0 path | ✓ `cl_khr_integer_dot_product`, `cl_qcom_dot_product8` — **unused** | ✓ HVX (in use; measured slower than CPU) |
| int8 matmul | ✓ `smmla` (i8mm) — used by qmat.c 2×2 pairs | via dot8 | — |
| BF16 dot/product | ✓ `bfdot`/`bfmmla` — **unused** (no `+bf16` in CFLAGS) | ✓ `cl_qcom_bfloat16_product` — **unused** | — |
| FP16 arithmetic | ✓ `fmla .8h` (fphp) — **unused for dots** (fp16 only as storage) | ✓ `cl_khr_fp16` — **unused** (kernels are fp32/int8) | — |
| SVE (bf16/i8mm) | ✓ but **VL = 128-bit = NEON width** → predication only, no throughput | — | — |
| SME matrix (f32/f16/bf16/i8) | **✗ SIGILL at EL0** (ZA kernel-gated; smstart alone runs) | — | — |
| MX-FP8 / MXFP6 / MXFP4 (NVFP4-class) | **✗ no cpuinfo flags**; clang exposes only mf8 SME intrinsics (toolchain ≠ hardware, and SME is blocked anyway); no MXFP4/6 in clang 21 | **✗ no fp8/mx extension** | ✗ SDK silent; HMX unreachable (toolchain caps at v79) |

The engine's current build (`-march=armv8.2-a+fp16+dotprod+i8mm`) already
targets the first two NEON rows — and qmat.c's Q8_0 GEMM is the only place
int8 hardware is actually used today. Everything marked **unused** is
free throughput sitting on the table.

## 2. Kernel inventory and mapping

### A. Dequant kernels (`src/quant.c`) — the compute tax

| kernel | format | current impl | vectorization status | hw path to lighten |
|---|---|---|---|---|
| `deq_iq1_s` | IQ1_S gate/up (24 layers) | 2048-entry grid LUT, dependent loads | **blocks vectorization** (README micro-bench) | emit FP16/BF16 directly (values are binary-exact in FP16; see §3) |
| `deq_iq1_m` | IQ1_M (8 layers) | 2048-grid + per-ib scales | same | same |
| `deq_iq2_xxs/xs` | IQ2 down-projs (40 layers) | grid LUTs (8/512-entry) + sign bits | scalar | FP16/BF16 emit; or int8 after per-block renorm |
| `deq_q4_k/q5_k` | shared expert, hc/ssm/qkvz, head | K-quant bit unpack (6-bit scales/mins) | scalar bit twiddling | FP16/BF16 emit (~0.05%/0.4% rounding) |
| `deq_iq4_nl` | PLE table (11.5 GB stream) | 16-entry float LUT | scalar LUT | **`vqtbl4q_f32`** (16-entry table = 4 NEON regs) |
| `deq_q8_0`, F16/BF16/F32 | misc | simple mul/convert | auto-vectorized | fine as-is |

### B. Dot kernels (`src/quant.c`, `src/qmat.c`)

| kernel | current impl | hw mapping |
|---|---|---|
| `dot_f32` (router, f32 tensors) | 4× unrolled f32, auto-vectorized FMLA | at f32 NEON peak already; router is GPU-offloadable (`gq_router` exists) |
| `q4_dot_row` F16/BF16 branch | **scalar convert-each-weight loop** — worst per-element path in the engine | weights are already fp16/bf16 in memory: dot them natively (`fmla .8h` / `bfdot`→f32 acc), convert activations once per call |
| `q4_dot_row` default (block dequant → `tmp[256]` → f32 dot) | dequant tax + f32 dot at NEON peak | dequant straight to FP16/BF16 operand buffers, dot at 2× rate (IQ1/IQ2/Q4_K/Q5_K/IQ4_NL) |
| `FOLD8_IQ1_FUSED` scalar fused dot | measured 0.09× | dead end (README) — keep off |
| `row_dot_exact` (batch matmul inner) | f32 loop on pre-dequantized rows | batched prefill: dequant rows to FP16/BF16, dot T tokens per row |
| qmat.c Q8_0 GEMM | `vdotq_s32` (dotprod) + `vmmlaq_s32` (i8mm 2×2) | **already maps int8 hardware** — the in-repo template for activation quantization (`quantize_row_q8_0` + prepack + scales) |

### C. Model kernels (`src/qwen4.c`) by phase share (warm decode)

| kernel / phase | share | current | mapping |
|---|---|---|---|
| MoE experts (IQ1_S gate/up ×24L, IQ1_M ×8L, IQ2 down ×40L, Q4_K ×1L; 8 routed + shared/layer) | **0.88 s (44%)** warm, 75% cold | dequant→f32 dot via `matvec_expert` (NPU/GPU opt-in, CPU default) | §B fp16/bf16 dequant+dot = 2×; int8 = 4× ceiling; NPU loses (measured), GPU experts gated off (dispatch-bound) |
| PLE/Engram: IQ4_NL 16-row gather + **BF16 `ple_key` [2048→8192] / `ple_value` [2048→2048] matvecs** + conv1d + grouped RMSNorm | part of 0.85 s | BF16 matvecs run the **scalar convert loop** (§B) despite weights being natively BF16 | `bfdot` on raw BF16 weights (activations→bf16 once/call): kills the convert tax, ~0.4% activation rounding; IQ4_NL gather → `vqtbl4q_f32` |
| Attention (10 full-attn layers: qkvz/Q4_K, RoPE, dense GQA scores, softmax) + HC/GDN elementwise | rest of 0.85 s | f32 NEON auto-vectorized; `--gpu` offloads qkvz/ssm/attn/head (measured help) | elementwise is already at peak; score dots could go bf16/fp16; GPU offload is the proven lever here |
| Output head Q4_K [2048→248320] (273 MiB/token) | 0.27 s | GPU offload measured 27-31 ms (8-33× CPU) with **naive** kernels | GPU: `cl_khr_fp16` / `dot8` / bf16-product kernel rewrite — biggest single tensor, biggest GPU upside |
| Router F32 [2048→256] ×40 layers | small | f32 dot | fine; GPU-offloadable |
| Sampler (248320-logit scan) | small | f32 scan | memory-bound, not compute |

### D. GPU kernels (`src/gpu.c`)

`q4k_gemv` (uint4 packed loads — the 10× win that made the head offload
worth it), fp32 GEMV, naive int8 dot. All three ignore the GPU's native
datatype extensions (§1): fp16 doubles the rate, `dot_product8` gives
native int8 dots, `cl_qcom_bfloat16_product` gives bf16 products. Kernel
rewrites here compound with C (head/attention are the phases GPU already
wins).

### E. NPU (`src/npu.c`, `tools/htp/fold8_skel.c`)

Methods 4/7/8 (IQ1_S dot / batched HVX / fused triple) + int8 dot + RMSNorm.
Measured: batched HVX lands 1.6-2× slower than CPU at expert shapes;
per-row is 150× worse. HMX unreachable (toolchain caps at v79). **Mapping
verdict: keep as instrumentation/experiment only; no compute to lighten
here that the CPU doesn't do faster.**

## 3. Format exactness (what survives the trip to each operand width)

IQ1_S dequantized value = `d × odd(1..15) × (grid{-1,0,1} ± 0.125)` —
`0.125 = 2⁻³`, odd ≤ 15: every component is FP16-representable; the
products round at 2⁻¹¹ (~0.05%) in FP16 (caveat: fp16 subnormal floor
~6e-8 — real GGUF scales are ~1e-3..1e-2, safe; an exponent-normalizing
renorm removes the caveat entirely). BF16 rounds weights at 2⁻⁸ (~0.4%)
but `bfdot` accumulates in **f32** (no accumulator error). FP16 dot
accumulates in fp16 — chunk/promote to f32 for long dots. IQ2/Q4_K/Q5_K/
IQ4_NL follow the same pattern (grid/LUT values exact in FP16; products
round as above). INT8 needs per-block renormalization (the qmat.c Q8_0
machinery) plus activation quantization — highest rate, highest risk.

## 4. Priorities — execution status and measurements (2026-12-17)

1. **PLE BF16 matvecs → `bfdot` — DONE, default ON** (`FOLD8_BF16_DOT=0`
   restores the scalar path). Kernel measured **8.97×/9.03×**
   (`tools/bench_fastpaths.c`: ple_key 10.03→1.12 ms, ple_value 2.51→0.28 ms
   per pass). Gates: logits cosine **0.99999999**, max|diff| 1.5e-3, top-1
   match, top-5 5/5, top-10 10/10; greedy text byte-identical; unit rel err
   1.4e-5 (`tools/test_bf16_dot.c`). Model-level phase effect (~3% of
   attn/ple) is inside this device's ±20% run-to-run noise band — the
   kernel measurement and logits gate are the evidence.
   *RAM: +16 KB transient scratch; weights read in place.*
2. **IQ1_S/IQ2 vectorized dequant → FP16/BF16 dots — DONE for the dequant
   side, default ON** (bit-identical; `FOLD8_DEQ_SCALAR=1` restores the
   scalar paths). Dequant kernels alone: IQ1_S **1.49×**, IQ2_XXS **3.41×**,
   IQ2_XS **1.34×** (`tools/bench_deq.c`). Bit-exactness proven by
   `tools/test_deq_exact.c` (random packed data, memcmp). Model level,
   same-session A/B: **prefill +41%** (0.61→0.86 tok/s), **decode +19%**
   (0.52→0.62 tok/s), RSS +38 MB (92 KB of f32 LUTs + noise). The wide-
   operand *dot* half (fp16 `fmla .8h` / bf16 `bfdot` on dequantized rows)
   was NOT needed to reach these numbers — the dependent grid-row gather
   was the tax, and f32 row LUTs removed it with zero precision cost.
   *RAM: −128 KB scratch direction; +92 KB constant LUTs.*
3. **IQ4_NL gather → `vqtbl4q_f32` — DEPRIORITIZED by call-site analysis.**
   PLE dequant runs ~3K elements/token (24 gathers × ple_head_dim); at the
   measured 5 Gelem/s that is microseconds — the PLE cost is the SSD row
   gather (I/O), not dequant compute. Documented, not implemented.
4. **GPU fp16 kernel rewrite — CLOSED, measured dead end.**
   `tools/gpu/fp16_probe.c`: half2-vs-float FMA rate ratio **0.99×**
   (7.18 vs 7.09 GMAC/s), and the driver's `vload_half2` returns `float2` —
   half is promoted to float internally, so no half2 SIMD path exists on
   this driver despite `cl_khr_fp16` being advertised. An fp16 head kernel
   would buy nothing; the existing packed-weight f32 cooperative kernel
   stays. (Probe also documents driver quirks: `clCreateContext` needs an
   explicit device list; buffers with host_ptr need the gpu.c flag
   convention.)
5. **INT8 expert path (`sdot`) — IMPLEMENTED, default OFF, re-gate CLOSED
   NEGATIVE** (`FOLD8_IQ1_INT8=1` opts in for experiments). Kernel measured
   **14.45×** in isolation (0.67→0.05 ms per 512×2048 matvec,
   `tools/bench_fastpaths.c`); decomposition: ternary weights exact int8 +
   per-32-block amax/127 activation quantization + exact-f32 delta
   correction; unit error 6.9e-4 of product L1 (`tools/test_iq1_int8.c`).
   The real-binary re-gate (alternating ON/OFF/ON/OFF bench pairs) killed
   the default-on case on two independent grounds:
   - **Text divergence at n=16**: greedy argmax flips mid-sentence from the
     activation-quantization noise (`...France is not Lyon...` vs
     `...Germany is Berlin. The capital of Italy is Rome.`) — small logit
     perturbations compound through greedy decoding, so unit tolerance is
     not a sufficient gate.
   - **No model-level speedup**: moe phase ON avg 1040.7 ms vs OFF avg
     1020.1 ms (+2%, noise-worse). The isolated 14× does not translate:
     after 4-thread pooling the gate/up dots are only ~6% of the moe
     phase, which is partly I/O-bound (expert-slice streaming), so the
     compute saving is swallowed. (The first A/B pair showing moe −12.7%
     was run against a stale binary predating the code — pure noise, caught
     before it could mislead a default decision.)
   Decode-sequential path only; batched prefill keeps dequant+f32.
   *RAM: ~0 transient (per-call int8 rows ~2 KB + scales/sums).*

Device-noise caveat for all model-level numbers: this unit swings ±20-25%
between consecutive identical runs today (same-arm attn/ple phase 774→1112
ms across the P1 A/B), so kernel-level benches and logits gates carry the
evidence; phase-level deltas below ~10% need alternating pairs and remain
indicative only.

**Not mapped (measured dead ends):** SME matrix ops (EL0 SIGILL),
MX-FP8/MXFP4/FP6 (no hardware flags, no GPU extension, toolchain-only),
NPU expert dots (slower than CPU), SVE width (128-bit VL = NEON width —
predication only).

## 5. Validation hooks

- Phase timers: `FOLD8_Q4_TRACE=1` (embed / attn+ple / moe / head shares)
- Correctness gate: `tools/check_logits` + `tools/debug_logits` (cosine and
  top-k vs the current path; target cosine ≥ 0.999, top-1 unchanged on the
  standard prompts)
- Quant-time split: `qmat_t_quant` / `qmat_t_gemm` in `src/qmat.c`
- Residency/IO: `FOLD8_Q4_TRACE=1` mincore instrumentation (README)
