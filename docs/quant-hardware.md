# Chip research & quantization analysis (2026-12-17)

Question: is IQ1 "too dense" for this hardware, and what are FP8/BF16 good
for here? Method: measure the chips on the device (no web access in this
environment), tie the results to the engine's measured bottlenecks, then
reason about formats. Probes live in `tools/isa/` (fork-isolated; a direct
SIGILL handler re-executes the faulting instruction forever — measured while
writing them).

## 1. The chips (measured on SM-F976U / SM8850)

**CPU** — 8 cores, two clusters: 2× 4.74 GHz prime + 6× 3.63 GHz
(`/sys/devices/system/cpu/*/cpufreq/cpuinfo_max_freq`). cpuinfo flags:
`asimddp i8mm bf16 fphp asimdhp sve sve2 svebf16 svei8mm sme smei8i32
smef16f32 smeb16f32 smef32f32`.

**EL0 reachability (the decisive part — cpuinfo flags ≠ what user code may
execute; `tools/isa/isa_probe.c`):**

| feature | probe | result |
|---|---|---|
| SVE basic | ld1/add/st1 | **OK** |
| SVE vector length | svcntb | **16 bytes = 4×f32 lanes (128-bit)** — no width edge over NEON |
| SVE BF16 dot | svbfdot_n_f32 | **OK** |
| SVE I8MM matmul | svusmmla_s32 | **OK** |
| SME smstart/smstop | SVCR toggle | OK |
| SME ZA access | svzero_za | **SIGILL** |
| SME matrix (f32/f16/bf16/s8 mopa) | svmopa_za32_* | **SIGILL — all formats** |
| NEON int8 dot (dotprod) | vdotq_u32 | OK |
| NEON int8 matmul (i8mm) | vmmlaq_s32 | OK |
| NEON BF16 dot | vbfdotq_f32 | OK |
| NEON fp16 arithmetic | fmla .8h | OK |

**Verdict: the SME matrix engine is kernel-gated at EL0 on this device** —
streaming-mode toggling is allowed but every ZA instruction traps, so SME
throughput is unreachable from Termux regardless of the cpuinfo flags. What
IS reachable: NEON and 128-bit SVE with **int8 dot/matmul, BF16 dot, and
full fp16 arithmetic**. The engine's current `-march=armv8.2-a+fp16+dotprod
+i8mm` build uses the first three families but **not `+bf16`** — the BF16
dot products are free throughput sitting on the table.

**GPU** — Adreno 840 v2, OpenCL 3.0 (driver 0842.19.11), 12 compute units,
~5.5 GiB unified global memory. Measured in-engine: naive fp32 GEMV
0.84 GFLOP/s, int8 dot 0.81 GOPS/s; the Q4_K output-head GEMV runs 27-31 ms
on GPU vs 240-753 ms on CPU (~8-33x) with naive kernels. The extension list
(`tools/gpu/gpu_ext_probe.c`) shows the GPU natively exposes exactly the
datatype paths the engine's kernels do not use yet:

- `cl_khr_fp16` — native FP16 storage/arithmetic
- `cl_khr_integer_dot_product` + `cl_qcom_dot_product8` — native int8 dot
- `cl_qcom_bfloat16_product` — native BF16 multiply/accumulate
- `cl_khr_subgroups` (+ extended types/shuffle/vote), `cl_qcom_ml_ops`
- **no FP8/MX/FP4 extension of any kind**

**Native microscaling formats (NVFP4-class): absent on every engine.**
NVFP4 (E2M1 weights + E4M3 block scales + FP32 tensor scale, Blackwell
tensor cores) has no counterpart here. The Arm-world answer is the OCP MX
family (MXFP8 E4M3/E5M2 + E8M0/32, MXFP6, MXFP4), and the toolchain knows
about part of it: clang 21's `arm_sme.h` exposes `svmfloat8_t` and the
`svmopa/svmla_*_mf8_*_fpm` SME intrinsics — but (1) this chip's cpuinfo
lists no FP8/MX feature flags at all (`sme smei8i32 smef16f32 smeb16f32
smef32f32` is the whole SME subset), (2) SME is EL0-blocked anyway (ZA
SIGILL, section 1), (3) clang 21 has no MXFP4/MXFP6 intrinsics at all,
(4) the GPU exposes no fp8/mx extension, and (5) the Hexagon SDK headers
carry no format information. The closest *native* datatype paths this SoC
actually offers are: **int8 dot products** (CPU `sdot`/`smmla` + GPU
`integer_dot_product`/`dot_product8`), **BF16 products** (CPU `bfdot` +
GPU `cl_qcom_bfloat16_product`), and **FP16** (CPU `fmla .8h` + GPU
`cl_khr_fp16`). Kernel-level consequences are mapped in
`docs/kernel-hw-map.md`.

**NPU** — Hexagon v81 (ARCH_VER 0x8081): HVX 128B ×8 contexts, VTCM 8 MB ×1,
unsigned-PD FastRPC via the AIDL HAL. `HMX_SUPPORT_DEPTH/SPATIAL` query 0
(inconclusive per SDK 6.7.0.0, which exposes no HMX format attributes), and
Termux clang cannot target v81/HMX at all (only ≤v79, `-mhmx` rejected) —
treat HMX as unreachable from this environment. Measured: batched HVX IQ1_S
methods land ~1.6-2x slower than the CPU at expert shapes.

**Memory** — 11.35 GB LPDDR (unified CPU/GPU/NPU), UFS ~1.4 GB/s sequential
(O_DIRECT measured), ~33 MB/s effective random fault-in under cold page
cache. Working set 21.3 GiB > RAM: the memory wall is the defining
constraint.

## 2. Measured bottlenecks (engine telemetry, README)

- Warm decode forward ~2.0 s = attn/PLE 0.85 + **MoE 0.88 (44%)** + head
  0.27. Cold: MoE 75% (I/O-bound).
- Warm MoE: ~2.7 ms per expert activation (0.72 MB slice, 3.1M MACs) ≈
  1.15 GMAC/s per expert — far below any hardware peak: warm MoE is
  **dequant-compute-bound**, not bandwidth-bound.
- IQ1_S dequant is the compute tax: ternary {-1,0,1} over a 2048-row
  codebook grid + fp16 scale; grid-codebook loads block vectorization
  (README micro-bench: fused scalar 0.09x; the default dequant→tmp→dot
  path sits near the NEON f32 peak ~10.5 GOPS/s).

## 3. Is IQ1 "too dense"?

**As storage: no — it is the sparsest format that fits.** IQ1_S is
1.5625 bpw (50 B / 256 weights). The model only exists on this phone
because of it: 21.3 GiB working set vs 11.35 GB RAM. BF16 storage would be
~10x the bytes (~130+ GB), FP8 ~5x (~55+ GB) — both physically impossible,
and re-quantizing is not an option anyway (no source weights, only the GGUFs).

**As compute: yes, partially — the dequantization, not the bits, is the
tax.** Warm MoE runs at ~1.15 GMAC/s/expert because every block pays
grid-codebook lookups before the dot. The fix is not wider formats (bytes
explode); it is feeding the already-dequantized values to hardware that
eats them faster — which this chip can do (section 1): fp16 arithmetic at
2x the f32 rate, BF16 dots, int8 dots/matmul.

Key exactness fact: **ternary {-1,0,1} × fp16 scale dequantizes exactly
into FP16** (±scale or 0 — no rounding). An FP16-weight × FP16-activation
dot (fphp/asimddp, 2x f32 rate) is therefore lossless on the weight side;
BF16 operands round the product to 7 mantissa bits (~0.4% relative per
weight, averages out over 2048-term dots — standard practice, but measure).
Ternary maps exactly to int8 {-1,0,1} for sdot/smmla paths, at the cost of
quantizing activations.

## 4. What FP8/BF16 are good for here

- **FP8: dead end on this device.** No FP8/MX feature flags in cpuinfo
  (the clang headers expose MF8 intrinsics — toolchain support is not
  hardware support), no FP8 in the Hexagon SDK attribute set, unreachable
  on Adreno in any verified form. And as a weight format it is 5x IQ1
  bytes — the model would not fit. Do not plan around FP8.
- **BF16: yes, as a compute operand type** (verified executable: NEON
  `bfdot`/`bfmmla` and SVE `svbfdot`). Useful for dequantized-weight dots
  and prefill-batch attention matmuls with f32 accumulation. Not as
  storage.
- **FP16: the exact dequant target for ternary weights** (section 3) and
  2x-rate arithmetic — the cheapest first win.
- **INT8: highest ceiling** (sdot/smmla verified; int8 rates typically 2-4x
  f32 NEON) but activation quantization is a precision risk — measure
  before betting.
- **SME: unreachable** (EL0 SIGILL). **SVE: 128-bit VL — no width edge
  over NEON on this chip**; its bf16/i8mm intrinsics work but bring
  predication, not throughput.

## 5. Recommendations (priority order)

1. **FP16/BF16 dequant→dot expert kernels** for IQ1_S decode matvecs
   (MoE = 44-75% of every forward): add `+bf16` to CFLAGS (free — verified
   executable), dequant blocks to FP16 (exact for ternary) and dot in fp16
   or bf16→f32. Expected: up to ~2x on the dequant-bound warm MoE phase.
   Validate with `tools/check_logits` against the current path.
2. **INT8 ternary expert kernel** (sdot/smmla) only after (1) is measured:
   higher ceiling, activation-quantization risk, needs a perplexity/logit
   check before trust.
3. **GPU head/offload kernel work**: the Q4_K output head (273 MiB, every
   token) already runs 8-33x faster on Adreno with naive kernels; probe
   `cl_khr_fp16` and write multi-row fp16 GEMV before touching anything
   else on the GPU.
4. **Skip SME** (EL0-blocked), **skip FP8** (no hardware evidence, bytes
   explode), **deprioritize NPU** for expert dots (HVX path measured 1.6-2x
   slower than CPU; HMX unreachable in this toolchain).
5. Keep weights as-is: IQ1_S/IQ2/IQ4 storage is forced by the memory wall
   and is not the problem — the problem is the dequant compute tax, which
   (1)-(2) attack directly.

## 6. Repro

```sh
cd tools/isa
clang -march=armv9.2a+sve+sme+bf16+dotprod+i8mm -O2 isa_probe.c -o isa_probe  && ./isa_probe
clang -march=armv9.2a+sve+bf16 -O2 isa_probe2.c -o isa_probe2 && ./isa_probe2
```

Expected on SM8850/Termux: SVE/NEON bf16/i8mm/fp16 OK; SME ZA + mopa SIGILL;
VL 16 bytes.