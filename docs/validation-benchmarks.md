# Validation and benchmarks

## Validation

### Tokenizer

The Qwen4 tokenizer path was checked byte-for-byte against the latest llama.cpp
reference on 5 tests; earlier chat prompt token IDs matched exactly. Example real
chat prompt for `What is the capital of France? Answer briefly.` (33 tokens,
non-thinking default):

```text
248045 8678 198 24342 286 4879 369 716 310 974 13 248046 198 248045
846 198 3710 369 279 6511 314 9338 30 21134 25899 13 248046 198
248045 74455 198 248068 248069
```

### Historical dummy-sidecar check

Before the full Engram sidecar was downloaded, a sparse dummy sidecar was used
to validate architecture/formulas. That run produced logits with cosine
`0.99624` and matching argmax `1575`. This is historical pre-completion evidence
only; the real validation below uses the full sidecar and supersedes it.

### Real two-file raw greedy check

Prompt: `The capital of France is` (raw, `-t 8`):

- top-1: id `11751` `' Paris'`, logit `16.515621`
- top-2: id `3750` `' known'`, logit `14.872865`
- top-3: id `1259` `' __'`, logit `14.866679`
- generated: `" Paris. The capital of France is not"`
- cold-ish prefill: 5 tok in `23.668 s` (`0.21 tok/s`)
- decode: 8 tok (7 forward passes) in `18.557 s` (`0.38 tok/s`)
- RSS `2653 MB`
- later warm `--dump-logits` run took `10.256 s` wall for the prefill path

### Real chat check

Prompt: `What is the capital of France? Answer briefly.` (default non-thinking
template, reasoning effort `off`):

- generated text: `Paris.`
- prompt: 33 tokens (IDs above)
- prefill: 33 tok in `110.867 s` (`0.30 tok/s`)
- decode: 2 tok (2 forward passes) in `7.917 s` (`0.25 tok/s`)
- RSS `3387 MB`; shell elapsed `1:59.32`

### Logit comparison against llama.cpp reference

Compared on token sequence `760 6511 314 9338 369` using external
`tools/q4_ref` and engine `--eval` output on the real two-file model:

- reference top-1: `11751` `' Paris'`, logit `16.581297`
- ours vs reference:

| metric | value |
|---|---:|
| max abs diff | `1.025954` |
| RMSE | `0.152892` |
| L2 diff | `76.189` |
| L2 ours | `1073.317` |
| L2 reference | `1065.905` |
| cosine similarity | `0.997487` |
| top-1 match | yes (`11751`) |
| top-5 overlap | `5/5` |
| top-10 overlap | `9/10` |

External reference run took `50.228 s` wall (`172.88 s` user, `36.83 s` sys).

---

## Measured real-model CPU benchmarks

Command shape:

```sh
./fold8 -m <main.gguf> --engram <engram.gguf> --bench \
  --bench-pp 8 --bench-tg 8 -t <4|8> -c 64
```

| threads | prefill | decode | RSS |
|---:|---|---|---:|
| 4 | 8 tok, `13.675 s`, `0.59 tok/s` | 8 tok, `16.077 s`, `0.50 tok/s` | `2858.9 MB` |
| 8 | 8 tok, `8.044 s`, `0.99 tok/s` | 8 tok, `14.370 s`, `0.56 tok/s` | `2859.1 MB` |

Earlier runs under different cache pressure measured `-t 4` `0.40/0.45 tok/s`
and `-t 8` `0.47/0.51 tok/s` (prefill/decode), which shows how strongly this
workload depends on memory state. These are single short runs, not a
statistically robust comparison.

With batched prefill, a later `-t 8` run of the same command measured
`50.0 s` prefill (`0.16 tok/s`) and `118.6 s` decode; sequential-path baselines
in that same memory state were `113.2 s` and `117.4 s` prefill. In a back-to-back
A/B (sequential then batched, same warm state) prefill was `115.2 s` vs
`47.8 s`, i.e. ~`2.4x` faster; decode is unchanged code and only moves with
page-cache state.

Caveats for these numbers:

- CPU only; no NPU offload is active in the engine.
- Runs before 2026-12-17 were taken while the Samsung Light-performance
  profile was active; removing it improved a same-prompt paired decode by
  ~1.8x (0.21 -> 0.38 tok/s) and cut run storage reads by ~2.7x. Numbers
  from the two regimes are not directly comparable.
- Qwen4 prefill is batched for `T > 1` (linear projections reuse each weight
  row across the batch, attention covers the whole prompt causally, MoE is
  grouped per expert); decode stays sequential token-by-token. The GDN
  recurrence and the PLE history convolution are still sequential over the
  batch. `FOLD8_Q4_PREFILL=0` restores the fully sequential path.
- Benchmark length was kept short (8/8 tokens, `-c 64`) because real two-file
  model evaluation is very slow and memory-heavy on this unit.
- Combined weights (~21.3 GiB on disk) exceed ~11.35 GB RAM. RSS here is only
  resident pages touched during the run, not total model size; page-cache state,
  swap, UFS behavior, and thermal throttling matter.
- Runs happened after prior model activity, so pages were likely partially warm.
  Root is unavailable, so dropping caches or locking weights cannot be done.
- These are single short runs, not a statistically robust benchmark; treat them
  as measured sanity numbers with the stated caveats.

---

## GPU (Adreno 840) via OpenCL

The Adreno GPU is the third usable compute engine. `/dev/kgsl-3d0` is mode 666
and opens from Termux; sysfs reports `gpu_model: Adreno840v2` and frequency
points up to 1.3 GHz. `/dev/dri/*` is still denied, so the OpenCL path goes
through KGSL, not DRM. No root is required.

OpenCL 3.0 is brought up with app-private copies of the vendor graphics
libraries. The same rules as the NPU path apply: keep `/vendor/lib64` off
`LD_LIBRARY_PATH`, never copy vendor `libc++.so`, and let bionic/system `libc++`
be used. The ICD closure includes `libOpenCL.so`, `libOpenCL_adreno.so`,
`libCB.so`, `libgsl.so`, `libadreno_utils.so`, `libllvm-glnext.so`,
`libllvm-qcom.so`, `libadreno_compiler_cl.so` and their vendor dependencies.
`OCL_ICD_VENDORS` points at a directory containing an `adreno.icd` file that
names `libOpenCL_adreno.so`.

Reported device:

```text
GPU OpenCL device: QUALCOMM Adreno(TM) 840 | QUALCOMM
  version: OpenCL 3.0 Adreno(TM) 840
  driver:  OpenCL 3.0 QUALCOMM build: 0842.19.11 Compiler E031.50.19.27
  compute units: 12 | global mem: 5542 MiB | local mem: 32 KiB
```

`tools/gpu/opencl_test.c` resolves the ICD entry points with `dlopen`/`dlsym`
(no OpenCL headers needed), compiles two kernels at runtime, runs them on the
GPU, and validates the results against CPU references:

- fp32 GEMV `512x512`: `max_rel_err=0.000e+00`, 50 reps in `31.298 ms`
  (`0.84 GFLOP/s`)
- int8 dot product `256x4096`: `0/256` mismatches, 50 reps in `130.152 ms`
  (`0.81 GOPS/s`), CPU reference `0.121 ms`

These kernels are deliberately naive (one work item per output row, serial
inner loop). They prove GPU compute correctness, not GPU peak performance.

### Optional GPU offload (`--gpu`, `--gpu-strict`)

The engine can offload Qwen4 matvecs to the Adreno GPU. It is off by default:
enable with `--gpu` or `FOLD8_GPU=1`. Offloaded tensors are the output head,
attention/SSM projections (Q4_K/Q5_K/Q8_0), the PLE key/value projections
(BF16) and the per-layer router (F32); F32 and BF16 have their own GEMV
kernels. Weights are uploaded once into persistent device buffers; only
activations move per token. If OpenCL cannot be brought up, the engine prints
a warning and keeps the CPU path; it never crashes. CPU behavior is unchanged
when the flag is absent.

`--gpu-strict` (or `FOLD8_GPU_STRICT=1`, which implies `--gpu`) removes the
silent CPU fallback: an unsupported tensor type or a failed dispatch is a hard
error naming the type/tensor, e.g. the MoE expert tensors
(`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`) that have no OpenCL kernel. CPU is
still used when the documented speed heuristic says it is faster: a matvec
below `262144` multiply-accumulates (override with `FOLD8_GPU_MIN_MACS`) skips
the GPU dispatch, and the first such skip is logged.

- `src/gpu.c`, `src/gpu.h` hold the headerless OpenCL host code
  (`dlopen`/`dlsym`, same style as `tools/gpu/opencl_test.c`).
- The 273 MiB of Q4_K weights are uploaded once into a persistent device buffer;
  nothing is uploaded per token. Each token writes the 2048-float activation,
  runs the GEMV kernel producing 248320 logits, reads them back into
  `m->logits`, and synchronizes.
- The `q4k_gemv` kernel ports the Q4_K dequant+dot from `src/quant.c`: one work
  item per output row, 16-byte `uint4` weight loads, eight independent
  accumulators. Reading the weights as packed vectors instead of single bytes
  was worth ~10x (`611 ms` -> `27 ms` per token); this is a bandwidth/sector
  effect, not a math change.

Validated on the real two-file model with `--dump-logits`, prompt
`The capital of France is` (all 248320 logits compared):

| metric | CPU vs GPU |
|---|---:|
| top-1 | `11751` on both (`16.515621` vs `16.515612`) |
| top-5 / top-10 overlap | `5/5`, `10/10` |
| cosine similarity | `1.000000000` |
| max abs diff | `2.38e-05` |
| RMSE | `1.89e-06` |

Head-only timing of the full 248320-logit GEMV (5 reps): CPU `753 ms`
(1 thread) / `240 ms` (4 threads) vs GPU `27-31 ms` (~33 GFLOP/s), i.e. ~8x
faster than the 4-thread CPU path. A 4-token greedy generation produced
identical text (` Paris. The capital`) on both paths. The device reports a
5542 MiB per-process global-memory limit, so only the ~273 MiB head can be
resident, not the whole ~21 GiB model.

### Same int8 dot workload on CPU, GPU and NPU

All three compute engines executed the identical `256x4096` int8
matrix-vector product and matched the CPU result exactly:

| backend | time | throughput | notes |
|---|---:|---:|---|
| CPU, 1 Oryon thread (`-O3 dotprod i8mm`) | `0.10–0.13 ms` | ~16–21 GOPS/s | reference result |
| GPU, Adreno 840 OpenCL | `2.59 ms/rep` | ~0.81 GOPS/s | naive kernel, 0/256 mismatches |
| NPU, Hexagon v81 CDSP | `3.2–6.0 ms` | ~0.35–0.66 GOPS/s | includes FastRPC buffer transfer, 0/256 mismatches |

This is not an apples-to-apples performance comparison: the CPU number is a
single thread with no transfer, the GPU number is a naive kernel averaged over
50 launches, and the NPU number includes host↔DSP buffer transfer through
FastRPC. It does show that all three compute engines can run the same low-bit
workload correctly. For this small workload the CPU is much faster; larger,
better-tuned accelerator kernels would be needed to change that.

A separate NPU round-trip (weighted int32 checksum over 1024 elements) took
`0.4–0.5 ms`, illustrating the fixed FastRPC/HAL overhead.

## Three-backend CPU+GPU+NPU run

All three compute engines run in a single inference with `--gpu --npu`. The
dispatch policy in `src/qwen4.c` is:

- **CPU** orchestrates and runs everything neither accelerator supports:
  IQ2_XXS/IQ2_XS routed experts, norms, HC, GDN recurrence, PLE history, the
  shared expert, and all glue.
- **GPU** (`--gpu`, OpenCL) runs the attention/SSM projections, the per-layer
  router, the PLE key/value projections and the output head, from persistent
  device buffers (~974 MiB resident in the measured run).
- **NPU** (`--npu`, FastRPC) runs IQ1_S routed-expert gate/up/down dots. With
  the GPU also on, the NPU keeps IQ1_S until its call budget
  (`FOLD8_NPU_MAX_CALLS`, default 1024) is spent, then the CPU takes over.

Measured on the real two-file model, prompt `The capital of France is`,
`-t 8 -c 64 --temp 0` (single runs; page-cache state moves these a lot):

| configuration | prefill | decode | output |
|---|---:|---:|---|
| CPU only | `0.14–0.52 tok/s` | `0.18–0.57 tok/s` | ` Paris. The capital of France` |
| `--gpu` (attn/head/router/PLE on GPU) | `0.13–0.22 tok/s` | `0.33–0.45 tok/s` | identical |
| `--npu` (IQ1_S experts on NPU) | `0.12 tok/s` | `0.39 tok/s` | identical |
| `--gpu --npu` (all three) | `0.15 tok/s` | `0.14 tok/s` | identical |

The all-three run is **correct but not faster**: the NPU's ~0.4 ms/call FastRPC
dispatch is slower than the CPU's ~1 µs IQ1_S dot, so routing experts to the
NPU costs more than it saves at this token size. The GPU attention/head
offload is the one that reliably helps decode (`0.18 -> 0.33-0.45 tok/s` versus
CPU in the same session). These numbers are single short runs under memory
pressure, not a controlled benchmark; see the caveats above.

A persistent GPU expert-slice cache for IQ1_S/IQ1_M (`gpu_expert_matvec`, LRU
under a byte budget) is implemented and validated (57% hits, 0 evictions, output
identical) but is **gated off** behind `FOLD8_GPU_EXPERTS=1`: one OpenCL
dispatch per expert matvec costs ~2-4 ms and halved decode speed
(`0.45 -> 0.22 tok/s`) in the measured run. Expert GPU work only pays when it is
batched across experts/tokens per dispatch (the EXPDEC approach), which is the
next step, not yet done.

---

## GPU whole-token decode for dense Qwen3: `src/gq3.c` (2026-12-22)

Enable with `FOLD8_GQ3=1`; it needs the Qualcomm OpenCL ICD (`OCL_ICD_VENDORS=LD_LIBRARY_PATH=tools/gpu/out/icd`).
For a dense Qwen3 Q8_0 model it runs each decode token entirely on the Adreno. Prefill stays on the CPU, and the
KV rows are copied between the two caches on hand-over.

- **Weights.** Q8_0 is repacked into `qs[rows][n]` int8 plus `d[rows][n/32]` fp16. Q, K and V are stacked into one
  matrix, and gate and up are row-interleaved into another.
- **Matvec.** Coalesced: lanes read consecutive 16-byte chunks of one row and use `dot_acc_sat_4x8packed_ss_int`
  (cl_khr_integer_dot_product). Activations are quantized exactly like the CPU's `quantize_row_q8_0`.
- **Five kernels per layer:**
  1. QKV matvec.
  2. q/k head norm + RoPE + KV store + attention, with the output quantized in the same kernel.
  3. o matvec + residual add + the next RMSNorm, done by the last work-group to finish (atomic counter).
  4. gate|up matvec + SwiGLU.
  5. down matvec (f32 activations) + residual + next norm.

  The tied head runs once at the end.
- **Recording.** The whole token is recorded once with `cl_qcom_recordable_queues` and replayed each token. Only
  `{pos, token}` are written before replay. The context also asks for `cl_qcom_perf_hint` HIGH (`FOLD8_GQ3_PERF`).
- **Knobs.**
  - `FOLD8_GQ3_REC=0`: direct enqueue instead of the recording.
  - `FOLD8_GQ3_LPR` (default 64) and `FOLD8_GQ3_LPRD` (default 16): lanes per row in the matvecs.
  - `FOLD8_GQ3_KPROF=1`: per-kernel timing.
  - `FOLD8_GQ3_CHECK=1`: also runs the CPU path every step and compares the logits.

**Fidelity** (Qwen3-0.6B Q8_0, 128 greedy steps, `FOLD8_GQ3_CHECK=1`): top-1 agrees with the CPU on 98.4–99.0% of
steps, mean cosine 0.99991, mean KL(cpu||gpu) 1.2e-3. The output is coherent, but it is not bit-identical: the KV
cache is fp16 and the summation order differs.

**Speed** (Qwen3-0.6B Q8_0):

| run | CPU fold8 -t 6 | GPU gq3 |
|---|---|---|
| burst tg128 -c 1024 | 70–90 tok/s | 53–57 tok/s |
| **sustained tg2048 -c 4096, cooled to 40 C, alternating** | **31.0 / 27.6 tok/s** (skin 39.9 -> 45.0 / 47.3) | **37.8 / 37.3 tok/s** (skin 39.8 -> 45.0 / 45.1) |

Cold and short, the CPU wins. Sustained, the GPU wins by about 28%: it finishes the same 2048 tokens 12–20 s
sooner for the same or a smaller skin rise, and it is steadier from run to run.

**What the tuning showed** (KPROF, per token):
- About 12 ms of GPU time per token is matvec, which works out to roughly 50 GB/s. The 512 MB microbenchmark
  reaches 68 GB/s, but with only 2–8 MB per matrix each kernel's ramp-up and drain costs more.
- Going from 16 to 64 lanes per row: +11%.
- Fusing from about 14 kernels per layer down to 5: ±0. Launch count was not the bottleneck.
- Recordable queue vs direct enqueue: roughly equal when cold (55 vs 56). Under load, direct enqueue fell to 35
  tok/s while the recording held 53, so keep recording on.

**For Qwen4 (MoE).** The routed experts (0.69 MiB each) are even smaller than these matrices, so they would sit
deeper in that small-kernel regime on the GPU. The promising split is the dense spine: attention, the shared expert
and the head on the GPU, the routed experts on the CPU.

## NPU row split for the MTP verify matmuls: `FOLD8_NPU_SPLIT` (2026-12-22)

The aim is less heat for the same speed. In a 60 s sustained int8 streaming probe, both runs cooled to 40 C first:

| | bandwidth | skin rise |
|---|---|---|
| CPU | 63 / 54 GB/s | +7.0 / +7.3 C |
| NPU (HVX) | 30.4 / 30.5 GB/s | +2.2 / +2.1 C |

That works out to about 1.7x more bytes per degree of skin on the NPU. `FOLD8_NPU_SPLIT=f` gives the last
fraction `f` of the rows of every dense Q4_K matmul with T = 2..4 to the NPU. That covers the MTP verify passes
through attn_qkv_gate, ssm_out, hc_*_up and the 273 MB output head. The CPU pool computes the other rows at the
same time. Prefill (T > 4), T = 1 and every other quant type stay on the CPU.

**Pieces**
- `tools/htp/f8npu_skel.c` is the DSP side.
  - A persistent worker: FastRPC method 3, with an rpcmem arena and a 256 B mailbox. It polls the mailbox, so a
    round trip costs 0.6 µs instead of the 0.4 ms of a FastRPC call.
  - Six qurt threads.
  - Q4_K kernel:
    - Rows are repacked lanes = rows: 32 rows per HVX vector, 4864 B per (32-row block, superblock).
    - `vrmpyacc` with the activation bytes as the scalar operand.
    - `vmpyieacc` applies the scales.
    - A qf32 vector combine: `(dy*d)*(64*Sh+Sl) - (dy*dmin)*(64*Mh+Ml)`.
    - l2fetch prefetches one block ahead.
  - Activations use a hi/lo pair per 256 values: x = dy*(64*xh + xl), with |xh| <= 127 and |xl| <= 32.
- `src/npu_mb.c` is the host side.
  - `npu_mb_init`: the arena plus 2 x 4 MB of in/out space.
  - `npu_q4k_register`: repacks rows once, on first use.
  - `npu_q4k_submit` / `npu_q4k_wait`: quantise and flush the activations, post the job, spin, invalidate, copy
    out.
  - A 0.5 s wait timeout. If it fires, the NPU is disabled and the CPU computes those rows.

**Standalone, real blk.0.attn_qkv_gate (2048 x 12288, 14.2 MB)**
- NPU alone: 376 / 426 / 624 µs at T = 1 / 2 / 4, which is 36 / 31 / 21 GB/s.
- Error vs the CPU hi/lo kernel: relative RMS 3.1e-4 (4.1e-4 on the head).

**Two DSP traps found while wiring it in**
1. **About 10 s per invoke.** Any single FastRPC invoke that runs for about 10 s gets its session reset. The host
   sees rc 104 (ECONNRESET), and fold8 hung waiting for a job that would never finish. The time limit holds
   whether the worker is busy or idle: one run died after 36,724 jobs, another after 4,389, both at 10.5 s.
   - Fix: the worker returns after a 2 s epoch, between jobs. The host thread re-invokes in a loop.
   - The worker resumes from the done sequence number, so a job posted across the gap is neither lost nor run
     twice.
2. **Worker restart race.** Re-created pool threads started from `last = 0`, while the global `seq` was already
   non-zero. They ran a stale slice and underflowed `pending`, which hung the next job. Workers now start from
   `seq_base`.

After both fixes: 150k back-to-back jobs in 45 s, and gapped runs (1.5 ms, 20 ms, 2.5 s), with no failure.

**Idle backoff.** The worker spins for 5 ms after each job; decode jobs arrive faster than that. After 5 ms with no
job, the worker and its pool threads sleep-poll at 100 µs. That way the DSP does not burn its turbo vote during
CPU prefill or while fold8 is idle.

**Fidelity.** TF gate with `FOLD8_NPU_T1=1 FOLD8_DENSE_BATCH=0`, vs the CPU:
- f=0.5: KL 0.0073, NLL -0.014, argmax 96.4%.
- f=0.35: KL 0.0087, NLL -0.007, argmax 95.7%.

That is the same band as the accepted SME prefill (KL 0.0078). The sky n=64 md5 stays b58b31dc at f=0.35.

**Speed.** On a 400-token run (cool start), the split looked about 13% faster: 14.3 vs 11.1–14.0 tok/s.
Sustained it does not help. The test is 1500 tokens with `-c 2048`, cooled and alternating; skin sits at the
47 C cap in every run:

| arm | decode tok/s |
|---|---|
| CPU only | 8.11 / 7.88 / 8.34 / 8.08 |
| f=0.5, max vote | 7.40 / 7.05 |
| f=0.3, nom vote | 8.12 / 6.71 |
| f=0.25, svs vote | 8.05 / 7.91 |

Under the cap, CPU, DSP and DRAM share one power budget. Dense Q4_K is limited by memory bandwidth, so it costs
about the same on every unit. **`FOLD8_NPU_SPLIT` stays off by default.** `FOLD8_NPU_VOTE=max|nom|svs` selects
the DSP DCVS vote.

## Cross-model lessons: Qwen3.5-9B, Gemma-3-12B, Bonsai on CPU / OpenCL / Vulkan (2026-12-22)

Qwen3.5 (`qwen35`) is the same hybrid backbone as Qwen4: GDN with state 128, 16 groups, dt rank 32; full
attention every 4th layer; head dim 256. Qwen4 adds MoE, hyper-connections, PLE and an indexer.
`tools/gguf_budget.c` prints the architecture keys and the bytes per role.

All runs below use prism llama.cpp, `-t 6`, starting from 41.9 C. Each cell is pp128 / tg32 in tok/s:

| model (bytes/token) | CPU | OpenCL | Vulkan |
|---|---|---|---|
| Qwen3.5-9B Q4_K_M (5.1 GB) | 15.3 / 6.1 | 24.2 / 3.9 | **52.3 / 9.6** |
| Gemma-3-12B Q2_K_XL (4.0 GB) | 2.9 / 2.6 | 3.1 / 1.6 | DeviceLost |
| Bonsai-8B Q2_0 ternary (2.0 GB) | 6.1 / 5.0 | 5.6 / 3.5 | **63.5 / 21.3** |
| Bonsai-8B Q4_0 (4.6 GB) | 52.7 / 12.9 | 83.2 / 9.5 | 63.5 / 13.6 |
| Bonsai-27B Q1_0 (3.6 GB, `qwen35`) | 6.6 / 2.0 | 6.0 / 1.5 | 20.1 / 3.7 |

Sustained tg256 (both runs peak at about 47 C):

| model | CPU | Vulkan |
|---|---|---|
| Bonsai Q2_0 | 6.2 | **19.0** |
| Qwen3.5-9B Q4_K | 4.9 | 5.0 |

**Rule.**
- Formats limited by memory bandwidth (Q4_K, Q4_0) tie across CPU, GPU and NPU once the phone is at its heat
  cap. That is why the NPU Q4_K split gives nothing sustained.
- Low-bit formats (1–2 bit) are limited by unpack arithmetic on the CPU, and the GPU sustains about 3x the CPU
  there, at the same skin temperature.
- Vulkan beats llama.cpp's OpenCL only because those OpenCL kernels are tuned for Q4_0. fold8's coalesced
  OpenCL kernels already reach 68 GB/s.

**Qwen4 decode, where the time goes** (`FOLD8_PF_PROF=1`, 83 MTP verify batches, 10.6 s):

| stage | time | share |
|---|---|---|
| routed experts | 4.44 s | **42%** |
| GDN | 2.43 s | 23% |
| hyper-connection mix | 1.22 s | 12% |
| full attention | 0.93 s | 9% |
| head | 0.85 s | 8% |

- Routed experts: IQ1_S/IQ2 gate+up 2.30 s, down 1.48 s, plus 2.06 s of loading misses from storage,
  overlapped; the expert cache hits 91%.
- GDN: the in-projection (Q4_K) is 1.31 s; the recurrence is only 0.34 s.
- All dense Q4_K is 3.10 s, running at about 27 GB/s at T=2.

**Applied to Qwen4.** The GPU lever is the low-bit routed experts, in both decode and prefill. To pay off, that
path needs:
- no per-matvec host sync (the old `--gpu` made about 250 round trips of 0.19 ms per token);
- one top-k readback per layer;
- the expert cache in a zero-copy `CL_MEM_ALLOC_HOST_PTR` arena.

Putting the dense Q4_K prefill on the GPU is unlikely to beat SME (623 GMAC/s). Prefill GDN runs the recurrence
token by token, sweeping its 64 KB-per-head state twice per token; a chunked (WY) delta rule is a separate CPU
win for prefill.
