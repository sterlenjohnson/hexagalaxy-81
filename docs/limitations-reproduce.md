# Limitations and reproduction

## Limitations

- Qwen4 generation is slow on this unit (~0.2-0.5 tok/s decode depending on
  backend and page-cache state). CPU is the default; `--gpu` offloads
  attention/SSM/router/output head to the Adreno GPU and `--npu` offloads IQ1_S
  expert dots to the Hexagon NPU. All three can run together (see
  [Three-backend run](validation-benchmarks.md#three-backend-cpgpunpu-run)).
- Qwen4 prefill is batched for `T > 1`, but decode is sequential and the GDN
  state recurrence / PLE history stay sequential over the batch.
- QSA sparse indexer is skipped for `n_ctx <= 2048`; `n_ctx` is capped at 2048
  with a warning. Dense causal GQA attention is used instead. Contexts beyond
  2048 are not supported.
- The GGUF MTP block (`block_count=41`, `nextn_predict_layers=1`) is not used.
- Quantized kernels are generic dequant/compute paths; no hand-tuned per-type
  kernels yet.
- Model weights (~21.3 GiB) exceed physical RAM (~11.35 GB); mmap/page-cache
  and swap behavior dominate cold/warm timing variance.
- Benchmark runs are short and not repeated/thermal-controlled; no root means
  page cache cannot be dropped for clean cold runs.
- The Hexagon NPU runs IQ1_S routed-expert dots in real inference via FastRPC
  (`--npu`, `src/npu.c`), validated bit-correct, but it is **slower than the CPU**
  for these small per-token dots: the per-row FastRPC path costs ~0.4 ms/call
  while the CPU does the same dot in ~1 µs. Batched HVX skeleton methods
  (7/8: ~2-9 µs/row, ~150x better than per-row) still land ~1.6-2x slower than
  the CPU at expert shapes, so they are wired in but **opt-in**
  (`FOLD8_NPU_BATCHED=1` / `FOLD8_NPU_FUSED=1`, both default off); see the
  batched-NPU section for the measurements. There is still no full HTP
  inference backend (attention/GDN/PLE/head on the DSP); no QNN is used.
- GPU work covers the OpenCL compute proof plus an optional offload of the
  output head, attention/SSM projections, PLE key/value and router
  (`--gpu`, `src/gpu.c`), which is the offload that measurably helps decode.
  A persistent GPU expert-slice cache for IQ1_S/IQ1_M (`gpu_expert_matvec`) is
  implemented and validated but **gated off** (`FOLD8_GPU_EXPERTS=1`): one OpenCL
  dispatch per expert matvec costs ~2-4 ms and halved decode speed, so it only
  pays once expert work is batched per dispatch. MoE IQ2_XXS/IQ2_XS experts and
  the remaining layers run on the CPU and are reported by type. The Adreno
  device reports ~5.5 GiB global memory (shared LPDDR, not separate VRAM), far
  less than the ~21.3 GiB model, so whole-model GPU residency is not possible.
- The CPU/GPU/NPU int8 comparison is a small workload with different overheads
  (single-thread CPU vs naive GPU kernel vs FastRPC transfer); it is not a
  tuned accelerator benchmark.
- Termux clang in this environment cannot compile for Hexagon v81/HMX; only v79
  code was built and accepted by the v81 loader. FARF/DSP debug log output was
  not reliably visible in logcat; verification used output buffers and host
  driver logs.
- Original X post claims are unverified.

---

### IQ2 SMMLA sign-mask lookup (2026-12-22)

A scratch-only 1 KiB `[128][8]` sign-mask table removed the per-group
`vtst`/mask construction in the IQ2_XXS and IQ2_XS SMMLA kernels. It was
bit-exact in the IQ2 and multi-token tests and passed all three greedy MD5
gates (`709cb7c1...`, `b28e7a46...`, `04a397cb...`). Resident-weight
microbenchmarks showed about 1.20-1.23x, but four cooled alternating 200-token
pairs were tied within thermal noise: baseline 13.25/13.31/13.54/12.59 tok/s
(mean 13.17), candidate 13.71/13.02/12.41/13.70 (mean 13.21), with individual
pairs from -8.3% to +8.8% and frequency caps down to 1.50/1.56 GHz. The
candidate was not integrated; `./fold8` remains SHA256
`11ef14738d44590d435e0a42492b0b6a72fe3e7a6f50fbcc6a5b56da2dd5a19a`.

## Reproduce

Build the engine:

```sh
cd ~/fold8-engine
make clean && make
```

Model info / benchmark (real two-file model):

```sh
M=~/models/qwen4/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
E=~/models/qwen4/Qwen4-35B-A3B-engram-IQ4_NL.gguf

./fold8 -m "$M" --engram "$E" --info -t 4 -c 512

./fold8 -m "$M" --engram "$E" --bench \
  --bench-pp 8 --bench-tg 8 -t 4 -c 64
```

Chat example:

```sh
./fold8 -m "$M" --engram "$E" -t 8 -c 512 \
  -p "What is the capital of France? Answer briefly." -n 16 --temp 0
```

FastRPC/HAL custom skeleton proof (requires extracted SDK and readable vendor
libs; script copies libs into app-private storage and sets the right library
environment):

```sh
cd ~/fold8-engine
./tools/htp/run_fastrpc_test.sh
```

Adreno GPU OpenCL proof (script copies the vendor graphics-library closure into
app-private storage):

```sh
cd ~/fold8-engine
./tools/gpu/run_opencl_test.sh
```

Validation artifacts from the development session (reference logit dump,
helpers) were kept under the approved temp area during testing; the source in
`tools/htp/` and this README capture the final reproducible path.

### Cache-aware routing and cold-expert skip (2026-12-22; swap default since 2026-12-23)

`moe_route_x()` in `src/qwen4.c`. Both change output. **Swap 1.0 is the default
since 2026-12-23** (set `FOLD8_ROUTE_SWAP=-1` to get the old exact routing); skip stays opt-in.
The output md5 gates change accordingly, and the old values apply only with `FOLD8_ROUTE_SWAP=-1`.

- `FOLD8_ROUTE_SWAP=<d>`: from rank `FOLD8_ROUTE_SWAP_RANK` (default 5, the
  last 3 of 8), a pick that is not resident (T1 or expert cache) is replaced
  by the most probable unselected resident expert if its log p is within `d`
  of the pick's (Skliar et al., arXiv 2412.00099, restricted to the tail).
  The weight is the true p.
- `FOLD8_MOE_SKIP_COLD=<tau>`: a non-resident pick whose share of the top-k
  mass is below tau is dropped with weight 0, and the dropped mass is not
  redistributed (`FOLD8_MOE_SKIP_RENORM=1` does redistribute it). The slot
  duplicates a resident pick, so every path keeps k slots.
- The exit line `route: N cache swaps, M cold skips` reports the counts.

TF gate (117 positions, `tools/tf_ref.txt --raw`, base repeat KL 0 exactly):

| arm | hit rate | KL mean | NLL delta | argmax |
|---|---:|---:|---:|---:|
| base | 85.8% | - | - | - |
| swap 0.5, rank 7 | 87.5% | 0.015 | +0.016 | 94.0% |
| swap 1.0, rank 6 | 89.3% | 0.025 | +0.028 | 97.4% |
| **swap 1.0 (rank 5)** | **90.8%** | 0.036 | -0.005 | 96.6% |
| skip 0.06 | 86.1% | 0.006 | +0.006 | 100% |
| skip 0.10 | 90.3% | 0.029 | -0.016 | 95.7% |
| skip 0.15 | 94.7% | 0.246 | +0.221 | 75.9% |

Swap 1.0 has a lower KL than the older `FOLD8_ROUTE_BIAS=0.15` (0.051), with
a similar gain in hit rate.

Sustained 1500-token essay, cooled to 41 C before each run, CPU only, two rounds:

| arm | tok/s | hit rate | cold wait |
|---|---|---:|---:|
| base | 7.98 / 7.95 | 87.0% | 6.3 / 6.4 s |
| **swap 1.0** | **8.61 / 8.56 (+7.9%)** | 92.7% | 2.5 / 2.8 s |
| skip 0.10 | 8.54 / 6.13* | 91.6% | 4.0 / 4.3 s |

*Run 6 started at a skin of 39.5 C and ran slow across the whole run. That
pattern looks like the foreground/cpuset trap, so treat this run as invalid.

Swap became the default on 2026-12-23.

Tried and not adopted:
- Fewer threads under the skin cap. 6 threads gave 7.1 / 8.4 tok/s, 4 threads
  pinned to cores 0-3 gave 5.6 / 5.7, and 3 threads gave 5.0 / 4.7. The clock
  caps rose only from 1.4 to 1.6-1.9 GHz, which does not make up for the lost
  cores.
- GPU experts (`FOLD8_GPU_EXPERTS=1`, `src/gx.c`) on the sustained run: 5.8 /
  6.2 vs 8.1 tok/s.

GPU experts with swap on (2026-12-23). adb dropped during this A/B, so the
cool-down gate did not hold; the comparison is valid only within each round.
- Round 1: CPU 10.43, GPU 9.10, split 8.34 tok/s.
- Round 2: CPU 8.10, GPU 6.16, split 6.47 tok/s.

GPU experts still lose, and stay opt-in. GPU kernels (gx_bench, 16 IQ1_S
experts, cooled):
- `FOLD8_GX_KSC` (popcount ksigns, now the default) makes down -14%: 0.255 ->
  0.220 ms.
- `FOLD8_GX_G1P` (IQ1 grid packed to 2 bits, a 4 KB ushort image) is
  neutral, 0.367 vs 0.360 ms. Once the grid moved to the texture image, the
  gathers stopped being the bottleneck: a call is about 0.16 ms of fixed
  launch and sync plus about 12 us per expert.
- Both variants match the CPU path: rel L2 9.56e-5.

Swap caveat: residency depends on when async expert reads complete, so
greedy output with swap on can vary between runs. Run pairs on the CPU
matched (3590f077 twice), but an earlier session gave 2cb6b869, and two GPU
runs differed. Use `FOLD8_ROUTE_SWAP=-1` for exact reproducibility.
