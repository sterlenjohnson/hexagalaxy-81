# Limitations and reproduction

## Current limitations (updated 2026-12-29)

- **Thermal ceiling on sustained writing:** The Galaxy Z Fold 8 Ultra throttles CPU caps from `3.63/4.74 GHz` down to `1.23–1.55 GHz` under sustained load (~10 tok/s over 1,500 tokens on Qwen4 vs 20–25 tok/s cool). Offloading `T=2` decode to the Hexagon NPU was tested and rejected (see [npu-matmul.md](npu-matmul.md)): it ran ~11% slower and heated the SoC more (`51°C` vs `49°C`). Use `--prefill-t 6 --decode-t 4.25` or `--cpu-dyn=balanced|cool` to manage heat.
- **Physical RAM vs model size:** Qwen4-35B-A3B (~21.3 GiB) and Gemma 4 12B (~6.3 GiB) exceed free Android RAM (~4–6 GB available), so experts (Qwen4/Inkling 2) and flash-streamed MLP layers (Gemma 4 12B) rely on async flash streaming and `srv_mem_guard`.
- **NPU prefill coverage:** Hexagon v81 HMX/HVX accelerates prompt prefill by default for Qwen4 (`267–278 tok/s` at 1K, `224–235` at 4K), Gemma 4 E4B (`370 tok/s` at `PP512`), Gemma 4 12B (`103 tok/s` at `PP512`), and Dory 2.0 (`130 tok/s` at `PP512`). Inkling 2 Mini stays on CPU prefill (`19.5 tok/s`) because 72% of prefill is `embd=2304` MoE experts (`GQ3`/`IQ4_NL` unsupported on NPU).
- **NPU vs CPU rounding:** NPU FP16 HMX and CPU FP32/int8 paths round differently, so wording on near-ties can differ even when KL is `4e-6..1.4e-2` (well below the `0.02` gate). Each path repeats deterministically.
- **Decode remains CPU-primary:** Per-token decode uses hand-tuned ARMv9 NEON/SDOT/SMMLA/SME kernels with MTP / prompt-lookup speculation; Adreno OpenCL (`--gpu`) and legacy per-row FastRPC (`--npu`) remain opt-in and slower than CPU on sustained runs.
- **Hexagon toolchain:** Termux clang compiles for `hexagonv79` + HMX via `llvm-mc` and is accepted by the v81 loader (`tools/htp/build_npu_mm.sh`). Without `libhmxgdn_skel.so`, all models fall back cleanly to the CPU.
- **Determinism with cache-aware routing:** `FOLD8_ROUTE_DET=1` (default) uses a per-layer logical LRU cache so `FOLD8_ROUTE_SWAP=1.0` now repeats bit-identically across runs and matches speculative == plain. Use `FOLD8_ROUTE_SWAP=-1` for exact unswapped routing.

---

## Historical notes & validation records (2026-12-22 – 2026-12-23)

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
