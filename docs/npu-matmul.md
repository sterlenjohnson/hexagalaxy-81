# Matrix multiply on the NPU (Hexagon v81, HMX FP16)

Used by default for reading Qwen4 prompts, from 16 tokens on. Without the library, with
`FOLD8_DENSE_PIN=0` or after an NPU failure the CPU does the work. Code: `tools/htp/npu_mm.h` (NPU side, included by `hmx_gdn_skel.c`),
`tools/htp/npu_mm_host.c` (test), `tools/htp/build_npu_mm.sh` (build and run the test).

The NPU reads the GGUF weights as they are, unpacks them to FP16 with its vector unit (HVX) and
multiplies with its matrix unit (HMX). There is no second copy of the weights.

## Layouts

| What | Layout |
|---|---|
| X in shared memory | FP16 rows, `[T][K]` |
| X tile, 2 KB | 32 tokens x 32 columns; one vector holds two tokens, interleaved |
| W tile, 2 KB | 32 rows x 32 columns; vector `j` holds columns `2j` and `2j+1`, interleaved by row |
| Y in shared memory | FP16, `[M / 32][T rounded up to even][32]`, 128-byte aligned |

HMX takes up to 32 tiles (64 KB) per instruction and keeps adding until the result is stored, so K can be
larger than 1,024. Weights are unpacked 16 times too large and the output scale is 1/16, which keeps small
weights out of the FP16 subnormal range (HVX flushes those to zero).

## On-chip memory (8 MB)

| Part | Size |
|---|---|
| Lookup tables, HMX output scale | 64 KB |
| 6 threads: two 64 KB input buffers, 32 KB of gather results each | 960 KB |
| X tiles | 2 MB, so T x K is at most 1M (256 tokens at K = 4,096) |
| Y slots | 24 x 16 KB |
| W slots, 32 rows x K each | the rest, ~4.6 MB: 18 slots at K = 4,096 |

The GDN worker uses the same memory, so every job reloads the tables and the output scale.

## Threads

Thread 0 only drives HMX. The other five take work in order: write out a finished result column if there is
one, otherwise unpack the next 32-row strip. Each has two input buffers, so the next strip loads while the
current one unpacks. A slot is reused once its result has been written out.

## Results (2026-12-28, real weights, error against `src/quant.c` in f32)

| Matrix | Type | K x M | Tokens | Error | Time |
|---|---|---|---|---|---|
| attn_qkv_gate | Q4_K | 2048 x 12288 | 256 | 9.5e-4 | 1.06 ms |
| ssm_out | Q4_K | 4096 x 2048 | 256 | 9.0e-4 | 0.39 ms |
| attn_q | Q5_K | 2048 x 8192 | 256 | 9.0e-4 | 0.96 ms |
| attn_output | Q5_K | 4096 x 2048 | 256 | 9.3e-4 | 0.52 ms |
| hc_attn_up | Q4_K | 256 x 8192 | 256 | 1.0e-3 | 0.19 ms |
| hc_attn_down_inject | Q8_0 | 8192 x 260 | 128 | 2.9e-4 | 0.15 ms |

The limit is 2e-3. Also tested with 1, 32 and 33 tokens. A 45 s stress run with random token counts gave
18,626 runs with identical results. These times leave out the call from the CPU and the f32/FP16 conversion.

Unpacking experts on 6 threads, compared with the CPU decoder:

| Type | Error | Time per 512 x 2048 matrix |
|---|---|---|
| IQ1_S | 3.0e-4 | 17 us |
| IQ1_M | 3.0e-4 | 21 us |
| IQ2_XXS | 3.8e-4 | 26-27 us |
| IQ2_XS | 2.9e-4 | 28 us |

All experts of all 40 layers: 0.68 s in the first run, 0.50 s in later ones. The plan's limit was 1.5 s.

## Traps

- **DMA out of on-chip memory returned old data.** Any transfer that was not a whole number of 2 KB tiles
  could deliver what the slot held before. `syncht`, a scatter store-release, descriptor alignment, the bypass
  bits and the order bit did not help. The cause is unknown. Results are written with vector stores and a cache
  clean instead: 1-4% slower on the large matrices, 16-30% on `hc_attn_up`.
- A slot's "ready" count still belongs to its previous column until the slot is freed. The HMX thread has to
  check both.
- On v81 the IEEE `.sf` vector add, subtract, multiply and abs return 0. `v81_hvx_compat.h` replaces them.
- Gather offsets are 16 bits, so a 32-row strip has to stay under 64 KB. Wide rows are split into 2,048 columns
  (1,024 for Q8_0) with a 2D DMA.

## Experts (`tools/htp/npu_moe.h`, mailbox job 2)

One job computes `down(SiLU(gate(x)) * up(x))` for up to 64 (expert, up to 128 tokens) pairs. The CPU copies the
next experts into one of two 24 MB buffers while the NPU works on the other, so the expert cache stays ordinary
memory (mapping all of it for the NPU would pin 1-2.5 GB). Weights pass through 20 on-chip slots of 128 KB; the
other threads gather tokens, unpack, run SiLU and write results while thread 0 drives HMX.

## Hyper-connections (`tools/htp/npu_hc.h`, mailbox job 3)

One job does down, SiLU, up, the sigmoid gate and the mix over the four streams for up to 128 tokens. The gates
(16 KB per token) never leave the NPU. The CPU does the residual update of the step before, the norm and the
FP16 conversion in one pass over the token's residual.

## Checks (2026-12-28)

`FOLD8_NPU_CHECK=1` makes the CPU repeat every expert and hyper-connection step (1K prompt, all 40 layers):

| Step | Rows | Error | Worst row |
|---|---|---|---|
| experts | 327,680 | 8.0e-4 | 1.8e-3 |
| hyper-connection, mixed | 81,920 | 8.6e-4 | 3.9e-3 |
| hyper-connection, inject | 81,920 | 2.1e-4 | 4.7e-4 |

Quality gate (KL, limit 0.02): read 0.0083, deep 0.0118, far 0.0140.

Trap: `Q6_Vw_equals_Vsf` truncates. The reference project's fast sigmoid takes it for a rounding conversion and is
up to 1.6e-3 off; with it the same gate gave far 0.0232, over the limit. `mm_sigmoid4` is within 4e-6.

| Paired test, both arms with dense matrices on the NPU | 1K | 4K |
|---|---|---|
| experts on the CPU | 155-161 tok/s | 95-111 tok/s |
| experts on the NPU | 205-221 tok/s | 165-179 tok/s |
| gain | +33% (3 of 3) | +70% (3 of 3) |

## Default since 2026-12-28

| Prompt | Before (main) | Now | Gain, paired |
|---|---|---|---|
| 1K | 128-145 tok/s | 267-278 tok/s | +101% (3 of 3) |
| 4K | 70-79 tok/s | 224-235 tok/s | +207% (3 of 3) |

Runs started at 44 C with all 8 cores allowed. Writing right after the prompt was 17-20% faster, because reading
heats the phone less. Twenty server requests in a row (33 to 1,260 tokens) kept about 160 tok/s on a hot phone.
The 100 questions give the same 95 right answers.

- **Batches of 2,048 tokens** are used when the NPU works and at least 1.8 GB is free: each expert is unpacked half as
  often (4K: 221 to 266 tok/s in single runs). The result is the same as with 1,024.
- **Shortest prompt**: the NPU was faster at every size tried, 29 (+18-32%), 41 (+30-43%) and 96 tokens (+43-52%).
- Per-token loops on the CPU (embeddings, expert sums) now use all threads.

| Switch | Meaning |
|---|---|
| `FOLD8_NPU_MM=0` | only the GDN blocks on the NPU, as before |
| `FOLD8_NPU_MM_MINT=16` | fewest tokens per batch |
| `FOLD8_NPU_MOE=0`, `FOLD8_NPU_HC=0` | experts or hyper-connections back to the CPU |
| `FOLD8_NPU_CHECK=1` | the CPU repeats every step, errors are printed at the end (slow) |
| `FOLD8_NPU_FAIL_AT=n` | GDN job n fails, to test the takeover by the CPU |

What is left at 4K (14.7 s): GDN recurrence 2.6 s and hyper-connections 2.3 s on the NPU, experts 2.5 s, attention
scores 1.6 s on the CPU.

## T=2 verify thermal-shift probe (2026-12-29, Step 4.4a — no-go)

Tested offloading `T=2` MTP verify to the Hexagon v81 NPU (`FOLD8_NPU_MM_MINT=2`) over 500 generated tokens with default expert cache and `FOLD8_DENSE_PIN=1` to check whether moving dense, HC, or MoE work off the CPU improves sustained speed by easing thermal throttling:

| Arm (500 tok, greedy `--temp 0`) | Decode tok/s | Verify ms/cyc | Decode CPU% | Skin temp | Max MHz (p/P) | NPU calls / wall (DSP) |
|---|---:|---:|---:|---:|---:|---|
| CPU verify (`MINT=16`, default) | **10.81** | **149.0** | 511% | `37°C → 49°C` | `3628/4742 → 1785/1747` | prefill only (0.84 s) |
| NPU dense + HC (`MINT=2`, `MOE=0`) | 9.59 (-11.3%) | 169.8 | 504% | `42°C → 49°C` | `1785/1747 → 1555/1497` | 34.8K / 11.7 s (8.0 s DSP) |
| NPU dense + HC + MoE (`MINT=2`, `MOE=1`) | 9.55 (-11.7%) | 164.8 | 474% | `42°C → 51°C` | `3302/3648 → 1555/1497` | 78.2K / 29.4 s (19.3 s DSP) |

Verdict: **no-go** (Step 4.4b whole-layer NPU decode stays gated off). `npu_gdn_wait()` busy-spins and `pool_run()` spins all 6 threads across 35K–78K tiny `T=2` staging/drain calls, so CPU usage barely drops (`474–504%` vs `511%`) while adding up to 19.3 s of active HMX/HVX DSP heat inside the same SoC thermal envelope (`51°C` vs `49°C`). Fixed a latent `hc_pend` flush bug in `src/qwen4.c` where `hc_mix_batch()` could take the CPU `T==2` fused path while `hc_npu_on()` had deferred residual updates.

## Dory 2.0 and Gemma 4 prompt reading on the NPU (2026-12-29, Steps 5.1 & 5.2)

Generalized `tools/htp/npu_mm.h` (`MM_VERSION` 6) and `src/npu_mm.c` for non-Qwen4 models without duplicating weights in RAM:
- Fixed `mm_packx()` to use power-of-2 token chunks (`<= 32`), `mm_mult()` to decompose `K / 32` into power-of-2 HMX `mxmem` steps, and 64 KB-aligned VTCM slots (preserving `K=256` `H.lo` stride for `npu_hc`), supporting any `K % 256 == 0`.
- Added the `MM_Q4_0` HVX unpacker (`Q4_0` 2560×2560 `2.06e-4` at 7,495 GMAC/s; 3840×3840 `2.08e-4` at 5,401 GMAC/s).
- Added dense-only initialization (`npu_mm_init_staged()`, 16 MB X/Y arena + 36 MB reusable staging dma-buf), host-side K-tiling (`K > 8192`) and M-striping (`M > 12288`), `npu_mm_run_fd()` (resident models), and `npu_mm_run_mem()` (flash-streamed raw buffers).

| Model | Batch | CPU prefill | NPU prefill | Speedup | KL vs CPU (mean / max, top-1) |
|---|---:|---:|---:|---:|---|
| Dory 2.0 4B (`Q4_K_M`) | `PP128` | 38.30 tok/s | **61.19 tok/s** | 1.60× | `0.000022` / `0.000183` (99.2%, 128 rows) |
| Dory 2.0 4B (`Q4_K_M`) | `PP512` | 31.32 tok/s | **129.60 tok/s** | **4.14×** | — |
| Dory 2.0 4B (`Q4_K_M`) | `PP1248` (`long.txt`) | 29.12 tok/s | **108.09 tok/s** | **3.71×** | exact greedy md5 (`c2ce02d12e52`), decode `13.23` vs `12.78 tok/s` |
| Gemma 4 E4B (`Q4_0`) | `PP128` | 39.85 tok/s | **87.32 tok/s** | 2.19× | `0.000004` / `0.000023` (**100.0%**, 128 rows) |
| Gemma 4 E4B (`Q4_0`) | `PP512` | 76.74 tok/s | **370.08 tok/s** | **4.82×** | — |
| Gemma 4 12B (`Q4_0`, flash) | `PP512` | 16.40 tok/s | **102.76 tok/s** | **6.27×** | `0.000020` / `0.000179` (**100.0%**, 32 rows; `0.00 ms/tok` flash wait) |

Switches: `FOLD8_DORY_NPU=0` and `FOLD8_GEMMA_NPU=0` force CPU prefill (both default on when the DSP library is present).

## Inkling 2 Mini profile (2026-12-29, Step 5.3 — gated no-go)

Profiled `Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf` (`INK2_PROF=1`, 198-token prompt, `19.50 tok/s` = `51.18 ms/tok`):
- **Experts dominate prefill (`36.84 ms/tok`, 72.0%)**, using `embd=2304`, fused `gate+up`, and `situ` activation across 128 experts (`GQ3`/`T42` 20.8%, `IQ4_NL` 12.5%, `IQ1`/`IQ2` 66.7%).
- **Dense matrices are 19.1% (`9.78 ms/tok`)**, of which 81.0% are `IQ4_XS` (50.8%) and `BF16` (30.2%); already-supported `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` represent only **~3% of total prefill time**.
- Verdict: **no-go** (below the 70% coverage gate without writing a new `embd=2304` fused-`gu` DSP MoE kernel plus `GQ3` and `IQ4_NL` HVX unpackers).
