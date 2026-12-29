# Development log: 2026-12-23 to 2026-12-26

## Interactive chat, dense pinning, grouped verify attention (2026-12-23)

**`--chat`** (Qwen4): one process, many turns. The KV/GDN/PLE/MTP state stays
loaded between turns, so each turn only reads its own new tokens, and the model
load and expert-cache warm-up happen once. Type a message per line (end a line
with `\` to continue it), `/reset` to clear, `/exit` to quit. Greedy
(`--temp 0`) uses MTP speculation; otherwise it samples. Replies default to at
most 1024 tokens (`-n` overrides). When the 2048-token context fills, it starts
a fresh conversation (keeps the system prompt).
- Exactness (`FOLD8_ROUTE_SWAP=-1`, greedy): turn 1 is byte-identical to the
  single-prompt run (md5 5f29a313); turn 2 equals a single run over the whole
  85-token conversation while reading only 29 tokens.
- Stats per turn go to stderr: tokens read/written, tok/s, context used.

**`FOLD8_DENSE_PIN` (default 1):** at load, the 787 non-expert tensors of the
main file (1.60 GB; token_embd stays mapped, `FOLD8_DENSE_PIN_EMBD=1` adds it)
are copied into `/dev/dma_heap/system` dma-bufs, which cannot be swapped or
reclaimed (app `RLIMIT_MEMLOCK` is 64 KiB, so mlock is not an option), and
the file pages are dropped. 44-token prefill 27 -> 55 tok/s; 1500-token
decode neutral (8.41/8.86 vs 8.57/8.81); output identical. `FOLD8_EC_PIN=1`
does the same for the expert cache arena (opt-in): keep the cache <= 3 GiB with
it - a 6 GiB pinned cache made lmkd kill Termux (file cache fell to 540 MB).

**`FOLD8_ATTN_GRP_T` default 8 -> 2:** MTP verify (T=2) uses the grouped
attention kernel (lane-exact). Attention at position 1544: 30 -> 18-20
ms/token; 1500-token essay +5% in the paired round.

**Expert cache bookkeeping:** tombstones no longer double the hash table (same-
size rehash while live load < 50%), and a newly evictable entry is inserted
into the sorted candidate list instead of forcing a full rescan (rescan at most
every half recency window; `FOLD8_EC_CAND_DROP=1` = old behaviour). Synthetic
test: same hit rate, 12x less bookkeeping time; output identical.

**Sustained decode, measured:** clocks fall to 1.23/1.27 GHz within ~67 s while
DDR (3187 MHz) and LLCC never throttle; the drop is CPU work at the skin cap
plus attention growing with position. Cache hit rate (93-98%), cold waits,
page faults and swap were ruled out. Warm hot-list preload: short pp +15-20%,
tg +3-5%, 946-token pp -6%, and it costs 1.2 s at load - it only pays inside a
long-lived process such as `--chat`.

## Fine-tune campaign: int8 verify activations, split-K attention, DFlash2 (2026-12-23)

**Shared-scale bug (fixed).** A Q8_0 job in the same `matvec_gpu_batch` call
re-quantized `x_sx`/`x_bsum` with hi/lo scales (amax/16256), overwriting the
int8 Q4_K/Q5_K job's per-32 scales by 128x. That is why `FOLD8_KQ8_MODE=int8`
gave KL ~11, and it probably affected the older "int8 fails" verdicts. int8
now has its own `x_sx8`/`x_bsum8` and `x_i8p` buffers.

**`FOLD8_KQ8_I8` (default 1 since 2026-12-23; `=0` restores int16 hi/lo): int8 two-token SMMLA for Q4_K/Q5_K.**
`q4_dot_2row_kq8_i8x2` puts token 1 where the hi/lo kernel puts the lo half,
so a T=2 verify costs one SMMLA chain instead of two. T=1 pairs the token with
itself, so decode and verify use the same math and spec output stays equal to
plain greedy. Kernel speed at T=2 vs hi/lo: 1.33x (Q4_K), 1.27x (Q5_K). The
shared-expert fold is off under it. `FOLD8_KQ8_I8_SCOPE=ffn,attn,head`
enables single-token int8 at individual sites.

| TF gate vs all-f32 (116 pos) | KL | NLL delta | argmax |
|---|---:|---:|---:|
| int16 hi/lo default | 0.0010 | +0.001 | 99.1% |
| `FOLD8_KQ8_I8=1` | 0.0131 | +0.033 | 96.6% |
| TF_PREFILL: i8 vs hi/lo batched | 0.0010 | | |

Speed, int8 vs default, cooled alternating pairs:

| run | tok/s, default | tok/s, int8 | verify ms, default | verify ms, int8 | result |
|---|---|---|---|---|---|
| 300 tokens | 10.55 / 12.75 | 11.33 / 12.07 | | | mixed |
| 1500 tokens, sustained | 8.60 / 8.69 | 9.62 / 9.29 | 178 | 160–166 | **+9.4%**, 4 of 4 pairs |

The KL stays inside the band accepted elsewhere (0.007–0.036). Making it the
default is pending a decision.

Prefill: with int8 at every T, an 862-token prompt read at 70–76 vs 80–85 tok/s
(-11%, cooled pairs), because large batches lose the hi/lo multi-token and SME
kernels. int8 now applies only to batches of T <= `FOLD8_KQ8_I8_MAXT` (default
4), which covers the verify. A larger batch sets `m->i8_block`, so its per-token
matvec fallbacks and the shared-expert fold also stay hi/lo. Checks:
- TF_PREFILL rows for 5+ tokens are byte-identical with int8 on and off.
- The int8 decode logits are unchanged.

**`FOLD8_ATTN_SPLIT` (default 64): split-K attention.** At T=2 the grouped
kernel had only T x n_head_kv = 4 tasks for 6 threads. The T=1 per-head path
re-read each kv head's K/V for every query head.
- **Method.** Keys are now cut into fixed, absolute key chunks (64 keys by default). Tasks are
  (token, kv head, chunk) and write flash-decoding partials (max, exp-sum,
  unnormalised PV), merged in chunk order. QK uses FMA. The same worker serves
  T=1 decode and T<=8 batches, so a token's result does not depend on T:
  spec and plain greedy are byte-identical (500 tokens, md5 e36da28f).
- **Fidelity.**
  - TF KL is 0.0017 at chunk 128 and 0.0009 at chunk 32 (which exercises the
    merge), vs 0.0010 for split off.
  - `FOLD8_ATTN_SPLIT=0` reproduces the old logits byte-for-byte.
  - `FOLD8_ATTN_SPLIT_CHECK=1` prints max |split - grouped| per call: about 1e-6.
- **Speed.** `FOLD8_ATTN_BENCH=1` times split vs grouped inside the same call.
  Per full-attention layer at T=2:

  | pos | split, µs | grouped, µs |
  |---:|---:|---:|
  | 371 | 231 | 273 |
  | 702 | 454 | 665 |
  | 1033 | 949 | 1440 |
  | 1371 | 1273 | 2031 |

  At pos 1371 this saves about 7.6 ms per verify cycle.
- **End to end.** 1500-token essay with `FOLD8_KQ8_I8=1` in both arms, cooled
  to 41 C before each run, alternating, 3 of 3 pairs:

  | pair | split off, tok/s | split on, tok/s | verify ms off / on |
  |---:|---:|---:|---|
  | 1 | 9.30 | 10.00 | 165.9 / 155.8 |
  | 2 | 9.84 | 10.30 | 159.0 / 151.5 |
  | 3 | 9.51 | 10.16 | 164.9 / 153.7 |

  Mean 9.55 -> 10.15 tok/s, **+6.3%**.
- **Chunk size.** Split/grouped time ratio from the same in-call bench (lower
  is better):

  | chunk | pos ~370 | pos ~700 | pos ~1030 |
  |---:|---:|---:|---:|
  | 32 | 0.81 | 0.70 | 0.65 |
  | **64** | 0.79–0.81 | 0.66 | 0.61–0.64 |
  | 128 | 0.85 | 0.70 | 0.66 |
  | 256 | 1.03 | 0.71 | 0.67 |

  The default is 64; the end-to-end pairs above ran at 128.
- **Tried, no gain in the engine.** Software prefetch of K/V: 1.6x in a cold
  standalone bench, neutral in the engine. One task for both verify tokens
  (halves K/V reads): no better. The kernel is compute- and clock-bound at the
  skin cap, not DRAM-bound.

**DFlash2 (RadixArk Qwen4-35B-A3B-Dflash2): measured, not adopted.**
`FOLD8_DF2=<pack>` runs a shadow drafter beside greedy decode and reports what
acceptance would be. It does not change the output. The drafter is
`src/qwen4_dflash2.h`, a clean-room MIT port (5 layers, block 8, Q4_0 pack),
taking target taps at layers 19/23/27/31/35. `FOLD8_DF2_SEL=selector.bin`
adds the rank-256 candidate lattice walk; `FOLD8_DF2_TAPOFF=1` taps layer
outputs, which is slightly better.

| prompt | AL at block 2 | block 3 | block 4 | block 8 | MTP acceptance |
|---|---:|---:|---:|---:|---:|
| essay | 1.49 | 1.67 | 1.72 | 1.74 | 62% (AL 1.62) |
| GSM8K | 1.76 | 2.32 | 2.70 | 3.25 | 86% (1.86) |
| code | 1.78 | 2.38 | 2.80 | 3.61 | 91% (1.91) |

Verify cost per extra row is about 45–50 ms here, because every token brings
its own experts. `FOLD8_VPROBE=1` measures it:

| T | verify, ms |
|---:|---:|
| 1 | ~100 |
| 2 | 130–150 |
| 3 | ~170 |
| 4 | ~230 |
| 6 | ~335 |
| 8 | 420–500 |

The draft side is about 20 ms even multithreaded, mostly the 286 MB head for
the draft rows. Block 3 then gives about 2.35 / (170 + 20) ms, which ties MTP's
1.88 / 154 ms on math and code and loses by about 16% on prose. Wider blocks
lose everywhere. On this phone the extra verify rows cost more than the extra
acceptance gains.

**Re-checked, still negative.**
- **MTP K2 with int8 on** (hot, interleaved, 3 prompts x 2 rounds):

  | arm | tok/s |
  |---|---:|
  | off | 8.87 |
  | 0.9/0.9 | 8.01 |
  | 0.8/0.7 | 7.73 |

- **Threads at the skin cap:**

  | threads | tok/s |
  |---:|---:|
  | 6 (default) | 8.43 |
  | 7 | 8.33 |
  | 8 | 6.69 |

- **Expert int8:** not a lever. The IQ1_S kernel is bound by unpacking
  weights; int8 activations there were only 6% faster and cost KL 0.017.

**Where a T=2 verify cycle goes now** (`FOLD8_PF_PROF`, int8 on, 300 tokens,
147 ms cycle):

| stage | ms |
|---|---:|
| routed + shared MoE | 73 |
| GDN | 30 |
| HC mix/combine | 16 |
| full attention | 13 (grows to ~24 by pos 1500 before the split) |
| head | 10 |

**int8 made the default (2026-12-23, after the campaign).** `FOLD8_KQ8_I8`
now defaults to 1. Checks on the new binary:
- TF gate vs f32 (default split 64): int8 KL 0.0128, argmax 96.6%; `FOLD8_KQ8_I8=0` KL 0.0006, argmax 100%.
- At `FOLD8_ATTN_SPLIT=128`, the default build is byte-identical to the earlier explicit `FOLD8_KQ8_I8=1` logits, and `FOLD8_KQ8_I8=0` is byte-identical to the earlier int16 split logits.
- Spec and plain greedy (Fibonacci prompt, n=400, `--temp 0`, `FOLD8_ROUTE_SWAP=-1`) both give md5 `25d593db`, the same as the earlier explicit int8 run.
- Prompt reading (batches of 5 or more tokens) is unaffected, because of `FOLD8_KQ8_I8_MAXT=4`.

### HMX works on the v81 CDSP from the unsigned PD (2026-12-23)

The blocker recorded above ("Termux clang cannot emit Hexagon v81/HMX code") is gone.
- **Toolchain:** LLVM main (commit `10b0478e2`) now carries the HMX instruction definitions (`M8_*`, PR #243572) and v81. A Hexagon-only build of just `llvm-mc` and `llvm-objdump` (`~/build/llvm-hex`, about 1 h on the phone) assembles HMX with `-mattr=+hmx`.
- **Build flow (`tools/htp/build_hmx_probe.sh`):**
  1. clang 21 runs with `-fno-integrated-as -S`, so the HMX inline asm stays verbatim.
  2. The new `llvm-mc` assembles the result.
  3. clang/lld links it with the usual skel flags.
- **Probe (`tools/htp/hmx_probe_skel.c`, `hmx_probe_host.c`):** runs the HMX PRM's FP16 example. `HAP_power_set_HMX_v2`, the VTCM+HMX `compute_res` acquire and `HAP_compute_res_hmx_lock` all return 0. The 32x32 result is correct on 1024/1024 values through both `cvt.hf=acc` + `mxmem=cvt` and `mxmem:after.hf=acc` (max rel err 8.9e-4, fp16 rounding). The earlier `HMX_SUPPORT_*` = 0 capability query was misleading.
- **Timing (superseded):** the 1000-multiply loop above (3.5–3.8 us) did not wait for completion. The real benchmark is below.
- **Deep FP16 GEMM benchmark (`gemm_bench`, method 3):**
  - Shape: the 12288x2048 GDN in-proj, as 384 tiles of 32x2048x32 in deep form. Weights already sit in VTCM.
  - Correctness: every output is 0x4000; 0 bad.

  | sweeps | us | us/sweep | TMAC/s |
  |---:|---:|---:|---:|
  | 1 | 67.8 | 67.8 | 11.9 |
  | 4 | 269.3 | 67.3 | 12.0 |
  | 16 | 1075.1 | 67.2 | 12.0 |

  Time scales with the work, so **about 12 TMAC/s FP16** is real. Decode cannot use it: a T=2 decode step must still stream 14 MB of Q4_K weights, and that takes at least 0.37–0.45 ms at the 30–38 GB/s DSP stream ceiling, the same limit the HVX row split hit. HMX only pays where there is reuse across tokens, which means prefill.

### HMX gated DeltaNet (chunked WY) runs correctly on the v81 CDSP (2026-12-23)

`tools/htp/hmx_gdn_skel.c`, `hmx_gdn_host.c` and `build_hmx_gdn.sh` wrap the MIT-licensed hexagon-qwen4 DSP library (`~/refs/hexagon-qwen4/src/qwen4_skel.c` with `-DQ4_EXPERIMENTAL_HMX`). They add a synchronous FastRPC method that runs one `Q4_OP_HMX_DELTANET` job: 32 v-heads, 16 k-heads, d=128, B ≤ 128 tokens in chunks of C=64, FP16 state.

Two fixes were needed before it ran on v81:
1. **HVX lock on the calling thread.** HVX slice 0 runs on the caller. In the reference the caller is its dspqueue thread, which holds the lock; our FastRPC thread did not. The wrapper now takes `qurt_hvx_lock`.
2. **Force-include `ref_tests/v81_hvx_compat.h`.** The v79 IEEE `.sf` add/sub/mpy/abs return 0 on v81 (already recorded on 2026-12-19). Without the header every step after the HMX matmuls produced zeros.

The skel also has two self-tests: method 6 runs a single tile MAC, method 7 checks the HVX float ops.

**Validation.** The test chains 4–8 calls with the state fed back each time, on random L2-normed q/k, N(0,1) v/z and softplus log-decays, against an fp32 CPU recurrence identical to `gdn_head`:

| check | result |
|---|---|
| Y vs fp32, B=128 | relRMS 2.13e-3 (max abs 1.1e-2) |
| final state vs fp32 | relRMS 4.0e-4 |
| drift over 8 chained calls (1024 tokens) | none |
| B = 32, 64, 100, 128 | same error |
| decay scale 0.1x–4x | same error |

**Speed.** One layer, all 32 heads. CPU recurrence for comparison: the 929-token prefill profile, 0.92 s over 30 layers, about 33 us per token-layer.

| B | DSP us/call | DSP us/token | wall us/token (FastRPC) |
|---:|---:|---:|---:|
| 32 | 698 | 21.8 | 41.0 |
| 64 | 1095 | 17.1 | 30.9 |
| 128 | 1711 | 13.4 | 19.6 |

At B=128 the stage split is s1 255, s2 12, s3 711, s4 25, s5 229, s6 17, s7 413 us. The three HMX steps take only 54 us; the HVX triangular solve and the gating and normalisation take the rest.

**Expected prefill payoff, not yet integrated:**
- Recurrence alone: 0.92 s becomes about 0.55–0.6 s wall at 929 tokens, roughly 3% of the 10.3 s prefill. That assumes host-side f32→fp16 head-major packing stays cheap.
- With the reference's `Q4_DN_F_DSP_CONV` fused conv1d+SiLU+L2norm, the 0.81 s conv/norm stage could move to the DSP as well.
- Decode gets nothing from this.

### `FOLD8_NPU_GDN` (default on): GDN prefill on the CDSP (DSP conv + HMX recurrence) (2026-12-23)

Default since 2026-12-23. Set `FOLD8_NPU_GDN=0` to keep GDN on the CPU. If `libhmxgdn_skel.so` or the HMX FP16 mode is missing, the engine prints one line and falls back to the CPU.

**What moves to the DSP.** `gdn_layer_batch` sends each recurrent layer's conv1d+SiLU+L2norm and the chunked-WY recurrence to the CDSP whenever:
- T ≥ `FOLD8_NPU_GDN_MINT` (default 16), and
- there is no speculative checkpoint.

The DSP processes up to 128 tokens per job. The in-proj and out-proj matmuls stay on the CPU.

**Code.**
- `src/npu_gdn.c`: host side.
- `tools/htp/hmx_gdn_skel.c`: DSP side. Method 9 is the mailbox worker; method 8 is the per-call path. Build it with `tools/htp/build_hmx_gdn.sh`.

**Mailbox worker (default).** One FastRPC invoke starts a worker on the DSP. It serves jobs from a shared u32[64] mailbox and returns every ~2 s while idle, so no single invoke reaches the DSP's ~10 s limit. A host thread re-invokes it straight away, and the done seq carries over between invokes.

Cache maintenance is explicit:
- The host cleans (`dc civac`) what it writes: the staged qkv/z rows, the meta block, and the state on load. It invalidates the Y rows before draining them.
- The DSP invalidates the meta block, reads qkv/z through cache-bypassing DMA, and cleans S, conv_s and Y.

Staging, Y and the 30 layer blocks share one 40.6 MB rpcmem arena.

`FOLD8_NPU_GDN_MB=0` selects the old path: one synchronous FastRPC call per job (method 8).

**Data flow per job.**
1. The engine's pool converts qkvz to fp16, permuted into the reference head order: DSP head p is engine head `(p&1)*16 + p/2`.
2. The DSP keeps each layer's state as fp16 S plus the fp32 conv window, in that layer's block of the arena. Its Q/K/V/Z scratch lives in DSP-private memory.
3. Y comes back as fp16.

**Sync.** `L->ngl_live` marks the DSP copy as authoritative. `gdn_sync()` converts it back to the engine's fp32 state before any CPU use: decode `gdn_layer`, the CPU batch path, `q4_spec_copy`, and the state checksum. `qwen4_reset` drops the DSP copy.

The `L->ngl_zero` flag marks a state that is known to be all zero (fresh or reset). For such a state, the first load clears the block instead of converting 1 MB of fp32 per layer. Any CPU use of the state clears the flag.

**Accuracy** (TF gate, `FOLD8_TF_PREFILL=1`: 117 fresh batched prefills, scored against f32):

| arm | KL mean | KL max | NLL Δ | argmax |
|---|---:|---:|---:|---:|
| CPU prefill | 0.00172 | 0.071 | +0.0051 | 100% |
| DSP GDN, per-call | 0.00323 | 0.039 | +0.0001 | 100% |
| DSP GDN, mailbox (default) | 0.00320 | 0.035 | +0.0021 | 100% |

The default decode gate is unchanged: 0.01281 / 0.120 / +0.0103 / 96.6%, byte-identical to before. With the zero-state shortcut, the mailbox run is byte-identical to the run without it.

Greedy generation after a DSP prefill stays coherent. It departs from the CPU text after a few words, as expected from the fp16 state.

**Speed, 929-token prompt (`long8.txt`).** Arms were alternated, with 50 s cooldowns:

| round | mailbox tok/s | per-call FastRPC tok/s | CPU tok/s |
|---|---:|---:|---:|
| 1 | 121.4 | 112.2 | 90.2 |
| 2 | 118.3 | 99.0 | 98.8 |

- **Mailbox vs CPU:** +20–35% on prefill.
- **Mailbox vs per-call:** +8–19%.
- **GDN stage:** 1.8 s with the mailbox, 2.1–2.2 s per-call, 2.8–2.9 s on the CPU.

**Per job (240 jobs):**

| path | wall | DSP time |
|---|---:|---:|
| mailbox | 2.09 ms | 1.97 ms |
| per-call FastRPC | 3.1–3.2 ms | 2.0–2.1 ms |

The mailbox cuts the overhead from ~1.1 ms to ~0.12 ms per job.

**Setup:** 79 ms on first use (session open plus 30 conv-weight blocks).

**140-token prompt:** 56.4 / 56.0 tok/s with the DSP vs 48.6 / 55.9 on the CPU, so neutral to slightly positive.

**Decode:** neutral. Over 200 tokens it measured 12.40 / 11.90 tok/s with the DSP vs 11.98 / 11.56 on the CPU. The idle worker sleep-polls at 50 µs after 5 ms, so it does not cost decode anything.

**Status:** opt-in (default 0).

### ACE-style adaptive expert skipping, `FOLD8_MOE_SKIP=<tau>` (opt-in, 2026-12-23)

This follows ACE (arXiv 2609.05228), a training-free skipping method that was tested on Qwen3.6-35B-A3B, the same shape as this model. It changes output, so it stays opt-in.

**The rule** (`moe_route_x` in `src/qwen4.c`):
- A routed slot is skipped when `c = max(pGSP, pRCR) < tau`.
- `pX_k = p_k A_X(e_k) / Σ_j p_j A_X(e_j)`, taken over the slots still routed.
- The top-1 slot is always kept, and at least `FOLD8_MOE_SKIP_MIN` slots (default 2) remain.
- Slots are skipped lowest `c` first.
- Kept weights keep the full top-8 denominator. This is Eq. 4 weighting (`FOLD8_MOE_SKIP_EQ4=1`, the default); the paper renormalizes instead.

Without a table, the rule uses router share only (the paper's "Score" baseline).

**What a skip saves.** A skipped slot duplicates the top-1 pick with weight 0. The batched gather, the batched combine, and the T=1 path all drop weight-0 slots, so a skipped slot is neither computed nor read.

With the skip off, the TF gate output is byte-identical to the default for both decode and `FOLD8_TF_PREFILL=1`.

**Table.** Build it once with:

```
FOLD8_ACE_BUILD=<file> ./fold8 -m ... --raw --prompt x -n 1
```

The build takes 37 s for 41 layers × 256 experts. Load the table with `FOLD8_ACE_TABLE=<file>`.

The two scores, as built here:
- **GSP:** `sqrt(‖ΓU‖‖DΓG‖ · ‖ΓG‖‖DΓU‖)`, estimated with 32 Gaussian probes shared across each layer. Γ is the mean of `|hc_ffn_norm|` over the HC streams.
- **RCR:** `‖f_e(q_e)‖ / ‖q_e‖`, where `q_e` is the centered router row, RMS-scaled to `0.5·rms(Γ)`.
- **Normalization and stability:** both scores are divided by their layer mean. Between 32 and 64 probes the tables correlate at 0.998 (GSP) and 1.000 (RCR). GSP and RCR correlate with each other at −0.15.

**TF gate** (decode, 117 positions, vs f32; the current default scores KL 0.0128 / argmax 96.6%):

| arm | slots skipped | KL mean | KL max | NLL Δ | argmax |
|---|---:|---:|---:|---:|---:|
| ACE 0.08, renorm | 5.9% | 0.029 | 0.243 | +0.022 | 96.6% |
| **ACE 0.08, Eq. 4** | 6.1% | **0.021** | 0.115 | +0.007 | 96.6% |
| router share 0.08 | 9.3% | 0.054 | 0.719 | +0.044 | 89.7% |
| ACE 0.10, renorm | 20.8% | 0.098 | 1.294 | +0.136 | 86.2% |
| **ACE 0.10, Eq. 4** | 21.3% | **0.043** | 0.386 | +0.042 | 91.4% |
| router share 0.10 | 31.5% | 0.168 | 1.763 | +0.160 | 81.9% |
| ACE 0.12, renorm | 40.1% | 0.274 | 1.976 | +0.344 | 75.9% |

- **ACE vs router share:** per skipped slot, ACE costs 15–40% less KL than router share alone, so the paper's ranking holds.
- **Sensitivity:** this 1-bit model is far more sensitive than the BF16 model in the paper. There, 20% skipped was free; here it costs KL 0.043. For comparison, the default cache swap costs KL 0.036.

**Speed.** Burst runs, 200 tokens, cache pinned to 2304 MiB, 45 s cooldowns:
- `FOLD8_MOE_SKIP=0.10` vs off: 12.64 / 11.84 / 12.35 vs 12.54 / 11.46 / 11.00 tok/s. That is about +5%, winning 3 of 3 neighbouring pairs.
- Profile: distinct experts per verify layer drop from 12.2 to 9.9, and MoE time from 4.76 s to 4.02 s.
- The 0.08 arm always ran third in each round. It came out slower (11.07 / 9.65 / 11.04), which looks like a position or thermal effect, so its speed is not resolved.

**Verdict:** this is a quality-for-speed trade (about +5% for KL 0.043 and 91% argmax), so it is left opt-in.

## Long context, server, draft context (2026-12-24/25)

### Added by the Gemini CLI session (2026-12-24/25)

- **KV cache types** (`src/kv_quant.h`, `--kv-type f32|f16|q8_0|q5_0|q4_0`): 44 KB/token at f32, about 11.7 KB at q8_0.
- **Context cap** raised from 2048 to 131072.
- **HTTP server** (`src/server.c`, `--serve`, default `127.0.0.1:8080`): OpenAI, Anthropic and Ollama endpoints, tool calls, streaming.
- `FOLD8_HC_FUSED` (default on): one pool dispatch per HC mix at T=2, reported as 3.3% less time per batch, bit-identical.
- `FOLD8_EXP_I8` (opt-in): int8 expert kernels, reported slower overall because single-token experts lose.
- `FOLD8_SH_FUSED`, `FOLD8_IQ_4ROW`, `FOLD8_PLE_PAR` (default on, bit-identical). `PLE_PAR` cut cold PLE time on 862 tokens from 1.20 to 0.43 s. The session's own last sustained ABBA showed no decode gain from the set.

**Measured separately on 2026-12-26** (that session's final binary, code prompt, 64 tok, cool phone, 2560 MB cache, all outputs identical):

| arm | tok/s | mean |
|---|---|---:|
| all four on (default) | 23.35 / 20.06 / 22.28 / 24.15 / 24.48 / 23.12 | 22.9 |
| all four off | 24.28 / 24.03 / 24.28 / 23.30 / 22.87 / 22.83 | 23.6 |
| only `HC_FUSED` off | 21.25 / 20.78 | 21.0 |
| only `SH_FUSED` off | 21.73 / 24.44 | 23.1 |
| only `IQ_4ROW` off | 24.38 / 17.95 | 21.2 |

- No decode gain is measurable. The same setting swings between 18 and 24.4 tok/s, so the two-run arms say nothing.
- Reading 1008 tokens: `PLE_PAR` on 129.5 / 115.3 tok/s, off 100.4 / 115.5. It leans in favour, but two runs each do not settle it. Cold-file reads were not retested.

### Short answers reach 20+ tok/s on a cool phone (2026-12-25/26)

64 tokens, default routing, 2560 MB cache, skin at most 40.5 C at the start:

| prompt | Gemini session's final binary | with the changes below |
|---|---|---|
| sky | 22.07 / 22.27 | 22.59 / 22.58 |
| code | 24.21 / 23.38 | 21.08 / 21.45 / 24.45 / 24.55 |

No difference between versions is measurable. After a 1008-token prompt (150 tok, exact routing, 2048 MB cache) one pair gave 12.57 before and 12.14 with the changes below.

### Draft-layer context: `FOLD8_MTP_FILL` (default on, 2026-12-25)

The MTP draft layer is a full-attention layer with its own KV, but only the draft step wrote to it. The whole prompt and every accepted guess were all-zero rows. The reference (llama.cpp `draft-mtp`) feeds the pair (residual of p-1, token p) for every position.

K and V depend only on the layer input, so a row costs `eh_proj`, one HC mix and the k/v projections. Prompt rows are filled in the prefill batch. Rows of accepted guesses are filled at the next draft.

| prompt (200 tok greedy) | acceptance before | after | verify batches |
|---|---:|---:|---:|
| 1008-token text, summarize | 56.7% | **82.6%** | 127 -> 109 |
| code, 54 tok | 88.7% | 89.5% | 106 -> 105 |
| prose, 44 tok | 68.1% | 68.1% | 119 |
| sky, 33 tok | 80.2% | 80.2% | 111 |

- Output md5 is identical in all four. Only the guess depends on this.
- `FOLD8_MTP_FILL_CHECK=1`: a filled row matches the row the draft writes itself, cosine 1.000000.
- Cost: 156 ms for 1007 prompt rows, 0.4-0.5 ms per accepted guess.

### Speculation while sampling (default on, 2026-12-25)

MTP used to switch off for `temp > 0` or a repetition penalty, so most API clients never got it. Tokens are now drawn from the verify rows, one random draw per token, and the guess is kept only when the draw equals it. The output is the plain loop's: same seed, same bytes (checked at temp 0.7, and at temp 1.0 with rep-pen 1.1). The sampler was rewritten (`qwen4_dist`) after that check, and the check has not been repeated.

- Acceptance: about 80% on code and Q&A at temp 0.7, about 55% on stories. From the measured T=2/T=1 cost, that models as +14-35% for code and Q&A and roughly break-even for stories.
- Tried, not kept: rejection sampling and shared Gumbel noise raise acceptance by only 1-5 points. Skipping the verify when the draft is unsure models as 1-3%.
- Fixed: the repetition penalty was applied once per occurrence of a token (pen^count), now once per distinct token.

### QSA sparse attention past 2051 tokens: `src/qwen4_qsa.h` (2026-12-25)

The full-attention layers are trained to see at most the best 512 blocks of 4 keys plus the open tail. The 128K cap ran dense attention over everything instead. The indexer is now implemented as in llama.cpp `qwen4exp.cpp`, for the trunk and the draft layer. It is on when `-c` is above 2048; `FOLD8_QSA_SPARSE=0` keeps dense.

- **Block choice vs llama.cpp** (3750 tokens of this README, last position, `Q4_REF_SCORES` + `FOLD8_QSA_DUMP`): 481-506 of 512 blocks agree in each of the 10 layers (chance: 279). Score correlation is 0.976-0.999, falling with depth as quantization noise adds up.
- **Logits vs llama.cpp** (5200 tokens, last 96 positions): sparse KL 0.00141, argmax 94.8%; dense KL 0.00164, argmax 91.7%. The gap between the two is small on this text, so it does not prove a quality gain by itself.
- **Exactness**: up to position 2050 every block is kept and the dense paths run unchanged (sky md5 identical at `-c 8192`). Beyond that a token's result does not depend on the batch, so speculative equals plain (md5 checked at 3786 tokens).
- Speed: one cooled pair after a 3786-token prompt, 80 tok: 9.52 tok/s sparse, 8.13 dense.
- Index memory: 1.4 KB/token plus 11 MB.
- `qwen4_reset` now clears only the KV rows in use. Clearing all of it committed every page, 0.8 GB (q4_0) to 5.8 GB (f32) at `-c 131072`, on each new conversation.

### Server: checkpoint at the end of each prompt (2026-12-25)

The recurrent state cannot be cut back, so a reply that came back trimmed or without its thinking forced a full prefill. The state after the last prompt is now kept (~70 MB copy).

| 1.8K-token context, warm phone, single runs | full prefill | from checkpoint |
|---|---:|---:|
| regenerate the reply | 28 s prefill | 0.01 s |
| next turn after an edited reply | 48 s | 2.4 s |

`FOLD8_CKPT_TEST=<n>`: logits and draft after a resume are bit-identical to going on without one (n = 1001, 1003, 2302), also after unrelated tokens ran in between. A different conversation still evicts the cache.

Rechecked on 2026-12-28 with the complete two-shard model: `FOLD8_STATE_TEST=32` and `FOLD8_CKPT_TEST=32` pass with `f32` and `q8_0`, and the server restart test passes with `q8_0`. The earlier mismatch did not reproduce, so no cause is claimed.

### Packed-8 int8 multi-token kernels, Q8_0/Q5_K packing, SME prefill, and runtime optimizations (2026-12-26)

Shared runtime (`src/quant.h`, `src/pack8.h`, `src/xpack.h`, `src/rt.h`):
- **`FOLD8_P8_I8` (default 1; `0` restores int16 hi/lo)**: added `int8` packed-8 kernels (`p8_run_i8`, `xp_run_q48_i8`, `xp_run_d_i8`) evaluating **1..8 tokens in a single pass over weights** (`vdotq`/`vusdotq` at `T=1`, pair-interleaved `vmmlaq`/`vusmmlaq` at `T=2..8`). `T=1` and `T=2..8` compute bit-identical `int32` dot products on the same quantized activations (`diff 0.0e+00` across all 8 formats in `tools/test_pack8`).
- **8-row packing for `Q8_0` and `Q5_K`**: added `Q8_0` (`272 B/32 cols`, 1.00x size) in `xpack.h` and `Q5_K` (`1440 B/256 cols`, 1.02x size) in `pack8.h`. Converted `BF16`/`F32` -> `Q8_0` dense matrices in `rt_matf` also pack directly into 8-row layout.
- **`FOLD8_RT_SME` (auto: `24` for `Q4_0`/`Q8_0`, `64` for K-quants; `0` disables)**: wired `src/sme.c` `f16` outer-product GEMM into `rt.h` using direct NEON unpack (`xp_q4_0_to_sme16`, `xp_q8_0_to_sme16`) for `Q4_0`/`Q8_0` and `p8_dequant8` + `sme_pack_w` for K-quants, with 32-row chunk alignment and parallel `sa_worker`.

`tools/test_pack8` per-core GMAC/s (int8 / int16 hi/lo; `T1==T2..8 diff 0.0e+00` for all):

| Format | size | err i16 / i8 | SME f16 err | T1 | T2 | T4 | T8 |
|---|---:|---|---:|---:|---:|---:|---:|
| Q4_K | 1.03x | 8.7e-5 / 1.3e-2 | 2.9e-4 | 54.2 / 57.3 | 105.5 / 73.1 | 127.4 / 83.2 | 136.4 |
| Q5_K | 1.02x | 8.3e-5 / 1.3e-2 | 3.0e-4 | 29.2 / 30.1 | 56.7 / 44.7 | 86.2 / 61.9 | 109.3 |
| Q6_K | 1.00x | 9.7e-5 / 1.3e-2 | 2.9e-4 | 26.3 / 26.6 | 47.9 / 38.5 | 70.9 / 49.8 | 89.0 |
| IQ4_XS | 1.01x | 9.5e-5 / 1.3e-2 | 2.7e-4 | 39.1 / 40.9 | 81.2 / 58.6 | 116.4 / 74.7 | 146.5 |
| Q4_0 | 1.00x | 1.0e-4 / 7.1e-3 | 2.7e-4 | 56.6 / 55.1 | 104.1 / 66.1 | 122.2 / 71.9 | 135.1 |
| Q8_0 | 1.00x | 9.6e-5 / 6.4e-3 | 2.9e-4 | 69.9 / 66.9 | 131.9 / 82.9 | 156.5 / 80.7 | 145.4 |
| Q2_0 | 1.00x | 1.0e-4 / 6.3e-3 | — | 48.7 / 56.8 | 87.1 / 75.0 | 106.8 / 85.5 | 108.3 |
| IQ4_NL | 1.00x | 1.0e-4 / 6.6e-3 | — | 43.3 / 42.7 | 81.1 / 57.3 | 109.0 / 67.8 | 114.6 |

Per-model changes:
- **Gemma 4 (`src/gemma.c`)**: cached RoPE `cos`/`sin` tables once per `gemma_eval`, lowered `vec()` threading thresholds (`T>=2` for `V_GELU`/`V_QKV`/`V_PLE`, `T>=4` others), parallelized final `m->cap` `vtanh_` softcap, stack buffer in `attn_whole` when `4*smax <= 4096`, and added `GEMMA_IO_THREADS` (default `2`; `2` beat `4` on 12B: `4.04` vs `3.77 tok/s`). Draft sweep confirmed default `nd=4, pmin=0.80` tied or beat `nd=5..7`.
- **Dory 2.0 (`src/cols.h`, `src/dory.c`, `src/main.c`)**: lowered `COLS_CR` from `256` to `64` (48 chunks, single strip per chunk, L1D-resident), cached group scales across consecutive active columns, added 4-token merge-walk `cols_strip_mt` for `T>=2`, parallelized `cols_inputs` for `T>=4`, and added `DORY_PMIN`. Sweep confirmed `DORY_DRAFT=0` stays fastest on both code and prose (1-loop self-drafting spends 40-57% of wall time).
- **Inkling 2 Mini & DSpark (`src/ink2.c`, `src/ink2_draft.h`)**: kept the target on packed-8 `int16 hi/lo` (`m->pk_i8_off = 1`) after observing MoE top-8 router tie-flips under target `int8`, while packing all 31 `Q8_0` matrices in `dspark-Inkling-2-Mini-Q8_0.gguf` with per-32 `int8` (`markov_w1` stays unpacked as a raw row table, `markov_w2` uses `a.hl` since `200058 % 8 != 0`). Set `m->pk = 2` on Inkling 2 with on-demand `hl`/`p8` quantization in `moe()` (`b8` only for `IQ1_M`), vectorized `m->cap` softcap, and NEON argmax/softmax in `ink2_draft_propose`.

Logit fidelity gates (`tools/logit_cmp.py`, speculative output `SPEC==PLAIN: IDENTICAL` on all three):
- **Gemma 4 E4B** (34 rows vs `P8_I8=0 SME=0`): `T=32` mean KL `0.00002`, `34/34` top pick, cosine `0.999980`; `T=1` mean KL `0.00220`, `34/34` top pick, cosine `0.999561`.
- **Dory 2.0 4B** (43 rows vs `P8_I8=0 SME=0`): `T=32` mean KL `0.00337`, `43/43` top pick, cosine `0.999501`; `T=1` (`DORY_ROLL=1`) mean KL `0.00920`, `41/43` top pick, cosine `0.998669`.
- **Inkling 2 Mini** (42 rows vs `PACK8=0`): `T=32` and `T=1` both mean KL `0.00046`, median `0.00000`, max `0.0096`, `42/42` top pick, cosine `0.999984`.

Alternating solo A/B benchmarks (warm, ~55 C; Qwen4-35B-A3B smoke test passed at `11.47 tok/s` warm, 0 errors):

| Model / test | Baseline | New default | Gain |
|---|---:|---:|---:|
| Gemma 4 E4B `PP128` | `47.58` tok/s | **`108.84`** tok/s | **2.29x (+128.8%)** |
| Gemma 4 E4B code spec `-n 64` | `19.18` tok/s | **`29.13`** tok/s | **+51.9%** |
| Gemma 4 E4B prose spec `-n 64` | `14.61` tok/s | **`18.98`** tok/s | **+29.9%** |
| Gemma 4 E4B plain `-n 64` | `15.61` tok/s | **`16.44`** tok/s | **+5.3%** |
| Dory 2.0 4B `PP128` | `18.23` tok/s | **`25.17`** tok/s | **+38.1%** |
| Dory 2.0 4B code / prose prefill | `17.82 / 17.68` tok/s | **`23.15 / 22.88`** tok/s | **+29.9% / +29.4%** |
| Dory 2.0 4B code / prose decode `-n 64` | `10.52 / 10.56` tok/s | `10.71 / 10.41` tok/s | ~parity |
| Inkling 2 Mini `PP64` (vs `PACK8=0`) | `9.21` tok/s | **`11.83`** tok/s | **+28.4%** |
| Inkling 2 Mini code / prose decode `-n 48` | `4.56 / 4.30` tok/s | **`5.98 / 6.43`** tok/s | **+31.1% / +49.5%** |
| DSpark `block`+`head` (code / prose) | `27.43 / 32.34` ms/tok | **`15.96 / 16.50`** ms/tok | **1.72x / 1.96x** |
