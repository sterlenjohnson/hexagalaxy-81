# Optimization log: 2026-12-17 to 2026-12-19

### Batched NPU redesign (2026-12-17)

The per-row FastRPC path (one invoke per output row, ~0.34-0.45 ms each) was
replaced by batched skeleton methods, measured with a dedicated cost probe
(method 9 echo): fixed dispatch ~0.10 ms, copy slope ~0.3 us/KB (~3 MB/ms).

- **Method 7** — batched IQ1_S matvec: one invoke computes all `n_out` rows,
  HVX-128B-vectorized dequant+dot (clang 21 scalarizes 32/64-byte vectors;
  ~6x vs DSP scalar), scalar fallback retained.
- **Method 8** — fused expert gate/up/silu/down in one invoke.
- Bench (us/row, device thermally noisy): 2048x512: old 340-450 -> batched
  **2.1-2.8** (CPU 0.9-1.4); 512x2048: old 417-569 -> **7.6-9.1** (CPU
  3.9-5.5); fused expert 512^2: 4.2 ms vs CPU 2.1 ms.

Batching is ~150x faster than the old per-row path and hits the <10 us/row
target, but it still **does not beat the CPU** (~1.6-2x slower: DSP ~4 ns/elem
vs CPU ~2 ns/elem — clock/instruction-bound), so both new methods are
**opt-in**: `src/npu.c` keeps the per-row path as the default,
`FOLD8_NPU_BATCHED=1` makes `matvec_expert` try batched method 7 first for
IQ1_S (all-or-nothing per matvec; on failure it falls through to the
GPU-expert/CPU paths, since the per-row path would not do better), and
`FOLD8_NPU_FUSED=1` computes IQ1_S experts in `moe_ffn` through method 8 —
the whole gate/up/silu/down triple in ONE invoke via the new
`npu_expert_fused_iq1_s()` host API (one dispatch replaces three plus the
host-side silu loop). Both share the `FOLD8_NPU_MAX_CALLS` budget (now
counted across methods 4/7/8) and print their own stats lines at exit.
Repro: `sh tools/htp/run_fastrpc_test.sh` (add `--nobench` to skip).

Engine-integration findings on the real model (2026-12-17): the experts mix
types — gate/up are IQ1_S ×24 / IQ1_M ×8 / IQ2_XXS ×8 / Q4_K ×1 blocks,
while every down projection is IQ2_XXS (×32), IQ2_XS (×8) or Q4_K, **never
IQ1_S**. So method 8's all-IQ1_S requirement matches no expert on this model
(fused mode is a no-op here unless the skeleton gains an IQ2 down kernel —
which the DSP-vs-CPU measurements above say would not win anyway), and
method 7 only ever sees the IQ1_S gate/up rows of the 24 mixed layers.

The first live `FOLD8_NPU_FUSED=1` probe exposed a fallback trap: fused
misses fell through to per-row method 4 at 0.33 ms/row — a ~66 s/forward
storm (5-token prefill took 348 s; method 4 was 96.5% of the wall time,
1,179,648 invokes). Everything else — attention, GDN, PLE lookups, head,
CPU IQ2 experts — stayed at the ~2.3 s/forward warm baseline, confirming
the slowdown was pure dispatch cost, not weight residency. Fixed: in fused
mode the per-row path is suppressed for IQ1_S, so an expert method 8 cannot
serve goes straight to the CPU. A `FOLD8_NPU_BATCHED=1` run offloaded all
1.97M IQ1_S gate/up rows through method 7 at 8.0 µs/row with identical
output — 40x better than per-row, still slower than CPU, as bench-predicted.

**Correction + fix (2026-12-19): the Dec-18 15:30 skel rebuild
(`-DFOLD8_USE_HVX`) had silently broken methods 7/8 on v81.** The hv32f
kernels lower to IEEE-output HVX ops (`vadd/vsub/vmpy(sf,sf)`, `vabs`),
which **execute as zero on this CDSP** (docs/ref-hexagon-qwen4.md Phases
5/6). Measured end-to-end: method-7 offload dropped prefill-logit cos to
**0.943** vs CPU (deterministic, top-10 3/10) and flipped the first
generated token's argmax on the capital prompt; the "identical output"
verification above predates the rebuild. Methods 4/5 were unaffected
(direct scalar `dot_iq1_s`/`dot_iq1_m`; scalar FP works on v81). **Fix:
force-include `tools/htp/ref_tests/v81_hvx_compat.h` in
`run_fastrpc_test.sh`** - it remaps the removed ops onto v81 qf32 with
in-register conversion (the reference engine's Phase-6 fix). Post-fix
verification: skel suite `iq1s_batch 96x512 struct/rand mismatches=0/96,
max_abs_err 9.5e-06/1.7e-05`; capital-prompt npu-b text back to
CPU-identical ("Paris."); relativity dump 0.943 -> 0.9899, where the
residual is the batched-vs-sequential prefill divergence (2x2 isolation:
m4 0.99047 vs m7 0.98988 vs CPU-batched; T1 weight provenance bit-neutral).
The broken build is kept as `out/fastrpc_lib/libfold8_skel.hvx_v81broken.so`
for the record. Method-7's per-row error stays ~1e-5-exact (suite), so the
small m7-vs-m4 cos delta is FP-order accumulation through the recurrent
state - the same class as the GPU-head offload, not quantization.

### Fused Q4_K/Q5_K dequant+dot (2026-12-18)

`q4_dot_row` used to unpack each 256-weight Q4_K/Q5_K superblock into a float
buffer and then dot it. `dot_q4_k_fused` / `dot_q5_k_fused` in `src/quant.c` now
unpack 16 weights at a time in NEON registers and feed them straight into the
canonical 16-lane accumulators. The results are bit-identical: the weight
formula keeps the same single fused multiply-add that clang emits for
`d1*q - m1`, and the lane order is unchanged. `tools/test_dot_canon` passes for
all types. `FOLD8_DOT_SERIAL=1` still selects the old path.

| | single-thread Q4_K 2048x2048 matvec | decode, `-t 6 -c 512 -n 32 --temp 0` |
|---|---:|---:|
| before | 4.6 ms | 1.92 / 1.67 tok/s |
| fused | 0.36 ms | 2.66 / 3.01 tok/s |

Generated text was byte-identical in all four runs. Prefill was unchanged
(3.97–5.27 tok/s, within noise), because the batched path still dequantizes
first. Previous binary: `fold8.pre_fused`.

### Prefill path: tiled dots + NEON dequant (2026-12-18)

- `mm_worker` (batched prefill) now dots each dequantized weight row against
  4 tokens per pass, via `q4_dot_f32_canon_x4`, so each weight load feeds four
  dots. The n%16 tail of the canonical order goes through one non-inlined
  `canon_tail`, because clang had compiled the 3-element tail differently at
  two call sites.
- NEON dequant for Q4_K, Q5_K, Q8_0 and IQ1_M. The scalar versions stay as
  `_ref`, are selected by `deq_scalar_mode()` and are checked in
  `tools/test_deq_exact` (all bit-identical).
- `tools/test_prefill_fused` checks the x4 dot against the single-token dot,
  and a full T=34 Q4_K projection: 7.5 ms down to 5.9 ms on one thread, with
  bit-identical output.
- `FOLD8_PF_PROF=1` prints the batched-matmul time per weight type at exit.

End to end, on a 128-token prompt with `-t 6`, the outputs were byte-identical
and prefill went from 6.99 / 5.50 / 5.11 to 6.20 / 5.92 / 5.67 tok/s (medians
5.50 → 5.92, about +8%). That is within thermal noise: per-type GMAC/s fell
about 15% from the first run to the last. Prefill is not dequant-bound. Batched
matmuls take about 13 of 19 s. Q4_K already runs near the f32 load limit
(33–39 GMAC/s on 6 threads). The routed-expert IQ types run at 16–20 GMAC/s
across about 20k small calls, roughly 4 tokens per expert.

### Batched routed-expert prefill (2026-12-18)

The prefill MoE loop issued three pool dispatches (gate, up, down) plus a
serial SiLU for each active expert, about 24k barriers per 128-token prompt,
most of them for 1–4 tokens of work. `moe_batch_ok` / `moe_gu_worker` /
`moe_down_worker` in `src/qwen4.c` now gather every active expert in a layer
first. Then one dispatch computes all gate+up rows together with the SiLU
product, and one computes all down rows. Work units (expert, row chunk) come
from an atomic counter, so experts with more tokens don't stall a static split.

Each (row, token) runs the same kernel as before: `q4_dot_row` for one token,
and the shared `mm_row` (dequant + 4-token canonical dot) for several. The
**prefill logits were bit-identical** (`--dump-logits`, all 248,320 floats)
between the previous binary, `FOLD8_MOE_BATCH=0` and the new default.

The path applies only when the expert cache is off (the default). A cache miss
stages into one shared buffer, and an insert can evict an entry a pending
expert still uses. It also requires that none of matvec's opt-in int8 paths
(`FOLD8_IQ1_INT8`, `FOLD8_KQ8_SDOT`) apply to the expert types. Otherwise the
per-expert loop runs.

128-token prompt, `-t 6`, 3 alternating pairs: prefill went from
5.27 / 4.94 / 4.73 to **6.59 / 5.77 / 5.70 tok/s** (medians 4.94 → 5.77,
**+17%**). The new binary won every pair, and the generated text was
identical. `FOLD8_PF_PROF` no longer lists the expert types, because they
bypass `matmul`; the remaining dense batched matmuls take about 8.3 s.

### Batched-vs-sequential prefill divergence (found 2026-12-19, RESOLVED same day)

The 2026-12-19 backend matrix (Tier-1 section) exposed it: every `--gpu`/`--npu`
arm runs the sequential prefill path (the `batch_ok` guard), and the npu-b
arm's dumped prefill logits did not match the cpu arm. A 2x2 isolation
(method 7/4 x T1 on/off, relativity prompt, `--dump-logits`, all deterministic)
showed the rpcmem weight provenance is innocent (T1=0 and T1=1600 give
bit-identical cos within each method) and the method delta is tiny. Pure-CPU
runs reproduce the whole gap:

| comparison (short prompt "The theory of relativity", cache 512, seed 1) | cos | top-10 |
|---|---:|---|
| batched vs sequential - fold8.prev/base4b/4b2off/pre_canon (Dec 18 07:15-14:50) | 0.99349 | 4/10 |
| batched vs sequential - pre_fused/pre_prefill/mmblk/fold8/pre_t1 (16:20-) | 0.99399 | 7/10 |
| batched vs sequential - long relativity prompt (current binary) | 0.98964 | 5/10 |
| full-batched vs `FOLD8_MOE_BATCH=0` (batched linear + sequential experts) | **1.00000000** | 10/10 |
| new-batched (T1=1600) vs old-batched (pre_t1) | **1.00000000** | 10/10 |

Reading:

- The **MoE expert prefill paths are innocent** (`MOE_BATCH=0` == full-batched
  exactly); the divergence is between the batched linear/attention/GDN/PLE/HC
  path and its sequential counterpart.
- It **predates every available snapshot** (oldest: Dec 18 07:15); there is
  no git history to bisect further. The 12-17 "T=8 cosine 1.0000000000" and
  the 12-18 "bit-identical" sub-path claims do not cover full-vs-full on the
  current code - the 12-18 expert-rewrite equality was re-verified today and
  still holds.
- The Tier-1 work is numerically neutral (old vs new batched: exact).
- Impact: `--gpu`/`--npu` runs are no longer numerically equivalent to the
  batched default. The matrix's byte-identical text across all five arms
  held because those prompts' argmaxes are robust; logit-level equality does
  not.
- Queued: (1) llama.cpp-reference tie-break (q4_ref `--eval` sequence
  protocol) to decide which path is correct; (2) per-op bisect of the
  batched path (mm_worker / attention / GDN / PLE / HC), gated on the TF
  harness (`tools/tf_metrics.py`). Until then, treat the two prefill paths
  as different numerics, not as equivalents.

**Resolution (2026-12-19): not a bug - the sequential path's default fast
paths.** `FOLD8_RES_DUMP=<file>` (new, debug) writes the residual stream
after every sub-layer (layer input, HC-mixer output, attention/GDN block
output, attention combine, FFN combine) for every position in both paths.
On the chat-template relativity prompt (28 tokens, cache 512):

- default batched vs default sequential: logits cos 0.99399; the dumps
  first differ at layer 0's HC mixer (`hc_mix` -> `matvec` -> Q8_0 int8
  SDOT, rel 1e-3) while the layer input is identical;
- sequential with `FOLD8_Q8_SDOT=0 FOLD8_BF16_DOT=0` vs batched:
  **bit-identical at every layer and position** (rel 0.0, logits cos
  1.00000000) - the batched code is exact;
- one path at a time: Q8-SDOT off alone gives 0.99998 (it is essentially
  the whole gap), BF16 off alone 0.99399 (negligible).
- llama.cpp tie-break (`tools/q4_ref.cpp` rebuilt against
  `~/llama-qwen4/build` static libs): batched 0.98801, sequential 0.98546,
  same top-1 - neither path is "the correct one"; both sit at the same
  distance from the reference.

The int8 Q8_0 activations behind that gap are replaced by the int16 hi/lo
SMMLA kernels below, whose TF KL is 8x lower.

### Prefill cache blocking, hot/cold expert cache, throttling (2026-12-18)

- **Cache blocking in `mm_worker`** (`MM_RB` = 8 rows, `FOLD8_MM_BLOCK=0` to
  disable): 8 dequantized rows are dotted against each 4-token tile while the
  tile is in L1. Before, every weight row re-streamed the whole activation
  block, about 1 MB at T=128. Single thread, T=128: 20.9 → 15.2 ms (K=2048).
  In the engine, Q4_K batched-matmul time fell 9.2 → 7.2 s on average over
  3 pairs. Prefill logits were bit-identical.
- **Chunk size**: `FOLD8_Q4_PREFILL_B=128` gives logits bit-identical to the
  default 32 and was faster in 3/3 pairs (+1–9%; routed experts 7.3 → 6.5 s
  in the cool pair). The default is unchanged.
- **Hot/cold expert cache in the batched path**: with `FOLD8_EXPERT_CACHE_MB`
  set, hits (hot, in RAM) are pinned for the layer and computed first. Misses
  (cold) compute from the mapping, with `MADV_WILLNEED` issued for all of them
  up front, so UFS reads overlap the hot compute. They are inserted only after
  compute. Prefill logits were bit-identical. Decode, 64 tokens: 80% hit rate,
  2.85 → 3.15 tok/s in the cool pair but 1.31 → 1.18 in the throttled pair,
  so inconclusive. RSS +1.2 GB. The cache starts empty in every process, so
  it helps long sessions, not one-shot prompts.
- **`FOLD8_PF_PROF=1`** now also prints prefill time per stage: embed, ple,
  hc, linear attention, full attention, MoE, routed experts, head.
- **Throttling is the biggest source of variance.** In a single 30 s prefill,
  the CPU frequency caps fell from 3.5 / 4.07 GHz to **1.79 / 1.75 GHz**
  (cores 0–5 / 6–7), and identical runs varied 2.4x, compute stages included.
  The `105000` thermal readings are the `cpu-hw-trip` thresholds, not
  temperatures. Any A/B here needs alternating pairs, and absolute numbers
  are only comparable within one session.

### Persistent hot experts: save at exit, preload at startup (2026-12-18)

Every routed (layer, expert) use is counted at the two routing sites (decode
and batched prefill). At exit the counts are merged into
`~/.cache/fold8/hot-<model file>.txt` as `score = old/2 + session uses`, so the
list follows recent usage. When the expert cache is on
(`FOLD8_EXPERT_CACHE_MB`), startup preloads the hottest experts up to
`FOLD8_HOT_FILL`% of the budget (default 90, leaving room for the session's own
misses). It works in batches of 32: `MADV_WILLNEED` on all slices for parallel
kernel readahead, copy into the cache, then drop the mapped pages so the
weights are not held twice. `FOLD8_HOT_EXPERTS=<path>` picks another file;
`FOLD8_HOT_EXPERTS=0` disables saving and preloading. The cache holds byte
copies, so output is unchanged.

The list was trained on two other prompts, then tested on an unseen 38-token
prompt, `-t 6 -n 64 --temp 0`, `FOLD8_EXPERT_CACHE_MB=2048`, 2 alternating
pairs with identical output:

| | cold start | preloaded |
|---|---:|---:|
| preload | none | 2683 experts, 1843 MiB in 0.81–0.91 s |
| prefill | 4.66 / 4.46 tok/s | **10.41 / 11.95 tok/s** |
| decode | 1.21 / 2.32 tok/s | **1.62 / 3.26 tok/s** |
| cache hit rate | 80.2% | 85.7% |

**4 GB cache (2 pairs against 2 GB, both preloaded, identical output):** it
preloads all 5326 listed experts (3664 MiB, 2.4–3.1 s) and reaches a **98%**
hit rate (against 86%). Pair 1 was slightly faster (prefill 10.66 against 9.30,
decode 3.43 against 3.32 tok/s). In pair 2, **swap ran out** (SwapFree 0 MB,
MemAvailable down to 2.2 GB, RSS fell to 2.9 GB as the cache was swapped out),
and the run dropped to 5.97 / 1.79 tok/s. 2 GB kept at least 3.3 GB available
and 2.8 GB of swap free. On this 11 GB phone, 4 GB is past the safe limit.

The preloaded run won both pairs. Prefill gains the most because a cold
start pays for every first touch of an expert from UFS. The cache stays off
by default; turning it on costs about 2 GB of RAM.

### Tier-1: rpcmem hot experts, the NPU-visible cache (`FOLD8_EC_T1_MB`, 2026-12-19)

The reference engine's winning expert pattern (Tier-1 rpcmem + Tier-2 host
RAM + UFS tail; `docs/ref-hexagon-qwen4.md` Phases 7-9) ported into this
engine's memory strategy. Its Phase 9 also measured the device-side physics
that shape the design: rpcmem is **not** its own pool - it is pinned system
LPDDR (DMA-heap), the reference engine's "1686 MB cap" was its session's
free pool, and pushing T1+T2 past it collapses decode into swap thrash.

- **Tier-1 (T1):** `FOLD8_EC_T1_MB=<n>` (default 0 = off). At startup the
  hottest experts of the persistent hot list are preloaded into rpcmem,
  allocated through the same app-private `libcdsprpc.so` closure `--npu`
  uses (`rpcmem_alloc(25, 1, size)`, the call `tools/htp/npu_int_bench.c`
  proves on this device; 256 MiB chunks, halving on failure, final chunk
  budget-sized). No FastRPC session is opened and NPU compute is not
  enabled by T1; if rpcmem is unavailable the tier disables itself with a
  printed reason and the engine runs exactly as before. `FOLD8_T1_FILL`
  (default 100) caps the fill percent. Pinned pages are never swapped and
  never page-cache evicted, and the CDSP can map them for zero-copy
  offload later. Chunk granularity can pin up to ~1 chunk (256 MiB) above
  the charged budget.
- **Tier-2 (T2):** the existing RAM expert cache (`FOLD8_EXPERT_CACHE_MB`);
  its startup preload now **skips T1-resident keys**, so no weight is held
  twice.
- **Tier-3:** the SSD tail (async_io/O_DIRECT staging), unchanged.
- Serve order is T1 -> T2 -> SSD in every path: the sequential decode
  serve, the 4b-2 batched hits, and the batched prefill gather. T1 is
  startup-filled only (no runtime eviction/promotion): the learned hot set
  is fixed per process and session misses populate T2/SSD as before.

**The fix this required (4b-2 batch path).** The hit-first batched decode
path computed "cache hits" from the **mapping pointers**, never the cache
copies - whenever the mapped pages had been dropped (hot/T1 preload drops
them by design) a "hit" faulted from UFS and the cache saved nothing on the
batch path. Hits now resolve to their T1/T2 copies at classification time
(T2 blobs pinned across the compute window; classification itself stays
non-mutating so a fallback to the sequential loop keeps the exact
hit/miss/ghost bookkeeping, and the submit-time miss touches are unchanged).
Identity triple, greedy n=16 sky prompt: old binary == new binary T1=0 ==
new binary T1=512+T2=512, **byte-identical** - the fix is behavior-neutral
and T1 serves byte copies.

Measured (2026-12-19, hot list learned from 3 prompts, 4802 entries):

| config | T1 preload | T1 hit rate | note |
|---|---|---:|---|
| T1=128 + T2=512 | 186 experts, 0.09 s | 7.7% | smoke; T2 preload correctly skipped T1 keys |
| T1=512 + T2=512 | 742 experts | 44.4% | RSS 3375 MB vs 4230 MB at T1=0 (T1 keys' mapped pages dropped) |
| T1=1600 + T2=512 | 2314 experts, 1856 MB pinned | **77.0%** | capital prompt; 8 chunks (granularity overshoot) |

**Tier-1 A/B (2026-12-19).** cpu arm, sky prompt, `-n 24 --temp 0 -t 6`, T2=512
in both arms, frozen hot list, 2 alternating pairs:

| pair | T1=1600 decode | T1=0 decode | T1 on RSS | T1 off RSS | text |
|---|---|---|---|---|---|
| 1 | **2.23 tok/s** | 1.51 tok/s | 2701 MB | 3828 MB | identical |
| 2 | **2.09 tok/s** | 1.63 tok/s | 2726 MB | 3713 MB | identical |

Decode **+28-48%**, visible RSS -1.0 GB. The RSS drop is two effects: T1
preload drops the mapped pages of 2314 hot experts (vs 730 without T1), and
rpcmem (DMA-heap) pages are evidently not counted in process RSS - the true
physical cost is the ~1.8 GB of pinned memory, which the A/B session's
MemAvailable absorbed without swap distress.

T1-only mode (no `FOLD8_EXPERT_CACHE_MB`) is legal and validated
(2026-12-19): a 256 MiB budget preloads 370 experts in 0.06 s, serves hits
from rpcmem, and computes misses from the mapping (the preload guard no
longer requires the T2 cache's entry-size table).

**Backend matrix with the hierarchy on (2026-12-19).** `tools/ab_backend_matrix.sh`:
five arms, same frozen hot list and config (T1=1600 + T2=512 for every arm,
`-t 6 -c 512 -n 24 --temp 0`, sky prompt - long-form, no early EOS), 2
alternating rounds:

| arm | decode tok/s (r1/r2) | prefill tok/s (r1/r2) | T1 hit % | T2 hit % | RSS MB | text |
|---|---|---|---:|---:|---|---|
| cpu | 2.02 / 1.72 | **5.83 / 6.77** | 62.2 | 46.4 | 2679 / 2760 | identical |
| gpu | 1.83 / 1.93 | 2.07 / 1.83 | 74.9 | 58.4 | 2549 / 2284 | identical |
| npu (method 4) | 2.02 / 1.94 | 1.44 / 1.51 | 74.8 | 58.3 | 2121 / 2085 | identical |
| npu-b (method 7)* | 1.99 / 1.98 | 1.19 / 1.19 | 69.8 | 47.0 | 2123 / 2119 | identical |
| all3 (gpu+npu) | 1.84 / 1.84 | 1.40 / 1.39 | 74.9 | 58.4 | 3126 / 3072 | identical |

All five arms produced **byte-identical text in both rounds** (the sky
prompt's argmaxes are robust; the capital prompt is where method 7's
divergence showed - see the Batched-NPU correction below).

- **Decode converges to ~1.7-2.0 tok/s for every backend.** The hierarchy
  removed the I/O wall that used to separate them (old table: cpu
  0.18-0.57, gpu 0.33-0.45, npu 0.39 tok/s); backend choice no longer
  dominates decode, and the ranges overlap within run noise.
- **Prefill: CPU is 3-5x the accelerator arms** - `--gpu`/`--npu` force the
  sequential prefill path (the `batch_ok` guard) plus per-call dispatch
  costs; the known "--gpu disables batched prefill" finding now dominates
  the matrix.
- **all3 (gpu+npu) buys nothing over cpu here and costs +~800 MB RSS** (the
  ~974 MiB of persistent GPU buffers): correct, identical, pointless.
- The T1 hit-% gap between arms (62.2 cpu vs 69.8-74.9) is a probe-counting
  artifact (batched-prefill gather probes per active expert per chunk; the
  sequential arms probe per token), not a policy difference.
- \* the npu-b decode/prefill timings were taken with the pre-compat-fix
  skel; DSP work per row is the same (it computed zeros - see the
  Batched-NPU correction), so the timings stand, but the arm's OUTPUT
  fidelity was broken until the fix.

### int16 hi/lo via SMMLA: int16 precision at int8 cost (2026-12-19)

The hi/lo activation split (x = dy * (128*xh + xl), xh/xl int8, per-32
amax/16256 scale) had cost a second SDOT chain. With i8mm, the two planes
become the two rows of one SMMLA operand: activations are interleaved per 8
elements as `[xh 8B | xl 8B]`, two weight rows as `[w0 8B | w1 8B]`, and one
`vmmlaq_s32` returns `{xh.w0, xh.w1, xl.w0, xl.w1}`. Per-lane f32
accumulation, one reduction per row. Row lanes never mix, so a lone row
dotted against itself reproduces its paired result bit-exactly: output does
not depend on how rows are split across threads (unit-tested).

Kernels (`src/quant.c`, `src/qmat.c`), single core, resident weights:

| type | f32 path | previous int path | SMMLA hl | error vs f32 |
|---|---:|---:|---:|---:|
| Q4_K 1024x2048 | 0.52 ms | int8 0.17 / int16 0.24 ms | **0.18 ms** | 4.1e-5 (int8: 8.8e-3) |
| Q8_0 257x8192 | - | int8 0.157 ms | **0.102 ms** | 8.1e-5 (int8: 9.7e-3) |
| IQ1_S 512x2048 | 0.161 ms | int16 SDOT 0.084 ms | **0.054 ms** | 1.2e-5 |
| IQ2_XXS 2048x512 | 0.147 ms | - | **0.057 ms** | 2.5e-5 |
| IQ2_XS 2048x512 | 0.152 ms | - | **0.072 ms** | 2.4e-5 |

Tests: `tools/test_kq8_hl.c`, `tools/test_q8_hl.c`, `tools/test_iq1_hl.c`,
`tools/test_iq2_hl.c`; bench `tools/bench_kq8.c`.

**TF fidelity** (139 positions, `tools/tf_metrics.py`, base = all-f32 arm;
`FOLD8_DOT_SERIAL` turned out not to reach these paths, so there is no
separate noise-floor arm):

| arm | KL mean | KL max | NLL delta | cos mean | argmax |
|---|---:|---:|---:|---:|---:|
| old default (Q8_0 int8 + BF16) | 0.0213 | 0.392 | -0.025 | 0.99608 | 92.1% |
| old default + KQ8 int8 | 0.0678 | 1.844 | +0.056 | 0.98896 | 92.1% |
| old default + KQ8 int16 | 0.0202 | 0.331 | -0.025 | 0.99589 | 89.2% |
| Q8_0 hl only | **0.0027** | 0.064 | +0.001 | 0.99904 | 95.0% |
| **Q8_0 hl + KQ8 int16 (new default)** | **0.0074** | 0.432 | +0.035 | 0.99832 | 95.0% |

**Speed** (`--bench --bench-pp 8 --bench-tg 16 --warmup -t 6`, cache 512 MiB,
3 alternating pairs, same session): decode **2.42 / 2.08 / 2.09 ->
3.17 / 2.77 / 2.80 tok/s** (+31-34%, 3/3), prefill 9.25 / 6.83 / 9.21 ->
9.44 / 10.01 / 9.85. Per forward: Q4_K 94.5 -> 38.7 ms, Q5_K 27.2 -> 12.5 ms,
attention/PLE 98 -> 53 ms, head 25 -> 10 ms. MoE is now 80% of the forward.

New defaults: `FOLD8_Q8_SDOT=2` (hl; `1` = old int8, `0` = f32),
`FOLD8_KQ8_SDOT` on with `FOLD8_KQ8_MODE=int16` (`int8` / `int16old` for
A/B, `FOLD8_KQ8_SDOT=0` = f32). Batched `matmul` (prefill and MTP verify)
uses the same kernels per token (`FOLD8_KQ8_BATCH=0` = f32 `mm_worker`):
each row pair is dotted against every token while L1-resident, so weights
are read once and batched results equal the T=1 decode numerics. Routed
experts: `FOLD8_IQ1_INT8=3` selects the SMMLA IQ1_S/IQ2_XXS/IQ2_XS kernels
(decode matvec and the 4b-2 hit batch), opt-in pending its TF gate.

### Prefill kernels, GDN, pool fix: decode 10-11 tok/s, prefill 31 tok/s (2026-12-19)

| change | effect |
|---|---|
| Multi-token SMMLA kernels (`q4_dot_2row_kq8_hl_mt`, `q4_dot_2row_{iq1_s,iq2_xxs,iq2_xs}_hl_mt`): weight unpack and scales built once per row pair and block, reused for up to 4 tokens; bit-identical per token (`tools/test_kq8_mt.c`, `tools/test_exp_mt.c`) | kernel 1.6-2.5x at T=4; pp256 expert gate+up 3.26 -> 1.85 s, down 1.94 -> 0.94 s |
| `FOLD8_Q4_PREFILL_B` default 32 -> 256: each chunk streams most of the 7.6 GB expert set | pp256 18.7 -> **30.8 tok/s**, +113 MB RSS |
| NEON vector sigmoid for the HC gate mix (`FOLD8_VSIGMOID`, shared decode/batch helper) | hc 2.4 -> 1.4 s at pp256; about -1 ms/token decode |
| Fused NEON gated-delta recurrence (`FOLD8_GDN_NEON`): 2 sweeps over each head's state instead of 4, vector reductions | decode attn/ple 30-32 -> 27.8 ms; **TF KL 0.00469 -> 0.00299** (max 0.249 -> 0.033) |
| Batched GDN as heads x tokens (one dispatch per layer, state stays cache-resident) and channel-parallel causal conv | bit-identical; MTP greedy md5 unchanged |
| Pool shutdown lost wakeup: `pool_destroy` set `shutdown` but woke the `gen` futex without changing it, so a worker could sleep through it and hang `pthread_join` at exit (seen once). Now bumps `gen` | exit hang fixed |

Decode A/B (`FOLD8_GDN_NEON` 0 vs 1, cache 512): 9.28 / 9.74 -> **9.94 / 10.01 tok/s**.
Realistic config (2 GiB + hot list, 64-token greedy, md5 identical in all arms):
plain 8.52 / 11.26 tok/s, `--mtp-spec` 11.19 / 11.71 tok/s. The 2-token verify
costs ~150 ms against a ~89 ms forward (1.7x; the routed-expert union for two
tokens is ~1.6x the experts), so MTP now gains little. Batched prefill vs
sequential decode numerics: cos 0.99999995 (the hit-first expert path rounds
its reduction differently, at the 1e-7 level).

Day summary (same device, same model): decode 2.4 -> ~10-11 tok/s, prefill
~9 -> 31 tok/s at 256 tokens.

### Expert I/O fan-out: decode 4.4 -> 9 tok/s (2026-12-19)

Probes (`tools/ufs_probe.c`, `tools/bw_probe.c`):

| probe | result |
|---|---|
| UFS random 256 KB O_DIRECT, QD 1 / 2 / 4 / 8 / 16 | 0.61 / 1.29 / 2.61 / 3.13 / 3.19 GB/s |
| DRAM read, 1 / 6 threads | 57 / 64 GB/s |
| SMMLA Q4_K kernel, core 7 vs core 0 | 0.92 vs 2.40 ms (16384 rows) |

The expert miss path read one expert (3 slices) at a time, i.e. QD <= 3
on a device that needs QD >= 4 for bandwidth. Changes, all default on:

- `FOLD8_IO_FANOUT=1`: every miss of a layer is submitted before the hit
  batch runs (`AFIO_NBUFS` 4 -> 32; submits are cache-free so this is
  eviction-safe); misses are consumed in submit order. The batched path
  now also takes all-miss layers.
- `FOLD8_IO_THREADS` default 1 -> 4, `FOLD8_IO_LOOKAHEAD` default 0 -> 1.
  The hit-first batched expert dispatch only ever ran with lookahead on,
  so every default run before this used the per-expert sequential path.
- Expert-cache blob recycling (`blob_get` / `blob_put` in
  `src/expert_cache.c`): evicted blobs are reused by the next same-size
  insert instead of free+malloc, which for ~0.7 MB blocks is munmap+mmap
  and refaulted every page in the insert memcpy. Insert 33.5 -> 14.8 ms/fwd.
- The batched MoE path (prefill, MTP verify) serves cold experts through
  the same fan-out in waves of 10 (read -> insert -> pin -> compute from the
  cache copy) instead of page-faulting the mapping inside pool workers.

Greedy text is byte-identical in every arm (md5 ef566e79, 32 tokens).
A/B, 2 alternating pairs, cache 512 MiB, no hot list, tg16:

| arm | decode tok/s | fwd ms | ssd wait ms/fwd | insert ms/fwd |
|---|---:|---:|---:|---:|
| no lookahead (old default) | 3.12 / 2.75 | 320 / 363 | ~150 | ~35 |
| lookahead, 2 IO threads | 3.93 / 4.43 | 254 / 226 | 76 / 94 | 26 / 19 |
| **fan-out, 4 IO threads** | **8.97 / 9.25** | **111 / 108** | **23 / 20** | **12** |

Realistic config (2 GiB cache + preloaded hot list, 64-token greedy chat):
plain decode **7.29 / 9.56 tok/s** (was 4.01-4.09 the same morning).

Tried and rejected for the default:
- `FOLD8_PIN=<cpu list>`, pinning pool threads to cores, fastest first.
  Zero migrations and faster dense sites, but end-to-end neutral (decode
  2.88-2.90 pinned vs 2.96-3.08 unpinned, before fan-out).
- `FOLD8_DYN_ROWS`, atomic row chunks for matvec batches. Bit-identical
  output, neutral speed; kept on because it costs nothing.
- `FOLD8_PREGATE_PROBE`, layer il+1's router applied to layer il's FFN
  input. Recall is 63.9% overall and 51.7% on cache misses, which is too
  low to justify speculative reads.

### Routing levers from hexagon-qwen4-v75, and expert SMMLA defaults (2026-12-19)

The v75 fork of the reference engine reaches 16.87 tok/s decode on a weaker
SoC mostly through approximations in routing, so these were ported as opt-in
env switches and gated on the TF harness (`moe_route()` in `src/qwen4.c`; the
default k=8 / bias 0 path is bit-identical to the old selection loop):

- `FOLD8_MOE_TOPK=<k>`: route k < 8 experts. `FOLD8_MOE_EQ4` (default 1 when
  k < 8): "Watch Your Norms" Eq. 4 weights, p / sum(true top-8 p), instead of
  renormalizing the kept k to 1.
- `FOLD8_ROUTER_BIAS=<b>`: selection score log(p) + b for T1-resident,
  + b/2 for T2-resident experts; the weights stay the true probabilities.

TF (139 positions, base = all-f32; arms include the expert SMMLA kernels):

| arm | KL mean | NLL delta | argmax | note |
|---|---:|---:|---:|---|
| expert SMMLA (`FOLD8_IQ1_INT8=3`, **now default**) | **0.0047** | +0.022 | 95.0% | lower than without it (0.0074) |
| + `FOLD8_BF16_DOT=0` | 0.0071 | +0.029 | 93.5% | BF16 PLE dots are not a loss |
| + top-6, Eq. 4 | 0.155 | -0.021 | 85.6% | NLL flat |
| + top-4, Eq. 4 | 0.337 | +0.213 | 77.0% | real quality loss on this 1-bit model |
| + top-4, no Eq. 4 | 0.652 | +0.529 | 71.2% | Eq. 4 halves the damage |
| + router bias 0.15 (2 GiB, preload) | 0.051 | -0.003 | 90.6% | hit 85.5 -> 89.2% |
| + router bias 0.30 (2 GiB, preload) | 0.067 | +0.028 | 87.8% | hit 85.5 -> 91.8% |

Expert SMMLA speed (2 alternating pairs, cache 512): decode 2.71 / 2.33 ->
**3.00 / 2.98 tok/s**, expert calc 88.9 -> 53.4 ms/fwd. The batched prefill
expert workers (`moe_gu_worker` / `moe_down_worker`) use the same kernels
(per-token activations quantized once per layer, per-slot hidden once per
layer), and BF16 batched rows use bfdot (`FOLD8_BF16_DOT=2` adds a bf16
hi+lo split, unused by default). With BF16 off, batched prefill is now
**bit-identical** to the sequential path at every layer and position under
the default int kernels (cos 1.00000000); with BF16 on, 0.99944. Against the
llama.cpp reference on the relativity prompt: 0.98801 (old) -> 0.99096.

### Integer-only NPU kernel, method 10 (2026-12-18)

**Correction (same day, see `docs/ref-hexagon-qwen4.md` Phase 6):** HVX
float is NOT dead on v81. v81 *removed* the IEEE-output ops
(`sf=vadd/vsub/vmpy(sf,sf)`, `sf=vabs(sf)`), which return 0, but the qf32
ops work (method 11 probe). With `tools/htp/ref_tests/v81_hvx_compat.h` the
reference hexagon-qwen4 engine runs correctly on the NPU at **6.6-7.5
tok/s decode (vs 2.9-3.2 tok/s on its own CPU path)**. Method 10 below was
written while that was still believed; it stays as an integer-only
baseline. Method 10 (`tools/htp/fold8_skel.c`) is a batched IQ1_S matvec
with no vector float at all:

- host quantizes x per 32-block (`q4_quant_row_i8`) and sends `xq`, `sx`,
  exact f32 block sums `bs` and int32 `qsum = sum(xq)`;
- DSP stores the ternary grid as `g+1` in {0,1,2} (unsigned bytes) and
  uses the scalar M-slot `vrmpybsu` (8 signed x unsigned byte MACs per op):
  `sum(g*xq) = sum((g+1)*xq) - qsum`;
- per-32 epilogue `s += isum*(dl*sx) + dl*delta*bs` in **scalar** f32 -
  the exact formula of `q4_dot_row_iq1_s_int8`;
- persistent 6-thread qurt worker pool (spin + `pause`), stopped on close;
  disassembly audited: zero HVX vector registers in the kernel.

`tools/htp/npu_int_bench.c` (n_in 2048, rpcmem weights, best of 5):

| rows | CPU int8 ref, 1 ARM thread | method 7 (old) | method 10 x1 | **method 10 x6** |
|---:|---:|---:|---:|---:|
| 512 | 1.07 us/row | 8.54 | 3.29 | **0.92** |
| 1024 | 0.23-0.96 | 8.22 | 2.88 | **0.68** |
| 8192 (8 experts gate+up) | 0.33-0.64 | 6.18 | 2.21 | **0.40** (3.25 ms) |

Output is **bit-identical to the CPU int8 reference** (relmax 0) and
15.6x faster than method 7. Rel-L2 vs the exact f32 dot is 8.4e-3 - the
int8 activation cost, the same arm as `FOLD8_IQ1_INT8=1`, which fails
the teacher-forced fidelity gate. Not wired into the engine: the 6-thread
CPU path already does ~0.33-0.39 us/row for these rows (IQ1_S is
~20 ms of a ~770 ms forward after the canonical-dot change), so even a
fully concurrent offload saves <3%. The bigger NPU target is the Q4_K
dense path (~385 ms/fwd) with an integer HVX kernel, which needs int16
hi/lo activations to have a chance at the fidelity gate.

### MTP verify: overlap, faster Q4_K/Q5_K kernel - spec decode ~14 tok/s (2026-12-19)

Goal: make the 2-token MTP verify cheaper (it cost ~1.7-2x a forward).
Verify profile (foreground, `FOLD8_PF_PROF=1`, verify passes only - the
profiler now resets at the first verify): MoE 64 ms (expert compute
~39), dense matmuls 38, GDN 21, HC 11, attention 7, PLE 6, head 5.

**Measurement trap found first.** With Termux not in the foreground,
Android moves it to cpuset `/moderate` (cores 0-1,4-5), cpu cgroup
`background`, blkio `low`: every stage ran 2-4x slower and a 1-core
kernel bench swung 7x while `scaling_max_freq` looked uncapped. All
numbers below were taken with `/proc/self/cpuset` = `/top-app`.

| change | default | effect |
|---|---|---|
| batched MoE: cached experts compute while cold reads stream (`FOLD8_MOE_OVERLAP`) | on | verify 175 -> 163 ms; prefill neutral |
| cold experts compute in arrival groups of 2 (`FOLD8_MOE_COLD_GROUP`, 0 = off) | 2 | +1-2% (noise); groups of 1 slower (dispatch cost) |
| Q4_K/Q5_K hi/lo SMMLA kernel v2 (single + multi-token) | on | **1.39x / 1.35x** per core; MTP verify 144/170 -> 123/138 ms |
| F32 matmul with T <= 2 runs as per-token matvec (router) | on | small |
| both verify heads as one T=2 matmul (`FOLD8_MTP_HEAD2`) | off | no gain: T=2 Q4_K is compute-bound |
| cold expert inserted straight from the afio buffers, computed from the pinned cache copy (`FOLD8_EC_WAIT_INSERT`) | on | one 0.8 MB copy fewer per miss; neutral in A/B, identical output |
| zero-copy reads into reserved cache slots in the decode fan-out path (`FOLD8_EC_ZC_FANOUT`) | off | 4 pairs +0.7/+6/+1.6/-20%: inconclusive; hit rate parity (83.39 vs 83.42%) |

Plain decode split after these changes (88.5 ms/token, 11.3 tok/s, hit
89.5%): attention/PLE 32.5, MoE 49.6 = expert calc 26.5 + SSD wait 9.8 +
insert 4.3 + HC 4.4 + shared 3.5 + router 2.1; head 5.6. The IQ1_S
expert kernel is gather-bound on cores 0-5 (16 index loads + 16 grid
loads + 8 inserts per 8 SMMLA; cores 6-7 run it 2.9x faster).

**Kernel v2** (`kq8_hl_body_mt`, `src/quant.c`): the 12-byte K-quant
scales/mins are decoded branch-free (`km_unpack16`) and applied as
vectors (mins accumulate per lane), and the row pair is zipped on raw
bytes before the nibble unpack - masks/shifts are elementwise, so
12 ops per group instead of 24. 408 vs 564 instructions per superblock
pair (same 32 SMMLA). `tools/bench_hl.c` (1 core, 1024x2048): Q4_K
19.9 -> 27.6 GB/s, Q5_K 16.2 -> 21.8 GB/s; differs from the old kernel
by <=7.3e-8 relative (min-term summation order). The single-token entry
is the NT=1 instance of the same body, so batched and decode results
stay bit-identical per token (`tools/test_kq8_mt.c` PASS). Teacher-forced
gate: KL 0.00301 vs 0.00299, argmax 96.4% vs 95.7% - noise.

End-to-end (realistic config: 2 GB cache + frozen hot list, t6, 64 tok,
md5 identical in every arm):

| A/B (alternating pairs) | A | B |
|---|---|---|
| plain decode, old vs new kernel | 11.31 / 10.70 tok/s | 10.86 / 12.08 |
| MTP, old vs new kernel | 11.36 / 9.69 | **13.28 / 12.48** |
| MTP, `-t 6` vs `-t 8` | **14.08 / 14.82** | 13.64 / 11.75 |
| MTP, cache 2048 vs 2560 MB | 13.40 (2nd pair) | 14.02 (hit 84.8%, rss 4.5 GB) |

Tried and dropped: IQ1_S grid indices built with NEON (stack or lane
extraction) - 0.97x / 0.8x, the kernel is load-port bound on cores 0-5,
not index-ALU bound; drafting 2 tokens (T=3 verify) - estimated
break-even (2.37 tokens per ~175 ms cycle vs 1.83 per ~133 ms).

**Where 20 tok/s has to come from.** Dense weights are 1.6 GB per
forward (attn_qkv_gate 425 MB, head 286, ssm_out 142, attn_q 125,
HC projections 280, F32 router 86): ~25 ms at the 64 GB/s DRAM ceiling,
~36 ms at a realistic 45 GB/s, before ~16 ms of expert compute and the
cold-expert reads. Plain decode on the CPU tops out near ~15 tok/s, so
20 needs MTP (now ~1.25x over plain) on top of a cheaper forward.

### SME prefill: f16 FMOPA for dense and expert matmuls - prefill 2.1x (2026-12-19)

SM8850 exposes SME1 on all 8 cores (`/proc/cpuinfo`: sme smei8i32 smef16f32
smeb16f32 smef32f32; no SME2), streaming vector length 512 bit, and **one SME
unit per cluster** (tools/sme_probe.c, single thread, 4 ZA tiles):

| op | cores 6-7 | cores 0-5 |
|---|---:|---:|
| SMOPA int8 -> int32 | 2750 GMAC/s | 1000 GMAC/s |
| FMOPA f16 -> f32 (widening) | 720 | 255 |
| BFMOPA bf16 -> f32 | 713 | 292 |
| FMOPA f32 | 355 | 174 |

Two threads on the same cluster split one unit (0+1: 148+145; 6+7: 428+428).

**Path (src/sme.c, built with `-march=armv9-a+sme`; `FOLD8_SME=0` disables):**
activations are packed once per matmul to f16 with a power-of-two scale per
token, in the FMOPA layout `[16 tokens][2 k]` per 64-byte vector. Each
worker takes 32 weight rows, dequantizes them with the generic
`q4_dequant_row`, packs them to f16 with power-of-two row scales (NEON
4x4 transposes; the first scalar packer was 8x slower than the GEMM), and
runs FMOPA over 32 tokens x 32 rows (all four ZA tiles), accumulating in
f32 over the whole K and reading ZA out once per tile. The F32 router uses
non-widening f32 FMOPA instead, so its products stay exact. The path applies to
`matmul()` for T >= `FOLD8_SME_MIN_T` (16) and, for batched MoE, to
experts with >= `FOLD8_SME_MOE` (16; 0 = off) tokens: their token rows (gate/up)
and hidden rows (down) are packed once per layer in a parallel phase. MTP
verify (T=2) and decode are untouched.

**pp256 / pp512 (alternating, foreground, thermal-gated, -t 6, 2 GB cache):**

| arm | pp256 #1 | pp256 #2 | pp512 |
|---|---:|---:|---:|
| SME off | 25.7 | 28.0 | 21.9 |
| dense SME | 35.9 | 43.7 | |
| dense + experts >= 16 tok (**default**) | 53.4 | 59.1 | 46.0 |
| dense + experts >= 8 tok | 51.9 | 54.8 | |

Profile (pp256): dense matmul 3.93 -> 1.02 s (Q4_K 159 -> 623 GMAC/s, Q5_K
114 -> 452, Q8_0 77 -> 185, F32 router 12 -> 90); expert gate+up 1.56 ->
0.75 s, down 0.79 -> 0.31 s. Expert loading from UFS (1.34 s) is now the
largest prefill stage, followed by GDN 0.92 s and HC 0.57 s.

**Fidelity:** the decode TF gate never touches batched prefill, so
`--tf-logits` gained `FOLD8_TF_PREFILL=1` (row i is a fresh batched prefill
of ref[0..i]). Against the sequential-decode reference (139 positions):

| arm | KL mean | NLL delta | cos min | argmax |
|---|---:|---:|---:|---:|
| batched int16 (old prefill) | 0.01142 | +0.0122 | 0.968 | 95.7% |
| SME, router in f16 | 0.01378 | +0.0169 | 0.937 | 91.4% |
| SME, router excluded | 0.00826 | +0.0206 | 0.977 | 95.7% |
| **SME, router via f32 FMOPA (default)** | 0.00782 | +0.0134 | 0.976 | 96.4% |
| same + experts on SME from 4 tokens | 0.00903 | +0.0216 | 0.975 | 94.2% |

Batched-vs-sequential is itself ~0.011 KL, and arms scatter at that level;
only the f16 router stood out (argmax 91%), hence the f32 FMOPA router.

**Tried and dropped: int8 SMOPA reproducing the int16 hi/lo numerics.**
SMOPA computes the exact per-32 integer dots, but the K-quant scale
`d*sc[b]*dy[t,b]` depends on row, block and token, so ZA must be read out and
rescaled every 32 k. Measured (tools/sme_readout_probe.c, core 6, per block
of 16 tok x 32 rows x 32 k): SMOPA only 45 ns (364 GMAC/s); + readout into
registers 225 ns (73 GMAC/s); + accumulate through memory 1744 ns, because
streaming-mode store->load round trips are pathological. A ZA slice read is
~2.8 ns, so the ceiling of 73 GMAC/s is below the old NEON kernel.
