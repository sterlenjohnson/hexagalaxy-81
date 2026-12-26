# Engine design and device notes

A from-scratch C inference engine for the Galaxy Z Fold 8 Ultra (`SM-F976U`,
`canoe`, Hexagon v81), plus a working no-root FastRPC/HAL proof of execution on
the Hexagon CDSP.

The engine runs on the ARM64 CPU today, with optional Adreno GPU (`--gpu`) and
Hexagon NPU (`--npu`) offload. All three compute engines can run in a single
inference: CPU orchestrates and handles the types neither accelerator supports
(IQ2_XXS/IQ2_XS experts, norms, glue), the GPU runs attention/SSM/router/output
head, and the NPU runs IQ1_S routed-expert dots via FastRPC. The offloads are
correct but, as measured below, the NPU and the GPU expert cache are each
slower than the CPU for these small per-token dots because of dispatch
overhead; the GPU attention/head offload is the one that clearly helps.

Nothing from QNN is used in the engine. No llama.cpp source/library is linked
into `fold8`; llama.cpp is used only as an external reference implementation for
tokenizer/logit validation and as documentation for the FastRPC/HTP interface.

Research docs: `docs/quant-hardware.md` (chip research, measured EL0 ISA
reachability, native-format findings) and `docs/kernel-hw-map.md` (every
tensor kernel mapped to the hardware that can run it faster). Probes:
`tools/isa/`, `tools/gpu/gpu_ext_probe.c`, `tools/gpu/fp16_probe.c`.
Kernel-fast-path status (2026-12-17): BF16 `bfdot` PLE dots **default ON**
(9x kernel, logits-gated); vectorized IQ1_S/IQ2 dequant **default ON**
(bit-identical, prefill +41% / decode +19% same-session); int8-SDOT expert
path implemented at 14.45x kernel, **gated off** (`FOLD8_IQ1_INT8=1`)
pending a clean model-level re-gate; GPU fp16 rewrite **closed** (driver
promotes half to float: 0.99x rate ratio); Q8_0 SDOT matvecs (`qmat`
`vdotq` path, hc_inject/ssm_beta) **default ON** (`FOLD8_Q8_SDOT=0` to
restore; logits cos 0.99998 vs f32, top-10 and n=16 text identical);
Q4_K/Q5_K x Q8_K int8-SDOT dots (`FOLD8_KQ8_SDOT=1`, head 1.8 -> 30 GMAC/s,
17 GB/s effective, decode 2.3-2.5x) **gated off** pending fidelity: cosine
0.99912 misses the 0.9999 gate although top-10/text pass - int16 hi/lo
activations are the documented next step. Pool worker spin is futex-based
**default ON** (`FOLD8_POOL_FUTEX=0` restores yield-spin; decode +14%).

---

## TL;DR

- **Working artifact:** `~/fold8-engine/fold8`, built with Termux clang for
  ARM64 (`-O3 -march=armv8.2-a+fp16+dotprod+i8mm`), warning-free.
- **Qwen4 real model:** loads and runs the real two-file model:
  - main: `~/models/qwen4/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf` (`9,752,076,384` bytes)
  - Engram sidecar: `~/models/qwen4/Qwen4-35B-A3B-engram-IQ4_NL.gguf` (`11,520,258,240` bytes)
- **Real-model validation:** greedy/chat output is coherent and logits match the
  llama.cpp reference closely (`cosine = 0.997487`, same top-1 token, 5/5 top-5,
  9/10 top-10 on the compared sequence).
- **Measured CPU performance (real two-file model):**
  - Current shipped default (`-t 4`, pp 8 / tg 4, expert cache 512 MB,
    Q8-SDOT on): decode ~`0.44 tok/s` (~2.3 s/fwd), RSS ~`2095 MB`
  - With `FOLD8_KQ8_SDOT=1` (Q4_K/Q5_K int8-SDOT, fidelity caveat above):
    decode `0.93-1.20 tok/s`, ~`1.0 s/fwd`, MoE/UFS now 89% of the forward
  - `-t 6` measured best in the thread sweep (decode `0.65` vs `0.50` at
    `-t 4`, same session) - pending a confirmation repeat before the
    default thread count changes
  - Prefill wall time is noise-dominated in this harness (same config
    8.9-14.0 s across a session); decode and per-site tables are the
    verdict criteria. See the Step 5 section for the full A/B record.
- **Hexagon/FastRPC:** direct `/dev/fastrpc-cdsp` is still denied in Termux, but
  unsigned-PD FastRPC via the AIDL HAL works without root by keeping private
  copies of the vendor FastRPC/HAL libs and leaving `/vendor/lib64` off
  `LD_LIBRARY_PATH`.
- **GPU (Adreno 840):** also usable without root through OpenCL 3.0 using
  app-private copies of the vendor graphics libraries. Custom fp32 GEMV and int8
  dot-product kernels were compiled at runtime, executed on the GPU, and
  validated against CPU results.
- **Custom HTP skeleton proof:** a hand-written, unsigned Hexagon v79 skeleton
  loads and executes a real buffer-in/buffer-out method on the v81 CDSP:
  `invoke rc=0x0`, checksum `-7 == -7`, `close rc=0x0`.
- **DSP capability query:** raw values from `remote_handle_control(DSPRPC_GET_DSP_INFO)`:
  `UNSIGNED_PD_SUPPORT=1`, `HVX_SUPPORT_128B=8`, `VTCM_PAGE=8388608`,
  `VTCM_COUNT=1`, `ARCH_VER=0x8081` (v81), `HMX_SUPPORT_DEPTH=0`,
  `HMX_SUPPORT_SPATIAL=0`, `DSP_IMAGE_CONFIG=1` (compute). Capability queries
  returning 0 for HMX do not by themselves prove hardware absence.
- **Not delivered:** a full Qwen4 HTP/HVX/HMX inference backend. That remains the
  main unfinished piece and is documented under Limitations.

---

## Device / environment

Probed on the target unit:

- Model: `SM-F976U`, platform `canoe`, device `q8q`
- Android userspace 17 (SDK 37), kernel
  `6.12.58-android16-6-pd9efb97-abogkiF976USQS4AZK5-4k`
- Boot state: `verifiedbootstate=green`, `ro.boot.flash.locked=1`,
  `ro.oem_unlock_supported=0`; no root
- RAM: `MemTotal = 11,351,448 kB` (~11.35 GB), swap visible (`12287 MB`)
- 8 CPUs visible; CPU features include `asimddp sve sve2 svei8mm i8mm bf16 sme`
- Termux clang `21.1.8` (`aarch64-unknown-linux-android24`)
- Hexagon SDK `6.7.0.0` extracted selectively under
  `~/hexsdk/6.7.0.0` (headers, FastRPC headers, QURT include, v79 target libs,
  `qaic` binary). Sizeable archive retained at `~/hexsdk.tar.xz`.
- Termux clang accepts Hexagon targets only through `hexagonv79`; `-mv81` and
  `-mhmx` are rejected by this clang. No native ARM64 `qaic` exists here, and
  the x86 QEMU user-mode route was abandoned after confirming the target is ARM
  (and Termux package mirrors were unreachable anyway).

---

## Engine design

Source layout under `~/fold8-engine`:

- `src/gguf.c`, `src/gguf.h` — GGUF parser, metadata and tensor table; multi-shard
  support
- `src/pool.c`, `src/pool.h` — small C worker pool
- `src/tok.c`, `src/tok.h` — tokenizer
- `src/qmat.c`, `src/qmat.h` — quantization/dequantization and generic compute
- `src/quant.c`, `src/quant.h` — quant block definitions/helpers
- `src/model.c`, `src/model.h` — Qwen3 (Q8_0 prototype) model path
- `src/qwen4.c`, `src/qwen4.h` — Qwen4 architecture, MoE, Engram/PLE, validation
- `src/main.c` — CLI, chat template, generation, benchmarking, dump paths
- `tools/q4_ref.cpp` — external llama.cpp-based reference evaluator (not linked
  into the engine)
- `tools/htp/` — hand-written FastRPC skeleton proof and host test

Build is a plain `Makefile` using native clang with
`-O3 -march=armv8.2-a+fp16+dotprod+i8mm ... -pthread -Isrc -Wall -Wextra`.

### Qwen3 prototype

The engine originally brought up on `Qwen3-0.6B-Q8_0.gguf`. That path is retained
for quick sanity checks only. The Qwen3 model is a prototype and is not
comparable to the target 1.4-bit-ish Qwen4-35B-A3B model.

Earlier Qwen3 validation: clean under ASan/UBSan, tokenizer 13/13, top logits
close to reference, coherent chat responses. Measured numbers from that
prototype:

- `-t 4`: pp128 `362 tok/s`, tg64 `62.83 tok/s`
- `-t 8`: pp128 `525.9 tok/s`, tg64 `60.33 tok/s`

### Qwen4 implementation

Key metadata recognized/validated from the real two-file GGUF:

- `qwen4exp`, 40 base layers plus an MTP block at index 40
  (`block_count=41`, `nextn_predict_layers=1`; MTP block is not used for normal
  generation here)
- embedding width `2048`, 16 attention heads, 2 KV heads, head dim `256`
- full-attention layers `3, 7, 11, ... 39`; other layers use the linear/GDN path
- RoPE sections `[11, 11, 10, 0]`, RoPE dim 64, theta `1e7`
- RMS norm eps `1e-6`
- MoE: 256 experts, top-8 routing, expert FF `512`, shared expert FF `512`,
  router tensor `[2048, 256]` F32
- Engram/PLE: PLE layer `[1]`, ngram 3, heads per ngram 8, PLE conv kernel 4,
  PLE EOS `248044`; vocabulary `248320`; sidecar PLE table `[128, 160003584]`
  `IQ4_NL`, Engram key `[2048, 8192]` BF16, value `[2048, 2048]` BF16
- QSA sparse indexer dimensions 4 x 128, top-k 2048; dense causal GQA attention is
  exact up to position 2050, the sparse indexer takes over past that (2026-12-25)
- special tokens include `<|endoftext|>` 248044, `<|im_start|>` 248045,
  `<|im_end|>` 248046, `<think>` 248068, `</think>` 248069

Implemented paths include HC, GDN, dense causal GQA attention, MoE routing,
PLE/Engram, output head, sampler, worker-pool dispatch, CLI/bench/dump-logits.

Supported quantization/dequantization types in the generic path:

`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `Q4_K`, `Q5_K`, `Q8_0`, `IQ4_NL`,
`BF16`, `F16`.

Design choice: keep direct naive generic kernels for low-bit types until
real-model validation passes; avoid hand-specialized per-type optimized kernels
before correctness is established. Qwen4 prefill now evaluates prompt tokens as
a batch (weight rows are dequantized once and reused across tokens, causal
attention covers the whole batch, MoE tokens are grouped by expert), with the
original sequential per-token path kept for decode and as a fallback. The GDN
state recurrence remains sequential over the batch.

### Memory strategy

The two model files are `9.75 GB + 11.52 GB = ~21.27 GiB` on disk, which exceeds
the unit's ~11.35 GB physical RAM. They are loaded through memory mapping and
rely on streaming/page cache rather than fully resident weights. This is a
fundamental performance caveat: cold vs warm page cache and swap behavior can
change timings substantially, and page-cache eviction cannot be controlled
without root.

Internal storage is UFS (`/data` on `/dev/block/dm-80`, 460 GB with ~82 GB
free). A direct (`O_DIRECT`) sequential read of the main shard measured
`1.4 GB/s` (256 MiB in `0.185 s`), so streaming weights from storage is viable
but far slower than RAM; roughly half the 21.3 GiB working set cannot stay
resident in 11.35 GB RAM.

Qwen4 memory-tier policy (`FOLD8_Q4_POLICY=1`, default):

- **Attention/SSM/HC-attention weights in RAM:** ~`1.52 GB` of attention-related
  tensors plus the output head and PLE key/value/conv weights are prefetched
  with `madvise(MADV_WILLNEED)` at load. The KV cache and recurrent state are
  already anonymous RAM.
- **PLE/Engram on SSD:** after each `per_layer_token_embd` row is dequantized,
  its page is released with `madvise(MADV_DONTNEED)`. The 11.5 GB PLE table is
  therefore treated as a streaming SSD table instead of polluting page cache.
- **Experts:** the OS page cache keeps frequently routed ("hot") experts in RAM
  and evicts cold ones back to SSD under pressure. An explicit hot/cold policy
  is implemented (`FOLD8_Q4_EXPERT_DROP=1`, `FOLD8_Q4_HOT_HITS=<n>`): experts
  used at least `n` times are kept, others are dropped after use. It is
  **disabled by default** because short-run measurements showed a regression
  ([details](#memory-policy-measurements)); OS LRU gave better results here.
- **Explicit expert cache (`FOLD8_EXPERT_CACHE_MB=<n>`, default off):** a
  byte-budgeted pool of resident copies of routed expert slices, keyed by
  (layer, expert), eviction ranked by reuse (hit count dominates, recency
  breaks ties) with a ghost history for admission. Misses are staged through
  `async_io` (O_DIRECT when the filesystem allows, so the page cache is not
  polluted), inserted, and computed from the staging buffer; hits compute
  straight from RAM. The budget is a hard cap, so the expert footprint is an
  explicitly managed working set instead of page-cache growth left to the OS
  LRU under pressure. Wired into both the sequential decode and the batched
  prefill MoE paths; the served bytes are copies of the same weights, so
  output is unchanged. Exit stats report budget/held/peak/entries/hit_rate,
  hits/misses/evictions, and async_io reads; with
  `FOLD8_Q4_EXPERT_PREFETCH=1` the ghost history also drives prefetch
  recommendations. A/B harness: `sh tools/ab_expert_cache.sh [rounds] [mb] [rest_s]`.
- **Tier-1 rpcmem hot experts (`FOLD8_EC_T1_MB`, default off):** the hottest
  experts of the learned hot list are preloaded at startup into pinned
  NPU-visible DMA memory (rpcmem) and served before the RAM cache and the
  SSD tail - the reference engine's Tier-1/Tier-2/UFS pattern
  ([details](optimization-2026-12-17-19.md#tier-1-rpcmem-hot-experts-the-npu-visible-cache-fold8_ec_t1_mb)).

Model `--info` load reports are tiny RSS because pages are faulted lazily, e.g.:

```text
qwen4exp 40L embd=2048 heads=16/2 head_dim=256 MoE=256x8 vocab=248320 ctx=512
4 threads | 0.10s, rss 49 MB
```

### Memory-policy measurements

Short `-t 8`, pp 8 / tg 8 runs of the real two-file model (single runs, noisy
because page-cache state differs):

| policy | prefill | decode |
|---|---:|---:|
| policy off | `8.911 s` (`0.90 tok/s`) | `13.438 s` (`0.60 tok/s`) |
| attention prefetch only | `7.398 s` (`1.08 tok/s`) | `13.675 s` (`0.58 tok/s`) |
| PLE drop only | `6.803 s` (`1.18 tok/s`) | `14.453 s` (`0.55 tok/s`) |
| PLE drop + attention prefetch (default) | `7.626 s` (`1.05 tok/s`) | `12.993 s` (`0.62 tok/s`) |
| full policy incl. expert drop (`HOT_HITS=4`) | `27.558 s` (`0.29 tok/s`) | `18.497 s` (`0.43 tok/s`) |

The explicit expert hot/cold eviction was clearly harmful in this short run
(dropping pages that would have been reused), so it is opt-in. Attention
prefetch plus PLE streaming is the default; the differences among the other
rows are within run-to-run variance.

### Explicit expert cache A/B (2026-12-17)

Clean device state: fresh boot, RAM Plus minimized to 2 GB, background apps
closed — the fair-test conditions this section has been asking for. Harness:
`sh tools/ab_expert_cache.sh 2 512 60` (alternating base/cache rounds, 60 s
thermal rest between rounds, README bench shape `-t 4`, pp 8 / tg 8, `-c 64`):

| round | arm | prefill | decode | RSS |
|---|---|---|---|---|
| 1 | base (OS page cache) | 0.74 tok/s | 0.47 tok/s | 2802 MB |
| 1 | cache 512 MiB | 0.68 tok/s | **0.52 tok/s** | **2097 MB** |
| 2 | base | 0.70 tok/s | 0.47 tok/s | 2888 MB |
| 2 | cache 512 MiB | 0.71 tok/s | **0.52 tok/s** | **2105 MB** |

Decode is +10.6% in both rounds at ~25% less RSS; prefill is neutral. The
cache arm holds a hard-capped 512 MiB (38.1% hit rate on the deterministic
bench prompt) and its O_DIRECT-staged misses keep expert pages out of the
page cache, so the resident footprint is explicitly managed instead of
growing with the OS LRU under pressure — the stability property a
memory-starved phone wants. Output is identical to the cache-off path
(verified byte-equal on a greedy run with 381 cache-served activations).
Caveats: one bench shape, two rounds, deterministic prompt (real chat traffic
has different reuse patterns). Kept **default-off** until longer and more
diverse runs confirm; enable with `FOLD8_EXPERT_CACHE_MB=512`.

Extended validation (same day, `tools/ab_expert_cache.sh` variants, 2 rounds
each, 512 MiB): long decode (pp 8 / tg 24) and a real chat prompt
("Explain why the sky is blue in simple terms.", n=16, templated):

| shape | round | base decode | cache decode | base prefill | cache prefill | base RSS | cache RSS | hit |
|---|---|---|---|---|---|---|---|---|
| long | 1 | 0.50 | **0.59** | 0.90 | 0.82 | 2877 | **2107** | 55.8% |
| long | 2 | 0.44 | **0.45** | 0.79 | 0.54 | 3085 | **2099** | 55.8% |
| chat | 1 | 0.40 | **0.44** | 0.60 | **0.69** | 3199 | **2119** | 31.9% |
| chat | 2 | 0.42 | **0.44** | 0.71 | 0.69 | 3294 | **2119** | 31.9% |

(tok/s; RSS in MB.) Across all six A/B pairs of the day (short bench plus
these four): **decode improves 6/6** (+2% to +18%), **RSS is 700-1200 MB
lower 6/6**, and hit rate rises with run length (31.9% chat n=16 -> 38.1%
bench -> 55.8% tg 24), consistent with the measured reuse structure (peak
reuse 1-3 tokens back). Prefill is the regression: the cache arm loses 4/6
(up to -32% on long round 2). Mechanism: with a warm page cache the base arm
reads resident expert pages for free, while the cache arm stages every miss
through synchronous O_DIRECT + copy + insert.

**Residency-first fix (implemented 2026-12-17).** On a cache miss, `mincore`
checks the three mapped slices first: if they are **fully resident** (100% of
pages), the slices are served straight from the mapping (free, identical to
the base arm) and no cache entry is created — counted as
`expert_resident_served` in the exit stats. Everything else is staged through
O_DIRECT and inserted, so the cache is purely a promoter of slices the OS is
not holding: it protects exactly the experts that would otherwise be re-faulted
or evicted, without taxing warm-state reads. Identity verified (byte-equal
output; a warm-state run showed 1855/1958 misses served from the mapping,
103 cold slices promoted, 0 evictions).

The threshold matters and was measured, not guessed: the first version used
>= 90%, and the three-shape re-validation showed it **losing up to 33% of
decode** (short-bench round 1: 0.36 vs 0.54 tok/s) with the RSS advantage
gone and hit rates collapsed to 0-12%. Mechanism: a 90-99%-resident slice
served from the mapping pays *random fault-in* for its missing pages at
~33 MB/s effective (the cold-state measurement above) — tens of KB missing
cost milliseconds per expert activation — while sequential O_DIRECT staging
(~1.4 GB/s) is faster for any partially resident slice. Only a fully
resident slice is genuinely free, so the mapping-serve path was raised to
100% residency.

The 100% re-validation (three shapes, 2 alternating rounds each) was also a
negative result: decode averaged ~+0.8% (range −6%..+11%) versus the
always-stage design's +9.4% (6/6 wins), RSS returned to parity with base,
and prefill stayed slower (−9%..−46%). Batched prefill reads each expert
group once per chunk, so the cache adds nothing there while still paying
lookup/mincore/staging overhead, and the base arm runs first each round
(coolest device) on the shortest burst — the prefill gap is partly harness
thermal ordering, partly real cache-arm overhead.

**Decision: reverted to always-stage** (the proven design: decode +9.4% avg
6/6, RSS −25% 6/6, prefill ~−6% avg accepted as the trade). The
residency-first code is removed; this paragraph and the code comments keep
the measured history. Future refinement idea: skip cache insertion in
`moe_ffn_batch` so prefill pays no cache cost at all while decode keeps the
proven wins.

Expanded dense prefetch (attention + output head + PLE weights, 1.52 GB) and
expert-slice prefetch were also tried. Single runs did not show a consistent
gain (`0.95/0.44` and `0.82/0.43 tok/s` prefill/decode), so expert prefetch
defaults to off; dense prefetch remains configurable via
`FOLD8_Q4_ATTN_PREFETCH`.

A `time` run of `-t 8` showed `192.98 s` user, `2.62 s` system, `661%` CPU,
`29.55 s` wall. The worker pool busy-spins between tasks, so user time is
inflated; it still indicates substantial CPU-side dequant/matvec work rather
than pure storage wait. Specialized IQ1 kernels remain the main missing
optimization.

A fused `IQ1_S`/`IQ1_M` dot product (accumulating grid values directly instead
of dequantizing each block into a 256-float temp buffer) was also tried. It is
available with `FOLD8_IQ1_FUSED=1` but **defaults to off**: it showed no
consistent speedup in short runs and one run regressed badly.

A dedicated micro-benchmark (`tools/bench_iq1.c`, 2048x512 and 512x2048 expert
shapes, validated against a double-precision reference) explains why and closed
off this direction. The IQ1_S grid is ternary `{-1,0,1}` over 2048 codebook
rows. Measured throughput:

| IQ1_S matvec path | GOPS/s | relative |
|---|---:|---:|
| engine default (dequant to tmp + auto-vectorized dot) | ~10.5 | 1.00x |
| hand-written NEON fused dot | ~7.6 | 0.72x |
| fused scalar dot (`FOLD8_IQ1_FUSED=1`) | ~0.9 | 0.09x |

The default path is already near the NEON float peak (~3.5 MACs/cycle): clang
auto-vectorizes the `dequant -> tmp -> dot` inner loop, while every fused
variant pays a dependent grid-codebook load per sub-block that blocks
vectorization. So IQ1_S compute is **not** the decode bottleneck - weight
streaming from SSD/RAM is. A hand-written NEON/i8mm IQ1 kernel was therefore
not integrated (it would be a regression); the finding is recorded here.

### Expert reuse and residency (mincore instrumentation)

`FOLD8_Q4_TRACE=1` instruments the MoE path: `mincore()` residency at the
moment of need for every routed-expert gate/up/down slice, a per-(layer,
expert) reuse-distance histogram, and a `/proc/self/io` `read_bytes` delta per
run. Measured on the real model (prompt "Explain why the sky is blue in simple
terms.", 11-token prefill + 12 decode tokens = 5323 expert activations,
3855.7 MB of slices touched), after removing the Samsung Light-performance
profile:

- **Reuse**: 45.4% of activations are a first use of that (layer, expert)
  pair; 36.3% reuse at distance 257-1024 activations (~the previous 1-3
  tokens); 17.7% at 1025-4096; 0% below 257 - structural, because one forward
  is ~320 activations and a pair cannot repeat within one forward.
- **Residency at need** varies strongly with page-cache state: 51.3% (cold)
  to 89.0% (warm), typically 82-83%. Storage reads per run: 1.2-2.8 GB.
- **History-based expert prefetch** (`FOLD8_Q4_HIST_PREFETCH=1`:
  `MADV_WILLNEED` the next layer's previous-token top-8 set) was A/B tested
  in reversed order (off/on/on/off). Decode means: 0.35 (off) vs 0.41 (on)
  tok/s; residency 82.6% vs 82.5%; read_bytes 1663 vs 2023 MB. The
  within-arm spread (decode 0.28-0.53 tok/s, reads 1204-2842 MB) exceeds any
  treatment effect, and ~192 MB/token of speculative readahead can evict
  pages better left alone under ~3.5 GB of available RAM. **Kept off by
  default**; the instrumentation remains.

Interpretation: with a warm page cache, OS LRU already captures most
token-to-token expert reuse (82-89% residency). The irreducible cold part is
first-use reads (~45% of activations), which no history-based scheme can
predict. The levers that actually move decode are *stable available RAM*
(reboot, closed background apps, RAM Plus minimized) and a smaller per-token
working set - not smarter short-term caching.

### MTP speculative decoding (in progress)

The GGUF carries an MTP draft module (`qwen4exp.nextn_predict_layers=1`):
`blk.40` (a full-attention transformer layer, loaded as `L[40]` with its own
KV slot) plus `blk.40.nextn.*` projections. Ported so far:

- **Stage 1 - loading**: `blk.40` reuses the base full-attention loader branch;
  `nextn` tensors: `eh_proj` [4096, 2048] Q4_K (applied per HC stream),
  `enorm` [2048] / `hnorm` [8192] F32, `hc_head_norm/down/up`. The
  `recurrent_layers` map may not cover index 40, so the MTP layer is loaded
  with an explicit full-attention hint.
- **Stage 2 - draft forward** (`qwen4_mtp_draft`, mirroring llama.cpp
  `qwen4exp.cpp graph_mtp`): `e = RMS(enorm, emb(tok))`;
  `hn = RMS(hnorm, h)` over the whole `hc_dim` vector; per stream
  `res[s] = eh_proj @ [e; hn_s]`; then the blk.40 layer (hc_mix -> dense
  attention on its own KV slot -> hc_combine -> hc_mix(ffn) -> moe_ffn ->
  hc_combine); head = `nextn.hc_head_*` mix (no inject) + the shared output
  head. `h` is captured after the last layer, before the output mixer
  (llama.cpp `t_h_nextn` semantics), in both the sequential and batched
  paths.
- **`--mtp-probe`** (observation only; generation unchanged): drafts the
  token after each sampled token from the previous forward's captured `h`
  and compares with the next actual sample. Probes: 5/7 (71.4%) on "The
  capital of France is" (8 tokens); **22/31 (71.0%)** on a 32-token
  free-form generation ("Explain why the sky is blue...") - a wrong formula
  would accept near 0%, so the draft math is validated.
- **Stage 3 - speculative generation (`--mtp-spec`, greedy only)**: cycle =
  emit pending token; draft the next one; verify `[pending, draft]` in one
  batched 2-token forward (row-0 logits verify the draft, row-1 logits give
  the free next token on accept). Rejection must keep row 0's progression
  (it is the real emitted token) and undo only row 1. The first implementation
  rolled back to the pre-batch snapshot - which discarded row 0's real
  GDN/PLE/prev progression and corrupted the next cycle's context (observed:
  degenerate token repetition after the first post-reject cycle, in both
  batched and sequential verify modes). The fix: `gdn_layer_batch` /
  `ple_layer_batch` take a checkpoint buffer and copy each recurrent layer's
  post-row-0 state (and `ple_hist`) into `spec_snap2` during the verify batch
  (~15 ms/cycle); `qwen4_spec_reject` restores it, rebuilds the PLE n-gram
  context (`prev1 = row-0 token`, `prev2 = pre-batch prev1`) and reuses the
  row-0 residual as the next draft `h`. The legacy rollback + sequential
  re-forward path remains behind `FOLD8_MTP_REPROCESS=1`. Main-model and MTP
  KV rows self-heal (the next batch overwrites them at the same positions);
  prefill passes no checkpoint buffer, so its numerics are unchanged.
- **Identity validated (byte-equal to plain greedy)**: n=10 (4 accept /
  2 reject) and n=16 (6 accept / 3 reject) - acceptance 66.7% on "The capital
  of France is" - with BOTH the reprocess and the checkpoint reject paths;
  plain-mode regression unchanged. Draft-quality probes: 71.4% (8 tokens) and
  71.0% (32 free-form tokens).

Rate arithmetic at measured warm costs (forward ~2.0 s, head ~0.25 s, draft
~0.4 s) and ~67-71% acceptance: cycle ~3.0 s emits ~1.7 tokens on average
-> ~0.57 tok/s vs ~0.44-0.50 baseline; at the 94-96% acceptance PolyStrata
reports on structured text it would reach ~0.65+.

Interleaved A/B (2 rounds, plain then spec, same prompt, `-n 16 -t 8 -c 128`,
greedy): plain 205.5 s / 208.1 s (0.07 tok/s), spec 193.3 s / 189.1 s
(0.08 tok/s) - **spec 6-9% faster, consistent both rounds**, identical output,
9 batches vs 15 forwards. Measured in a cold page-cache state (~13 s/forward
vs ~2.2 s warm), where every extra head/draft read costs I/O; the warm-state
projection above (+25-30%) needs a clean memory state to show. A reboot plus
closed background apps before re-measuring is the fair test.

Clean-state re-measure (2026-12-17: fresh boot, RAM Plus minimized to 2 GB,
`sh tools/ab_mtp_spec.sh 2 60`) **refutes the warm-state projection — spec
decoding loses both rounds**: round 1 decode 0.42 vs 0.45 tok/s plain, round
2 0.58 vs 0.72, at identical 66.7% acceptance (6 accept / 3 reject over 9
batches) and byte-identical output (the greedy-identity invariant held in
both rounds). The warmer the device got, the worse spec did: plain forwards
fell 2.25 -> 1.39 s while spec cycles fell only 4.19 -> 3.05 s, because the
draft plus the 2-token verify carry fixed per-cycle costs that warm state
does not shrink proportionally. With the ~0.4 s draft cost above, the
measured 2-token verify is ~1.7-1.9x a 1-token forward, and 1.78 tokens per
cycle cannot pay for it: break-even needs >100% acceptance at these
temperatures, so acceptance-rate gains alone cannot fix spec here. The
cold-state win (+6-9%) came from I/O-bound dynamics, where a 2-token batch
shares expert-slice streaming reads. Spec decoding would need a materially
cheaper verify (e.g. the two tokens sharing expert reads in the grouped MoE
pass) or a near-free draft to win on this unit. Kept behind `--mtp-spec`
(default off); plain greedy remains the default path. Spec runs also showed
~200-400 MB more RSS (verify batch workspace + snapshots).

### Phase attribution: where the forward actually goes

With `FOLD8_Q4_TRACE=1`, the sequential decode path also accumulates
per-phase wall time (embed / attention+PLE / MoE / output head). Same prompt
run repeatedly until warm, `-t 8`, 5 decode forwards each (per-forward ms):

| memory state | total | attn/ple | moe | head | decode |
|---|---:|---:|---:|---:|---:|
| cold (38% expert resident) | 9729 | 2096 | 7286 (75%) | 344 | 0.10 tok/s |
| warm (82%) | 2279 | 841 | 1193 (52%) | 244 | 0.44 tok/s |
| fully warm (100%) | 1995 | 852 | 876 (44%) | 266 | 0.50 tok/s |

Expert residency alone cuts MoE time 8.3x (7286 -> 876 ms). In the cold
state the MoE phase runs at ~33 MB/s effective random fault-in speed (vs
1.4 GB/s sequential UFS) - the memory wall, attributed. The fully-warm
~2.0 s/forward (attn 0.85 + moe 0.88 + head 0.27) is the current compute
floor; beating ~0.5 tok/s requires less work per forward (e.g. MTP
speculation), not more residency.

Two related findings from warm-state `--gpu` runs:

- **GPU offload competes with page-cache residency**: the ~974 MiB of
  persistent GPU buffers sit on the same unified LPDDR as the expert pages.
  A warm-state GPU run dropped expert residency to 60% and its decode
  forwards slowed to ~3.6 s vs ~2.0 s CPU-warm, despite the GPU cutting the
  attn phase 852 -> 266 ms and the head 266 -> 11 ms. On a memory-starved
  phone the GPU offload pays only when compute-bound; this model is
  I/O-bound, so CPU-warm wins.
- **`--gpu` currently disables batched prefill**: the batched path guards
  `!gpu_requested()`, so a GPU run processes the prompt sequentially
  (verified: 10 timed forwards instead of 5 for a 5-token prompt + decode).
  Mixing batched CPU prefill with GPU decode tensors is future work.

Batched prefill (`T > 1`) is now implemented in `src/qwen4.c`:
`FOLD8_Q4_PREFILL=0` forces the sequential path and `FOLD8_Q4_PREFILL_B=<n>`
caps the internal batch (default 32). Linear projections dequantize each weight
row once for all T tokens, attention is causal GQA over the batch, and MoE
tokens are grouped by expert so each routed expert's weights are read once per
group. A `pp 8 / tg 8`, `-t 8` bench went from ~`113-117 s` to `50.0 s` prefill
(`2.3x`); decode is unchanged. Batched vs sequential T=8 logits agree with
cosine `1.0000000000`, max abs diff `2.5e-5`, identical top-1/top-5.
**(2026-12-19 correction: full batched-vs-sequential no longer agrees on any
available binary - cos ~0.99; see the divergence subsection under
"Prefill cache blocking".)**

### Step 5: pool futex spin + int8-SDOT kernels (2026-12-17)

All A/Bs cache-ON (`FOLD8_EXPERT_CACHE_MB=512`), `pp 8 / tg 4`, guarded via
`tools/run_guarded.sh`. Bench decode times proved stable (±3% between
identical-config runs) while **prefill wall time is noise-dominated**
(±40%: the same config measured 8.9 s and 11.7 s prefill in different
sessions - UFS/page-cache state for the 13.5 GB mmap), so decode and the
per-site phase tables are the verdict criteria.

**5b - pool barrier overhead (settled).** The pool's `sched_yield()` spin
between tasks invited cluster preemption (~0.5-1 ms per barrier), making
small matvecs (router 2048x256, ssm_beta, hc injects) net-negative through
the pool. Two fixes were A/B'd:

- `FOLD8_POOL_MIN_MACS=<n>` (run small matvecs inline): **rejected** - with
  the yield spin gone it also loses to pooling (`FOLD8_POOL_FUTEX=1` +
  786 K inline made router/ssm *slower* than pooled-futex: 0.22/0.19 vs
  0.15/0.12 ms/call). Stays OFF (default 0).
- `FOLD8_POOL_FUTEX=1` (bounded spin + `futex_wait` on the generation
  counter, woken by the submitter): **default ON**. Decode 0.44 -> 0.50
  tok/s, total/fwd 2278.7 -> 2006.2 ms (-12%), every phase and site class
  improved (router 0.64 -> 0.15 ms/call, hc_inject 1.43 -> 0.86, head
  283 -> 270). `FOLD8_POOL_FUTEX=0` restores the yield spin.

Thread sweep (futex default): t2 0.31 / t4 0.50 / t6 0.65 / t8 0.60 tok/s
decode. t6 looks like a real win over t4 (-23% total/fwd) but prefill noise
and single-session sampling warrant a confirmation repeat before changing
the default thread count.

Instrumentation fixes landed with this step: the per-site hash collision
(`?`-site merging ~6.5 K calls of real wall behind one mislabeled row) is
fixed (multiplicative hash `(((w>>4)*2654435761u)>>20)&4095`), unresolved
weight pointers now print as `unres:<ptr>` (they are heap expert-cache
staging copies, `0x7...`, and mapped expert slices outside tensor ranges),
and the head-site print gained an ms/call column (the old ms/fwd was
inflated by prefill's batched head call normalized over decode forwards).
Router f32 dots: clang auto-vectorizes the 4-way unrolled `dot_f32`; at
14 GB/s the router is no longer worth touching (0.3% of forward).

**5c - Q8_0 matvecs through the SDOT GEMM (`FOLD8_Q8_SDOT=1`).** Q8_0
matvecs with `n_in % 32 == 0` (hc_inject 8192x260, ssm_beta 2048x64) route
to `qmat.c`'s `q8_0_gemm` (`vdotq_s32` int8 dots, per-32 activation
quantization). hc_inject: 0.95 -> 0.17 ms/call (5.6x, 2.25 -> 12.7 GMAC/s);
ssm_beta 0.12 -> 0.07. Decode 0.48 -> 0.50 tok/s alone (these sites are
small); its real value shows combined with 5d below.

**5d - Q4_K/Q5_K x Q8_K int8-SDOT dots (`FOLD8_KQ8_SDOT=1`).** New
`q4_dot_row_kq8` in `quant.c`: ggml superblock scale/min math (fp16 d/dmin,
6-bit scales per 32-group, `y = d*s*q - dmin*m`), activations quantized
once per call to per-32-block int8 (`amax/127`), the min-correction term
kept exact-f32 via block sums, weights consumed as int8 lanes through
`vdotq_s32` - no f32 dequant stack. Unit fidelity (`tools/test_sdot.c`,
random data vs the f32 reference): worst rel-err Q4_K 3.7e-4, Q5_K 4.2e-4,
Q8_0-gemm 3.2e-4. Two real bugs the unit test caught: Q5_K's ql nibble
pairing (byte `l` holds the low nibble of weight `j+l` and the high nibble
of `j+32+l` - both halves read the same 32 bytes) and an ACLE shift-by-0.

Model-level A/B (t4, cache-ON), per-forward ms and key sites:

| arm | decode tok/s | total/fwd | attn/ple | moe | head phase | head site |
|---|---:|---:|---:|---:|---:|---:|
| A2 baseline | 0.48 | 2086.5 | 854.8 | 952.9 | 277.7 | —(row dropped, see note) |
| B2 +5c | 0.50 | 1986.3 | 779.5 | 914.6 | 291.0 | hc_inject 0.17 ms/call |
| C2 +5d | 0.93 | 1076.3 | 129.1 | 926.1 | 19.3 | 32.1 ms/call, 8.90 GB/s |
| D2 +5c+5d | **1.20** | **835.4** | 74.5 | 743.6 | 15.9 | **16.8 ms/call, 17.04 GB/s** |

The head - the target of this step - goes 283 -> 16.8 ms/call, 1.8 -> 30.3
GMAC/s, 1.01 -> 17.04 GB/s effective (17x): no longer DRAM-shaped at all.
ssm_out 4.94 -> 0.27 ms/call (30.9 GMAC/s), hc_inject 3.0 ms/fwd (28.7
GMAC/s), attn/ple phase 855 -> 74.5 ms. With 5c+5d the decode forward is
**2.5x faster** (0.48 -> 1.20 tok/s) and 60% cheaper overall; MoE (UFS
expert reads) is now 89% of the forward - the next wall is I/O, not
compute. RSS unchanged (~2.1 GB; scratch is KB-scale per the §0 budget).

**Drift control + shipping-binary confirmation.** Prefill wall time in this
harness is noise-dominated (the same config measured 8.9-14.0 s across a
session; both arms interleave), so the headline was re-verified with
interleaved warm-session runs and again on the final shipped binary
(sha `b516f5b3`, hash-finalizer + 5c-default):

| arm (warm, shipping binary) | decode tok/s | total/fwd | attn/ple | moe | head phase | hc_inject |
|---|---:|---:|---:|---:|---:|---:|
| A6 all-SDOT off | 0.41 | 2455.1 | 1006.2 | 1121.9 | 325.2 | 1.24 ms/call |
| S7 shipped default (5c on) | 0.44 | 2297.3 | 901.6 | 1071.1 | 323.4 | 0.13 ms/call |
| D7 5c+5d on | **1.01** | **991.6** | 88.2 | 879.7 | 21.7 | 0.08 ms/call |

Warm-session OFF samples spanned 0.38-0.44 tok/s (n=5) and ON 0.93-1.01
(n=3; 1.20 in the cooler early session) - **2.3-2.5x decode, -60% total/fwd,
reproducible across sessions and binaries**. mv-family totals (ms/fwd,
shipping binary): Q4_K 1217 -> 79 (15.4x), Q5_K 265 -> 20 (13.2x),
Q8_0 108 -> 9 (12.5x) with 5c+5d; the IQ1_S/IQ2_XXS/IQ2_XS/IQ1_M expert
families are untouched (844 ms/fwd combined) and are now 87% of all matvec
time - consistent with the phase table's 89% MoE share.

Instrumentation note: the per-site table prints the top 15 aggregations by
wall, so once the head drops to ~20 ms/fwd it falls off the list behind the
expert families (the phase table remains authoritative). The site hash also
got a splitmix-style finalizer: regularly-spaced weight pointers (gate/up
tensors sit exactly 51 MB apart; expert slices are strided) aliased into
dense clusters that silently dropped records (e.g. `output.weight` missing
in some runs); with the finalizer + 64 probes the rows reproduce.

Fidelity gates (`tools/ab_sdot_fidelity.sh`, greedy, logits dumps +
`cos_cmp.py`; run-to-run determinism control off-vs-off2 cos = 1.00000000):

| arm | logits cosine (gate >= 0.9999) | top-10 | n=16 greedy text |
|---|---:|---|---|
| 5c `FOLD8_Q8_SDOT` | 0.99998 **pass** | 10/10 | identical |
| 5d `FOLD8_KQ8_SDOT` | 0.99912 **fail** | 10/10 | identical |

So **5c flips default ON**; **5d stays env-gated OFF** per the pre-set gate.

### Step 1: what the 844 ms/fwd MoE wall actually is (2026-12-17)

The "MoE = UFS-bound" reading of the phase table did not survive arithmetic:
124 MB/fwd at 4a's measured O_DIRECT rates (944-1386 MB/s w1, 2532 MB/s w4
at 256K) is 49-131 ms, not ~850. New decode-only instrumentation (5-bucket
wall decomposition inside `moe_ffn` + per-slice afio/telemetry timers,
baselined at the first decode token so warmup+prefill traffic cannot leak
in; `tools/step1_moe_decomp.sh`, tg16+warmup protocol) settles it
(5c+5d, cache-ON, `-t 4`, ms/fwd):

```
moe 771.7 = calc 479.3 (62%) + serve 202.1 + hc_mix/comb 40.8 + shared 24.6
          + router+sel 21.7 + trace 3.1 + prefetch 0.04 + resid 0.07
serve 202.1 = ssd(read+wait) 161.7 + insert(memcpy) 40.3 + lookup 0.07
io: 126 misses/fwd, 194 hits/fwd (60.6%), 378.6 afio reads/fwd,
    93.07 MB/fwd O_DIRECT, 1230 expert pool dispatches/fwd
```

- **The wall is compute, not bandwidth**: expert IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS
  dequant+dot (`calc`) is 62% and scales hard with pool threads
  (806.9 @t2 -> 479.3 @t4 -> 350.7 @t6 -> 430.3 @t8).
- **The I/O share is exposed serialization, not throughput**: decode reads
  only 93 MB/fwd (the earlier 124 MB figure was refault-based and included
  prefill); pure read time at 4a rates is 55-103 ms, but 378 synchronous
  submit/wait round-trips (~250 KB slices) + staging copies inflate the
  exposed bucket to 161.7 ms.
- **465.9 -> 671 ms "rise" of IQ1_S+IQ2_XXS explained**: not a regression -
  the cool-session tg16 run reproduces 463.0 (matching the old 465.9); the
  671 sample came from a hot session (50-59 C, cores dipping to 883 MHz)
  at tg4. Thermal state + small-sample normalization, nothing in the code.

Thread sweep on the 5c+5d config (tg16+warmup, decode tok/s | total/fwd ms):
t2 0.84 | 1191.9, t4 0.98 | 1015.9, **t6 1.53 | 653.6**, t8 1.26 | 796.2.
t6 wins; t8 regresses (pool barrier straggler + memory pressure).

### Step 2: 5d fidelity matrix - teacher-forced, multi-position (2026-12-17)

The single-prompt cos 0.99912 measured one prefill position. The real gate
is `--tf-logits` (new): teacher-forced per-position next-token distributions
over a 140-token reference, scored by `tools/tf_metrics.py` (full-vocab KL,
true-next NLL delta, cosine, top-10 overlap, argmax):

| arm (139 positions) | KL mean | KL max | NLL delta | cos mean | cos min | top-10 |
|---|---:|---:|---:|---:|---:|---:|
| 5d ALL Q4_K/Q5_K | 0.05209 | 0.723 | +0.0235 | 0.98956 | 0.908 | 0.87/10 |
| 5d head-excluded (`FOLD8_KQ8_NOHEAD=1`) | 0.05203 | 0.719 | +0.0246 | 0.98964 | 0.908 | 0.88/10 |

Verdict: **5d fails decisively and head-exclusion does not help** - the
int8 activation noise propagates through attention/SSM into the recurrent
state and compounds over positions (position-bucketed cos decays with
depth), so the head was never the main carrier. The implementation is
already per-32-element activation scaling (`q4_quant_row_q8k`: amax/127 per
32-block - the "Q8_K" name was conceptual), i.e. the current kernel *is*
the fine-grained arm; the residual error is inherent to per-32 int8.
Bench cost of nohead: +82 ms/fwd (head back on f32: 282.3 vs 32.9 phase ms)
for zero fidelity gain - pointless. **5d stays OFF; the only remaining
fidelity path is int16 hi/lo activations (two SDOT passes, ~1/128 the
error), queued as a follow-up with the TF harness as its gate.**

Kernel audit (same directive): no rounding/truncation/clamp/stride bugs -
`vcvtnq` round-nearest-even with saturation-safe ±127, `bs` exact f32,
group mapping `g=2j+half` matches `km_scale_min` order, int32 accumulators
cannot overflow (<=31·127·8/lane), and the unit tests verify nibble/stride
layouts empirically (int8 worst 4.2e-4). The magnitude is consistent with
the mechanism though: per-32 **amax** scaling on heavy-tailed activations
gives LSB ≈ amax/254 ≈ σ/16-σ/32 when a block has an outlier peak, and
the single-prompt 0.99912 was head-only (prefill runs `mm_worker`, 5d
only touches `matvec`) while TF compounds every site's noise through the
recurrent state. The unit-test outlier pass (1-in-64 elements at 8x)
quantifies it: int8 1.4e-3 vs int16 hi/lo 7.9e-6 - **178x**.

### Step 3: 4c lookahead staging + 4d cache arms (2026-12-17)

**4c - `FOLD8_IO_LOOKAHEAD=1` + `FOLD8_IO_THREADS=N` (default 1).** The
expert loop now submits expert k+1's three slices right after expert k's
serve resolves, so the O_DIRECT reads overlap expert k's matvecs; expert
k+1's serve only waits out the unfinished tail. AFIO_NBUFS 2->4 (3 in
flight + 1 spare), multi-worker afio with CAS-guarded direct-drop, and a
drain+sync fallback on any read error. Eviction-safety analysis: submit is
cache-free; insert happens on the main thread at consume time - before
that expert's matvec and after the previous one's; `matvec` never inserts;
afio workers never touch the cache or ec_stage - so no eviction can occur
mid-matvec. **Ghost-score parity fix**: the sync path's `expert_cache_
lookup()` miss bumps the prefetch ghost score (seeds re-insert admission);
the la path probes with non-mutating `contains()`, so it now mirrors the
bookkeeping with `expert_cache_touch()` on submit - first pass drifted
+16 misses/fwd without it, parity run: 129 vs base 126. Determinism:
LA text identical.

Two independent sessions, both regimes (tg16+warmup, t6, guarded):

| session/regime | base total/fwd | la total/fwd | ssd base -> la | decode |
|---|---:|---:|---:|---|
| fast (redo): base1 / la1 / la2 / la4 | 732.8 | 618.6 / **594.2** / 671.9 | 168.8 -> 30.3 / **19.6** / 30.3 | 1.36 -> 1.61 / **1.68** / 1.49 |
| slow (step3b): base3 / la2p | 1432.4 | 1088.7 | 192.2 -> 17.7 | 0.70 -> 0.92 |

Lookahead hides **88-91% of the exposed SSD wait** consistently; the
total/fwd win is -19% (fast) / -24% (slow). IO_THREADS: ssd exposure is
flat (~20-30 ms) across 1/2/4 once reads overlap compute - the 3-slice
burst already fits the compute window; la2 (threads=2) is the best total.
Thermal state of the 1.53 tok/s t6 reference: 46-48 C, big cores
1.4-1.8 GHz, SwapFree 28.9 MB - moderate, not throttled.

**Regime caveat**: `calc` (pure expert compute) swung ~2x between adjacent
arms in both sequences (402-463 vs 794-967) uncorrelated with clocks or
swap state (loadavg unreadable) - background memory pressure on a shared
device. All conclusions above are within-regime or cross-session
consistent signals only.

**4d(a) - `FOLD8_EC_NO_PF_INSERT=1` (prefill LRU-insert bypass): NEUTRAL**
- decode misses 122 vs 126/fwd, decode tok/s within noise (1.32 vs 1.36);
not worth the complexity, stays OFF.

**4d(b) - cache 512 -> 1024 MiB: strongest I/O arm, REJECTED for default.**
Misses 126 -> 58/fwd (hit 81.8%), ssd 192 -> 86, insert 62 -> 23, best
decode (1.49) and prefill (1.08) of its sequence - and the first pass's
swap collapse (SwapFree 136 kB) proved **environmental**: the clean rerun
held SwapFree 1.2-1.4 GB / MemAvailable 4.2 GB throughout. Still rejected
for the default per directive: +515 MB RSS on a phone whose MemAvailable
ranges 2.9-4.8 GB across sessions leaves too little margin for other
apps. la+c1024 combined is untested - candidate for the next cycle.

**c1024 + la2 (2026-12-18): the fastest measured config, stays opt-in.**
Two alternating pairs on the 4b-1 binary: misses 126 -> 58/fwd, hit rate
40.7% -> 71.4%, serve 130-161 -> 31-73 ms, ssd 18-37 -> 11-12, insert
110 -> 18-61; fwd 2006/1655 -> 1858/709 ms, decode 0.50/0.60 -> 0.54/1.41
tok/s (1024 won both pairs). RSS 2109 -> 2614 MB (+505). Memory in this
session was healthy in BOTH arms (MemAvailable 3.7-4.2 GB, SwapFree
1.5-2.2 GB after each run), unlike the earlier swap-collapse session -
but two runs are not "across runs", so it stays opt-in
(`FOLD8_EXPERT_CACHE_MB=1024 FOLD8_IO_LOOKAHEAD=1 FOLD8_IO_THREADS=2`).

### Step 4a: zero-copy expert cache + a latent afio ordering bug (2026-12-18)

**Implementation.** `FOLD8_EC_ZERO_COPY=1` (composes with la; zc replaces
the staging submit at the same two points): misses go
reserve -> `afio_submit_dst` (pread DIRECTLY into a 4K-aligned cache slot,
`head_pad = off & 4095`) -> commit. Zero copies, no `ec_stage`, no insert
memcpy. The entry is in_flight from reserve to commit and engine-pinned
across the serve->compute window, so eviction can never free a blob being
read or computed on; the EOF clamp in async_io keeps align4k(pad+len)
from reading past the file end.

**Latent bug found and fixed (affects la too, not just zc).**
`afio_wait` returned the lowest-seq *READY* slot. With 2 IO workers a
later read can finish first, so the three waits after a three-slice
submit could consume slots out of submit order - `q4_expert_wait_stage`
and `q4_zc_wait` both pair wait i with slice i. zc debug showed
`match=0` (returned buffer != expected slot) with short `got`. Since
`io_lookahead` was the shipping winner, the staging path had the same
hazard: a gate/up swap is silent (equal lengths), a down-slice reorder
is caught by `got < len` and falls back. Fix: `afio_wait` now blocks
until the lowest-seq *outstanding* slot is READY (strict submit order;
HELD slots never block). After the fix: 0 zc/zcw failures across 8 runs.

**A/B (4 alternating pairs, la2 vs la2+zc, tg16+warmup, t6, 512 MiB).**

| arm | fwd ms | serve | ssd | insert | calc | misses/fwd |
|---|---:|---:|---:|---:|---:|---:|
| la2 x4 | 264/427/390/401 | 39-54 | 19-24 | 18-31 | 178-297 | **126** |
| la2+zc x4 | 321/392/401/437 | **30-41** | 17-32 | **0.00** | 222-323 | **142** |

zc does exactly its job on the serve path - insert memcpy is gone
(0.00 ms) and serve drops ~15-20 ms - but it costs **+16 misses/fwd**
(hit rate 37.3% vs 40.7%): reserved slots stay pinned across compute, so
the next reserve's eviction cannot pick them and the replacement pattern
skews. Net per-fwd time is flat (pair deltas -56/+35/-11/-37 ms, mean
-17 ms) and decode tok/s is a wash (zc won 1 of 4 pairs). **Verdict: zc
stays opt-in (default OFF), la2 remains the winner; the afio FIFO fix is
kept.** The earlier "i=2 short-read edge" was this ordering bug, not the
EOF math. Follow-up audit found the +16-miss signature had a second,
fixable cause: `expert_cache_reserve` read the ghost admission credit
BEFORE recording the access's own bump, while the la path (touch ->
insert) reads it after, so every zc re-insertion seeded one hit lower.
Reordered to match la: zc misses 142 -> 127/fwd (la 125), hit rate 37.3
-> 40.6%, serve win intact - the miss penalty is now ~parity and zc's
serve win is free, pending a fast-regime re-A/B.

**4b-1 - merged gate+up dispatch: KEPT (dispatch count is the signal).**
`matvec_expert2` runs gate and up as one `pool_run` over a 2-job
`mv_batch` (global row space = concatenation; contiguous per-thread
splits map back to per-job rows, so the math is unchanged). Any job that
could take a non-CPU path (NPU/GPU/5c GEMM) keeps the original per-job
calls. Guarded A/B (3 alternating pairs, la2 config): expert pool
dispatches **1230 -> 910/fwd** (-26%, exactly 960->640 expert
dispatches), greedy n=16 text IDENTICAL. Wall time is inside the regime
noise (pair deltas -502/+150/-1197 ms; medians 1466 -> 964) - the
barrier saving is real but small next to the calc swings this device
shows. Further reduction (cross-expert hit-first batching) is 4b-2.

### Step 4c: expert-family SDOT - P5 floor, int16 hi/lo (2026-12-18)

Kernel floor first (standalone `tools/bench_iq1.c`, resident buffer,
2048x1408, 300 iters - removes regime/UFS ambiguity):

| kernel | ms/matvec | GOPS/s | max rel err |
|---|---:|---:|---:|
| engine-default (dequant+dot) | 8.06 | 0.36 | ref |
| fused scalar | 10.16 | 0.28 | - |
| fused NEON (float) | 3.42 | 0.84 | - |
| P5 int8 SDOT (`FOLD8_IQ1_INT8=1`) | 1.84 | 1.57 | 1.40 (vs NEON) |
| 4c i16 hi/lo (`FOLD8_IQ1_INT8=2`) | 1.95 | 1.48 | **1.1e-2** |

No int8 saturation anywhere: quantizer is bounded by |x|*127/amax <= 127
(+ vqmovn), ternary weights -> 32-block SDOT sum <= 4064 in exact int32;
IQ1_M/IQ2 grids are <= 8 so future int8 ports fit int8 exactly too.

TF fidelity (139 positions, `tools/tf_metrics.py`, base = 5c-only la2):

| arm | KL mean | NLL delta | cos mean/min | top-10 | argmax |
|---|---:|---:|---:|---:|---:|
| P5 int8 | 0.01743 | -0.0043 | 0.99589 / 0.9572 | 0.92 | 90.6% |
| 4c i16 hi/lo | **0.01105** | +0.0113 | **0.99736** / 0.9781 | **0.94** | **94.2%** |

i16 beats int8 on every distribution metric (and 5d int8's 0.0521 KL) at
6% more kernel time - the hi/lo split (x = dy*(128*xh + xl), delta term
exact f32) is nearly free. Both still fail the pre-set 0.9999-cos /
10/10 gate (argmax flips 6-9% of positions), so BOTH stay env-gated
(`FOLD8_IQ1_INT8=1|2`), default OFF.

End-to-end (la2, 512 MiB, t6, tg16+warmup; 3 complete alternating pairs
before the 12-min guard timeout): IQ1_S mv wall 25.0 -> 11.2 and 40.7 ->
11.0 ms/fwd in the healthy regime (matches the kernel ratio), degrading
with the session (pair-3 regime: 43.3 -> 68.3 - memory pressure dominates
both arms). Decode medians (base/la2+zc/i16): 0.78 / 0.86 / 0.90 tok/s
with a monotonic regime decline through the run - the i16 signal is real
in the kernel and in the healthy-regime mv table but end-to-end is under
the noise floor at this device's current state. Re-measure in a fast
regime before any default decision.

### 4b-2 hit-first batched dispatch (2026-12-18): implemented, bit-identical

`FOLD8_MOE_BATCH4B2` (default **ON** since the 4-pair verdict; `=0`
escapes to the sequential loop): classify the 8 routed experts into
cache hits and misses; hits compute in TWO pool_run batches (gate+up,
then down) over per-slot scratch (`b2_gate/up/hid/down[8][]`); the first
miss's slices submit before the hit batches so the read hides behind hit
compute; misses keep the sequential la pipeline. Each expert's down lands
in its own `b2_down[k]` slot and the reduce walks k=0..7 in exact router
order -> **bit-identical by construction, no fidelity gate needed**.
Falls back to the sequential loop when zc/no-la/single-thread/GPU-
resident/non-fused-NPU are active, a hit type is outside
IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS, or dims exceed the scratch caps. The
bitcheck earned its keep - first pass diverged on mixed hit/miss layers
and caught TWO real bugs: (1) the down batch wrote to `b2_down[h]`
(hit-slot index) while the reduce reads `b2_down[k]` (router index) -
identical only when hits form a router prefix, which is why the
all-hit/all-miss smoke tests passed; (2) batched IQ1_S downs must
quantize their hidden per-slot under `FOLD8_IQ1_INT8` like the
sequential `matvec()`/`mv_prep` does (per-slot `b2xq/b2xl/b2xsx/
b2xbs` scratch; shared scratch would race across the batch's 8
different x vectors). Final: bit-identical greedy n=24 across iq1
off/int8/i16, cache 8/512 MiB, cold AND warm (warm = hits concentrate
late, the pattern that exposed the index bug). Instrumentation parity:
the batch path never calls `expert_cache_lookup`, so the decode-only hit
counter now increments `TELEM_EXPERT_HITS` explicitly at classification
(otherwise the table reads 0 hits/fwd while the cache behaves normally).

**Verdict (4 alternating pairs, la2+512 MiB, t6, tg16+warmup):** batch
wins 3/4 (decode 1.05/1.43/1.34/0.98 vs 0.77/1.29/1.36/0.74); medians
decode 1.03 -> **1.20 tok/s**, fwd 1038 -> **849 ms**, calc 226 ->
**176 ms** (-22%); expert pool dispatches 910 -> 522/fwd. The serve
bucket rises slightly (86-98 -> 93-132 ms: a miss's read now overlaps
only other misses' compute when hits precede it, versus every preceding
expert in the sequential loop), but the calc win dominates. Default ON.

**Fix (2026-12-19, with the Tier-1 tier):** the original pass computed hit
experts from the **mapping pointers**, not the cache copies - a "hit" whose
mapped pages had been dropped (hot/T1 preload drops them by design) still
faulted from UFS, so the cache saved nothing on the batch path. Hits now
resolve to their T1/T2 copies at classification time (T2 blobs pinned across
the compute window; classification stays non-mutating, so a fallback keeps
the exact hit/miss/ghost bookkeeping). Greedy n=16 sky prompt: old binary,
new binary T1=0, and new binary T1=512 are **byte-identical**. See the
[Tier-1 section](optimization-2026-12-17-19.md#tier-1-rpcmem-hot-experts-the-npu-visible-cache-fold8_ec_t1_mb).
