# fold8-engine

A from-scratch C inference engine for the Galaxy Z Fold 8 Ultra in Termux, without root.

## Current state (2026-12-26)

This section is current. Everything below it is the project's history: useful for how things
were found out, but its defaults and speeds are often out of date.

| Model | On disk | Writing, tok/s | Pictures | Sound |
|---|---|---|---|---|
| Qwen4-35B-A3B | 21.3 GB | 20-25 (cool, 64 tokens), about 10 over 1,500 tokens | yes | as text |
| Gemma 4 E4B QAT | 4.2 GB | 16.4 plain / 29.1 code spec / 19.0 prose spec (warm ~55 C; up to 36 code cooler) | yes | yes, plus labels |
| Gemma 4 12B QAT | 6.7 GB | about 4.0 (does not fit; part is read from flash in every pass) | yes | yes, plus labels |
| Inkling 2 Mini | 9.0 GB | 6.0-7.0 with DSpark (warm ~55 C; 5-6 over 256 tokens) | yes | as text |
| Dory 2.0 4B | 2.7 GB | 14-19 cool, 10.6-10.8 warm at 2 loops (prefill 25.2 tok/s warm at T=128) | no | as text |

    make
    ./fold8 -m MODEL.gguf --chat                     # /image FILE, /audio FILE, /reset, /exit
    ./fold8 -m MODEL.gguf -p "..." --image a.jpg --audio b.mp3
    ./fold8 -m QWEN4.gguf --engram ENGRAM.gguf --serve   # OpenAI, Anthropic, Ollama formats; Qwen4 only

- **Pictures** need the model's `mmproj-*.gguf` next to it (or `--mmproj`). `--image-tokens` trades detail for time.
- **Sound** needs `whisper-*.gguf` and `ast-*.gguf` in a `hearing` folder next to the model folders
  (or `--whisper`, `--sounds`). Gemma 4 takes in the recording itself and only uses the sound labels.
  WAV, MP3 and FLAC are read directly, other formats through ffmpeg.
- **Gemma 4** uses the `mtp-*.gguf` draft model when it is next to the model. `--no-mtp-spec` turns it off.
- **Dory** runs 2 loops by default (`--loops 1` to `4`). On 40 short questions 1 loop got 28 right, 2, 3 and 4 loops 35 each.
- Encoders run on the CPU's matrix unit (SME, about 1000 GMAC/s). They are loaded before the
  language model and closed again; both at once have used up the phone's memory.
- Reading a Qwen4 prompt on the NPU and on the CPU rounds differently, so the wording can differ.
  Each path repeats exactly. A copy of the program outside this folder cannot load the NPU library.

Sources: `src/qwen4.c`, `src/gemma.c`, `src/ink2.c`, `src/dory.c` (models), `src/rt.h`, `src/pack8.h`,
`src/xpack.h`, `src/cols.h` (shared math and weight layouts), `src/enc.h`, `src/vision.c`,
`src/audio.c`, `src/gemma_enc.c`, `src/media.c` (pictures and sound), `src/server.c`.

---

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
  ([details](#tier-1-rpcmem-hot-experts-the-npu-visible-cache-fold8_ec_t1_mb)).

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
[Tier-1 section](#tier-1-rpcmem-hot-experts-the-npu-visible-cache-fold8_ec_t1_mb).

---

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

### Prefill expert loading: cross-layer prefetch, demand reads off the critical path, batch 512 (2026-12-20)

With SME making the prefill matmuls fast, cold expert reads became the wall:
a cold pp256 reads 3.5 GB (125.5 distinct experts per layer at T=256, 133.6 at
T=512, 138.8 at T=1024; ~0.8 MiB each) and blocked 1.37 s. Everything below
needs the expert cache (`FOLD8_EXPERT_CACHE_MB`, the recommended 2048). Output
stays bit-identical: the md5 of the tf_ref 24-token greedy run matches with
every feature on or off.

**Cross-layer pre-gating (`FOLD8_XPF=1`, default).** After layer *il* has
gathered its experts, it applies layer *il+1*'s router (f16 SME matmul) to its
own MoE input *x*. The residual stream changes slowly, so this predicts the
next layer's routing well. It takes the top-K experts per token
(K = 6 up to T=64, rising linearly to 16 at T=128; `FOLD8_XPF_K` forces a
fixed K) and keeps those voted for by at least `FOLD8_XPF_MINCNT`·T/512
tokens (8). Most-voted first, it reserves zero-copy cache slots
(`expert_cache_reserve`, pinned while in flight), then O_DIRECT `pread`s run
into those slots on a small thread pool (`src/prefetch.c`,
`FOLD8_XPF_THREADS`, 8). Layer *il+1* commits all of them before its first
lookup. Applies when T >= `FOLD8_XPF_MIN_T` (4), which leaves MTP verify
(T=2/3) unchanged.

**Demand misses via the same queue (`FOLD8_XPF_DEMAND=1`).** Experts still
missing are all submitted at once. The layer computes its cached experts while
they arrive, then waits, commits and computes the cold ones in groups. This
replaced the old 10-expert afio window.

**Batch 512 (`FOLD8_Q4_PREFILL_B`, was 256).** This gives fewer layer passes
per token, so fewer expert reads. RSS goes from 3.82 to 3.95 GB. Batch 1024
would be faster again at pp1024 (69.8 vs 53.3 tok/s) but needs 4.23 GB RSS,
so it stays opt-in.

| pp, cache 2 GB, cold | before | after |
|---|---:|---:|
| pp256 (XPF off → K16 + demand) | 56.5 / 57.1 tok/s, blocked 1.37 s | **68.1 / 67.6**, blocked 0.08 s |
| pp512 (XPF off, B256 → XPF, B512) | 51.3 | **77.9** |
| pp512, hot-list preload (XPF off → on) | 70.1 / 72.4, blocked 0.82–0.94 s | **87.5 / 81.5**, blocked 0.00 s |
| pp512, prefetch disabled vs on (demand only) | 67.2, blocked 1.73 s | 83.3, blocked 0.09 s |

The 1 GB cache is as fast at pp512 (85.7 tok/s, blocked 0.09 s). pp1536
(3 batches) blocks 0.22 s in total. Decode right after prefill is unchanged
(8–9.5 tok/s in tg16, noise).

**Short prompts are I/O-bound.** At T <= 64 one layer's compute is shorter
than reading a K=16 over-prediction: pp32 fetched 108 experts per layer for
71 used, 3.6 GB against 2.0 GB demand-only, and the wait moved from "blocked"
to "commit wait" at the same speed. Smaller K plus queue depth 8 fixes it.
pp128 is compute-covered again (K=8 / 12 / 16 → 47.0 / 53.1 / 57.4 tok/s;
XPF off 42.5), hence the ramp. Alternating A/Bs against K=16 with 4 threads,
cold, 2 GB cache:

| prompt | K=16, 4 threads, MIN_T 16 | adaptive K, 8 threads, MIN_T 4 |
|---|---:|---:|
| pp4 (2 pairs) | 6.87 / 6.84 tok/s | **11.30 / 10.15** |
| pp8 (prefetch off → on, 3 pairs) | 11.18 / 9.56 / 10.87 | **15.70 / 15.20 / 13.93** |
| pp16 (1 pair) | 11.55 | **22.58** |
| pp32 (3 pairs) | 18.15 / 16.26 / 17.19 | **27.10 / 31.56 / 30.21** |
| pp64 (3 pairs) | 29.96 / 29.57 / 28.72 | **41.84 / 46.08 / 42.33** |
| pp512 (4 vs 8 threads, K=16 in both, 2 pairs) | 88.10 / 88.42 | 87.67 / 89.82 |
| pp32 + hot-list preload, all short-prompt changes (1 pair) | 18.86, commit wait 0.52 s | **38.82**, 0.04 s |

Two follow-ups for the I/O-bound regime:

- *Early issue* (`FOLD8_XPF_EARLY_MAX_T`, 96). For T <= 96, layer *il+1*'s
  prefetch is queued right after layer *il*'s demand reads are submitted,
  not after they finish. The queue is FIFO, so the demand reads still go
  first, and the readers never idle while the layer computes. pp32
  29.8 / 28.5 / 28.9 → 30.3 / 30.8 / 35.1 tok/s; pp64 39.8 / 46.7 →
  44.0 / 49.1; pp128 unchanged. At pp512 it cost 4% (prefetch matmul ahead of
  the hot compute), hence the limit.
- *Layer-0 prefetch* (`FOLD8_XPF_L0`, 1). Layer 0 has no previous layer, so
  its router is applied to the raw token embeddings right after embedding,
  overlapping layer 0's attention. At pp32 it gives about 40 more layer-0
  hits out of 71 (53% of issued used): blocked 0.07 → 0.04 s, 24.8 → 26.9
  tok/s in one pair.

UFS throughput by request size (tools/ufs_probe, O_DIRECT random, QD8):
256 KB 3.2 GB/s, 512 KB 3.3, 1 MB 3.66, 2 MB 3.95. Expert slices are 0.2–0.3
MB. Merging adjacent experts into one read would help little where it
matters: at pp32 about 71 of 256 experts per layer are needed, so a neighbor
is also wanted only ~28% of the time, and most merged reads would be around
0.5 MB (~3%). Not done.

**Predictor recall (K sweep, pp256).** Cached experts at use time, out of
125.5 distinct: K=8 → 94.7, K=12 → 106.2, K=16 → 112.2, K=24 → 117.7. The
share of prefetched experts that get used falls as K grows: 84 / 77 / 73 / 66%.
The vote threshold cuts the waste without slowing anything, because the demand
path absorbs the skipped experts (pp512, cold):

| `FOLD8_XPF_MINCNT` | prefetched | used | demand-read | blocked | tok/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 6442 | 74% | 368 MiB | 0.09 s | 83.3 |
| 4 | 4936 | 82% | 878 MiB | 0.07 s | 83.7 |
| **8 (default)** | 4176 | 85% | 1250 MiB | 0.07 s | 86.3 |
| 16 | 3286 | 88% | 1706 MiB | 0.12 s | 83.7 |

At 8, total reads fall about 0.9 GB per pp512 (5.5 → 4.6 GB): less UFS power
for the same speed.

**Bookkeeping on the main thread.** Once I/O overlapped, per-layer CPU
overhead was what remained (pp512):

- *Eviction candidates* (`src/expert_cache.c`): eviction pops from a list of
  the 64 lowest (score, last_used) entries, validated on pop and rescanned
  only when it runs out. It used to do a full table scan per eviction.
  reserve/submit 0.57 → 0.27 s. Cache statistics are unchanged on the
  test_expert_cache workload.
- *Page arena for cache blobs.* Expert sizes vary 0.70–0.87 MiB across
  layers (IQ1_S / IQ1_M / IQ2_XXS mix), so the exact-size free list missed.
  Each eviction was then a `munmap` and each reserve an `mmap`, about 80 µs
  each, waiting on `mmap_lock` behind the prefetch threads' O_DIRECT
  `get_user_pages`. Blobs now come from one anonymous mapping of
  budget + 128 MiB (`FOLD8_EC_ARENA_SLACK_MB`), with a bitmap of 16 KiB units
  and next-fit search. After a failed scan, the arena is skipped until two
  blobs' worth has been freed, and the allocation falls back to malloc.
  Reserve 0.42 → 0.06 s. `FOLD8_EC_ARENA=0` disables it. In a 3-round A/B the
  wall-clock gain was within noise (81.5 vs 80.9 tok/s). (A first try used
  fixed-size slab slots: 1 GB more RSS, because freed slots stay resident.)
- *Parallel routing.* The batched router softmax + top-k runs over tokens on
  the pool, with hot-use counts updated serially afterwards (bit-identical):
  route 0.17 → 0.11 s, of which 0.08 s is the f32 router matmul.
- *NEON transposes in the f32 SME packer*: router 0.08 s.

Routed overhead per pp512 went from about 0.75 s to 0.42 s (route 0.11,
xpf-issue 0.15, sme-pack 0.07, accum 0.05).

**Fused dequant into SME f16 panels (`FOLD8_SME_FUSED=1`).** For IQ1_S and
IQ2_XXS, `q4_pack16_f16` (`src/quant.c`) writes the `[K/2][16]` f16-pair
panel directly. It skips the f32 row buffer and the max pass. The
power-of-two row scale comes from a bound on the block scales, and the scale
is folded into the block multiplier. Power-of-2 scaling commutes with f32
rounding, so values equal the old path's up to an exact power of 2, and the
SME results are bit-identical (`tools/test_pack16.c`: 1.6 M values, 0
mismatches). The gain is small: dequant+pack thread-time 5.25 → 4.60 s of
13 s in `sme_rows`, because the LUT dequant itself (about 1 weight per cycle
per thread) dominates, not the f32 round trip.

**Combined A/B (pp512, cold, 2 GB, 3 alternating rounds at 41.5 °C):**
threshold 8 + arena + fused packing against threshold 1, no arena, unfused.
Parallel routing is in both arms. The new defaults win every pair:
87.0 / 89.8 / 91.4 vs 73.7 / 83.2 / 86.2 tok/s (mean **89.4 vs 81.0**, +10%).

**Where pp512 time goes now** (cold, 2 GB, about 6.0–6.4 s, 80–86 tok/s):
GDN 1.7 s, HC mix 1.1 s, QSA attention 0.9 s, MoE 2.5 s (routed gate+up 1.0,
down 0.4). Expert I/O is hidden in every regime measured: cold, hot-preloaded,
1 GB cache, and multi-batch pp1536. The remaining prefill cost is compute and
thermal drift (the phone sits at 41–44 °C; A/Bs gate at 41.5 °C).

| knob | default | meaning |
|---|---|---|
| `FOLD8_XPF` | 1 | cross-layer expert prefetch (needs the expert cache) |
| `FOLD8_XPF_K` | adaptive | predicted experts per token (6 for T <= 64, up to 16 at T >= 128) |
| `FOLD8_XPF_MINCNT` | 8 | minimum votes, scaled to T=512 |
| `FOLD8_XPF_THREADS` | 8 | O_DIRECT reader threads (queue depth) |
| `FOLD8_XPF_MIN_T` | 4 | minimum batch size for prefetch |
| `FOLD8_XPF_DEMAND` | 1 | demand misses through the prefetch queue |
| `FOLD8_XPF_EARLY_MAX_T` | 96 | queue the next layer's prefetch before this layer's demand wait |
| `FOLD8_XPF_L0` | 1 | layer-0 prefetch from the token embeddings |
| `FOLD8_Q4_PREFILL_B` | 512 | prefill batch |
| `FOLD8_EC_ARENA` / `_SLACK_MB` | 1 / 128 | page arena for cache blobs |
| `FOLD8_SME_FUSED` | 1 | fused IQ1_S / IQ2_XXS → f16 panel packing |
| `FOLD8_SMR_PROF` | 0 | with `FOLD8_PF_PROF`, dequant / pack / GEMM thread-time |
| `FOLD8_MTP_HEAD2` | 1 | both verify rows' heads in one T=2 matmul (2026-12-21) |
| `FOLD8_EXPERT_CACHE_MB` | 2048 | expert weight cache in MB (0 = off) |
| `FOLD8_DENSE_BATCH` / `FOLD8_Q8_DYN` / `FOLD8_DYN_CHUNK_MAX` | 1 / 1 / 1024 | dense dispatch batching / Q8_0 dynamic chunks / chunk cap |
| `FOLD8_SH_BATCH` | 1 | fold the shared expert into the hit-expert MoE batches |

### Decode: IQ1_M experts on the SMMLA hl kernel; profiling from Termux (2026-12-20)

Profiling: `simpleperf record` works from the Termux uid once `security.perf_harden=0`
is set over adb (resets at reboot) **and** `-m 1024` is passed: that makes simpleperf's
wanted mlock limit equal the kernel's current `perf_event_mlock_kb` (32800 = 1025 pages x
4 KB x 8 CPUs), so it skips the `debug.perf_event_*` property step that fails for app uids.
Example: `simpleperf record -m 1024 -e cpu-cycles -f 2000 -p <pid> --duration 8`.
(Raw `perf_event_open` from Termux is blocked by SELinux; only simpleperf is allowed.)

The first sustained-decode profile showed 13% of cycles in `q4_dequant_row` + `q4_dot_row`:
the 8 IQ1_M gate/up layers had no fast kernel. `q4_dot_2row_iq1_m_hl` folds IQ1_M's
+-1/8 per-8 delta into the weights (8*grid +- 1, exact int8) and scales by dl/8, so it reuses
the IQ1_S hl activation layout and shares the decode quantization pass with IQ1_S jobs.
Teacher-forced vs the old path: KL 0.00000, argmax 100%; tf_ref md5 unchanged.
Sustained decode (200 tok, cooled start, 3 pairs): 7.50 -> 8.42 tok/s (+12%).
`FOLD8_IQ1M_HL=0` restores the fallback. tools/test_iq1m_hl checks it against f32.

Profile after (cycles): q4_dot_2row_kq8_hl 37%, pool worker spin 15%, iq2_xxs 13%,
iq1_s 10%, iq1_m 6%, q8_2row_hl 4%.

### GPU re-check against the current CPU path (2026-12-20)

Measured after the CPU decode work (hl kernels, expert cache, IQ1_M kernel):

- `--gpu` (attention/SSM/router/PLE/head offload): decode 9.80 -> 5.78 tok/s (64 tok),
  output identical. Every offloaded matvec is a synchronous round trip with a
  ~0.19 ms floor (`tools/gpu/gpu_rt_bench.c`: 0.19 ms at 0.3 MB, 0.27 ms at 9.4 MB,
  58 GB/s only at 151 MB); ~250 per token replace the CPU's batched matvecs.
- `FOLD8_GPU_HEAD_ONLY=1` (new): only the 286 MB head on the GPU. Head 6.4 ms on
  either side; decode neutral (9.44 vs 9.74, trace run).
- Zero-copy experts (`tools/gpu/zc_bench.c`): `CL_MEM_USE_HOST_PTR` over an mmap
  arena is **not** zero-copy on this driver (1 GiB snapshot copy, CPU writes
  invisible). A driver-allocated `CL_MEM_ALLOC_HOST_PTR` buffer kept mapped is:
  CPU writes are visible to later kernels, 44 ms to create 1 GiB.
  Multi-expert IQ1_S gate+up kernel (silu*up fused, 4 variants): best 0.32 ms
  device / 0.41 ms host-mapped per 8 experts (~52 G weights/s, codebook gather
  and x traffic bound), i.e. about one throttled 6-thread CPU.
- Interference: a ~30%-duty background GPU expert load lowers CPU decode
  9.38 -> 8.47 tok/s (3 pairs, 200 tok): shared LPDDR and one skin-temperature
  budget. Each enqueue also costs ~70 us of host CPU.

Conclusion: a CPU+GPU split of routed experts could at best save part of the
~19 ms/token of gate+up work, minus ~5-10% interference, sync latency and
enqueue cost - an estimated low single-digit gain for a large change (arena from
OpenCL, GPU kernels for IQ1_S/IQ1_M/IQ2_XXS/Q4_K, async join). Not pursued for
now. The NPU path is further behind (0.38 ms/FastRPC call, no HMX-capable
compiler here, batched HVX 1.6-2x slower than CPU at expert shapes) and shares
the same thermal budget.

### Pool waits on WFE (2026-12-20)

Workers (waiting on `gen`) and the caller (waiting on `ndone`) now park with
`ldaxr` + `wfe` for up to `FOLD8_POOL_SPIN_US` (default 150 us, timed with
`cntvct_el0`) before the futex sleep; a store to the watched line wakes them
as fast as a load spin. `FOLD8_POOL_WFE=0` restores the load/yield spin.
Output identical (tf_ref md5, also with `--mtp-spec`). Sustained decode
(3 pairs, 200 tok): 8.54 -> 8.79 tok/s mean, pairs -5% / +1% / +15%, i.e.
within thermal noise. simpleperf over 8 s of decode: instructions 229 G ->
185 G (-19%, the spin loop), but cpu-cycles do not drop - the PMU cycle
counter keeps counting in WFE on these cores - so the power saving can't be
shown from counters, and "worker" stays at 17-21% of sampled cycles. That
share is the real signal: workers wait a lot (serial sections / imbalance).

### MTP: sustained numbers, confidence calibration, adaptive two-token drafts (2026-12-20)
Sustained decode (200 tok, cooled start, 2 GB cache + hot list): one-draft
`--mtp-spec` 12.42 / 10.09 tok/s vs plain 11.13 / 9.71 (+12% / +4%), output
identical, acceptance 81.8% (1.82 tokens per cycle). Cycle = draft ~8-10 ms +
2-token verify ~120-150 ms (~1.33x a plain forward). Running the T=2 verify as
two decode matvecs instead (`FOLD8_MM_SEQ_T=2`) is slower: verify 119 -> 145 ms.

Draft confidence is well calibrated (`FOLD8_MTP_CONF=1` logs it; 452 cycles over
4 prompts): softmax top-p >= 0.97 on 46% of cycles, accepted 98%; 0.9-0.97 93%;
< 0.4 accepted 17-33%. Skipping low-confidence drafts (plain forward instead of
verify) would gain < 1% (cost model on that data), so it is not implemented.

Adaptive second draft (`FOLD8_MTP_K2=<p1>`, `FOLD8_MTP_K2_P2=<p2>`, default
off): when the first draft's p >= p1, chain a second MTP draft from the MTP
layer's own output h; if its p >= p2, verify `[next, x1, x2]` as one T=3 batch.
The verify checkpoints GDN/conv/PLE state after rows 0 and 1
(`spec_ck_rows`), so a reject at row 1 restores the post-row-1 state, PLE
context and the row-1 residual as draft h. Chained second drafts are also
calibrated: p2 >= 0.97 accepted 93%, 0.7-0.97 ~70%, < 0.7 ~25-30%.
Exactness: the first version diverged from plain greedy after ~60 tokens
(near-tie flips, e.g. "molecules" vs "particles"): the F32 router matmul took
the batched path at T=3 while T<=2 runs per-token matvecs. Extending that rule
to T<=3 restores byte-identical output (4 prompts x 200 tok, plus forced
two-draft on every cycle).
Speed: a T=3 verify costs ~204 ms vs ~152 for T=2 (+52 ms; each row brings its
own experts), plus ~7 ms second draft and ~6 ms row-1 head - ~65 ms for ~0.85
extra tokens vs ~88 ms per token now. A/B pairs (0.9/0.9): +2% / -2%; (0.8/0.7):
-4% / -18%. Break-even on this phone; kept opt-in.

Re-measured 2026-12-21 (after the decode kernel work, `--mtp-spec` baseline
13.98 / 13.68, mean 13.83): K2 0.9/0.9 gave 14.70 / 13.88 (mean 14.29, +3.3%),
both pairs positive, output identical, 76.8% acceptance over 95 cycles
(2.1 tokens/cycle vs 1.82). Still marginal - one block - so it stays opt-in.

### MTP re-measured after the decode kernel work; verify head2 default (2026-12-21)

After dense batching, dynamic chunks, the paired scale decode, the shared
expert fold, the IQ1_M LUT and the chunk cap, one-draft MTP is again clearly
ahead: plain 10.44 / 10.17 (mean 10.31) vs `--mtp-spec` 11.95 / 12.01
(mean 11.98) tok/s, **+16%**, acceptance 81.8%, all md5 `b28e7a46`.

`FOLD8_MTP_HEAD2` (both verify rows' output heads in one T=2 matmul, so the
286 MB head streams once instead of twice) is now **default on**: A/B with
both arms on `--mtp-spec`: off 11.48 / 12.11 (mean 11.80) vs on 12.28 / 12.30
(mean 12.29) tok/s, +4.2%, verify 149.1/141.2 -> 138.7/136.5 ms per cycle,
both pairs positive, output identical. It had been judged neutral before the
head became faster.

Pool spin: `FOLD8_POOL_SPIN_US=40` vs 150 was neutral-to-negative
(11.60 / 11.84 vs 11.90 / 11.88), so the 150 us default stays.

Thread count with MTP (round-robin and pair blocks, all md5-identical): `-t 8`
beat `-t 6` in one 200-token block (+15.7%) but lost the next round-robin
(t7 14.47, t6 14.21, t8 13.26 mean of 3 rounds at 120 tok), and `-t 6` vs
`-t 7` came out even (12.31 vs 12.28). `-t 5` is clearly worse than `-t 6`
(11.63 vs 13.12). So 6-8 threads are all within thermal noise of each other;
`-t 6` stays the documented setting and the compiled default is unchanged.
A 4 GB expert cache in MTP mode was not faster in its first pair (10.26 vs
12.30 at `-t 7`; second pair cancelled), consistent with the cache-size
results below; 2 GB stays.

Final check: the 200-token sky run with `--mtp-spec` md5 is `b28e7a46...`,
identical to plain greedy.

**Defaults now encode this configuration** (2026-12-21): MTP speculative decode
is on by default when it applies (greedy, `rep_pen == 1`; `--no-mtp-spec`
disables it), the expert cache defaults to 2048 MB (`FOLD8_EXPERT_CACHE_MB=0`
disables it), and the thread default is min(available CPUs, 6). A bare
`./fold8 -m ... --engram ... -p ... -n 200 -c 400 --temp 0` reproduces the
reference output `b28e7a46...` at the best measured speed.

### Cache probe fusion (2026-12-21)

`expert_cache_lookup_pin()` and `expert_cache_peek_pin()` fuse the resident
lookup/peek with the lifetime pin in the batched MoE and wait-insert paths.
They remove a hash-table probe without changing hit/miss, ghost, recency, or
pin accounting. The cache unit tests pass, and all greedy gates remain exact:
`tf_ref` n=24 `709cb7c12ef20e2d2355f414b59814ce`, sky n=200
`b28e7a466b44ea9895a2b40f96f9c335`, and sky n=64
`04a397cb2e31d8dda3faa1bcc8403f14`.

Two blocks of three cooled alternating pairs gave no consistent wall-clock
verdict (base/fused decode tok/s): block 1 14.02/13.83/14.12 versus
13.75/14.58/13.09; block 2 12.09/12.98/12.21 versus 14.02/13.65/13.16. All
runs had identical cache counters and md5 `b28e7a46...`; the thermal regime
shifted between blocks. An isolated probe benchmark measured about 2.2 ns
saved per fused operation, so the change is retained as a low-risk overhead
reduction, not claimed as an end-to-end speedup.

### Streaming cache insertion: measured, reverted (2026-12-21)

`FOLD8_EC_STREAM_INSERT=1` was an opt-in experiment that reserved a cache
blob before the three expert reads and copied each slice as it completed,
rather than waiting for all three and doing one insertion copy.  The
semantic audit covered abort/read-failure cleanup, eviction and pinning; the
prototype was removed after measurement rather than left as an unproven
path.  The default wait-all/insert implementation is unchanged, and the
restored binary is byte-identical to `fold8.pre_signal`.

Four cooled alternating pairs used the same binary and changed only the
switch.  Frequency caps were equal within every pair; all eight outputs had
md5 `b28e7a466b44ea9895a2b40f96f9c335`, and every arm had identical cache
counters (`hits=46816`, `misses=11343`, `evictions=12165`,
`insertions=15022`).  Base/new decode rates were 12.09/12.46,
13.14/12.56, 13.16/13.95, and 14.03/13.63 tok/s: the pairs split evenly and
the pooled means were effectively tied (about 13.11 vs 13.15 tok/s).
Matched no-MTP profiles also tied in the serve path (legacy 9.08 ms SSD +
1.34 ms insert; streaming 9.20 ms + 1.19 ms), with identical cache counters.
No reliable end-to-end win was established, so `FOLD8_EC_STREAM_INSERT`
and its temporary cache APIs/tests are not retained.

### IQ1/IQ2 lookup repacks: measured, not retained (2026-12-21)

Two alternative grid lookups were benchmarked against the current SMMLA
kernels. Neither changed the engine:

- `tools/bench_tern.c` repacks IQ1_S's ternary grid into direct 2-bit codes,
  removing grid gathers. It is bit-exact and 34.43 vs 31.92 Gw/s in isolation
  (1.08x), but each 256-element superblock grows from 50 to 82 bytes (+64%).
  The benchmark covers the single-token kernel, not the multi-token path used
  by default MTP, so the storage increase is not justified without an
  end-to-end win.
- `tools/bench_iq2_signlut.c` precomputes the signed IQ2_XXS grid for every
  sign mask. It is also bit-exact, but 19.34 vs 24.81 Gw/s (0.78x): the 256 KiB
  table loses to the small L1-resident grid and sign tables.

### Pool placement diagnostics off by default (2026-12-21)

`src/pool.c` previously called `SYS_getcpu` after every participant at every
pool dispatch, solely for migration diagnostics. Those calls are now gated by
`FOLD8_POOL_DIAG=1` (default off). `FOLD8_Q4_TRACE=1` still enables the diagnostics for compatibility with
existing traces; an explicit `FOLD8_POOL_DIAG=0` overrides it. The switch is
read when each pool is created.
`tools/test_pool.c` passes dispatch correctness in default-off, explicit-off,
explicit-on, and trace-enabled modes.

Four cooled alternating pairs used one binary and changed only the diagnostic
switch. Base/off versus on decode rates were 11.54/12.57, 13.28/12.54,
13.34/12.83, and 13.05/13.95 tok/s; the numerical pooled means were 12.80 and
12.97 tok/s. The pairs split evenly, and frequency caps were equal only in
pairs 1 and 4 (the on runs ended at higher caps in pairs 2 and 3), so this is
not evidence of a speedup. All eight outputs had md5
`b28e7a466b44ea9895a2b40f96f9c335`. The default-off change is retained as
removal of avoidable hot-path syscalls, not as a claimed end-to-end win.
After the final rebuild, `tf_ref` n=24, sky n=200, and sky n=64 passed with
md5s `709cb7c12ef20e2d2355f414b59814ce`,
`b28e7a466b44ea9895a2b40f96f9c335`, and
`04a397cb2e31d8dda3faa1bcc8403f14`, respectively.

### Expert-interleaved repack (Basalt-style): measured, no I/O win (2026-12-21)

Basalt (Blackwell CUDA engine) ships models as one `.basalt` file packed for
its kernels. The transferable part for this engine would be a repack that
stores each expert's gate|up|down contiguously. In this GGUF the gate and up
whole tensors are separate (same-expert gate/up slices are not adjacent), and
down lives gigabytes away. `tools/bench_expert_io.c` measures
the I/O side with the real per-expert sizes (IQ1_S gate/up 200 KiB each,
IQ2_XXS down 264 KiB), page cache dropped between rounds so every round hits
UFS, alternating scattered (3 preads) vs packed (1 pread) order:

| layout | QD1 | QD4 |
|---|---|---|
| packed, unaligned stride | 0.88x | 0.71x |
| packed, 4 KiB-aligned stride | 0.97x | 0.79x |

Interleaving is at best parity (QD1) and clearly worse at queue depth 4 -
the UFS extracts more from several medium requests than from one large one -
while the bytes read are identical either way. A repack cannot reduce bytes
(the real bottleneck), so this concept does not transfer. NVFP4-style 4-bit
float packing does not transfer either: this SoC has no NVFP4 ALU (the wide
SIMD is int8 SMMLA + fp16/bf16), and at ~4.5 bpw it is ~2.5x the current
IQ1_S/IQ1_M bytes on a bandwidth-bound device. What already works here is
the load-time equivalent: the hot-expert arena holds weights in the exact
SMMLA layout and the IQ1_M grid LUT is precomputed.

### Expert read coalescing audit (2026-12-21)

A metadata audit of the real GGUF found whole gate tensors preceding whole up
tensors, not per-expert `gate[e]|up[e]` interleaving. For layer 0 the same-expert
up/gate offset is 52,428,800 bytes while each slice is 204,800 bytes. Thus the
three-read gate/up/down staging and zero-copy paths cannot be coalesced safely
without an explicit adjacency check and a per-request layout; no such change was
made. The cold-SSD packed-chunk sweep (1/2/4/8 chunks at QD1/QD4, one and four
threads) was inconclusive, ranging from 0.87x to 1.15x across alternating
runs, so the existing scattered-read layout remains unchanged.

### KV cache q4: evaluated, not worth it at supported contexts (2026-12-21)

The model has 10 full-attention layers (`recurrent_layers`: every 4th layer),
2 KV heads and head_dim 256, so decode reads 40 KB of f32 K+V per position
per token: ~16 MB/token at 400 ctx (~1% of decode) and ~82 MB/token at the
2048 ctx cap (~3%, bandwidth and dot compute agree). A q4 KV cache would cut
that 4x - at most 2-3% in the best case at maximum context, ~0.5% at the
benchmarked context - while making output lossy (no bit-exact gate applies)
and adding a quantized attention path. It is below this phone's thermal
noise, so it is not implemented; `src/kv_cache.c` (standalone int8 K/V cache,
engine integration pending) is where a q4 code type would be added if a
long-context mode ever needs it. Int8 KV (what Basalt configs use) has the
same ceiling - it buys VRAM on big-context GPUs, not speed here.

### Weight format choice on this hardware: measured, already optimal (2026-12-21)

Single-core kernel rates on this CPU (tools/bench_hl, bench_iq1, bench_kq8):

| format | kernel | rate |
|---|---|---|
| Q4_K | SMMLA hl (engine) | 29.1 GB/s ≈ 51.5 G weights/s |
| Q5_K | SMMLA hl (engine) | 23.6 GB/s |
| IQ1_S | SMMLA hl gather | 27.3 G weights/s ≈ 5.3 GB/s |
| KQ8 int16 | engine | 24.7 GB/s |

The wide SIMD is int8 SMMLA, and every format in the model is already
consumed that way. What differs is bits per weight: IQ1_S experts process
weights at ~53% of Q4_K's rate but read 2.9x fewer bytes. A decode token
touches ~1.0 G expert weights: ~37 ms as IQ1_S from ~1.0 GB of expert bytes,
vs ~20 ms as Q4_K from ~2.9 GB - and the extra 1.9 GB/token through
UFS/page-cache costs far more than the 17 ms saved. Dense tensors are the
opposite case (read once per token, RAM-resident): Q4_K/Q5_K at
23-29 GB/s are the fastest per byte, Q8_0 covers small precision-critical
tensors, F32 the router. So there is no repack to a "better" format: the
current mix (lowest-bit SMMLA-consumable codebooks for experts, Q4_K/Q5_K
for the dense spine) is the measured optimum, and the only repack that
helps is layout-level - which the hot-expert arena already does.

### Expert cache 2 / 4 / 6 GB (2026-12-20)

Sustained decode (200 tok, cooled start, same hot list, output identical, no
kills): 2048 MB 11.28 / 9.64 tok/s (hit 86.0%); 4096 MB 10.25 (hit 95.0%);
6144 MB 10.18 / 9.01 (hit 95.1%). With the page arena the larger caches now
run (4 GB failed on 2026-12-18), but +9 points of hit rate buy no speed: the
remaining misses are fanned out at QD>=4 and overlapped with compute, and the
skin-temperature cap sets the pace. 4 and 6 GB tie because a 200-token run
never fills more than ~4 GB. Default recommendation stays 2048 MB.

### Decode dispatch batching, dynamic chunks, paired scale decode (2026-12-21)

Sustained decode (sky prompt, 200 tok, -t 6, 2 GiB cache + hot list,
cooled-uncapped alternating pairs unless noted; all outputs md5 `b28e7a46`):

- **Dense matvec batching** (`FOLD8_DENSE_BATCH=1`, default on): independent
  dense projections over the same input vector (gate+up pairs, PLE key/value,
  GDN/QSA projection bundles) share one pool dispatch (`pool_run_mvb`), cutting
  barrier and wakeup overhead. Q8_0 jobs share one quantized x (`q4_quant_row_
  q8k_hl`) when `FOLD8_Q8_SDOT=2`. `matvec_gpu_batch` only batches jobs with
  identical `x`/`n_in`; anything else falls back per job.
- **Q8_0 dynamic row chunks** (`FOLD8_Q8_DYN=1`, default on): `q8_0_matvec_hl`
  assigns even row chunks via an atomic counter so the fast prime cores take
  more rows. Row math is unchanged, so output is bit-identical.
- **Dynamic chunk cap on huge matvecs** (`FOLD8_DYN_CHUNK_MAX`, default 1024
  rows; `0` restores uncapped `n_out/(threads*8)` chunks): without the cap the
  248,320-row output head produced ~5,173-row chunks (48 chunks total, coarse
  fast/slow tail); capping to 1024 gives enough work-stealing chunks to hide
  core speed differences on the head and large dense projections. A/B
  (`FOLD8_DYN_CHUNK_MAX` 0 vs 1024, 2 alternating pairs): base 9.50 / 9.75
  (mean 9.63) vs capped 10.30 / 9.98 (mean 10.14) tok/s, +5.4%; all md5
  `b28e7a46`.
- **Shared expert folded into the MoE batches** (`FOLD8_SH_BATCH=1`, default
  on): in the single-token hit/miss batched path, `ffn_gate_shexp` +
  `ffn_up_shexp` append to the hit gate+up `mv_batch`, and `ffn_down_shexp`
  appends to the hit down `mv_batch`. The shared rows use the same
  `mv_prep`/quantization as the standalone path and each row's arithmetic is
  unchanged, so results stay bit-identical. A/B (same binary, `FOLD8_SH_BATCH`
  0 vs 1, 2 alternating pairs): base 10.02 / 9.97 (mean 10.00) vs folded
  10.59 / 10.25 (mean 10.42) tok/s, +4.3%; all md5 `b28e7a46`.
- **Pre-decoded K-quant scales** (`FOLD8_KQ_PRE`, default off): the Q4_K/Q5_K
  SMMLA kernel decodes each superblock pair's 12-byte packed scales before
  use. The kernel bench (tools/bench_hl.c "pre" arm: same body, scales loaded
  instead of unpacked) measures that decode at ~14% of Q4_K kernel time
  (matched runs: engine 15.6 vs pre 17.8 GB/s; ~9% on Q5_K). With the switch
  on, every dense Q4_K/Q5_K superblock is decoded once at load into a 16-byte
  sidecar (127 MiB over 315 tensors, 11% over the Q4_K bytes, ~0.5 s load
  scan) consumed by both the T=1 matvec path and the batched `mmhl` path (MTP
  verify, prefill). Output is bit-identical in every run (`709cb7c1...`,
  `04a397cb...`, `b28e7a46...`). Sustained A/B in MTP mode (3+3 pairs):
  +3.5% / -1.7%, pooled +0.8% - neutral within thermal noise, so it stays
  opt-in: the kernel gain does not survive to end-to-end time.
- **Shared activation quantization across a batch**: `mv_prep` skips the hl
  quantization of `x` when an earlier job in the same dispatch already
  quantized the same vector (all jobs in a batch share `x` and `n_in`). Same
  values by construction, saves ~1 ms/fwd of redundant work; output
  bit-identical.
- **IQ1_M SMMLA grid LUT** (`iq1m_grid_bytes`, 32 KB): the `8*grid +- 1` int8
  weight groups are precomputed at init and indexed directly by the 11-bit
  (sign<<10 | grid) index, removing the per-group shift/sign/add instructions.
  A/B (2 pairs): base 10.48 / 9.80 (mean 10.14) vs LUT 10.62 / 10.40
  (mean 10.51) tok/s, +3.6%; all md5 `b28e7a46`.
- **Multi-token IQ1_M** (`iq1m_hl_mt`): the IQ1_M hl kernel now has a
  multi-token form that builds weight groups and per-half scales once per row
  pair per block and reuses them for up to 4 tokens, like the other expert
  kernels (was: single-token kernel re-run per token). Bit-identical per token
  (`tools/test_exp_mt.c` now covers IQ1_M), 2.10x at T=4.
- Tried and dropped: splitting the SMMLA accumulation chains into 2-4
  independent integer accumulators (to hide SMMLA latency) in the IQ1_S,
  IQ1_M, IQ2_XXS, IQ2_XS and Q4_K/Q5_K hl kernels. Bit-identical but slower
  (2 pairs: mean 10.66 -> 10.31 tok/s, -3.2%) - register pressure outweighs
  the extra ILP - so it was reverted.
- A/B vs the pre-batching binary (2 alternating pairs): base 9.77 / 10.49
  (mean 10.13) vs batched 10.33 / 10.58 (mean 10.46) tok/s, +3.3%.
- **Paired K-quant scale/min decode** (`km_unpack16_pair` in
  `src/quant.c`, used by `kq8_hl_body_mt`): replaces two 12-byte scalar
  `km_unpack16` decodes per row-pair block with one pair of raw 16-byte loads
  and transposes (`vtrn1q/vtrn2q`). A/B vs the batched-only binary (2
  alternating pairs): dense 9.19 / 10.18 (mean 9.69) vs paired 9.80 / 10.32
  (mean 10.06) tok/s, +3.9%; both arms capped at 1.50/1.56 GHz late in the
  200-token runs, all runs md5 `b28e7a46`.
- Kernel tests (all PASS):
  - new `tools/test_km_unpack.c`: exhaustive per-position byte-value sweep
    plus 100k random pairs against `km_unpack16`;
  - `tools/test_kq8_mt.c`: Q4_K/Q5_K `_mt` matches per-token single-row
    kernels bit-for-bit; 1.71x / 1.92x at T=4;
  - `tools/test_kq8_hl.c`: worst relative error vs int16 3.1e-8, vs f32
    1.1e-5, 0 row-pairing mismatches;
  - `tools/test_exp_mt.c` and `tools/test_iq1_hl.c`: PASS.
- Exactness: `tf_ref` n=24 md5 `709cb7c12ef20e2d2355f414b59814ce` for the
  new binary (`FOLD8_SH_BATCH=0/1`, `FOLD8_DYN_CHUNK_MAX=0/1024`) and the
  `fold8.km` snapshot; sky n=64 equals `04a397cb`.

### Decode + prefill campaign, adb tracing (2026-12-22)

Sustained MTP decode (sky prompt, 200 tok, defaults, 3 cooled alternating
pairs vs the session-start binary): **11.94 -> 15.03 tok/s (+26%)**, all six
outputs md5 `b28e7a46`. Prefill vs the same session-start binary (2 cooled
alternating pairs): 867-token README excerpt **55.2 -> 85.3 tok/s (+54%)**,
31-token sky prompt 40.4 -> 47.9 tok/s (+19%); output md5 unchanged
(`b216f0a4`, n=16). Every change is
bit-identical except where noted; each was gated on sky n=200
`b28e7a46`, sky n=64 `04a397cb`, tf_ref n=24 `2b1f5c4d`.

Measurement tooling:

- `adb` again (wireless debugging; port scan must run under bash).
  simpleperf can no longer attach to the Termux process (SELinux: shell may
  only profile its own processes; Termux is not profileable), but
  `adb shell atrace sched freq idle thermal` works system-wide. The trace
  showed the main thread blocked in `folio_wait_bit_common` (mmap major
  faults, ~85/cycle, ~5.5% of wall), workers busy ~89% (WFE spin counts as
  running), cores 4-5 nearly idle, cores capped to 1.5-1.75 GHz within
  seconds of decode.
- `FOLD8_POOL_STAT=1` (dispatch count / caller wait), `FOLD8_PF_PROF=1` now
  also prints per-stage pool-vs-serial time, main-thread major faults, a
  small-T (verify) MoE breakdown and per-shape batched matmul timings.

Decode (verify) changes:

| change | effect |
|---|---|
| F32 router: 4 rows x up to 3 tokens per pass (`q4_dot_f32_4r_mt`, `FOLD8_F32_MR`) | lane-exact with `dot_f32`; 4.2x (1 tok) / 7.6x (2 tok) kernel; router 3 -> <1 ms/verify |
| Q8_0 hl multi-token kernel + dynamic chunks for batched T>1 (`FOLD8_Q8_MT`) | weights zipped once for all tokens; exact |
| PLE row prefetch (`FOLD8_PLE_PF`): `MADV_WILLNEED` the 16 rows/token at batch start | 32 sync faults/verify -> 0; PLE 6.5 -> 1.7 ms/verify |
| first three stacked | **+6.6%** (3/3 pairs) |
| `grouped_rmsnorm`: 4 HC groups' sum chains interleaved | 4x; needs `#pragma clang fp contract(off)`: the reference loop compiles to fmul + in-order fadd, a contracted version diverged at token ~150 |
| expert cache default 3 GiB when MemAvailable allows (avail - 3.4 GB, floor 2048) | hit 80.5 -> 90.6%, **+5.3%** (3 pairs) |
| shared expert computed while cold expert reads are in flight (`FOLD8_SH_EARLY`) | exact; verify cold wait 0.69 -> 0.40 s/run |
| grouped Q4_K/Q5_K matmul (`FOLD8_MM_GROUP`): QSA q/k/v and shared gate/up share one quantization + dispatch | exact; neutral within noise, fewer dispatches |

Tried, not adopted: verify-time cross-layer prefetch at T=2
(`FOLD8_XPF_MIN_T=2`, new `FOLD8_XPF_VK`): cold wait halves but MoE time does
not move (power-capped: idle waits are partly free), 40-55% of prefetches
unused; smaller draft vocab (65K: accept 81.8 -> 78.6%, 32K: 72.4%); two-token
drafts K2 (neutral again); `-t 8` (-5%); `FOLD8_PIN=0,1,2,3,6,7` (+2.3%, weak,
stays opt-in); `FOLD8_MAIN_CPUS=6,7` (main thread only, -2%, opt-in).

Prefill changes:

| change | effect (867-token prompt) |
|---|---|
| attention by (token, kv head): 4 keys x 4 query heads per pass, lane-exact unfused dots; PV register-blocked 4 heads x 16 dims (fused, position order kept) | full-attn 3.05 -> 1.19 s |
| GDN conv kernel 4 / hist 3: 4 channels per NEON lane group (contiguous loads, same fused chain, scalar silu) | conv/norm 1.04 -> 0.63 s |
| GDN recurrence heads pulled dynamically | 1.10 -> 0.91 s |
| SME narrow matrices: (panel, token-chunk) tasks (`FOLD8_SME_TSPLIT`) | small; Q8_0 HC down stays ~170 GMAC/s (it re-streams an 8 MB K=8192 activation per 32-row panel) |
| prefill batch default 512 -> 1024 | one batch for prompts up to 1024: 75 -> 84 tok/s |

What actually sets the clock caps (adb `dumpsys thermalservice`): the
virtual **SKIN** sensor, not the CPU zones. Its throttle steps are
38/40/42/45/47 C; idle between runs it sits at 41-45 C (status 2-3), and
within ~9 s of decode it climbs 40.9 -> 47.5 C (status 4) while the AP zone
reads 56-62 C, taking both clusters from 4.74/3.63 GHz to 1.50/1.56 GHz. So
sustained decode is a function of energy per token. The cool-down gate
(scratchpad `waitcool.sh`) now also waits for SKIN <= 41.5 C over adb.
Cooling the phone (fan, no case, not charging during runs) moves sustained
speed more than any remaining kernel change.

Draft-side (only acceptance can change; verify is exact):
`FOLD8_DRAFT_PROF=1` prints the per-draft split (embed 0.1, eh_proj 0.5,
attn 0.7, MoE 2.9, head 3.5 ms). eh_proj for the 4 HC streams is now one
T=4 matmul (`FOLD8_MTP_EH_BATCH`, 0.53 -> 0.30 ms, acceptance identical).
`FOLD8_DRAFT_TOPK=6` keeps 81.8% acceptance and saves 0.7 ms (opt-in);
top-4 drops to 78.6%. The MTP layer's experts hit the cache only ~54%;
`FOLD8_HOT_MTP=1` adds blk.40 to the hot list (hits 67%, draft MoE 2.5 ->
1.3 ms), but a 3-pair A/B came out -4.6% (inside the noise), so it stays
opt-in. `FOLD8_KQ_PRE=2` (pre-decoded scales for the n_in <= 512 HC
tensors, 13 MiB): +6% mean but 1 of 3 pairs negative; opt-in.
`FOLD8_POOL_STAT=1` now also prints caller wait per worker function: the
~11 ms/cycle of imbalance is spread over mmhl/moe_gu/mv_dyn/attn_batch
(no single fix > ~2%).

Remaining profile (verify ~115 ms at 1.75 GHz caps): routed experts ~40 ms,
GDN ~27, HC ~13, QSA ~10, head ~9. Everything big runs at 25-34 GB/s,
compute-bound in the int16 hi/lo SMMLA kernels at the thermal cap; the
power cap, not latency, now sets sustained speed. The largest remaining
lever is fidelity-for-energy (int8 activations would halve SMMLA work in
every dense kernel), which is a numerics change and not done here.

### Evolving expert profile v2 (2026-12-22)

The persistent hot list (`~/.cache/fold8/hot-<model>.txt`) is now a profile
that keeps learning across runs instead of `old/2 + session` at exit:

- **Token-based decay:** each merge scales stored scores by
  `0.5^(new tokens / FOLD8_HOT_HALFLIFE)` (default 8192), so a 20-token run
  no longer halves a profile built over thousands of tokens.
- **Decode and prefill counted apart** (T<=3 decode/MTP verify vs T>=4
  prefill). Preload rank = `dec + FOLD8_HOT_PRE_W * pre` (default 1.0 =
  the old total ranking). On the first profile the prefill-ranked set that
  covers 90% of decode uses covers only 69%, so `FOLD8_HOT_PRE_W=0.25` is worth an A/B.
- **Periodic merge** every `FOLD8_HOT_FLUSH` tokens (default 1024, 0 = exit
  only), under `flock` with re-read, so killed runs and concurrent runs still
  add up. v1 files are read and upgraded.
- Format v2: `fold8-hot 2 L E`, a `# tokens_dec .. tokens_pre .. sessions ..
  updated .. halflife ..` line, then `layer expert dec pre`.
- `python3 tools/hot_profile.py [file]` summarises it: history, experts and
  GiB needed for 50/80/90/95% coverage, per-layer concentration, top experts.

Output unchanged: sky n=64 md5 identical between the previous binary, the new
one with the profile off, and the new one merging every 16 tokens.

### Small-model backend check: CPU vs Vulkan vs OpenCL vs NPU (2026-12-22)

Qwen3-0.6B Q8_0 (604 MiB, ~0.6 GB read per token) via the prism llama.cpp
builds in `~/llama-termux-bonsai`, cooled starts (SKIN <= 38.5 C):

| backend | pp128 | tg (burst) | tg sustained | skin rise |
|---|---:|---:|---:|---:|
| CPU, 6 threads | 321-326 | 77-84 | 59 (512 tok x6) | +7.3 C / 54 s |
| Vulkan (Turnip, `int dot: 0`) | 597-600 | 52-54 | 45 | +7.4 C / 49 s |
| OpenCL (Qualcomm driver) | 530 | - | 41 | +7.1 C |
| NPU, HVX int8 stream probe (ceiling only) | - | 63 (38 GB/s) | 50-55 (30-33 GB/s) | +5.2 C / 60 s |

- The NPU probe (`tools/htp/stream_skel.c` + `stream_host.c`, results exact)
  streams 512 MB rpcmem int8 weights through HVX `vrmpy`: 5.6 GB/s per thread,
  38 GB/s with 6 threads staged through VTCM (1 MB per thread), 37 GB/s with
  l2fetch at 2 threads. That is a bandwidth ceiling, not a model: one FastRPC
  call per 1 MB matvec costs 6.4 ms, so a real NPU decode must run the whole
  token in a single call (dspqueue, as the reference engine does). It ran
  coolest per GB moved, but its ceiling is below what the CPU delivers.
- The Qualcomm OpenCL driver exposes `cl_khr_integer_dot_product`,
  `cl_qcom_dot_product8` and `cl_qcom_ml_ops`; Turnip/Vulkan exposes no int dot.
  `tools/gpu/gpu_dot_bench.c` (512 MB int8 matvec): one workgroup per row reads
  **68 GB/s** with the native dot and 66 GB/s with emulated char4 MACs;
  one row per work-item reads 19-21 GB/s. Decode on the GPU is bound by access
  pattern and dispatch, not dot throughput, and the GPU can saturate DRAM
  (CPU ~64 GB/s). llama.cpp's GPU decode reaches ~32 GB/s effective, so it is
  far from the hardware limit.
- So prefill on the GPU and decode on the CPU is the right split for llama.cpp as it is.
  A GPU decode that would win needs coalesced matvec kernels and one recorded
  command stream per token (`cl_qcom_recordable_queues`) to remove per-kernel enqueue cost.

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

---

## Limitations

- Qwen4 generation is slow on this unit (~0.2-0.5 tok/s decode depending on
  backend and page-cache state). CPU is the default; `--gpu` offloads
  attention/SSM/router/output head to the Adreno GPU and `--npu` offloads IQ1_S
  expert dots to the Hexagon NPU. All three can run together (see
  [Three-backend run](#three-backend-cpgpunpu-run)).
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

Open: in the server test (`--kv-type q8_0`), a full prefill of the same conversation gave a differently worded answer than resuming did. The cause has not been traced.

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
