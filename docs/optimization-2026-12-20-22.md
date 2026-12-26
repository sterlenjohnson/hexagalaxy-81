# Optimization log: 2026-12-20 to 2026-12-22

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
