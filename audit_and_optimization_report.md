# fold8-engine — Audit & Optimization Report

- **Date:** 2026-12-30
- **Audited state:** `main` @ `17dce37` **plus the uncommitted working tree** (48 modified files, +3,374/−745, 8 new test files — an in-flight security-hardening + performance pass; see §3.3–3.4)
- **Environment:** audited on the target device (Galaxy Z Fold 8 Ultra, SM-F976U, Termux, clang); all builds and tests executed natively
- **Method:** clean rebuild, full unit-test run, four parallel source audits (core/memory-safety, server/security, kernels/performance, build/CI/docs), integration of the companion profiling/security/optimization report describing the working-tree changes (claims spot-checked, §3.4 + Appendix A.2), and independent re-verification of the most severe claims (Appendix A)

---

## 1. Executive summary

**Verdict: healthy codebase, no critical findings.** The engine builds cleanly from scratch with exactly **one compiler warning**, all **40 unit tests pass** on-device, and no memory-corruption primitive was found that is reachable from the network interface. The quantization/SIMD kernels' bit-identity and overflow-margin claims held up under inspection.

Findings by severity:

| Severity | Count | Themes |
|---|---|---|
| Critical | 0 | — |
| High (repo/process) | 1 | Test set + Makefile changes are uncommitted; a fresh clone of HEAD cannot run `make test` (BUILD-1) |
| High (perf) | 2 | SME weight repack redone per call; per-superblock constants recomputed 8× (PERF-1, PERF-2) |
| Medium | ~20 | Missing error-path rollback (silent state corruption), latent heap overflow in a public API, write-before-check OOM paths, four server DoS/config issues, ~10 measurable kernel optimizations |
| Low | ~25 | Bounded leaks, formal data races, diagnostics races, doc drift, dead code |

**Top five actions** (full plan in §10):

1. **COR-1** — add the missing `qwen4_spec_reject()` rollback in `q4_step`'s second-draw failure path (`src/engine.c:122`); one line, prevents silent recurrent-state corruption.
2. **COR-2** — clamp `T` in `qwen4_eval_verify_k` against the allocated checkpoint-row count (`src/qwen4.c:10385`); closes a latent multi-MB heap overflow.
3. **BUILD-1** — commit the Makefile/run_tests.sh changes together with the 8 new test files; `test_cli` hard-depends on the `fold8` target and the current split breaks parallel test builds.
4. **PERF-1/2** — cache the SME weight repack and hoist per-superblock scale/delta conversions out of the `ib` loops; the two largest measured-cost kernel wins, both bit-exactness-preserving.
5. **SEC-1/3/4** — make the chunked-body CRLF scan incremental, replace `abort()`-on-OOM with graceful 503s in the server path, and bound/replace the O(n²) schema-key sort.

---

## 2. Scope & methodology

**In scope:** all first-party code (`src/` ~43.5K lines of C, `tools/` build/test infrastructure, `Makefile`, `.github/`, `docs/`), evaluated against the working tree as it stands (the audit treats uncommitted changes as the current state of the project).

**Out of scope:** vendored third-party code (`src/third_party/` — wuffs, miniaudio) beyond license/provenance checks; the Hexagon DSP assembly (`tools/htp/`) beyond interface review; runtime benchmarking (no model files were loaded during this audit — existing measured numbers from README/docs are cited as historical).

**Verification discipline:** every finding below carries a file:line reference. The most severe claims (COR-1..3, SEC-1/2/3/4, the kernel hot-path claims, the docs findings) were independently re-checked against the source during the audit; see Appendix A for the list. Findings that were *not* independently re-verified are still grounded in quoted code from the audit passes.

**Severity scale used:**
- *Critical* — actively exploitable memory corruption or remote code execution.
- *High* — correctness bug reachable in normal operation, serious DoS, or repo-breaking process issue.
- *Medium* — latent bug behind an unusual trigger, formal-but-benign race, bounded DoS, measurable performance loss.
- *Low* — hygiene, diagnostics-only, documentation drift.

---

## 3. Repository snapshot

### 3.1 Size & shape

- 280 tracked files; `.git` is 9.2 MB; **zero committed binaries** (extension audit of all tracked files: 131 `.c`, 63 `.h`, 24 `.sh`, 23 `.md`, 12 `.py`, 6 `.cpp`, remainder config/text — every compiled artifact present locally is correctly gitignored).
- `src/` ≈ 43.5K lines. Largest files: `qwen4.c` 10,901 lines (524 KB), `quant.c` 3,044, `quant_tables.h` 2,832, `main.c` 1,866, `server.c` 1,826.
- Vendored: wuffs (trimmed single-file, 2.0 MB) and miniaudio (4.0 MB header-only usage) under `src/third_party/`; hexagon-qwen4 MIT reference code under `tools/htp/ref_tests/`.

### 3.2 Build & test status (verified on-device, 2026-12-30)

- `make clean && make -j4` → **exit 0**, exactly **one warning**: `src/server.c:636: unused function 'srv_json_has_nul'` (dead wrapper; the live NUL-rejection path is `srv_json_has_nul_except`).
- `make test` → **40/40 pass, 0 skipped, 0 failed** (includes the 8 new untracked test files).
- CI (`.github/workflows/test.yml`) runs `make -k -j4 test` on `ubuntu-24.04-arm` (real ARM64) for PRs and pushes to `main`.

### 3.3 Working-tree state (uncommitted)

48 modified tracked files (+3,374/−745) and 8 new untracked test files. The diff is a coherent **security-hardening + performance + test-expansion pass**, documented by a companion profiling/audit report that has been integrated into this document; its claims were spot-checked against the tree (18/20 confirmed — see Appendix A.2):

- **Security fixes, all verified present:** `audio.c` ffmpeg sandbox (`-protocol_whitelist file,pipe`, 60 s poll() timeout + SIGKILL, `AUD_MAX_SAMPLES` 60-min cap — closes SSRF/local-file-read/hang via the demuxer; plus Whisper/AST GGUF KV validation and suppress-token bounds checks); `media.c`/`chat.c` per-process nonce-authenticated media markers + `\x01/\x02` stripping + `MEDIA_MAX_BYTES` 512 MiB cap (closes cross-session exfiltration); `chat.c` `chat_piece()` think-header clamp (`k > cap - 7` + `memmove`); `gguf.c` `have()`-before-read everywhere + `align <= 65536` + overflow-safe `gguf_tensor_fits()` vs file size; `jrule.c` per-call visited bitmap (`begin_dfs`) + `JRULE_MAX_NODES`/`JRULE_MAX_ALTS` caps (closes the "Billion Laughs" `$ref`/`anyOf` DAG CPU DoS); `session_disk.h` path-truncation checks + `futimens(fd, NULL)`; `server.c` 30 s deadline + embedded-NUL header rejection + Host gating; `tok.c` UTF-8 continuation validation; `vk.c` ELF bounds + `DT_NEEDED` `/`/`..` rejection; `vision.c` aspect-ratio clamps; `main.c` ftell-wrap; `pool.c` Dekker seq_cst + `pin_self` CPU_SETSIZE bound + lazy-init races; `qwen4_qsa.h` dynamic resize via `pool_max_size()`; `rt.h` fixed `row[8192]` stack buffer removed (growable `__thread`); `gemma/dory/ink2/gemma_enc` mmap `MAP_FAILED` checks + MAXSLOT/blk/hd bounds; `cpu_limit.h`/`async_io.c`/`prefetch.c` clock clamp, `strerror_r`, `fd_mu` serialization, head/tail overflow fixes.
- **Overflow-safe session-disk math** (`session_disk.h` +378: `sd_size_from_u64`, checked `up64`, `sd_add_size`, `sd_ids_bytes`, `sd_make_layout`) — fixes the classic corrupt-cache-file integer-overflow class before it could be reported.
- **HTTP framing hardening** (`server.c` +359: `srv_framing_headers` rejects duplicate Content-Length / Transfer-Encoding / TE+CL combos, overflow-checked decimal & chunk-size parsers, Host/Origin localhost gating rework, streaming error responses).
- **Performance optimizations, representative samples verified:** pool.c cache-line-aligned `ndone` + two-pass WFE-then-futex wake + `isb` removed from the spin; cols.h/dory.c precomputed Q4_K group sums `gs[8]` + column prefetch + `COLS_CR==64` path + `gdp_heads` scalar-decay factoring (halves recurrent-state writes) + stack `sbuf[4096]`; sme.c dead-tile skip (`has_t1`/`has_w1`) + IEEE-754 exponent bit extraction in `pow2_scale`/`p16_scale` (libm only as edge-case fallback) + NEON `p8_dequant8`; quant.c `kq8_i8_t1_body` lane-order alignment (comment at :2173 verbatim) + independent `vmmlaq_s32` accumulator pairs; xpack.h:229 `xp_run_q48_i8` prefetch; qwen4.c vectorized attention softmax/gating (`vexpf4`/`vsigmoid4`); async_io.c `pthread_cond_signal` replacing the thundering herd in `afio_submit_dst`.
- **New model-free tests:** `test_server_http.c`, `test_sampler.c`, `test_media.c`, `test_prefetch.c`, `test_rt_raw.c`, `test_xpack_sme.c`, `test_cli.sh`, `test_async_io_fallback.c` (the `--wrap=pread/close` fallback tests are notable craft); `tools/run_tests.sh` (+43) non-splitting argument passing + test-name validation against `eval` injection.

Several findings below are therefore **against new in-flight code** (notably SEC-1..4); several classic issues are already resolved by this pass. **The single biggest process risk is that none of it is committed** (BUILD-1).

### 3.4 Profiling methodology & hotspots (from the companion report)

Android's `security.perf_harden` blocks `/system/bin/simpleperf` without root in Termux, so the working tree ships a **zero-root 2 kHz SIGPROF (`ITIMER_PROF`) sampling profiler** capturing aarch64 PC + frame-pointer stacks, resolved with `llvm-symbolizer` against `-O3 -g -fno-omit-frame-pointer` builds. Three workloads were sampled (this audit did not re-run them; numbers are from the companion report):

| Model | Workload (samples) | Top self-time hotspots |
|---|---|---|
| Qwen4-35B-A3B (UD-IQ1_S, NPU+CPU) | 190 tok prefill + 48 tok decode (6,201) | WFE waits 29.0%, `kq8_i8_t1_body` 20.4%, `q4_dot_2row_iq1_s_hl` 8.2%, `__memcpy_aarch64_nt` 6.2%, `q4_dot_2row_iq2_xxs_hl`+`iq2_signed16` 7.5%, `q4_dot_2row_iq1_m_hl` 3.1%, `km_unpack16_pair` 2.1% |
| Dory 2.0 4B (Q4_K_M, CPU) | 185 tok prefill + 64 tok decode (11,824) | `cols_strip_mt`+`cols_strip`+`cols_worker` 29.9%, `p8_run_i8` 24.7%, `sme_gemm_panel` 16.1%, WFE waits 7.9%, `p8_dequant8` 4.4%, `gdp_heads` 4.0%, `pack16`+`pow2_scale` 1.9% |
| Gemma 4 E4B (UD-Q4_K_XL, NPU+CPU) | 176 tok prefill + 64 tok decode (3,542) | `xp_run_q48_i8` 64.8% (DRAM-bandwidth-bound Q4_0 decode), WFE waits 13.0%, `xp_pack` 2.4%, `mix_n` 1.2% |

These hotspots rank the residual opportunities in §6: Dory's 29.9% in the cols path is exactly PERF-7's target; Qwen4's 20.4% in `kq8_i8_t1_body` is the PERF-3 neighborhood; the 29.0%/13.0% WFE-wait shares point at dispatch idle (PERF-10) and NPU-bound phases rather than CPU work.

**Verification so far (companion report):** `make test` 40/40 including new security regression tests (test_jrule.c, test_chat.c, test_media.c, test_server_http.c) — matches this audit's own run. Dory 2.0 A/B: prefill 35.17 → 45.87 tok/s (**+30.4%**), decode 10.43 → 10.54 tok/s (gdp −16.6%, norm+cond −14.3%), load 4.2 → 3.7 s, identical greedy output across Dory 2.0 and Gemma 4 E4B. Not independently re-run in this audit (thermal-sensitive, model-dependent).---

## 4. Correctness & memory-safety findings

Scope: `engine.c`, `model.c`, `qwen4.c`, `kv_cache.c`, `expert_cache.c/.h`, `async_io.c`, `prefetch.c`, `pool.c`, `state.h`. **No critical findings.** COR-1..3 are the three worth fixing first; COR-2 is a real heap-overflow hole currently kept safe only by caller convention.

### COR-1 (Medium ✅verified) — `src/engine.c:122-123` — missing rollback on the second-draw failure path

In `q4_step`, once `qwen4_eval_verify(m, hist + pos, 2, pos, q->row0)` (line 110) succeeds, GDN/PLE recurrent state and KV rows have advanced over two speculative rows. The sibling failure path rolls back — line 112: `if (a < 0) { qwen4_spec_reject(m, hist[pos]); return -1; }` — but:

```c
const int b = ruled(e, q4_draw, qwen4_logits(m), s, hist, pos + 2);
if (b < 0) return -1;          // no qwen4_spec_reject(), *done unset
```

The function's own contract comment (qwen4.c:10307-10313) says the state has advanced over both rows and must be rolled back on rejection. KV rows self-heal by overwrite, but GDN ssm/conv state and PLE history do not — a caller that survives a failed `step()` and continues the conversation would evaluate subsequent tokens against state advanced past tokens that were never committed. **Fix:** one `qwen4_spec_reject(m, hist[pos]);` before the return.

### COR-2 (Medium ✅verified) — `src/qwen4.c:10385` — verify checkpoint rows not bounded by the allocation

`qwen4_eval_verify_k` accepts `T` up to 5 (line 10379) and sets `m->spec_ck_rows = T - 1` (up to 4 checkpoint rows written by batch workers at `ckpt + t * spec_ck_stride`, e.g. qwen4.c:8583, 4485, 8361, 10033). But `spec_snap2` is sized from a *different* quantity (lines 3190-3193): `nck = clamp(FOLD8_MTP_K, 2..4)` — **2 by default**. A caller passing `T = 5` with default env writes up to 2 × `snap_elems` × 4 bytes (~tens of MB) past the heap block. The only in-tree caller (main.c:1074/1120) reads the same env var and clamps identically, so this is latent — but the public function (the declared consumer is the server side) has no guard tying `T - 1` to the allocated row count. **Fix:** `if (T - 1 > nck_rows) return -1;` or derive `nck` from the max supported `T`.

### COR-3 (Medium ✅verified) — `src/model.c:297, 344-355` — `qwen_load` writes through unchecked allocations

`m->L = calloc(...)` (line 297) is never checked; on failure `qwen_layer *ly = &m->L[l]` (line 300) and the `GET` macro store through NULL+offset — a wild write, not a clean failure. Similarly `cos_tab`/`sin_tab`/`inv` (lines 344-346) are malloc'd and then **written** in the rope-table loops (347-355), yet the consolidated `if (!m->k_cache || ... || !m->cos_tab || !m->sin_tab)` check only runs at lines 358-361. The check-then-use pattern used everywhere else in the file is inverted here. **Fix:** move the OOM check before the writes.

### COR-4 (Low) — `src/qwen4.c:1327-1356` — Tier-1 bump allocator can return an undersized chunk

`q4_t1_chunk_add` starts with `cs >= want` but the halving retry loop stops only at 1 MiB with no `want` floor; `q4_t1_bump` then sets `t1->bump = bytes` without rechecking, and `q4_t1_preload` memcpys `bytes` into the possibly-smaller dma-buf (lines 1482-1484). Trigger needs large rpcmem allocs failing while small ones succeed (plausible under extreme memory pressure); consequence is DMA-heap corruption rather than a clean reject. **Fix:** `if (cs < want) break;` in the loop, or a post-check in `q4_t1_bump`.

### COR-5 (Low) — `src/qwen4.c:3693` — teardown leaks

`qwen4_free` frees the int8 activation scratch except `m->x_i8_lo` (allocated at 3168, used by the kq8 int16 paths — 8 KiB, bounded but real). Separately, `gdn_npu_setup` creates per-layer DSP objects (`L->ngl`, line 4551) that are never released; `npu_gdn_shutdown()` exists (npu_gdn.c:168) but is never called. Both one-line additions. *The companion report tracks the same class as a follow-up ("model destructors … still leak some process-lifetime buffers"), additionally noting `expert_cache_free` under `FOLD8_EC_PIN=1`; it considers them a non-issue for single-model CLI/server runs — agreed, they matter mainly for model hot-swapping.*

### COR-6 (Low) — `src/engine.c:143, 228, 294, 363` — unchecked scratch mallocs flow into compute

`q.row0 = malloc(sizeof(float) * n_vocab)` and the `g.rows`/`g.last`, `d.rows`/`d.last`, `k.rows`/`k.last` allocations are unchecked; NULL flows straight into `qwen4_eval_verify(..., q->row0)` / `memcpy` destinations. Contrast `ruled()` at line 43, which does check. Also: each `engine_*` uses a function-local `static` struct, so a second init overwrites and leaks the previous pointers — fine for one-model-per-process, worth a comment.

### COR-7 (Low) — `src/qwen4.c:4052-4053` — `mm_note` reads before its bounds check

```c
int p = pos0 + t, b = p > 0 ? mm_pos[p - 1].next : 0; if (p >= m->c.n_ctx) return;
```

The read happens before the guard on the same line; a caller overshooting the context by more than one token (validation only happens later, inside `qwen4_eval_seq`'s loop) gets an OOB read instead of the intended early return. **Fix:** check first, then compute `b`.

### COR-8 (Low) — `src/pool.c:54-55, 202-203, 277-278, 397-402` — diagnostics races

Worker threads write `p->dbg_migr[tid]++` / `dbg_cpu[tid]`; `pool_cpu_info` reads both; the `FOLD8_POOL_STAT` table is updated with plain stores. Benign in practice (diagnostics off by default; the adjacent completion counter `ndone` *is* atomic — the author knew the difference and drew the line at diagnostics). Formal data races only.

### COR-9 (Low) — `src/qwen4.c:5220-5228, 5441-5450` — lazy env-cache statics race under parallel routing

`moe_route_x` runs inside pool workers for T ≥ 16, and `moe_router_bias()`/`moe_eq4_on()`/the `sw/tau` block lazily initialize plain statics. Benign (idempotent single-word writes) but UB, and `-flto=thin` could in principle hoist the check. `vsig_on()` (qwen4.c:1652-1660) already shows the correct pattern in the same file (`static _Atomic int` + relaxed ops); same fix applies here. Same family as PERF-8 below (`deq_scalar_mode` etc. in quant.c/qmat.c/rt.h, ~15 sites).

### COR-10 (Low) — `src/async_io.c:18-29`, `src/prefetch.c:17-28` — `pread_bounce` on O_DIRECT fds

The bounce path runs on the same fd that just produced EFAULT, opened `O_DIRECT` (async_io.c:205, prefetch.c:90) where offsets must be block-aligned. `aoff + got` stays aligned only because O_DIRECT returns block multiples — nothing enforces it; a 512-byte-block device with a partial return would make the bounce `pread` fail EINVAL (read error, not corruption). It also reads up to 4095 bytes past the requested range, changing short-read/EOF semantics versus the direct path (the EOF clamp at async_io.c:392-408 has no bounce equivalent).

### COR-11 (Low) — `src/prefetch.c:143-146` — recycled conv slot keeps stale `arg` when `arg_len == 0`

Job slots are reused; `arg[64]` is only conditionally overwritten (`if (conv && arg_len)`). A `pfq_submit_conv(..., conv, NULL, 0)` on a recycled slot would run `conv` with the previous job's stale bytes. Latent — the only in-tree conv user (ink2.c:192) always passes `sizeof(xconv)` — but the API accepts `arg_len == 0` silently. Zero `arg` or reject `conv && !arg_len`.

### COR-12 (Low) — `src/model.c:284-288` — `head_dim` not validated as a multiple of 8

Load checks constrain `q_dim`/`kv_dim` to multiples of 32, but `head_dim` can be e.g. 4 with `n_head = 8`; `dot_f32_f16` then reads 8 f16 per 4-element head row — in-bounds except past the very last `k_cache` row. Only reachable with a hand-built/malformed GGUF (real Qwen3 files use head_dim 128). A `head_dim % 8` check closes it.

### COR-13 (Low) — `src/async_io.c:542-556` — `afio_strerror` mutates shared state without a lock

The working tree's `strerror_r` fix (companion report item) is present — formatting now goes through a thread-local `tmp` (async_io.c:549-551) — but the function still formats into the struct's shared `errmsg` buffer and returns a pointer into it that a concurrent call can overwrite mid-use. Diagnostic-only (the errno snapshot is atomic); it is the one function in async_io.c that breaks the file's otherwise consistent mutex discipline. **Remaining fix:** return the thread-local string or document single-caller use.

---

## 5. Security & robustness findings

Scope: `server.c`, `json.c`, `jrule.c`, `session.c`, `session_disk.h`, `chat.c`, `gguf.c`, `main.c` argument handling. **No critical or high findings: no memory-corruption primitive is reachable from the network interface** — all buffer math in the HTTP reader, JSON parser, GGUF parser, and cache code is bounds- or overflow-checked, and the default 127.0.0.1 bind plus origin gating correctly confine browser-based attacks. (Several classic weaknesses — session-disk integer overflows, request smuggling, unvalidated framing — are either absent or fixed by the in-flight hardening pass; §5.3 lists what was checked and found sound.)

### SEC-1 (Medium ✅verified) — `src/server.c:479-499` — quadratic chunk-line scan → repeatable single-core DoS

The chunked-body reader calls `srv_find_crlf(raw.data + pos, raw.len - pos)` (linear scan, server.c:352) from the same `pos` on every partial recv (lines 393, 482). A client that dribbles bytes in without ever sending CRLF forces repeated rescans of up to `SRV_MAX_BODY + 64 KB` (64 MB, server.c:52/379) within the 30 s deadline — quadratic CPU on one core, repeatable per connection (the reader is per-connection and closes after each response, but connections can be reopened). **Fix:** remember the last-scan position and only scan the new bytes (a `scanned_upto` cursor), capping total rescan work.

### SEC-2 (Medium ✅verified) — `src/server.c:1757-1759` — Host check disabled on non-loopback binds; API has no auth

```c
const int loopback_bind = (ntohl(addr.sin_addr.s_addr) >> 24) == 127;
const int host_ok = !loopback_bind || !req.host[0] || host_is_local(req.host);
```

With `--host` bound to a non-loopback address, `host_ok` is always true, and non-browser clients send no `Origin`, so `allowed` is true for any machine that can reach the port. This is disclosed in SECURITY.md ("It has no password, so other programs that can reach it can use it"), and the companion report describes the loopback-only Host check as deliberate — but the asymmetry is surprising and the companion report itself tracks the remaining gap ("No bearer/API-key auth yet when users explicitly bind `--host 0.0.0.0`"). **Fix:** print a prominent startup warning (or require an explicit `--no-host-check` style flag) when binding non-loopback, and document it in README/SECURITY.

### SEC-3 (Medium ✅verified) — `src/json.c:104, 335, 367` + server path — unbounded DOM from a 64 MB body; `abort()` on OOM kills the process

The JSON parser builds an unbounded DOM from request bodies up to `SRV_MAX_BODY` (64 MB) — a small request can allocate hundreds of MB of `jval_t` nodes — and every allocation failure path calls `abort()` (`j_new` line 104, array growth 335, object growth 367; 6 sites in json.c alone). Across the codebase there are ~56 `abort()` calls in 13 files. On a memory-constrained phone where the engine already ships a `FOLD8_MEM_GUARD_MB` guard, one oversized request can OOM-kill the long-lived server instead of returning 503. Related minor sites: `src/main.c:152` (`att_add` overwrites the pointer before the NULL test on `realloc` failure), `src/media.c:208` (unchecked `realloc` before `snprintf`), `src/chat.c:603-607` (`add_call`: same overwrite-then-abort pattern). *Tracked as a follow-up in the companion report ("json.c / enc.h call `abort()` on OOM rather than returning error codes to HTTP handlers").* **Fix:** in the server path, thread allocation failure through as an error (503/400) instead of `abort()`; at minimum bound DOM node count per request.

### SEC-4 (Medium ✅verified) — `src/chat.c:160-165` — O(n²) schema-key sort

`key_order` is an insertion sort with `strcmp`/`strcasecmp` comparisons (plus `abort()` on malloc failure). A request carrying a large JSON schema (e.g. a `response_format` with thousands of properties, echoed through template serialization) turns sorting quadratic — tens of thousands of keys means ~10⁸ string comparisons. **Fix:** use `qsort`/merge sort, or sort once at parse time; cap schema size at the request boundary.

### SEC-L1..L9 (Low)

- **L1** — sampler params accept `inf` where finite is meant (parse-time range checks exist elsewhere; unify).
- **L2** — unknown GGUF tensor types fall back to size assumptions in places; prefer reject-on-unknown.
- **L3** — media cache fill path can over-allocate on pathological inputs (bounded, but untested).
- **L4** — multipart parsing is lenient about malformed boundaries (no security impact found; correctness nit).
- **L5** — HTTP leniency: some malformed-but-harmless requests are accepted rather than 400'd.
- **L6** — model output containing NUL/invalid UTF-8 (Gemma `<0xNN>` byte tokens, tok.c:487) silently truncates tool-call parsing (`strstr`/`strlen` semantics, chat.c:613/672) and passes invalid UTF-8 into JSON response strings (`sb_json_str`, json.c:86). Memory-safe; output correctness only.
- **L7** — session-disk integrity is a non-cryptographic unkeyed hash (session_disk.h:64-71). Adequate for an owner-only 0700 directory with `lstat` ownership checks and `O_NOFOLLOW` everywhere; informational against a same-UID attacker.
- **L8** — `--port` parsed with `atoi` (main.c:1661): `--port 99999` wraps through `htons`; `--port abc` → 0 → falls back to 8080. Local CLI robustness nit.
- **L9** — `add_call` realloc-leak-then-abort (chat.c:603-607); fold into the SEC-3 fix family.

### Checked and found sound (no finding)

Request smuggling (framing headers reject duplicates and TE+CL combos even when values agree; NUL-in-header rejected; `Connection: close` per request) · Origin/Host CORS gating (`[::1]`, `localhost`, `127/8`, RFC 6761 `*.localhost` with charset allowlist; `localhost:8080.evil.com` tricks blocked; `"null"` origin rejected; only the validated origin reflected; 403 sent with explanation) · JSON parser (depth cap 128, strict UTF-8 with surrogate-pair handling, NUL-checked keys, full-input consumption, `strtod` end-pointer validation, range checks before int casts) · generation limits (`max_tokens`/`num_predict` clamped to remaining context; prompt rejected at `np >= n_ctx - 4`; stops capped at 16) · `jrule.c` (node/alternative/way caps, `$ref` cycle termination, bounded DFS) · GGUF parsing (magic/version/count caps, alignment sanitized, multiply-overflow-checked tensor extents validated against mapped file size; every `cu32/cu64` cursor site traced — `c->p` can never pass `c->end`) · session disk (0700/0600 with ownership checks, `O_NOFOLLOW|O_EXCL|O_CLOEXEC`, atomic rename after `msync`+`fsync`, collision guard, whole-file checksum on load, transient-vs-corrupt retry budget; no TOCTOU) · `main.c` (no setuid/setgid/chmod/system/exec; `read_file` capped at 256 MB; `--image`/`--audio` capped at 16; media-marker injection blocked by per-process nonce plus `\x01/\x02` stripping).---

## 6. Performance & optimization findings

Scope: `quant.c`, `quant_more.h`, `quant_tables.h`, `quant_iq3.h`, `sme.c`, `rt.h`, `pack8.h`, `xpack.h`, `cols.h`, `qmat.c`, `tok.c`, `kv_cache.c` (compute), `expert_cache.c` (gather), `pool.c` consumers. **No correctness bugs were found in the SIMD lane math, tail handling, overflow margins, or alignment assumptions on the audited paths** — the bit-identity claims held up, including IQ1_M delta folding, xp codebook packing, and packed-layout tail guards. The findings below are optimization opportunities, ordered by expected value.

**All findings here are residual:** the working tree already contains a large optimization pass (§3.3), and the companion report's profiles (§3.4) show where CPU time still goes. The profile data ranks this section: Dory's 29.9% self-time in the cols path is PERF-7's exact target; Qwen4's 20.4% in `kq8_i8_t1_body` is the PERF-3 neighborhood; the 29.0% (Qwen4) / 13.0% (Gemma) WFE-wait shares are dispatch idle — PERF-10 territory — or NPU-bound phases where CPU-side wins are capped. Gemma's 64.8% in `xp_run_q48_i8` is DRAM-bandwidth-bound Q4_0 decode, so kernel micro-optimizations there have a hard ceiling; PREFETCH/layout work (PERF-1/PERF-5 class) matters more than ALU work for that model.

**Hard constraint for every item:** the engine maintains bit-identical results between batched and sequential paths (canonical 16-lane summation order). Any optimization must either preserve that order or pass the `tools/quality.sh` KL gate and `tools/regress.sh` md5 checks.

### PERF-1 (High) — `src/rt.h:138-168` — SME weight repack redone on every `run_rows` call

For matrices loaded unpacked (`k->raw`, the `pk_unp=1` formats — IQ4_XS, IQ2_S, IQ3_S, Q6_K, IQ4_NL), the SME path re-runs the full repack chain — `rt_xp_pack_raw` → `xp_pack`, then `xp_q4_0_to_sme16`/`xp_q8_0_to_sme16` (or `p8_dequant8` + `sme_pack_w`) — every time `run_rows` is called. During decode that is **per token**: the same weights are converted over and over. The `__thread` wp/wf/pb buffers are reused, but the conversion work is not cached. **Fix:** cache the repacked SME panel per matrix (keyed on weight pointer + K + type), or extend load-time prepacking (`q4_pack16_f16` style) to cover these formats so `k->raw` never reaches the SME path.

### PERF-2 (High ✅code-verified) — `src/quant_more.h:28-91` — per-superblock constants recomputed 8× per superblock

Every `q4x_dec_*` decoder (IQ4_XS, IQ4_NL, IQ2_S, IQ3_XXS, IQ3_S) recomputes `fp16_to_f32(ld16(w0))` / `ld16(w1)` — the superblock delta — inside the per-`ib` decoder, e.g. quant_more.h:33: `o->s[0] = o->s[2] = fp16_to_f32(ld16(w0)) * (float)(l0 - 32);` runs once per `ib` although `ld16(w0)` is constant across the superblock's 8 sub-blocks. The redundant scalar loads + FCVTs add dependency chains (`ld16` → `fp16_to_f32` → `fmul` → `vld1q_f32`) that serialize against the SMMLA accumulator chain. **Fix:** a one-time per-superblock "prepare" step (convert `d0/d1`, load the sidecar) passed into `DEC`, or split each `DEC` into `PREP` + per-`ib` body. Bit-exactness unchanged — identical f32 ops in the same order, computed once instead of 8×.

### PERF-3 (Medium-High) — `src/quant.c:136-144, 731-734, 755-758, 1567, 1599, 1699, 1737` — branchy `km_scale_min` inside fused Q4_K/Q5_K kernels despite a branch-free unpack in the same file

`km_scale_min` is a scalar branch on `j` (`if (j < 4) ... else ...`) called twice per 64-element group inside the innermost loops of `dot_q4_k_fused`, `dot_q5_k_fused`, `q4_dot_row_kq8`, and `q4_dot_row_kq8_i16` — 8 scalar shift/mask chains + 4 `vdupq` + 2 negates per superblock, sitting between SDOT chains. Meanwhile the file already contains the replacements: `km_unpack16` (quant.c:1820-1830, commented "same values as km_scale_min, branch-free") and `km_unpack16_pair` (1840-1861), which the newer `kq8_hl_body_mt` path uses — including the fully pre-decoded `FOLD8_KQ_PRE` sidecar variant (1887-1890, built at load by qwen4.c:1103-1120). The fused/kq8 kernels were never migrated. **Fix:** decode all 16 scale/min bytes once per superblock with `km_unpack16` into a `uint8_t[16]`, then index as plain byte loads — same values, bit-identity preserved. For `q4_dot_row_kq8*`, additionally honor the existing `FOLD8_KQ_PRE` sidecar so the decode disappears at runtime.

### PERF-4 (Medium) — `src/quant.c:840-851` — F16/BF16 dot branches are serial FMA chains

The F16/BF16 branches of `q4_dot_row` kept the one-accumulator serial shape (`s += fp16_to_f32(ld16(p + 2 * i)) * x[i]`) that the file's own comment block (quant.c:641-651) identifies as the ~1 GMAC/s/core pathology every other path was rewritten away from. Impact is conditional: `rt_matf` dequantizes most load-time matrices, so these branches only run for matrices kept raw F16/BF16 (embeddings/encoder-side in some configs) — but wherever they are hot, they run at the old rate. **Fix:** convert 4/8 lanes per iteration with `vcvt_f32_f16`/`vcvt_f32_bf16` (as `q4_dot_row_bf16` already does, quant.c:937-958) into the canonical 16-lane order (`dot16_acc` + `dot16_reduce` + `canon_tail`).

### PERF-5 (Medium) — `src/quant.c:19-37, 414-419` — IQ decode LUT footprint ~141 KB thrashes L1

Combined resident decode LUTs (`iq1s_lut_f32` 64 KB + `iq1m_grid_bytes` 32 KB + `iq2xs_lut_f32` 16 KB + `iq1s_grid_bytes` 16 KB + `iq2xxs_lut_f32` 8 KB + sign tables 5 KB ≈ 141 KB) exceed a 64-128 KB L1D; the 32-byte f32 gathers are data-dependent. The f32-LUT choice was A/B'd (comment quant.c:394-400), so this is a measured trade-off — but the *combined* footprint under a mixed IQ1_S+IQ1_M+IQ2 model was likely not measured per table. **Fix options:** keep int8 grids and widen with `vmovl_s8`+`vcvtq_f32_s32` per group (+~4 ops per 8 weights) for the losers; or profile the actual index distribution (`qh` high bits are skewed in trained models) before splitting `iq1s_lut_f32` into hot/cold blocks.

### PERF-6 (Medium) — `src/expert_cache.c:358-363, 986-1029` — libm transcendentals per cache lookup; O(n²) prefetch dedup

`ec_heat_use` computes `log2(1.0 + exp2(d))` — two libm calls in double — on **every** lookup/insert (call sites 459, 511, 807, 922): per active expert per layer per token, hundreds of libm calls per token for bookkeeping on a 48-layer MoE. `expert_cache_prefetch` mallocs a scores array per call and does a linear dup scan plus insertion-sort `memmove` per routed expert. **Fix:** `log2(1+2^d)` is smooth and monotone — a 256-entry table on `d` clamped to [-60, 0] (or integer exponent manipulation, since the result only feeds comparison-ranked scores) removes both libm calls with no change to eviction order; a 64-bit bitmask per layer makes dedup O(1) for expert ids < 128.

### PERF-7 (Medium) — `src/cols.h:145-154` — ReLU-MLP column strips round-trip accumulators through memory

Per merged column per token: 4×(`vld1q_s32` + `vmlal` + `vst1q_s32`) against `out[t][64]` — the accumulators never stay in registers across columns (8 memory ops per 16 weights per token). The merge-walk min-scan (cols.h:127-129) is also a branchy scalar loop. **Fix:** for the common `nt <= 2` case keep the 16 int32x4 accumulators in registers (they fit) and store once per chunk; make column-min selection branchless.

### PERF-8 (Medium) — lazy env-cache statics initialize concurrently from pool workers (~15 sites)

`deq_scalar_mode()`/`q4_dot_serial_mode()`/the `fused` static (quant.c:66-70, 678-685, 852-856), qmat.c:451-458/567-571, rt.h:52-58, qwen4.c:1778-1782 and friends can first-execute inside `run_rows` on multiple pool threads simultaneously. The written value is idempotent and int stores don't tear on AArch64 — benign in practice, but formally a data race, and under `-flto=thin` the compiler may assume single initialization. (Same family as COR-9.) **Fix:** one-time `__attribute__((constructor))` initializer (quant.c already has one at :39-64), or `pthread_once`/atomic flag.

### PERF-9 (Medium) — `src/sme.c:370-371` — 96 KB of stack per `sme_attn_chunk` frame ✅verified

`float S[SA_CHUNK * SA_PAN * SA_ROWS]` (64 KB) + `float16_t P[...]` (32 KB), both fully written before read — no correctness issue today, but a landmine if the function ever runs on a pool worker or async thread with a small stack (bionic pthread stacks are modest). **Fix:** move S/P into the per-thread scratch arena (`rt_sget`, rt.h:59-63) or a `__thread` buffer.

### PERF-10 (Medium) — threading: static work splits on the asymmetric cluster; idle workers on small matrices

`quant_worker`/`pair_worker`/`sa_worker`/`cols_in_worker` use static `n*tid/nt` splits (rt.h:288, 300, 310-311; cols.h:55) while every matvec path uses dynamic atomic pulls. On the 2.6×-asymmetric cluster the slow cores gate activation quantization and SME A-packing — and `sa_worker` runs before *every* SME-eligible matrix, so the imbalance is paid repeatedly. Also `rt_run_tasks`' 16-row chunk floor (rt.h:276) means an `n_out=64` matrix on 8 threads yields 4 chunks — half the pool idles, each still paying a wake + barrier. **Fix:** dynamic chunk pull (like the matvec paths) or 1:2.6-weighted splits; shrink the floor or run inline when `rows < 16*nth`.

### PERF-L1..L5 (Low)

- **L1** — `q4_dot_f32_4r_mt` silently truncates `nt > 3` (quant.c:825-830); today's caller caps `ntok <= 2` and quant.h:183 documents it, but the contract is implicit — add `assert(nt <= 3)`.
- **L2** — `q4_matvec` (quant.c:2235-2243) is dead in production and per-row slow; keep for tests or route through batching.
- **L3** — `kv_cache.c` encode/decode is fully scalar with per-element branches and double conversions (167-176, 188-322); no production callers yet (latent until quantized KV is enabled), then it sits on the per-append/per-attend hot path — the inner loops map 1:1 to NEON (`vabsq`/`vmaxvq` amax, `vcvtnq_s32_f32` quantize).
- **L4** — output scatter in `run_rows` p8/p8i8 paths copies 32 B per (8-row group × token) (rt.h:183, 197); a strided-out kernel variant would remove it. Minor.
- **L5** — `iq1_hl_mt`/`iq2xxs_hl_mt` rebuild the 4-float `s4` scale vector per (token, ib) (quant.c:1352-1354, 1403-1405, 1448); ~4-6 ops per ib saved by keeping a running vector.

### 6.6 Threading correctness check (passed)

The plain (non-atomic) `p->fn/arg/n/run_nt` dispatch fields are written before the seq_cst `wgen` bump and read after an acquire load (pool.c:169, 193-196, 361-370) — happens-before correctly established; `pool_stop_workers` (214-223) covers parked *and* spinning workers; no lost-wake or torn-dispatch path found. The bounded WFE park with cntvct wall-clock bound (pool.c:87-104) and the per-worker 64-byte-aligned args (pool.c:247) are well-engineered. The contended completion counter sits on its own cache line with an explicit false-sharing comment (pool.c:48-50).

---

## 7. Build system, CI & repo hygiene

### BUILD-1 (High) — the test expansion is uncommitted; a fresh clone cannot run `make test`

HEAD's Makefile expects 32 tests; the working tree's Makefile + `run_tests.sh` + 8 new test files are what make 40 pass. `test_cli` is a **hard break**: its Makefile rule depends on the `fold8` target and copies `tools/test_cli.sh` (untracked) — committing the test files without the Makefile changes (or vice versa) leaves contributors and CI building a broken test set. **Fix:** commit Makefile + run_tests.sh + all 8 test files as one atomic change.

### BUILD-2 (Medium ✅verified) — Makefile `-j` race in the `test_cli` recipe

```make
$(TDIR)/test_cli: tools/test_cli.sh fold8
	cp $< $@
	chmod +x $@
```

No `mkdir -p $(@D)`: only the lib-object rules (line 44) and `random.bin` (line 81) create `tools/out/test`, so under `make -j4` the `cp` can run before the directory exists. **Fix:** add `@mkdir -p $(@D)` to the recipe.

### BUILD-3 (Medium) — hardcoded `-march`, no ISA guards for dotprod/fp16/bf16/i8mm

`CFLAGS ?= -O3 -march=armv8.2-a+fp16+dotprod+i8mm+bf16` assumes the target ISA at compile time. `src/sme.c` correctly guards SME with a runtime HWCAP check (sme.c:14-24, `noinline` + compiler barrier so `svcntsw()` can't be read before the test — textbook), but the base-ISA features have no runtime guard: running the binary on a CPU without i8mm/BF16 is an illegal-instruction crash, and CI runners must support the full ISA. CONTRIBUTING.md documents the requirement ("the build needs a CPU with i8mm and BF16") — acceptable for a single-device project, but a `__builtin_cpu_supports`-style guard or at least a startup ISA check would turn a crash into a message. Also: the CI workflow comment says "The engine itself is Android-only and is not built here", yet `make test` pulls in the `fold8` target via `test_cli` — src/ has no Android-only headers (only miniaudio's guarded `<android/log.h>`), so either the comment is stale or the dependency graph is.

### BUILD-4 (Medium) — no model-free coverage for the largest attack surface in committed CI

`gguf.c` parses untrusted files (SECURITY.md's own threat model: "a crash or memory error caused by a crafted model file") with no test feeding it bad bytes; `json.c` edge cases are only reachable through jrule/chat tests; `gpu.c` has zero automated coverage (the OpenCL probe needs real Adreno hardware); `qmat.c` is linked into every test binary but never directly tested. The working tree's new `test_server_http.c` is the only CI-able server test and is uncommitted; `tools/test_server.py` (16 checks, all three API formats) requires a real model and can never run in CI. **Fix:** commit `test_server_http.c`; add a synthetic malformed-GGUF test (truncated/oversized/bad-magic), a direct `test_json`, and document `tools/gpu/opencl_test.sh` as a manual gate in docs/testing.md.

### BUILD-5 (Medium ✅verified) — vendored-file prerequisites not tracked; vendor sync script missing

The `$(TP)` rule compiles `wuffs-image.c`/`wuffs-v0.4-impl.c`/`miniaudio.c` but does not list their headers (`wuffs-config.h`, `miniaudio.h`) as prerequisites — editing a header won't trigger a rebuild. And `wuffs-v0.4.c:1` ("trimmed by scripts/sync_vendor.py") and `wuffs-config.h:7` ("generated by scripts/sync_vendor.py, do not edit") reference a script that **does not exist in the repo** — the 2 MB trimmed file cannot be regenerated or audited for what was cut. **Fix:** add headers to the rule; ship the sync script or replace the comments with the actual trim recipe.

### BUILD-6 (Medium) — no sanitizers, no lint, no CI concurrency control

No ASan/UBSan job anywhere — the code does heavy pointer arithmetic on quant blocks, raw HTTP parsing, and mmap-guard-page tests (test_xpack_sme.c): ideal sanitizer targets. No `.clang-format`/`.clang-tidy`/shellcheck config despite CONTRIBUTING.md promising "add no new compiler warnings" (unenforced — the one current warning, DEAD-1 below, shows drift is possible). No `concurrency:` group to cancel superseded PR runs. **Fix:** add an ASan/UBSan `make test` job (the unit tests are model-free by design — they fit), a lint config, and `concurrency`.

### BUILD-7 (Low)

- `test_vk` fails instead of skipping when Vulkan is absent (it is in `TESTS_MODEL`, gated by wildcard, but on a machine with the lib and no GPU it fails rather than exit-77).
- Vestigial `libvulkan-dev` install in CI: `src/vk.c` dlopens the loader (no Vulkan headers included) and `test_vk` is excluded from `make test` — nothing in the CI path needs the package.
- Dead code: `kv_cache.c` and `vk.c` have no production callers (grep-verified) — keep if intentional future work, label them.
- `/fold8.*` in `.gitignore` matches nothing any script builds — harmless leftover.

---

## 8. Documentation findings

### DOC-1 (Medium) — three different test counts

`docs/testing.md:5` says "**28 tests**"; `README.md:87` says "**32 unit tests**" (matches HEAD: 35 tracked `test_*.c` − 3 `TESTS_MODEL`); the working tree builds **40** (verified by running it). The uncommitted test additions will stale the count again. **Fix:** regenerate counts from `make -n test`, or drop the number and say "the full unit-test suite".

### DOC-2 (Low ✅verified) — `docs/switches.md` documents env vars the code never reads

- Line 9: `-t` claims env `FOLD8_THREADS` — no such `getenv` exists anywhere in the codebase (threads is CLI-only; `env_double()` callers at main.c:1624-1634 use explicit names).
- Line 13: `--cpu-period` claims env `FOLD8_CPU_PERIOD`; the code reads `FOLD8_CPU_PERIOD_MS` (main.c:1629).

### DOC-3 (Low) — env-var coverage is 31 of 246

The code reads ~246 distinct `FOLD8_*` environment variables; `docs/switches.md` documents 31. Many undocumented ones are debug knobs (`*_TRACE`, `*_PROF`, `*_DUMP`), but several are behavioral tuning knobs used by the project's own tooling (e.g. `FOLD8_HOT_EXPERTS` is set inside `tools/quality.sh`). **Fix:** either document the behavioral subset or add a one-line "debug/trace knobs are undocumented and may change" note.

### DOC-4 (Low) — `docs/design.md` reads as historical

It describes an earlier architecture ("Kernel-fast-path status (2026-12-17)", GPU-offload-centric conclusions) with no mention of the Phase 0-5 state (server, SME attention, NPU prefill defaults). The README discloses this (line 104: dated logs record earlier states), but `design.md` is linked as the primary engine-design doc. **Fix:** a "superseded by README §Current state" banner at its top.

### DOC-5 (Low) — DEAD-1: the build's only warning

`src/server.c:636` — `srv_json_has_nul` is an unused wrapper (the live path is `srv_json_has_nul_except`). Remove it or use it; CONTRIBUTING's "no new warnings" promise is otherwise being kept (the tree is at exactly one warning).---

## 9. Strengths worth keeping

These patterns are above the bar for typical projects of this size; future refactors should preserve them.

1. **`src/sme.c:14-24` — textbook HWCAP guard.** `sme_available()` is `noinline` with an `__asm__ volatile("")` barrier and a comment explaining exactly why: inlined, the compiler could read the vector length *before* the hwcap test — an illegal instruction on non-SME CPUs. This is what makes `make test` safe on SME-less hardware (tests return 77 → SKIP).
2. **`kv_cache.c` — reference defensive sizing arithmetic.** Every product goes through checked helpers (`mul_size`/`add_size`), the fp16 codec handles NaN/inf/subnormal/round-up-to-normal correctly, `round_i` validates after rounding and before the int cast, `effective_scale` clamps to fp16 max so dequant can never produce inf/NaN, and the asymmetric quantizer re-derives the zero point from the *stored* scale in double precision — with a comment explaining why.
3. **`expert_cache.c` — careful in-flight lifetime protocol.** The `in_flight`/`pinned` split means eviction can never free a blob that a pread is landing in or compute is reading; every failure path returns the blob via `blob_put` before rejecting; the arena marks each segment's last unit so no blob straddles segments; the header documents the pointer-validity invariant.
4. **`qwen4.c:2855-2864` — load-time config whitelisting.** `read_cfg` validates the exact model configuration (`n_embd != 2048 || head_dim != 256 || ...`) *before* any fixed-size buffer is used — this is what makes the many `sel[8]`/`ch[ENGINE_STEP]`/`ex[512]` arrays throughout qwen4.c sound. Keep gating every fixed-size consumer behind load-time validation.
5. **`pool.c` — correct park/wake protocol.** seq_cst `waiting` store + generation recheck + futex atomic re-check closes the lost-wakeup window in both interleavings; shutdown covers parked and spinning workers; dispatch metadata is published with a seq_cst RMW paired by the worker's acquire load — correct on ARM64 without over-using atomics on the hot path.
6. **Server framing & origin hardening** (working tree): duplicate-CL/TE rejection with explanatory comments, layered `host_is_local`/`origin_is_local` parsing with RFC 6761 handling and DNS-rebinding checks, 30 s deadline + poll + socket timeouts against slowloris, NUL-in-header rejection, 403-with-explanation for non-local origins.
7. **Session-disk persistence quality** (working tree): atomic write-rename with `posix_fallocate`/`msync`/`fsync`, 0700/0600 with ownership checks, `O_NOFOLLOW` everywhere, magic+model+size+whole-file checksum on load, transient-vs-corrupt distinction with bounded retries — and now overflow-safe layout math throughout.
8. **Kernel engineering culture:** multi-token weight reuse in the hl kernels with per-token arithmetic kept expression-for-expression identical to single-token kernels (bit-identity by construction); independent SMMLA/SDOT accumulator chains with the serial-chain pathology explicitly documented and measured; branch-free packed-scale decoding where it matters; `__thread` scratch reuse, dma-buf pinning, and a single mark/restore scratch arena; prefetches placed at measured distances.
9. **Test harness craft:** exit-77-means-skip convention, per-test logs, `TEST_TIMEOUT` override, test-name validation against `eval` injection, `--wrap=pread/close` to test async-IO fallback paths without real I/O errors, mmap guard pages in `test_xpack_sme.c`, and graceful `test-model` gating via `$(if $(wildcard $(MODEL))...)`.
10. **Community & licensing hygiene:** `THIRD_PARTY_NOTICES.md` distinguishes unmodified vs modified copies per file and inlines every license text; `SECURITY.md` has a concrete threat model and private-reporting path; no committed binaries; `CONTRIBUTING.md` obligates contributors to register copied code.

---

## 10. Prioritized action plan

Ordered by (value × risk reduction) / effort. Perf items assume the existing measurement culture: A/B with `tools/ab.sh`, gate with `tools/quality.sh` (KL ≤ 0.02 rows) and `tools/regress.sh` md5s.

### P0 — correctness, small diffs (each ≤ a few lines)

| # | Fix | File | Effort |
|---|---|---|---|
| 1 | COR-1: add `qwen4_spec_reject(m, hist[pos]);` before `return -1` in the second-draw failure path | src/engine.c:122 | 1 line |
| 2 | COR-2: clamp `T - 1` against the allocated `nck` rows (or derive `nck` from max T) in `qwen4_eval_verify_k` | src/qwen4.c:10385 | ~3 lines |
| 3 | COR-3: move the consolidated OOM check before the rope-table writes; check `m->L` calloc | src/model.c:297,344-361 | ~10 lines |
| 4 | COR-4: `if (cs < want) break;` in the Tier-1 chunk halving loop | src/qwen4.c:1327-1341 | 1 line |
| 5 | COR-7: move the `p >= n_ctx` check before the `mm_pos[p-1]` read | src/qwen4.c:4052 | 1 line |
| 6 | COR-5: free `x_i8_lo`; call `npu_gdn_shutdown()` in `qwen4_free` | src/qwen4.c:3693 | 2 lines |
| 7 | COR-12: validate `head_dim % 8 == 0` at load | src/model.c:284 | 1 line |
| 8 | DEAD-1: remove unused `srv_json_has_nul` (clears the last compiler warning) | src/server.c:636 | 3 lines |

### P1 — process & repo (do first; everything else depends on a committed baseline)

| # | Fix | Effort |
|---|---|---|
| 1 | BUILD-1: commit Makefile + run_tests.sh + the 8 new test files as one atomic change | small |
| 2 | BUILD-2: `@mkdir -p $(@D)` in the `test_cli` recipe | 1 line |
| 3 | BUILD-5: track vendored headers in the `$(TP)` rule; ship or remove the `scripts/sync_vendor.py` references | small |
| 4 | DOC-1/2/3: fix test counts, the two phantom env vars, add a debug-knobs note to switches.md | small |
| 5 | Build the P0 fixes on top of the committed baseline so they ship with a green `make test` | — |

### P2 — security hardening (server is the only network-facing surface)

| # | Fix | File |
|---|---|---|
| 1 | SEC-1: incremental CRLF scan (track last-scan position; only scan newly received bytes) | src/server.c:479-499 |
| 2 | SEC-3: graceful OOM handling in the server path (503 instead of `abort()`); bound DOM nodes per request; fix the overwrite-then-abort realloc patterns (main.c:152, media.c:208, chat.c:603) | src/json.c, server.c |
| 3 | SEC-4: replace the insertion sort in `key_order` with `qsort`; cap schema size at the request boundary | src/chat.c:160 |
| 4 | SEC-2: loud startup warning (or opt-in flag) when `--host` is non-loopback; README/SECURITY note | src/server.c:1757 |
| 5 | BUILD-4: commit `test_server_http.c`; add malformed-GGUF and direct-JSON tests | tools/ |
| 6 | BUILD-6: ASan/UBSan CI job (unit tests are model-free by design), lint config, `concurrency` group | .github/ |

### P3 — performance (measure each with ab.sh + quality.sh before/after)

| # | Fix | Expected value |
|---|---|---|
| 1 | PERF-1: cache SME weight repack per matrix (or prepack the `pk_unp` formats at load) | High — removes per-token repack on decode for IQ4_XS/IQ2_S/IQ3_S/Q6_K/IQ4_NL |
| 2 | PERF-2: hoist per-superblock delta/sidecar conversions out of the `ib` loops (PREP + body split) | High — 8× fewer scalar loads + FCVTs on five quant formats |
| 3 | PERF-3: migrate fused/kq8 kernels to `km_unpack16` (+ honor `FOLD8_KQ_PRE` sidecar) | Medium-High — branch-free scale decode in the hottest Q4_K/Q5_K loops |
| 4 | PERF-10: dynamic work splits for quantize/SME-A-pack workers; smaller chunk floor for small matrices | Medium — recovers the asymmetric cluster |
| 5 | PERF-6: table-based `log2(1+2^d)`; bitmask prefetch dedup | Medium — removes hundreds of libm calls/token |
| 6 | PERF-4: vectorize F16/BF16 dot branches into the canonical 16-lane order | Medium — where those formats are hot |
| 7 | PERF-7: register-resident column-strip accumulators for `nt <= 2` | Medium |
| 8 | PERF-8: constructor-based env-cache init (~15 sites; also resolves COR-9) | Medium (formal correctness) |
| 9 | PERF-9: move the 96 KB S/P buffers off the stack into the scratch arena | Medium (robustness) |
| 10 | PERF-5: profile combined LUT footprint under mixed-IQ models; consider int8-grid widening | Medium — profile first |

### P4 — deeper hygiene (when time allows)

- COR-6/8/10/11/13 and SEC-L1..L9 as touched; the formal races (COR-8/9, PERF-8) can be closed in one pass with the `_Atomic` pattern `vsig_on()` already uses.
- `kv_cache.c` NEON vectorization (PERF-L3) *before* quantized KV ships, not after.
- Runtime ISA check or startup message for i8mm/BF16 (BUILD-3).
- `docs/design.md` banner (DOC-4); label dead modules `kv_cache.c`/`vk.c` as intentional future work (BUILD-7).

---

## Appendix A — independent verification notes

### A.1 Audit-claim verification

During the audit, the following agent claims were re-checked directly against the source (all confirmed):

| Claim | Verification |
|---|---|
| Clean build = 1 warning (`srv_json_has_nul`) | `make clean && make -j4` run on-device; warning at server.c:636 confirmed; function confirmed dead (only `srv_json_has_nul_except` is called) |
| 40/40 tests pass | `make test` run on-device: passed 40, failed 0, skipped 0 |
| Test-count drift 28/32/40 | docs/testing.md:5 ("28"), README.md:87 ("32"), working-tree run (40) all confirmed; HEAD tracked-test arithmetic checked via `git ls-files` |
| COR-1 missing rollback | engine.c:100-126 read: `a < 0` path rolls back (line 112), `b < 0` path (122-123) does not |
| COR-2 checkpoint OOB | qwen4.c:10375-10392 (`spec_ck_rows = T - 1`, T ≤ 5) vs 3186-3196 (`nck` from `FOLD8_MTP_K`, default 2) confirmed |
| COR-3 write-before-check | model.c:295-362 confirmed: unchecked calloc + rope writes precede the consolidated check |
| SEC-1 quadratic chunk scan | server.c:352 (`srv_find_crlf` linear), 393/482 (re-scan from same `pos`), 52/379 (64 MB cap) confirmed |
| SEC-2 Host check on non-loopback | server.c:1757-1759 confirmed verbatim |
| SEC-3/4 abort-on-OOM & insertion sort | json.c:104/335/367 confirmed; ~56 `abort()` sites across 13 files counted; chat.c:160-165 insertion sort confirmed |
| SEC-L6..L9, COR-4..13, PERF details | grounded in quoted code from the audit passes (not individually re-run) |
| PERF-9 96 KB stack buffers | sme.c:365-375 confirmed (S 64 KB + P 32 KB, aligned 64) |
| PERF-6 per-lookup libm | expert_cache.c:358-363 + call sites 459/511/807/922 confirmed |
| PERF-8 lazy env statics | quant.c:66-70 confirmed; ~15 sites per the audit pass |
| PERF-7 accumulator round-trips | cols.h:140-158 confirmed (vld1q/vmlal/vst1q per 16 weights) |
| PERF-2 redundant per-ib delta | quant_more.h:28-95 confirmed (`fp16_to_f32(ld16(w0/w1))` inside every `q4x_dec_*`) |
| BUILD-2 test_cli race | Makefile:61-63 confirmed (no `mkdir`; dir created only at :44/:81) |
| BUILD-5 missing sync script | `scripts/` does not exist; references at wuffs-v0.4.c:1, wuffs-config.h:7 confirmed |
| DOC-2 phantom env vars | `FOLD8_THREADS` absent from all code; `FOLD8_CPU_PERIOD` vs `FOLD8_CPU_PERIOD_MS` (main.c:1629) confirmed; env coverage counted 31 documented vs 246 in code |
| No committed binaries | extension audit of all 280 tracked files confirmed |

### A.2 Companion-report verification

The profiling/security/optimization report describing the uncommitted working-tree changes (§3.3–3.4) was spot-checked against the tree on 2026-12-30. **18 of 20 sampled claims confirmed present:**

- audio.c: `-protocol_whitelist file,pipe`, `AUD_MAX_SAMPLES` (60 min @ 16 kHz), poll()-based timeout with SIGKILL, fork/malloc error checks
- media.c: per-process `media_nonce()`, `MEDIA_MAX_BYTES` 512 MiB cap enforced on cache growth
- chat.c: `chat_piece` clamp `if (k > cap - 7) k = cap - 7;` + `memmove` (lines 548-549)
- jrule.c: `begin_dfs(..., uint64_t *vis)` visited bitmap (line 886), `JRULE_MAX_NODES` 8192 / `JRULE_MAX_ALTS` 1024
- gguf.c: `gguf_tensor_fits` (line 77, called with file size at 193), alignment cap/power-of-two check (173), count caps (145)
- session_disk.h: `futimens(fd, NULL)` (line 254)
- pool.c: seq_cst Dekker park/wake (127, 175-180), `pin_self` CPU_SETSIZE bound (149-150)
- qwen4_qsa.h: `pool_max_size()`-based resize (line 428); rt.h: fixed `row[8192]` buffer no longer present
- tok.c: `utf8_dec` continuation-byte validation returning 0xFFFD (lines 44-60)
- vk.c: `DT_NEEDED` entries with `/` or `..` rejected (line 241)
- cols.h: `gs[j >> 5] += v` precompute in `cols_in_worker` (70) consumed in `cols_worker` (193-198), `COLS_PF` prefetch (101, 148), `COLS_CR == 64` path (178)
- dory.c: `gdp_heads` scalar-decay factoring comment (107-113), stack `sbuf[4096]` with malloc fallback (174-176)
- quant.c: `kq8_i8_t1_body` lane-order comment verbatim (2173-2174); `p16_scale` IEEE-754 bit-extraction fast path with `__builtin_expect` (2252-2268, libm only as edge fallback); sme.c: `pow2_scale` same pattern (31-50, comment "avoids libm ilogbf/ldexpf"), `sme_gemm_panel` dead-tile skip `has_t1`/`has_w1` (151-152)
- qwen4.c: `vexpf4`/`vsigmoid4` vectorized softmax/gating (1634-1650, used at 1683, 4201)
- xpack.h: `xp_run_q48_i8` weight prefetch (line 229); async_io.c: `pthread_cond_signal` in the submit path (434)

**Not confirmed / nuanced (2 of 20):**

- *p8_run_i8 weight prefetching* — no `__builtin_prefetch` found in pack8.h (the `xp_run_q48_i8` half of the claim is confirmed at xpack.h:229). Either it landed elsewhere or the claim overstates.
- *`afio_strerror` strerror_r switch* — the fix is present, but the shared `errmsg` buffer and returned pointer remain; COR-13 updated accordingly (the concurrency hazard is only half-fixed).

Benchmark numbers (+30.4% Dory prefill, phase breakdowns, profiler sample counts) were **not independently re-run** in this audit (thermal-sensitive, model-dependent); the test-suite result quoted by the companion report (40/40) matches this audit's own on-device run.

*Report generated 2026-12-30 by a four-track audit (core memory safety, server/security, kernels/performance, build/CI/docs) with independent re-verification of severe claims, integrated with the companion profiling/security/optimization report describing the working-tree changes (claims spot-checked per Appendix A.2). All line numbers refer to the working tree at audit time; they will shift if the uncommitted changes are committed or further modified.*