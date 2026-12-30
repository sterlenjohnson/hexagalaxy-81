# fold8-engine

A from-scratch C inference engine for the Galaxy Z Fold 8 Ultra (Snapdragon 8 Elite Gen 5 / SM8850, ARMv9 SME, Hexagon v81 CDSP/HMX/HVX) running in Termux without root.
The repository is `hexagalaxy-81`; the engine and its binary are called `fold8`.

## Why this exists

I saw an X post about an engine that Gemini Neon made on the Fold 8. I wanted to try building
something similar from scratch for the Galaxy Z Fold 8 Ultra and explore local inference without
root.

## Current state (2026-12-29)

This section reflects `main` after Phases 0–5. Detailed design notes, benchmarks, and the historical optimization logs are linked under [Documentation](#documentation).

### Supported models & measured speed (Galaxy Z Fold 8 Ultra)

| Model | On disk | Reading (NPU prefill, tok/s) | Writing, tok/s | Pictures | Sound |
|---|---|---|---|---|---|
| Qwen4-35B-A3B (`UD-IQ1_S`, UD 3.5 ready) | 21.3 GB | **267–278** (1K) / **224–235** (4K) | 20–25 (cool, 64 tok), ~10 over 1,500 tok | yes | as text |
| Gemma 4 E4B QAT (`Q4_0`) | 4.0 GB | **370.1** (`PP512`, 4.8× CPU) / **87.3** (`PP128`) | 16.4 plain / 29.1 code spec / 19.0 prose spec | yes | yes, plus labels |
| Gemma 4 12B QAT (`Q4_0`, flash) | 6.3 GB | **102.8** (`PP512`, 6.3× CPU, 0 ms flash wait) | ~4.0 (flash-streamed) | yes | yes, plus labels |
| Dory 2.0 4B (`Q4_K_M`, 2 loops) | 2.6 GB | **129.6** (`PP512`, 4.1× CPU) / **108.1** (`1.2K`) | 14–19 cool, 12–13 warm | no | as text |
| Inkling 2 Mini (`IQ2_S` / `GQ3`) | 8.4 GB | 19.5 (CPU; 72% MoE experts) | 6.0–7.0 with DSpark (warm) | yes | as text |

### Highlights

- **Hexagon v81 NPU prefill (`MM_VERSION` 6):** On by default for Qwen4, Gemma 4 E4B & flash-streamed 12B, and Dory 2.0. Unpacks GGUF weights directly on HVX and multiplies on HMX FP16 with zero weight duplication in RAM (unified 36 MB staged dma-buf for dense models; clean CPU fallback if the DSP library is absent).
- **Unsloth Dynamic 3.5 & quant coverage:** CPU NEON/SMMLA/SME and Hexagon v81 HVX/HMX kernels for `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, and `IQ3_S` (plus CPU `IQ4_XS` / `GQ3` / `BF16`). Covers UD 3.5 `UD-IQ1_S`, `UD-IQ1_M`, `UD-IQ2_XXS`, `UD-IQ2_XS`, and `UD-Q2_K_XL`.
- **Multi-model HTTP server (`--serve`):** Serves all four model families behind OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`), Anthropic (`/v1/messages`, `/v1/messages/count_tokens`), and Ollama (`/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/ps`) endpoints. Includes multi-checkpoints (`FOLD8_CKPTS`), owner-only persistent disk resume (`--cache-dir`), guaranteed JSON schema decoding (`response_format` / `format` / `output_config.format`), and a low-memory guard (`FOLD8_MEM_GUARD_MB`).
- **Continuous fractional CPU budgeting & dynamic heat mitigation:** Any `.01`-precision CPU budget (`-t 0.01..max`, e.g. `-t 4.25`), separate `--prefill-t` / `--decode-t` splits, Docker-style duty caps (`--cpu-limit 50%`), and `--cpu-dyn=balanced|cool` continuous Android ADPF `thermal_headroom()` + context-length scaling.
- **Speculative decoding & deterministic routing:** MTP speculative decoding on Qwen4 and Gemma 4, zero-compute prompt-lookup drafting (`FOLD8_PROMPT_DRAFT=1`) across all four models, ADPF thermal draft pacing (`FOLD8_THERMAL_PACE=1`), and bit-repeatable cache-aware MoE routing (`FOLD8_ROUTE_DET=1`).

## Build and run

You need the phone, Termux, `clang`, and `make`. Model files are not part of this repository.
If you have another Galaxy Z Fold 8 Ultra or another ARM64 Android phone, please
[add your results and share your performance](CONTRIBUTING.md#share-your-performance).

```sh
make
./fold8 -m MODEL.gguf --chat                     # /image FILE, /audio FILE, /reset, /exit
./fold8 -m MODEL.gguf -p "..." --image a.jpg --audio b.mp3
./fold8 -m MODEL.gguf --prefill-t 6 --decode-t 4.25 -p "..."   # full prefill, cooler decode
./fold8 -m MODEL.gguf -t 6 --cpu-dyn=balanced -p "..."         # continuous ADPF heat mitigation
./fold8 -m MODEL.gguf --serve --cache-dir ~/.cache/fold8       # OpenAI / Anthropic / Ollama server
```

Run `./fold8 --help` for all CLI flags, or see [docs/switches.md](docs/switches.md) for the complete table of CLI flags and environment variables.

### CPU budgeting & dynamic thermal governor

Fractional thread budgets (`-t 4.25`) run `ceil(t)` active threads with barrier-aligned duty pacing so idle workers sleep on futexes instead of spinning. Compared to Docker-style full-width throttling (`-t 6 --cpu-limit 50%`), fractional `-t` is **+34–45% faster** at 300% CPU and **2.05× faster** at 150% CPU on Qwen4 because fewer active threads share cache and stall less.

| Mode | Example | Behavior |
|---|---|---|
| Fractional threads | `-t 4.25` | `0.01..max` continuous CPU target using `ceil(t)` active workers |
| Phase split | `--prefill-t 6 --decode-t 4.25` | Full speed on prompt prefill, lower heat during decode |
| Docker-style duty cap | `-t 6 --cpu-limit 50%` | Full-width bursts paced over `--cpu-period` (default 25 ms) |
| Dynamic thermal + ctx | `-t 6 --cpu-dyn=balanced` | Continuously adjusts fractional CPUs (`.01` steps) from ADPF headroom & context length |
| Cool target | `-t 6 --cpu-dyn=cool --thermal-target 0.82` | Actively scales down toward `--cpu-dyn-min` to cool the SoC and lift CPU frequency caps |

### Server, media, and model notes

- **`--serve`** listens on `127.0.0.1:8080`. Web pages may call it only from `localhost`, `*.localhost`, `127.x.x.x`, or `[::1]` (any port); other origins get a `403`. Clients that send no `Origin` header are unaffected.
- **Persistent sessions (`--cache-dir DIR`)**: saves KV + recurrent state checkpoints (`0600`/`0700`, checksummed, fingerprinted to model + layout, capped by `--cache-size-mb`, default 2048 MB) so conversations resume across server restarts without re-prefilling.
- **Memory**: Qwen4 sizes its expert cache (256 MB to 3 GB) from `MemAvailable` after loading dense weights (`FOLD8_EXPERT_CACHE_MB` overrides). In server mode, `FOLD8_MEM_GUARD_MB` (default `1300`) automatically shrinks the expert cache and trims checkpoints under memory pressure.
- **Pictures**: require the model's `mmproj-*.gguf` next to it (or `--mmproj`). `--image-tokens` trades detail for speed.
- **Sound**: requires `whisper-*.gguf` and `ast-*.gguf` in a `hearing` folder next to the model folders (or `--whisper`, `--sounds`). Gemma 4 ingests the audio directly and only uses sound labels. WAV, MP3, and FLAC are decoded natively; other formats use `ffmpeg`.
- **Gemma 4**: auto-loads `mtp-*.gguf` when next to the model (`--no-mtp-spec` disables); streams layers from flash with `O_DIRECT` when models like 12B exceed RAM (`GEMMA_FLASH`).
- **Dory 2.0**: runs 2 loops by default (`--loops 1` to `4`). On 40 short questions, 1 loop scored 28/40 while 2, 3, and 4 loops scored 35/40 each.
- **Encoders**: run on the CPU's SME matrix unit (~1,000 GMAC/s), loaded before the language model and closed afterward to stay within phone RAM.
- **NPU rounding**: NPU FP16 and CPU FP32 prefill round differently, so greedy wording can occasionally diverge on near-ties; each path repeats deterministically on its own. Keep the `fold8` binary inside this repository directory so FastRPC can locate the DSP library.

## GPU and NPU (optional)

`make` builds only the Android executable. DSP libraries are built separately and require the Hexagon SDK (default `$HOME/hexsdk/6.7.0.0`, or set `HEXAGON_SDK_ROOT`).

- **NPU prompt reading (default on):** accelerates **Qwen4** (267–278 tok/s at 1K, 224–235 at 4K), **Gemma 4 E4B** (370.1 tok/s at 512), **Gemma 4 12B** (102.8 tok/s at 512, flash-streamed), and **Dory 2.0** (129.6 tok/s at 512). Set `FOLD8_NPU_MM=0` (or per-model `FOLD8_NPU_GDN=0`, `FOLD8_DORY_NPU=0`, `FOLD8_GEMMA_NPU=0`) to stay on CPU.
  Run `INSTALL=1 sh tools/htp/build_npu_mm.sh MODEL.gguf` to build, verify, and install `libhmxgdn_skel.so` (`MM_VERSION` 6; requires an HMX-capable `llvm-mc` and `~/refs/hexagon-qwen4`). Without the library, `fold8` falls back cleanly to CPU.
- **`--npu`:** offloads routed-expert `IQ1_S` decode matvecs via `tools/htp/out/fastrpc_lib` (built by `tools/htp/run_fastrpc_test.sh`).
- **`--gpu`:** uses the Adreno GPU through OpenCL. Run `tools/gpu/run_opencl_test.sh` once to populate `tools/gpu/out/icd`, then run with `OCL_ICD_VENDORS=$PWD/tools/gpu/out/icd LD_LIBRARY_PATH=$PWD/tools/gpu/out/icd`.

## Testing

```sh
make test                      # 32 unit tests (no model file, GPU, or NPU required)
sh tools/regress.sh            # 10-case end-to-end regression suite across all 4 models (CPU & NPU)
python3 tools/test_server.py   # OpenAI, Anthropic, and Ollama HTTP API + persistence + JSON schema tests
```

See [docs/testing.md](docs/testing.md) for quality gates (`tools/quality.sh`, `tools/ask.py`) and paired thermal A/B benchmarking (`tools/ab.sh`).

## Source layout

- **Models:** `src/qwen4.c`, `src/gemma.c`, `src/ink2.c`, `src/dory.c`
- **Math, quant & NPU prefill:** `src/quant.c`, `src/quant_more.h`, `src/quant_iq3.h`, `src/sme.c`, `src/rt.h`, `src/pack8.h`, `src/xpack.h`, `src/cols.h`, `src/npu_mm.c`, `src/npu_gdn.c`, `tools/htp/npu_mm.h`, `tools/htp/npu_moe.h`, `tools/htp/npu_hc.h`
- **Runtime, CPU governor & speculation:** `src/pool.c`, `src/cpu_limit.h`, `src/cpu_gov.h`, `src/thermal.h`, `src/route_cache.h`, `src/prompt_draft.h`, `src/expert_cache.c`, `src/async_io.c`
- **HTTP server, persistence & schema:** `src/engine.c`, `src/server.c`, `src/session.c`, `src/session_disk.h`, `src/chat.c`, `src/json.c`, `src/jrule.c`
- **Vision & audio:** `src/enc.h`, `src/vision.c`, `src/audio.c`, `src/gemma_enc.c`, `src/media.c`

## Documentation

The dated logs record earlier states; where numbers differ from the table above, this README is newer.

- [Runtime switches and CLI reference](docs/switches.md)
- [Reading prompts on the NPU](docs/npu-matmul.md)
- [Engine design, device notes, and TL;DR](docs/design.md)
- [Validation and benchmarks](docs/validation-benchmarks.md)
- [Testing](docs/testing.md)
- [Long prompts on the CPU](docs/long-prompts.md)
- [Hexagon NPU and FastRPC](docs/hexagon.md)
- [Limitations and reproduction](docs/limitations-reproduce.md)
- [Optimization log: 2026-12-17 to 2026-12-19](docs/optimization-2026-12-17-19.md)
- [Optimization log: 2026-12-20 to 2026-12-22](docs/optimization-2026-12-20-22.md)
- [Development log: 2026-12-23 to 2026-12-26](docs/development-2026-12-23-26.md)
- [Hardware research](docs/quant-hardware.md) and [kernel hardware map](docs/kernel-hw-map.md)

## Credits

- The NPU GDN path wraps [`afsozer/hexagon-qwen4`](https://github.com/afsozer/hexagon-qwen4) by
  Alpaslan Fatih Sozer (MIT license). `src/qwen4_dflash2.h` and parts of `tools/htp/ref_tests` are
  copied from it.
- The quantization codebooks come from llama.cpp / ggml (MIT license), which was also the reference
  for the model code.
- Picture and sound files are decoded with Wuffs and miniaudio, in `src/third_party`.

Their license texts are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

MIT, see [LICENSE](LICENSE). The third-party parts listed above keep their own licenses.
