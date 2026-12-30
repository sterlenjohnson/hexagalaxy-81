# fold8-engine

A from-scratch C inference engine for the Galaxy Z Fold 8 Ultra in Termux, without root.
The repository is `hexagalaxy-81`; the engine and its binary are called `fold8`.

## Why this exists

I saw an X post about an engine that Gemini Neon made on the Fold 8. I wanted to try building
something similar from scratch for the Galaxy Z Fold 8 Ultra and explore local inference without
root.

## Current state (2026-12-29)

This section is current. Detailed design notes, benchmarks, and the historical optimization log
are linked below.

| Model | On disk | Reading (NPU prefill) | Writing, tok/s | Pictures | Sound |
|---|---|---|---|---|---|
| Qwen4-35B-A3B (`UD-IQ1_S`, UD 3.5 ready) | 21.3 GB | **267-278** (1K) / **224-235** (4K) | 20-25 (cool, 64 tok), ~10 over 1,500 tok | yes | as text |
| Gemma 4 E4B QAT (`Q4_0`) | 4.0 GB | **370.1** (`PP512`, 4.8× CPU) / **87.3** (`PP128`) | 16.4 plain / 29.1 code spec / 19.0 prose spec | yes | yes, plus labels |
| Gemma 4 12B QAT (`Q4_0`, flash) | 6.3 GB | **102.8** (`PP512`, 6.3× CPU, 0 ms flash wait) | ~4.0 (flash-streamed) | yes | yes, plus labels |
| Dory 2.0 4B (`Q4_K_M`, 2 loops) | 2.6 GB | **129.6** (`PP512`, 4.1× CPU) / **108.1** (`1.2K`) | 14-19 cool, 12-13 warm | no | as text |
| Inkling 2 Mini (`IQ2_S` / `GQ3`) | 8.4 GB | 19.5 (CPU; 72% MoE experts) | 6.0-7.0 with DSpark (warm) | yes | as text |

Key capabilities:
- **Multi-model HTTP server (`--serve`)**: serves Qwen4, Gemma 4, Dory 2.0, and Inkling 2 over OpenAI, Anthropic, and Ollama endpoints with multi-checkpoints (`FOLD8_CKPTS`), persistent disk resume (`--cache-dir`), guaranteed JSON schema (`response_format` / `format`), and low-memory pressure guard (`FOLD8_MEM_GUARD_MB`).
- **Continuous fractional CPU budgeting & dynamic heat mitigation**: fractional `-t 0.01..max` (e.g. `-t 4.25`), separate `--prefill-t` / `--decode-t` budgets, Docker-style `--cpu-limit 50%`, and `--cpu-dyn=balanced|cool` continuous `.01`-precision ADPF headroom + context-length scaling.
- **Zero-compute prompt-lookup drafting & deterministic cache routing**: `FOLD8_PROMPT_DRAFT=1` across all 4 models and `FOLD8_ROUTE_DET=1` for bit-repeatable Qwen4 cache-aware routing.
- **Unsloth Dynamic 3.5 support**: CPU SMMLA and Hexagon v81 HVX/HMX kernels for `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ1_S/M`, `IQ2_XXS/XS/S`, `IQ3_XXS/S` (`MM_VERSION` 6).

## Build and run

You need the phone, Termux, `clang` and `make`. Model files are not part of this repository.
If you have another Galaxy Z Fold 8 Ultra or another ARM64 Android phone, please
[add your results and share your performance](CONTRIBUTING.md#share-your-performance).

    make
    ./fold8 -m MODEL.gguf --chat                     # /image FILE, /audio FILE, /reset, /exit
    ./fold8 -m MODEL.gguf -p "..." --image a.jpg --audio b.mp3
    ./fold8 -m MODEL.gguf --prefill-t 6 --decode-t 4.25 -p "..."   # full prefill, cooler decode
    ./fold8 -m MODEL.gguf -t 6 --cpu-dyn=balanced -p "..."         # continuous ADPF heat mitigation
    ./fold8 -m MODEL.gguf --serve   # OpenAI, Anthropic, Ollama formats; add --cache-dir DIR to resume conversations after restarts

- **`--serve`** listens on `127.0.0.1:8080`. Web pages may call it only from `localhost`, `*.localhost`, `127.x.x.x` or
  `[::1]` (any port); other origins get a 403. Programs that send no `Origin` header are not affected.
- **Memory**: Qwen4 sizes its expert cache (256 MB to 3 GB) from the memory still available after loading the main
  weights. Closing other apps first gives a larger, faster cache. `FOLD8_EXPERT_CACHE_MB` sets the size by hand.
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

`./fold8 --help` lists the command-line options.

## GPU and NPU (optional)

`make` builds only the Android program. The DSP libraries are built separately and need the
Hexagon SDK (default `$HOME/hexsdk/6.7.0.0`, or set `HEXAGON_SDK_ROOT`).

- **`--gpu`** uses the Adreno GPU through OpenCL. Run `tools/gpu/run_opencl_test.sh` once to copy
  the vendor graphics libraries into `tools/gpu/out/icd`, then start `fold8` with
  `OCL_ICD_VENDORS=$PWD/tools/gpu/out/icd LD_LIBRARY_PATH=$PWD/tools/gpu/out/icd`.
- **`--npu`** needs `tools/htp/out/fastrpc_lib`, which `tools/htp/run_fastrpc_test.sh` builds.
- **NPU prompt reading** is on by default for **Qwen4** (~270 tok/s at 1K, ~230 at 4K), **Gemma 4 E4B** (370 tok/s at 512),
  **Gemma 4 12B** (103 tok/s at 512, flash-streamed), and **Dory 2.0** (130 tok/s at 512).
  `FOLD8_NPU_MM=0` (or per-model `FOLD8_NPU_GDN=0`, `FOLD8_DORY_NPU=0`, `FOLD8_GEMMA_NPU=0`) falls back to CPU.
  `INSTALL=1 sh tools/htp/build_npu_mm.sh MODEL.gguf` builds, verifies and installs `libhmxgdn_skel.so` (`MM_VERSION` 6).
  It needs an `llvm-mc` with HMX support and a copy of hexagon-qwen4 in `~/refs/hexagon-qwen4`. Without the library the engine
  stays cleanly on the CPU.

## Source layout

Sources: `src/qwen4.c`, `src/gemma.c`, `src/ink2.c`, `src/dory.c` (models), `src/rt.h`, `src/pack8.h`,
`src/xpack.h`, `src/cols.h`, `src/npu_mm.c`, `src/npu_gdn.c` (shared math, weight layouts, and Hexagon v81 NPU prefill),
`src/pool.c`, `src/cpu_limit.h`, `src/cpu_gov.h`, `src/thermal.h`, `src/route_cache.h`, `src/prompt_draft.h` (runtime & speculation),
`src/engine.c`, `src/server.c`, `src/session.c`, `src/session_disk.h`, `src/jrule.c` (HTTP server, persistence, JSON schema),
`src/enc.h`, `src/vision.c`, `src/audio.c`, `src/gemma_enc.c`, `src/media.c` (pictures and sound).

## Documentation

The dated logs and the limitations page record earlier states. Where their speeds or limits
differ from the table above, the table is newer.

- [Engine design, device notes, and TL;DR](docs/design.md)
- [Validation and benchmarks](docs/validation-benchmarks.md)
- [Testing](docs/testing.md)
- [Reading prompts on the NPU](docs/npu-matmul.md)
- [Runtime switches and CLI reference](docs/switches.md)
- [Long prompts on the CPU](docs/long-prompts.md)
- [Optimization log: 2026-12-17 to 2026-12-19](docs/optimization-2026-12-17-19.md)
- [Optimization log: 2026-12-20 to 2026-12-22](docs/optimization-2026-12-20-22.md)
- [Hexagon NPU and FastRPC](docs/hexagon.md)
- [Limitations and reproduction](docs/limitations-reproduce.md)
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
