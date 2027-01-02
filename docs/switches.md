# Runtime Switches & CLI Reference

Single reference table of active environment switches and runtime controls across `fold8` (2026-12-29). Defaults are tuned for the Galaxy Z Fold 8 Ultra (SM8850, Hexagon v81, ARMv9 SME).

## CPU Budgeting & Dynamic Thermal Governor (CLI + Env)

| Flag | Env Var | Default | Meaning |
|---|---|---|---|
| `-t <f>` | `FOLD8_THREADS` | `min(CPUs, 6)` | Integer or continuous fractional CPUs (`0.01..max`, e.g. `4.25` = 425% CPU) |
| `--prefill-t <f>` | `FOLD8_PREFILL_T` | same as `-t` | Separate CPU budget during prompt prefill |
| `--decode-t <f>` | `FOLD8_DECODE_T` | same as `-t` | Separate CPU budget during token generation |
| `--pt <f>`, `--pr` / `--prt <f>` | `FOLD8_PT`, `FOLD8_PR` / `FOLD8_PRT` | auto | Per-core-type fractional threads: Performance (`pt`, `0` or `0.01..6` on SM8850 `cpu0-5`) and Prime (`pr`/`prt`, `0` or `0.01..2` on SM8850 `cpu6-7`); `0` disables a tier and pins active workers (caller gets fastest tier) |
| `--prefill-pt/pr/prt <f>` | `FOLD8_PREFILL_PT/PR/PRT` | inherit `--pt/pr` | Separate Performance / Prime core budgets during prompt prefill (switches thread count & core affinity live on phase change) |
| `--decode-pt/pr/prt <f>` | `FOLD8_DECODE_PT/PR/PRT` | inherit `--pt/pr` | Separate Performance / Prime core budgets during token decode |
| `--cpu-limit <v>` | `FOLD8_CPU_LIMIT` | off | Docker-style duty cap (`50%` of the phase budget, after `--cpu-dyn-max` in dynamic modes, or `3.0` CPUs); binding caps use full-width bursts in fractional/HYBRID mode |
| `--prefill-cpu-limit <v>`, `--decode-cpu-limit <v>` | `FOLD8_PREFILL_CPU_LIMIT`, `FOLD8_DECODE_CPU_LIMIT` | inherit `--cpu-limit` | Separate Docker-style CPU caps for prefill vs decode |
| `--pt-limit <v>`, `--pr-limit` / `--prt-limit <v>` | `FOLD8_PT_LIMIT`, `FOLD8_PR_LIMIT` / `FOLD8_PRT_LIMIT` | off | Per-core-type Docker-style CPU caps (e.g. `--pt 6 --pt-limit 50% --pr 2`) |
| `--cpu-topo <spec>` | `FOLD8_CPU_TOPO` | auto-detect | Override sysfs core-tier classification (e.g. `p:0-5;pr:6,7`) |
| `--tune <auto\|off>` | `FOLD8_TUNE` | `off` | Hardware-tuned core-tier preset (SM8850: `4P+2Pr` when `-t`/`--pt`/`--pr` are unset) |
| `--cpu-period <ms>` | `FOLD8_CPU_PERIOD` | `25` | Barrier-aligned pacing window in ms |
| `--cpu-dyn[=<m>]` | `FOLD8_CPU_DYN` | off | Continuous `.01`-precision dynamic thermal + context governor (`balanced` or `cool`) |
| `--cpu-dyn-style <s>` | `FOLD8_CPU_DYN_STYLE` | `fractional` | `fractional` (`ceil(t)` active threads), `threads` (int only), or `duty` (full-width burst) |
| `--cpu-dyn-min/max <f>` | `FOLD8_CPU_DYN_MIN/MAX` | `1.50` / `max` | Dynamic fractional CPU bounds (`>= 0.01`) |
| `--thermal-target <f>` | `FOLD8_THERMAL_TARGET` | `0.85` | ADPF headroom target for `--cpu-dyn=cool` (`0.30..1.20`) |
| — | `FOLD8_CPU_GOV_LOG` | `0` | Print prefill/decode CPU%, wall/sleep time, and dynamic range at exit |
| — | `FOLD8_CPU_GOV_TRACE` | `0` | Print live `[cpu-gov]` transitions on changes `>= 0.05` CPUs |

## Hexagon v81 NPU Prefill

| Flag | Env Var | Default | Meaning |
|---|---|---|---|
| `--npu-mm <0\|1>` | `FOLD8_NPU_MM` | `1` | Enable Hexagon v81 HMX dense matmul prefill across Qwen4, Dory 2.0, and Gemma 4 |
| `--npu-mint <n>` | `FOLD8_NPU_MM_MINT` | `16` (Qwen4), `128` (Dory, Gemma) | Minimum batch tokens `T` before offloading dense matrices to the NPU |
| `--npu-threads <2..6>` | `FOLD8_NPU_THREADS` | `6` | Active Hexagon DSP worker threads (`1` HMX driver + `1..5` HVX unpack/store workers) |
| `--npu-vote <max\|nom\|svs>` | `FOLD8_NPU_VOTE` | `max` | Hexagon DSP clock/voltage corner vote; mailbox worker auto-drops to `svs` (sleep allowed) after 50 ms idle (e.g. during CPU decode) |
| `--npu-cache-mb <n>` | `FOLD8_NPU_CACHE_MB` | `0` | DSP-mapped `dma_heap` fill-once cache (MB, `0..2048`) for staged GGUF weights (keeps cached tiles resident across loops/batches/chat turns; overflow uses the 2×36 MB double-buffered scratch; `--npu-cache-mb 0` disables auto-cache on Dory) |
| `--npu-stage-threads <1..4>` | `FOLD8_NPU_STAGE_THREADS` | `2` | CPU helper threads for overlapped weight staging into the double-buffered dma-buf |
| `--npu-stage-overlap <0\|1>` | `FOLD8_NPU_STAGE_OVERLAP` | `1` | Overlap CPU weight staging of the next tile/matrix with DSP execution |
| — | `FOLD8_NPU_GDN` | `1` | Qwen4 GDN recurrence + NPU prefill (`0` forces full CPU path) |
| — | `FOLD8_NPU_MOE` | `1` | Qwen4 fused MoE experts on NPU during prefill |
| — | `FOLD8_NPU_HC` | `1` | Qwen4 hyper-connections on NPU during prefill |
| — | `FOLD8_DORY_NPU` | `1` | Dory 2.0 staged NPU prefill (`0` forces CPU SME/NEON prefill) |
| — | `FOLD8_GEMMA_NPU` | `1` | Gemma 4 E4B & 12B staged NPU prefill (`0` forces CPU SME/NEON prefill) |
| — | `FOLD8_NPU_CHECK` | `0` | Qwen4: repeat NPU expert/HC steps on CPU and report relative L2 error |
| — | `FOLD8_NPU_FAIL_AT` | `0` | Fault injection: fail GDN job `n` to verify clean CPU fallback |

## Adreno GPU (OpenCL 3.0)

| Flag | Env Var | Default | Meaning |
|---|---|---|---|
| `--gpu` | `FOLD8_GPU` | `0` (off) | Enable Adreno GPU offload (auto-bootstraps OpenCL ICD via `gpu_prepare_env()` — no manual `OCL_ICD_VENDORS` needed): FlashAttention-2 prefill on Gemma 4 & Dory 2.0, batched `BT=16` dense GEMM when asked for with `FOLD8_GPU_MM=1`, and Qwen4 head/attention/SSM/PLE/router/experts |
| `--gpu-strict` | `FOLD8_GPU_STRICT` | `0` | Fail instead of silently falling back to CPU (implies `--gpu`); also keeps the GPU on attention while heat holds its clock down, which otherwise goes to the CPU |
| `--gpu-mode <m>` | `FOLD8_GPU_MODE` | `all` | Offload scope: `all` (attention + dense/Qwen4), `attn` (FlashAttention-2 prefill + NPU weight pre-staging overlap — ideal alongside NPU dense prefill), `prefill` (attention + prefill dense GEMM), `decode`, or `head` (output `lm_head` on GPU across Qwen4/Gemma4/Dory2) |
| `--gpu-perf <p>` | `FOLD8_GPU_PERF` | `high` | Qualcomm Adreno context perf hint (`CL_CONTEXT_PERF_HINT_QCOM`): `high`, `normal`, or `low` |
| `--gpu-attn-mint <n>` | `FOLD8_GPU_ATTN_MINT` | `32` | Minimum prompt batch tokens `T` before offloading attention to GPU FlashAttention-2 |
| `--gpu-min-macs <n>` | `FOLD8_GPU_MIN_MACS` | `262144` | Minimum `K*M` MACs per matrix for GPU dense matmul offload |
| `--gpu-expert-mb <n>` | `FOLD8_GPU_EXPERT_MB` | `2048` | Resident GPU routed-expert cache budget in MB (`0..4096`) for Qwen4 |
| — | `FOLD8_GPU_GDP` | `0` | Offload Dory 2.0 GDP recurrence (`dory_gdp_m3`, register-resident FP32) to Adreno GPU instead of CPU Chunked WY-GDP |
| — | `FOLD8_GPU_HEAD` | `0` | Force GPU `lm_head` offload on Gemma 4 & Dory 2.0 (also enabled by `--gpu-mode head`) |
| — | `FOLD8_GPU_EXPERTS` | `0` | Offload Qwen4 routed MoE experts to Adreno GPU via `gx.c` (auto-bootstraps OpenCL ICD) |
| — | `FOLD8_GPU_MM` | `0` | Dense matrices of Gemma 4 & Dory 2.0 on the GPU when `--npu-mm 0` (always on with `--gpu-strict` and `--gpu-mode decode`). Off because it is slower: Gemma read at 31 tok/s with it and 63 on four CPU cores |
| — | `FOLD8_GPU_MM_MINT` | `16` | Minimum batch tokens `T` for it |
| — | `FOLD8_OCL_DIR` | auto | Override Adreno OpenCL ICD directory (default auto-detects `tools/gpu/out/icd`) |

## Speculation, Routing, Memory & Server

| Env Var | Default | Meaning |
|---|---|---|
| `FOLD8_PROMPT_DRAFT` | `1` | Zero-compute 4-gram/3-gram prompt-lookup drafting across all 4 models |
| `FOLD8_THERMAL_PACE` | `1` | ADPF thermal-aware speculative draft-length pacing (`0` fixes batch size for reproducibility) |
| `FOLD8_THERMAL_SIM` | unset | Override ADPF thermal level (`0..3`) for testing |
| `FOLD8_ROUTE_SWAP` | `1.0` | Qwen4 cache-aware tail routing threshold (`-1` disables for exact routing) |
| `FOLD8_ROUTE_DET` | `1` | Deterministic per-layer LRU logical cache so `FOLD8_ROUTE_SWAP` repeats bit-exact |
| `FOLD8_ROUTE_CACHE_CAP` | `48` | Per-layer logical cache entries for deterministic routing |
| `FOLD8_EXPERT_CACHE_MB` | auto | Qwen4 expert cache size in MB (auto-sized 256 MB..3 GB from `MemAvailable`) |
| `FOLD8_DENSE_PIN` | `1` | Pin dense weights in Android `/dev/dma_heap/system` dma-bufs (required for Qwen4 NPU) |
| `FOLD8_CKPTS` | `3` | In-memory server session checkpoints (pinning end-of-system-prompt) |
| `FOLD8_MEM_GUARD_MB` | `1300` | Server low-memory guard threshold (shrinks expert cache and trims checkpoints) |
| `FOLD8_PACK8` | `1` | Repack weights into 8-row `pack8` layout for Dory/Gemma/Inkling CPU decode |
| `DORY_PROF` / `GEMMA_PROF` / `INK2_PROF` | `0` | Print per-stage ms/token breakdown for Dory 2.0, Gemma 4, or Inkling 2 |
| `GEMMA_DRAFT` / `GEMMA_PMIN` | `7` / auto | Fix Gemma 4 MTP draft length and minimum acceptance probability |
| `GEMMA_FLASH` / `GEMMA_IO_THREADS` | auto / `2` | Number of Gemma 4 layers streamed from flash (`O_DIRECT`) and reader thread count |
