# Runtime Switches & CLI Reference

Single reference table of active environment switches and runtime controls across `fold8` (2026-12-29). Defaults are tuned for the Galaxy Z Fold 8 Ultra (SM8850, Hexagon v81, ARMv9 SME).

## CPU Budgeting & Dynamic Thermal Governor (CLI + Env)

| Flag | Env Var | Default | Meaning |
|---|---|---|---|
| `-t <f>` | `FOLD8_THREADS` | `min(CPUs, 6)` | Integer or continuous fractional CPUs (`0.01..max`, e.g. `4.25` = 425% CPU) |
| `--prefill-t <f>` | `FOLD8_PREFILL_T` | same as `-t` | Separate CPU budget during prompt prefill |
| `--decode-t <f>` | `FOLD8_DECODE_T` | same as `-t` | Separate CPU budget during token generation |
| `--cpu-limit <v>` | `FOLD8_CPU_LIMIT` | off | Docker-style duty cap (`50%` of the phase budget, after `--cpu-dyn-max` in dynamic modes, or `3.0` CPUs); binding caps use full-width bursts in fractional/HYBRID mode |
| `--cpu-period <ms>` | `FOLD8_CPU_PERIOD` | `25` | Barrier-aligned pacing window in ms |
| `--cpu-dyn[=<m>]` | `FOLD8_CPU_DYN` | off | Continuous `.01`-precision dynamic thermal + context governor (`balanced` or `cool`) |
| `--cpu-dyn-style <s>` | `FOLD8_CPU_DYN_STYLE` | `fractional` | `fractional` (`ceil(t)` active threads), `threads` (int only), or `duty` (full-width burst) |
| `--cpu-dyn-min/max <f>` | `FOLD8_CPU_DYN_MIN/MAX` | `1.50` / `max` | Dynamic fractional CPU bounds (`>= 0.01`) |
| `--thermal-target <f>` | `FOLD8_THERMAL_TARGET` | `0.85` | ADPF headroom target for `--cpu-dyn=cool` (`0.30..1.20`) |
| — | `FOLD8_CPU_GOV_LOG` | `0` | Print prefill/decode CPU%, wall/sleep time, and dynamic range at exit |
| — | `FOLD8_CPU_GOV_TRACE` | `0` | Print live `[cpu-gov]` transitions on changes `>= 0.05` CPUs |

## Hexagon v81 NPU Prefill

| Env Var | Default | Meaning |
|---|---|---|
| `FOLD8_NPU_MM` | `1` | Enable Hexagon v81 HMX dense matmul prefill across Qwen4, Dory 2.0, and Gemma 4 |
| `FOLD8_NPU_MM_MINT` | `16` | Minimum batch tokens `T` before offloading dense matrices to the NPU |
| `FOLD8_NPU_GDN` | `1` | Qwen4 GDN recurrence + NPU prefill (`0` forces full CPU path) |
| `FOLD8_NPU_MOE` | `1` | Qwen4 fused MoE experts on NPU during prefill |
| `FOLD8_NPU_HC` | `1` | Qwen4 hyper-connections on NPU during prefill |
| `FOLD8_DORY_NPU` | `1` | Dory 2.0 staged NPU prefill (`0` forces CPU SME/NEON prefill) |
| `FOLD8_GEMMA_NPU` | `1` | Gemma 4 E4B & 12B staged NPU prefill (`0` forces CPU SME/NEON prefill) |
| `FOLD8_NPU_CHECK` | `0` | Qwen4: repeat NPU expert/HC steps on CPU and report relative L2 error |
| `FOLD8_NPU_FAIL_AT` | `0` | Fault injection: fail GDN job `n` to verify clean CPU fallback |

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
