# Long prompts on the CPU (2026-12-28)

Since then the NPU reads prompts, two to three times as fast: [npu-matmul.md](npu-matmul.md). This page describes
the CPU path, which is still used without the NPU library.

Qwen4, `/foreground` cpuset (cores 0-5), 1 GB expert cache, dense pin off. The phone was warm, so compare
rows within a table; a cool phone is faster.

## Where the time went before

| Prompt | tok/s | Total | Hyper-connections | Linear attention (GDN) | Full attention | Experts |
|---|---:|---:|---:|---:|---:|---:|
| 1K | 67.0 | 15.3 s | 2.1 | 4.1 | 2.0 | 6.4 |
| 4K | 34.4 | 113.9 s | 13.0 | 25.9 | 28.8 | 42.5 |
| 8K | 28.2 | 282 s | 30.9 | 62.1 | 78.2 | 102.5 |

The stages add up to within 3.4% of the total. Two things make a 4K prompt read at half the 1K speed:

- **Heat.** The CPU cap fell from 3.19 to 1.23 GHz during the run, about 1.7x slower in every stage.
- **Sparse attention**, used past 2,051 tokens: 3.8x the time per token, 2.2x after taking out heat.

Reading from flash was not a cause: the run waited 0.01 s for it. A batch of 1,024 tokens uses ~211 of the
256 experts in a layer, ~38 tokens each.

## What changed

**Attention on the matrix unit (SME).** `sa_*` in `src/qwen4_qsa.h`, `sme_attn_*` in `src/sme.c`, test
`tools/test_sme_attn.c`. Used from 32 tokens per batch; `FOLD8_SME_ATTN=<n>` changes that, 0 turns it off.
The full-attention stage fell from 37.5 to 23.0 s at 3.8K tokens and from 5.5 to 3.0 s at 1.1K.

**The NPU can go away.** If the NPU session dies in the middle of a prompt, the CPU now takes over from the
last good state. `FOLD8_NPU_FAIL_AT=<job>` tests it.

Quality against f32 (limit KL 0.02):

| | after 1.2K tokens | sparse attention, 106 positions at 4K |
|---|---:|---:|
| before | 0.0095 | 0.0163 |
| SME attention | 0.0107 | 0.0187 |

Reading short texts: 0.0067. The 100 questions give the same 95 right answers as before.

## Speed

3.8K tokens, 4K context, warm phone (CPU cap mostly 1.23 GHz), nothing else running:

| Pair | Before | SME attention | |
|---|---:|---:|---:|
| 1 | 32.5 | 42.1 | +30% |
| 2 | 32.3 | 42.1 | +30% |
| 3 | 37.2 | 46.8 | +26% |

Pair 3 ran with pinned dense weights and the default batch size of that build; the arms differed only in
the attention.

The phase aimed at 90 tok/s for 4K prompts on a cool phone. That was not measured: the phone stayed warm
(44-47 C at the start of every run). At these clocks the CPU is about half way there; the rest has to come
from the NPU.

## Tried and not made the default: batches of 2,048 tokens

`FOLD8_Q4_PREFILL_B=2048` unpacks each expert half as often. With SME attention it was 2.7% slower in one
clean pair and 5.6% faster in the other, and the lowest free memory falls by 300-500 MB. A third pair was
disturbed by other work on the phone and is not counted. The default stays at 1,024. Quality is fine
(0.0101 and 0.0133), and with the experts on the NPU it is worth it and used.
