# Testing

| Command | What it checks | Needs |
|---|---|---|
| `make test` | 24 kernel tests; also run on every pull request | nothing |
| `make test-model` | kernels on real weights | Qwen4 files, `libggml` |
| `tools/htp/build_npu_mm.sh MODEL [reps] [seconds]` | builds the NPU library; every weight type against `src/quant.c`, sigmoid, stress run | Hexagon SDK, Qwen4 |
| `FOLD8_NPU_CHECK=1` | the CPU repeats every NPU expert and hyper-connection step of a run | Qwen4 |
| `bash tools/regress.sh [case...]` | greedy output md5s of Qwen4, Dory, Gemma and Inkling against `tools/regress.txt`; speculative output equals plain | the models |
| `tools/quality.sh TAG [ENV=..]` | KL, NLL and top choice against the all-f32 reference (`--ref` builds it once) | Qwen4, 1 GB disk |
| `tools/ask.py TAG [ENV=..] -- ARGS` | 100 short questions | a model |
| `tools/test_server.py -- ARGS` | the API of `--serve` in all three formats: stop strings, seed, streaming, tools, errors | a model |
| `tools/ab.sh` | paired speed comparison with cooldown | the models |

All model runs go through `tools/memguard.sh`. It allows one run at a time and stops it when
available memory falls under 700 MB, before Android kills Termux.

## A change becomes a default when

- the md5s are unchanged, or every row of `quality.sh` stays at KL 0.02 or less;
- `ab.sh` names it the winner: ahead in every pair, by 15% on average over three pairs or by 5% over five.
  (Three pairs and 5% were not enough: two arms that ran the same code by mistake gave +8.6% in 3 of 3.)

`regress.sh` and `quality.sh` use `FOLD8_ROUTE_SWAP=-1`. The default cache swap depends on when
flash reads finish, so its text can differ between runs. The Gemma cases fix the draft length for a
similar reason: with little free memory Gemma drafts up to 7 tokens instead of 4, and the other batch
sizes can flip a near-tie word. Drafting 4 tokens gives the same text as no drafting; 7 does not always.

Run nothing else during `ab.sh`, on the NPU either. Give it `MUST=<regex>` so it stops when arm B does not
really run the code under test.

## Recorded on 2026-12-28 (Qwen4 defaults before SME attention, exact routing)

| Part | Positions | KL | NLL change | Same top choice |
|---|---:|---:|---:|---:|
| write (one token at a time) | 512 | **0.0226** | +0.013 | 92.2% |
| read, NPU linear attention | 56 | 0.0062 | -0.011 | 98.2% |
| read, CPU only | 56 | 0.0011 | -0.002 | 100% |
| after a 1200-token prefill | 24 | 0.0095 | +0.072 | 95.8% |
| far, sparse attention at 4K | 106 | 0.0163 | | |

SME attention (now the default) changed read to 0.0067, deep to 0.0107 and far to 0.0187.

"write" is over the 0.02 limit. The older gate used one text and gave 0.0047. Questions: 95 of
100 right with exact routing, 97 with the default cache swap; that difference is noise.
