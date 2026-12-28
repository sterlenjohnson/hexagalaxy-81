# Contributing

Thanks for looking. fold8 is built for the Galaxy Z Fold 8 Ultra (`SM-F976U`) in Termux without
root, and that is the only tested device.

## Share your performance

If you have another Galaxy Z Fold 8 Ultra, or another ARM64 Android phone, please add your results
and share your performance. Open an issue with the **Performance report** template. Other phones
are untested: the build needs a CPU with i8mm and BF16, and `--gpu` and `--npu` depend on the
phone's own libraries.

`./fold8 -m MODEL.gguf --chat` prints reading and writing speed in tokens per second after each
turn.

## Before you start

- Bugs and questions go in an issue.
- For a large change, please open an issue first.

## Build and test

```sh
make
make test     # kernel tests; no model or GPU needed
```

If you changed kernels or model code, also run these where you have the files:

```sh
make test-model MODEL=path/to/model.gguf   # Qwen4 files and libggml
bash tools/regress.sh                      # greedy output against tools/regress.txt
```

[`docs/testing.md`](docs/testing.md) lists what each test needs.

## Changing a default

As in [`docs/testing.md`](docs/testing.md), a change becomes a default when:

- the output md5s are unchanged, or every row of `tools/quality.sh` stays at KL 0.02 or less;
- `tools/ab.sh` names it the winner: ahead in every pair, by 15% on average over three pairs or by
  5% over five.

The phone slows down when it is warm, so give the numbers before and after, the model file, and the
temperature.

## Pull requests

- Keep one change to a pull request, and add no new compiler warnings.
- If you copy or adapt code, keep its copyright notice and add it to
  [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- Don't commit model files, the Hexagon SDK or the phone's vendor libraries.
- Your contribution is under the [MIT license](LICENSE).
