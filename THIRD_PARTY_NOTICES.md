# Third-party notices

This repository contains or adapts code and data from the projects below. Their licenses apply to
those parts.

| Project | Files here | License |
|---|---|---|
| [hexagon-qwen4](https://github.com/afsozer/hexagon-qwen4) | `src/qwen4_dflash2.h` and `tools/htp/ref_tests/hexagon_skel.lds` (unmodified); `tools/htp/ref_tests/qwen4_engine_dbg.c`, `qwen4_skel_patched.c` and `q4echo_skel.c` (modified copies); `tools/htp/hmx_gdn_skel.c` wraps its DSP library, which is not included | MIT, text below |
| [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) | Quantization codebooks in `src/quant_tables.h`, `src/quant_iq2s.h`, `src/quant_iq3.h`, and `tools/htp/iq1s_grid.h`; the model code and quantization formats use it as their reference | MIT, text below |
| [Wuffs](https://github.com/google/wuffs) | `src/third_party/wuffs` | Apache 2.0 or MIT, see `src/third_party/wuffs/LICENSE` |
| [miniaudio](https://github.com/mackron/miniaudio) | `src/third_party/miniaudio` | Public domain or MIT-0, see the end of `miniaudio.h` |
| Qwen4-35B-A3B | `qwen4_chat_template.txt`, the chat template stored in the GGUF model file | Apache 2.0, as stated in that file's metadata; <https://www.apache.org/licenses/LICENSE-2.0> |

Model weights, the Hexagon SDK and the phone's vendor libraries are not included.

## hexagon-qwen4

```
MIT License

Copyright (c) 2026 Alpaslan Fatih Sozer

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## llama.cpp / ggml

```
MIT License

Copyright (c) 2023-2024 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
