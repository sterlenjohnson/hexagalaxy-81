#!/bin/sh
# Build the DSP library with the prompt-reading kernels into tools/htp/out/mm_lib and run the
# unpack probe on real experts. INSTALL=1 copies the library to where the engine loads it from.
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
SDK=${HEXAGON_SDK_ROOT:-$HOME/hexsdk/6.7.0.0}
TOOLS=${HEXAGON_TOOLS_ROOT:-$SDK/tools/HEXAGON_Tools/21.0.04}
MC=${HMX_MC:-$HOME/build/llvm-hex/bin/llvm-mc}
REF=${HEXQ4_SRC:-$HOME/refs/hexagon-qwen4/src}
OUT=$HERE/out; LIB=$OUT/mm_lib; TMP=$OUT/mm_build
mkdir -p "$LIB" "$TMP"
clang --target=hexagon -mcpu=hexagonv79 -mhvx -mhvx-length=128b -mhvx-ieee-fp -O3 -G0 -fPIC \
    -ffreestanding -fno-builtin -fno-integrated-as -S -w \
    -DQWEN4_SKEL_C="\"$REF/qwen4_skel.c\"" \
    -I"$SDK/incs" -I"$SDK/incs/stddef" -I"$SDK/ipc/fastrpc/incs" \
    -I"$SDK/rtos/qurt/computev81/include" -I"$SDK/rtos/qurt/computev81/include/qurt" \
    -I"$TOOLS/Tools/target/hexagon/include" \
    "$HERE/hmx_gdn_skel.c" -o "$TMP/skel.s"
"$MC" -triple=hexagon -mcpu=hexagonv79 -mattr=+hmx,+hvxv79,+hvx-length128b,+hvx-ieee-fp \
    -filetype=obj "$TMP/skel.s" -o "$TMP/skel.o"
ld.lld -shared -T "$REF/hexagon_skel.lds" -soname libhmxgdn_skel.so -o "$LIB/libhmxgdn_skel.so" "$TMP/skel.o"
if [ "${INSTALL:-0}" = 1 ]; then mkdir -p "$OUT/fastrpc_lib"; cp "$LIB/libhmxgdn_skel.so" "$OUT/fastrpc_lib/.new" && mv "$OUT/fastrpc_lib/.new" "$OUT/fastrpc_lib/libhmxgdn_skel.so"; fi
clang -O2 -march=armv9-a+sve2+i8mm+bf16+fp16 "$HERE/npu_mm_host.c" "$HERE/../../src/gguf.c" "$HERE/../../src/quant.c" ${QOBJ:-} -o "$OUT/npu_mm_host" -ldl -lm
[ "${RUN:-1}" = 1 ] || exit 0
cd "$OUT" && LD_LIBRARY_PATH="$LIB:$OUT/fastrpc_lib" ADSP_LIBRARY_PATH="$LIB" ./npu_mm_host "$@"
