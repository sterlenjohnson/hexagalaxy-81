#!/bin/sh
# Build + run the HMX gated-DeltaNet test (wraps ~/refs/hexagon-qwen4 DSP lib).
# Needs LLVM main llvm-mc for HMX (see build_hmx_probe.sh / README).
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
SDK=${HEXAGON_SDK_ROOT:-$HOME/hexsdk/6.7.0.0}
TOOLS=${HEXAGON_TOOLS_ROOT:-$SDK/tools/HEXAGON_Tools/21.0.04}
MC=${HMX_MC:-$HOME/build/llvm-hex/bin/llvm-mc}
REF=${HEXQ4_SRC:-$HOME/refs/hexagon-qwen4/src}
OUT=$HERE/out; LIB=$OUT/fastrpc_lib; TMP=$OUT/hmx_build
mkdir -p "$LIB" "$TMP"
clang --target=hexagon -mcpu=hexagonv79 -mhvx -mhvx-length=128b -mhvx-ieee-fp -O3 -G0 -fPIC \
    -ffreestanding -fno-builtin -fno-integrated-as -S -w \
    -DQWEN4_SKEL_C="\"$REF/qwen4_skel.c\"" \
    -I"$SDK/incs" -I"$SDK/incs/stddef" -I"$SDK/ipc/fastrpc/incs" \
    -I"$SDK/rtos/qurt/computev81/include" -I"$SDK/rtos/qurt/computev81/include/qurt" \
    -I"$TOOLS/Tools/target/hexagon/include" \
    "$HERE/hmx_gdn_skel.c" -o "$TMP/hmx_gdn_skel.s"
"$MC" -triple=hexagon -mcpu=hexagonv79 -mattr=+hmx,+hvxv79,+hvx-length128b,+hvx-ieee-fp \
    -filetype=obj "$TMP/hmx_gdn_skel.s" -o "$TMP/hmx_gdn_skel.o"
ld.lld -shared -T "$REF/hexagon_skel.lds" -soname libhmxgdn_skel.so \
    -o "$LIB/libhmxgdn_skel.so" "$TMP/hmx_gdn_skel.o"
clang -O2 "$HERE/hmx_gdn_host.c" -o "$OUT/hmx_gdn_host" -ldl -lm
cd "$OUT" && LD_LIBRARY_PATH="$LIB" ADSP_LIBRARY_PATH="$LIB" ./hmx_gdn_host "$@"
