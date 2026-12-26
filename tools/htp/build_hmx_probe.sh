#!/bin/sh
# Build + run the HMX probe (v81 CDSP, unsigned PD).
# HMX needs LLVM main's llvm-mc (Termux clang 21 has no HMX instructions):
#   ~/build/llvm-hex/bin/llvm-mc  (Hexagon-only build of LLVM main, see README)
# clang 21 emits assembly with inline asm left verbatim (-fno-integrated-as -S),
# the new llvm-mc assembles it with +hmx, and clang/lld links as usual.
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
SDK=${HEXAGON_SDK_ROOT:-$HOME/hexsdk/6.7.0.0}
TOOLS=${HEXAGON_TOOLS_ROOT:-$SDK/tools/HEXAGON_Tools/21.0.04}
MC=${HMX_MC:-$HOME/build/llvm-hex/bin/llvm-mc}
OUT=$HERE/out; LIB=$OUT/fastrpc_lib; TMP=$OUT/hmx_build
mkdir -p "$LIB" "$TMP"
clang --target=hexagon -mcpu=hexagonv79 -mhvx -O2 -G0 -fPIC -fno-integrated-as -S \
    -Wno-pointer-bool-conversion \
    -I"$SDK/incs" -I"$SDK/incs/stddef" -I"$SDK/ipc/fastrpc/incs" \
    -I"$SDK/rtos/qurt/computev81/include" -I"$SDK/rtos/qurt/computev81/include/qurt" \
    -I"$TOOLS/Tools/target/hexagon/include" \
    "$HERE/hmx_probe_skel.c" -o "$TMP/hmx_probe_skel.s"
"$MC" -triple=hexagon -mcpu=hexagonv79 -mattr=+hmx,+hvxv79,+hvx-length128b \
    -filetype=obj "$TMP/hmx_probe_skel.s" -o "$TMP/hmx_probe_skel.o"
clang --target=hexagon -mcpu=hexagonv79 -G0 -fPIC -shared "$TMP/hmx_probe_skel.o" \
    -o "$LIB/libhmxprobe_skel.so" -fuse-ld=lld -Wl,-Bsymbolic -Wl,-z,max-page-size=4096 \
    -Wl,-z,norelro -Wl,-z,separate-loadable-segments \
    -L"$TOOLS/Tools/target/hexagon/lib/v79/G0/pic" -L"$TOOLS/Tools/target/hexagon/lib/v79/G0" \
    -L"$TOOLS/Tools/target/hexagon/lib/v79" -lc
clang -O2 "$HERE/hmx_probe_host.c" -o "$OUT/hmx_probe_host" -ldl -lm
LD_LIBRARY_PATH="$LIB" ADSP_LIBRARY_PATH="$LIB" "$OUT/hmx_probe_host"
