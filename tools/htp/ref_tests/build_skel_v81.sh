#!/bin/sh
# build_skel_v81.sh - build the reference hexagon-qwen4 NPU skel so it runs
# CORRECTLY on the v81 CDSP (2026-12-18). Two fixes, nothing else:
#   1. patch_skel_dcache.py  - DSP dcache clean before each dspqueue response
#   2. v81_hvx_compat.h      - remap the IEEE-output HVX float ops that the
#      v81 PRM removed (sf=vadd/vsub/vmpy(sf,sf), sf=vabs(sf)) onto the v81
#      qf32 ops + in-register qf32->sf conversion / sign-bit clear.
# Builds from the ORIGINAL ~/refs/hexagon-qwen4/src/qwen4_skel.c. Do NOT use
# qwen4_skel_patched.c: it carries debug poison from an earlier partial port
# (Y[0..1] = 123/456/789 in exec_q8_g64) that corrupts every decode GEMV.
# Usage: sh build_skel_v81.sh [out_dir]   (default ../out/fastrpc_lib)
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
R=${REF_SRC:-$HOME/refs/hexagon-qwen4/src}
OUT=${1:-$HERE/../out/fastrpc_lib}
SDK=${HEXAGON_SDK_ROOT:-$HOME/hexsdk/6.7.0.0}
TOOLS=$SDK/tools/HEXAGON_Tools/21.0.04
TMP=$(mktemp -d)
python3 -I "$HERE/patch_skel_dcache.py" "$R/qwen4_skel.c" "$TMP/qwen4_skel_v81.c"
clang --target=hexagon-unknown-none-elf -mcpu=hexagonv79 -mhvx -mhvx-length=128b \
    -mhvx-ieee-fp -O2 -fPIC -ffreestanding -fno-builtin \
    -I"$R" -I"$SDK/incs" -I"$SDK/incs/stddef" -I"$SDK/ipc/fastrpc/incs" \
    -I"$SDK/rtos/qurt/computev81/include" -I"$SDK/rtos/qurt/computev81/include/qurt" \
    -I"$TOOLS/Tools/target/hexagon/include" \
    -include "$HERE/v81_hvx_compat.h" -c "$TMP/qwen4_skel_v81.c" -o "$TMP/q4.o"
ld.lld -shared -T "$HERE/hexagon_skel.lds" -soname libqwen4_skel.so \
    -o "$OUT/libqwen4_skel.so" "$TMP/q4.o"
rm -rf "$TMP"
echo "built $OUT/libqwen4_skel.so"
echo "run: LD_LIBRARY_PATH=$OUT ADSP_LIBRARY_PATH=$OUT $HERE/qwen4_engine \\"
echo "       --dir ~/refs/qwen4-oq4e/packed --npu --skel-dir $OUT --prompt '...' --gen 64"
