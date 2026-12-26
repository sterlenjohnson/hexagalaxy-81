#!/bin/sh
# Build and run the minimal custom HTP skel proof on a no-root Fold 8 Ultra.
# Requires:
#   - Termux clang (native ARM64) with hexagon target support
#   - Hexagon SDK headers/target libs extracted under $HEXAGON_SDK_ROOT
#     (default: $HOME/hexsdk/6.7.0.0)
#   - readable vendor FastRPC libs under /vendor/lib64 (copied to app storage)
set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
SDK=${HEXAGON_SDK_ROOT:-$HOME/hexsdk/6.7.0.0}
TOOLS=${HEXAGON_TOOLS_ROOT:-$SDK/tools/HEXAGON_Tools/21.0.04}
OUT=${HTP_OUT:-$HERE/out}
LIB=$OUT/fastrpc_lib

mkdir -p "$LIB"

# Copy the vendor FastRPC/HAL dependency closure into app-private storage.
# NEVER copy vendor libc++.so: it breaks bionic's liblog on newer Android.
for f in \
    libcdsprpc.so \
    vendor.qti.hardware.dsp@1.0.so \
    vendor.qti.hardware.dsp-V1-ndk.so \
    libvmmem.so \
    libdmabufheap.so \
    libbase.so \
    libcutils.so \
    libutils.so \
    libhidlbase.so \
    libhardware.so \
    libvndksupport.so \
    android.hardware.common-V2-ndk.so \
    libbinder_ndk.so
do
    found=""
    for d in /vendor/lib64 /system/lib64; do
        if [ -r "$d/$f" ]; then
            cp -f "$d/$f" "$LIB/$f"
            found=1
            break
        fi
    done
    if [ -z "$found" ]; then
        echo "missing readable FastRPC/HAL lib: $f" >&2
        exit 1
    fi
done

# Termux clang's Hexagon driver looks for target libs/crt objects next to the
# compiler prefix. Point that location at the SDK target tree if needed.
PREFIX_BIN=$(dirname "$(command -v clang)")
if [ ! -e "$PREFIX_BIN/hexagon" ]; then
    ln -s "$TOOLS/Tools/target/hexagon" "$PREFIX_BIN/hexagon"
fi

# The HTP loader needs page-aligned PT_LOAD segments; lld's default Hexagon
# layout can place the RW segment mid-page and fail with "Cannot protect
# segment". -z separate-loadable-segments + norelro gives clean RX/RW loads.
# v81 fix (2026-12-19): the CDSP executes v79 IEEE-output HVX float ops
# (Vd.sf=vadd/vsub/vmpy(sf,sf), vabs) as ZERO - method 7's hv32f dots came
# back all-zero (measured: prefill-logit cos 0.943 vs CPU, deterministic).
# ref_tests/v81_hvx_compat.h remaps those ops onto the v81 qf32 ops with
# in-register conversion (proven on the reference engine, Phase 6).
clang --target=hexagon -mcpu=hexagonv79 -mhvx -DFOLD8_USE_HVX \
    -include "$HERE/ref_tests/v81_hvx_compat.h" -O2 -G0 -fPIC -shared \
    -I"$SDK/incs" -I"$SDK/incs/stddef" -I"$SDK/ipc/fastrpc/incs" \
    -I"$SDK/rtos/qurt/computev81/include" \
    -I"$SDK/rtos/qurt/computev81/include/qurt" \
    -I"$TOOLS/Tools/target/hexagon/include" \
    "$HERE/fold8_skel.c" -o "$LIB/libfold8_skel.so" \
    -fuse-ld=lld -Wl,-Bsymbolic -Wl,-z,max-page-size=4096 \
    -Wl,-z,norelro -Wl,-z,separate-loadable-segments \
    -L"$TOOLS/Tools/target/hexagon/lib/v79/G0/pic" \
    -L"$TOOLS/Tools/target/hexagon/lib/v79/G0" \
    -L"$TOOLS/Tools/target/hexagon/lib/v79" \
    -lc

clang -O3 -march=armv8.2-a+dotprod+i8mm -funroll-loops \
    "$HERE/fastrpc_test.c" -o "$OUT/fastrpc_test" -ldl -lm

clang -O3 -march=armv8.2-a+dotprod+i8mm -funroll-loops \
    "$HERE/npu_bench.c" -o "$OUT/npu_bench" -ldl -lm

clang -O3 -march=armv8.2-a+dotprod+i8mm \
    "$HERE/npu_int_bench.c" -o "$OUT/npu_int_bench" -ldl -lm

# Keep /vendor/lib64 OUT of LD_LIBRARY_PATH so the AIDL HAL lookup works.
LD_LIBRARY_PATH="$LIB" ADSP_LIBRARY_PATH="$LIB" "$OUT/fastrpc_test"

# Batched-vs-per-row IQ1_S bench (comparison table).  Pass --nobench to skip.
if [ "${1:-}" != "--nobench" ]; then
    echo "=== npu_bench: IQ1_S batched (method 7) vs per-row (method 4) vs CPU ==="
    LD_LIBRARY_PATH="$LIB" ADSP_LIBRARY_PATH="$LIB" "$OUT/npu_bench"
    echo "=== npu_int_bench: integer-only IQ1_S (method 10, v81-safe) ==="
    LD_LIBRARY_PATH="$LIB" ADSP_LIBRARY_PATH="$LIB" "$OUT/npu_int_bench"
fi
