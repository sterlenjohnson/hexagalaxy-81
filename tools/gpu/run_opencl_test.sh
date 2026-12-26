#!/bin/sh
# Build and run the Adreno OpenCL compute proof from app-private copies of the
# vendor graphics libraries. No root is required; /dev/kgsl-3d0 is world-accessible.
set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
OUT=${GPU_OUT:-$HERE/out}
ICD=$OUT/icd
mkdir -p "$ICD"

# Copy the vendor dependency closure (never libc++.so: it breaks bionic liblog).
python3 - "$ICD" <<'PY'
import os, shutil, subprocess, sys
out = sys.argv[1]
seeds = ["libOpenCL.so", "libOpenCL_adreno.so", "libCB.so", "libgsl.so",
         "libadreno_utils.so", "libllvm-qcom.so", "libllvm-glnext.so",
         "libadreno_compiler_cl.so"]
dirs = ["/vendor/lib64", "/vendor/lib64/hw", "/system/lib64", "/system/lib64/hw"]
seen, todo = set(), list(seeds)

def needed(path):
    r = subprocess.run(["llvm-readelf", "-d", path], capture_output=True, text=True)
    return [l.split("[", 1)[1].split("]", 1)[0]
            for l in r.stdout.splitlines() if "(NEEDED)" in l and "[" in l]

def locate(name):
    for d in dirs:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    return None

while todo:
    name = todo.pop(0)
    if name in seen:
        continue
    seen.add(name)
    if name == "libc++.so":
        continue
    path = locate(name)
    if not path:
        print("missing", name, file=sys.stderr)
        continue
    if path.startswith("/vendor/"):
        shutil.copy2(path, os.path.join(out, name))
    for dep in needed(path):
        if dep not in seen:
            todo.append(dep)
PY

echo "$ICD/libOpenCL_adreno.so" > "$ICD/adreno.icd"

clang -O3 -march=armv8.2-a+dotprod+i8mm -funroll-loops \
    "$HERE/opencl_test.c" -o "$OUT/opencl_test" -ldl -lm

OCL_ICD_VENDORS=$ICD LD_LIBRARY_PATH=$ICD "$OUT/opencl_test"
