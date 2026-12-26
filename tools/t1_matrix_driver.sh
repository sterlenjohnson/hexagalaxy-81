#!/bin/sh
# t1_matrix_driver.sh - three parts, one device session (POSIX sh only):
#  A: isolate the npu-b (method 7) text divergence: T1=0 vs the T1=1600 run
#     (method 7 is the HVX DSP kernel - f32 dots in DSP accumulation order,
#      not CPU NEON order; expect IDENTICAL divergence with T1 off, which
#      exonerates the rpcmem placement)
#  C: T1 A/B on the cpu arm (hierarchy on vs off, T2=512 both), 2 alternating
#     pairs, sky prompt n=24 (no early EOS)
#  B: full backend matrix rerun with the sky prompt (ab_backend_matrix.sh)
set -u
ROOT=$HOME/fold8-engine
T=/data/data/com.termux/files/usr/tmp/opencode
M=$HOME/models/qwen4/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
E=$HOME/models/qwen4/Qwen4-35B-A3B-engram-IQ4_NL.gguf
ICD=$ROOT/tools/gpu/out/icd
HOT=$T/hotro/hot.txt
SKY="Explain why the sky is blue in simple terms."
CAP="What is the capital of France? Answer briefly."
OUT=$ROOT/tools/htp/out/t1_session
FILt='^WARNING|linker:|^expert|^hot experts|^t1:|^loaded|^qwen4|^prefill|^decode|^total|^gpu:|^npu:'
mkdir -p "$OUT"

gen() { # $1=tag, then env assignments, then --, then fold8 flags
    tag=$1; shift
    env_assign=""
    while [ $# -gt 0 ] && [ "$1" != "--" ]; do env_assign="$env_assign $1"; shift; done
    shift
    # shellcheck disable=SC2086
    env $env_assign LD_LIBRARY_PATH="$ICD" OCL_ICD_VENDORS="$ICD" \
        "$ROOT/fold8" -m "$M" --engram "$E" -t 6 -c 512 --temp 0 \
        "$@" > "$OUT/$tag.log" 2>&1
    echo "rc=$? $tag" >> "$OUT/driver.txt"
    env_assign=""
}

echo "=== part A: npu-b T1=0 isolation (capital prompt, n=24) ===" >> "$OUT/driver.txt"
gen A_npub_t1off FOLD8_EC_T1_MB=0 FOLD8_EXPERT_CACHE_MB=512 FOLD8_HOT_EXPERTS=$HOT FOLD8_NPU_BATCHED=1 -- \
    -p "$CAP" -n 24 --npu
grep -E "^decode" "$OUT/A_npub_t1off.log" >> "$OUT/driver.txt" 2>&1
grep -vE "$FILt" "$OUT/A_npub_t1off.log" > "$T/a_new.txt"
grep -vE "$FILt" "$ROOT/tools/htp/out/backend_matrix/npu-b_r1.log" > "$T/a_old.txt"
echo "--- A text: T1=0 (this run) vs T1=1600 (earlier npu-b_r1) ---" >> "$OUT/driver.txt"
if diff "$T/a_new.txt" "$T/a_old.txt" >> "$OUT/driver.txt" 2>&1; then
    echo "TEXT-IDENTICAL -> method-7 divergence is FP-order, T1 exonerated" >> "$OUT/driver.txt"
else
    echo "TEXT-DIFFERS -> investigate rpcmem placement" >> "$OUT/driver.txt"
fi

echo "=== part C: T1 A/B cpu arm (sky, n=24, 2 alternating pairs) ===" >> "$OUT/driver.txt"
for r in 1 2; do
    gen "C_on_r$r"  FOLD8_EC_T1_MB=1600 FOLD8_EXPERT_CACHE_MB=512 FOLD8_HOT_EXPERTS=$HOT -- -p "$SKY" -n 24
    sleep 5
    gen "C_off_r$r" FOLD8_EC_T1_MB=0    FOLD8_EXPERT_CACHE_MB=512 FOLD8_HOT_EXPERTS=$HOT -- -p "$SKY" -n 24
    sleep 5
done
for f in C_on_r1 C_off_r1 C_on_r2 C_off_r2; do
    printf "%s: " "$f" >> "$OUT/driver.txt"
    grep -E "^decode|^total" "$OUT/$f.log" | tr '\n' ' ' >> "$OUT/driver.txt"
    echo >> "$OUT/driver.txt"
done
echo "=== part C text identity (on vs off per pair) ===" >> "$OUT/driver.txt"
for r in 1 2; do
    grep -vE "$FILt" "$OUT/C_on_r$r.log" > "$T/c_on.txt"
    grep -vE "$FILt" "$OUT/C_off_r$r.log" > "$T/c_off.txt"
    if diff -q "$T/c_on.txt" "$T/c_off.txt" >/dev/null 2>&1; then
        echo "pair$r: on==off IDENTICAL" >> "$OUT/driver.txt"
    else
        echo "pair$r: DIVERGED" >> "$OUT/driver.txt"
        diff "$T/c_on.txt" "$T/c_off.txt" | head -4 >> "$OUT/driver.txt"
    fi
done

echo "=== part B: backend matrix, sky prompt ===" >> "$OUT/driver.txt"
PROMPT="$SKY" sh "$ROOT/tools/ab_backend_matrix.sh" "$OUT/matrix_sky" 2 24 >> "$OUT/driver.txt" 2>&1
cat "$OUT/matrix_sky/summary.txt" >> "$OUT/driver.txt" 2>&1
echo "ALL DONE" >> "$OUT/driver.txt"
