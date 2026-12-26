#!/bin/sh
# ab_backend_matrix.sh - backend comparison with the Tier-1 rpcmem hot tier on.
# Arms (all with the learned hierarchy: T1 rpcmem + T2 RAM cache + SSD tail):
#   cpu    : default (CPU orchestrates + computes)
#   gpu    : --gpu (Adreno OpenCL: attention/SSM/router/head)
#   npu    : --npu (Hexagon FastRPC, per-row method 4, default budget)
#   npu-b  : --npu + FOLD8_NPU_BATCHED=1 (batched method 7, best NPU mode)
#   all3   : --gpu --npu (all three engines in one inference)
# Usage: sh tools/ab_backend_matrix.sh <outdir> [rounds] [n_gen]
# Alternating round order cancels thermal drift; every arm sees the same
# frozen hot list (read-only dir: the exit-save cannot merge into it).
set -u
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
ROOT=$(CDPATH= cd -- "$HERE/.." && pwd)
OUT=$1; R=${2:-2}; N=${3:-24}
M=$HOME/models/qwen4/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
E=$HOME/models/qwen4/Qwen4-35B-A3B-engram-IQ4_NL.gguf
ICD=$ROOT/tools/gpu/out/icd
HOT=${HOT:-/data/data/com.termux/files/usr/tmp/opencode/hotro/hot.txt}
P=${PROMPT:-"What is the capital of France? Answer briefly."}
export FOLD8_EC_T1_MB=1600 FOLD8_EXPERT_CACHE_MB=512 FOLD8_HOT_EXPERTS=$HOT
mkdir -p "$OUT"
printf "%-6s %2s | %8s %8s | %6s %6s | %6s %6s | %6s %6s | %s\n" \
    arm r dec_tok/s pp_tok/s t1_hit t2_hit rss dec_s pref_s rc >> "$OUT/summary.txt"

run_arm() { # $1=arm $2=round $3=extra env assignments (may be empty) $4=extra flags
    arm=$1; r=$2; e=$3; fl=$4
    tag="${arm}_r$r"
    # shellcheck disable=SC2086
    env $e LD_LIBRARY_PATH="$ICD" OCL_ICD_VENDORS="$ICD" \
        timeout 900 "$ROOT/fold8" -m "$M" --engram "$E" -t 6 -c 512 \
        -p "$P" -n "$N" --temp 0 $fl > "$OUT/$tag.log" 2>&1
    rc=$?
    f="$OUT/$tag.log"
    pp=$(grep -oE 'prefill: [0-9]+ tok in [0-9.]+ s = [0-9.]+ tok/s' "$f" | grep -oE '[0-9.]+ tok/s' | grep -oE '[0-9.]+')
    dec=$(grep -oE 'decode : [0-9]+ tok \([0-9]+ fwd\) in [0-9.]+ s = [0-9.]+ tok/s' "$f" | grep -oE '[0-9.]+ tok/s' | grep -oE '[0-9.]+')
    t1=$(grep -oE 'expert T1 \(rpcmem\).*hit_rate=[0-9.]+' "$f" | grep -oE 'hit_rate=[0-9.]+' | cut -d= -f2)
    t2=$(grep -oE 'expert cache: budget.*hit_rate=[0-9.]+' "$f" | grep -oE 'hit_rate=[0-9.]+' | cut -d= -f2)
    rss=$(grep -oE 'rss [0-9]+ MB' "$f" | tail -1 | grep -oE '[0-9]+')
    prefs=$(grep -oE 'prefill: [0-9]+ tok in [0-9.]+ s' "$f" | grep -oE 'in [0-9.]+' | cut -d' ' -f2)
    decs=$(grep -oE 'decode : [0-9]+ tok \([0-9]+ fwd\) in [0-9.]+ s' "$f" | grep -oE 'in [0-9.]+' | cut -d' ' -f2)
    txt=$(grep -vE '^WARNING|linker:|^expert|^hot experts|^t1:|^loaded|^qwen4|^prefill|^decode|^total|^gpu:|^npu:' "$f" | head -3 | tr '\n' ' ' | cut -c1-56)
    ma=$(awk '/MemAvailable/{printf "%d", $2/1024}' /proc/meminfo)
    printf "%-6s %2s | %8s %8s | %6s %6s | %6s %6s | %6s %6s | %s memav=%sMB | %s\n" \
        "$arm" "$r" "${dec:--}" "${pp:--}" "${t1:--}" "${t2:--}" "${rss:--}" \
        "${decs:--}" "${prefs:--}" "$rc" "$ma" "$txt" >> "$OUT/summary.txt"
}

for r in $(seq 1 "$R"); do
    if [ $((r % 2)) -eq 1 ]; then
        run_arm cpu   "$r" ""            ""
        run_arm gpu   "$r" ""            "--gpu"
        run_arm npu   "$r" ""            "--npu"
        run_arm npu-b "$r" "FOLD8_NPU_BATCHED=1" "--npu"
        run_arm all3  "$r" ""            "--gpu --npu"
    else
        run_arm all3  "$r" ""            "--gpu --npu"
        run_arm npu-b "$r" "FOLD8_NPU_BATCHED=1" "--npu"
        run_arm npu   "$r" ""            "--npu"
        run_arm gpu   "$r" ""            "--gpu"
        run_arm cpu   "$r" ""            ""
    fi
    sleep 5
done
echo done >> "$OUT/summary.txt"
