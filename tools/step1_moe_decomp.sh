#!/bin/sh
# Step 1: MoE wall decomposition + thread sweep under 5c+5d, cache-ON.
# Protocol: --warmup (one eval(8)+reset) + pp 8 + 16 timed decode tokens.
# Usage: sh tools/step1_moe_decomp.sh
cd "$(dirname "$0")/.."
M=~/models/qwen4/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
E=~/models/qwen4/Qwen4-35B-A3B-engram-IQ4_NL.gguf
T=/data/data/com.termux/files/usr/tmp/opencode
run() { # $1=tag $2=threads $3...=env
    tag=$1; th=$2; shift 2
    sh tools/run_guarded.sh env FOLD8_Q4_TRACE=1 FOLD8_EXPERT_CACHE_MB=512 "$@" \
        ./fold8 -m "$M" --engram "$E" --bench --bench-pp 8 --bench-tg 16 \
                 --warmup -t "$th" -c 64 > "$T/s1_$tag.out" 2> "$T/s1_$tag.err"
    echo "$tag rc=$? threads=$th env: $*"
    grep -E "^prefill|^decode|^rss" "$T/s1_$tag.out"
    grep -E "q4 phase|moe-decomp|serve:|io: afio" "$T/s1_$tag.err"
}

run t4 4 FOLD8_Q8_SDOT=1 FOLD8_KQ8_SDOT=1
run t2 2 FOLD8_Q8_SDOT=1 FOLD8_KQ8_SDOT=1
run t6 6 FOLD8_Q8_SDOT=1 FOLD8_KQ8_SDOT=1
run t8 8 FOLD8_Q8_SDOT=1 FOLD8_KQ8_SDOT=1