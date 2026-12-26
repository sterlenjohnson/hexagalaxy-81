#!/bin/sh
# Step 3 (redo): 4c (lookahead + IO threads) and 4d (prefill-insert bypass,
# cache size) A/B on top of the step-1 winner config: 5c+5d, -t 6, cache-ON.
# Fixes vs first pass: unquoted $SD (word-split into env), unguarded text
# determinism check (guardrail snapshots contaminated stdout), interleaved
# base/base2 for drift bracketing.
# Protocol: tg16 + warmup, guarded, one change per arm.
# Usage: sh tools/step3_4c4d.sh
cd "$(dirname "$0")/.."
M=~/models/qwen4/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
E=~/models/qwen4/Qwen4-35B-A3B-engram-IQ4_NL.gguf
T=/data/data/com.termux/files/usr/tmp/opencode
SD="FOLD8_Q8_SDOT=1 FOLD8_KQ8_SDOT=1"

run() { # $1=tag $2...=env (cache MB explicit per arm)
    tag=$1; shift
    sh tools/run_guarded.sh env FOLD8_Q4_TRACE=1 $SD "$@" \
        ./fold8 -m "$M" --engram "$E" --bench --bench-pp 8 --bench-tg 16 \
                 --warmup -t 6 -c 64 > "$T/s3r_$tag.out" 2> "$T/s3r_$tag.err"
    echo "$tag rc=$? env: $*"
    grep -E "^prefill|^decode|^rss" "$T/s3r_$tag.out"
    grep -E "q4 phase|moe-decomp|serve:" "$T/s3r_$tag.err"
    grep -E "expert cache: budget" "$T/s3r_$tag.err" | head -1
    grep -E "MemAvailable|SwapFree" "$T/s3r_$tag.out" | tail -2 | tr '\n' ' '; echo
}

run base1      FOLD8_EXPERT_CACHE_MB=512
run la1        FOLD8_EXPERT_CACHE_MB=512 FOLD8_IO_LOOKAHEAD=1
run la2        FOLD8_EXPERT_CACHE_MB=512 FOLD8_IO_LOOKAHEAD=1 FOLD8_IO_THREADS=2
run la4        FOLD8_EXPERT_CACHE_MB=512 FOLD8_IO_LOOKAHEAD=1 FOLD8_IO_THREADS=4
run base2      FOLD8_EXPERT_CACHE_MB=512
run nopfins    FOLD8_EXPERT_CACHE_MB=512 FOLD8_EC_NO_PF_INSERT=1
run c1024      FOLD8_EXPERT_CACHE_MB=1024

# determinism sanity (unguarded: snapshots contaminate stdout text extraction)
./fold8 -m "$M" --engram "$E" -p "The capital of France is" -n 8 -t 6 -c 64 2>/dev/null | grep "^The capital" > "$T/s3r_txt_base.txt"
FOLD8_EXPERT_CACHE_MB=512 FOLD8_IO_LOOKAHEAD=1 FOLD8_IO_THREADS=2 \
  ./fold8 -m "$M" --engram "$E" -p "The capital of France is" -n 8 -t 6 -c 64 2>/dev/null | grep "^The capital" > "$T/s3r_txt_la.txt"
if cmp -s "$T/s3r_txt_base.txt" "$T/s3r_txt_la.txt"; then echo "LA TEXT IDENTICAL"; else echo "LA TEXT DIVERGED"; cat "$T/s3r_txt_base.txt" "$T/s3r_txt_la.txt"; fi