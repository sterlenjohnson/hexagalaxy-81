#!/bin/sh
# Step 3 (clean-regime compact redo): determinism check + base3/la2p/nopfins2/
# c1024b with 5d ON everywhere and the ghost-parity touch fix built in.
# Usage: sh tools/step3b_clean.sh
cd "$(dirname "$0")/.."
M=~/models/qwen4/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
E=~/models/qwen4/Qwen4-35B-A3B-engram-IQ4_NL.gguf
T=/data/data/com.termux/files/usr/tmp/opencode
SD="FOLD8_Q8_SDOT=1 FOLD8_KQ8_SDOT=1"

# determinism: unguarded short text, identical config except LA
FOLD8_EXPERT_CACHE_MB=512 \
  ./fold8 -m "$M" --engram "$E" -p "The capital of France is" -n 8 -t 6 -c 64 2>/dev/null | grep "^The capital" > "$T/s3b_txt_base.txt"
FOLD8_EXPERT_CACHE_MB=512 FOLD8_IO_LOOKAHEAD=1 FOLD8_IO_THREADS=2 \
  ./fold8 -m "$M" --engram "$E" -p "The capital of France is" -n 8 -t 6 -c 64 2>/dev/null | grep "^The capital" > "$T/s3b_txt_la.txt"
if [ -s "$T/s3b_txt_base.txt" ] && cmp -s "$T/s3b_txt_base.txt" "$T/s3b_txt_la.txt"; then
    echo "LA TEXT IDENTICAL: $(cat $T/s3b_txt_base.txt)"
else
    echo "LA TEXT CHECK INVALID"; echo "base: $(cat $T/s3b_txt_base.txt)"; echo "la:   $(cat $T/s3b_txt_la.txt)"
fi

run() { # $1=tag $2...=env
    tag=$1; shift
    sh tools/run_guarded.sh env FOLD8_Q4_TRACE=1 $SD "$@" \
        ./fold8 -m "$M" --engram "$E" --bench --bench-pp 8 --bench-tg 16 \
                 --warmup -t 6 -c 64 > "$T/s3b_$tag.out" 2> "$T/s3b_$tag.err"
    echo "$tag rc=$? env: $*"
    grep -E "^prefill|^decode|^rss" "$T/s3b_$tag.out"
    grep -E "q4 phase|moe-decomp|serve:" "$T/s3b_$tag.err"
    grep -E "expert cache: budget" "$T/s3b_$tag.err" | head -1
    grep -E "MemAvailable|SwapFree" "$T/s3b_$tag.out" | tr '\n' ' '; echo
}

run base3    FOLD8_EXPERT_CACHE_MB=512
run la2p     FOLD8_EXPERT_CACHE_MB=512 FOLD8_IO_LOOKAHEAD=1 FOLD8_IO_THREADS=2
run nopf2    FOLD8_EXPERT_CACHE_MB=512 FOLD8_EC_NO_PF_INSERT=1
run c1024b   FOLD8_EXPERT_CACHE_MB=1024