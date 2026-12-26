#!/bin/sh
# Step 2b: KQ8 scope ablations + int16 hi/lo TF gate + paired speed benches.
# TF dumps are compared against the existing tf_off.bin baseline (the OFF
# code path is untouched by scope/int16/parity changes; determinism was
# verified cos=1.0 earlier).
# Usage: sh tools/step2b_scope_int16.sh
cd "$(dirname "$0")/.."
M=~/models/qwen4/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
E=~/models/qwen4/Qwen4-35B-A3B-engram-IQ4_NL.gguf
T=/data/data/com.termux/files/usr/tmp/opencode
REF="$(cat tools/tf_ref.txt)"
SD="FOLD8_Q8_SDOT=1 FOLD8_KQ8_SDOT=1"

tf() { # $1=tag $2...=extra env
    tag=$1; shift
    sh tools/run_guarded.sh env FOLD8_EXPERT_CACHE_MB=512 $SD "$@" \
        ./fold8 -m "$M" --engram "$E" -p "$REF" -c 160 --n-predict 0 \
        --tf-logits "$T/tf_$tag.bin" > "$T/tf_$tag.out" 2> "$T/tf_$tag.err"
    echo "$tag rc=$? $(grep -E 'wrote|sha256' "$T/tf_$tag.err" | head -2 | tr '\n' ' ')"
}
bench() { # $1=tag $2...=extra env
    tag=$1; shift
    sh tools/run_guarded.sh env FOLD8_Q4_TRACE=1 FOLD8_EXPERT_CACHE_MB=512 $SD "$@" \
        ./fold8 -m "$M" --engram "$E" --bench --bench-pp 8 --bench-tg 16 \
                 --warmup -t 6 -c 64 > "$T/b2b_$tag.out" 2> "$T/b2b_$tag.err"
    echo "$tag rc=$?"
    grep -E "^prefill|^decode|^rss" "$T/b2b_$tag.out"
    grep -E "q4 phase" "$T/b2b_$tag.err"
}

tf scope_fh   FOLD8_KQ8_SCOPE=ffn,head
tf scope_attn FOLD8_KQ8_SCOPE=attn
tf i16        FOLD8_KQ8_MODE=int16

bench int8
bench i16     FOLD8_KQ8_MODE=int16

# short-text sanity: i16 must stay coherent
FOLD8_EXPERT_CACHE_MB=512 $SD FOLD8_KQ8_MODE=int16 \
  ./fold8 -m "$M" --engram "$E" -p "The capital of France is" -n 8 -t 6 -c 64 2>/dev/null | grep "^The capital"