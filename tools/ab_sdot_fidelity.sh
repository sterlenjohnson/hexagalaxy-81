#!/bin/sh
# 5c/5d fidelity gates (guarded, cache-ON, -t 4):
#   1. prefill logits dumps OFF / Q8_SDOT / KQ8_SDOT / both  -> cosine + top-10
#   2. greedy n=16 text OFF vs both                          -> token equality
# Usage: sh tools/ab_sdot_fidelity.sh
cd "$(dirname "$0")/.."
M=~/models/qwen4/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
E=~/models/qwen4/Qwen4-35B-A3B-engram-IQ4_NL.gguf
T=/data/data/com.termux/files/usr/tmp/opencode
P="The theory of relativity fundamentally changed physics because it showed that space and time are not separate absolutes but one fabric, and that the speed of light is the same for every observer no matter how fast they move. This led directly to"

dump() { # $1=tag  $2...=env assignments
    tag=$1; shift
    sh tools/run_guarded.sh env FOLD8_Q4_TRACE=1 FOLD8_EXPERT_CACHE_MB=512 "$@" \
        ./fold8 -m "$M" --engram "$E" -p "$P" --temp 0 --seed 1 \
        --dump-logits "$T/log_$tag.bin" > "$T/fid_$tag.out" 2> "$T/fid_$tag.err"
    echo "$tag rc=$? $(grep -E 'sha256' "$T/fid_$tag.err" "$T/fid_$tag.out" | head -1)"
}

text() { # $1=tag  $2...=env assignments
    tag=$1; shift
    sh tools/run_guarded.sh env FOLD8_EXPERT_CACHE_MB=512 "$@" \
        ./fold8 -m "$M" --engram "$E" -p "$P" --temp 0 --seed 1 -n 16 \
        > "$T/txt_$tag.out" 2> "$T/txt_$tag.err"
    echo "$tag text rc=$?"
}

dump off1
dump q8 FOLD8_Q8_SDOT=1
dump kq8 FOLD8_KQ8_SDOT=1
dump both FOLD8_Q8_SDOT=1 FOLD8_KQ8_SDOT=1
dump off2   # drift control: off1 vs off2 bracket the SDOT arms
text off
text both

python3 "$T/cos_cmp.py" "$T/log_off1.bin" "$T/log_q8.bin"  | sed 's/^/off-vs-q8  /'
python3 "$T/cos_cmp.py" "$T/log_off1.bin" "$T/log_kq8.bin" | sed 's/^/off-vs-kq8 /'
python3 "$T/cos_cmp.py" "$T/log_off1.bin" "$T/log_both.bin"| sed 's/^/off-vs-both/'
python3 "$T/cos_cmp.py" "$T/log_off1.bin" "$T/log_off2.bin"| sed 's/^/off-vs-off2/'
echo "--- text off ---";  cat "$T/txt_off.out"
echo "--- text both ---"; cat "$T/txt_both.out"
if cmp -s "$T/txt_off.out" "$T/txt_both.out"; then echo "TEXT IDENTICAL"; else echo "TEXT DIVERGED"; fi