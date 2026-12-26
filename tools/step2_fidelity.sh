#!/bin/sh
# Step 2: 5d fidelity matrix - teacher-forced KL/NLL/cos/top-10 for
#   (a) 5d on ALL Q4_K/Q5_K sites, (b) 5d with the vocab head excluded,
# against the pure-f32 baseline. Plus bench ms/fwd for the scope ablation.
# Protocol: cache-ON 512 MiB, -t 4, guarded. TF = len sequential forwards.
# Usage: sh tools/step2_fidelity.sh
cd "$(dirname "$0")/.."
M=~/models/qwen4/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
E=~/models/qwen4/Qwen4-35B-A3B-engram-IQ4_NL.gguf
T=/data/data/com.termux/files/usr/tmp/opencode
REF="$(cat tools/tf_ref.txt)"

# token ids of the reference (strip the leading count line)
./fold8 -m "$M" --engram "$E" -p "$REF" -c 160 --n-predict 0 --dump-tokens 2>/dev/null | tail -1 > "$T/tf_ref_ids.txt"
echo "ref tokens: $(wc -w < "$T/tf_ref_ids.txt")"

tf() { # $1=tag $2...=env
    tag=$1; shift
    sh tools/run_guarded.sh env FOLD8_EXPERT_CACHE_MB=512 "$@" \
        ./fold8 -m "$M" --engram "$E" -p "$REF" -c 160 --n-predict 0 \
        --tf-logits "$T/tf_$tag.bin" > "$T/tf_$tag.out" 2> "$T/tf_$tag.err"
    echo "$tag rc=$? $(grep -E 'wrote|sha256' "$T/tf_$tag.err" | head -2 | tr '\n' ' ')"
}
bench() { # $1=tag $2...=env
    tag=$1; shift
    sh tools/run_guarded.sh env FOLD8_Q4_TRACE=1 FOLD8_EXPERT_CACHE_MB=512 "$@" \
        ./fold8 -m "$M" --engram "$E" --bench --bench-pp 8 --bench-tg 16 \
                 --warmup -t 4 -c 64 > "$T/b2_$tag.out" 2> "$T/b2_$tag.err"
    echo "$tag rc=$?"
    grep -E "^prefill|^decode|^rss" "$T/b2_$tag.out"
    grep -E "q4 phase|moe-decomp|serve:" "$T/b2_$tag.err"
}

tf off   FOLD8_Q8_SDOT=0 FOLD8_KQ8_SDOT=0
tf all   FOLD8_Q8_SDOT=1 FOLD8_KQ8_SDOT=1
tf nh    FOLD8_Q8_SDOT=1 FOLD8_KQ8_SDOT=1 FOLD8_KQ8_NOHEAD=1

bench off   FOLD8_Q8_SDOT=0 FOLD8_KQ8_SDOT=0
bench nh    FOLD8_Q8_SDOT=1 FOLD8_KQ8_SDOT=1 FOLD8_KQ8_NOHEAD=1

python3 tools/tf_metrics.py "$T/tf_ref_ids.txt" "$T/tf_off.bin" \
    "$T/tf_all.bin" "$T/tf_nh.bin"