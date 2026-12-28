#!/data/data/com.termux/files/usr/bin/bash
# quality.sh TAG [ENV=..]... : Qwen4 quality gate against the all-f32 reference.
# quality.sh --ref           : (re)build the f32 reference dumps (about 0.7 GB, slow)
#
#   write  four texts x 128 positions, one decode step per position
#   read   the same texts, a fresh batched prefill for every 8th position from 16 on
#   deep   a 1200-token prefill, then 24 decode steps (does reading leave a good state?)
#   far    106 steps after 3780 tokens (sparse attention)
#
# Limit for a new default: KL at most 0.02 in every row. (The defaults of 2026-12-28 score write
# 0.0226, read 0.0062, deep 0.0095: "write" is already over and must not get worse.) Exact routing unless the arm sets
# FOLD8_ROUTE_SWAP itself. PARTS="write read deep far" selects parts. KEEP=1 keeps the dumps.
cd "$(dirname "$0")/.." || exit 1
B=${FOLD8_BIN:-./fold8}; O=tools/out/quality; D=${MODELS:-$HOME/models}/qwen4; mkdir -p "$O"
M=$D/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf; E=$D/Qwen4-35B-A3B-engram-IQ4_NL.gguf
F32=(FOLD8_Q8_SDOT=0 FOLD8_KQ8_SDOT=0 FOLD8_IQ1_INT8=0 FOLD8_BF16_DOT=0 FOLD8_ATTN_SPLIT=0 FOLD8_SME=0 FOLD8_SME_ATTN=0 FOLD8_NPU_GDN=0)
ec=${EC:-$(awk '/MemAvailable/{m=int($2/1024)-2400; if (m < 512) m = 512; if (m > 2048) m = 2048; print m}' /proc/meminfo)}   # speed only
BASE=(FOLD8_HOT_EXPERTS=0 FOLD8_ROUTE_SWAP=-1 FOLD8_EXPERT_CACHE_MB="$ec" FOLD8_DENSE_PIN="${PIN:-0}")
PARTS=${PARTS:-write read deep far}; TEXTS="prose code chat world"
[ $# -ge 1 ] || { sed -n 2,14p "$0"; exit 1; }
tag=$1; shift; arm=("$@")
[ "$tag" = --ref ] && { tag=ref; arm=("${F32[@]}"); }

# dump FILE TEXT ENV...
dump() {
    local f=$1 t=$2 i a; shift 2
    for ((i = 0; i < 40; i++)); do a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); [ "$a" -ge "${NEED:-2300}" ] && break; sleep 3; done
    [ "$a" -ge "${NEED:-2300}" ] || { echo "not enough memory: $a MB"; exit 2; }
    env "${BASE[@]}" "${arm[@]}" "$@" bash tools/memguard.sh timeout 2400 "$B" -m "$M" --engram "$E" --raw \
        --prompt-file "tools/texts/$t.txt" -n 1 -c "$ctx" --tf-logits "$f" 2> "$O/$tag.err" > /dev/null ||
        { echo "$tag $t failed:"; tail -3 "$O/$tag.err"; exit 1; }
}
# score PART "METRIC ARGS" FILE...
rows=""
score() {
    local part=$1 args=$2 t; shift 2
    for t in "$@"; do
        # shellcheck disable=SC2086
        r=$(python3 -I tools/tf_metrics.py --raw $args "$O/ref.$part.$t.bin.ids" "$O/ref.$part.$t.bin" "$O/$tag.$part.$t.bin") || { echo "$r"; exit 1; }
        rows+="$part $r"$'\n'
        echo "$r" | awk -v p="$part" -v t="$t" '{printf "    %s %-6s KL %.5f\n", p, t, $2/$1}'
        [ "${KEEP:-0}" = 1 ] || rm -f "$O/$tag.$part.$t.bin" "$O/$tag.$part.$t.bin.ids"
    done
}
for p in $PARTS; do
    ctx=2048
    case $p in
    write) args=""; ts=$TEXTS; ev=(FOLD8_TF_LEN=129) ;;
    read)  args="--from 16 --stride 8"; ts=$TEXTS; ev=(FOLD8_TF_LEN=129 FOLD8_TF_PREFILL=1 FOLD8_TF_FROM=16 FOLD8_TF_STRIDE=8) ;;
    deep)  args="--from 1200"; ts=long; ev=(FOLD8_TF_LEN=1241 FOLD8_TF_FROM=1200) ;;
    far)   args="--from 3780"; ts=far; ctx=4096; ev=(FOLD8_TF_LEN=3887 FOLD8_TF_FROM=3780) ;;
    *) echo "unknown part $p"; exit 1 ;;
    esac
    for t in $ts; do
        dump "$O/$tag.$p.$t.bin" "$t" "${ev[@]}"
        # shellcheck disable=SC2086
        [ "$tag" = ref ] || score "$p" "$args" $t
    done
done
[ "$tag" = ref ] && { du -sh "$O"; exit 0; }
printf '%s' "$rows" | awk -v tag="$tag" '
    { n[$1] += $2; kl[$1] += $3; if ($4 > mx[$1]) mx[$1] = $4; b[$1] += $5; a[$1] += $6; h[$1] += $7; if (!($1 in o)) { o[$1] = ++k; nm[k] = $1 } }
    END { bad = 0
        for (i = 1; i <= k; i++) { p = nm[i]; v = kl[p] / n[p]; if (!(v <= 0.02)) bad = 1
            printf "%-16s %-5s n %3d  KL %.5f max %.3f  NLL %.4f -> %.4f (%+.4f)  argmax %.1f%%%s\n", tag, p, n[p], v, mx[p], b[p]/n[p], a[p]/n[p], (a[p]-b[p])/n[p], 100*h[p]/n[p], v <= 0.02 ? "" : "  OVER 0.02" }
        exit bad }' | tee -a "$O/results.log"
exit "${PIPESTATUS[1]}"
