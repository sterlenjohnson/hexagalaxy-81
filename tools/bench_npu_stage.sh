#!/data/data/com.termux/files/usr/bin/bash
# bench_npu_stage.sh [dory|gemma] [rounds] [cooldown_s]
# A/B of NPU weight-staging overlap (FOLD8_NPU_STAGE_OVERLAP, FOLD8_NPU_STAGE_THREADS).
# Arms alternate each round (ABBA-style) with a cool-down so thermal drift does not bias one arm.
# Greedy output md5 must match across arms.
set -u
cd "$(dirname "$0")/.." || exit 1
B=${FOLD8_BIN:-./fold8}
MODEL=${1:-dory}; ROUNDS=${2:-3}; COOL=${3:-40}
case "$MODEL" in
  dory)  MF=$(ls $HOME/models/dory2/*.gguf | grep -v mmproj | head -1) ;;
  gemma) MF=$HOME/models/gemma4/e4b/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf ;;
  *) echo "usage: $0 [dory|gemma] [rounds] [cooldown_s]" >&2; exit 2 ;;
esac
P="$(cat tools/texts/long.txt) Summarize in one sentence."
ARMS=("off:FOLD8_NPU_STAGE_OVERLAP=0" "t1:FOLD8_NPU_STAGE_THREADS=1" "t2:FOLD8_NPU_STAGE_THREADS=2" "t4:FOLD8_NPU_STAGE_THREADS=4")
declare -A SUM CNT; REF=""; BAD=0
run() {
  local name=${1%%:*} envv=${1#*:}
  local out; out=$(env "$envv" $B -m "$MF" -n 8 --temp 0 -c 2048 -p "$P" --prefill-pt 4 --prefill-pr 2 --decode-pt 6 --decode-pr 2 2>"$TMPDIR/err.txt")
  local md; md=$(printf %s "$out" | md5sum | cut -c1-8)
  [ -z "$REF" ] && REF=$md; [ "$md" != "$REF" ] && { BAD=$((BAD+1)); md="$md!"; }
  local tps stg; tps=$(grep -o 'prompt [0-9]* tok, [0-9.]*' "$TMPDIR/err.txt" | awk '{print $4}')
  stg=$(grep -o 'stage [0-9.]*' "$TMPDIR/err.txt" | head -1 | awk '{print $2}')
  printf "  %-4s %8s tok/s  stage %5ss  md5 %s\n" "$name" "$tps" "$stg" "$md"
  SUM[$name]=$(awk -v a="${SUM[$name]:-0}" -v b="$tps" 'BEGIN{print a+b}'); CNT[$name]=$(( ${CNT[$name]:-0} + 1 ))
  sleep "$COOL"
}
TMPDIR=${TMPDIR:-/tmp}
for r in $(seq 1 "$ROUNDS"); do
  echo "round $r"
  if [ $((r % 2)) -eq 1 ]; then for a in "${ARMS[@]}"; do run "$a"; done
  else for ((i=${#ARMS[@]}-1;i>=0;i--)); do run "${ARMS[$i]}"; done; fi
done
echo "mean prefill tok/s ($MODEL):"
for a in "${ARMS[@]}"; do n=${a%%:*}; awk -v n="$n" -v s="${SUM[$n]}" -v c="${CNT[$n]}" 'BEGIN{printf "  %-4s %.1f\n", n, s/c}'; done
[ "$BAD" -eq 0 ] && echo "OK: identical greedy output" || { echo "FAIL: $BAD mismatches" >&2; exit 1; }
