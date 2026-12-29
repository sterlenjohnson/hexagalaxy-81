#!/data/data/com.termux/files/usr/bin/bash
# bench_cpu_limit.sh [dory|qwen4|gemma|inkling] [n_predict]
# Benchmarks fractional CPU limits (-t 4.5), prefill/decode splits (--prefill-t /
# --decode-t), Docker-style duty limiting (-t 6 --cpu-limit 50% vs -t 3), and the
# dynamic temperature + context-length governor (--cpu-dyn) at --temp 0.
# Verifies every mode produces identical greedy output (same md5).
set -u
cd "$(dirname "$0")/.." || exit 1

B=${FOLD8_BIN:-./fold8}
D=${MODELS:-$HOME/models}
MODEL=${1:-dory}
NTOK=${2:-48}
OUT=tools/out/bench_cpu_limit
mkdir -p "$OUT"

case "$MODEL" in
  dory)
    MFILE=$(ls "$D"/dory2/*.gguf 2>/dev/null | grep -v mmproj | head -1)
    BASE_ARGS=(-c 2048 --temp 0)
    BASE_ENV=(FOLD8_CPU_GOV_LOG=1)
    ;;
  qwen4)
    MFILE="$D/qwen4/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
    EN="$D/qwen4/Qwen4-35B-A3B-engram-IQ4_NL.gguf"
    BASE_ARGS=(--engram "$EN" -c 2048 --temp 0)
    BASE_ENV=(FOLD8_CPU_GOV_LOG=1 FOLD8_EXPERT_CACHE_MB=256 FOLD8_DENSE_PIN=0 FOLD8_ROUTE_SWAP=-1 FOLD8_HOT_EXPERTS=0 FOLD8_NPU_GDN=0)
    ;;
  gemma)
    MFILE="$D/gemma4/e4b/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf"
    BASE_ARGS=(-c 2048 --temp 0)
    BASE_ENV=(FOLD8_CPU_GOV_LOG=1 GEMMA_DRAFT=4 GEMMA_PMIN=0.8)
    ;;
  inkling)
    MFILE=$(ls "$D"/inkling2/*.gguf 2>/dev/null | grep -viE 'mmproj|dspark' | head -1)
    BASE_ARGS=(-c 2048 --temp 0)
    BASE_ENV=(FOLD8_CPU_GOV_LOG=1)
    ;;
  *)
    echo "usage: $0 [dory|qwen4|gemma|inkling] [n_predict]" >&2
    exit 2
    ;;
esac

if [ ! -f "$MFILE" ]; then
  echo "model not found: $MFILE" >&2
  exit 1
fi

SHORT_PROMPT="Explain in detail how a CPU scheduler balances burst throughput against sustained thermal limits on mobile SoCs."
LONG_PROMPT="$(cat tools/texts/long.txt)
Summarize the key points above in three concise sentences."

freq_mhz() {
  local f0 f6
  f0=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null || echo 0)
  f6=$(cat /sys/devices/system/cpu/cpu6/cpufreq/scaling_max_freq 2>/dev/null || echo 0)
  printf "%d/%d" $((f0 / 1000)) $((f6 / 1000))
}

echo "=== CPU Limit & Governor Benchmark ($MODEL, n=$NTOK, greedy --temp 0) ==="
printf "%-20s %8s %8s %7s %7s %8s %11s %12s\n" \
  "mode" "pp_t/s" "tg_t/s" "pp_cpu" "tg_cpu" "act/max" "maxMHz(p/P)" "md5"
printf "%-20s %8s %8s %7s %7s %8s %11s %12s\n" \
  "--------------------" "--------" "--------" "-------" "-------" "--------" "-----------" "------------"

REF_MD5=""
MISMATCH=0

run_case() {
  local name=$1 kind=$2; shift 2
  local prompt="$SHORT_PROMPT" n="$NTOK"
  if [ "$kind" = long ]; then
    prompt="$LONG_PROMPT"
    n=24
  fi
  local txt="$OUT/${MODEL}_${name}.txt"
  local err="$OUT/${MODEL}_${name}.err"
  local fpre=$(freq_mhz)
  env "${BASE_ENV[@]}" "$B" -m "$MFILE" "${BASE_ARGS[@]}" -n "$n" -p "$prompt" "$@" > "$txt" 2> "$err"
  local rc=$?
  local fpost=$(freq_mhz)
  if [ $rc -ne 0 ] || [ ! -s "$txt" ]; then
    printf "%-20s FAIL rc=%d (%s)\n" "$name" "$rc" "$(tail -1 "$err")"
    MISMATCH=$((MISMATCH + 1))
    return
  fi
  local md=$(md5sum < "$txt" | cut -c1-12)
  if [ "$kind" = short ]; then
    if [ -z "$REF_MD5" ]; then
      REF_MD5="$md"
    elif [ "$md" != "$REF_MD5" ]; then
      MISMATCH=$((MISMATCH + 1))
      md="${md}!"
    fi
  fi

  local pp tg pp_cpu tg_cpu act
  if grep -q '^prefill:' "$err"; then
    pp=$(awk '/^prefill:/{for(i=1;i<=NF;i++) if($i=="=") print $(i+1)}' "$err" | tail -1)
    tg=$(awk '/^decode :/{for(i=1;i<=NF;i++) if($i=="=") print $(i+1)}' "$err" | tail -1)
  else
    pp=$(awk '/^\[prompt /{gsub(/,/,""); print $4}' "$err" | tail -1)
    tg=$(awk '/^\[prompt /{gsub(/,/,""); print $10}' "$err" | tail -1)
  fi
  pp_cpu=$(awk '/^cpu gov:/{print $4}' "$err" | tail -1)
  tg_cpu=$(awk '/^cpu gov:/{for(i=1;i<=NF;i++) if($i=="decode") print $(i+1)}' "$err" | tail -1)
  act=$(awk '/^cpu gov:/{for(i=1;i<=NF;i++) if($i ~ /^act=/) { sub(/^act=/,"",$i); print $i }}' "$err" | tail -1)
  printf "%-20s %8s %8s %7s %7s %8s %11s %12s\n" \
    "$name" "${pp:-?}" "${tg:-?}" "${pp_cpu:-?}" "${tg_cpu:-?}" "${act:-?}" "$fpost" "$md"
  # Print thermal line if present
  local th=$(grep -o 'thermal .*' "$err" | tail -1)
  if [ -n "$th" ]; then
    printf "  -> %s (pre-MHz %s)\n" "$th" "$fpre"
  fi
}

run_case "t6_base"     short -t 6
run_case "t4.5_frac"   short -t 4.5
run_case "pp6_tg4.5"   short --prefill-t 6 --decode-t 4.5
run_case "pp6_tg3.5"   short --prefill-t 6 --decode-t 3.5
run_case "t6_lim50pct" short -t 6 --cpu-limit 50%
run_case "t3_steady"   short -t 3
run_case "dyn_bal"     short -t 6 --cpu-dyn=balanced
run_case "dyn_cool85"  short -t 6 --cpu-dyn=cool --thermal-target 0.85
run_case "dyn_long"    long  -t 6 --cpu-dyn=balanced

echo ""
if [ $MISMATCH -eq 0 ]; then
  echo "OK: all short-prompt modes matched greedy md5 $REF_MD5"
else
  echo "FAIL: $MISMATCH mode(s) mismatched or failed (ref=$REF_MD5)" >&2
  exit 1
fi
