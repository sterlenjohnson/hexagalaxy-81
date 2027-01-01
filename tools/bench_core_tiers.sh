#!/data/data/com.termux/files/usr/bin/bash
# bench_core_tiers.sh [dory|dory-npu|gemma|gemma-cpu|qwen4|inkling] [n_predict]
# Benchmarks heterogeneous Snapdragon core tiers (--pt / --prt),
# separate prefill vs decode core splits (--prefill-pt/prt, --decode-pt/prt),
# fractional per-tier threads, Docker-style caps (--cpu-limit, --decode-cpu-limit,
# --pt-limit), and --cpu-dyn with tier-aware shedding at --temp 0.
# Verifies every mode produces identical greedy output (same md5).
set -u
cd "$(dirname "$0")/.." || exit 1

B=${FOLD8_BIN:-./fold8}
D=${MODELS:-$HOME/models}
MODEL=${1:-dory}
NTOK=${2:-48}
OUT=tools/out/bench_core_tiers
mkdir -p "$OUT"

case "$MODEL" in
  dory)
    MFILE=$(ls "$D"/dory2/*.gguf 2>/dev/null | grep -v mmproj | head -1)
    BASE_ARGS=(-c 2048 --temp 0)
    BASE_ENV=(FOLD8_CPU_GOV_LOG=1 FOLD8_DORY_NPU=0)
    ;;
  dory-npu)
    MFILE=$(ls "$D"/dory2/*.gguf 2>/dev/null | grep -v mmproj | head -1)
    BASE_ARGS=(-c 2048 --temp 0)
    BASE_ENV=(FOLD8_CPU_GOV_LOG=1 FOLD8_DORY_NPU=1)
    ;;
  gemma)
    MFILE="$D/gemma4/e4b/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf"
    BASE_ARGS=(-c 2048 --temp 0)
    BASE_ENV=(FOLD8_CPU_GOV_LOG=1 GEMMA_DRAFT=4 GEMMA_PMIN=0.8)
    ;;
  gemma-cpu)
    MFILE="$D/gemma4/e4b/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf"
    BASE_ARGS=(-c 2048 --temp 0)
    BASE_ENV=(FOLD8_CPU_GOV_LOG=1 FOLD8_GEMMA_NPU=0 GEMMA_DRAFT=4 GEMMA_PMIN=0.8)
    ;;
  qwen4)
    MFILE="$D/qwen4/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
    EN="$D/qwen4/Qwen4-35B-A3B-engram-IQ4_NL.gguf"
    BASE_ARGS=(--engram "$EN" -c 2048 --temp 0)
    BASE_ENV=(FOLD8_CPU_GOV_LOG=1 FOLD8_EXPERT_CACHE_MB=256 FOLD8_DENSE_PIN=0 FOLD8_ROUTE_SWAP=-1 FOLD8_HOT_EXPERTS=0 FOLD8_NPU_GDN=0)
    ;;
  inkling)
    MFILE=$(ls "$D"/inkling2/*.gguf 2>/dev/null | grep -viE 'mmproj|dspark' | head -1)
    BASE_ARGS=(-c 2048 --temp 0)
    BASE_ENV=(FOLD8_CPU_GOV_LOG=1)
    ;;
  *)
    echo "usage: $0 [dory|dory-npu|gemma|gemma-cpu|qwen4|inkling] [n_predict]" >&2
    exit 2
    ;;
esac

if [ ! -f "$MFILE" ]; then
  echo "model not found: $MFILE" >&2
  exit 1
fi

PROMPT="$(cat tools/texts/prose.txt)
Summarize the key points above in two clear sentences."

freq_mhz() {
  local f0 f6
  f0=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null || echo 0)
  f6=$(cat /sys/devices/system/cpu/cpu6/cpufreq/scaling_max_freq 2>/dev/null || echo 0)
  printf "%d/%d" $((f0 / 1000)) $((f6 / 1000))
}

echo "=== Heterogeneous Core Tier Benchmark ($MODEL, n=$NTOK, greedy --temp 0) ==="
printf "%-22s %8s %8s %7s %7s %11s %24s %12s\n" \
  "mode" "pp_t/s" "tg_t/s" "pp_cpu" "tg_cpu" "maxMHz(P/Pr)" "tiers(pre|dec)" "md5"
printf "%-22s %8s %8s %7s %7s %11s %24s %12s\n" \
  "----------------------" "--------" "--------" "-------" "-------" "-----------" "------------------------" "------------"

REF_MD5=""
MISMATCH=0

run_case() {
  local name=$1; shift
  local txt="$OUT/${MODEL}_${name}.txt"
  local err="$OUT/${MODEL}_${name}.err"
  env "${BASE_ENV[@]}" "$B" -m "$MFILE" "${BASE_ARGS[@]}" -n "$NTOK" -p "$PROMPT" "$@" > "$txt" 2> "$err"
  local rc=$?
  local fpost=$(freq_mhz)
  if [ $rc -ne 0 ] || [ ! -s "$txt" ]; then
    printf "%-22s FAIL rc=%d (%s)\n" "$name" "$rc" "$(tail -1 "$err")"
    MISMATCH=$((MISMATCH + 1))
    return
  fi
  local md=$(md5sum < "$txt" | cut -c1-12)
  if [ -z "$REF_MD5" ]; then
    REF_MD5="$md"
  elif [ "$md" != "$REF_MD5" ]; then
    MISMATCH=$((MISMATCH + 1))
    md="${md}!"
  fi
  local pp tg pp_cpu tg_cpu tiers
  if grep -q '^prefill:' "$err"; then
    pp=$(awk '/^prefill:/{for(i=1;i<=NF;i++) if($i=="=") print $(i+1)}' "$err" | tail -1)
    tg=$(awk '/^decode :/{for(i=1;i<=NF;i++) if($i=="=") print $(i+1)}' "$err" | tail -1)
  else
    pp=$(awk '/^\[prompt /{gsub(/,/,""); print $4}' "$err" | tail -1)
    tg=$(awk '/^\[prompt /{gsub(/,/,""); print $10}' "$err" | tail -1)
  fi
  pp_cpu=$(awk '/^cpu gov:/{print $4}' "$err" | tail -1)
  tg_cpu=$(awk '/^cpu gov:/{for(i=1;i<=NF;i++) if($i=="decode") print $(i+1)}' "$err" | tail -1)
  tiers=$(awk '/^cpu gov:/{
    s=""; for(i=1;i<=NF;i++) if($i ~ /^\[/) { s = s (s ? "|" : "") $i }
    print s ? s : "unpinned"
  }' "$err" | tail -1)
  printf "%-22s %8s %8s %7s %7s %11s %24s %12s\n" \
    "$name" "${pp:-?}" "${tg:-?}" "${pp_cpu:-?}" "${tg_cpu:-?}" "$fpost" "${tiers:-?}" "$md"
}

run_case "eas_t6_default"   -t 6
run_case "prime_2Pr"        --pt 0 --pr 2
run_case "perf_6P"          --pt 6 --pr 0
run_case "mix_4P_2Pr"       --pt 4 --pr 2
run_case "mix_6P_2Pr"       --pt 6 --pr 2
run_case "split_8t_to_2Pr"  --prefill-pt 6 --prefill-pr 2 --decode-pt 0 --decode-pr 2
run_case "split_8t_to_4.5"  --prefill-pt 6 --prefill-pr 2 --decode-pt 2.5 --decode-pr 2
run_case "split_lim50_dec"  --prefill-pt 6 --prefill-pr 2 --decode-pt 6 --decode-pr 2 --decode-cpu-limit 50%
run_case "pt_lim50_2Pr"     --pt 6 --pt-limit 50% --pr 2
run_case "dyn_bal_6P_2Pr"   --pt 6 --pr 2 --cpu-dyn=balanced

echo ""
if [ $MISMATCH -eq 0 ]; then
  echo "OK: all modes matched greedy md5 $REF_MD5"
else
  echo "FAIL: $MISMATCH mode(s) mismatched or failed (ref=$REF_MD5)" >&2
  exit 1
fi
