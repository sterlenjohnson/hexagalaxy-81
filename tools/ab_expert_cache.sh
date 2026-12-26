#!/bin/sh
# Alternating A/B: engine default (OS page cache over the mmap'd model) vs the
# explicit expert weight cache (FOLD8_EXPERT_CACHE_MB).
#
# README bench shape: --bench --bench-pp 8 --bench-tg 8 -t 4 -c 64.
# Each round runs base then cache so drift (thermal, background load) hits both
# arms equally; a rest pause between rounds lets the device cool (back-to-back
# heavy runs were observed to decay 0.55 -> 0.30 tok/s decode thermally).
#
# Usage: sh tools/ab_expert_cache.sh [rounds] [cache_mb] [rest_seconds]
# Env overrides:
#   M / E          model paths
#   CACHE_MB       cache budget (default 512)
#   REST           rest seconds between rounds (default 60)
#   LOG            log path
#   PROMPT         chat-style mode: -p "$PROMPT" -n NP --temp 0 -t THREADS -c CTX
#                  (NP default 16, THREADS default 4, CTX default 128)
#   ARGS           custom fold8 args (word-split; default: the short bench
#                  shape --bench --bench-pp 8 --bench-tg 8 -t 4 -c 64)
set -e
cd "$(dirname "$0")/.."

ROUNDS=${1:-2}
CACHE_MB=${2:-${CACHE_MB:-512}}
REST=${3:-${REST:-60}}
M=${M:-$HOME/models/qwen4/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf}
E=${E:-$HOME/models/qwen4/Qwen4-35B-A3B-engram-IQ4_NL.gguf}
LOG=${LOG:-/data/data/com.termux/files/usr/tmp/opencode/ab_cache.log}
: > "$LOG"

if [ -n "$PROMPT" ]; then
    set -- -m "$M" --engram "$E" -p "$PROMPT" -n "${NP:-16}" --temp 0 \
           -t "${THREADS:-4}" -c "${CTX:-128}"
else
    # intentional word splitting: ARGS is a custom argument list
    set -- -m "$M" --engram "$E" ${ARGS:---bench --bench-pp 8 --bench-tg 8 -t 4 -c 64}
fi

i=1
while [ "$i" -le "$ROUNDS" ]; do
    for arm in base cache; do
        echo "=== round $i arm $arm ===" >> "$LOG"
        if [ "$arm" = cache ]; then
            FOLD8_EXPERT_CACHE_MB="$CACHE_MB" ./fold8 "$@" >> "$LOG" 2>&1
        else
            ./fold8 "$@" >> "$LOG" 2>&1
        fi
        echo "round $i arm $arm done"
        if [ "$arm" = cache ] && [ "$i" -lt "$ROUNDS" ]; then
            sleep "$REST"
        fi
    done
    i=$((i + 1))
done

echo
echo "== per-run: prefill tok/s | decode tok/s | rss MB | cache hit% =="
awk '
    function emit() {
        if (arm ~ /cache/)
            printf "  %-11s pp %6.2f  tg %6.2f  rss %8.1f  hit %6.2f%%\n", arm, pp, tg, rss, hr
        else
            printf "  %-11s pp %6.2f  tg %6.2f  rss %8.1f\n", arm, pp, tg, rss
    }
    /^=== round/ { if (arm != "") emit(); arm = $3 " " $5; pp = tg = rss = 0; hr = 0; next }
    /^prefill/   { pp = $(NF-1); next }
    /^decode/    { tg = $(NF-1); next }
    /^rss/       { rss = $(NF-1); next }
    /^total/     { rss = $(NF-1); next }   # chat-style runs fold rss into total
    /hit_rate=/  { hr = $0; sub(/.*hit_rate=/, "", hr); sub(/%.*/, "", hr); hr = hr + 0; next }
    END          { if (arm != "") emit() }
' "$LOG"
echo "  full log: $LOG"
