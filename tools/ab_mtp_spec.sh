#!/bin/sh
# Alternating A/B: plain greedy vs --mtp-spec (MTP speculative decoding).
#
# README shape: -t 8 -c 128 -n 16 --temp 0 on a raw prompt. Each round runs
# plain then spec; the generated text must be byte-identical between arms
# (spec decoding is greedy-identity by design: rejection keeps row 0's real
# progression). A rest pause between rounds lets the device cool.
#
# Usage: sh tools/ab_mtp_spec.sh [rounds] [rest_seconds]
# Env overrides: M / E (model paths), P (prompt), REST, LOGDIR.
set -e
cd "$(dirname "$0")/.."

ROUNDS=${1:-2}
REST=${2:-${REST:-60}}
M=${M:-$HOME/models/qwen4/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf}
E=${E:-$HOME/models/qwen4/Qwen4-35B-A3B-engram-IQ4_NL.gguf}
P=${P:-The capital of France is}
LOGDIR=${LOGDIR:-/data/data/com.termux/files/usr/tmp/opencode}
LOG=$LOGDIR/ab_mtp.log
: > "$LOG"

i=1
while [ "$i" -le "$ROUNDS" ]; do
    for arm in plain spec; do
        out=$LOGDIR/mtp_r${i}_${arm}.out
        err=$LOGDIR/mtp_r${i}_${arm}.err
        if [ "$arm" = spec ]; then
            ./fold8 -m "$M" --engram "$E" --raw -t 8 -c 128 -p "$P" -n 16 \
                --temp 0 --mtp-spec > "$out" 2> "$err"
        else
            ./fold8 -m "$M" --engram "$E" --raw -t 8 -c 128 -p "$P" -n 16 \
                --temp 0 > "$out" 2> "$err"
        fi
        echo "round $i arm $arm done"
        echo "=== round $i arm $arm ===" >> "$LOG"
        grep -E "^prefill:|^decode :|^total" "$err" >> "$LOG"
        grep "\[mtp\] spec:" "$err" >> "$LOG" || true
        if [ "$arm" = spec ] && [ "$i" -lt "$ROUNDS" ]; then
            sleep "$REST"
        fi
    done
    i=$((i + 1))
done

echo
echo "== per-run: prefill | decode | total | [mtp] spec stats =="
awk '
    /^=== round/ {
        if (arm != "")
            printf "  %-11s %s | %s | %s%s\n", arm, pf, dec, tot,
                   (sp == "" ? "" : " | " sp)
        arm = $3 " " $5; pf = dec = tot = sp = ""; next
    }
    /^prefill:/      { pf = $0; sub(/^prefill: /, "", pf); next }
    /^decode :/      { dec = $0; sub(/^decode : /, "", dec); next }
    /^total  :/      { tot = $0; sub(/^total  : /, "", tot); next }
    /\[mtp\] spec:/  { sp = $0; sub(/^.*\[mtp\] spec: /, "", sp); next }
    END              { if (arm != "") printf "  %-11s %s | %s | %s%s\n", arm, pf, dec, tot, (sp == "" ? "" : " | " sp) }
' "$LOG"

echo
echo "== text identity (plain vs spec, per round) =="
j=1
while [ "$j" -le "$ROUNDS" ]; do
    if diff -q "$LOGDIR/mtp_r${j}_plain.out" "$LOGDIR/mtp_r${j}_spec.out" > /dev/null 2>&1; then
        echo "  round $j: identical"
    else
        echo "  round $j: DIFFERS"
        diff "$LOGDIR/mtp_r${j}_plain.out" "$LOGDIR/mtp_r${j}_spec.out" | head -4
    fi
    j=$((j + 1))
done
echo "  runs: $LOGDIR/mtp_r*.{out,err}  summary: $LOG"
