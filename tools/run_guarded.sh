#!/bin/sh
# run_guarded.sh - guardrail wrapper for A/B measurements (directive
# 2026-12-17): prints binary path + sha256 + build timestamp, all FOLD8_*
# env vars, thermal zone temps, per-CPU current/max freq, and memory state
# before and after the wrapped command.
# Usage: sh tools/run_guarded.sh <cmd> [args...]
cd "$(dirname "$0")/.." || exit 1

snap() {
    echo "--- guardrail snapshot: $1 ---"
    echo "binary: $PWD/fold8"
    sha256sum fold8 2>/dev/null | sed 's/^/sha256: /'
    mt=$(stat -c %Y fold8 2>/dev/null)
    [ -n "$mt" ] && echo "built:  $(date -d @$mt '+%Y-%m-%d %H:%M:%S' 2>/dev/null || echo "epoch $mt")"
    echo "env:"
    env | grep '^FOLD8_' | sed 's/^/  /'
    env | grep -q '^FOLD8_' || echo "  (none)"
    for z in /sys/class/thermal/thermal_zone*; do
        if [ -r "$z/temp" ]; then
            printf "  thermal %-22s %s\n" "$(cat "$z/type" 2>/dev/null)" "$(cat "$z/temp")"
        fi
    done | sort -k3 -rn | head -6
    printf "cpu cur (kHz): "
    for c in /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq; do
        printf "%s " "$(cat "$c" 2>/dev/null)"
    done
    echo
    printf "cpu max (kHz): "
    for c in /sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq; do
        printf "%s " "$(cat "$c" 2>/dev/null)"
    done
    echo
    grep -E "^MemAvailable|^SwapTotal|^SwapCached|^SwapFree" /proc/meminfo | sed 's/^/  /'
    # pswpin/pswpout live in /proc/vmstat, which is not readable in this
    # environment; SwapTotal/Cached/Free deltas are the available proxy.
    echo "  load:$(cat /proc/loadavg 2>/dev/null)"
    # Regime diagnostics (step-3 slow-regime mystery: 2x calc swing with
    # similar clocks/swap): CPU affinity + wake-lock + screen state.
    echo "  Cpus_allowed_list:$(grep Cpus_allowed_list /proc/self/status 2>/dev/null | awk '{print $2}')"
    if command -v termux-wake-lock >/dev/null 2>&1; then
        if ps -ef 2>/dev/null | grep -q "[w]ake-lock\|[t]ermux-wake"; then
            echo "  wake-lock: active"
        else
            echo "  wake-lock: NOT held"
        fi
    else
        echo "  wake-lock: n/a"
    fi
    blank=$(cat /sys/class/graphics/fb0/blank 2>/dev/null)
    [ -n "$blank" ] && echo "  fb0 blank: $blank (0=on)"
}

snap before
"$@"
rc=$?
snap after
exit $rc
