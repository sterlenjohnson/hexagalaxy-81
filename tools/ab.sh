#!/data/data/com.termux/files/usr/bin/bash
# ab.sh: paired speed test of two arms, alternating AB BA AB..., with cooldown and memory gate.
#
#   tools/ab.sh -t TAG -p PROMPT_FILE -n TOKENS -c CTX [-r PAIRS=3] [-m MODEL] A_ENV -- B_ENV [-- EXTRA_ARGS]
#   A_BIN / B_BIN choose the binaries (default ./fold8); copies are used.
#   COOL=45000    start at or below this sys-therm-0 value (milli-C) ...
#   COOL_MAX=240  ... or after this many seconds; both runs of a pair must start within 2 C
#   NEED=4300     MB that must be free;  MEM_MIN as in memguard.sh
#   MUST=REGEX    what only arm B's log may contain: proof that it runs the code under test
#
# A pair is dropped (and repeated, up to PAIRS extra times) when the two runs had a different
# cpuset, start temperature or memory-related failure. Verdict: B wins only when it is ahead in
# every pair, by 15% on average over 3 pairs or by 5% over 5 (two equal arms once gave +8.6% in 3
# of 3); a smaller lead after 3 pairs adds two more. Everything is logged to tools/out/ab/TAG.log.
cd "$(dirname "$0")/.." || exit 1
R=3; N=64; C=2048; T=ab; P=tools/texts/long.txt; D=${MODELS:-$HOME/models}/qwen4
M=$D/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
while getopts t:p:n:c:r:m: o; do case $o in t) T=$OPTARG ;; p) P=$OPTARG ;; n) N=$OPTARG ;; c) C=$OPTARG ;; r) R=$OPTARG ;; m) M=$OPTARG ;; *) exit 1 ;; esac; done
shift $((OPTIND - 1)); a=(); b=(); x=(); k=0
for v in "$@"; do if [ "$v" = -- ]; then k=$((k + 1)); elif [ $k = 0 ]; then a+=("$v"); elif [ $k = 1 ]; then b+=("$v"); else x+=("$v"); fi; done
for v in "${a[@]}" "${b[@]}"; do [[ $v == *[[:space:]]* ]] && { echo "one setting holds spaces, zsh needs \${=VAR}: $v"; exit 1; }; done
[[ $M == *Qwen4* ]] && x+=(--engram "$D/Qwen4-35B-A3B-engram-IQ4_NL.gguf")
O=tools/out/ab; mkdir -p $O; L=$O/$T.log
cp "${A_BIN:-./fold8}" $O/$T.A.bin && cp "${B_BIN:-./fold8}" $O/$T.B.bin || exit 1   # rebuilding meanwhile is safe
trap 'rm -f $O/$T.?.bin' EXIT
zone() { for z in /sys/class/thermal/thermal_zone*; do [ "$(cat $z/type 2>/dev/null)" = "$1" ] && { echo $z/temp; return; }; done; }
S=$(zone sys-therm-0); skin() { cat "$S"; }
mem() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }
cpus() { echo "$(cat /proc/self/cpuset):$(awk '/Cpus_allowed_list/{print $2}' /proc/self/status)"; }
say() { echo "$*" | tee -a $L; }
# one ARM(A|B): sets PP TG ST CS OK
one() {
    local bin ev i m
    if [ $1 = A ]; then bin=$O/$T.A.bin; ev=("${a[@]}"); else bin=$O/$T.B.bin; ev=("${b[@]}"); fi
    for ((i = 0; i < ${COOL_MAX:-240}; i += 5)); do [ "$(skin)" -le "${COOL:-45000}" ] && break; sleep 5; done
    for ((m = 0; m < 120; m += 5)); do [ "$(mem)" -ge "${NEED:-4300}" ] && break; sleep 5; done
    ST=$(skin); CS=$(cpus); OK=1; m=$(mem)
    [ "$m" -ge "${NEED:-4300}" ] || { say "$1 not enough memory: $m MB"; OK=0; return; }
    env FOLD8_HOT_EXPERTS=0 FOLD8_ROUTE_SWAP=-1 "${ev[@]}" bash tools/memguard.sh timeout 900 "$bin" -m "$M" --prompt-file "$P" -n "$N" -c "$C" --temp 0 "${x[@]}" > $O/$T.$1.txt 2> $O/$T.$1.err; rc=$?
    [ $rc = 0 ] || { OK=0; cp $O/$T.$1.err "$O/$T.$1.failed.$(date +%H%M%S)"; say "$1 exit code $rc: $(grep -v "^memguard\|^$" $O/$T.$1.err | tail -1 | cut -c1-160)"; }
    PP=$(awk '/^prefill/{for(i=1;i<=NF;i++) if($i=="tok/s") print $(i-1)}' $O/$T.$1.err | tail -1)
    TG=$(awk '/^decode/{for(i=1;i<=NF;i++) if($i=="tok/s") print $(i-1)}' $O/$T.$1.err | tail -1)
    # the other models print one line: [prompt N tok, X tok/s | reply N tok, Y tok/s | ...]
    [ -n "$PP" ] || read -r PP TG < <(sed -nE 's/^\[prompt [0-9]+ tok, ([0-9.]+) tok\/s \| reply [0-9]+ tok, ([0-9.]+) tok\/s.*/\1 \2/p' $O/$T.$1.err | tail -1)
    [ -n "$PP" ] || OK=0
    if [ -n "${MUST:-}" ] && [ $OK = 1 ]; then
        grep -qE "$MUST" $O/$T.$1.err && i=B || i=A
        [ $i = $1 ] || { say "$1 is the wrong arm: '$MUST' $([ $1 = B ] && echo missing || echo present) in its log"; exit 1; }
    fi
    say "$1 ok=$OK read ${PP:-?} write ${TG:-?} tok/s | start $((ST / 1000))C end $(($(skin) / 1000))C cap $(($(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq) / 1000)) $CS free $m $(grep memguard $O/$T.$1.err) md5 $(md5sum < $O/$T.$1.txt | cut -c1-8)"
}
say "== $T $(date '+%F %T') | A: ${A_BIN:-} ${a[*]:-default} | B: ${B_BIN:-} ${b[*]:-default} | $P n=$N c=$C"
res=""; good=0; want=$R
close() { printf '%s' "$res" | awk '$1 > 0 && $2 > 0 { n++; q = $2 / $1 - 1; s += q; w += q > 0 } END { m = s / n; if (m < 0) m = -m; exit !((w == n || w == 0) && m >= .05 && m < .15) }'; }
for ((r = 1; r <= 2 * want; r++)); do
    [ $good = $want ] && { [ $want = 3 ] && close && want=5 || break; }
    if [ $((r % 2)) = 1 ]; then one A; pa=$PP ta=$TG sa=$ST ca=$CS oa=$OK; one B; pb=$PP tb=$TG sb=$ST cb=$CS ob=$OK
    else one B; pb=$PP tb=$TG sb=$ST cb=$CS ob=$OK; one A; pa=$PP ta=$TG sa=$ST ca=$CS oa=$OK; fi
    df=$((sa - sb)); df=${df#-}
    if [ $oa$ob != 11 ] || [ "$ca" != "$cb" ] || [ $df -gt 2000 ]; then say "pair $r dropped (ok $oa$ob, cpuset $ca/$cb, start differs by $((df / 1000)) C)"; continue; fi
    good=$((good + 1)); res+="$pa $pb ${ta:-0} ${tb:-0}"$'\n'
done
printf '%s' "$res" | awk -v need=$R '
    function show(nm, w, s, n) { v = "no clear winner"; t = n >= 5 ? .05 : n >= 3 ? .15 : 9; if (w == n && s / n >= t) v = "B WINS"; if (w == 0 && s / n <= -t) v = "A WINS"
        printf "%s: B vs A %+.1f%% mean, ahead in %d of %d pairs -> %s\n", nm, 100 * s / n, w, n, v }
    $1 > 0 && $2 > 0 { n++; q = $2 / $1 - 1; s += q; w += q > 0 } $3 > 0 && $4 > 0 { m++; q = $4 / $3 - 1; u += q; y += q > 0 }
    END { if (n) show("reading", w, s, n); if (m) show("writing", y, u, m); if (n < need) print "only " n + 0 " valid pairs" }' | tee -a $L
