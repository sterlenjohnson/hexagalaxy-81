#!/data/data/com.termux/files/usr/bin/bash
# regress.sh [--save] [case...] : short greedy runs per model, md5 against tools/regress.txt.
# --save records the current md5s. Models run one at a time, and only when enough memory is
# free; a case without its model file or memory is SKIPPED and says so (it is not a pass).
#   FOLD8_BIN=./fold8  binary under test (keep it inside the repo: copies elsewhere lose the NPU)
#   MEM_WAIT=60        seconds to wait for memory before skipping
# The *-guess cases compare each model with guessing against itself without.
cd "$(dirname "$0")/.." || exit 1
B=${FOLD8_BIN:-./fold8}; REF=tools/regress.txt; OUT=tools/out/regress; MW=${MEM_WAIT:-60}; D=${MODELS:-$HOME/models}
mkdir -p "$OUT"
save=0; [ "${1:-}" = --save ] && { save=1; shift; }
Q4=$D/qwen4/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf; EN=$D/qwen4/Qwen4-35B-A3B-engram-IQ4_NL.gguf
G4=$D/gemma4/e4b/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf
DO=$(ls "$D"/dory2/*.gguf 2>/dev/null | grep -v mmproj | head -1)
I2=$(ls "$D"/inkling2/*.gguf 2>/dev/null | grep -viE 'mmproj|dspark' | head -1)
CODE="Write a Python function that returns the n-th Fibonacci number, then explain it."
LONG="$(cat tools/texts/long.txt)
Summarize the text above."
# exact routing, no hot-list writes, and fixed draft pacing: the text then depends only on the binary
export FOLD8_ROUTE_SWAP=-1 FOLD8_HOT_EXPERTS=0 FOLD8_THERMAL_PACE=0
avail() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }
pass=0; fail=0; skip=0

# case NAME NEED_MB FILE ENV... -- ARGS...
run() {
    local name=$1 need=$2 file=$3 a i rc md ref; shift 3
    if [ ${#WANT[@]} -gt 0 ] && [[ " ${WANT[*]} " != *" $name "* ]]; then return; fi
    local ev=(); while [ "$1" != -- ]; do ev+=("$1"); shift; done; shift
    [ -f "$file" ] || { echo "$name SKIPPED: no model file"; skip=$((skip + 1)); return; }
    for ((i = 0; ; i += 3)); do a=$(avail); [ "$a" -ge "$need" ] && break
        [ "$i" -ge "$MW" ] && { echo "$name SKIPPED: $a MB free, needs $need"; skip=$((skip + 1)); return; }; sleep 3; done
    env "${ev[@]}" bash tools/memguard.sh timeout 600 "$B" -m "$file" --temp 0 "$@" > "$OUT/$name.txt" 2> "$OUT/$name.err"; rc=$?
    md=$(md5sum < "$OUT/$name.txt" | cut -c1-12); ref=$(awk -v n="$name" '$1==n{print $2}' "$REF" 2>/dev/null)
    if [ $rc -ne 0 ] || [ ! -s "$OUT/$name.txt" ]; then echo "$name FAIL rc=$rc: $(tail -1 "$OUT/$name.err")"; fail=$((fail + 1))
    elif [ $save = 1 ]; then { grep -v "^$name " "$REF" 2>/dev/null; echo "$name $md"; } | sort > "$REF.new"; mv "$REF.new" "$REF"; echo "$name saved $md"
    elif [ "$md" = "$ref" ]; then echo "$name ok $md (${a} MB free, low $(awk '/^memguard: low/{print $3}' "$OUT/$name.err"))"; pass=$((pass + 1))
    else echo "$name FAIL: $md, expected ${ref:-nothing saved}"; fail=$((fail + 1)); fi
}
WANT=("$@")
# small expert cache, no pinning: peaks near 0.6 GB on top of the page cache
SMALL=(FOLD8_EXPERT_CACHE_MB=256 FOLD8_DENSE_PIN=0)
run qwen4-cpu   2000 "$Q4" "${SMALL[@]}" FOLD8_NPU_GDN=0 -- --engram "$EN" -c 1024 -n 48 -p "$CODE"
run qwen4-plain 2000 "$Q4" "${SMALL[@]}" FOLD8_NPU_GDN=0 -- --engram "$EN" -c 1024 -n 48 -p "$CODE" --no-mtp-spec
run qwen4-long  2000 "$Q4" "${SMALL[@]}" FOLD8_NPU_GDN=0 -- --engram "$EN" -c 2048 -n 24 -p "$LONG"
run qwen4-npu   2300 "$Q4" "${SMALL[@]}" -- --engram "$EN" -c 2048 -n 24 -p "$LONG"
run dory        3300 "$DO" FOLD8_DORY_NPU=0 -- -c 1024 -n 48 -p "$CODE"
# the prompt is shorter than what the NPU reads by default
run dory-npu    3300 "$DO" FOLD8_NPU_MM_MINT=16 -- -c 1024 -n 48 -p "$CODE"
# free memory picks the draft length, and batches of another size can flip a near-tie word: fix both
GD=(GEMMA_DRAFT=4 GEMMA_PMIN=0.8)
run gemma-e4b   4300 "$G4" "${GD[@]}" FOLD8_GEMMA_NPU=0 -- -c 1024 -n 48 -p "$CODE"
run gemma-npu   4300 "$G4" "${GD[@]}" FOLD8_NPU_MM_MINT=16 -- -c 1024 -n 48 -p "$CODE"
run gemma-long  4300 "$G4" "${GD[@]}" -- -c 2048 -n 24 -p "$LONG"
run inkling     4300 "$I2" -- -c 1024 -n 48 -p "$CODE"
# Guesses must not change the text. Long replies: in 48 tokens a wrong bit has rarely flipped a word yet
# (Dory differed from word ~150 on, Gemma from ~160 on). The prompt asks for repeated code, so guesses are
# made, held and rejected. Nothing is compared with regress.txt here, only the two arms with each other.
REP="Write a Python class for a bank account with deposit and withdraw. Then write the same class again with a transfer method added, and explain the difference."
both() {        # both NAME NEED_MB FILE ENV... -- ARGS... : with and without guesses
    local name=$1 need=$2 file=$3 i a arm; shift 3
    if [ ${#WANT[@]} -gt 0 ] && [[ " ${WANT[*]} " != *" $name "* ]]; then return; fi
    [ $save = 1 ] && return
    local ev=(); while [ "$1" != -- ]; do ev+=("$1"); shift; done; shift
    [ -f "$file" ] || { echo "$name SKIPPED: no model file"; skip=$((skip + 1)); return; }
    for arm in guess plain; do
        for ((i = 0; ; i += 3)); do a=$(avail); [ "$a" -ge "$need" ] && break
            [ "$i" -ge "$MW" ] && { echo "$name SKIPPED: $a MB free, needs $need"; skip=$((skip + 1)); return; }; sleep 3; done
        local x=(); [ $arm = plain ] && x=(--no-mtp-spec)
        env "${ev[@]}" bash tools/memguard.sh timeout 600 "$B" -m "$file" --temp 0 "$@" "${x[@]}" > "$OUT/$name.$arm.txt" 2> "$OUT/$name.$arm.err" && [ -s "$OUT/$name.$arm.txt" ] ||
            { echo "$name FAIL: the $arm run: $(tail -1 "$OUT/$name.$arm.err")"; fail=$((fail + 1)); return; }
    done
    if cmp -s "$OUT/$name.guess.txt" "$OUT/$name.plain.txt"; then echo "$name ok: same text with and without guesses"; pass=$((pass + 1))
    else echo "$name FAIL: guesses change the text, $(cmp "$OUT/$name.guess.txt" "$OUT/$name.plain.txt" 2>&1 | sed 's/.*differ: //')"; fail=$((fail + 1)); fi
}
both qwen4-guess   2000 "$Q4" "${SMALL[@]}" FOLD8_NPU_GDN=0 -- --engram "$EN" -c 1024 -n 250 -p "$REP"
both dory-guess    3300 "$DO" -- -c 1024 -n 300 -p "$REP"
both gemma-guess   4300 "$G4" GEMMA_DRAFT=7 GEMMA_PMIN=0.4 -- -c 1024 -n 300 -p "$REP"
both inkling-guess 4300 "$I2" -- -c 1024 -n 150 -p "$REP"
echo "passed $pass, failed $fail, skipped $skip"
[ $fail -eq 0 ]
