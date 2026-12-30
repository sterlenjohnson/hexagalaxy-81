#!/bin/sh
# run_tests.sh DIR NAME... : run the test programs built by `make test`.
# Exit 0 = pass, 77 = skipped (hardware missing), anything else = fail.
# Optional arguments are passed without splitting or glob expansion.  Use
# ARGS_<name>_1, ARGS_<name>_2, ... for multiple arguments (or the older
# ARGS_<name> for one argument).  Full output is in DIR/<name>.log.
if [ "$#" -lt 2 ]; then
    echo "usage: $0 DIR NAME..." >&2
    exit 2
fi
dir=$1; shift
pass=0; fail=0; skip=0; failed=

run_one() {
    t=$1
    set --
    i=1
    eval "isset=\${ARGS_${t}_$i+x}"
    if [ "$isset" = x ]; then
        while [ "$isset" = x ]; do
            eval "arg=\${ARGS_${t}_$i}"
            set -- "$@" "$arg"
            i=$((i + 1))
            eval "isset=\${ARGS_${t}_$i+x}"
        done
    else
        # Compatibility with the original single-string interface.  Treat its
        # value as one argument rather than allowing shell expansion.
        eval "isset=\${ARGS_$t+x}"
        if [ "$isset" = x ]; then
            eval "arg=\${ARGS_$t}"
            set -- "$@" "$arg"
        fi
    fi
    timeout "${TEST_TIMEOUT:-120}" "$dir/$t" "$@" > "$dir/$t.log" 2>&1
}

for t in "$@"; do
    case $t in
        ''|*[!A-Za-z0-9_]*)
            echo "invalid test name: $t" >&2
            exit 2
            ;;
    esac
    run_one "$t"
    rc=$?
    case $rc in
        0)  pass=$((pass + 1)); r=ok ;;
        77) skip=$((skip + 1)); r=SKIP ;;
        *)  fail=$((fail + 1)); r="FAIL ($rc)"; failed="$failed $t" ;;
    esac
    printf '%-22s %s\n' "$t" "$r"
    [ "$r" = ok ] || tail -n 5 "$dir/$t.log" | sed 's/^/    /'
done
echo "passed $pass, failed $fail, skipped $skip"
[ -z "$failed" ] || { echo "failed:$failed (logs in $dir)"; exit 1; }
