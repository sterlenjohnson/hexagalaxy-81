#!/bin/sh
# run_tests.sh DIR NAME... : run the test programs built by `make test`.
# Exit 0 = pass, 77 = skipped (hardware missing), anything else = fail.
# Arguments for a test come from ARGS_<name>; full output is in DIR/<name>.log.
dir=$1; shift
pass=0; fail=0; skip=0; failed=
for t in "$@"; do
    eval "a=\${ARGS_$t:-}"
    # shellcheck disable=SC2086
    timeout "${TEST_TIMEOUT:-120}" "$dir/$t" $a > "$dir/$t.log" 2>&1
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
