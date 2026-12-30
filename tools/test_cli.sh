#!/bin/sh
# Exercise option parsing without loading a model.  Invalid options must fail
# before model discovery; valid extreme values must still reach model loading.
set -u
bin=${1:-./fold8}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/fold8-cli.XXXXXX") || exit 1
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
failures=0

run_bad() {
    name=$1
    expected=$2
    shift 2
    if "$bin" --model /nonexistent/fold8-model.gguf "$@" >"$tmp/$name.out" 2>&1; then
        echo "FAIL $name: invalid option succeeded" >&2
        failures=$((failures + 1))
        return
    fi
    if ! grep -F "$expected" "$tmp/$name.out" >/dev/null; then
        echo "FAIL $name: missing diagnostic: $expected" >&2
        cat "$tmp/$name.out" >&2
        failures=$((failures + 1))
    fi
}

run_bad threads-nan 'invalid --threads: nan' --threads nan
run_bad temp-inf 'invalid --temp: inf' --temp inf
run_bad temp-float-overflow 'invalid --temp: 1e40' --temp 1e40
run_bad top-p-underflow 'invalid --top-p: 1e-50' --top-p 1e-50
run_bad rep-pen-zero 'invalid --rep-pen: must be positive' --rep-pen 0
run_bad dyn-underflow 'invalid --cpu-dyn-max: 1e-9999' --cpu-dyn-max 1e-9999
run_bad limit-underflow 'invalid --cpu-limit' --cpu-limit 1e-322%

set --
i=0
while [ "$i" -lt 17 ]; do
    set -- "$@" --image "image-$i"
    i=$((i + 1))
done
run_bad images 'too many --image options (maximum 16)' "$@"

set --
i=0
while [ "$i" -lt 17 ]; do
    set -- "$@" --audio "audio-$i"
    i=$((i + 1))
done
run_bad audio 'too many --audio options (maximum 16)' "$@"

# This value is valid as a double but must be bounded before model workspaces
# are sized.  The nonexistent model makes the expected failure quick.
if "$bin" --model /nonexistent/fold8-model.gguf --threads 1e20 >"$tmp/threads-huge.out" 2>&1; then
    echo 'FAIL threads-huge: nonexistent model unexpectedly loaded' >&2
    failures=$((failures + 1))
elif ! grep -F 'failed to load model' "$tmp/threads-huge.out" >/dev/null; then
    echo 'FAIL threads-huge: did not reach the normal model-loading failure' >&2
    cat "$tmp/threads-huge.out" >&2
    failures=$((failures + 1))
fi

if [ "$failures" -eq 0 ]; then
    echo 'cli: ok'
fi
exit "$failures"
