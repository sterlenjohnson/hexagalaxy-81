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
run_bad et-removed 'unknown option: --et' --et 2
run_bad pt-neg 'invalid --pt: -1' --pt -1
run_bad pt-nan 'invalid --pt: nan' --pt nan
run_bad prt-inf 'invalid --prt: inf' --prt inf
run_bad prefill-pt-neg 'invalid --prefill-pt: -0.5' --prefill-pt -0.5
run_bad decode-prt-junk 'invalid --decode-prt: 2junk' --decode-prt 2junk
run_bad tier-all-zero 'invalid prefill core budget: pt + prt must be > 0' --pt 0 --prt 0
run_bad decode-all-zero 'invalid decode core budget: pt + prt must be > 0' --prefill-pt 4 --decode-pt 0 --decode-prt 0
run_bad prefill-limit-bad 'invalid --prefill-cpu-limit' --prefill-cpu-limit 0%
run_bad decode-limit-bad 'invalid --decode-cpu-limit' --decode-cpu-limit bad
run_bad pt-limit-bad 'invalid --pt-limit' --pt-limit -1
run_bad topo-bad 'invalid --cpu-topo: badspec' --cpu-topo badspec
run_bad npu-threads-low 'invalid --npu-threads: 1' --npu-threads 1
run_bad npu-threads-high 'invalid --npu-threads: 7' --npu-threads 7
run_bad npu-vote-bad 'invalid --npu-vote: bogus' --npu-vote bogus
run_bad npu-cache-neg 'invalid --npu-cache-mb: -1' --npu-cache-mb -1
run_bad npu-stage-zero 'invalid --npu-stage-threads: 0' --npu-stage-threads 0
run_bad npu-mint-zero 'invalid --npu-mint: 0' --npu-mint 0
run_bad gpu-perf-bad 'invalid --gpu-perf: bogus' --gpu-perf bogus
run_bad gpu-mode-bad 'invalid --gpu-mode: bogus' --gpu-mode bogus
run_bad gpu-attn-mint-zero 'invalid --gpu-attn-mint: 0' --gpu-attn-mint 0
run_bad gpu-min-macs-neg 'invalid --gpu-min-macs: -1' --gpu-min-macs -1
run_bad gpu-expert-mb-hi 'invalid --gpu-expert-mb: 9999' --gpu-expert-mb 9999
run_bad tune-bad 'invalid --tune: bogus' --tune bogus

# Valid fractional pt/pr + phase split + Docker limit + NPU + GPU + tune flags reach model loading.
if "$bin" --model /nonexistent/fold8-model.gguf --tune auto --prefill-pt 4.5 --prefill-pr 2 --decode-pt 0.01 --decode-pr 1.5 --decode-cpu-limit 75% --npu-threads 4 --npu-vote nom --npu-cache-mb 256 --npu-stage-threads 2 --npu-stage-overlap 1 --npu-mint 16 --gpu-perf normal --gpu-mode attn --gpu-attn-mint 32 --gpu-min-macs 262144 --gpu-expert-mb 512 >"$tmp/tier-valid.out" 2>&1; then
    echo 'FAIL tier-valid: nonexistent model unexpectedly loaded' >&2
    failures=$((failures + 1))
elif ! grep -F 'failed to load model' "$tmp/tier-valid.out" >/dev/null; then
    echo 'FAIL tier-valid: did not reach the normal model-loading failure' >&2
    cat "$tmp/tier-valid.out" >&2
    failures=$((failures + 1))
fi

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
