#!/bin/sh
# ab_cache_sweep.sh - reference engine NPU decode vs expert-cache sizing.
# --cache-mb = Tier-1 (rpcmem, DSP-visible), --t2-mb = Tier-2 (host RAM).
# Usage: sh ab_cache_sweep.sh <outdir> [rounds] "t1/t2 t1/t2 ..."
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
OUT=$1; R=${2:-2}; CFGS=${3:-"1024/2048 512/2048 1536/2048 2048/2048 1024/0 1024/4096"}
L=$HERE/../out/fastrpc_lib; E=$HERE/qwen4_engine; D=$HOME/refs/qwen4-oq4e/packed
P="Write a detailed short story about an old lighthouse keeper and a storm."
mkdir -p "$OUT"
printf "%-10s %2s | %6s %7s | %6s %6s %6s %6s | %8s %8s %8s | %s\n" cfg r tok/s ms/tok hit% iow t2c moe_io t1_MB t2_MB memav_end swapfree_end >> "$OUT/summary.txt"
for r in $(seq 1 "$R"); do
  for c in $CFGS; do
    t1=${c%/*}; t2=${c#*/}; tag="t${t1}_${t2}_r$r"
    sleep 10
    LD_LIBRARY_PATH=$L ADSP_LIBRARY_PATH=$L timeout 600 "$E" --dir "$D" --prompt "$P" --gen 128 \
        --cache-mb "$t1" --t2-mb "$t2" --max-seq 4096 --skel-dir "$L" --npu > "$OUT/$tag.out" 2> "$OUT/$tag.err"
    rc=$?
    f="$OUT/$tag.err"
    tps=$(grep -oE 'Decode speed : [0-9.]+' "$f" | grep -oE '[0-9.]+$')
    mst=$(grep -oE 'tok/s \([0-9]+ ms/tok' "$f" | grep -oE '[0-9]+ ms' | grep -oE '[0-9]+')
    hit=$(grep -oE '\([0-9.]+% hit rate' "$f" | grep -oE '[0-9.]+')
    iow=$(grep -oE 'moe_iow=[0-9.]+' "$f" | cut -d= -f2); t2c=$(grep -oE 'moe_t2c=[0-9.]+' "$f" | cut -d= -f2)
    mio=$(grep -oE 'moe_io=[0-9.]+' "$f" | cut -d= -f2)
    a1=$(grep -oE 'Tier-1 rpcmem [0-9]+ slots \([0-9]+ MB' "$f" | grep -oE '[0-9]+ MB' | grep -oE '[0-9]+')
    a2=$(grep -oE 'Attached [0-9]+ Host-RAM slots \([0-9]+ MB' "$f" | grep -oE '[0-9]+ MB' | grep -oE '[0-9]+')
    ma=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); sf=$(awk '/SwapFree/{print int($2/1024)}' /proc/meminfo)
    printf "%-10s %2s | %6s %7s | %6s %6s %6s %6s | %8s %8s %8s | %s rc=%s\n" "$c" "$r" "${tps:--}" "${mst:--}" "${hit:--}" "${iow:--}" "${t2c:--}" "${mio:--}" "${a1:-0}" "${a2:-0}" "$ma" "$sf" "$rc" >> "$OUT/summary.txt"
  done
done
echo done >> "$OUT/summary.txt"
