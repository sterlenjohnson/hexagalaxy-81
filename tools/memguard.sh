#!/data/data/com.termux/files/usr/bin/bash
# memguard.sh CMD... : run CMD and stop it when available memory drops under MEM_MIN MB
# (default 700), before Android kills all of Termux. Prints the lowest value seen to stderr
# as "memguard: low <MB>". Exit code 99 = stopped by the guard.
min=${MEM_MIN:-700}; low=999999
"$@" & pid=$!
trap 'pkill -P $pid; kill $pid 2>/dev/null' INT TERM
hit=0
while kill -0 $pid 2>/dev/null; do
    while read -r k v _; do [ "$k" = MemAvailable: ] && { a=$((v / 1024)); break; }; done < /proc/meminfo
    [ $a -lt $low ] && low=$a
    if [ $a -lt "$min" ]; then hit=1; pkill -9 -P $pid; kill -9 $pid 2>/dev/null; break   # the child too, when CMD is timeout or env
    fi
    sleep 0.2
done
wait $pid 2>/dev/null; rc=$?
echo "memguard: low $low" >&2
[ $hit = 1 ] && exit 99
exit $rc
